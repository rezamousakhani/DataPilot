"""Temporary, isolated storage for uploaded dataset sessions."""

from __future__ import annotations

import logging
import re
import shutil
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import BinaryIO, Callable
from uuid import uuid4

import pandas as pd
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from datapilot.core.errors import (
    DataPilotError,
    DatasetCapacityError,
    DatasetNotFoundError,
    DatasetStorageError,
    InvalidDatasetError,
    InvalidSessionIdError,
    UploadTooLargeError,
)
from datapilot.core.settings import Settings
from datapilot.data.ingestion import read_dataset
from datapilot.data.validation import DatasetLimits, validate_extension

logger = logging.getLogger(__name__)
_SESSION_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_MAX_METADATA_BYTES = 1024 * 1024
_MANAGED_FILENAMES = frozenset(
    {
        "metadata.json",
        "metadata.tmp",
        "upload.tmp",
        "dataset.csv",
        "dataset.xlsx",
    }
)


class DatasetColumnMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(max_length=10_000)
    dtype: str = Field(max_length=64)


class DatasetMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    dataset_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    filename: str = Field(min_length=1, max_length=255)
    file_type: str = Field(pattern=r"^(csv|xlsx)$")
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    columns: list[DatasetColumnMetadata]
    created_at: datetime
    expires_at: datetime

    @field_validator("filename")
    @classmethod
    def require_filename_only(cls, value: str) -> str:
        if "/" in value or "\\" in value or value in {".", ".."}:
            raise ValueError("filename must not contain a path")
        return value

    @field_validator("created_at", "expires_at")
    @classmethod
    def require_timezone_aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("metadata timestamps must be timezone-aware")
        return value

    @model_validator(mode="after")
    def validate_consistency(self) -> DatasetMetadata:
        if self.expires_at <= self.created_at:
            raise ValueError("session expiry must be after creation")
        if self.column_count != len(self.columns):
            raise ValueError("column count does not match stored columns")
        return self

    def as_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class DatasetSessionStore:
    """Filesystem-backed temporary storage; supported for one application process."""

    def __init__(
        self,
        settings: Settings,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._settings = settings
        configured_root = Path(settings.dataset_storage_dir)
        try:
            # Inspect the path the operator actually configured. Resolving
            # first would erase the symlink/junction marker and make the
            # existing "storage root must not be a link" policy unenforceable.
            # Only the root itself is checked; ordinary symlinked parents are
            # allowed so a non-existing root can still be created under them.
            if configured_root.is_symlink() or self._is_junction(configured_root):
                raise OSError("storage root must not be a link")
            self._root = configured_root.resolve()
        except (OSError, RuntimeError) as exc:
            raise DatasetStorageError("Dataset storage is unavailable.") from exc
        self._limits = DatasetLimits.from_settings(settings)
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.RLock()
        try:
            self._root.mkdir(parents=True, exist_ok=True)
            if not self._root_is_safe():
                raise OSError("storage root must not be a link")
        except OSError as exc:
            raise DatasetStorageError("Dataset storage is unavailable.") from exc

    def create_dataset(self, filename: str, source: BinaryIO) -> DatasetMetadata:
        extension = validate_extension(filename)
        dataset_id = uuid4().hex
        session_dir = self._root / dataset_id
        staged_path = session_dir / "upload.tmp"
        created_directory = False

        with self._lock:
            try:
                self._ensure_safe_root()
                self.cleanup_expired()
                active_sessions, storage_bytes = self._storage_usage()
                if active_sessions >= self._settings.max_active_dataset_sessions:
                    raise DatasetCapacityError(
                        "Temporary dataset session capacity has been reached."
                    )
                if storage_bytes >= self._settings.max_dataset_storage_bytes:
                    raise DatasetCapacityError(
                        "Temporary dataset storage capacity has been reached."
                    )

                session_dir.mkdir(mode=0o700)
                created_directory = True
                total_size = 0
                with staged_path.open("xb") as staged:
                    while True:
                        chunk = source.read(64 * 1024)
                        if not chunk:
                            break
                        total_size += len(chunk)
                        if total_size > self._settings.max_upload_size_bytes:
                            raise UploadTooLargeError(
                                "The uploaded file exceeds the configured size limit."
                            )
                        if (
                            storage_bytes + total_size
                            > self._settings.max_dataset_storage_bytes
                        ):
                            raise DatasetCapacityError(
                                "Temporary dataset storage capacity has been reached."
                            )
                        staged.write(chunk)

                if total_size == 0:
                    raise InvalidDatasetError("The uploaded file is empty.")

                frame = read_dataset(staged_path, extension, self._limits)
                dataset_path = session_dir / f"dataset{extension}"
                staged_path.replace(dataset_path)
                now = self._now()
                metadata = DatasetMetadata(
                    dataset_id=dataset_id,
                    filename=Path(filename.replace("\\", "/")).name[:255],
                    file_type=extension[1:],
                    row_count=len(frame.index),
                    column_count=len(frame.columns),
                    columns=[
                        DatasetColumnMetadata(name=str(column), dtype=str(dtype))
                        for column, dtype in zip(
                            frame.columns, frame.dtypes, strict=True
                        )
                    ],
                    created_at=now,
                    expires_at=now
                    + timedelta(seconds=self._settings.dataset_session_ttl_seconds),
                )
                del frame

                metadata_staged = session_dir / "metadata.tmp"
                with metadata_staged.open("x", encoding="utf-8") as target:
                    target.write(metadata.model_dump_json())
                metadata_staged.replace(session_dir / "metadata.json")
                return metadata
            except DataPilotError:
                if created_directory:
                    self._remove_session_dir(session_dir)
                raise
            except Exception as exc:
                if created_directory:
                    self._remove_session_dir(session_dir)
                logger.error("Dataset upload failed due to an internal error.")
                raise DatasetStorageError(
                    "The uploaded dataset could not be stored."
                ) from exc

    def get_metadata(self, dataset_id: str) -> DatasetMetadata:
        with self._lock:
            session_dir, metadata = self._get_live_session(dataset_id)
            self._dataset_path(session_dir, metadata)
            return metadata

    def load_dataset(self, dataset_id: str) -> pd.DataFrame:
        with self._lock:
            session_dir, metadata = self._get_live_session(dataset_id)
            dataset_path = self._dataset_path(session_dir, metadata)
            try:
                if dataset_path.stat().st_size > self._settings.max_upload_size_bytes:
                    raise DatasetStorageError("Stored dataset size is invalid.")
                return read_dataset(dataset_path, f".{metadata.file_type}", self._limits)
            except DatasetStorageError:
                raise
            except Exception as exc:
                logger.warning("Stored dataset could not be loaded.")
                raise DatasetStorageError(
                    "The stored dataset is unavailable."
                ) from exc

    def delete_dataset(self, dataset_id: str) -> None:
        with self._lock:
            session_dir, _ = self._get_live_session(dataset_id)
            if not self._remove_session_dir(session_dir):
                raise DatasetStorageError("The dataset session could not be deleted.")

    def cleanup_expired(self) -> int:
        """Remove expired, incomplete, and malformed managed session directories."""

        removed = 0
        with self._lock:
            try:
                self._ensure_safe_root()
                entries = tuple(self._root.iterdir())
            except OSError as exc:
                raise DatasetStorageError("Dataset storage is unavailable.") from exc

            now = self._now()
            for session_dir in entries:
                if not self._is_safe_session_directory(session_dir):
                    continue
                if not self._has_only_managed_contents(session_dir):
                    continue
                try:
                    metadata = self._read_metadata(session_dir)
                    dataset_path = self._dataset_path(session_dir, metadata)
                except (OSError, ValueError, ValidationError, DatasetStorageError):
                    metadata = None
                    dataset_path = None

                should_remove = (
                    metadata is None
                    or dataset_path is None
                    or metadata.expires_at <= now
                )
                if should_remove and self._remove_session_dir(session_dir):
                    removed += 1
            return removed

    def _storage_usage(self) -> tuple[int, int]:
        now = self._now()
        active_sessions = 0
        storage_bytes = 0
        for session_dir in self._root.iterdir():
            if not self._is_safe_session_directory(session_dir):
                continue
            try:
                metadata = self._read_metadata(session_dir)
                if metadata.expires_at <= now:
                    continue
                dataset_path = self._dataset_path(session_dir, metadata)
                active_sessions += 1
                storage_bytes += dataset_path.stat().st_size
            except (OSError, ValueError, ValidationError, DatasetStorageError):
                continue
        return active_sessions, storage_bytes

    def _get_live_session(
        self, dataset_id: str
    ) -> tuple[Path, DatasetMetadata]:
        session_dir = self._session_dir(dataset_id)
        try:
            metadata = self._read_metadata(session_dir)
        except (OSError, ValueError, ValidationError) as exc:
            logger.warning("Managed dataset session metadata is invalid.")
            if self._has_only_managed_contents(session_dir):
                self._remove_session_dir(session_dir)
            raise DatasetNotFoundError("Dataset session was not found.") from exc
        now = self._now()
        if metadata.expires_at <= now:
            self._remove_session_dir(session_dir)
            raise DatasetNotFoundError("Dataset session was not found.")
        return session_dir, metadata

    def _now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None or now.utcoffset() is None:
            raise DatasetStorageError("The session clock is invalid.")
        return now

    def _session_dir(self, dataset_id: str) -> Path:
        if not isinstance(dataset_id, str) or not _SESSION_ID_PATTERN.fullmatch(
            dataset_id
        ):
            raise InvalidSessionIdError(
                "The dataset session identifier is invalid."
            )
        self._ensure_safe_root()
        session_dir = self._root / dataset_id
        if not self._is_safe_session_directory(session_dir):
            raise DatasetNotFoundError("Dataset session was not found.")
        return session_dir

    def _read_metadata(self, session_dir: Path) -> DatasetMetadata:
        metadata_path = session_dir / "metadata.json"
        if metadata_path.is_symlink() or self._is_junction(metadata_path):
            raise ValueError("metadata file must not be a link")
        if not metadata_path.is_file():
            raise ValueError("metadata file is missing")
        if metadata_path.stat().st_size > _MAX_METADATA_BYTES:
            raise ValueError("metadata file is too large")
        metadata = DatasetMetadata.model_validate_json(metadata_path.read_bytes())
        if metadata.dataset_id != session_dir.name:
            raise ValueError("metadata identifier does not match directory")
        if (
            metadata.row_count > self._settings.max_dataset_rows
            or metadata.column_count > self._settings.max_dataset_columns
            or metadata.row_count * metadata.column_count
            > self._settings.max_dataset_cells
        ):
            raise ValueError("metadata dimensions exceed configured limits")
        return metadata

    def _dataset_path(
        self, session_dir: Path, metadata: DatasetMetadata
    ) -> Path:
        dataset_path = session_dir / f"dataset.{metadata.file_type}"
        if (
            dataset_path.is_symlink()
            or self._is_junction(dataset_path)
            or not dataset_path.is_file()
        ):
            raise DatasetStorageError("Stored dataset file is unavailable.")
        try:
            if dataset_path.resolve(strict=True).parent != session_dir.resolve(
                strict=True
            ):
                raise DatasetStorageError("Stored dataset file is unavailable.")
        except OSError as exc:
            raise DatasetStorageError("Stored dataset file is unavailable.") from exc
        return dataset_path

    def _is_safe_session_directory(self, path: Path) -> bool:
        if (
            not self._root_is_safe()
            or path.parent != self._root
            or not _SESSION_ID_PATTERN.fullmatch(path.name)
            or path.is_symlink()
            or self._is_junction(path)
            or not path.is_dir()
        ):
            return False
        try:
            return path.resolve(strict=True).parent == self._root
        except OSError:
            logger.warning("Managed dataset session path could not be validated.")
            return False

    def _root_is_safe(self) -> bool:
        if (
            self._root.is_symlink()
            or self._is_junction(self._root)
            or not self._root.is_dir()
        ):
            return False
        try:
            return self._root.resolve(strict=True) == self._root
        except OSError:
            return False

    def _ensure_safe_root(self) -> None:
        if not self._root_is_safe():
            raise DatasetStorageError("Dataset storage is unavailable.")

    @staticmethod
    def _is_junction(path: Path) -> bool:
        is_junction = getattr(path, "is_junction", None)
        return bool(is_junction and is_junction())

    @staticmethod
    def _has_only_managed_contents(session_dir: Path) -> bool:
        try:
            entries = tuple(session_dir.iterdir())
        except OSError:
            logger.warning("Managed dataset session contents could not be inspected.")
            return False
        for entry in entries:
            if entry.name not in _MANAGED_FILENAMES:
                return False
            if (
                entry.is_dir() and not entry.is_symlink()
            ) or DatasetSessionStore._is_junction(entry):
                return False
        return True

    def _remove_session_dir(self, session_dir: Path) -> bool:
        if (
            not self._is_safe_session_directory(session_dir)
            or not self._has_only_managed_contents(session_dir)
        ):
            return False
        try:
            shutil.rmtree(session_dir)
            logger.info("Managed dataset session removed.")
            return True
        except OSError as exc:
            raise DatasetStorageError("Dataset storage cleanup failed.") from exc
