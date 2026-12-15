"""Temporary, isolated storage for uploaded dataset sessions."""

from __future__ import annotations

import io
import json
import logging
import math
import re
import shutil
import threading
from collections.abc import Sequence
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, BinaryIO, Callable
from uuid import uuid4

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
    is_timedelta64_dtype,
)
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
    DatasetExportTooLargeError,
    DatasetNotFoundError,
    DatasetStorageError,
    InvalidDatasetError,
    InvalidSessionIdError,
    PreparationConflictError,
    UploadTooLargeError,
)
from datapilot.core.settings import Settings
from datapilot.data.ingestion import read_dataset
from datapilot.data.validation import DatasetLimits, validate_extension

logger = logging.getLogger(__name__)
_SESSION_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_MAX_METADATA_BYTES = 1024 * 1024
#: The idempotency index lives at the storage root, beside the session
#: directories. Root entries that are not session directories are skipped by
#: every scan below, so this file is invisible to cleanup and usage accounting.
_OPERATIONS_FILENAME = "operations.json"
_OPERATIONS_TMP_FILENAME = "operations.tmp"
_MAX_OPERATION_RECORDS = 500
#: A lineage chain cannot be deeper than this; it also stops a corrupt cycle.
_MAX_VERSION_DEPTH = 50
_MANAGED_FILENAMES = frozenset(
    {
        "metadata.json",
        "metadata.tmp",
        "upload.tmp",
        "dataset.csv",
        "dataset.xlsx",
        "dataset.json",
    }
)

#: Conservative, coarse output-size/cell-count gate for XLSX exports. The
#: smallest numeric cell element is about ``<c r="A1"><v>0</v></c>`` (22 bytes);
#: 24 leaves a small allowance. This is deliberately an estimate, not a
#: prediction of the compressed file size (ZIP can compress repetitive cells
#: further) and not a reliable bound on XLSX serialization memory: OpenPyXL
#: Cell objects cost far more than their XML representation. It is used only to
#: refuse work whose cell count alone makes the configured byte budget
#: implausible; the final serialized-byte check below remains authoritative.
_XLSX_BYTES_PER_CELL_ESTIMATE = 24
#: Cell tags used by the typed format. A cell that is a mapping is only ever a
#: tag object; nothing else is decoded from it.
_DATETIME_TAG = "$datetime"
_TIMEDELTA_TAG = "$timedelta"
_TYPED_FORMAT_VERSION = 1


class DatasetColumnMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(max_length=10_000)
    dtype: str = Field(max_length=64)


class PreparationEffectMetadata(BaseModel):
    """One applied operation, described without any dataset value."""

    model_config = ConfigDict(extra="forbid", strict=True)

    kind: str = Field(min_length=1, max_length=32)
    rows_before: int = Field(ge=0)
    rows_after: int = Field(ge=0)
    columns_before: list[str] = Field(max_length=1_000)
    columns_after: list[str] = Field(max_length=1_000)


class ColumnTypeSpec(BaseModel):
    """An explicit, reconstructable description of one stored column type.

    ``dtype`` alone is not enough: ``str(CategoricalDtype)`` is just
    ``"category"``, which loses the category set and the ordering. Those two
    facts are carried separately so the type can be rebuilt exactly, without
    unpickling anything or importing a class named by the metadata.
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    #: A pandas dtype string, for example ``int64`` or ``datetime64[us, UTC]``.
    dtype: str = Field(min_length=1, max_length=64)
    #: Only for ``category``: every category, including unused ones, in order.
    categories: list[str] | None = Field(default=None, max_length=10_000)
    #: Only for ``category``: whether the ordering is meaningful.
    ordered: bool | None = None
    #: Only for ``category``: the dtype the category labels should be read as.
    categories_dtype: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def validate_category_fields(self) -> ColumnTypeSpec:
        if self.dtype == "category":
            if self.categories is None or self.ordered is None:
                raise ValueError("a categorical column requires its categories")
            if self.categories_dtype is None:
                raise ValueError("a categorical column requires a category dtype")
        elif (
            self.categories is not None
            or self.ordered is not None
            or self.categories_dtype is not None
        ):
            raise ValueError("only a categorical column may carry categories")
        return self


class DatasetMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    dataset_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    filename: str = Field(min_length=1, max_length=255)
    file_type: str = Field(pattern=r"^(csv|xlsx|json)$")
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    columns: list[DatasetColumnMetadata]
    created_at: datetime
    expires_at: datetime
    #: Lineage. ``None`` on an uploaded dataset; set on every derived version.
    parent_dataset_id: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{32}$"
    )
    plan_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    operation_id: str | None = Field(default=None, min_length=1, max_length=64)
    preparation_effects: list[PreparationEffectMetadata] | None = Field(
        default=None, max_length=50
    )
    #: The explicit type of each result column at write time. CSV carries no
    #: type, and ``str(dtype)`` cannot describe a categorical, so a reloaded
    #: version is rebuilt from this specification.
    column_types: list[ColumnTypeSpec] | None = Field(default=None, max_length=1_000)
    #: The dtype strings written by the previous Step 4 implementation. Read
    #: only, so an older version stays readable; it is never written again.
    #: Excluded from serialization so new metadata carries ``column_types`` only.
    column_kinds: list[str] | None = Field(
        default=None, max_length=1_000, exclude=True
    )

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
        if self.column_types is not None and len(self.column_types) != len(
            self.columns
        ):
            raise ValueError("column types do not match stored columns")
        if self.column_types is not None and self.column_kinds is not None:
            # No writer produces both; accepting it would mean guessing which
            # representation describes the stored columns.
            raise ValueError("metadata must not carry two type descriptions")
        derived = self.parent_dataset_id is not None
        if derived and (self.plan_hash is None or self.operation_id is None):
            raise ValueError("a derived version requires its plan hash and operation")
        return self

    def as_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class PreparationOperationRecord(BaseModel):
    """One applied operation identifier and the version it produced."""

    model_config = ConfigDict(extra="forbid", strict=True)

    operation_id: str = Field(min_length=1, max_length=64)
    source_dataset_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    plan_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    derived_dataset_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    created_at: datetime


class PreparationOperationIndex(BaseModel):
    """The persisted idempotency index, shared by every dataset in this store."""

    model_config = ConfigDict(extra="forbid", strict=True)

    operations: list[PreparationOperationRecord] = Field(max_length=2_000)


def _derived_filename(source_filename: str, file_type: str) -> str:
    """Name a prepared version after its source, staying within the bound."""

    stem = Path(source_filename).stem or "dataset"
    suffix = f"-prepared.{file_type}"
    return f"{stem[: 255 - len(suffix)]}{suffix}"


def _is_csv_safe(frame: pd.DataFrame) -> bool:
    """Whether every value in ``frame`` survives a CSV round-trip exactly.

    CSV has no types and no way to tell an empty field from a missing one, so a
    frame is only stored as CSV when nothing in it depends on that distinction.
    """

    for name in frame.columns:
        series = frame[name]
        dtype = series.dtype
        if isinstance(dtype, pd.CategoricalDtype):
            if not all(isinstance(label, str) for label in dtype.categories):
                return False
            continue
        if isinstance(dtype, pd.StringDtype) or dtype == object:
            for value in series.dropna():
                if not isinstance(value, str) or value == "":
                    return False
            continue
        if (
            is_numeric_dtype(dtype)
            or is_bool_dtype(dtype)
            or is_datetime64_any_dtype(dtype)
            or is_timedelta64_dtype(dtype)
        ):
            continue
        return False
    return True


def _encode_cell(value: Any) -> Any:
    """Encode one cell into JSON without losing its type.

    JSON already distinguishes string, integer, float, boolean, and null, which
    covers the mixed object columns CSV cannot represent. Timestamps and
    durations become tag objects, because JSON has no such scalar.
    """

    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return {_DATETIME_TAG: value.isoformat()}
    if isinstance(value, (datetime, date)):
        return {_DATETIME_TAG: value.isoformat()}
    if isinstance(value, (pd.Timedelta, timedelta)):
        return {_TIMEDELTA_TAG: value.total_seconds()}
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            value = value.item()
        except (AttributeError, ValueError):
            pass
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        # Non-finite numbers are missing, matching how every other endpoint
        # reports them; JSON could not carry them anyway.
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value
    raise DatasetStorageError(
        "The prepared result contains a value that cannot be stored."
    )


def _decode_cell(value: Any) -> Any:
    """Decode one cell written by :func:`_encode_cell`."""

    if isinstance(value, dict):
        if set(value) == {_DATETIME_TAG}:
            return pd.Timestamp(value[_DATETIME_TAG])
        if set(value) == {_TIMEDELTA_TAG}:
            return pd.Timedelta(seconds=float(value[_TIMEDELTA_TAG]))
        raise DatasetStorageError("Stored dataset contains an unsupported value.")
    if isinstance(value, list):
        raise DatasetStorageError("Stored dataset contains an unsupported value.")
    return value


def _column_type_spec(dtype: Any) -> ColumnTypeSpec:
    """Describe one dtype explicitly, including a categorical's full state."""

    if isinstance(dtype, pd.CategoricalDtype):
        categories = dtype.categories
        return ColumnTypeSpec(
            dtype="category",
            categories=[str(label) for label in categories],
            ordered=bool(dtype.ordered),
            categories_dtype=str(categories.dtype),
        )
    return ColumnTypeSpec(dtype=str(dtype))


def _legacy_type_spec(kind: str) -> ColumnTypeSpec:
    """Map a pre-correction dtype string onto the explicit representation.

    The old format stored ``str(dtype)``, which is exact for every non
    categorical column. For a categorical it kept only the word "category", so
    the category set and ordering are gone; guessing them from the data would
    silently change the column, so that case is refused instead.
    """

    if kind == "category":
        raise DatasetStorageError(
            "A legacy categorical column cannot be restored safely."
        )
    return ColumnTypeSpec(dtype=kind)


def _category_index(spec: ColumnTypeSpec) -> pd.Index:
    """Rebuild a category index from a spec, keeping the label dtype exactly."""

    labels = list(spec.categories or ())
    dtype = spec.categories_dtype
    if dtype in (None, "object"):
        return pd.Index(labels, dtype=object)
    return pd.Index(labels, dtype=dtype)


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
                if metadata.file_type == "json":
                    frame = self._read_typed_dataset(dataset_path, metadata)
                else:
                    frame = read_dataset(
                        dataset_path, f".{metadata.file_type}", self._limits
                    )
                restored = self._restore_column_types(frame, metadata)
                # A version is published only when the data file and metadata
                # are written together, but storage can still be tampered with
                # or damaged later. Refuse to serve a frame whose shape no
                # longer matches the counts the API advertises.
                if [str(column) for column in restored.columns] != [
                    column.name for column in metadata.columns
                ] or len(restored.index) != metadata.row_count:
                    raise DatasetStorageError(
                        "The stored dataset does not match its metadata."
                    )
                return restored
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

    def export_dataset(
        self,
        dataset_id: str,
        file_format: str | None = None,
    ) -> tuple[bytes, DatasetMetadata, str]:
        """Return the dataset snapshot in ``file_format`` (``csv`` or ``xlsx``).

        When the canonical stored file is already in the requested format its
        bytes are returned unchanged. Otherwise the session is validated and a
        caller-owned frame is loaded under the store lock; all serialization
        happens after that lock is released, so an XLSX workbook cannot block
        other dataset operations. The frame is a fresh read from the stored
        snapshot, so expiry or deletion during serialization cannot change or
        invalidate it — the same in-flight snapshot rule the analysis path uses.
        Expiry, not-found, and integrity checks are the same ones every other
        read applies. An omitted format defaults to the stored format when it is
        CSV or XLSX, else CSV. XLSX serialization uses OpenPyXL write-only mode
        to reduce memory use; Pandas may still buffer rows/cells, so this is not
        a strictly constant-memory operation.
        """

        if file_format is not None and file_format not in ("csv", "xlsx"):
            raise ValueError("file_format must be 'csv' or 'xlsx'")
        with self._lock:
            session_dir, metadata = self._get_live_session(dataset_id)
            dataset_path = self._dataset_path(session_dir, metadata)
            chosen = file_format or (
                metadata.file_type if metadata.file_type in ("csv", "xlsx") else "csv"
            )
            if metadata.file_type == chosen:
                if (
                    dataset_path.stat().st_size
                    > self._settings.max_upload_size_bytes
                ):
                    raise DatasetStorageError("Stored dataset size is invalid.")
                return dataset_path.read_bytes(), metadata, chosen

            # ``load_dataset`` returns a new frame read from the stored file and
            # validates it against this metadata. Neither object is shared with
            # another caller, so both remain a safe snapshot after unlock.
            frame = self.load_dataset(dataset_id)

        # No store lock is held from here on: workbook allocation and CSV
        # serialization must not block uploads, previews, analyses, or cleanup.
        if chosen == "csv":
            data = frame.to_csv(index=False).encode("utf-8")
        else:
            cell_count = metadata.row_count * metadata.column_count
            max_export_cells = (
                self._settings.max_upload_size_bytes
                // _XLSX_BYTES_PER_CELL_ESTIMATE
            )
            if cell_count > max_export_cells:
                raise DatasetExportTooLargeError(
                    "The exported dataset exceeds the configured size limit."
                )
            buffer = io.BytesIO()
            try:
                frame.to_excel(
                    buffer,
                    index=False,
                    engine="openpyxl",
                    engine_kwargs={"write_only": True},
                )
                data = buffer.getvalue()
            finally:
                buffer.close()
        if len(data) > self._settings.max_upload_size_bytes:
            raise DatasetExportTooLargeError(
                "The exported dataset exceeds the configured size limit."
            )
        return data, metadata, chosen

    def persist_prepared_dataset(
        self,
        source_dataset_id: str,
        frame: pd.DataFrame,
        *,
        operation_id: str,
        plan_hash: str,
        effects: Sequence[PreparationEffectMetadata],
    ) -> tuple[DatasetMetadata, bool]:
        """Store ``frame`` as a new immutable version of ``source_dataset_id``.

        Returns the version metadata and whether this call created it. The
        idempotency lookup and the write share one lock, so two concurrent
        requests carrying the same operation identifier produce exactly one
        dataset and one replay.

        If a previous attempt stored a version but stopped before recording it,
        that version is adopted instead of creating a second one.

        The source is only read. A failure removes the directory this call
        created, so a partial version can never be observed.
        """

        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame")

        with self._lock:
            self._ensure_safe_root()
            self.cleanup_expired()
            _, source = self._get_live_session(source_dataset_id)

            index = self._read_operations()
            for record in index.operations:
                if record.operation_id == operation_id:
                    return self._replay_operation(
                        record, source_dataset_id, plan_hash
                    )

            # A crash can leave a fully written version with no index record.
            # Adopt it before creating anything, so a retry never duplicates.
            adopted = self._reconcile_orphan(
                source_dataset_id, operation_id, plan_hash
            )
            if adopted is not None:
                self._record_operation(
                    index,
                    PreparationOperationRecord(
                        operation_id=operation_id,
                        source_dataset_id=source.dataset_id,
                        plan_hash=plan_hash,
                        derived_dataset_id=adopted.dataset_id,
                        created_at=adopted.created_at,
                    ),
                )
                return adopted, False

            active_sessions, storage_bytes = self._storage_usage()
            if active_sessions >= self._settings.max_active_dataset_sessions:
                raise DatasetCapacityError(
                    "Temporary dataset session capacity has been reached."
                )

            dataset_id = uuid4().hex
            session_dir = self._root / dataset_id
            created_directory = False
            try:
                session_dir.mkdir(mode=0o700)
                created_directory = True

                # CSV is compact and already the project's convention, but it
                # cannot carry a type or an empty string. Only a frame that
                # would lose information there is written as typed JSON.
                csv_safe = _is_csv_safe(frame)
                file_type = "csv" if csv_safe else "json"

                staged = session_dir / "upload.tmp"
                if csv_safe:
                    frame.to_csv(staged, index=False, encoding="utf-8")
                else:
                    self._write_typed_dataset(staged, frame)
                size = staged.stat().st_size
                if size > self._settings.max_upload_size_bytes:
                    raise UploadTooLargeError(
                        "The prepared dataset exceeds the configured size limit."
                    )
                if storage_bytes + size > self._settings.max_dataset_storage_bytes:
                    raise DatasetCapacityError(
                        "Temporary dataset storage capacity has been reached."
                    )
                staged.replace(session_dir / f"dataset.{file_type}")

                now = self._now()
                metadata = DatasetMetadata(
                    dataset_id=dataset_id,
                    filename=_derived_filename(source.filename, file_type),
                    file_type=file_type,
                    row_count=int(len(frame.index)),
                    column_count=int(frame.shape[1]),
                    columns=[
                        DatasetColumnMetadata(name=str(name), dtype=str(dtype))
                        for name, dtype in zip(
                            frame.columns, frame.dtypes, strict=True
                        )
                    ],
                    created_at=now,
                    expires_at=now
                    + timedelta(
                        seconds=self._settings.dataset_session_ttl_seconds
                    ),
                    parent_dataset_id=source.dataset_id,
                    plan_hash=plan_hash,
                    operation_id=operation_id,
                    preparation_effects=list(effects),
                    column_types=[
                        _column_type_spec(dtype) for dtype in frame.dtypes
                    ],
                )
                self._write_metadata(session_dir, metadata)
                self._record_operation(
                    index,
                    PreparationOperationRecord(
                        operation_id=operation_id,
                        source_dataset_id=source.dataset_id,
                        plan_hash=plan_hash,
                        derived_dataset_id=dataset_id,
                        created_at=now,
                    ),
                )
                return metadata, True
            except DataPilotError:
                if created_directory:
                    self._remove_session_dir(session_dir)
                raise
            except Exception as exc:
                if created_directory:
                    self._remove_session_dir(session_dir)
                logger.error("A prepared dataset could not be stored.")
                raise DatasetStorageError(
                    "The prepared dataset could not be stored."
                ) from exc

    def list_versions(
        self, dataset_id: str
    ) -> tuple[tuple[DatasetMetadata, ...], bool]:
        """Return this dataset's version chain, oldest first.

        The second value is ``False`` when the walk stopped before reaching an
        uploaded source, because an ancestor expired or the chain is corrupt.
        """

        with self._lock:
            _, first = self._get_live_session(dataset_id)
            chain = [first]
            seen = {first.dataset_id}
            complete = True
            current = first.parent_dataset_id
            while current is not None:
                if current in seen or len(chain) >= _MAX_VERSION_DEPTH:
                    complete = False
                    break
                seen.add(current)
                try:
                    _, metadata = self._get_live_session(current)
                except DatasetNotFoundError:
                    complete = False
                    break
                chain.append(metadata)
                current = metadata.parent_dataset_id
            return tuple(reversed(chain)), complete

    def _replay_operation(
        self,
        record: PreparationOperationRecord,
        source_dataset_id: str,
        plan_hash: str,
    ) -> tuple[DatasetMetadata, bool]:
        """Return the version this operation already produced, or refuse."""

        if record.source_dataset_id != source_dataset_id:
            raise PreparationConflictError(
                "This operation identifier belongs to a different dataset."
            )
        if record.plan_hash != plan_hash:
            raise PreparationConflictError(
                "This operation identifier belongs to a different plan."
            )
        try:
            _, metadata = self._get_live_session(record.derived_dataset_id)
        except DatasetNotFoundError:
            # Reporting success here would hand back an identifier that no
            # longer resolves, so an expired result is a conflict.
            raise PreparationConflictError(
                "The result of this operation is no longer available."
            ) from None
        return metadata, False

    def _record_operation(
        self,
        index: PreparationOperationIndex,
        record: PreparationOperationRecord,
    ) -> None:
        """Append an accepted operation identifier, never forgetting one.

        An accepted identifier stays protected for the life of the store. When
        the index is full this fails explicitly instead of dropping an old
        record, because forgetting one would let it be reused for a different
        result.
        """

        operations = [
            existing
            for existing in index.operations
            if existing.operation_id != record.operation_id
        ]
        operations.append(record)
        if len(operations) > _MAX_OPERATION_RECORDS:
            raise PreparationConflictError(
                "The preparation operation limit has been reached."
            )
        self._write_operations(PreparationOperationIndex(operations=operations))

    def _reconcile_orphan(
        self,
        source_dataset_id: str,
        operation_id: str,
        plan_hash: str,
    ) -> DatasetMetadata | None:
        """Find a version a previous attempt wrote but never recorded.

        A crash between the metadata write and the index write leaves a valid
        version with no record. Adopting it makes the retry idempotent. A
        directory is only adopted when its metadata matches the operation, the
        source, and the plan, and the stored dataset actually loads.

        More than one readable match means the store cannot say which version
        the operation produced. That is refused rather than guessed: picking one
        would leave the other orphaned and silently choose a result.
        """

        try:
            entries = tuple(self._root.iterdir())
        except OSError as exc:
            raise DatasetStorageError("Dataset storage is unavailable.") from exc

        candidates: list[DatasetMetadata] = []
        for session_dir in entries:
            if session_dir.name == source_dataset_id:
                continue
            if not self._is_safe_session_directory(session_dir):
                continue
            if not self._has_only_managed_contents(session_dir):
                continue
            try:
                metadata = self._read_metadata(session_dir)
            except (OSError, ValueError, ValidationError, DatasetStorageError):
                # An incomplete or malformed directory is never adopted.
                continue
            if (
                metadata.operation_id == operation_id
                and metadata.parent_dataset_id == source_dataset_id
                and metadata.plan_hash == plan_hash
            ):
                candidates.append(metadata)

        # An unreadable candidate is not a match, so it never blocks adoption.
        readable = [
            metadata
            for metadata in candidates
            if self._is_readable(metadata.dataset_id)
        ]
        if not readable:
            return None
        if len(readable) > 1:
            # Nothing is adopted, deleted, rewritten, or recorded here.
            raise PreparationConflictError(
                "More than one stored version matches this operation; "
                "the store must be resolved before it can be applied again."
            )
        return readable[0]

    def _is_readable(self, dataset_id: str) -> bool:
        """Whether a stored version can be loaded end to end."""

        try:
            self.load_dataset(dataset_id)
        except (DataPilotError, OSError, ValueError, ValidationError):
            return False
        return True

    def _read_operations(self) -> PreparationOperationIndex:
        path = self._root / _OPERATIONS_FILENAME
        if path.is_symlink() or self._is_junction(path):
            raise DatasetStorageError("The preparation index is unavailable.")
        if not path.exists():
            return PreparationOperationIndex(operations=[])
        try:
            if path.stat().st_size > _MAX_METADATA_BYTES:
                raise ValueError("preparation index is too large")
            return PreparationOperationIndex.model_validate_json(path.read_bytes())
        except (OSError, ValueError, ValidationError) as exc:
            # Failing closed matters here: an unreadable index cannot prove an
            # operation identifier is unused, and guessing would duplicate.
            logger.error("The preparation index could not be read.")
            raise DatasetStorageError(
                "The preparation index is unavailable."
            ) from exc

    def _write_operations(self, index: PreparationOperationIndex) -> None:
        staged = self._root / _OPERATIONS_TMP_FILENAME
        try:
            with staged.open("w", encoding="utf-8") as target:
                target.write(index.model_dump_json())
            staged.replace(self._root / _OPERATIONS_FILENAME)
        except OSError as exc:
            raise DatasetStorageError(
                "The preparation index could not be stored."
            ) from exc

    def _write_metadata(self, session_dir: Path, metadata: DatasetMetadata) -> None:
        staged = session_dir / "metadata.tmp"
        with staged.open("w", encoding="utf-8") as target:
            target.write(metadata.model_dump_json())
        staged.replace(session_dir / "metadata.json")

    def _restore_column_types(
        self,
        frame: pd.DataFrame,
        metadata: DatasetMetadata,
    ) -> pd.DataFrame:
        """Reapply the exact types a prepared version was written with.

        A stored version records a full type specification, so a categorical
        keeps its unused categories and its ordering. A type that cannot be
        rebuilt is an error: serving the column as something else would be a
        silent, lossy conversion.
        """

        specs = metadata.column_types
        if specs is None and metadata.column_kinds is not None:
            # Read-only support for metadata written before the explicit type
            # specification existed. The file is never rewritten.
            specs = [_legacy_type_spec(kind) for kind in metadata.column_kinds]
        if not specs:
            return frame
        if len(specs) != len(frame.columns):
            raise DatasetStorageError("Stored dataset types are unavailable.")
        for name, spec in zip(frame.columns, specs, strict=True):
            try:
                if spec.dtype == "category":
                    dtype: Any = pd.CategoricalDtype(
                        categories=_category_index(spec),
                        ordered=bool(spec.ordered),
                    )
                else:
                    dtype = spec.dtype
                frame[name] = frame[name].astype(dtype)
            except (TypeError, ValueError) as exc:
                logger.warning("A stored dataset column type could not be restored.")
                raise DatasetStorageError(
                    "Stored dataset types are unavailable."
                ) from exc
        return frame

    def _write_typed_dataset(self, path: Path, frame: pd.DataFrame) -> None:
        """Write a frame as typed JSON, preserving every value exactly."""

        payload = {
            "version": _TYPED_FORMAT_VERSION,
            "columns": [str(name) for name in frame.columns],
            "rows": [
                [_encode_cell(value) for value in row]
                for row in frame.itertuples(index=False, name=None)
            ],
        }
        try:
            with path.open("w", encoding="utf-8") as target:
                json.dump(
                    payload,
                    target,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                )
        except OSError as exc:
            raise DatasetStorageError("The prepared dataset could not be stored.") from exc

    def _read_typed_dataset(
        self, path: Path, metadata: DatasetMetadata
    ) -> pd.DataFrame:
        """Read a typed JSON dataset, validating it against its metadata."""

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DatasetStorageError("Stored dataset is unavailable.") from exc
        if not isinstance(payload, dict) or payload.get("version") != _TYPED_FORMAT_VERSION:
            raise DatasetStorageError("Stored dataset is unavailable.")
        columns = payload.get("columns")
        rows = payload.get("rows")
        if not isinstance(columns, list) or not isinstance(rows, list):
            raise DatasetStorageError("Stored dataset is unavailable.")
        names = [str(name) for name in columns]
        if names != [column.name for column in metadata.columns]:
            raise DatasetStorageError("Stored dataset is unavailable.")
        if not rows or any(not isinstance(row, list) or len(row) != len(names) for row in rows):
            raise DatasetStorageError("Stored dataset is unavailable.")
        decoded = [[_decode_cell(value) for value in row] for row in rows]
        return pd.DataFrame(decoded, columns=names, dtype=object)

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
