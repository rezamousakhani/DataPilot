"""Curated sample datasets and their guided deterministic plans.

Every plan is executed against the real backend: the sample files are uploaded
through ``POST /datasets`` and each question's plan is sent to
``POST /datasets/{id}/analysis``. A question is only useful if it can actually
run, so this suite proves that rather than trusting the definitions.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from datapilot.api.app import create_app
from datapilot.core.settings import Settings
from frontend import samples
from frontend.api_client import DeterministicAnalysis
from frontend.charts import plan_chart


def _app(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        dataset_storage_dir=tmp_path / "sessions",
    )
    return create_app(settings)


def _upload_sample(client: TestClient, sample: samples.SampleDataset):
    response = client.post(
        "/datasets",
        files={"file": (sample.filename, sample.content(), "text/csv")},
    )
    assert response.status_code == 201, response.text
    return response.json()


# ---------------------------------------------------------------------------
# Definitions
# ---------------------------------------------------------------------------


def test_three_expected_samples_are_defined() -> None:
    assert [sample.sample_id for sample in samples.SAMPLE_DATASETS] == [
        "retail_sales",
        "ecommerce_customers",
        "support_operations",
    ]
    assert [sample.title for sample in samples.SAMPLE_DATASETS] == [
        "Retail Sales",
        "E-commerce Customers",
        "Support Operations",
    ]
    for sample in samples.SAMPLE_DATASETS:
        assert sample.description.strip()
        assert sample.filename.endswith(".csv")
        assert samples.get_sample(sample.sample_id) is sample


def test_every_sample_file_exists_and_is_stable() -> None:
    for sample in samples.SAMPLE_DATASETS:
        path = samples.SAMPLES_DIR / sample.filename
        assert path.is_file(), path
        first = sample.content()
        second = sample.content()
        assert first == second
        assert len(first) > 1000
        assert b"\r\n" not in first


def test_sample_lookup_rejects_unknown_and_malformed_ids() -> None:
    assert samples.get_sample("missing") is None
    assert samples.get_sample(None) is None
    assert samples.get_sample(123) is None  # type: ignore[arg-type]


def test_every_sample_has_unique_guided_questions() -> None:
    for sample in samples.SAMPLE_DATASETS:
        assert len(sample.questions) >= 4
        texts = [question.text for question in sample.questions]
        assert len(set(texts)) == len(texts)
        for question in sample.questions:
            assert question.text.strip().endswith("?")
            assert question.plan


def test_plan_payload_returns_an_independent_copy() -> None:
    question = samples.SAMPLE_DATASETS[0].questions[0]
    first = question.plan_payload()
    first["operation"] = "mutated"
    first["group_by"].append("injected")

    second = question.plan_payload()
    assert second["operation"] != "mutated"
    assert "injected" not in second["group_by"]


# ---------------------------------------------------------------------------
# Real ingestion and real execution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "rows", "duplicates"),
    [
        ("retail_sales.csv", 182, 2),
        ("ecommerce_customers.csv", 152, 2),
        ("support_operations.csv", 162, 2),
    ],
)
def test_sample_loads_through_the_normal_upload_path(
    tmp_path: Path,
    filename: str,
    rows: int,
    duplicates: int,
) -> None:
    sample = next(
        item for item in samples.SAMPLE_DATASETS if item.filename == filename
    )
    with TestClient(_app(tmp_path)) as client:
        metadata = _upload_sample(client, sample)
        assert metadata["filename"] == filename
        assert metadata["row_count"] == rows
        assert metadata["file_type"] == "csv"

        quality = client.get(
            f"/datasets/{metadata['dataset_id']}/quality"
        ).json()
        assert quality["duplicates"]["duplicate_rows"] == duplicates
        assert quality["missing"]["missing_cells"] > 0
        assert quality["correlation"]["available"] is True

        schema = client.get(
            f"/datasets/{metadata['dataset_id']}/schema"
        ).json()
        kinds = {column["name"]: column["kind"] for column in schema["columns"]}
        assert "datetime" in kinds.values()
        assert "numeric" in kinds.values()
        assert "string" in kinds.values()
        assert "boolean" in kinds.values()


@pytest.mark.parametrize(
    "sample_id",
    [sample.sample_id for sample in samples.SAMPLE_DATASETS],
)
def test_every_guided_question_executes_and_parses(
    tmp_path: Path,
    sample_id: str,
) -> None:
    sample = samples.get_sample(sample_id)
    assert sample is not None
    charted = 0
    with TestClient(_app(tmp_path)) as client:
        metadata = _upload_sample(client, sample)
        dataset_id = metadata["dataset_id"]
        schema = client.get(f"/datasets/{dataset_id}/schema").json()
        kinds = {column["name"]: column["kind"] for column in schema["columns"]}

        for question in sample.questions:
            response = client.post(
                f"/datasets/{dataset_id}/analysis",
                json=question.plan_payload(),
            )
            assert response.status_code == 200, (question.text, response.text)
            payload = response.json()
            result = DeterministicAnalysis.from_payload(payload)
            assert result.dataset_id == dataset_id
            assert result.analysis.rows, question.text
            assert result.execution.sql.lstrip().upper().startswith(
                ("SELECT", "WITH")
            )
            assert result.execution.engine == "duckdb"
            if plan_chart(result.analysis, kinds).spec is not None:
                charted += 1

    assert charted >= 2, f"{sample_id} should chart at least two guided questions"


def test_support_resolution_hours_only_exist_for_closed_tickets() -> None:
    sample = samples.get_sample("support_operations")
    assert sample is not None

    reader = csv.DictReader(io.StringIO(sample.content().decode("utf-8")))
    rows = list(reader)
    non_closed = [row for row in rows if row["status"] != "Closed"]
    closed = [row for row in rows if row["status"] == "Closed"]

    assert non_closed and closed
    assert all(row["resolution_hours"] == "" for row in non_closed)
    assert all(row["resolution_hours"] for row in closed)
    # The two long escalations remain present as closed-ticket outliers.
    assert sum(
        1 for row in closed if float(row["resolution_hours"]) > 100
    ) == 2
