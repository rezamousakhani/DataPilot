"""Request and response models for dataset endpoints."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class ColumnMetadata(BaseModel):
    name: str
    data_type: str


class DatasetMetadataResponse(BaseModel):
    dataset_id: str
    filename: str
    file_type: str
    row_count: int
    column_count: int
    columns: list[ColumnMetadata]
    created_at: datetime
    expires_at: datetime


class DatasetPreviewResponse(BaseModel):
    dataset_id: str
    columns: list[str]
    rows: list[dict[str, Any]]
    returned_rows: int


class ColumnSchema(BaseModel):
    """A column's coarse analysis kind, used to build analysis plans."""

    name: str
    kind: Literal["numeric", "datetime", "boolean", "string"]


class DatasetSchemaResponse(BaseModel):
    dataset_id: str
    row_count: int
    columns: list[ColumnSchema]


class NumericStatistics(BaseModel):
    min: int | float | None
    max: int | float | None
    mean: int | float | None
    median: int | float | None
    standard_deviation: int | float | None


class FrequentValue(BaseModel):
    value: Any
    count: int


class CategoricalStatistics(BaseModel):
    unique_count: int
    most_frequent_values: list[FrequentValue]


class OutlierSummary(BaseModel):
    count: int
    lower_bound: int | float | None
    upper_bound: int | float | None


class ColumnProfile(BaseModel):
    name: str
    data_type: str
    missing_count: int
    missing_percentage: float
    date_detected: bool
    numeric_statistics: NumericStatistics | None
    categorical_statistics: CategoricalStatistics | None
    outlier_summary: OutlierSummary | None


class DatasetProfileResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    row_count: int
    column_count: int
    duplicate_row_count: int
    columns: list[ColumnProfile]
    correlation_matrix: dict[str, dict[str, float | None]]
