"""Strict, bounded multi-step analysis pipeline contracts and validation.

A pipeline is an ordered list of existing :class:`AnalysisPlan` steps. Each
step reads either the original dataset (``input="dataset"``) or the bounded
output of an earlier step. There is no expression language, no arbitrary SQL,
and no free-form dependency graph: a step can only reference an earlier step,
so cycles and forward references are structurally impossible once validated.

All shape validation lives here and in :mod:`datapilot.analysis.plan`. The
dataset-aware validation in this module derives each step's exact output schema
and validates the next step against that schema *before* execution starts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from datapilot.analysis.plan import (
    MAX_PIPELINE_STEPS,
    AnalysisPlan,
)
from datapilot.analysis.validation import (
    ColumnInfo,
    output_columns_for_plan,
    validate_plan,
)
from datapilot.core.errors import InvalidAnalysisPlanError

DATASET_SOURCE = "dataset"

StepId = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=32,
        pattern=r"^[a-z][a-z0-9_]*$",
    ),
]


class PipelineStep(BaseModel):
    """One bounded step reading the dataset or an earlier step's result."""

    model_config = ConfigDict(extra="forbid", strict=True)

    id: StepId
    input: StepId = DATASET_SOURCE
    plan: AnalysisPlan

    @model_validator(mode="after")
    def check_reserved_id(self) -> PipelineStep:
        if self.id == DATASET_SOURCE:
            raise ValueError(f"step id '{DATASET_SOURCE}' is reserved")
        return self


class AnalysisPipeline(BaseModel):
    """A bounded, strictly validated sequence of dependent analysis steps."""

    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal[1] = 1
    steps: list[PipelineStep] = Field(
        min_length=1, max_length=MAX_PIPELINE_STEPS
    )

    @model_validator(mode="after")
    def check_dependencies(self) -> AnalysisPipeline:
        seen: set[str] = set()
        for step in self.steps:
            if step.id in seen:
                raise ValueError(f"step id '{step.id}' is repeated")
            if step.input != DATASET_SOURCE and step.input not in seen:
                raise ValueError(
                    f"step '{step.id}' references unavailable input "
                    f"'{step.input}'; inputs must be '{DATASET_SOURCE}' or an "
                    "earlier step id"
                )
            seen.add(step.id)
        return self


@dataclass(frozen=True, slots=True)
class ValidatedPipelineStep:
    """One step plus the exact input and output schemas it was validated with."""

    step: PipelineStep
    input_columns: tuple[ColumnInfo, ...]
    output_columns: tuple[ColumnInfo, ...]


def validate_pipeline(
    pipeline: AnalysisPipeline,
    columns: Sequence[ColumnInfo],
) -> tuple[ValidatedPipelineStep, ...]:
    """Validate every step against its declared input schema before execution."""

    schemas: dict[str, tuple[ColumnInfo, ...]] = {
        DATASET_SOURCE: tuple(columns)
    }
    validated: list[ValidatedPipelineStep] = []
    for step in pipeline.steps:
        input_columns = schemas.get(step.input)
        if input_columns is None:
            raise InvalidAnalysisPlanError(
                f"Step '{step.id}' references unavailable input '{step.input}'."
            )
        try:
            validate_plan(step.plan, input_columns)
            output_columns = output_columns_for_plan(step.plan, input_columns)
        except InvalidAnalysisPlanError as error:
            raise InvalidAnalysisPlanError(
                f"Step '{step.id}': {error.message}"
            ) from None
        schemas[step.id] = output_columns
        validated.append(
            ValidatedPipelineStep(
                step=step,
                input_columns=input_columns,
                output_columns=output_columns,
            )
        )
    return tuple(validated)


__all__ = [
    "AnalysisPipeline",
    "DATASET_SOURCE",
    "PipelineStep",
    "ValidatedPipelineStep",
    "validate_pipeline",
]
