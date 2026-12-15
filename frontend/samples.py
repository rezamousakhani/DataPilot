"""Curated sample datasets and guided questions for the demo workspace.

The three sample files live in the repository ``samples/`` directory. They are
synthetic, deterministic, and loaded through the same ``POST /datasets`` upload
path as a user's own file — there is no separate sample-storage mechanism.

Every sample question carries an explicit, validated deterministic analysis
plan that is sent to ``POST /datasets/{id}/analysis``. The plan uses only the
existing analysis vocabulary (no new operators), and a test executes every
plan against the real backend to prove the question is genuinely supported.

This module is pure data: no Streamlit, no HTTP, no backend imports.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Root-level ``samples/`` directory, resolved from this module's location so
#: the frontend works regardless of the process working directory.
SAMPLES_DIR = Path(__file__).resolve().parents[1] / "samples"


@dataclass(frozen=True, slots=True)
class SampleQuestion:
    """One guided question and the deterministic plan that answers it."""

    text: str
    plan: dict[str, Any]

    def plan_payload(self) -> dict[str, Any]:
        """Return a fresh copy of the plan so a caller cannot mutate ours."""

        return copy.deepcopy(self.plan)


@dataclass(frozen=True, slots=True)
class SampleDataset:
    """One curated sample file and its guided questions."""

    sample_id: str
    title: str
    description: str
    filename: str
    questions: tuple[SampleQuestion, ...]

    def content(self) -> bytes:
        """Read the sample file exactly as it would be uploaded by a user."""

        return (SAMPLES_DIR / self.filename).read_bytes()


SAMPLE_DATASETS: tuple[SampleDataset, ...] = (
    SampleDataset(
        sample_id="retail_sales",
        title="Retail Sales",
        description=(
            "182 order lines across four regions and four product categories, "
            "with missing discounts and segments plus two duplicate rows."
        ),
        filename="retail_sales.csv",
        questions=(
            SampleQuestion(
                text="What is the total sales amount by region?",
                plan={
                    "operation": "group_by",
                    "group_by": ["region"],
                    "aggregations": [{"function": "sum", "column": "sales_amount"}],
                    "sort": [{"column": "sum_sales_amount", "direction": "desc"}],
                    "limit": 10,
                },
            ),
            SampleQuestion(
                text="Which categories have the highest total sales?",
                plan={
                    "operation": "top_n",
                    "group_by": ["category"],
                    "aggregations": [{"function": "sum", "column": "sales_amount"}],
                    "sort": [{"column": "sum_sales_amount", "direction": "desc"}],
                    "limit": 5,
                },
            ),
            SampleQuestion(
                text="How did monthly sales change over the year?",
                plan={
                    "operation": "group_by",
                    "date_grouping": {
                        "column": "order_date",
                        "granularity": "month",
                    },
                    "aggregations": [{"function": "sum", "column": "sales_amount"}],
                    "sort": [{"column": "order_date_month", "direction": "asc"}],
                    "limit": 12,
                },
            ),
            SampleQuestion(
                text=(
                    "What is the average sales amount by channel for returned "
                    "orders?"
                ),
                plan={
                    "operation": "group_by",
                    "group_by": ["channel"],
                    "aggregations": [
                        {"function": "average", "column": "sales_amount"}
                    ],
                    "filters": [
                        {"column": "returned", "operator": "eq", "value": True}
                    ],
                    "sort": [
                        {"column": "average_sales_amount", "direction": "desc"}
                    ],
                    "limit": 10,
                },
            ),
            SampleQuestion(
                text="How many orders are in the dataset?",
                plan={"operation": "count_rows"},
            ),
            SampleQuestion(
                text="Which columns have missing values?",
                plan={"operation": "missing_values"},
            ),
        ),
    ),
    SampleDataset(
        sample_id="ecommerce_customers",
        title="E-commerce Customers",
        description=(
            "152 customers across six countries with lifetime value, session "
            "and churn-risk measures, plus missing values and two duplicate rows."
        ),
        filename="ecommerce_customers.csv",
        questions=(
            SampleQuestion(
                text="What is the average lifetime value by segment?",
                plan={
                    "operation": "group_by",
                    "group_by": ["segment"],
                    "aggregations": [
                        {"function": "average", "column": "lifetime_value"}
                    ],
                    "sort": [
                        {"column": "average_lifetime_value", "direction": "desc"}
                    ],
                    "limit": 10,
                },
            ),
            SampleQuestion(
                text="Which 5 countries have the most customers?",
                plan={
                    "operation": "top_n",
                    "group_by": ["country"],
                    "aggregations": [{"function": "count", "column": None}],
                    "sort": [{"column": "count", "direction": "desc"}],
                    "limit": 5,
                },
            ),
            SampleQuestion(
                text="How many customers signed up each month?",
                plan={
                    "operation": "group_by",
                    "date_grouping": {
                        "column": "signup_date",
                        "granularity": "month",
                    },
                    "aggregations": [{"function": "count", "column": None}],
                    "sort": [{"column": "signup_date_month", "direction": "asc"}],
                    "limit": 12,
                },
            ),
            SampleQuestion(
                text=(
                    "What is the average lifetime value for active Enterprise "
                    "customers?"
                ),
                plan={
                    "operation": "average",
                    "column": "lifetime_value",
                    "filters": [
                        {
                            "column": "segment",
                            "operator": "eq",
                            "value": "Enterprise",
                        },
                        {"column": "is_active", "operator": "eq", "value": True},
                    ],
                },
            ),
            SampleQuestion(
                text="How many distinct countries do customers come from?",
                plan={"operation": "count_distinct", "column": "country"},
            ),
            SampleQuestion(
                text="Which columns have missing values?",
                plan={"operation": "missing_values"},
            ),
        ),
    ),
    SampleDataset(
        sample_id="support_operations",
        title="Support Operations",
        description=(
            "162 support tickets across four teams with resolution time, "
            "satisfaction and priority measures, including open-ticket gaps and "
            "two duplicate rows."
        ),
        filename="support_operations.csv",
        questions=(
            SampleQuestion(
                text="What is the average resolution time by team?",
                plan={
                    "operation": "group_by",
                    "group_by": ["team"],
                    "aggregations": [
                        {"function": "average", "column": "resolution_hours"}
                    ],
                    "sort": [
                        {
                            "column": "average_resolution_hours",
                            "direction": "desc",
                        }
                    ],
                    "limit": 10,
                },
            ),
            SampleQuestion(
                text="Which 3 teams handle the most tickets?",
                plan={
                    "operation": "top_n",
                    "group_by": ["team"],
                    "aggregations": [{"function": "count", "column": None}],
                    "sort": [{"column": "count", "direction": "desc"}],
                    "limit": 3,
                },
            ),
            SampleQuestion(
                text="How many tickets were created each month?",
                plan={
                    "operation": "group_by",
                    "date_grouping": {
                        "column": "created_date",
                        "granularity": "month",
                    },
                    "aggregations": [{"function": "count", "column": None}],
                    "sort": [{"column": "created_date_month", "direction": "asc"}],
                    "limit": 12,
                },
            ),
            SampleQuestion(
                text="What is the average satisfaction for High priority tickets?",
                plan={
                    "operation": "average",
                    "column": "satisfaction",
                    "filters": [
                        {"column": "priority", "operator": "eq", "value": "High"}
                    ],
                },
            ),
            SampleQuestion(
                text="How many tickets were reopened?",
                plan={
                    "operation": "count_rows",
                    "filters": [
                        {"column": "reopened", "operator": "eq", "value": True}
                    ],
                },
            ),
            SampleQuestion(
                text="Which columns have missing values?",
                plan={"operation": "missing_values"},
            ),
        ),
    ),
)

_BY_ID: dict[str, SampleDataset] = {
    sample.sample_id: sample for sample in SAMPLE_DATASETS
}


def get_sample(sample_id: str | None) -> SampleDataset | None:
    """Return the sample with ``sample_id``, or ``None``."""

    if not isinstance(sample_id, str):
        return None
    return _BY_ID.get(sample_id)


__all__ = [
    "SAMPLES_DIR",
    "SAMPLE_DATASETS",
    "SampleDataset",
    "SampleQuestion",
    "get_sample",
]
