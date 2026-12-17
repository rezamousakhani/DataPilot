"""Deterministic report composition from one dataset snapshot.

The composer is the backend core for Phase 9. It loads a dataset frame once,
reuses existing verified services, and returns a bounded privacy-safe report
model. It does not render PDF, call an API, touch the frontend, or write data.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import datapilot
from datapilot.ai.insight_narrative import InsightNarrativeService
from datapilot.analysis.engine import AnalysisEngine
from datapilot.analysis.pipeline import AnalysisPipeline
from datapilot.api.quality import MAX_CORRELATION_COLUMNS, build_dataset_quality
from datapilot.core.errors import AICapacityError, AIDisabledError
from datapilot.core.settings import Settings
from datapilot.data.profiling import (
    describe_columns,
    profile_dataset,
    select_numeric_columns,
)
from datapilot.data.session_store import DatasetSessionStore
from datapilot.insights import build_dataset_insights
from datapilot.reports.limits import DEFAULT_REPORT_LIMITS, ReportLimits
from datapilot.reports.projection import (
    compose_executive_summary,
    default_methodology,
    project_analysis,
    project_dataset,
    project_descriptive,
    project_insights,
    project_narrative,
    project_quality,
    safe_required,
    sanitize_insights_for_narrative,
)
from datapilot.schemas.ask import AskPlan
from datapilot.schemas.insights import DatasetInsightsResponse
from datapilot.schemas.reports import (
    ReportAnalysisRequest,
    ReportAppliedLimits,
    ReportMetadata,
    ReportModel,
    ReportNarrativeSection,
    ReportRequest,
    ReportSectionKey,
    ReportSectionState,
    ReportTruncationMetadata,
)


def _default_label(plan: Any, position: int) -> str:
    if isinstance(plan, AnalysisPipeline):
        operation = plan.steps[-1].plan.operation
        return f"Pipeline {position}: {operation}"
    return f"Analysis {position}: {plan.operation}"


def _set_section_state(
    model: ReportModel,
    section: ReportSectionKey,
    status: str,
    reason: str | None,
) -> None:
    for state in model.sections:
        if state.section == section:
            state.status = status
            state.reason = reason
            return


def _model_bytes(model: ReportModel) -> int:
    return len(model.model_dump_json().encode("utf-8"))


class ReportComposer:
    """Compose one bounded report model from one loaded dataset snapshot."""

    def __init__(
        self,
        settings: Settings,
        engine: AnalysisEngine,
        *,
        narrative_service: InsightNarrativeService | None = None,
        limits: ReportLimits = DEFAULT_REPORT_LIMITS,
    ) -> None:
        self._settings = settings
        self._engine = engine
        self._narrative_service = narrative_service
        self._limits = limits

    def compose(
        self,
        store: DatasetSessionStore,
        dataset_id: str,
        request: ReportRequest | None = None,
        *,
        generated_at: datetime | None = None,
    ) -> ReportModel:
        """Build the report model for ``dataset_id`` without mutating data."""

        request = request or ReportRequest()
        if len(request.analyses) > self._limits.max_analyses:
            raise ValueError("Too many analysis plans for one report.")
        if generated_at is None:
            generated_at = datetime.now(timezone.utc)
        if generated_at.tzinfo is None or generated_at.utcoffset() is None:
            raise ValueError("generated_at must be timezone-aware")

        # One metadata read and one frame load; the frame is reused for every
        # section, exactly like the analysis and insights paths.
        metadata = store.get_metadata(dataset_id)
        frame = store.load_dataset(dataset_id)

        columns = describe_columns(frame)
        profile = profile_dataset(
            frame,
            max_correlation_columns=MAX_CORRELATION_COLUMNS,
        )
        quality = build_dataset_quality(
            dataset_id,
            profile,
            numeric_columns_total=len(select_numeric_columns(frame).columns),
        )

        truncation = ReportTruncationMetadata(notes=[])
        dataset = project_dataset(
            metadata,
            columns,
            limits=self._limits,
            truncation=truncation,
        )

        quality_section = (
            project_quality(
                quality,
                limits=self._limits,
                truncation=truncation,
            )
            if request.include_data_quality
            else None
        )
        descriptive_section = (
            project_descriptive(
                quality,
                columns,
                limits=self._limits,
                truncation=truncation,
            )
            if request.include_descriptive_metrics
            else None
        )

        insights_response: DatasetInsightsResponse | None = None
        if request.include_insights or request.include_ai_narrative:
            insights_response = build_dataset_insights(
                frame,
                dataset_id=dataset_id,
                max_insights=self._limits.max_insights,
            )
        insights_section = (
            project_insights(
                insights_response,
                limits=self._limits,
                truncation=truncation,
                include_text_values=request.include_text_values,
            )
            if request.include_insights and insights_response is not None
            else None
        )

        analyses = [
            self._execute_analysis(
                dataset_id,
                frame,
                item,
                position,
                truncation,
                include_text_values=request.include_text_values,
            )
            for position, item in enumerate(request.analyses, start=1)
        ]

        narrative = self._compose_narrative(
            request,
            insights_response,
            truncation,
        )
        executive_summary = compose_executive_summary(
            metadata=metadata,
            quality=quality,
            insights=insights_response,
            analysis_count=len(analyses),
            limits=self._limits,
        )
        methodology = default_methodology(
            generated_at=generated_at,
            limits=self._limits,
            truncation=truncation,
            include_text_values=request.include_text_values,
        )

        filename = safe_required(metadata.filename, 255)
        model = ReportModel(
            metadata=ReportMetadata(
                generated_at=generated_at,
                application_name=safe_required(self._settings.app_name, 80),
                application_version=safe_required(datapilot.__version__, 32),
                title=safe_required(request.title or f"{filename} report", 160),
            ),
            dataset=dataset,
            executive_summary=executive_summary,
            data_quality=quality_section,
            descriptive_metrics=descriptive_section,
            analyses=analyses,
            insights=insights_section,
            narrative=narrative,
            methodology=methodology,
            sections=self._section_states(
                request,
                quality_section is not None,
                descriptive_section is not None,
                bool(analyses),
                insights_section is not None,
                narrative,
            ),
            truncation=truncation,
            limits=ReportAppliedLimits(
                max_analyses=self._limits.max_analyses,
                max_analysis_rows=self._limits.max_analysis_rows,
                max_insights=self._limits.max_insights,
                max_columns=self._limits.max_columns,
                max_table_rows=self._limits.max_table_rows,
                max_chart_points=self._limits.max_chart_points,
                max_text_chars=self._limits.max_text_chars,
                max_model_bytes=self._limits.max_model_bytes,
            ),
        )
        return self._enforce_model_size(model)

    def _execute_analysis(
        self,
        dataset_id: str,
        frame: Any,
        item: ReportAnalysisRequest,
        position: int,
        truncation: ReportTruncationMetadata,
        *,
        include_text_values: bool = False,
    ) -> Any:
        plan = item.plan
        if isinstance(plan, AnalysisPipeline):
            pipeline_result = self._engine.execute_pipeline(
                dataset_id,
                frame,
                plan,
            )
            result = pipeline_result.final_analysis_result(dataset_id)
            plan_summary = AskPlan.from_pipeline(plan)
            steps = pipeline_result.steps
        else:
            result = self._engine.execute(dataset_id, frame, plan)
            plan_summary = AskPlan.from_plan(plan)
            steps = ()
        return project_analysis(
            item.label,
            plan_summary,
            result,
            steps,
            limits=self._limits,
            fallback_label=_default_label(plan, position),
            truncation=truncation,
            include_text_values=include_text_values,
        )

    def _compose_narrative(
        self,
        request: ReportRequest,
        insights: DatasetInsightsResponse | None,
        truncation: ReportTruncationMetadata,
    ) -> ReportNarrativeSection:
        if not request.include_ai_narrative:
            return project_narrative(
                None,
                status="omitted",
                reason="not_requested",
                limits=self._limits,
                truncation=truncation,
                include_text_values=request.include_text_values,
            )
        if self._narrative_service is None or insights is None:
            reason = "ai_disabled" if self._narrative_service is None else "insights_not_included"
            return project_narrative(
                None,
                status="unavailable",
                reason=reason,
                limits=self._limits,
                truncation=truncation,
                include_text_values=request.include_text_values,
            )
        try:
            narrative = self._narrative_service.narrate(
                sanitize_insights_for_narrative(insights)
            )
        except AIDisabledError:
            return project_narrative(
                None,
                status="unavailable",
                reason="ai_disabled",
                limits=self._limits,
                truncation=truncation,
                include_text_values=request.include_text_values,
            )
        except AICapacityError:
            return project_narrative(
                None,
                status="unavailable",
                reason="ai_capacity_reached",
                limits=self._limits,
                truncation=truncation,
                include_text_values=request.include_text_values,
            )
        except Exception:
            # Provider failures are handled inside the narrative service as a
            # deterministic fallback. Any remaining failure must not leak text.
            return project_narrative(
                None,
                status="unavailable",
                reason="narrative_unavailable",
                limits=self._limits,
                truncation=truncation,
                include_text_values=request.include_text_values,
            )
        return project_narrative(
            narrative,
            status="included",
            reason=None,
            limits=self._limits,
            truncation=truncation,
            include_text_values=request.include_text_values,
        )

    @staticmethod
    def _section_states(
        request: ReportRequest,
        quality_included: bool,
        descriptive_included: bool,
        analyses_included: bool,
        insights_included: bool,
        narrative: ReportNarrativeSection,
    ) -> list[ReportSectionState]:
        states: list[tuple[ReportSectionKey, str, str | None]] = [
            ("dataset", "included", None),
            ("executive_summary", "included", None),
            (
                "data_quality",
                "included" if quality_included else "omitted",
                None if quality_included else "not_requested",
            ),
            (
                "descriptive_metrics",
                "included" if descriptive_included else "omitted",
                None if descriptive_included else "not_requested",
            ),
            (
                "analyses",
                "included" if analyses_included else "omitted",
                None if analyses_included else "no_analyses_requested",
            ),
            (
                "insights",
                "included" if insights_included else "omitted",
                None if insights_included else "not_requested",
            ),
            ("narrative", narrative.status, narrative.reason),
            ("methodology", "included", None),
        ]
        return [
            ReportSectionState(section=section, status=status, reason=reason)
            for section, status, reason in states
        ]

    def _enforce_model_size(self, model: ReportModel) -> ReportModel:
        """Trim optional report content deterministically to the byte limit."""

        model = model.model_copy(deep=True)
        if _model_bytes(model) <= self._limits.max_model_bytes:
            return model

        def note(message: str) -> None:
            if len(model.truncation.notes) < 20:
                model.truncation.notes.append(message)
            if len(model.methodology.limitations) < 30:
                model.methodology.limitations.append(message)

        model.truncation.model_truncated = True

        if _model_bytes(model) > self._limits.max_model_bytes and model.analyses:
            for analysis in model.analyses:
                if analysis.rows:
                    analysis.rows = []
                    analysis.rows_returned = 0
                    analysis.rows_truncated = True
                    model.truncation.analysis_rows_truncated = True
            note("Analysis rows were removed to fit the report size limit.")

        if _model_bytes(model) > self._limits.max_model_bytes and model.insights and model.insights.insights:
            model.insights.insights = []
            model.insights.insights_truncated = True
            model.truncation.insights_truncated = True
            note("Insight entries were removed to fit the report size limit.")

        if _model_bytes(model) > self._limits.max_model_bytes and model.data_quality is not None:
            model.data_quality.warnings = []
            model.data_quality.warnings_truncated = True
            model.truncation.quality_warnings_truncated = True
            note("Quality warnings were removed to fit the report size limit.")

        if _model_bytes(model) > self._limits.max_model_bytes and model.descriptive_metrics is not None:
            model.descriptive_metrics.correlation.strongest_pairs = []
            model.descriptive_metrics.correlation.pairs_truncated = True
            model.truncation.correlation_pairs_truncated = True
            note("Correlation highlights were removed to fit the report size limit.")

        if _model_bytes(model) > self._limits.max_model_bytes and model.analyses:
            model.analyses = []
            model.truncation.analyses_truncated = True
            _set_section_state(model, "analyses", "omitted", "report_model_size_limit")
            note("Analysis sections were removed to fit the report size limit.")

        if _model_bytes(model) > self._limits.max_model_bytes and model.narrative.status == "included":
            model.narrative = ReportNarrativeSection(
                status="unavailable",
                reason="report_model_size_limit",
                items=[],
                follow_up_questions=[],
            )
            model.truncation.narrative_truncated = True
            _set_section_state(model, "narrative", "unavailable", "report_model_size_limit")
            note("Narrative content was removed to fit the report size limit.")

        if _model_bytes(model) > self._limits.max_model_bytes and model.insights is not None:
            model.insights = None
            model.truncation.insights_truncated = True
            _set_section_state(model, "insights", "omitted", "report_model_size_limit")
            note("Insights were removed to fit the report size limit.")

        for section, field_name in (
            ("data_quality", "data_quality"),
            ("descriptive_metrics", "descriptive_metrics"),
        ):
            if _model_bytes(model) > self._limits.max_model_bytes and getattr(model, field_name) is not None:
                setattr(model, field_name, None)
                _set_section_state(model, section, "omitted", "report_model_size_limit")
                note(f"{field_name} was removed to fit the report size limit.")

        if _model_bytes(model) > self._limits.max_model_bytes:
            model.executive_summary.highlights = []
            model.executive_summary.text = "Verified dataset summary."
            model.methodology.methods = []
            model.methodology.limitations = []
            model.methodology.privacy_notes = []
            model.methodology.summary = "Bounded deterministic report."
            note("Report text was shortened to fit the report size limit.")

        if _model_bytes(model) > self._limits.max_model_bytes:
            raise ValueError("The report model exceeds the configured size limit.")
        return model


__all__ = ["ReportComposer"]
