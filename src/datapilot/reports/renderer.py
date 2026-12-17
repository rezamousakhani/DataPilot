"""Professional PDF rendering for the validated report model.

The renderer consumes only :class:`~datapilot.schemas.reports.ReportModel`.
It performs no dataset access, no statistics, no network calls, and no
filesystem writes; PDF bytes are produced in memory with ReportLab Platypus.
All text is escaped before entering ReportLab's paragraph markup, and bundled
Noto Sans fonts provide consistent Unicode typography.
"""

from __future__ import annotations

import io
import math
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Iterable, Sequence
from xml.sax.saxutils import escape

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    KeepTogether,
    LongTable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.flowables import HRFlowable

from datapilot.reports.limits import MAX_REPORT_PDF_BYTES
from datapilot.schemas.reports import (
    ReportAnalysisSection,
    ReportDataQualitySummary,
    ReportDescriptiveMetrics,
    ReportInsight,
    ReportInsightsSection,
    ReportModel,
)

PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN_X = 46
MARGIN_TOP = 62
MARGIN_BOTTOM = 52
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN_X

NAVY = colors.HexColor("#10233F")
NAVY_SOFT = colors.HexColor("#1B365D")
SLATE = colors.HexColor("#475569")
MUTED = colors.HexColor("#64748B")
INK = colors.HexColor("#0F172A")
BORDER = colors.HexColor("#CBD5E1")
LIGHT_ROW = colors.HexColor("#F8FAFC")
LIGHT_PANEL = colors.HexColor("#F1F5F9")
COVER_BG = colors.HexColor("#F7F5F1")
ACCENT = colors.HexColor("#B08A5A")
WHITE = colors.white

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_FONT_REGULAR = _ASSETS_DIR / "NotoSans-Regular.ttf"
_FONT_BOLD = _ASSETS_DIR / "NotoSans-Bold.ttf"
_FONTS_LOCK = threading.Lock()
_FONTS_READY = False

_SECTION_LABELS = {
    "dataset": "Dataset overview",
    "executive_summary": "Executive summary",
    "data_quality": "Data quality",
    "descriptive_metrics": "Descriptive statistics",
    "analyses": "Analysis results",
    "insights": "Automatic insights",
    "narrative": "AI narrative",
    "methodology": "Methodology and limitations",
}


class ReportRenderError(Exception):
    """Raised when a report cannot be rendered within safe bounds."""


@dataclass(frozen=True, slots=True)
class RenderedReport:
    """The in-memory PDF plus metadata needed by a download response."""

    pdf_bytes: bytes
    filename: str
    page_count: int
    content_length: int
    content_type: str = "application/pdf"
    sections_rendered: tuple[str, ...] = ()


def _ensure_fonts() -> None:
    global _FONTS_READY
    if _FONTS_READY:
        return
    with _FONTS_LOCK:
        if _FONTS_READY:
            return
        if not _FONT_REGULAR.is_file() or not _FONT_BOLD.is_file():
            raise ReportRenderError("Report font assets are unavailable.")
        try:
            pdfmetrics.registerFont(TTFont("NotoSans", str(_FONT_REGULAR)))
            pdfmetrics.registerFont(TTFont("NotoSans-Bold", str(_FONT_BOLD)))
            pdfmetrics.registerFontFamily(
                "NotoSans",
                normal="NotoSans",
                bold="NotoSans-Bold",
                italic="NotoSans",
                boldItalic="NotoSans-Bold",
            )
        except Exception:
            raise ReportRenderError("Report fonts could not be registered.") from None
        _FONTS_READY = True


def _plain(value: object, limit: int | None = None) -> str:
    if value is None:
        return "—"
    text = str(value).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    cleaned = "".join(character if character.isprintable() else " " for character in text)
    cleaned = " ".join(cleaned.split()) or "—"
    if limit is not None and len(cleaned) > limit:
        cleaned = cleaned[: max(1, limit - 1)] + "…"
    return cleaned


def _escaped(value: object, *, fallback: str = "—") -> str:
    text = _plain(value)
    if text == "—":
        text = fallback
    return escape(text).replace('"', "&quot;")


def _fmt_int(value: int | None) -> str:
    return "—" if value is None else f"{value:,}"


def _fmt_number(value: int | float | None, decimals: int | None = None) -> str:
    if value is None or isinstance(value, bool):
        return "—"
    if isinstance(value, int):
        return f"{value:,}"
    if not isinstance(value, float) or not math.isfinite(value):
        return "—"
    if decimals is not None:
        return f"{value:,.{decimals}f}"
    if value == 0:
        return "0"
    if abs(value) >= 1_000_000_000 or (abs(value) > 0 and abs(value) < 0.0001):
        return f"{value:.6g}"
    rendered = f"{value:,.4f}".rstrip("0").rstrip(".")
    return rendered or "0"


def _fmt_pct(value: float | None) -> str:
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):.1f}%"


def _fmt_dt(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _safe_filename(report: ReportModel) -> str:
    source = report.dataset.filename or report.metadata.title or "datapilot"
    stem = source.replace("\\", "/").rsplit("/", 1)[-1]
    stem, dot, _suffix = stem.rpartition(".")
    if not dot or not stem:
        stem = stem or source
    cleaned = "".join(
        character if (character.isalnum() or character in "._-") else "_"
        for character in stem
    ).strip("._-")
    cleaned = cleaned[:80].rstrip("._-") or "datapilot"
    return f"{cleaned}-report.pdf"


class _NumberedCanvas(canvas.Canvas):
    """Canvas that draws a footer with the true total page count."""

    def __init__(self, *args: Any, footer_left: str = "", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []
        self._footer_left = footer_left

    def showPage(self) -> None:  # noqa: N802 - ReportLab API
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            if self._pageNumber > 1:
                self._draw_footer(total)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def _draw_footer(self, total: int) -> None:
        self.saveState()
        self.setStrokeColor(BORDER)
        self.setLineWidth(0.5)
        self.line(MARGIN_X, 36, PAGE_WIDTH - MARGIN_X, 36)
        self.setFont("NotoSans", 7.2)
        self.setFillColor(SLATE)
        self.drawString(MARGIN_X, 24, _plain(self._footer_left, 90))
        self.drawRightString(
            PAGE_WIDTH - MARGIN_X,
            24,
            f"Page {self._pageNumber} of {total}",
        )
        self.restoreState()


def _styles() -> dict[str, ParagraphStyle]:
    base = {"fontName": "NotoSans", "textColor": INK, "splitLongWords": 1}

    def style(name: str, **values: Any) -> ParagraphStyle:
        merged = dict(base)
        merged.update(values)
        return ParagraphStyle(name, **merged)

    return {
        "CoverKicker": style(
            "CoverKicker", fontName="NotoSans-Bold", fontSize=8.5, leading=11,
            textColor=ACCENT, spaceAfter=2,
        ),
        "CoverTitle": style(
            "CoverTitle", fontName="NotoSans-Bold", fontSize=27, leading=33,
            textColor=WHITE, spaceAfter=4,
        ),
        "CoverSubtitle": style(
            "CoverSubtitle", fontSize=12.5, leading=17,
            textColor=colors.HexColor("#DCE5F0"), spaceAfter=2,
        ),
        "CoverMeta": style(
            "CoverMeta", fontSize=8.5, leading=12,
            textColor=colors.HexColor("#B9C7D9"),
        ),
        "H1": style(
            "H1", fontName="NotoSans-Bold", fontSize=16, leading=20,
            spaceBefore=4, spaceAfter=1, keepWithNext=1,
        ),
        "H2": style(
            "H2", fontName="NotoSans-Bold", fontSize=11.5, leading=15,
            textColor=NAVY_SOFT, spaceBefore=8, spaceAfter=3, keepWithNext=1,
        ),
        "H3": style(
            "H3", fontName="NotoSans-Bold", fontSize=9.8, leading=13,
            textColor=NAVY, spaceBefore=5, spaceAfter=2, keepWithNext=1,
        ),
        "Body": style("Body", fontSize=9.2, leading=13.4, spaceAfter=5),
        "BodySmall": style("BodySmall", fontSize=8.2, leading=11.8, spaceAfter=4),
        "Muted": style(
            "Muted", fontSize=8.2, leading=11.5, textColor=MUTED, spaceAfter=4,
        ),
        "Caption": style(
            "Caption", fontSize=7.4, leading=10.2, textColor=MUTED, spaceAfter=3,
        ),
        "Bullet": style(
            "Bullet", fontSize=8.6, leading=12.2, leftIndent=11,
            bulletIndent=1, spaceAfter=2.5,
        ),
        "TableCell": style(
            "TableCell", fontSize=8, leading=10.4, wordWrap="CJK", spaceAfter=0,
        ),
        "TableCellRight": style(
            "TableCellRight", fontSize=8, leading=10.4, wordWrap="CJK",
            alignment=TA_RIGHT, spaceAfter=0,
        ),
        "TableHeader": style(
            "TableHeader", fontName="NotoSans-Bold", fontSize=7.8, leading=10,
            textColor=WHITE, wordWrap="CJK", spaceAfter=0,
        ),
        "TableHeaderRight": style(
            "TableHeaderRight", fontName="NotoSans-Bold", fontSize=7.8, leading=10,
            textColor=WHITE, wordWrap="CJK", alignment=TA_RIGHT, spaceAfter=0,
        ),
        "KpiLabel": style(
            "KpiLabel", fontName="NotoSans-Bold", fontSize=6.8, leading=9,
            textColor=SLATE, spaceAfter=2,
        ),
        "KpiValue": style(
            "KpiValue", fontName="NotoSans-Bold", fontSize=12.5, leading=15,
            textColor=NAVY, spaceAfter=0,
        ),
        "Notice": style(
            "Notice", fontSize=8.1, leading=11.4, textColor=SLATE, spaceAfter=0,
        ),
        "Quote": style(
            "Quote", fontSize=9.2, leading=13.5, textColor=NAVY_SOFT,
            leftIndent=8, spaceAfter=5,
        ),
    }


class ReportRenderer:
    """Render a validated :class:`ReportModel` to an in-memory PDF."""

    def __init__(self, *, max_pdf_bytes: int = MAX_REPORT_PDF_BYTES) -> None:
        if (
            not isinstance(max_pdf_bytes, int)
            or isinstance(max_pdf_bytes, bool)
            or max_pdf_bytes < 1
        ):
            raise ValueError("max_pdf_bytes must be a positive integer")
        self._max_pdf_bytes = max_pdf_bytes

    def render(self, report: ReportModel) -> RenderedReport:
        if not isinstance(report, ReportModel):
            raise ReportRenderError("The report model is invalid.")
        _ensure_fonts()
        styles = _styles()
        sections = self._sections_rendered(report)
        story = self.build_story(report)
        if not story:
            raise ReportRenderError("The report has no renderable content.")

        buffer = io.BytesIO()
        filename = _safe_filename(report)
        title = _plain(report.metadata.title, 160)
        author = _plain(report.metadata.application_name, 80)
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            leftMargin=MARGIN_X,
            rightMargin=MARGIN_X,
            topMargin=MARGIN_TOP,
            bottomMargin=MARGIN_BOTTOM,
            title=title,
            author=author,
            subject="Business analytics report",
            creator=f"{author} {report.metadata.application_version}",
        )
        doc.report_model = report  # type: ignore[attr-defined]
        footer_left = (
            f"{report.metadata.application_name} · {_plain(report.dataset.filename, 70)} · "
            f"{_fmt_dt(report.metadata.generated_at)}"
        )
        canvasmaker = partial(_NumberedCanvas, footer_left=footer_left)
        try:
            doc.build(
                story,
                onFirstPage=self._draw_cover_background,
                onLaterPages=self._draw_header,
                canvasmaker=canvasmaker,
            )
        except ReportRenderError:
            raise
        except Exception:
            raise ReportRenderError("The report could not be rendered.") from None

        pdf_bytes = buffer.getvalue()
        buffer.close()
        if not pdf_bytes.startswith(b"%PDF-"):
            raise ReportRenderError("The report renderer did not produce a PDF.")
        if len(pdf_bytes) > self._max_pdf_bytes:
            raise ReportRenderError("The generated PDF exceeds the configured size limit.")
        page_count = int(doc.page or 0)
        if page_count < 1:
            raise ReportRenderError("The report renderer produced no pages.")
        return RenderedReport(
            pdf_bytes=pdf_bytes,
            filename=filename,
            page_count=page_count,
            content_length=len(pdf_bytes),
            content_type="application/pdf",
            sections_rendered=sections,
        )

    # ------------------------------------------------------------------
    # Page decorations
    # ------------------------------------------------------------------

    def _draw_cover_background(self, canv: canvas.Canvas, _doc: Any) -> None:
        canv.saveState()
        canv.setFillColor(COVER_BG)
        canv.rect(0, 0, PAGE_WIDTH, PAGE_HEIGHT, fill=1, stroke=0)
        canv.setFillColor(NAVY)
        canv.rect(0, PAGE_HEIGHT - 260, PAGE_WIDTH, 260, fill=1, stroke=0)
        canv.setFillColor(ACCENT)
        canv.rect(0, PAGE_HEIGHT - 265, PAGE_WIDTH, 5, fill=1, stroke=0)
        canv.restoreState()

    def _draw_header(self, canv: canvas.Canvas, doc: Any) -> None:
        if canv.getPageNumber() <= 1:
            return
        report: ReportModel = doc.report_model  # type: ignore[attr-defined]
        canv.saveState()
        canv.setFont("NotoSans", 7.2)
        canv.setFillColor(SLATE)
        canv.drawString(MARGIN_X, PAGE_HEIGHT - 32, _plain(report.metadata.title, 70))
        canv.drawRightString(
            PAGE_WIDTH - MARGIN_X,
            PAGE_HEIGHT - 32,
            _plain(report.dataset.filename, 55),
        )
        canv.setStrokeColor(BORDER)
        canv.setLineWidth(0.5)
        canv.line(MARGIN_X, PAGE_HEIGHT - 39, PAGE_WIDTH - MARGIN_X, PAGE_HEIGHT - 39)
        canv.restoreState()

    @staticmethod
    def _sections_rendered(report: ReportModel) -> tuple[str, ...]:
        order = (
            "executive_summary",
            "dataset",
            "data_quality",
            "descriptive_metrics",
            "analyses",
            "insights",
            "narrative",
            "methodology",
        )
        states = {state.section: state for state in report.sections}
        rendered = ["cover"]
        for key in order:
            state = states.get(key)
            if state is None:
                continue
            if state.status == "included":
                rendered.append(key)
            elif (
                key == "narrative"
                and state.status == "unavailable"
                and state.reason not in (None, "not_requested")
            ):
                rendered.append("narrative")
        return tuple(rendered)

    # ------------------------------------------------------------------
    # Story construction
    # ------------------------------------------------------------------

    def build_story(self, report: ReportModel) -> list[Any]:
        """Build the Platypus flowables for a report (also useful for tests)."""

        if not isinstance(report, ReportModel):
            raise ReportRenderError("The report model is invalid.")
        _ensure_fonts()
        styles = _styles()
        story: list[Any] = []
        story.extend(self._cover(report, styles))
        story.extend(self._executive_summary(report, styles))
        story.extend(self._dataset_overview(report, styles))
        if report.data_quality is not None:
            story.extend(self._data_quality(report.data_quality, report, styles))
        if report.descriptive_metrics is not None:
            story.extend(self._descriptive(report.descriptive_metrics, report, styles))
        if report.analyses:
            story.extend(self._analyses(report, styles))
        if report.insights is not None:
            story.extend(self._insights(report.insights, report, styles))
        story.extend(self._narrative(report, styles))
        story.extend(self._methodology(report, styles))
        return story

    def _cover(self, report: ReportModel, s: dict[str, ParagraphStyle]) -> list[Any]:
        story: list[Any] = [
            Spacer(1, 20),
            Paragraph("DATAPILOT  ·  BUSINESS ANALYTICS REPORT", s["CoverKicker"]),
            Spacer(1, 8),
            Paragraph(_escaped(report.metadata.title), s["CoverTitle"]),
            Spacer(1, 4),
            Paragraph(_escaped(report.dataset.filename), s["CoverSubtitle"]),
            Spacer(1, 8),
            Paragraph(
                _escaped(
                    f"Generated {_fmt_dt(report.metadata.generated_at)} · "
                    f"Report v{report.metadata.report_version} · "
                    f"{report.metadata.application_name} {report.metadata.application_version}"
                ),
                s["CoverMeta"],
            ),
            Spacer(1, 96),
        ]
        facts = [
            ("Rows", _fmt_int(report.dataset.row_count)),
            ("Columns", _fmt_int(report.dataset.column_count)),
            ("File type", report.dataset.file_type.upper()),
            ("Dataset version", "Derived" if report.dataset.lineage.is_derived else "Source"),
        ]
        story.append(self._kpi_table(facts, s))
        story.append(Spacer(1, 12))
        story.append(
            Paragraph(
                "Prepared from one verified dataset snapshot. Every metric and "
                "finding in this report was computed by DataPilot's deterministic "
                "backend services.",
                s["Muted"],
            )
        )
        story.append(PageBreak())
        return story

    def _h1(self, title: str, s: dict[str, ParagraphStyle]) -> list[Any]:
        return [
            Paragraph(_escaped(title), s["H1"]),
            HRFlowable(
                width=CONTENT_WIDTH,
                thickness=1.1,
                color=ACCENT,
                spaceBefore=1,
                spaceAfter=8,
            ),
        ]

    def _h2(self, title: str, s: dict[str, ParagraphStyle]) -> Paragraph:
        return Paragraph(_escaped(title), s["H2"])

    def _bullets(
        self, items: Iterable[str], s: dict[str, ParagraphStyle]
    ) -> list[Any]:
        return [
            Paragraph(_escaped(item), s["Bullet"], bulletText="•")
            for item in items
            if _plain(item)
        ]

    def _notice(self, text: str, s: dict[str, ParagraphStyle]) -> Table:
        table = Table(
            [[Paragraph(_escaped(text), s["Notice"])]],
            colWidths=[CONTENT_WIDTH],
        )
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), LIGHT_PANEL),
                    ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        return table

    def _kpi_table(
        self,
        items: Sequence[tuple[str, str]],
        s: dict[str, ParagraphStyle],
        *,
        columns: int = 4,
    ) -> Table:
        cells: list[list[Any]] = []
        row: list[Any] = []
        for label, value in items:
            row.append(
                [
                    Paragraph(_escaped(label), s["KpiLabel"]),
                    Paragraph(_escaped(value), s["KpiValue"]),
                ]
            )
            if len(row) == columns:
                cells.append(row)
                row = []
        if row:
            while len(row) < columns:
                row.append("")
            cells.append(row)
        col_width = CONTENT_WIDTH / columns
        table = Table(cells, colWidths=[col_width] * columns)
        commands: list[tuple[Any, ...]] = [
            ("BACKGROUND", (0, 0), (-1, -1), LIGHT_ROW),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.35, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ]
        table.setStyle(TableStyle(commands))
        return table

    def _data_table(
        self,
        headers: Sequence[str],
        rows: Sequence[Sequence[object]],
        weights: Sequence[float],
        s: dict[str, ParagraphStyle],
        *,
        right_columns: set[int] | None = None,
        header_rows: int = 1,
    ) -> LongTable:
        right = right_columns or set()
        total_weight = sum(weights) or 1.0
        widths = [CONTENT_WIDTH * weight / total_weight for weight in weights]
        data: list[list[Any]] = []
        if headers:
            data.append(
                [
                    Paragraph(
                        _escaped(header),
                        s["TableHeaderRight"] if index in right else s["TableHeader"],
                    )
                    for index, header in enumerate(headers)
                ]
            )
        for row in rows:
            data.append(
                [
                    Paragraph(
                        _escaped(value),
                        s["TableCellRight"] if index in right else s["TableCell"],
                    )
                    for index, value in enumerate(row)
                ]
            )
        table = LongTable(
            data,
            colWidths=widths,
            repeatRows=header_rows if headers else 0,
            splitByRow=1,
        )
        commands: list[tuple[Any, ...]] = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LINEBELOW", (0, 0), (-1, -1), 0.3, BORDER),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ]
        if headers:
            commands.extend(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LIGHT_ROW]),
                ]
            )
        else:
            commands.append(("ROWBACKGROUNDS", (0, 0), (-1, -1), [WHITE, LIGHT_ROW]))
        table.setStyle(TableStyle(commands))
        return table

    # ------------------------------------------------------------------
    # Sections
    # ------------------------------------------------------------------

    def _executive_summary(
        self, report: ReportModel, s: dict[str, ParagraphStyle]
    ) -> list[Any]:
        story = self._h1("Executive Summary", s)
        story.append(Paragraph(_escaped(report.executive_summary.text), s["Body"]))
        if report.executive_summary.highlights:
            story.append(Spacer(1, 3))
            items = [("Highlight", item) for item in report.executive_summary.highlights]
            # Render highlights as compact two-column cards with full width.
            cards: list[list[Any]] = []
            row: list[Any] = []
            for _label, item in items:
                row.append(Paragraph(_escaped(item), s["BodySmall"]))
                if len(row) == 2:
                    cards.append(row)
                    row = []
            if row:
                row.append("")
                cards.append(row)
            table = Table(cards, colWidths=[CONTENT_WIDTH / 2] * 2)
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_ROW),
                        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
                        ("INNERGRID", (0, 0), (-1, -1), 0.35, BORDER),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 8),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(table)
        story.append(Spacer(1, 8))
        return story

    def _dataset_overview(
        self, report: ReportModel, s: dict[str, ParagraphStyle]
    ) -> list[Any]:
        dataset = report.dataset
        story = self._h1("Dataset Overview", s)
        facts = [
            ("Filename", dataset.filename),
            ("File type", dataset.file_type.upper()),
            ("Rows", _fmt_int(dataset.row_count)),
            ("Columns", _fmt_int(dataset.column_count)),
            ("Created", _fmt_dt(dataset.created_at)),
            ("Session expires", _fmt_dt(dataset.expires_at)),
            ("Dataset reference", dataset.dataset_id[:8] + "…"),
            ("Lineage", "Derived version" if dataset.lineage.is_derived else "Source dataset"),
        ]
        if dataset.lineage.is_derived:
            facts.extend(
                [
                    ("Parent reference", (dataset.lineage.parent_dataset_id or "—")[:8] + "…"),
                    ("Operation ID", dataset.lineage.operation_id or "—"),
                ]
            )
        table = self._data_table(
            ["Attribute", "Value"],
            facts,
            [1.0, 2.6],
            s,
        )
        story.append(table)
        if dataset.lineage.preparation_effects:
            story.append(Spacer(1, 7))
            story.append(self._h2("Preparation effects", s))
            effect_rows = [
                [
                    effect.kind,
                    _fmt_int(effect.rows_before),
                    _fmt_int(effect.rows_after),
                    f"{effect.column_count_before} → {effect.column_count_after}",
                ]
                for effect in dataset.lineage.preparation_effects
            ]
            story.append(
                self._data_table(
                    ["Operation", "Rows before", "Rows after", "Columns"],
                    effect_rows,
                    [1.7, 0.8, 0.8, 0.8],
                    s,
                    right_columns={1, 2, 3},
                )
            )
            if dataset.lineage.preparation_effects_truncated:
                story.append(Spacer(1, 4))
                story.append(
                    self._notice(
                        "Preparation effects were truncated in this report.",
                        s,
                    )
                )
        story.append(Spacer(1, 7))
        story.append(self._h2("Columns", s))
        if dataset.columns:
            story.append(
                self._data_table(
                    ["Column", "Analysis kind"],
                    [[column.name, column.kind] for column in dataset.columns],
                    [3.0, 1.0],
                    s,
                )
            )
        else:
            story.append(Paragraph("No columns were available.", s["Muted"]))
        if dataset.columns_truncated:
            story.append(Spacer(1, 4))
            story.append(
                self._notice(
                    "The column list was truncated to the configured report limit.",
                    s,
                )
            )
        story.append(Spacer(1, 8))
        return story

    def _data_quality(
        self,
        quality: ReportDataQualitySummary,
        _report: ReportModel,
        s: dict[str, ParagraphStyle],
    ) -> list[Any]:
        story = self._h1("Data Quality", s)
        story.append(
            self._kpi_table(
                [
                    ("Missing cells", _fmt_int(quality.missing.missing_cells)),
                    ("Missing share", _fmt_pct(quality.missing.missing_percentage)),
                    ("Duplicate rows", _fmt_int(quality.duplicates.duplicate_rows)),
                    ("Duplicate share", _fmt_pct(quality.duplicates.duplicate_percentage)),
                ],
                s,
            )
        )
        story.append(Spacer(1, 6))
        story.append(
            Paragraph(
                _escaped(
                    f"{quality.missing.columns_with_missing} column(s) contain missing "
                    f"values; {quality.missing.complete_columns} column(s) are complete. "
                    f"Total cells reviewed: {_fmt_int(quality.missing.total_cells)}."
                ),
                s["BodySmall"],
            )
        )
        if quality.warnings:
            story.append(self._h2("Quality warnings", s))
            story.append(
                self._data_table(
                    ["Code", "Column", "Message"],
                    [
                        [warning.code, warning.column or "—", warning.message]
                        for warning in quality.warnings
                    ],
                    [1.1, 1.0, 3.0],
                    s,
                )
            )
            if quality.warnings_truncated:
                story.append(Spacer(1, 4))
                story.append(
                    self._notice(
                        "Quality warnings were truncated to the configured report limit.",
                        s,
                    )
                )
        story.append(Spacer(1, 7))
        story.append(self._h2("Column completeness", s))
        if quality.columns:
            story.append(
                self._data_table(
                    ["Column", "Type", "Missing", "Missing %", "Unique"],
                    [
                        [
                            column.name,
                            column.data_type,
                            _fmt_int(column.missing_count),
                            _fmt_pct(column.missing_percentage),
                            _fmt_int(column.unique_count) if column.unique_count is not None else "—",
                        ]
                        for column in quality.columns
                    ],
                    [2.2, 0.9, 0.7, 0.8, 0.7],
                    s,
                    right_columns={2, 3, 4},
                )
            )
        else:
            story.append(Paragraph("No column quality records are available.", s["Muted"]))
        if quality.columns_truncated:
            story.append(Spacer(1, 4))
            story.append(
                self._notice(
                    "Column quality rows were truncated to the configured report limit.",
                    s,
                )
            )
        story.append(Spacer(1, 8))
        return story

    def _descriptive(
        self,
        metrics: ReportDescriptiveMetrics,
        _report: ReportModel,
        s: dict[str, ParagraphStyle],
    ) -> list[Any]:
        story = self._h1("Descriptive Statistics", s)
        kinds = metrics.column_kinds
        story.append(
            self._kpi_table(
                [
                    ("Numeric columns", _fmt_int(kinds.numeric)),
                    ("Text columns", _fmt_int(kinds.string)),
                    ("Datetime columns", _fmt_int(kinds.datetime)),
                    ("Boolean columns", _fmt_int(kinds.boolean)),
                ],
                s,
            )
        )
        story.append(Spacer(1, 7))
        story.append(self._h2("Numeric summary", s))
        if metrics.numeric_columns:
            story.append(
                self._data_table(
                    ["Column", "Min", "Max", "Mean", "Median", "Std dev", "Outliers"],
                    [
                        [
                            item.name,
                            _fmt_number(item.minimum),
                            _fmt_number(item.maximum),
                            _fmt_number(item.mean),
                            _fmt_number(item.median),
                            _fmt_number(item.standard_deviation),
                            _fmt_int(item.outlier_count),
                        ]
                        for item in metrics.numeric_columns
                    ],
                    [1.7, 0.75, 0.75, 0.75, 0.75, 0.75, 0.65],
                    s,
                    right_columns={1, 2, 3, 4, 5, 6},
                )
            )
        else:
            story.append(Paragraph("No numeric columns were available.", s["Muted"]))

        if metrics.categorical_columns:
            story.append(Spacer(1, 7))
            story.append(self._h2("Categorical summary", s))
            story.append(
                self._data_table(
                    ["Column", "Unique values"],
                    [[item.name, _fmt_int(item.unique_count)] for item in metrics.categorical_columns],
                    [3.0, 1.0],
                    s,
                    right_columns={1},
                )
            )

        story.append(Spacer(1, 7))
        story.append(self._h2("Correlation highlights", s))
        correlation = metrics.correlation
        if correlation.available and correlation.strongest_pairs:
            story.append(
                self._data_table(
                    ["Column A", "Column B", "Correlation"],
                    [
                        [
                            pair.first_column,
                            pair.second_column,
                            _fmt_number(pair.correlation, 3),
                        ]
                        for pair in correlation.strongest_pairs
                    ],
                    [2.2, 2.2, 1.0],
                    s,
                    right_columns={2},
                )
            )
            if correlation.truncated or correlation.pairs_truncated:
                story.append(Spacer(1, 4))
                story.append(
                    self._notice(
                        "Correlation coverage or highlights were truncated to the configured limits.",
                        s,
                    )
                )
        else:
            story.append(
                Paragraph(
                    "Correlation requires at least two numeric columns with enough paired values.",
                    s["Muted"],
                )
            )
        story.append(Spacer(1, 8))
        return story

    def _analyses(self, report: ReportModel, s: dict[str, ParagraphStyle]) -> list[Any]:
        story = self._h1("Analysis Results", s)
        for analysis in report.analyses:
            story.extend(self._analysis_section(analysis, report, s))
        return story

    def _analysis_section(
        self,
        analysis: ReportAnalysisSection,
        report: ReportModel,
        s: dict[str, ParagraphStyle],
    ) -> list[Any]:
        story: list[Any] = [self._h2(analysis.label, s)]
        meta = (
            f"Operation: {analysis.operation} · Matched rows: "
            f"{_fmt_int(analysis.matched_row_count)} · Result rows: "
            f"{_fmt_int(analysis.result_row_count)} · Row limit: "
            f"{_fmt_int(analysis.row_limit)}"
        )
        story.append(Paragraph(_escaped(meta), s["Caption"]))
        plan = analysis.plan
        plan_bits = [f"operation={plan.operation}"]
        if plan.group_by:
            plan_bits.append("group_by=" + ", ".join(plan.group_by))
        if plan.date_grouping is not None:
            plan_bits.append(
                f"date_grouping={plan.date_grouping.column} ({plan.date_grouping.granularity})"
            )
        if plan.filters:
            plan_bits.append(
                "filters=" + ", ".join(f"{item.column} {item.operator}" for item in plan.filters)
            )
        if plan.limit is not None:
            plan_bits.append(f"limit={plan.limit}")
        story.append(Paragraph(_escaped("Plan: " + "; ".join(plan_bits)), s["Caption"]))
        if analysis.columns_used:
            story.append(
                Paragraph(
                    _escaped("Columns used: " + ", ".join(analysis.columns_used)),
                    s["Caption"],
                )
            )

        if analysis.pipeline_steps:
            story.append(Spacer(1, 3))
            story.append(self._h2("Pipeline steps", s))
            story.append(
                self._data_table(
                    ["Step", "Input", "Operation", "Matched", "Result", "Truncated"],
                    [
                        [
                            step.step_id,
                            step.input,
                            step.operation,
                            _fmt_int(step.matched_row_count),
                            _fmt_int(step.result_row_count),
                            "Yes" if step.truncated else "No",
                        ]
                        for step in analysis.pipeline_steps
                    ],
                    [1.2, 1.0, 1.2, 0.7, 0.7, 0.7],
                    s,
                    right_columns={3, 4},
                )
            )
            for step in analysis.pipeline_steps:
                if step.limitations:
                    story.append(
                        Paragraph(
                            _escaped(
                                f"{step.step_id} limitations: " + "; ".join(step.limitations)
                            ),
                            s["Caption"],
                        )
                    )

        story.append(Spacer(1, 4))
        columns = analysis.output_columns or (
            list(analysis.rows[0].keys()) if analysis.rows else []
        )
        if analysis.rows:
            rows = [
                [self._format_cell(row.get(column)) for column in columns]
                for row in analysis.rows
            ]
            right_columns = {
                index
                for index in range(len(columns))
                if all(
                    isinstance(row.get(columns[index]), (int, float))
                    and not isinstance(row.get(columns[index]), bool)
                    for row in analysis.rows
                    if row.get(columns[index]) is not None
                )
            }
            story.append(
                self._data_table(
                    columns,
                    rows,
                    [1.0] * max(1, len(columns)),
                    s,
                    right_columns=right_columns,
                )
            )
            chart = self._chart(analysis, columns, report, s)
            if chart is not None:
                story.append(Spacer(1, 5))
                story.append(chart)
        else:
            story.append(Paragraph("No result rows were returned for this analysis.", s["Muted"]))

        notices: list[str] = []
        if analysis.engine_truncated:
            notices.append("The analysis engine truncated the result at its row limit.")
        if analysis.rows_truncated:
            notices.append("Rendered rows were truncated to the configured report limit.")
        if analysis.text_values_truncated:
            notices.append("Some text values were redacted or truncated for privacy and length.")
        if analysis.cells_omitted:
            notices.append(f"{analysis.cells_omitted} non-scalar cell(s) were omitted.")
        for notice in notices:
            story.append(Spacer(1, 3))
            story.append(self._notice(notice, s))

        if analysis.evidence:
            story.append(Spacer(1, 4))
            story.append(Paragraph("Evidence", s["H3"]))
            story.extend(self._bullets(analysis.evidence, s))
        if analysis.limitations:
            story.append(Paragraph("Limitations", s["H3"]))
            story.extend(self._bullets(analysis.limitations, s))
        story.append(Spacer(1, 9))
        return story

    def _format_cell(self, value: object) -> str:
        if value is None:
            return "—"
        if isinstance(value, bool):
            return "Yes" if value else "No"
        if isinstance(value, int):
            return _fmt_int(value)
        if isinstance(value, float):
            return _fmt_number(value)
        return _plain(value)

    def _chart(
        self,
        analysis: ReportAnalysisSection,
        columns: Sequence[str],
        report: ReportModel,
        s: dict[str, ParagraphStyle],
    ) -> Any | None:
        rows = analysis.rows
        if len(rows) < 2 or len(rows) > min(12, report.limits.max_chart_points):
            return None
        if not columns:
            return None
        numeric_column: str | None = None
        label_column: str | None = None
        for column in columns:
            values = [row.get(column) for row in rows]
            present = [value for value in values if value is not None]
            if not present:
                continue
            if all(
                isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in present
            ):
                if numeric_column is None and len(present) == len(rows):
                    numeric_column = column
            elif label_column is None and all(
                isinstance(value, (str, bool, int, float)) for value in present
            ):
                label_column = column
        if numeric_column is None or label_column is None:
            return None
        labels: list[str] = []
        values: list[float] = []
        for row in rows:
            number = row.get(numeric_column)
            label = row.get(label_column)
            if (
                isinstance(number, bool)
                or not isinstance(number, (int, float))
                or not math.isfinite(float(number))
                or label is None
            ):
                return None
            labels.append(_plain(self._format_cell(label), 16))
            values.append(float(number))
        drawing = Drawing(CONTENT_WIDTH, 178)
        chart = VerticalBarChart()
        chart.x = 42
        chart.y = 30
        chart.height = 116
        chart.width = CONTENT_WIDTH - 64
        chart.data = [values]
        chart.categoryAxis.categoryNames = labels
        chart.categoryAxis.labels.fontName = "NotoSans"
        chart.categoryAxis.labels.fontSize = 6.5
        chart.categoryAxis.strokeColor = BORDER
        chart.valueAxis.labels.fontName = "NotoSans"
        chart.valueAxis.labels.fontSize = 6.5
        chart.valueAxis.strokeColor = BORDER
        chart.valueAxis.visibleGrid = True
        chart.valueAxis.gridStrokeColor = colors.HexColor("#E2E8F0")
        chart.valueAxis.gridStrokeWidth = 0.4
        chart.bars[0].fillColor = NAVY_SOFT
        chart.bars[0].strokeColor = None
        drawing.add(chart)
        caption = Paragraph(
            _escaped(
                f"Chart: {numeric_column} by {label_column} (verified returned rows only)."
            ),
            s["Caption"],
        )
        return KeepTogether([drawing, caption])

    def _insights(
        self,
        insights: ReportInsightsSection,
        report: ReportModel,
        s: dict[str, ParagraphStyle],
    ) -> list[Any]:
        story = self._h1("Automatic Insights", s)
        if not insights.insights:
            story.append(Paragraph("No strong insights were detected for this dataset.", s["Muted"]))
        for index, insight in enumerate(insights.insights, start=1):
            story.extend(self._insight_card(index, insight, s))
        if insights.insights_truncated:
            story.append(
                self._notice(
                    "Insights were truncated to the configured report limit.",
                    s,
                )
            )
        if insights.text_values_truncated:
            story.append(
                self._notice(
                    "Some insight text values were redacted or truncated for privacy and length.",
                    s,
                )
            )
        if insights.limitations:
            story.append(Spacer(1, 3))
            story.append(Paragraph("Insight limitations", s["H3"]))
            story.extend(self._bullets(insights.limitations, s))
        story.append(Spacer(1, 8))
        return story

    def _insight_card(
        self,
        index: int,
        insight: ReportInsight,
        s: dict[str, ParagraphStyle],
    ) -> list[Any]:
        story: list[Any] = [self._h2(f"{index}. {insight.title}", s)]
        meta = (
            f"{insight.category.replace('_', ' ').title()} · Severity: "
            f"{insight.severity.title()} · Confidence: {insight.confidence.title()} · "
            f"Sample: {_fmt_int(insight.sample_size)} · {insight.scope}"
        )
        story.append(Paragraph(_escaped(meta), s["Caption"]))
        story.append(Paragraph(_escaped(insight.description), s["BodySmall"]))
        if insight.columns:
            story.append(
                Paragraph(
                    _escaped("Columns: " + ", ".join(insight.columns)),
                    s["Caption"],
                )
            )
        if insight.evidence:
            story.append(
                self._data_table(
                    ["Evidence metric", "Value", "Unit"],
                    [
                        [
                            item.metric,
                            self._format_cell(item.value),
                            item.unit or "—",
                        ]
                        for item in insight.evidence
                    ],
                    [2.2, 1.5, 0.8],
                    s,
                )
            )
        story.append(Spacer(1, 2))
        story.append(
            Paragraph(
                _escaped(
                    f"Method: {insight.detection_method} · Confidence basis: "
                    f"{insight.confidence_note}"
                ),
                s["Caption"],
            )
        )
        story.append(self._notice(f"Suggested action: {insight.suggested_action}", s))
        story.append(Spacer(1, 7))
        return story

    def _narrative(self, report: ReportModel, s: dict[str, ParagraphStyle]) -> list[Any]:
        narrative = report.narrative
        if narrative.status == "omitted":
            return []
        if narrative.status == "unavailable":
            if narrative.reason in (None, "not_requested"):
                return []
            reason_text = {
                "ai_disabled": "AI narrative is disabled on this backend.",
                "ai_capacity_reached": "AI narrative capacity was reached.",
                "narrative_unavailable": "AI narrative could not be generated.",
                "report_model_size_limit": "Narrative was omitted to fit the report size limit.",
                "insights_not_included": "Narrative requires the insights section.",
            }.get(narrative.reason, "AI narrative is unavailable for this report.")
            story = self._h1("AI Narrative", s)
            story.append(self._notice(reason_text, s))
            story.append(Spacer(1, 8))
            return story
        story = self._h1("AI Narrative", s)
        source_caption = (
            "AI-assisted narrative generated from verified insights."
            if narrative.source == "ai_assisted"
            else "Deterministic fallback narrative generated from verified insights."
        )
        story.append(Paragraph(_escaped(source_caption), s["Caption"]))
        if narrative.headline:
            story.append(Paragraph(_escaped(narrative.headline), s["H2"]))
        if narrative.overview:
            story.append(Paragraph(_escaped(narrative.overview), s["Body"]))
        for item in narrative.items:
            story.append(
                Paragraph(
                    _escaped(f"{item.insight_id}: {item.explanation}"),
                    s["BodySmall"],
                )
            )
            if item.suggested_action:
                story.append(
                    Paragraph(_escaped(f"Follow-up: {item.suggested_action}"), s["Caption"])
                )
        if narrative.follow_up_questions:
            story.append(Paragraph("Suggested follow-up questions", s["H3"]))
            story.extend(self._bullets(narrative.follow_up_questions, s))
        if report.truncation.narrative_truncated:
            story.append(
                self._notice("Narrative text was truncated to the configured limits.", s)
            )
        story.append(Spacer(1, 8))
        return story

    def _methodology(self, report: ReportModel, s: dict[str, ParagraphStyle]) -> list[Any]:
        methodology = report.methodology
        story = self._h1("Methodology & Limitations", s)
        story.append(Paragraph(_escaped(methodology.summary), s["Body"]))
        if methodology.methods:
            story.append(Paragraph("Methods", s["H3"]))
            story.extend(self._bullets(methodology.methods, s))
        if methodology.limitations:
            story.append(Paragraph("Limitations", s["H3"]))
            story.extend(self._bullets(methodology.limitations, s))
        if methodology.privacy_notes:
            story.append(Paragraph("Privacy & data handling", s["H3"]))
            story.extend(self._bullets(methodology.privacy_notes, s))

        story.append(Spacer(1, 4))
        story.append(Paragraph("Report scope", s["H3"]))
        story.append(
            self._data_table(
                ["Section", "Status", "Reason"],
                [
                    [
                        _SECTION_LABELS.get(state.section, state.section),
                        state.status.title(),
                        state.reason or "—",
                    ]
                    for state in report.sections
                ],
                [2.0, 0.8, 2.0],
                s,
            )
        )
        if report.truncation.notes:
            story.append(Spacer(1, 4))
            story.append(Paragraph("Truncation notices", s["H3"]))
            story.extend(self._bullets(report.truncation.notes, s))
        story.append(Spacer(1, 4))
        story.append(Paragraph("Generation details", s["H3"]))
        limits = report.limits
        story.append(
            self._data_table(
                ["Field", "Value"],
                [
                    ["Application", f"{report.metadata.application_name} {report.metadata.application_version}"],
                    ["Report version", str(report.metadata.report_version)],
                    ["Generated at", _fmt_dt(report.metadata.generated_at)],
                    ["Applied limits", (
                        f"analyses={limits.max_analyses}, rows={limits.max_analysis_rows}, "
                        f"insights={limits.max_insights}, columns={limits.max_columns}, "
                        f"chart_points={limits.max_chart_points}, model_bytes={limits.max_model_bytes}"
                    )],
                ],
                [1.2, 3.0],
                s,
            )
        )
        return story


__all__ = ["MAX_REPORT_PDF_BYTES", "RenderedReport", "ReportRenderError", "ReportRenderer"]
