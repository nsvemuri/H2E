"""Local conversion-quality score from OCR confidence, translation acceptance, and diagrams."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from h2e.models import BookDocument, FigureKind, LayoutLabel, PageOcrResult
from h2e.progress import log
from h2e.state import ProjectState
from h2e.workspace import BookWorkspace


@dataclass
class ConversionQuality:
    score: float
    band: str
    fully_local: bool
    ocr_confidence: float
    translation_acceptance: float | None
    diagram_label_confidence: float | None
    pages: int
    text_blocks: int
    blocks_needing_review: int
    high_severity_flags: int
    cloud_spend_usd: float
    notes: list[str] = field(default_factory=list)

    def headline(self) -> str:
        scope = "Local conversion confidence" if self.fully_local else "Conversion confidence"
        return f"{scope}: {self.score:.1f}/100 ({self.band})"

    def markdown(self) -> str:
        lines = [
            f"## {self.headline()}",
            "",
            f"- OCR confidence: {self.ocr_confidence:.0%} across {self.pages} pages",
        ]
        if self.translation_acceptance is None:
            lines.append("- Translation acceptance: not scored yet")
        else:
            lines.append(
                f"- Translation acceptance: {self.translation_acceptance:.0%} "
                f"of {self.text_blocks} text blocks passed the local quality gate "
                f"({self.blocks_needing_review} flagged)"
            )
        if self.diagram_label_confidence is None:
            lines.append("- Diagram labels: none")
        else:
            lines.append(f"- Diagram label confidence: {self.diagram_label_confidence:.0%}")
        lines.append(f"- High-severity review flags: {self.high_severity_flags}")
        lines.append(f"- Cloud spend: ${self.cloud_spend_usd:.4f}")
        for note in self.notes:
            lines.append(f"- {note}")
        return "\n".join(lines)


def quality_band(score: float) -> str:
    if score >= 85:
        return "high"
    if score >= 70:
        return "good"
    if score >= 55:
        return "fair"
    return "low"


def combine_quality(
    *,
    ocr_confidence: float,
    translation_acceptance: float | None,
    diagram_label_confidence: float | None,
    high_severity_flags: int,
) -> float:
    """Blend component confidences into a 0–100 score. Missing translation is OCR-only."""
    ocr = min(1.0, max(0.0, ocr_confidence))
    if translation_acceptance is None:
        base = ocr
    else:
        accept = min(1.0, max(0.0, translation_acceptance))
        if diagram_label_confidence is None:
            base = 0.60 * ocr + 0.40 * accept
        else:
            diagram = min(1.0, max(0.0, diagram_label_confidence))
            base = 0.50 * ocr + 0.35 * accept + 0.15 * diagram
    penalty = min(20.0, 5.0 * max(0, high_severity_flags))
    return round(max(0.0, min(100.0, 100.0 * base - penalty)), 1)


def assess_workspace(ws: BookWorkspace) -> ConversionQuality | None:
    """Score a workspace from artifacts already on disk. Returns None before any OCR exists."""
    pages = _load_ocr_pages(ws)
    if not pages and not (ws.ocr_dir / "index.json").exists():
        return None

    if pages:
        ocr_confidence = sum(page.mean_confidence for page in pages) / len(pages)
        page_count = len(pages)
    else:
        index = json.loads((ws.ocr_dir / "index.json").read_text(encoding="utf-8"))
        ocr_confidence = float(index.get("mean_confidence") or 0.0)
        page_count = int(index.get("total_pages") or 0)

    text_blocks = 0
    flagged_blocks = 0
    acceptance: float | None = None
    if ws.translated_book_path.exists():
        doc = BookDocument.model_validate_json(ws.translated_book_path.read_text(encoding="utf-8"))
        for chapter in doc.chapters:
            for block in chapter.blocks:
                if block.kind == LayoutLabel.FIGURE or not block.english_text.strip():
                    continue
                text_blocks += 1
                if block.needs_review:
                    flagged_blocks += 1
        if text_blocks:
            acceptance = (text_blocks - flagged_blocks) / text_blocks

    diagram_values: list[float] = []
    if ws.figures_manifest_path.exists():
        raw = json.loads(ws.figures_manifest_path.read_text(encoding="utf-8"))
        for payload in raw.values():
            if payload.get("kind") != FigureKind.LABELED_DIAGRAM.value:
                continue
            for label in payload.get("labels") or []:
                if label.get("confidence") is not None:
                    diagram_values.append(float(label["confidence"]))
    diagram_confidence = (
        sum(diagram_values) / len(diagram_values) if diagram_values else None
    )

    state = ProjectState(ws.state_db_path)
    flags = state.list_review_flags()
    high_flags = sum(1 for flag in flags if flag.get("severity") == "high")
    cloud_spend = state.total_cloud_spend()
    notes: list[str] = []
    if acceptance is None:
        notes.append("Translation has not finished, so this score reflects OCR confidence only.")
    if cloud_spend > 0:
        notes.append("Cloud escalation was used, so this is not a purely local quality score.")
    else:
        notes.append("Entirely local run: no cloud model calls were billed.")

    score = combine_quality(
        ocr_confidence=ocr_confidence,
        translation_acceptance=acceptance,
        diagram_label_confidence=diagram_confidence,
        high_severity_flags=high_flags,
    )
    quality = ConversionQuality(
        score=score,
        band=quality_band(score),
        fully_local=cloud_spend <= 1e-9,
        ocr_confidence=round(ocr_confidence, 4),
        translation_acceptance=None if acceptance is None else round(acceptance, 4),
        diagram_label_confidence=None if diagram_confidence is None else round(diagram_confidence, 4),
        pages=page_count,
        text_blocks=text_blocks,
        blocks_needing_review=flagged_blocks,
        high_severity_flags=high_flags,
        cloud_spend_usd=round(cloud_spend, 4),
        notes=notes,
    )
    ws.quality_report_path.write_text(
        json.dumps(asdict(quality), indent=2),
        encoding="utf-8",
    )
    return quality


def print_quality(quality: ConversionQuality | None) -> None:
    if quality is None:
        log("[quality] conversion confidence is not available yet (OCR has not finished)")
        return
    log(f"[quality] {quality.headline()}")
    log(f"[quality] OCR confidence {quality.ocr_confidence:.0%} across {quality.pages} pages")
    if quality.translation_acceptance is None:
        log("[quality] translation acceptance not scored yet")
    else:
        log(
            "[quality] translation acceptance "
            f"{quality.translation_acceptance:.0%} "
            f"({quality.blocks_needing_review}/{quality.text_blocks} blocks flagged)"
        )
    if quality.diagram_label_confidence is not None:
        log(f"[quality] diagram label confidence {quality.diagram_label_confidence:.0%}")
    if quality.high_severity_flags:
        log(f"[quality] {quality.high_severity_flags} high-severity review flags reduced the score")
    for note in quality.notes:
        log(f"[quality] {note}")
    log(f"[quality] wrote {quality.score:.1f}/100 report")


def _load_ocr_pages(ws: BookWorkspace) -> list[PageOcrResult]:
    pages: list[PageOcrResult] = []
    if not ws.ocr_dir.exists():
        return pages
    for path in sorted(ws.ocr_dir.glob("page_*.json")):
        try:
            pages.append(PageOcrResult.model_validate_json(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return pages
