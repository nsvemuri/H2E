"""Pydantic v2 data models and configuration schemas for H2E."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration models
# ---------------------------------------------------------------------------


class ProjectSettings(BaseModel):
    workspace_dir: str = "projects"


class IngestConfig(BaseModel):
    dpi: int = 300
    prefer_native_image_extract: bool = True
    auto_split_spreads: bool = True
    spread_aspect_ratio_threshold: float = 1.28
    deskew: bool = True
    max_skew_angle: float = 8.0
    denoise: bool = True
    illumination_normalize: bool = True
    crop_dark_borders: bool = True


class OcrConfig(BaseModel):
    primary_engine: str = "surya"
    fallback_engine: str = "tesseract"
    languages: list[str] = Field(default_factory=lambda: ["hi", "sa", "en"])
    tesseract_lang: str = "hin+san+eng"
    batch_size: int = 4
    min_line_confidence: float = 0.72
    crosscheck_with_tesseract: bool = True
    enable_local_vlm_repair: bool = True
    enable_cloud_vlm_fallback: bool = False
    max_vlm_repairs_per_page: int = 4


class ReconstructConfig(BaseModel):
    header_band_ratio: float = 0.08
    footer_band_ratio: float = 0.08
    min_repeating_header_pages: int = 3
    stitch_cross_page_paragraphs: bool = True
    detect_verses: bool = True


class ImagesConfig(BaseModel):
    mode: str = "smart_classify_and_translate"
    diagram_min_devanagari_boxes: int = 2
    diagram_min_devanagari_chars: int = 6
    use_vlm_tiebreaker: bool = True
    inpaint_backend: str = "auto"  # auto | opencv | lama
    clean_artwork_contrast: bool = False
    english_font_paths: list[str] = Field(
        default_factory=lambda: [
            "/System/Library/Fonts/Supplemental/Georgia.ttf",
            "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
            "/Library/Fonts/NotoSerif-Regular.ttf",
        ]
    )


class GlossaryConfig(BaseModel):
    min_term_frequency: int = 2
    max_terms: int = 150
    include_iast: bool = True
    include_first_occurrence_footnotes: bool = True
    seed_spiritual_terms: bool = True


class TranslationConfig(BaseModel):
    local_provider: str = "ollama"
    local_model: str = "gemma3:12b"
    ollama_base_url: str = "http://localhost:11434"
    ollama_timeout_seconds: int = 600
    local_temperature: float = 0.25

    cloud_enabled: bool = False
    cloud_model: str = "gemini/gemini-2.5-flash"
    cloud_verse_model: str = "gemini/gemini-2.5-pro"
    cloud_temperature: float = 0.3
    max_budget_usd: float = 2.00

    escalate_verses: bool = True
    escalate_on_quality_fail: bool = True
    max_local_retries: int = 1
    chunk_target_chars: int = 1800
    rolling_summary_sentences: int = 3

    max_devanagari_leak_ratio: float = 0.04
    min_length_ratio: float = 0.45
    max_length_ratio: float = 2.40

    verse_render_mode: str = "bilingual"  # bilingual | iast_english | english_only


class PdfConfig(BaseModel):
    compiler: str = "typst"
    template: str = "templates/spiritual_book.typ"
    paper_width: str = "6in"
    paper_height: str = "9in"
    margin_inside: str = "0.85in"
    margin_outside: str = "0.65in"
    margin_top: str = "0.8in"
    margin_bottom: str = "0.85in"
    body_font: list[str] = Field(
        default_factory=lambda: ["Noto Serif", "Charter", "Georgia", "Iowan Old Style"]
    )
    devanagari_font: list[str] = Field(
        default_factory=lambda: ["Noto Serif Devanagari", "Kohinoor Devanagari", "Devanagari MT"]
    )
    body_size: str = "10.5pt"
    include_toc: bool = True
    include_glossary_appendix: bool = True


class RuntimeConfig(BaseModel):
    isolate_ml_stages: bool = True
    unload_ollama_after_stage: bool = True


class H2EConfig(BaseModel):
    project: ProjectSettings = Field(default_factory=ProjectSettings)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    ocr: OcrConfig = Field(default_factory=OcrConfig)
    reconstruct: ReconstructConfig = Field(default_factory=ReconstructConfig)
    images: ImagesConfig = Field(default_factory=ImagesConfig)
    glossary: GlossaryConfig = Field(default_factory=GlossaryConfig)
    translation: TranslationConfig = Field(default_factory=TranslationConfig)
    pdf: PdfConfig = Field(default_factory=PdfConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)

    @classmethod
    def load(cls, config_path: Path | None = None) -> "H2EConfig":
        """Load config from default.yaml and optionally merge an override YAML."""
        base_data: dict[str, Any] = {}
        repo_default = Path(__file__).resolve().parents[2] / "config" / "default.yaml"
        if repo_default.exists():
            base_data = yaml.safe_load(repo_default.read_text(encoding="utf-8")) or {}

        if config_path and config_path.exists():
            override = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            base_data = _deep_merge(base_data, override)

        return cls.model_validate(base_data)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


# ---------------------------------------------------------------------------
# Pipeline artifact models
# ---------------------------------------------------------------------------


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_int_tuple(self, max_w: int | None = None, max_h: int | None = None) -> tuple[int, int, int, int]:
        x1 = max(0, int(round(self.x1)))
        y1 = max(0, int(round(self.y1)))
        x2 = int(round(self.x2))
        y2 = int(round(self.y2))
        if max_w is not None:
            x1 = min(x1, max_w)
            x2 = min(x2, max_w)
        if max_h is not None:
            y1 = min(y1, max_h)
            y2 = min(y2, max_h)
        return (x1, y1, max(x1 + 1, x2), max(y1 + 1, y2))


class PageArtifact(BaseModel):
    page_number: int  # 1-indexed logical page after spread splitting
    source_pdf_page: int  # 1-indexed original PDF page
    spread_side: str = "single"  # single | left | right
    raw_image_path: str  # Clean color/original scan (for figure crops)
    ocr_image_path: str  # Preprocessed scan (deskewed/normalized for OCR)
    width: int
    height: int
    skew_angle: float = 0.0
    dpi: int = 300


class IngestManifest(BaseModel):
    source_pdf: str
    total_pdf_pages: int
    total_logical_pages: int
    pages: list[PageArtifact] = Field(default_factory=list)


class LayoutLabel(str, Enum):
    TEXT = "text"
    SECTION_HEADER = "section_header"
    CHAPTER_TITLE = "chapter_title"
    VERSE = "verse"
    FOOTNOTE = "footnote"
    FIGURE = "figure"
    CAPTION = "caption"
    PAGE_HEADER = "page_header"
    PAGE_FOOTER = "page_footer"
    TABLE = "table"
    QUOTE = "quote"


class OcrLine(BaseModel):
    text: str
    bbox: BoundingBox
    confidence: float = 1.0
    engine: str = "surya"
    repaired: bool = False


class LayoutBlock(BaseModel):
    block_id: str
    page_number: int
    label: LayoutLabel
    bbox: BoundingBox
    order: int
    text: str = ""
    lines: list[OcrLine] = Field(default_factory=list)
    confidence: float = 1.0
    engine: str = "surya"
    needs_review: bool = False
    review_reason: str | None = None
    figure_crop_path: str | None = None


class PageOcrResult(BaseModel):
    page_number: int
    width: int
    height: int
    engine: str
    mean_confidence: float
    blocks: list[LayoutBlock] = Field(default_factory=list)
    vlm_repairs: int = 0
    # False while recognition is saved but crop repair has not finished.
    # A crash can resume from this file instead of re-reading the page.
    finalized: bool = False


# ---------------------------------------------------------------------------
# Embedded image & diagram localization models
# ---------------------------------------------------------------------------


class FigureKind(str, Enum):
    ARTWORK = "artwork"  # Deity portrait, photo, ornament -> keep untouched
    LABELED_DIAGRAM = "labeled_diagram"  # Diagram/chart/yantra with Hindi labels -> localize


class DiagramLabel(BaseModel):
    label_id: str
    bbox: BoundingBox
    hindi_text: str
    english_text: str = ""
    confidence: float = 1.0
    font_size: int | None = None
    text_color: tuple[int, int, int] = (20, 20, 20)


class FigureRecord(BaseModel):
    figure_id: str
    page_number: int
    block_id: str
    kind: FigureKind
    original_crop_path: str
    final_image_path: str
    caption_hindi: str = ""
    caption_english: str = ""
    labels: list[DiagramLabel] = Field(default_factory=list)
    inpaint_method: str = "none"  # none | opencv | lama
    classification_reason: str = ""
    needs_review: bool = False


# ---------------------------------------------------------------------------
# Reconstructed book & translation models
# ---------------------------------------------------------------------------


class BookBlock(BaseModel):
    block_id: str
    kind: LayoutLabel
    source_pages: list[int]
    hindi_text: str = ""
    english_text: str = ""
    iast_text: str = ""
    figure_id: str | None = None
    footnote_marker: str | None = None
    translation_tier: str = "pending"  # pending | local | cloud | manual
    model_used: str = ""
    needs_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)


class Chapter(BaseModel):
    chapter_number: int
    title_hindi: str
    title_english: str = ""
    start_page: int
    end_page: int
    blocks: list[BookBlock] = Field(default_factory=list)
    summary: str = ""


class BookMetadata(BaseModel):
    slug: str
    title_hindi: str = ""
    title_english: str = ""
    subtitle_english: str = ""
    author_hindi: str = ""
    author_english: str = ""
    translator: str = "Translated via H2E"
    source_pdf: str = ""


class BookDocument(BaseModel):
    metadata: BookMetadata
    chapters: list[Chapter] = Field(default_factory=list)
    figures: dict[str, FigureRecord] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Spiritual glossary models
# ---------------------------------------------------------------------------


class GlossaryEntry(BaseModel):
    hindi: str
    iast: str = ""
    english: str
    keep_transliterated: bool = False
    footnote_on_first_use: bool = False
    definition: str = ""
    frequency: int = 1
    category: str = "spiritual"  # spiritual | deity | scripture | practice | general


class BookGlossary(BaseModel):
    book_slug: str
    style_notes: str = (
        "Preserve devotional warmth, philosophical precision, and contemplative cadence. "
        "Avoid modern corporate jargon or clinical phrasing."
    )
    entries: list[GlossaryEntry] = Field(default_factory=list)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "BookGlossary":
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.model_validate(data)


class QualityCheckResult(BaseModel):
    passed: bool
    issues: list[str] = Field(default_factory=list)
    devanagari_leak_ratio: float = 0.0
    length_ratio: float = 1.0
    missing_glossary_terms: list[str] = Field(default_factory=list)
