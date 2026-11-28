"""Stage 2B: Cross-page book reconstruction (chapters, verses, footnotes, figures)."""

from __future__ import annotations

from collections import Counter

import yaml

from h2e.models import (
    BookBlock,
    BookDocument,
    BookMetadata,
    Chapter,
    FigureKind,
    FigureRecord,
    H2EConfig,
    IngestManifest,
    LayoutBlock,
    LayoutLabel,
    PageOcrResult,
)
from h2e.state import ProjectState
from h2e.text_utils import (
    ends_sentence,
    is_chapter_heading,
    is_page_number_only,
    looks_like_verse,
    normalize_devanagari,
)
from h2e.workspace import BookWorkspace


def _detect_repeating_running_text(
    pages: list[PageOcrResult], cfg: H2EConfig
) -> set[str]:
    """Identify repeating running page headers/footers across pages so they can be stripped."""
    counts: Counter[str] = Counter()
    for p in pages:
        for b in p.blocks:
            if not b.text:
                continue
            in_top = b.bbox.y2 <= p.height * (cfg.reconstruct.header_band_ratio + 0.03)
            in_bot = b.bbox.y1 >= p.height * (1.0 - cfg.reconstruct.footer_band_ratio - 0.03)
            if in_top or in_bot or b.label in (LayoutLabel.PAGE_HEADER, LayoutLabel.PAGE_FOOTER):
                norm = normalize_devanagari(b.text)
                if len(norm) <= 80:
                    counts[norm] += 1
    return {
        txt
        for txt, cnt in counts.items()
        if cnt >= cfg.reconstruct.min_repeating_header_pages
    }


def _should_skip_block(block: LayoutBlock, repeating_headers: set[str]) -> bool:
    if block.label in (LayoutLabel.PAGE_HEADER, LayoutLabel.PAGE_FOOTER):
        return True
    if block.label != LayoutLabel.FIGURE:
        cleaned = block.text.strip()
        if not cleaned or is_page_number_only(cleaned):
            return True
        if normalize_devanagari(cleaned) in repeating_headers:
            return True
    return False


def _join_hindi_continuation(prev_text: str, next_text: str) -> str:
    prev = prev_text.rstrip()
    nxt = next_text.lstrip()
    if prev.endswith("-") and not prev.endswith(" -"):
        return prev[:-1] + nxt
    return f"{prev} {nxt}"


def run_reconstruct_stage(ws: BookWorkspace, cfg: H2EConfig) -> BookDocument:
    """Reconstruct logical chapters, stitched paragraphs, verses, footnotes, and linked figures."""
    manifest = IngestManifest.model_validate_json(
        ws.ingest_manifest_path.read_text(encoding="utf-8")
    )
    state = ProjectState(ws.state_db_path)
    state.mark_stage_started("reconstruct")

    try:
        pages: list[PageOcrResult] = []
        for p_art in manifest.pages:
            p_json = ws.ocr_dir / f"page_{p_art.page_number:04d}.json"
            pages.append(PageOcrResult.model_validate_json(p_json.read_text(encoding="utf-8")))

        repeating_headers = _detect_repeating_running_text(pages, cfg)

        if ws.metadata_path.exists():
            metadata = BookMetadata.model_validate(
                yaml.safe_load(ws.metadata_path.read_text(encoding="utf-8")) or {"slug": ws.slug}
            )
        else:
            metadata = BookMetadata(slug=ws.slug, title_english=ws.slug.replace("_", " ").title())

        chapters: list[Chapter] = []
        figures: dict[str, FigureRecord] = {}
        current_chapter: Chapter | None = None
        block_counter = 0

        def _ensure_chapter(page_num: int, title_hi: str = "") -> Chapter:
            nonlocal current_chapter
            if current_chapter is None:
                current_chapter = Chapter(
                    chapter_number=len(chapters) + 1,
                    title_hindi=title_hi or f"अध्याय {len(chapters) + 1}",
                    start_page=page_num,
                    end_page=page_num,
                )
                chapters.append(current_chapter)
            return current_chapter

        for page in pages:
            # First pass on page: link captions to figures
            caption_for_figure: dict[str, str] = {}
            consumed_caption_ids: set[str] = set()
            page_figures = [b for b in page.blocks if b.label == LayoutLabel.FIGURE]
            for b in page.blocks:
                if b.label == LayoutLabel.CAPTION and b.text and page_figures:
                    nearest = min(
                        page_figures,
                        key=lambda fb: abs((b.bbox.y1 + b.bbox.y2) / 2 - (fb.bbox.y1 + fb.bbox.y2) / 2),
                    )
                    caption_for_figure[nearest.block_id] = b.text
                    consumed_caption_ids.add(b.block_id)

            for lb in page.blocks:
                if lb.block_id in consumed_caption_ids:
                    continue
                if _should_skip_block(lb, repeating_headers):
                    continue

                # Start a new chapter on explicit chapter headings
                if lb.label == LayoutLabel.CHAPTER_TITLE or (
                    lb.label == LayoutLabel.SECTION_HEADER and is_chapter_heading(lb.text)
                ):
                    if current_chapter is not None and not current_chapter.blocks:
                        current_chapter.title_hindi = lb.text
                        current_chapter.start_page = min(current_chapter.start_page, page.page_number)
                    else:
                        current_chapter = Chapter(
                            chapter_number=len(chapters) + 1,
                            title_hindi=lb.text,
                            start_page=page.page_number,
                            end_page=page.page_number,
                        )
                        chapters.append(current_chapter)
                    continue

                chap = _ensure_chapter(page.page_number)
                chap.end_page = max(chap.end_page, page.page_number)

                if lb.label == LayoutLabel.FIGURE and lb.figure_crop_path:
                    fig_id = f"fig_{len(figures) + 1:03d}"
                    figures[fig_id] = FigureRecord(
                        figure_id=fig_id,
                        page_number=page.page_number,
                        block_id=lb.block_id,
                        kind=FigureKind.ARTWORK,  # Classified accurately in Stage 4
                        original_crop_path=lb.figure_crop_path,
                        final_image_path=lb.figure_crop_path,
                        caption_hindi=caption_for_figure.get(lb.block_id, ""),
                    )
                    block_counter += 1
                    chap.blocks.append(
                        BookBlock(
                            block_id=f"blk_{block_counter:05d}",
                            kind=LayoutLabel.FIGURE,
                            source_pages=[page.page_number],
                            hindi_text=caption_for_figure.get(lb.block_id, ""),
                            figure_id=fig_id,
                        )
                    )
                    continue

                # Refine verse detection even for blocks marked TEXT by OCR layout
                kind = lb.label
                if cfg.reconstruct.detect_verses and kind == LayoutLabel.TEXT:
                    if looks_like_verse(lb.text):
                        kind = LayoutLabel.VERSE

                # Cross-page and intra-page paragraph stitching for continuing prose
                if (
                    cfg.reconstruct.stitch_cross_page_paragraphs
                    and kind == LayoutLabel.TEXT
                    and chap.blocks
                    and chap.blocks[-1].kind == LayoutLabel.TEXT
                    and chap.blocks[-1].source_pages[-1] in (page.page_number - 1, page.page_number)
                    and not ends_sentence(chap.blocks[-1].hindi_text)
                ):
                    prev_blk = chap.blocks[-1]
                    prev_blk.hindi_text = _join_hindi_continuation(prev_blk.hindi_text, lb.text)
                    if page.page_number not in prev_blk.source_pages:
                        prev_blk.source_pages.append(page.page_number)
                    if lb.needs_review:
                        prev_blk.needs_review = True
                        if lb.review_reason:
                            prev_blk.review_reasons.append(lb.review_reason)
                    continue

                block_counter += 1
                chap.blocks.append(
                    BookBlock(
                        block_id=f"blk_{block_counter:05d}",
                        kind=kind,
                        source_pages=[page.page_number],
                        hindi_text=lb.text,
                        needs_review=lb.needs_review,
                        review_reasons=[lb.review_reason] if lb.review_reason else [],
                    )
                )

        if not metadata.title_hindi and chapters:
            metadata.title_hindi = chapters[0].title_hindi

        doc = BookDocument(metadata=metadata, chapters=chapters, figures=figures)
        ws.reconstructed_book_path.write_text(doc.model_dump_json(indent=2), encoding="utf-8")
        state.mark_stage_completed(
            "reconstruct",
            {"chapters": len(chapters), "figures": len(figures), "blocks": block_counter},
        )
        return doc
    except Exception as exc:
        state.mark_stage_failed("reconstruct", str(exc))
        raise
