"""Tests for Devanagari text utilities and Stage 2B cross-page book reconstruction."""

from __future__ import annotations

from pathlib import Path

from h2e.models import (
    BoundingBox,
    H2EConfig,
    IngestManifest,
    LayoutBlock,
    LayoutLabel,
    PageArtifact,
    PageOcrResult,
)
from h2e.pipeline.reconstruct import run_reconstruct_stage
from h2e.text_utils import (
    devanagari_ratio,
    is_chapter_heading,
    is_page_number_only,
    looks_garbled_ocr,
    looks_like_verse,
)
from h2e.workspace import BookWorkspace


def test_devanagari_and_verse_heuristics() -> None:
    assert devanagari_ratio("आत्मा अमर है") > 0.9
    assert devanagari_ratio("The soul is eternal") == 0.0
    assert is_page_number_only("१२")
    assert is_page_number_only("- 42 -")
    assert not is_page_number_only("अध्याय १")

    assert is_chapter_heading("अध्याय १ : आत्मज्ञान का मार्ग")
    assert looks_like_verse("ॐ असतो मा सद्गमय ।\nतमसो मा ज्योतिर्गमय ॥१॥")
    assert not looks_like_verse(
        "यह एक सामान्य गद्य अनुच्छेद है जो ध्यान और साधना के महत्व का विस्तार से वर्णन करता है।"
    )
    assert looks_garbled_ocr("@@@###$$$%%%^^^")
    assert not looks_garbled_ocr("ध्यान से मन शांत होता है।")


def test_reconstruct_strips_headers_and_stitches_cross_page_prose(tmp_path: Path) -> None:
    ws = BookWorkspace(tmp_path / "book_test")
    cfg = H2EConfig.load()
    cfg.reconstruct.min_repeating_header_pages = 2
    ws.initialize(config=cfg)

    manifest = IngestManifest(
        source_pdf="dummy.pdf",
        total_pdf_pages=2,
        total_logical_pages=2,
        pages=[
            PageArtifact(
                page_number=1,
                source_pdf_page=1,
                raw_image_path="ingest/raw_pages/page_0001.png",
                ocr_image_path="ingest/clean_pages/page_0001.png",
                width=1000,
                height=1400,
            ),
            PageArtifact(
                page_number=2,
                source_pdf_page=2,
                raw_image_path="ingest/raw_pages/page_0002.png",
                ocr_image_path="ingest/clean_pages/page_0002.png",
                width=1000,
                height=1400,
            ),
        ],
    )
    ws.ingest_manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")

    p1 = PageOcrResult(
        page_number=1,
        width=1000,
        height=1400,
        engine="tesseract",
        mean_confidence=0.92,
        blocks=[
            LayoutBlock(
                block_id="p1_hdr",
                page_number=1,
                label=LayoutLabel.PAGE_HEADER,
                bbox=BoundingBox(x1=300, y1=20, x2=700, y2=60),
                order=0,
                text="आत्म-बोध ग्रन्थ",
            ),
            LayoutBlock(
                block_id="p1_ch",
                page_number=1,
                label=LayoutLabel.SECTION_HEADER,
                bbox=BoundingBox(x1=200, y1=120, x2=800, y2=180),
                order=1,
                text="अध्याय १ : साधना का आरम्भ",
            ),
            LayoutBlock(
                block_id="p1_txt",
                page_number=1,
                label=LayoutLabel.TEXT,
                bbox=BoundingBox(x1=100, y1=220, x2=900, y2=400),
                order=2,
                text="मनुष्य जब अपने भीतर की शांति को खोजता है तो उसे धीरे-धीरे",
            ),
            LayoutBlock(
                block_id="p1_ftr",
                page_number=1,
                label=LayoutLabel.PAGE_FOOTER,
                bbox=BoundingBox(x1=450, y1=1330, x2=550, y2=1370),
                order=3,
                text="१",
            ),
        ],
    )

    p2 = PageOcrResult(
        page_number=2,
        width=1000,
        height=1400,
        engine="tesseract",
        mean_confidence=0.93,
        blocks=[
            LayoutBlock(
                block_id="p2_hdr",
                page_number=2,
                label=LayoutLabel.PAGE_HEADER,
                bbox=BoundingBox(x1=300, y1=20, x2=700, y2=60),
                order=0,
                text="आत्म-बोध ग्रन्थ",
            ),
            LayoutBlock(
                block_id="p2_txt",
                page_number=2,
                label=LayoutLabel.TEXT,
                bbox=BoundingBox(x1=100, y1=120, x2=900, y2=260),
                order=1,
                text="आत्मा के प्रकाश का अनुभव होने लगता है।",
            ),
            LayoutBlock(
                block_id="p2_verse",
                page_number=2,
                label=LayoutLabel.TEXT,
                bbox=BoundingBox(x1=220, y1=320, x2=780, y2=450),
                order=2,
                text="असतो मा सद्गमय ।\nतमसो मा ज्योतिर्गमय ॥१॥",
            ),
        ],
    )

    (ws.ocr_dir / "page_0001.json").write_text(p1.model_dump_json(), encoding="utf-8")
    (ws.ocr_dir / "page_0002.json").write_text(p2.model_dump_json(), encoding="utf-8")

    doc = run_reconstruct_stage(ws, cfg)
    assert len(doc.chapters) == 1
    ch = doc.chapters[0]
    assert ch.title_hindi == "अध्याय १ : साधना का आरम्भ"
    # Running header and page number stripped; 2 split paragraphs stitched into 1 + 1 verse block
    assert len(ch.blocks) == 2
    assert ch.blocks[0].source_pages == [1, 2]
    assert "धीरे-धीरे आत्मा के प्रकाश" in ch.blocks[0].hindi_text
    assert ch.blocks[1].kind == LayoutLabel.VERSE
