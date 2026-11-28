"""Tests for Quality Gate, SQLite Budget Cap, Markdown Export, and Typst PDF Compilation."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from h2e.llm import HybridLlmClient
from h2e.models import (
    BookBlock,
    BookDocument,
    BookGlossary,
    BookMetadata,
    Chapter,
    FigureKind,
    FigureRecord,
    GlossaryEntry,
    H2EConfig,
    LayoutLabel,
)
from h2e.pipeline.compile_pdf import run_build_stage
from h2e.pipeline.translate import evaluate_translation_quality, export_chapters_markdown
from h2e.state import BudgetExceededError, ProjectState
from h2e.workspace import BookWorkspace


def test_quality_gate_catches_devanagari_leak_and_truncation() -> None:
    cfg = H2EConfig.load().translation
    gloss = [
        GlossaryEntry(hindi="आत्मा", iast="Ātman", english="Ātman (the Self)", keep_transliterated=True),
        GlossaryEntry(hindi="ब्रह्म", iast="Brahman", english="Brahman", keep_transliterated=True),
    ]
    src = "आत्मा और ब्रह्म की एकता का अनुभव ध्यान और साधना से प्राप्त होता है।"

    # Good translation passes
    good = evaluate_translation_quality(
        src,
        "The unity of Ātman and Brahman is realized through sustained meditation and spiritual practice.",
        gloss,
        cfg,
    )
    assert good.passed

    # Untranslated Devanagari leak fails
    leaked = evaluate_translation_quality(
        src,
        "The unity of आत्मा और ब्रह्म is realized through meditation.",
        gloss,
        cfg,
    )
    assert not leaked.passed
    assert any("Devanagari leakage" in issue for issue in leaked.issues)

    # Truncated output fails
    short = evaluate_translation_quality(src, "Unity.", gloss, cfg)
    assert not short.passed


def test_sqlite_budget_cap_enforces_hard_limit(tmp_path: Path) -> None:
    state = ProjectState(tmp_path / "state.sqlite")
    state.record_usage(
        stage="translate_verse",
        item_key="blk_1",
        tier="cloud",
        provider="gemini",
        model="gemini/gemini-2.5-pro",
        prompt_tokens=1000,
        completion_tokens=400,
        cost_usd=0.45,
    )
    assert state.total_cloud_spend() == pytest.approx(0.45)
    assert state.remaining_budget(0.50) == pytest.approx(0.05)
    assert not state.can_spend(0.10, max_budget_usd=0.50)

    cfg = H2EConfig.load().translation
    cfg.cloud_enabled = True
    cfg.max_budget_usd = 0.45
    client = HybridLlmClient(cfg, state)
    with pytest.raises(BudgetExceededError):
        client.chat_cloud(
            system_prompt="sys",
            user_prompt="translate this long passage " * 50,
            stage="translate_prose",
            item_key="blk_2",
        )


def test_markdown_export_and_typst_pdf_build(tmp_path: Path) -> None:
    ws = BookWorkspace(tmp_path / "atman_book")
    cfg = H2EConfig.load()
    ws.initialize(config=cfg, title_english="Light of the Self", author_english="Swami Vidyananda")

    # Create a sample figure asset
    fig_path = ws.book_figures_dir / "fig_001.png"
    im = Image.new("RGB", (320, 200), color=(245, 238, 224))
    draw = ImageDraw.Draw(im)
    draw.ellipse([(110, 40), (210, 140)], outline=(120, 70, 30), width=4)
    im.save(fig_path)

    doc = BookDocument(
        metadata=BookMetadata(
            slug="atman_book",
            title_hindi="आत्म-प्रकाश",
            title_english="Light of the Self",
            author_english="Swami Vidyananda",
        ),
        chapters=[
            Chapter(
                chapter_number=1,
                title_hindi="अध्याय १ : ध्यान का पथ",
                title_english="Chapter 1: The Path of Meditation",
                start_page=1,
                end_page=2,
                blocks=[
                    BookBlock(
                        block_id="blk_1",
                        kind=LayoutLabel.TEXT,
                        source_pages=[1],
                        hindi_text="ध्यान आत्मा की स्वाभाविक अवस्था है।",
                        english_text="Meditation is the natural repose of *Ātman*, quiet and luminous.",
                    ),
                    BookBlock(
                        block_id="blk_2",
                        kind=LayoutLabel.VERSE,
                        source_pages=[1],
                        hindi_text="असतो मा सद्गमय ।\nतमसो मा ज्योतिर्गमय ॥",
                        iast_text="asato mā sadgamaya |\ntamaso mā jyotirgamaya ||",
                        english_text="Lead me from the unreal to the Real;\nLead me from darkness into Light.",
                    ),
                    BookBlock(
                        block_id="blk_3",
                        kind=LayoutLabel.FIGURE,
                        source_pages=[2],
                        figure_id="fig_001",
                        english_text="Figure 1: Contemplative Emblem of Inner Light",
                    ),
                ],
            )
        ],
        figures={
            "fig_001": FigureRecord(
                figure_id="fig_001",
                page_number=2,
                block_id="p0002_fig00",
                kind=FigureKind.ARTWORK,
                original_crop_path="book/assets/figures/fig_001.png",
                final_image_path="book/assets/figures/fig_001.png",
                caption_english="Figure 1: Contemplative Emblem of Inner Light",
            )
        },
    )

    glossary = BookGlossary(
        book_slug="atman_book",
        entries=[
            GlossaryEntry(
                hindi="आत्मा",
                iast="Ātman",
                english="Ātman (the Self)",
                definition="The indwelling eternal Self.",
            )
        ],
    )
    glossary.save(ws.glossary_path)
    export_chapters_markdown(ws, doc)

    pdf_path = run_build_stage(ws, cfg)
    assert pdf_path.exists()
    assert pdf_path.stat().st_size > 10_000
