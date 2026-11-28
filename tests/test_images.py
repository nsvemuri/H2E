"""Tests for Stage 4: Smart artwork vs. labeled diagram classification, inpainting, and English rendering."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from h2e.models import (
    DiagramLabel,
    FigureKind,
    H2EConfig,
)
from h2e.pipeline.images import (
    _detect_diagram_labels,
    classify_figure,
    inpaint_diagram,
    render_english_labels,
)


def _find_devanagari_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        "/System/Library/Fonts/Kohinoor.ttc",
        "/System/Library/Fonts/Supplemental/DevanagariMT.ttc",
        "/System/Library/Fonts/Supplemental/ITFDevanagari.ttc",
    ]
    for c in candidates:
        if Path(c).exists():
            return ImageFont.truetype(c, size=size)
    raise RuntimeError("No macOS Devanagari system font found for test fixture.")


def test_diagram_detection_inpaint_and_english_overlay(tmp_path: Path) -> None:
    # 1. Create a synthetic chakra diagram with two clear Hindi labels
    diag_path = tmp_path / "chakra_diagram.png"
    img = Image.new("RGB", (600, 420), color=(252, 249, 240))
    draw = ImageDraw.Draw(img)
    # Draw diagrammatic circles and vertical spine axis
    draw.line([(160, 50), (160, 370)], fill=(90, 60, 30), width=4)
    draw.ellipse([(125, 80), (195, 150)], outline=(140, 80, 20), width=4)
    draw.ellipse([(125, 250), (195, 320)], outline=(140, 80, 20), width=4)
    draw.line([(195, 115), (255, 115)], fill=(90, 60, 30), width=3)
    draw.line([(195, 285), (255, 285)], fill=(90, 60, 30), width=3)

    font = _find_devanagari_font(34)
    draw.text((270, 96), "सहस्रार चक्र", fill=(20, 20, 20), font=font)
    draw.text((270, 266), "अनाहत चक्र", fill=(20, 20, 20), font=font)
    img.save(diag_path)

    cfg = H2EConfig.load()
    cfg.images.use_vlm_tiebreaker = False

    labels = _detect_diagram_labels(diag_path, cfg.ocr.tesseract_lang)
    assert len(labels) >= 2
    kind, _reason = classify_figure(diag_path, labels, cfg, llm=None)
    assert kind == FigureKind.LABELED_DIAGRAM

    # 2. Inpaint Hindi labels and render English labels cleanly
    inpainted = tmp_path / "inpainted.png"
    method = inpaint_diagram(diag_path, labels, inpainted, cfg.images)
    assert method == "opencv"
    assert inpainted.exists()

    for idx, lbl in enumerate(labels):
        lbl.english_text = "Crown Chakra" if idx == 0 else "Heart Chakra"

    localized = tmp_path / "localized.png"
    render_english_labels(inpainted, labels, localized, cfg.images)
    assert localized.exists()
    assert localized.stat().st_size > 1000


def test_artwork_without_text_classified_as_artwork(tmp_path: Path) -> None:
    art_path = tmp_path / "lotus_art.png"
    img = Image.new("RGB", (400, 400), color=(240, 210, 160))
    draw = ImageDraw.Draw(img)
    draw.ellipse([(80, 80), (320, 320)], fill=(210, 120, 80), outline=(120, 50, 20), width=5)
    img.save(art_path)

    cfg = H2EConfig.load()
    cfg.images.use_vlm_tiebreaker = False
    labels: list[DiagramLabel] = []
    kind, _ = classify_figure(art_path, labels, cfg, llm=None)
    assert kind == FigureKind.ARTWORK
