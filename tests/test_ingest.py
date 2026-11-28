"""Tests for Stage 1: PDF ingestion, spread splitting, border cropping, and deskew."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf

from h2e.models import H2EConfig, IngestConfig
from h2e.pipeline.ingest import (
    crop_dark_scanner_borders,
    estimate_skew_angle,
    parse_page_spec,
    rotate_image,
    run_ingest,
    split_spread_if_needed,
)
from h2e.workspace import BookWorkspace


def test_parse_page_spec() -> None:
    assert parse_page_spec(None, 4) == [1, 2, 3, 4]
    assert parse_page_spec("1-3, 5, 7-8", 10) == [1, 2, 3, 5, 7, 8]
    assert parse_page_spec("0-2, 99", 5) == [1, 2]


def test_split_spread_detects_2up_and_preserves_single() -> None:
    cfg = IngestConfig(auto_split_spreads=True, spread_aspect_ratio_threshold=1.28)

    # Portrait single page -> not split
    single = np.full((1000, 700, 3), 245, dtype=np.uint8)
    parts_single = split_spread_if_needed(single, cfg)
    assert len(parts_single) == 1
    assert parts_single[0][0] == "single"

    # Landscape 2-up spread with central gutter -> split cleanly into left & right
    spread = np.full((800, 1400, 3), 245, dtype=np.uint8)
    # Draw simulated text lines on left and right pages
    for y in range(100, 700, 40):
        cv2.line(spread, (80, y), (620, y), (30, 30, 30), 4)
        cv2.line(spread, (780, y), (1320, y), (30, 30, 30), 4)
    # Dark spine gutter around x=700
    spread[:, 690:710] = 90

    parts_spread = split_spread_if_needed(spread, cfg)
    assert len(parts_spread) == 2
    assert parts_spread[0][0] == "left"
    assert parts_spread[1][0] == "right"
    assert 620 <= parts_spread[0][1].shape[1] <= 780


def test_crop_dark_scanner_borders() -> None:
    img = np.full((600, 400, 3), 240, dtype=np.uint8)
    img[:20, :] = 10
    img[-15:, :] = 10
    img[:, :12] = 10
    img[:, -12:] = 10
    cropped = crop_dark_scanner_borders(img)
    assert cropped.shape[0] < 600
    assert cropped.shape[1] < 400


def test_deskew_recovers_rotation() -> None:
    # Draw horizontal text-like bars (simulating Devanagari shirorekha lines)
    canvas = np.full((600, 500), 255, dtype=np.uint8)
    for y in range(100, 500, 35):
        cv2.line(canvas, (70, y), (430, y), 20, 4)
    skewed = rotate_image(canvas, 3.2)
    est = estimate_skew_angle(skewed, max_angle=8.0)
    # Rotating skewed image by est should cancel +3.2 deg (est near -3.2)
    assert abs(est + 3.2) < 0.7


def test_run_ingest_end_to_end_resumable(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=600)
    page.insert_text((72, 100), "Sample Page 1", fontsize=18)
    doc.save(pdf_path)
    doc.close()

    ws = BookWorkspace(tmp_path / "projects" / "sample")
    cfg = H2EConfig.load()
    cfg.ingest.dpi = 150
    ws.initialize(source_pdf=pdf_path, config=cfg)

    m1 = run_ingest(ws, pdf_path, cfg)
    assert m1.total_logical_pages == 1
    assert (ws.root / m1.pages[0].raw_image_path).exists()
    assert (ws.root / m1.pages[0].ocr_image_path).exists()

    # Re-running without --force uses SQLite checkpoint
    m2 = run_ingest(ws, pdf_path, cfg)
    assert m2.total_logical_pages == 1
