"""Stage 2: Local layout analysis, Devanagari OCR (Surya MPS + Tesseract), and crop VLM repair."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytesseract
from PIL import Image

from h2e.llm import HybridLlmClient
from h2e.memory import release_torch_memory
from h2e.models import (
    BoundingBox,
    H2EConfig,
    IngestManifest,
    LayoutBlock,
    LayoutLabel,
    OcrLine,
    PageArtifact,
    PageOcrResult,
)
from h2e.progress import Heartbeat, log
from h2e.state import BudgetExceededError, ProjectState
from h2e.text_utils import (
    devanagari_ratio,
    is_chapter_heading,
    looks_garbled_ocr,
    looks_like_verse,
    normalize_devanagari,
)
from h2e.workspace import BookWorkspace

_SURYA_LABEL_MAP: dict[str, LayoutLabel] = {
    "text": LayoutLabel.TEXT,
    "paragraph": LayoutLabel.TEXT,
    "sectionheader": LayoutLabel.SECTION_HEADER,
    "section-header": LayoutLabel.SECTION_HEADER,
    "title": LayoutLabel.CHAPTER_TITLE,
    "footnote": LayoutLabel.FOOTNOTE,
    "picture": LayoutLabel.FIGURE,
    "figure": LayoutLabel.FIGURE,
    "image": LayoutLabel.FIGURE,
    "caption": LayoutLabel.CAPTION,
    "pageheader": LayoutLabel.PAGE_HEADER,
    "page-header": LayoutLabel.PAGE_HEADER,
    "pagefooter": LayoutLabel.PAGE_FOOTER,
    "page-footer": LayoutLabel.PAGE_FOOTER,
    "table": LayoutLabel.TABLE,
}

_OCR_REPAIR_SYSTEM = (
    "You are an expert Devanagari (Hindi and Sanskrit) paleographer and OCR specialist. "
    "Transcribe the EXACT Hindi/Sanskrit text visible in the cropped scan image. "
    "Preserve matras, chandrabindu, visarga, halant, danda (।), double danda (॥), and line breaks. "
    "Do NOT translate, explain, or add commentary—return ONLY the faithful transcription."
)


def _map_surya_label(raw_label: str) -> LayoutLabel:
    key = raw_label.lower().replace(" ", "").replace("_", "")
    return _SURYA_LABEL_MAP.get(key, LayoutLabel.TEXT)


def _crop_and_save(image_path: Path, bbox: BoundingBox, dest_path: Path, pad: int = 6) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as img:
        w, h = img.size
        x1, y1, x2, y2 = bbox.as_int_tuple(w, h)
        crop = img.crop((max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)))
        crop.save(dest_path)
    return dest_path


def _bbox_iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def _bbox_contains_center(outer: BoundingBox, inner: BoundingBox) -> bool:
    cx = (inner.x1 + inner.x2) / 2.0
    cy = (inner.y1 + inner.y2) / 2.0
    return outer.x1 <= cx <= outer.x2 and outer.y1 <= cy <= outer.y2


# ---------------------------------------------------------------------------
# Engine A: Surya OCR (Apple Silicon MPS / CPU) — unified layout + Devanagari
# ---------------------------------------------------------------------------


def _surya_available() -> bool:
    try:
        import surya  # noqa: F401

        return True
    except Exception:
        return False


def _run_surya_batch(
    ws: BookWorkspace,
    pages: list[PageArtifact],
    cfg: H2EConfig,
) -> list[PageOcrResult]:
    """Run Surya layout + OCR over a mini-batch of pages and return structured results."""
    # Support both Surya 0.8+ predictor API and legacy functional API gracefully
    first = pages[0].page_number
    last = pages[-1].page_number
    log(f"[ocr] loading Surya for pages {first}-{last}")
    pil_images = [Image.open(ws.root / p.ocr_image_path).convert("RGB") for p in pages]
    results: list[PageOcrResult] = []

    try:
        from surya.detection import DetectionPredictor
        from surya.layout import LayoutPredictor
        from surya.recognition import RecognitionPredictor

        with Heartbeat(f"[ocr] Surya is still reading pages {first}-{last}"):
            det_predictor = DetectionPredictor()
            rec_predictor = RecognitionPredictor()
            layout_predictor = LayoutPredictor()

            layout_preds = layout_predictor(pil_images)
            langs_batch = [cfg.ocr.languages for _ in pil_images]
            ocr_preds = rec_predictor(pil_images, langs_batch, det_predictor=det_predictor)

            for page_art, lp, op in zip(pages, layout_preds, ocr_preds):
                results.append(_assemble_surya_page(ws, page_art, lp, op))

            del det_predictor, rec_predictor, layout_predictor
    finally:
        for im in pil_images:
            im.close()
        release_torch_memory()

    return results


def _assemble_surya_page(
    ws: BookWorkspace,
    page_art: PageArtifact,
    layout_pred: Any,
    ocr_pred: Any,
) -> PageOcrResult:
    ocr_lines: list[OcrLine] = []
    for tl in getattr(ocr_pred, "text_lines", []):
        bb = tl.bbox
        text = normalize_devanagari(getattr(tl, "text", "") or "")
        conf = float(getattr(tl, "confidence", 0.85) or 0.85)
        if text:
            ocr_lines.append(
                OcrLine(
                    text=text,
                    bbox=BoundingBox(x1=bb[0], y1=bb[1], x2=bb[2], y2=bb[3]),
                    confidence=conf,
                    engine="surya",
                )
            )

    raw_layout_boxes = getattr(layout_pred, "bboxes", [])
    blocks: list[LayoutBlock] = []
    assigned_line_ids: set[int] = set()

    for idx, lb in enumerate(raw_layout_boxes):
        bb = lb.bbox
        bbox = BoundingBox(x1=bb[0], y1=bb[1], x2=bb[2], y2=bb[3])
        label = _map_surya_label(str(getattr(lb, "label", "Text")))
        order = int(getattr(lb, "position", idx))
        block_id = f"p{page_art.page_number:04d}_b{idx:03d}"

        figure_crop_rel: str | None = None
        if label == LayoutLabel.FIGURE:
            crop_dest = ws.figures_dir / f"{block_id}_raw.png"
            _crop_and_save(ws.root / page_art.raw_image_path, bbox, crop_dest, pad=4)
            figure_crop_rel = str(crop_dest.relative_to(ws.root))
            # Exclude lines inside figure boxes from body prose (handled by Stage 4 diagram pipeline)
            for li, line in enumerate(ocr_lines):
                if _bbox_contains_center(bbox, line.bbox):
                    assigned_line_ids.add(li)
            blocks.append(
                LayoutBlock(
                    block_id=block_id,
                    page_number=page_art.page_number,
                    label=label,
                    bbox=bbox,
                    order=order,
                    confidence=float(getattr(lb, "confidence", 0.9) or 0.9),
                    engine="surya",
                    figure_crop_path=figure_crop_rel,
                )
            )
            continue

        matched_lines: list[OcrLine] = []
        for li, line in enumerate(ocr_lines):
            if li in assigned_line_ids:
                continue
            if _bbox_contains_center(bbox, line.bbox) or _bbox_iou(bbox, line.bbox) > 0.2:
                matched_lines.append(line)
                assigned_line_ids.add(li)

        matched_lines.sort(key=lambda ln: (ln.bbox.y1, ln.bbox.x1))
        text = normalize_devanagari("\n".join(ln.text for ln in matched_lines))
        mean_conf = (
            sum(ln.confidence for ln in matched_lines) / len(matched_lines)
            if matched_lines
            else 1.0
        )
        if text:
            blocks.append(
                LayoutBlock(
                    block_id=block_id,
                    page_number=page_art.page_number,
                    label=label,
                    bbox=bbox,
                    order=order,
                    text=text,
                    lines=matched_lines,
                    confidence=round(mean_conf, 4),
                    engine="surya",
                )
            )

    # Capture any OCR lines missed by layout boxes as fallback text blocks
    orphan_lines = [ln for i, ln in enumerate(ocr_lines) if i not in assigned_line_ids]
    if orphan_lines:
        orphan_lines.sort(key=lambda ln: (ln.bbox.y1, ln.bbox.x1))
        for j, ln in enumerate(orphan_lines):
            blocks.append(
                LayoutBlock(
                    block_id=f"p{page_art.page_number:04d}_o{j:03d}",
                    page_number=page_art.page_number,
                    label=LayoutLabel.TEXT,
                    bbox=ln.bbox,
                    order=len(blocks) + j,
                    text=ln.text,
                    lines=[ln],
                    confidence=round(ln.confidence, 4),
                    engine="surya",
                )
            )

    blocks.sort(key=lambda b: (b.order, b.bbox.y1, b.bbox.x1))
    text_blocks = [b for b in blocks if b.text]
    mean_page_conf = (
        sum(b.confidence for b in text_blocks) / len(text_blocks) if text_blocks else 1.0
    )
    return PageOcrResult(
        page_number=page_art.page_number,
        width=page_art.width,
        height=page_art.height,
        engine="surya",
        mean_confidence=round(mean_page_conf, 4),
        blocks=blocks,
    )


# ---------------------------------------------------------------------------
# Engine B: OpenCV Layout Detection + Tesseract 5 (hin+san+eng)
# ---------------------------------------------------------------------------


def _detect_figure_regions_opencv(raw_bgr: np.ndarray, ocr_gray: np.ndarray) -> list[BoundingBox]:
    """Detect embedded illustrations, photos, and framed diagrams on a scanned page.

    Uses two complementary visual cues while rejecting ordinary Devanagari text paragraphs:
    1. Saturated color artwork / photos (deity portraits, colored charts, painted plates).
    2. Large single connected graphical structures (diagram frames, large geometric drawings,
       or dense halftone/photographic regions) without dilating adjacent text lines together.
    """
    h, w = raw_bgr.shape[:2]
    page_area = float(h * w)
    min_fig_area = page_area * 0.035
    max_fig_area = page_area * 0.85

    candidates: list[BoundingBox] = []

    # Cue 1: Color / high-chroma regions (require real color saturation, not warm parchment tint)
    hsv = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2HSV)
    sat_mask = ((hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 40)).astype(np.uint8) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 40), max(15, h // 40)))
    sat_closed = cv2.morphologyEx(sat_mask, cv2.MORPH_CLOSE, k_close)
    contours, _ = cv2.findContours(sat_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = float(bw * bh)
        if min_fig_area <= area <= max_fig_area and bw > w * 0.14 and bh > h * 0.10:
            sat_fill = float(np.count_nonzero(sat_mask[y : y + bh, x : x + bw])) / max(1.0, area)
            if sat_fill >= 0.08:
                candidates.append(BoundingBox(x1=x, y1=y, x2=x + bw, y2=y + bh))

    # Cue 2: Undilated large connected components (frames, circles, yantras, grayscale illustrations)
    # Normal Devanagari words are at most ~1-2% of page height; a single connected component
    # spanning >14% width AND >10% height is reliably a diagram frame or illustration.
    _, inv_bin = cv2.threshold(ocr_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Minimal 3x3 close bridges 1-pixel scan gaps in diagram borders without merging text lines
    k_tiny = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    conn_bin = cv2.morphologyEx(inv_bin, cv2.MORPH_CLOSE, k_tiny)
    contours2, _ = cv2.findContours(conn_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours2:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = float(bw * bh)
        if min_fig_area <= area <= max_fig_area and bw > w * 0.18 and bh > h * 0.12:
            candidates.append(BoundingBox(x1=x, y1=y, x2=x + bw, y2=y + bh))

    # Merge overlapping candidate figure boxes
    merged: list[BoundingBox] = []
    for box in sorted(candidates, key=lambda b: b.area, reverse=True):
        overlapped = False
        for i, existing in enumerate(merged):
            if _bbox_iou(existing, box) > 0.18 or _bbox_contains_center(existing, box):
                merged[i] = BoundingBox(
                    x1=min(existing.x1, box.x1),
                    y1=min(existing.y1, box.y1),
                    x2=max(existing.x2, box.x2),
                    y2=max(existing.y2, box.y2),
                )
                overlapped = True
                break
        if not overlapped:
            merged.append(box)

    return merged


def _run_tesseract_page(
    ws: BookWorkspace,
    page_art: PageArtifact,
    cfg: H2EConfig,
) -> PageOcrResult:
    """Run OpenCV figure detection + Tesseract 5 (hin+san+eng) structured OCR on a single page."""
    raw_bgr = cv2.imread(str(ws.root / page_art.raw_image_path), cv2.IMREAD_COLOR)
    ocr_gray = cv2.imread(str(ws.root / page_art.ocr_image_path), cv2.IMREAD_GRAYSCALE)
    h, w = ocr_gray.shape[:2]

    log(f"[ocr] page {page_art.page_number}: detecting embedded figures")
    figure_boxes = _detect_figure_regions_opencv(raw_bgr, ocr_gray)
    log(
        f"[ocr] page {page_art.page_number}: reading Devanagari with Tesseract "
        f"({cfg.ocr.tesseract_lang})"
    )

    # Mask out figure regions before running body-text Tesseract so diagram labels
    # don't bleed into body prose (Stage 4 handles diagram labels separately).
    text_only_gray = ocr_gray.copy()
    for fb in figure_boxes:
        x1, y1, x2, y2 = fb.as_int_tuple(w, h)
        text_only_gray[y1:y2, x1:x2] = 255

    with Heartbeat(f"[ocr] page {page_art.page_number}: Tesseract is still reading this page"):
        data = pytesseract.image_to_data(
            text_only_gray,
            lang=cfg.ocr.tesseract_lang,
            config="--oem 1 --psm 3",
            output_type=pytesseract.Output.DICT,
        )
    log(f"[ocr] page {page_art.page_number}: Tesseract finished, assembling reading order")

    # Group words into (block_num, par_num, line_num)
    grouped_lines: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    n_items = len(data["text"])
    for i in range(n_items):
        word = (data["text"][i] or "").strip()
        conf_raw = float(data["conf"][i])
        if not word or conf_raw < 0:
            continue
        key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
        grouped_lines.setdefault(key, []).append(
            {
                "word": word,
                "conf": conf_raw / 100.0,
                "x1": int(data["left"][i]),
                "y1": int(data["top"][i]),
                "x2": int(data["left"][i]) + int(data["width"][i]),
                "y2": int(data["top"][i]) + int(data["height"][i]),
            }
        )

    # Group lines into paragraphs (block_num, par_num)
    grouped_pars: dict[tuple[int, int], list[OcrLine]] = {}
    for (bnum, pnum, _lnum), words in grouped_lines.items():
        words.sort(key=lambda d: d["x1"])
        line_text = normalize_devanagari(" ".join(d["word"] for d in words))
        if not line_text:
            continue
        bbox = BoundingBox(
            x1=min(d["x1"] for d in words),
            y1=min(d["y1"] for d in words),
            x2=max(d["x2"] for d in words),
            y2=max(d["y2"] for d in words),
        )
        conf = sum(d["conf"] for d in words) / len(words)
        grouped_pars.setdefault((bnum, pnum), []).append(
            OcrLine(text=line_text, bbox=bbox, confidence=round(conf, 4), engine="tesseract")
        )

    blocks: list[LayoutBlock] = []
    # Add figure blocks first
    for idx, fb in enumerate(figure_boxes):
        block_id = f"p{page_art.page_number:04d}_fig{idx:02d}"
        crop_dest = ws.figures_dir / f"{block_id}_raw.png"
        _crop_and_save(ws.root / page_art.raw_image_path, fb, crop_dest, pad=4)
        blocks.append(
            LayoutBlock(
                block_id=block_id,
                page_number=page_art.page_number,
                label=LayoutLabel.FIGURE,
                bbox=fb,
                order=0,
                confidence=0.90,
                engine="opencv",
                figure_crop_path=str(crop_dest.relative_to(ws.root)),
            )
        )

    # Estimate typical body font height for heading/footnote classification
    all_line_heights = [
        ln.bbox.height for lines in grouped_pars.values() for ln in lines if ln.bbox.height > 8
    ]
    median_lh = float(np.median(all_line_heights)) if all_line_heights else 28.0

    for idx, (_par_key, lines) in enumerate(grouped_pars.items()):
        lines.sort(key=lambda ln: ln.bbox.y1)
        bbox = BoundingBox(
            x1=min(ln.bbox.x1 for ln in lines),
            y1=min(ln.bbox.y1 for ln in lines),
            x2=max(ln.bbox.x2 for ln in lines),
            y2=max(ln.bbox.y2 for ln in lines),
        )
        text = normalize_devanagari("\n".join(ln.text for ln in lines))
        if not text:
            continue
        mean_conf = sum(ln.confidence for ln in lines) / len(lines)
        avg_lh = sum(ln.bbox.height for ln in lines) / len(lines)
        avg_w_ratio = (sum(ln.bbox.width for ln in lines) / len(lines)) / max(1.0, float(w))

        # Classify block label heuristically
        label = LayoutLabel.TEXT
        if bbox.y2 < h * cfg.reconstruct.header_band_ratio and len(lines) <= 2:
            label = LayoutLabel.PAGE_HEADER
        elif bbox.y1 > h * (1.0 - cfg.reconstruct.footer_band_ratio) and len(lines) <= 2:
            label = LayoutLabel.PAGE_FOOTER
        elif is_chapter_heading(text) or (avg_lh > median_lh * 1.28 and len(lines) <= 2):
            label = LayoutLabel.SECTION_HEADER
        elif cfg.reconstruct.detect_verses and looks_like_verse(text, avg_w_ratio):
            label = LayoutLabel.VERSE
        elif _is_near_figure_caption(bbox, figure_boxes, h) and len(lines) <= 3:
            label = LayoutLabel.CAPTION
        elif bbox.y1 > h * 0.78 and avg_lh < median_lh * 0.85:
            label = LayoutLabel.FOOTNOTE

        blocks.append(
            LayoutBlock(
                block_id=f"p{page_art.page_number:04d}_b{idx:03d}",
                page_number=page_art.page_number,
                label=label,
                bbox=bbox,
                order=0,
                text=text,
                lines=lines,
                confidence=round(mean_conf, 4),
                engine="tesseract",
            )
        )

    # Sort blocks in reading order (top-to-bottom, left-to-right)
    blocks.sort(key=lambda b: (round(b.bbox.y1 / 25.0), b.bbox.x1))
    for i, b in enumerate(blocks):
        b.order = i

    text_blocks = [b for b in blocks if b.text]
    mean_page_conf = (
        sum(b.confidence for b in text_blocks) / len(text_blocks) if text_blocks else 1.0
    )
    return PageOcrResult(
        page_number=page_art.page_number,
        width=w,
        height=h,
        engine="tesseract",
        mean_confidence=round(mean_page_conf, 4),
        blocks=blocks,
    )


def _is_near_figure_caption(
    text_bbox: BoundingBox, figure_boxes: list[BoundingBox], page_h: int
) -> bool:
    for fb in figure_boxes:
        horiz_overlap = min(text_bbox.x2, fb.x2) - max(text_bbox.x1, fb.x1)
        if horiz_overlap <= 0:
            continue
        gap_below = text_bbox.y1 - fb.y2
        gap_above = fb.y1 - text_bbox.y2
        if (-10 <= gap_below <= page_h * 0.06) or (-10 <= gap_above <= page_h * 0.04):
            return True
    return False


# ---------------------------------------------------------------------------
# Crop-only VLM repair (Tier 1 Local Ollama gemma3:12b -> Tier 2 Cloud VLM)
# ---------------------------------------------------------------------------


def _repair_low_confidence_blocks(
    ws: BookWorkspace,
    page_art: PageArtifact,
    page_res: PageOcrResult,
    cfg: H2EConfig,
    llm: HybridLlmClient,
    state: ProjectState,
) -> int:
    if not (cfg.ocr.enable_local_vlm_repair or cfg.ocr.enable_cloud_vlm_fallback):
        return 0

    ollama_ready = cfg.ocr.enable_local_vlm_repair and llm.is_ollama_available()
    repairs = 0

    for block in page_res.blocks:
        if block.label in (LayoutLabel.FIGURE, LayoutLabel.PAGE_HEADER, LayoutLabel.PAGE_FOOTER):
            continue
        if not block.text:
            continue

        low_conf = block.confidence < cfg.ocr.min_line_confidence
        garbled = looks_garbled_ocr(block.text)
        if not (low_conf or garbled):
            continue

        if repairs >= cfg.ocr.max_vlm_repairs_per_page:
            block.needs_review = True
            block.review_reason = f"Low OCR confidence ({block.confidence:.2f}); repair cap reached"
            state.add_review_flag(
                stage="ocr",
                item_key=block.block_id,
                page_number=page_art.page_number,
                severity="medium",
                reason=block.review_reason,
                snippet=block.text,
            )
            continue

        crop_path = ws.ocr_crops_dir / f"{block.block_id}.png"
        _crop_and_save(ws.root / page_art.ocr_image_path, block.bbox, crop_path, pad=10)

        repaired_text: str | None = None
        if ollama_ready:
            try:
                log(
                    f"[ocr] page {page_art.page_number} block {block.block_id}: "
                    f"asking the local vision model to reread a low-confidence crop "
                    f"({block.confidence:.0%})"
                )
                with Heartbeat(
                    f"[ocr] page {page_art.page_number}: waiting on the local vision model"
                ):
                    resp = llm.chat_local(
                        system_prompt=_OCR_REPAIR_SYSTEM,
                        user_prompt="Transcribe the exact Hindi/Sanskrit text in this cropped scan.",
                        stage="ocr_repair",
                        item_key=block.block_id,
                        image_path=crop_path,
                        temperature=0.0,
                    )
                candidate = normalize_devanagari(resp.text)
                if candidate and not looks_garbled_ocr(candidate):
                    repaired_text = candidate
                    block.engine = f"{block.engine}+ollama_vlm"
                    block.confidence = max(block.confidence, 0.85)
                    repairs += 1
            except Exception:
                pass

        # Tier 2: Optional budget-guarded cloud VLM fallback only if local repair failed
        if (
            repaired_text is None
            and cfg.ocr.enable_cloud_vlm_fallback
            and cfg.translation.cloud_enabled
        ):
            try:
                resp = llm.chat_cloud(
                    system_prompt=_OCR_REPAIR_SYSTEM,
                    user_prompt="Transcribe the exact Hindi/Sanskrit text in this cropped scan.",
                    stage="ocr_repair",
                    item_key=block.block_id,
                    image_path=crop_path,
                    temperature=0.0,
                    notes=f"OCR crop fallback (orig conf {block.confidence:.2f})",
                )
                candidate = normalize_devanagari(resp.text)
                if candidate:
                    repaired_text = candidate
                    block.engine = f"{block.engine}+cloud_vlm"
                    block.confidence = max(block.confidence, 0.90)
                    repairs += 1
            except BudgetExceededError as exc:
                block.needs_review = True
                block.review_reason = f"Low OCR confidence ({block.confidence:.2f}); {exc}"
            except Exception as exc:
                block.needs_review = True
                block.review_reason = f"Cloud OCR repair error: {exc}"

        if repaired_text:
            block.text = repaired_text
            for ln in block.lines:
                ln.repaired = True
        else:
            block.needs_review = True
            block.review_reason = block.review_reason or (
                f"Low OCR confidence ({block.confidence:.2f}, deva_ratio={devanagari_ratio(block.text):.2f})"
            )
            state.add_review_flag(
                stage="ocr",
                item_key=block.block_id,
                page_number=page_art.page_number,
                severity="high" if garbled else "medium",
                reason=block.review_reason,
                snippet=block.text,
            )

    page_res.vlm_repairs = repairs
    return repairs


def run_ocr_stage(ws: BookWorkspace, cfg: H2EConfig, force: bool = False) -> list[PageOcrResult]:
    """Execute Stage 2 (Layout + Devanagari OCR + Crop VLM Repair) with M1 memory discipline."""
    if not ws.ingest_manifest_path.exists():
        raise FileNotFoundError(
            f"Ingest manifest missing at {ws.ingest_manifest_path}. Run `h2e ingest` first."
        )

    manifest = IngestManifest.model_validate_json(
        ws.ingest_manifest_path.read_text(encoding="utf-8")
    )
    state = ProjectState(ws.state_db_path)
    state.mark_stage_started("ocr", {"primary_engine": cfg.ocr.primary_engine})
    if force:
        state.clear_stage_checkpoints("ocr")
        state.clear_stage_checkpoints("ocr_layout")
        state.clear_review_flags("ocr")

    use_surya = cfg.ocr.primary_engine == "surya" and _surya_available()
    effective_engine = "surya" if use_surya else "tesseract"

    try:
        results_by_page: dict[int, PageOcrResult] = {}
        needs_recognition: list[PageArtifact] = []
        needs_repair: list[PageArtifact] = []

        for page_art in manifest.pages:
            item_key = f"page_{page_art.page_number:04d}"
            out_json = ws.ocr_dir / f"{item_key}.json"
            existing = None if force else _load_saved_page(out_json)
            if existing is not None and _page_is_final(existing, state, item_key):
                existing.finalized = True
                results_by_page[page_art.page_number] = existing
                if not state.is_item_completed("ocr", item_key):
                    _checkpoint_ocr_page(state, item_key, existing)
                continue
            if existing is not None:
                results_by_page[page_art.page_number] = existing
                needs_repair.append(page_art)
                continue
            needs_recognition.append(page_art)

        total = len(manifest.pages)
        log(
            f"[ocr] resuming local OCR ({effective_engine}): "
            f"{total - len(needs_recognition) - len(needs_repair)}/{total} pages already final, "
            f"{len(needs_repair)} need repair only, {len(needs_recognition)} still need recognition"
        )

        if needs_recognition:
            if use_surya:
                batch_size = max(1, cfg.ocr.batch_size)
                done = 0
                for start_idx in range(0, len(needs_recognition), batch_size):
                    batch = needs_recognition[start_idx : start_idx + batch_size]
                    done += len(batch)
                    log(
                        f"[ocr] recognizing pages {batch[0].page_number}-{batch[-1].page_number} "
                        f"({done}/{len(needs_recognition)} remaining pages in this run)"
                    )
                    for page_result in _run_surya_batch(ws, batch, cfg):
                        _save_unfinalized_page(ws, state, page_result)
                        results_by_page[page_result.page_number] = page_result
                        log(
                            f"[ocr] page {page_result.page_number}/{total} recognized "
                            f"({len(page_result.blocks)} blocks, confidence {page_result.mean_confidence:.0%}) "
                            "and saved"
                        )
            else:
                for index, page_art in enumerate(needs_recognition, start=1):
                    log(
                        f"[ocr] page {page_art.page_number}/{total}: starting recognition "
                        f"({index}/{len(needs_recognition)} remaining)"
                    )
                    page_result = _run_tesseract_page(ws, page_art, cfg)
                    _save_unfinalized_page(ws, state, page_result)
                    results_by_page[page_result.page_number] = page_result
                    log(
                        f"[ocr] page {page_art.page_number}/{total}: recognition saved "
                        f"({len(page_result.blocks)} blocks, confidence {page_result.mean_confidence:.0%})"
                    )
            needs_repair = needs_recognition + needs_repair

        release_torch_memory()

        if needs_repair:
            llm = HybridLlmClient(cfg.translation, state)
            did_vlm = False
            for index, page_art in enumerate(needs_repair, start=1):
                page_result = results_by_page[page_art.page_number]
                low_blocks = sum(
                    1
                    for block in page_result.blocks
                    if block.text and block.confidence < cfg.ocr.min_line_confidence
                )
                log(
                    f"[ocr] page {page_art.page_number}/{total}: reviewing low-confidence text "
                    f"({index}/{len(needs_repair)}, {low_blocks} weak blocks)"
                )
                repaired = _repair_low_confidence_blocks(ws, page_art, page_result, cfg, llm, state)
                if repaired > 0:
                    did_vlm = True
                page_result.finalized = True
                _write_page_json(ws, page_result)
                _checkpoint_ocr_page(state, f"page_{page_art.page_number:04d}", page_result)
                log(
                    f"[ocr] page {page_art.page_number}/{total}: complete "
                    f"(confidence {page_result.mean_confidence:.0%}, repairs {repaired})"
                )
            if did_vlm and cfg.runtime.unload_ollama_after_stage:
                llm.unload_local()

        ordered = [results_by_page[page.page_number] for page in manifest.pages]
        mean_confidence = sum(page.mean_confidence for page in ordered) / max(1, len(ordered))
        (ws.ocr_dir / "index.json").write_text(
            json.dumps(
                {
                    "engine": effective_engine,
                    "total_pages": len(ordered),
                    "mean_confidence": round(mean_confidence, 4),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        log(f"[ocr] finished {len(ordered)} pages, mean confidence {mean_confidence:.0%}")
        state.mark_stage_completed("ocr", {"engine": effective_engine, "pages": len(ordered)})
        return ordered
    except Exception as exc:
        state.mark_stage_failed("ocr", str(exc))
        raise


def _load_saved_page(path: Path) -> PageOcrResult | None:
    if not path.exists() or path.stat().st_size < 10:
        return None
    try:
        return PageOcrResult.model_validate_json(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _page_is_final(page: PageOcrResult, state: ProjectState, item_key: str) -> bool:
    return page.finalized or state.is_item_completed("ocr", item_key)


def _write_page_json(ws: BookWorkspace, page: PageOcrResult) -> None:
    path = ws.ocr_dir / f"page_{page.page_number:04d}.json"
    path.write_text(page.model_dump_json(indent=2), encoding="utf-8")


def _save_unfinalized_page(ws: BookWorkspace, state: ProjectState, page: PageOcrResult) -> None:
    page.finalized = False
    _write_page_json(ws, page)
    state.set_checkpoint(
        "ocr_layout",
        f"page_{page.page_number:04d}",
        "completed",
        {"engine": page.engine, "mean_conf": page.mean_confidence},
    )


def _checkpoint_ocr_page(state: ProjectState, item_key: str, page: PageOcrResult) -> None:
    state.set_checkpoint(
        "ocr",
        item_key,
        "completed",
        {
            "engine": page.engine,
            "mean_conf": page.mean_confidence,
            "vlm_repairs": page.vlm_repairs,
        },
    )
