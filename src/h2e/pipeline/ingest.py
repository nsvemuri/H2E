"""Stage 1: PDF rasterization, 2-up spread splitting, deskew, and scan normalization."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pymupdf

from h2e.models import H2EConfig, IngestConfig, IngestManifest, PageArtifact
from h2e.progress import Heartbeat, log
from h2e.state import ProjectState
from h2e.workspace import BookWorkspace


def parse_page_spec(spec: str | None, total_pages: int) -> list[int]:
    """Parse 1-indexed page ranges like '1-5,8,10-12' into sorted unique page numbers."""
    if not spec:
        return list(range(1, total_pages + 1))
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start = max(1, int(start_s.strip()))
            end = min(total_pages, int(end_s.strip()))
            pages.update(range(start, end + 1))
        else:
            p = int(part)
            if 1 <= p <= total_pages:
                pages.add(p)
    return sorted(pages)


def _extract_page_bgr(doc: pymupdf.Document, page_index: int, cfg: IngestConfig) -> np.ndarray:
    """Extract native scanned page image if single full-page scan, else render at configured DPI."""
    page = doc.load_page(page_index)
    if cfg.prefer_native_image_extract:
        images = page.get_images(full=True)
        if len(images) == 1:
            xref = images[0][0]
            try:
                base = doc.extract_image(xref)
                img_bytes = base.get("image")
                w, h = int(base.get("width", 0)), int(base.get("height", 0))
                if img_bytes and max(w, h) >= 1200:
                    arr = np.frombuffer(img_bytes, dtype=np.uint8)
                    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if decoded is not None and decoded.size > 0:
                        # Respect PDF page rotation if present
                        rot = page.rotation % 360
                        if rot == 90:
                            decoded = cv2.rotate(decoded, cv2.ROTATE_90_CLOCKWISE)
                        elif rot == 180:
                            decoded = cv2.rotate(decoded, cv2.ROTATE_180)
                        elif rot == 270:
                            decoded = cv2.rotate(decoded, cv2.ROTATE_90_COUNTERCLOCKWISE)
                        return decoded
            except Exception:
                pass

    pix = page.get_pixmap(dpi=cfg.dpi, alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if pix.n == 1:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)


def split_spread_if_needed(
    image_bgr: np.ndarray, cfg: IngestConfig
) -> list[tuple[str, np.ndarray]]:
    """Detect 2-up scanned book spreads and split along the central binding gutter."""
    h, w = image_bgr.shape[:2]
    if not cfg.auto_split_spreads or h == 0 or (w / float(h)) < cfg.spread_aspect_ratio_threshold:
        return [("single", image_bgr)]

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    # Search for binding gutter in the middle 20% horizontal band
    left_bound = int(w * 0.40)
    right_bound = int(w * 0.60)
    band = gray[:, left_bound:right_bound]

    # Combine darkness (spine shadow) and low text-edge variance to locate the gutter cleanly
    col_mean = band.mean(axis=0)
    edges = cv2.Canny(band, 50, 150)
    col_edges = edges.mean(axis=0)

    # Prefer columns with minimal text edges and slight center bias
    center_idx = (right_bound - left_bound) / 2.0
    xs = np.arange(right_bound - left_bound, dtype=np.float32)
    center_penalty = np.abs(xs - center_idx) / max(1.0, center_idx)

    # Smooth signals to ignore single-pixel speckles
    k = max(5, (right_bound - left_bound) // 25)
    kernel = np.ones(k, dtype=np.float32) / k
    smooth_edges = np.convolve(col_edges, kernel, mode="same")
    smooth_dark = np.convolve(255.0 - col_mean, kernel, mode="same")

    # Normalize components: low edge energy is best; gutter shadow or clean white gap both have low edges
    edge_norm = smooth_edges / (smooth_edges.max() + 1e-6)
    dark_norm = smooth_dark / (smooth_dark.max() + 1e-6)
    # If there's a dark spine shadow, favor its trough; otherwise favor low edge energy near center
    score = edge_norm * 0.70 + center_penalty * 0.25 - dark_norm * 0.05
    best_offset = int(np.argmin(score))
    split_x = left_bound + best_offset

    # Guard against degenerate splits
    if split_x < int(w * 0.35) or split_x > int(w * 0.65):
        split_x = w // 2

    return [
        ("left", image_bgr[:, :split_x].copy()),
        ("right", image_bgr[:, split_x:].copy()),
    ]


def crop_dark_scanner_borders(image_bgr: np.ndarray, max_trim_ratio: float = 0.08) -> np.ndarray:
    """Trim black/very dark scanner lid margins around page edges without touching content."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    max_x = int(w * max_trim_ratio)
    max_y = int(h * max_trim_ratio)
    dark_thresh = 45

    top = 0
    while top < max_y and float(np.median(gray[top, :])) < dark_thresh:
        top += 1

    bottom = h - 1
    while (h - 1 - bottom) < max_y and float(np.median(gray[bottom, :])) < dark_thresh:
        bottom -= 1

    left = 0
    while left < max_x and float(np.median(gray[:, left])) < dark_thresh:
        left += 1

    right = w - 1
    while (w - 1 - right) < max_x and float(np.median(gray[:, right])) < dark_thresh:
        right -= 1

    if bottom - top < h * 0.7 or right - left < w * 0.7:
        return image_bgr
    return image_bgr[top : bottom + 1, left : right + 1].copy()


def estimate_skew_angle(gray: np.ndarray, max_angle: float = 8.0) -> float:
    """Estimate page rotation skew via projection-profile variance over coarse-to-fine angles.

    Works well on Devanagari text because horizontal shirorekha lines produce strong
    row-sum variance precisely at 0-degree alignment.
    """
    h, w = gray.shape
    scale = min(1.0, 900.0 / max(h, w))
    small = cv2.resize(gray, (max(64, int(w * scale)), max(64, int(h * scale))))
    _, binary = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # If page is nearly blank, skip deskew
    fg_ratio = float(np.count_nonzero(binary)) / float(binary.size)
    if fg_ratio < 0.005 or fg_ratio > 0.65:
        return 0.0

    sh, sw = binary.shape
    center = (sw / 2.0, sh / 2.0)

    def _score(angle: float) -> float:
        m = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot = cv2.warpAffine(binary, m, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        row_sums = rot.sum(axis=1, dtype=np.float64)
        return float(np.var(row_sums))

    # Coarse sweep (0.5 deg) then fine sweep (0.1 deg)
    best_angle = 0.0
    best_score = _score(0.0)
    for angle in np.arange(-max_angle, max_angle + 0.01, 0.5):
        s = _score(float(angle))
        if s > best_score:
            best_score = s
            best_angle = float(angle)

    for angle in np.arange(best_angle - 0.5, best_angle + 0.51, 0.1):
        if abs(angle) > max_angle:
            continue
        s = _score(float(angle))
        if s > best_score:
            best_score = s
            best_angle = float(angle)

    return 0.0 if abs(best_angle) < 0.25 else round(best_angle, 2)


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image around its center using border replication to avoid artificial black corners."""
    if abs(angle) < 0.05:
        return image
    h, w = image.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(
        image,
        m,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def normalize_for_ocr(image_bgr: np.ndarray, cfg: IngestConfig) -> np.ndarray:
    """Produce a high-contrast, illumination-normalized grayscale image preserving Devanagari matras."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    if cfg.illumination_normalize:
        # Estimate slowly varying parchment/shadow background and divide it out
        kernel_size = max(31, (min(gray.shape[:2]) // 35) | 1)
        bg = cv2.medianBlur(gray, min(kernel_size, 51))
        bg = np.maximum(bg, 1)
        normalized = cv2.divide(gray, bg, scale=255)
        gray = normalized

    if cfg.denoise:
        gray = cv2.bilateralFilter(gray, d=5, sigmaColor=25, sigmaSpace=25)

    # Mild contrast stretching (CLAHE with low clip limit avoids amplifying grain)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    return clahe.apply(gray)


def run_ingest(
    ws: BookWorkspace,
    pdf_path: Path,
    cfg: H2EConfig,
    page_spec: str | None = None,
    force: bool = False,
) -> IngestManifest:
    """Execute Stage 1 (Ingest & Preprocess) with per-page SQLite checkpointing."""
    ws.ensure_dirs()
    state = ProjectState(ws.state_db_path)
    state.mark_stage_started("ingest", {"source_pdf": str(pdf_path.resolve())})

    if force:
        state.clear_stage_checkpoints("ingest")

    try:
        doc = pymupdf.open(pdf_path)
        total_pdf_pages = doc.page_count
        selected_pdf_pages = parse_page_spec(page_spec, total_pdf_pages)
        artifacts: list[PageArtifact] = []
        logical_page = 0
        total_pdf = len(selected_pdf_pages)

        for pdf_index, pdf_pno in enumerate(selected_pdf_pages, start=1):
                log(f"[ingest] PDF page {pdf_pno} ({pdf_index}/{total_pdf})")
                bgr = _extract_page_bgr(doc, pdf_pno - 1, cfg.ingest)
                halves = split_spread_if_needed(bgr, cfg.ingest)

                for side, half_bgr in halves:
                    logical_page += 1
                    item_key = f"page_{logical_page:04d}"
                    raw_path = ws.raw_pages_dir / f"{item_key}.png"
                    ocr_path = ws.clean_pages_dir / f"{item_key}.png"
                    files_ready = (
                        raw_path.exists()
                        and ocr_path.exists()
                        and raw_path.stat().st_size > 0
                        and ocr_path.stat().st_size > 0
                    )

                    if not force and files_ready:
                        existing = cv2.imread(str(raw_path), cv2.IMREAD_COLOR)
                        h, w = existing.shape[:2]
                        artifacts.append(
                            PageArtifact(
                                page_number=logical_page,
                                source_pdf_page=pdf_pno,
                                spread_side=side,
                                raw_image_path=str(raw_path.relative_to(ws.root)),
                                ocr_image_path=str(ocr_path.relative_to(ws.root)),
                                width=w,
                                height=h,
                                dpi=cfg.ingest.dpi,
                            )
                        )
                        if not state.is_item_completed("ingest", item_key):
                            state.set_checkpoint(
                                "ingest",
                                item_key,
                                "completed",
                                {"source_pdf_page": pdf_pno, "side": side, "recovered": True},
                            )
                        log(f"[ingest] logical page {logical_page}: already on disk, skipping")
                        continue

                    processed_bgr = (
                        crop_dark_scanner_borders(half_bgr)
                        if cfg.ingest.crop_dark_borders
                        else half_bgr
                    )

                    skew = 0.0
                    if cfg.ingest.deskew:
                        log(f"[ingest] logical page {logical_page}: measuring skew and cleaning the scan")
                        with Heartbeat(f"[ingest] logical page {logical_page} is still being cleaned"):
                            skew = estimate_skew_angle(
                                cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2GRAY),
                                max_angle=cfg.ingest.max_skew_angle,
                            )
                        if abs(skew) >= 0.25:
                            processed_bgr = rotate_image(processed_bgr, skew)

                    ocr_gray = normalize_for_ocr(processed_bgr, cfg.ingest)
                    h, w = processed_bgr.shape[:2]

                    cv2.imwrite(str(raw_path), processed_bgr)
                    cv2.imwrite(str(ocr_path), ocr_gray)

                    artifacts.append(
                        PageArtifact(
                            page_number=logical_page,
                            source_pdf_page=pdf_pno,
                            spread_side=side,
                            raw_image_path=str(raw_path.relative_to(ws.root)),
                            ocr_image_path=str(ocr_path.relative_to(ws.root)),
                            width=w,
                            height=h,
                            skew_angle=skew,
                            dpi=cfg.ingest.dpi,
                        )
                    )
                    state.set_checkpoint(
                        "ingest",
                        item_key,
                        "completed",
                        {"source_pdf_page": pdf_pno, "side": side, "skew": skew},
                    )
                    log(f"[ingest] logical page {logical_page}: saved ({w}x{h}, skew {skew:.2f}°)")

        doc.close()
        manifest = IngestManifest(
            source_pdf=str(pdf_path.resolve()),
            total_pdf_pages=total_pdf_pages,
            total_logical_pages=len(artifacts),
            pages=artifacts,
        )
        ws.ingest_manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        state.mark_stage_completed(
            "ingest",
            {
                "total_pdf_pages": total_pdf_pages,
                "total_logical_pages": len(artifacts),
            },
        )
        return manifest
    except Exception as exc:
        state.mark_stage_failed("ingest", str(exc))
        raise
