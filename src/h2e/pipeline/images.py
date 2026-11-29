"""Stage 4: Smart embedded image classifier, diagram Hindi-label extraction, inpainting, and English rendering."""

from __future__ import annotations

import json
import shutil
import textwrap
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image, ImageDraw, ImageFont

from h2e.llm import HybridLlmClient
from h2e.memory import release_torch_memory
from h2e.models import (
    BookDocument,
    BoundingBox,
    DiagramLabel,
    FigureKind,
    FigureRecord,
    H2EConfig,
    ImagesConfig,
)
from h2e.progress import Heartbeat, log
from h2e.state import ProjectState
from h2e.text_utils import devanagari_char_count, normalize_devanagari
from h2e.workspace import BookWorkspace

_CLASSIFY_SYSTEM = (
    "You classify embedded figures extracted from scanned Hindi spiritual books. "
    "Reply with EXACTLY ONE WORD: either ARTWORK (for deity portraits, saint photos, "
    "paintings, decorative ornaments, or sacred emblems without instructional labels) "
    "or LABELED_DIAGRAM (for charts, chakra diagrams, lineage trees, yantras, maps, or "
    "instructional figures containing Hindi text labels that a reader needs translated)."
)


def _detect_diagram_labels(image_path: Path, tesseract_lang: str) -> list[DiagramLabel]:
    """Run sparse-text Tesseract OCR on a figure crop and merge words into label boxes."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return []
    h, w = bgr.shape[:2]

    # Upscale small figures so Devanagari matras are clear for sparse OCR
    scale = 2.0 if max(h, w) < 1000 else 1.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if scale != 1.0:
        gray_up = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    else:
        gray_up = gray

    with Heartbeat("[images] Tesseract is still reading labels inside this figure"):
        data = pytesseract.image_to_data(
            gray_up,
            lang=tesseract_lang,
            config="--oem 1 --psm 11",
            output_type=pytesseract.Output.DICT,
        )

    word_boxes: list[dict[str, object]] = []
    for i in range(len(data["text"])):
        txt = normalize_devanagari(data["text"][i] or "")
        conf = float(data["conf"][i])
        if not txt or conf < 35.0:
            continue
        if devanagari_char_count(txt) == 0:
            continue
        x1 = int(data["left"][i]) / scale
        y1 = int(data["top"][i]) / scale
        x2 = (int(data["left"][i]) + int(data["width"][i])) / scale
        y2 = (int(data["top"][i]) + int(data["height"][i])) / scale
        word_boxes.append(
            {
                "text": txt,
                "conf": conf / 100.0,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
            }
        )

    if not word_boxes:
        return []

    # Merge words on the same horizontal label line that are close together
    word_boxes.sort(key=lambda d: (float(d["y1"]), float(d["x1"])))
    merged: list[list[dict[str, object]]] = []
    for wb in word_boxes:
        placed = False
        wb_cy = (float(wb["y1"]) + float(wb["y2"])) / 2.0
        wb_h = max(8.0, float(wb["y2"]) - float(wb["y1"]))
        for group in merged:
            last = group[-1]
            last_cy = (float(last["y1"]) + float(last["y2"])) / 2.0
            last_h = max(8.0, float(last["y2"]) - float(last["y1"]))
            horiz_gap = float(wb["x1"]) - float(last["x2"])
            if abs(wb_cy - last_cy) <= max(wb_h, last_h) * 0.65 and -10.0 <= horiz_gap <= max(wb_h, last_h) * 1.8:
                group.append(wb)
                placed = True
                break
        if not placed:
            merged.append([wb])

    labels: list[DiagramLabel] = []
    for idx, group in enumerate(merged):
        group.sort(key=lambda d: float(d["x1"]))
        text = normalize_devanagari(" ".join(str(d["text"]) for d in group))
        x1 = max(0.0, min(float(d["x1"]) for d in group))
        y1 = max(0.0, min(float(d["y1"]) for d in group))
        x2 = min(float(w), max(float(d["x2"]) for d in group))
        y2 = min(float(h), max(float(d["y2"]) for d in group))
        conf = sum(float(d["conf"]) for d in group) / len(group)

        # Estimate dominant ink color inside the box
        roi = bgr[int(y1) : max(int(y1) + 1, int(y2)), int(x1) : max(int(x1) + 1, int(x2))]
        text_color = _estimate_ink_color(roi)

        labels.append(
            DiagramLabel(
                label_id=f"lbl_{idx + 1:03d}",
                bbox=BoundingBox(x1=round(x1, 1), y1=round(y1, 1), x2=round(x2, 1), y2=round(y2, 1)),
                hindi_text=text,
                confidence=round(conf, 4),
                text_color=text_color,
            )
        )
    return labels


def _estimate_ink_color(roi_bgr: np.ndarray) -> tuple[int, int, int]:
    """Choose dark or light RGB text color based on the local background brightness."""
    if roi_bgr.size == 0:
        return (20, 20, 20)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    bg_luma = float(np.percentile(gray, 80))
    if bg_luma < 110:
        return (245, 245, 245)
    return (24, 24, 24)


def classify_figure(
    image_path: Path,
    labels: list[DiagramLabel],
    cfg: H2EConfig,
    llm: HybridLlmClient | None = None,
) -> tuple[FigureKind, str]:
    """Classify a cropped figure as untouched ARTWORK or localizable LABELED_DIAGRAM."""
    mode = cfg.images.mode
    if mode == "preserve_images_captions_only":
        return FigureKind.ARTWORK, "config mode=preserve_images_captions_only"

    total_deva_chars = sum(devanagari_char_count(lbl.hindi_text) for lbl in labels)
    if mode == "translate_all_image_text":
        if labels and total_deva_chars >= 2:
            return FigureKind.LABELED_DIAGRAM, f"translate_all_image_text ({len(labels)} labels)"
        return FigureKind.ARTWORK, "no Devanagari text detected"

    # Smart classification
    if (
        len(labels) >= cfg.images.diagram_min_devanagari_boxes
        and total_deva_chars >= cfg.images.diagram_min_devanagari_chars
    ):
        return (
            FigureKind.LABELED_DIAGRAM,
            f"detected {len(labels)} Devanagari label boxes ({total_deva_chars} chars)",
        )

    # Borderline case: 1 label or small text snippet -> ask local VLM tiebreaker if available
    if labels and total_deva_chars >= 3 and cfg.images.use_vlm_tiebreaker and llm and llm.is_ollama_available():
        try:
            resp = llm.chat_local(
                system_prompt=_CLASSIFY_SYSTEM,
                user_prompt="Classify this figure as ARTWORK or LABELED_DIAGRAM.",
                stage="images_classify",
                item_key=image_path.stem,
                image_path=image_path,
                temperature=0.0,
            )
            ans = resp.text.upper()
            if "LABELED_DIAGRAM" in ans:
                return FigureKind.LABELED_DIAGRAM, "local VLM tiebreaker classified as LABELED_DIAGRAM"
            return FigureKind.ARTWORK, "local VLM tiebreaker classified as ARTWORK"
        except Exception:
            pass

    return FigureKind.ARTWORK, f"insufficient diagram labels ({len(labels)} boxes, {total_deva_chars} chars)"


def _build_inpaint_mask(shape_hw: tuple[int, int], labels: list[DiagramLabel], pad: int = 4) -> np.ndarray:
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=np.uint8)
    for lbl in labels:
        x1, y1, x2, y2 = lbl.bbox.as_int_tuple(w, h)
        mask[max(0, y1 - pad) : min(h, y2 + pad), max(0, x1 - pad) : min(w, x2 + pad)] = 255
    return mask


def _background_is_uniform(bgr: np.ndarray, mask: np.ndarray) -> bool:
    """Inspect border pixels immediately surrounding masked text to see if background is uniform."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    ring = cv2.subtract(cv2.dilate(mask, kernel, iterations=1), mask)
    ring_pixels = bgr[ring > 0]
    if ring_pixels.size == 0:
        return True
    std = float(np.std(ring_pixels))
    return std < 22.0


def _inpaint_with_lama(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Optional local LaMa TorchScript inpainting when PyTorch & cached big-lama.pt are present."""
    model_path = Path.home() / ".cache" / "h2e" / "big-lama.pt"
    if not model_path.exists():
        return None
    try:
        import torch

        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        model = torch.jit.load(str(model_path), map_location=device)
        model.eval()

        h, w = bgr.shape[:2]
        pad_h = (8 - h % 8) % 8
        pad_w = (8 - w % 8) % 8
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_pad = cv2.copyMakeBorder(rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        mask_pad = cv2.copyMakeBorder(mask, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)

        img_t = torch.from_numpy(rgb_pad).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
        msk_t = (torch.from_numpy(mask_pad).float().div(255.0) > 0.5).float().unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            out_t = model(img_t, msk_t)[0].clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()

        del model, img_t, msk_t
        release_torch_memory()
        out_crop = out_t[:h, :w]
        return cv2.cvtColor(out_crop, cv2.COLOR_RGB2BGR)
    except Exception:
        release_torch_memory()
        return None


def inpaint_diagram(
    image_path: Path, labels: list[DiagramLabel], dest_path: Path, cfg: ImagesConfig
) -> str:
    """Erase original Devanagari labels cleanly using OpenCV Telea (uniform bg) or LaMa (textured)."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None or not labels:
        shutil.copy2(image_path, dest_path)
        return "none"

    mask = _build_inpaint_mask(bgr.shape[:2], labels, pad=4)
    method = "opencv"
    out_bgr: np.ndarray | None = None

    if cfg.inpaint_backend == "lama" or (
        cfg.inpaint_backend == "auto" and not _background_is_uniform(bgr, mask)
    ):
        out_bgr = _inpaint_with_lama(bgr, mask)
        if out_bgr is not None:
            method = "lama"

    if out_bgr is None:
        out_bgr = cv2.inpaint(bgr, mask, inpaintRadius=4, flags=cv2.INPAINT_TELEA)
        method = "opencv"

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest_path), out_bgr)
    return method


def _load_english_font(size: int, cfg: ImagesConfig) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path_str in cfg.english_font_paths:
        p = Path(path_str)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def render_english_labels(
    inpainted_path: Path,
    labels: list[DiagramLabel],
    dest_path: Path,
    cfg: ImagesConfig,
) -> Path:
    """Render fitted English text labels onto the inpainted diagram image."""
    img = Image.open(inpainted_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    for lbl in labels:
        text = (lbl.english_text or lbl.hindi_text).strip()
        if not text:
            continue
        x1, y1, x2, y2 = lbl.bbox.as_int_tuple(w, h)
        # Allow modest horizontal expansion (+25%) because English labels can be slightly wider than Hindi
        box_w = max(24, int((x2 - x1) * 1.25))
        box_h = max(16, int((y2 - y1) * 1.25))
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # Fit font size by shrinking from box height down to minimum 11px
        chosen_font = _load_english_font(lbl.font_size or max(11, min(28, box_h)), cfg)
        wrapped = text
        if lbl.font_size is None:
            max_sz = max(12, min(32, int(box_h * 0.88)))
            for sz in range(max_sz, 10, -1):
                font = _load_english_font(sz, cfg)
                # Try single line, then wrapped 2 lines
                bbox_single = draw.multiline_textbbox((0, 0), text, font=font, align="center")
                tw, th = bbox_single[2] - bbox_single[0], bbox_single[3] - bbox_single[1]
                if tw <= box_w and th <= box_h:
                    chosen_font = font
                    wrapped = text
                    break
                wrap_chars = max(8, int(len(text) * (box_w / max(1, tw))))
                cand = textwrap.fill(text, width=wrap_chars)
                bbox_wrap = draw.multiline_textbbox((0, 0), cand, font=font, align="center")
                ww, wh = bbox_wrap[2] - bbox_wrap[0], bbox_wrap[3] - bbox_wrap[1]
                if ww <= box_w * 1.15 and wh <= box_h * 1.35:
                    chosen_font = font
                    wrapped = cand
                    break
                chosen_font = font
                wrapped = cand

        tb = draw.multiline_textbbox((0, 0), wrapped, font=chosen_font, align="center")
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        tx = max(4, min(w - tw - 4, cx - tw // 2))
        ty = max(4, min(h - th - 4, cy - th // 2))

        # Subtle translucent backing pill so English remains readable over complex diagram lines
        r, g, b = lbl.text_color
        is_dark_text = (r + g + b) / 3.0 < 128
        pill_bg = (255, 255, 255, 195) if is_dark_text else (20, 20, 20, 195)
        draw.rounded_rectangle(
            [tx - 4, ty - 2, tx + tw + 4, ty + th + 2],
            radius=3,
            fill=pill_bg,
        )
        draw.multiline_text(
            (tx, ty),
            wrapped,
            font=chosen_font,
            fill=(r, g, b, 255),
            align="center",
        )

    composed = Image.alpha_composite(img, overlay).convert("RGB")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    composed.save(dest_path)
    return dest_path


def _write_figures_manifest(ws: BookWorkspace, figures: dict[str, FigureRecord]) -> None:
    ws.figures_manifest_path.write_text(
        json.dumps(
            {key: figure.model_dump(mode="json") for key, figure in figures.items()},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _save_labels_manifest(ws: BookWorkspace, fig: FigureRecord) -> Path:
    path = ws.figures_dir / f"{fig.figure_id}_labels.json"
    payload = {
        "figure_id": fig.figure_id,
        "page_number": fig.page_number,
        "kind": fig.kind.value,
        "caption_hindi": fig.caption_hindi,
        "caption_english": fig.caption_english,
        "labels": [lbl.model_dump(mode="json") for lbl in fig.labels],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _load_labels_manifest_if_present(ws: BookWorkspace, fig: FigureRecord) -> None:
    path = ws.figures_dir / f"{fig.figure_id}_labels.json"
    if not path.exists():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    if "labels" in data:
        fig.labels = [DiagramLabel.model_validate(x) for x in data["labels"]]
    if data.get("caption_english"):
        fig.caption_english = data["caption_english"]


def run_images_stage(
    ws: BookWorkspace,
    cfg: H2EConfig,
    render_only: bool = False,
    force: bool = False,
) -> dict[str, FigureRecord]:
    """Execute Stage 4 (Smart Figure Classification, Inpainting, and English Label Rendering)."""
    source_doc_path = (
        ws.translated_book_path if ws.translated_book_path.exists() else ws.reconstructed_book_path
    )
    if not source_doc_path.exists():
        raise FileNotFoundError(
            f"Reconstructed book missing at {ws.reconstructed_book_path}. Run `h2e ocr` first."
        )

    doc = BookDocument.model_validate_json(source_doc_path.read_text(encoding="utf-8"))
    state = ProjectState(ws.state_db_path)
    stage_name = "images_render" if render_only else "images"
    state.mark_stage_started(stage_name, {"render_only": render_only})

    # If a previous figures manifest exists and not forcing, hydrate prior classification & labels
    existing_figs: dict[str, FigureRecord] = {}
    if ws.figures_manifest_path.exists() and not force:
        raw_map = json.loads(ws.figures_manifest_path.read_text(encoding="utf-8"))
        for k, v in raw_map.items():
            existing_figs[k] = FigureRecord.model_validate(v)

    llm = HybridLlmClient(cfg.translation, state)
    used_vlm = False

    try:
        updated: dict[str, FigureRecord] = {}
        total_figures = len(doc.figures)
        for index, (fig_id, fig) in enumerate(doc.figures.items(), start=1):
            if fig_id in existing_figs and not force:
                # Preserve existing classification and any translated captions/labels
                prev = existing_figs[fig_id]
                fig.kind = prev.kind
                fig.inpaint_method = prev.inpaint_method
                fig.classification_reason = prev.classification_reason
                if not fig.labels:
                    fig.labels = prev.labels
                if not fig.caption_english:
                    fig.caption_english = prev.caption_english

            # Always pull latest user-edited or translator-populated labels.json
            _load_labels_manifest_if_present(ws, fig)

            orig_abs = ws.root / fig.original_crop_path
            inpainted_abs = ws.figures_dir / f"{fig_id}_inpainted.png"
            final_abs = ws.book_figures_dir / f"{fig_id}.png"
            labels_path = ws.figures_dir / f"{fig_id}_labels.json"
            extract_checkpoint = state.get_checkpoint("images", fig_id)
            render_checkpoint = state.get_checkpoint("images_render", fig_id)
            extract_done = (
                not force
                and not render_only
                and extract_checkpoint is not None
                and extract_checkpoint["status"] == "completed"
                and orig_abs.exists()
            )
            render_done = (
                render_only
                and not force
                and render_checkpoint is not None
                and render_checkpoint["status"] == "completed"
                and final_abs.exists()
                and (
                    not labels_path.exists()
                    or labels_path.stat().st_mtime <= final_abs.stat().st_mtime
                )
            )
            if extract_done or render_done:
                if not final_abs.exists() and orig_abs.exists():
                    shutil.copy2(orig_abs, final_abs)
                fig.final_image_path = str(final_abs.relative_to(ws.root))
                updated[fig_id] = fig
                _write_figures_manifest(ws, updated)
                log(f"[images] figure {index}/{total_figures} {fig_id}: already done, skipping")
                continue

            log(f"[images] figure {index}/{total_figures} {fig_id}: starting")
            if not render_only or force or not inpainted_abs.exists():
                if not render_only or force:
                    log(f"[images] figure {index}/{total_figures} {fig_id}: classifying and reading labels")
                    labels = _detect_diagram_labels(orig_abs, cfg.ocr.tesseract_lang)
                    # Preserve already-translated english_text if re-running lightly
                    prev_by_hi = {lbl.hindi_text: lbl.english_text for lbl in fig.labels if lbl.english_text}
                    for lbl in labels:
                        if lbl.hindi_text in prev_by_hi:
                            lbl.english_text = prev_by_hi[lbl.hindi_text]
                    fig.labels = labels

                    kind, reason = classify_figure(orig_abs, labels, cfg, llm=llm)
                    if "VLM" in reason:
                        used_vlm = True
                    fig.kind = kind
                    fig.classification_reason = reason

                if fig.kind == FigureKind.LABELED_DIAGRAM and fig.labels:
                    fig.inpaint_method = inpaint_diagram(orig_abs, fig.labels, inpainted_abs, cfg.images)
                    _save_labels_manifest(ws, fig)
                    fig.needs_review = True
                    state.add_review_flag(
                        stage="images",
                        item_key=fig_id,
                        page_number=fig.page_number,
                        severity="low",
                        reason=f"Localized diagram ({len(fig.labels)} labels, inpaint={fig.inpaint_method})",
                        snippet=", ".join(lbl.hindi_text for lbl in fig.labels[:5]),
                    )
                else:
                    fig.inpaint_method = "none"

            # Final asset placement into book/assets/figures/
            if fig.kind == FigureKind.LABELED_DIAGRAM and fig.labels and inpainted_abs.exists():
                has_english = any(lbl.english_text.strip() for lbl in fig.labels)
                if has_english:
                    render_english_labels(inpainted_abs, fig.labels, final_abs, cfg.images)
                else:
                    # Before Stage 5 translates labels, keep original crop as placeholder
                    shutil.copy2(orig_abs, final_abs)
            else:
                shutil.copy2(orig_abs, final_abs)

            fig.final_image_path = str(final_abs.relative_to(ws.root))
            updated[fig_id] = fig
            checkpoint_stage = "images_render" if render_only else "images"
            state.set_checkpoint(
                checkpoint_stage,
                fig_id,
                "completed",
                {"kind": fig.kind.value, "labels": len(fig.labels), "inpaint": fig.inpaint_method},
            )
            _write_figures_manifest(ws, updated)
            log(
                f"[images] figure {index}/{total_figures} {fig_id}: "
                f"{fig.kind.value}, {len(fig.labels)} labels, saved"
            )

        doc.figures = updated
        _write_figures_manifest(ws, updated)
        source_doc_path.write_text(doc.model_dump_json(indent=2), encoding="utf-8")

        if used_vlm and cfg.runtime.unload_ollama_after_stage:
            llm.unload_local()

        state.mark_stage_completed(stage_name, {"total_figures": len(updated)})
        log(f"[images] finished {len(updated)} figures ({stage_name})")
        return updated
    except Exception as exc:
        state.mark_stage_failed(stage_name, str(exc))
        raise
