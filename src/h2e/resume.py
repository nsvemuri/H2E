"""Decide which pipeline stages already finished so an interrupted run can continue."""

from __future__ import annotations

import json

from h2e.models import BookDocument, IngestManifest, PageOcrResult
from h2e.progress import log
from h2e.state import ProjectState
from h2e.workspace import BookWorkspace


def _completed(ws: BookWorkspace, stage: str) -> bool:
    info = ProjectState(ws.state_db_path).get_all_stages().get(stage, {})
    return info.get("status") == "completed"


def stage_outputs_ready(ws: BookWorkspace, stage: str) -> bool:
    """True only when the stage finished cleanly and its artifacts are still on disk."""
    if not ws.root.exists() or not _completed(ws, stage):
        return False

    if stage == "ingest":
        return _manifest_pages_exist(ws)
    if stage == "ocr":
        return _ocr_pages_finalized(ws)
    if stage == "glossary":
        return ws.glossary_path.exists() and ws.glossary_path.stat().st_size > 0
    if stage == "images":
        return _figures_extracted(ws)
    if stage == "translate":
        return ws.translated_book_path.exists() and any(ws.chapters_dir.glob("*.md"))
    if stage == "images_render":
        return True
    if stage == "build":
        return ws.output_pdf_path.exists() and ws.output_pdf_path.stat().st_size > 1000
    return False


def resume_summary(ws: BookWorkspace) -> str:
    """One-line description of how far the last run got."""
    if not ws.state_db_path.exists():
        return "No previous run found. Starting from ingestion."

    labels = [
        ("ingest", "ingest"),
        ("ocr", "ocr"),
        ("glossary", "glossary"),
        ("images", "image extraction"),
        ("translate", "translation"),
        ("images_render", "diagram rendering"),
        ("build", "PDF build"),
    ]
    done = [label for stage, label in labels if stage_outputs_ready(ws, stage)]
    pending = [label for stage, label in labels if not stage_outputs_ready(ws, stage)]
    state = ProjectState(ws.state_db_path)
    stages = state.get_all_stages()
    unclean = [
        name
        for name, info in stages.items()
        if info.get("status") in {"failed", "running"} and not stage_outputs_ready(ws, name)
    ]
    if not done:
        prefix = "No completed stage to reuse."
    else:
        prefix = "Reusing completed work: " + ", ".join(done) + "."
    if unclean:
        prefix += " Previous run stopped during " + ", ".join(unclean) + "."
    if pending:
        prefix += " Continuing from " + pending[0] + "."
    else:
        prefix += " All stages already completed."
    return prefix


def log_resume_plan(ws: BookWorkspace) -> None:
    log(f"[resume] {resume_summary(ws)}")


def _manifest_pages_exist(ws: BookWorkspace) -> bool:
    if not ws.ingest_manifest_path.exists():
        return False
    try:
        manifest = IngestManifest.model_validate_json(
            ws.ingest_manifest_path.read_text(encoding="utf-8")
        )
    except Exception:
        return False
    if not manifest.pages:
        return False
    return all(
        (ws.root / page.raw_image_path).exists() and (ws.root / page.ocr_image_path).exists()
        for page in manifest.pages
    )


def _ocr_pages_finalized(ws: BookWorkspace) -> bool:
    if not ws.ingest_manifest_path.exists():
        return False
    try:
        manifest = IngestManifest.model_validate_json(
            ws.ingest_manifest_path.read_text(encoding="utf-8")
        )
    except Exception:
        return False
    state = ProjectState(ws.state_db_path)
    for page in manifest.pages:
        path = ws.ocr_dir / f"page_{page.page_number:04d}.json"
        loaded = _load_ocr_page(path)
        if loaded is None:
            return False
        if not loaded.finalized and not state.is_item_completed("ocr", f"page_{page.page_number:04d}"):
            return False
    return True


def _figures_extracted(ws: BookWorkspace) -> bool:
    if not ws.reconstructed_book_path.exists():
        return False
    try:
        doc = BookDocument.model_validate_json(ws.reconstructed_book_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not doc.figures:
        return True
    if not ws.figures_manifest_path.exists():
        return False
    try:
        raw = json.loads(ws.figures_manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return set(doc.figures) <= set(raw)


def _load_ocr_page(path: object) -> PageOcrResult | None:
    from pathlib import Path

    file_path = Path(path)
    if not file_path.exists() or file_path.stat().st_size < 10:
        return None
    try:
        return PageOcrResult.model_validate_json(file_path.read_text(encoding="utf-8"))
    except Exception:
        return None
