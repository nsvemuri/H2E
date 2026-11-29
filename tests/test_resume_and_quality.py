"""Resume decisions, OCR continuation, and local conversion confidence."""

from __future__ import annotations

from pathlib import Path

from h2e.models import H2EConfig, IngestManifest, PageArtifact, PageOcrResult
from h2e.pipeline.ocr import run_ocr_stage
from h2e.pipeline.translate import split_translation_chunks
from h2e.progress import Heartbeat
from h2e.quality import assess_workspace, combine_quality, quality_band
from h2e.resume import resume_summary, stage_outputs_ready
from h2e.state import ProjectState
from h2e.workspace import BookWorkspace


def test_long_passages_are_split_before_the_local_model() -> None:
    assert split_translation_chunks("आत्मा अमर है।", 1800) == ["आत्मा अमर है।"]
    long_passage = " ".join(["यह एक पूरा वाक्य है।" for _ in range(80)])
    parts = split_translation_chunks(long_passage, 400)
    assert len(parts) > 1
    assert all(len(part) <= 400 for part in parts)
    assert "".join(parts).replace(" ", "") == long_passage.replace(" ", "")


def test_quality_band_and_blend() -> None:
    assert quality_band(90) == "high"
    assert quality_band(70) == "good"
    assert quality_band(55) == "fair"
    assert quality_band(40) == "low"
    assert combine_quality(
        ocr_confidence=0.9,
        translation_acceptance=1.0,
        diagram_label_confidence=0.8,
        high_severity_flags=0,
    ) == 92.0
    assert combine_quality(
        ocr_confidence=0.9,
        translation_acceptance=None,
        diagram_label_confidence=None,
        high_severity_flags=1,
    ) == 85.0


def test_local_quality_report_is_written(tmp_path: Path) -> None:
    ws = BookWorkspace(tmp_path / "book")
    ws.initialize(config=H2EConfig.load(), title_english="Light")
    ws.ocr_dir.mkdir(parents=True, exist_ok=True)
    page = PageOcrResult(
        page_number=1,
        width=100,
        height=100,
        engine="tesseract",
        mean_confidence=0.88,
        finalized=True,
    )
    (ws.ocr_dir / "page_0001.json").write_text(page.model_dump_json(), encoding="utf-8")
    ProjectState(ws.state_db_path)

    quality = assess_workspace(ws)
    assert quality is not None
    assert quality.fully_local
    assert quality.ocr_confidence == 0.88
    assert quality.translation_acceptance is None
    assert ws.quality_report_path.exists()
    assert "Local conversion confidence" in quality.headline()


def test_completed_stage_is_skippable_and_failed_stage_is_not(tmp_path: Path) -> None:
    ws = BookWorkspace(tmp_path / "book")
    ws.initialize(config=H2EConfig.load())
    state = ProjectState(ws.state_db_path)
    ws.glossary_path.write_text("book_slug: book\nentries: []\n", encoding="utf-8")
    assert not stage_outputs_ready(ws, "glossary")

    state.mark_stage_completed("glossary", {"terms": 0})
    assert stage_outputs_ready(ws, "glossary")

    state.mark_stage_failed("ocr", "killed")
    assert not stage_outputs_ready(ws, "ocr")
    assert "stopped during ocr" in resume_summary(ws)


def test_ocr_continues_from_saved_pages(tmp_path: Path, monkeypatch) -> None:
    ws = BookWorkspace(tmp_path / "book")
    cfg = H2EConfig.load()
    cfg.ocr.primary_engine = "tesseract"
    ws.initialize(config=cfg)
    manifest = IngestManifest(
        source_pdf="scan.pdf",
        total_pdf_pages=2,
        total_logical_pages=2,
        pages=[
            PageArtifact(
                page_number=1,
                source_pdf_page=1,
                raw_image_path="ingest/raw_pages/page_0001.png",
                ocr_image_path="ingest/clean_pages/page_0001.png",
                width=10,
                height=10,
            ),
            PageArtifact(
                page_number=2,
                source_pdf_page=2,
                raw_image_path="ingest/raw_pages/page_0002.png",
                ocr_image_path="ingest/clean_pages/page_0002.png",
                width=10,
                height=10,
            ),
        ],
    )
    ws.ingest_manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    done = PageOcrResult(
        page_number=1,
        width=10,
        height=10,
        engine="tesseract",
        mean_confidence=0.91,
        finalized=True,
    )
    partial = PageOcrResult(
        page_number=2,
        width=10,
        height=10,
        engine="tesseract",
        mean_confidence=0.77,
        finalized=False,
    )
    (ws.ocr_dir / "page_0001.json").write_text(done.model_dump_json(), encoding="utf-8")
    (ws.ocr_dir / "page_0002.json").write_text(partial.model_dump_json(), encoding="utf-8")

    def fail_recognition(*_args, **_kwargs):
        raise AssertionError("recognition should not rerun a saved page")

    monkeypatch.setattr("h2e.pipeline.ocr._run_tesseract_page", fail_recognition)
    monkeypatch.setattr("h2e.pipeline.ocr._repair_low_confidence_blocks", lambda *args, **kwargs: 0)

    results = run_ocr_stage(ws, cfg)
    assert [page.page_number for page in results] == [1, 2]
    assert results[1].finalized
    assert ProjectState(ws.state_db_path).is_item_completed("ocr", "page_0002")


def test_heartbeat_stops() -> None:
    with Heartbeat("working", interval=30):
        pass
