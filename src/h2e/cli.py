"""H2E CLI entry point (`h2e`)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from h2e.doctor import run_doctor
from h2e.models import H2EConfig
from h2e.progress import log
from h2e.quality import assess_workspace, print_quality
from h2e.resume import log_resume_plan, stage_outputs_ready
from h2e.state import ProjectState
from h2e.workspace import BookWorkspace

app = typer.Typer(
    name="h2e",
    help="Local-first scanned Hindi spiritual PDF to print-ready English book pipeline.",
    no_args_is_help=True,
)
console = Console()


def _resolve_workspace(book: str, config_file: Optional[Path] = None) -> tuple[BookWorkspace, H2EConfig]:
    base_cfg = H2EConfig.load(config_file)
    ws = BookWorkspace.from_slug(book, base_dir=Path(base_cfg.project.workspace_dir))
    if not ws.root.exists():
        raise typer.BadParameter(f"Project workspace not found: {ws.root}")
    cfg = H2EConfig.load(config_file) if config_file else ws.load_config()
    return ws, cfg


@app.command()
def doctor(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Optional config YAML."),
) -> None:
    """Verify local runtime, Ollama model, Tesseract (hin/san), Surya, Typst, and fonts."""
    cfg = H2EConfig.load(config)
    items = run_doctor(cfg)

    table = Table(title="H2E Environment Doctor (Apple Silicon Local-First)")
    table.add_column("Component", style="bold")
    table.add_column("Status")
    table.add_column("Details")

    all_required_ok = True
    for item in items:
        if item.ok:
            status = "[green]OK[/green]"
        elif item.required:
            status = "[red]MISSING[/red]"
            all_required_ok = False
        else:
            status = "[yellow]OPTIONAL[/yellow]"
        table.add_row(item.name, status, item.detail)

    console.print(table)
    if not all_required_ok:
        raise typer.Exit(code=1)


@app.command()
def init(
    pdf_path: Path = typer.Argument(..., exists=True, readable=True, help="Input scanned Hindi PDF."),
    slug: Optional[str] = typer.Option(None, "--slug", "-s", help="Project workspace slug."),
    title: str = typer.Option("", "--title", "-t", help="English book title."),
    author: str = typer.Option("", "--author", "-a", help="Author name."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Base config YAML."),
) -> None:
    """Initialize a new book translation workspace."""
    cfg = H2EConfig.load(config)
    ws = BookWorkspace.from_slug(slug or pdf_path.stem, base_dir=Path(cfg.project.workspace_dir))
    ws.initialize(source_pdf=pdf_path, config=cfg, title_english=title, author_english=author)
    ProjectState(ws.state_db_path)
    console.print(f"[green]Initialized workspace:[/green] {ws.root}")
    console.print(f"Edit [bold]{ws.config_path}[/bold] or [bold]{ws.metadata_path}[/bold] as needed.")


@app.command()
def ingest(
    pdf_path: Path = typer.Argument(..., exists=True, readable=True, help="Input scanned Hindi PDF."),
    slug: Optional[str] = typer.Option(None, "--slug", "-s", help="Project workspace slug."),
    pages: Optional[str] = typer.Option(None, "--pages", "-p", help="Page range e.g. '1-10,15'."),
    force: bool = typer.Option(False, "--force", help="Re-run even if already checkpointed."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Optional config YAML."),
) -> None:
    """Stage 1: Extract PDF pages, split 2-up spreads, deskew, and normalize for OCR."""
    from h2e.pipeline.ingest import run_ingest

    cfg = H2EConfig.load(config)
    ws = BookWorkspace.from_slug(slug or pdf_path.stem, base_dir=Path(cfg.project.workspace_dir))
    cfg = ws.initialize(source_pdf=pdf_path, config=cfg)
    manifest = run_ingest(ws, pdf_path, cfg, page_spec=pages, force=force)
    console.print(
        f"[green]Ingest complete:[/green] {manifest.total_pdf_pages} PDF pages -> "
        f"{manifest.total_logical_pages} logical pages in {ws.root}"
    )


@app.command()
def ocr(
    book: str = typer.Argument(..., help="Book slug or project directory path."),
    engine: Optional[str] = typer.Option(None, "--engine", help="Override OCR engine (surya|tesseract)."),
    escalate_ocr: bool = typer.Option(False, "--escalate-ocr", help="Allow cloud VLM fallback on hard crops."),
    force: bool = typer.Option(False, "--force", help="Re-run OCR ignoring checkpoints."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Optional config YAML."),
) -> None:
    """Stage 2: Run local layout analysis, Devanagari OCR, and document reconstruction."""
    from h2e.pipeline.ocr import run_ocr_stage
    from h2e.pipeline.reconstruct import run_reconstruct_stage

    ws, cfg = _resolve_workspace(book, config)
    if engine:
        cfg.ocr.primary_engine = engine
    if escalate_ocr:
        cfg.ocr.enable_cloud_vlm_fallback = True
        cfg.translation.cloud_enabled = True

    results = run_ocr_stage(ws, cfg, force=force)
    doc = run_reconstruct_stage(ws, cfg)
    console.print(
        f"[green]OCR & Reconstruction complete:[/green] {len(results)} pages -> "
        f"{len(doc.chapters)} chapters, {len(doc.figures)} figures detected."
    )


@app.command()
def glossary(
    book: str = typer.Argument(..., help="Book slug or project directory path."),
    force: bool = typer.Option(False, "--force", help="Regenerate glossary.yaml from scratch."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Optional config YAML."),
) -> None:
    """Stage 3: Extract spiritual/Sanskrit terminology into an editable glossary.yaml."""
    from h2e.pipeline.glossary import run_glossary_stage

    ws, cfg = _resolve_workspace(book, config)
    gloss = run_glossary_stage(ws, cfg, force=force)
    console.print(
        f"[green]Glossary ready:[/green] {len(gloss.entries)} terms saved to {ws.glossary_path}"
    )


@app.command()
def images(
    book: str = typer.Argument(..., help="Book slug or project directory path."),
    render_only: bool = typer.Option(
        False,
        "--render-only",
        help="Skip classification/OCR and only re-render English labels from edited labels.json.",
    ),
    force: bool = typer.Option(False, "--force", help="Reprocess all figures."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Optional config YAML."),
) -> None:
    """Stage 4: Classify embedded figures, preserve artwork, and localize labeled diagrams."""
    from h2e.pipeline.images import run_images_stage

    ws, cfg = _resolve_workspace(book, config)
    records = run_images_stage(ws, cfg, render_only=render_only, force=force)
    diagrams = sum(1 for r in records.values() if r.kind.value == "labeled_diagram")
    artworks = len(records) - diagrams
    console.print(
        f"[green]Images processed:[/green] {artworks} artwork kept untouched, "
        f"{diagrams} labeled diagrams processed."
    )


@app.command()
def translate(
    book: str = typer.Argument(..., help="Book slug or project directory path."),
    chapters: Optional[str] = typer.Option(None, "--chapters", help="Comma-separated chapter numbers e.g. '1,3'."),
    cloud: bool = typer.Option(False, "--cloud", help="Enable selective cloud escalation (budget-capped)."),
    max_budget_usd: Optional[float] = typer.Option(None, "--max-budget-usd", help="Hard USD cloud cap."),
    polish: str = typer.Option("none", "--polish", help="Optional chapter polish mode: none|local|cloud."),
    force: bool = typer.Option(False, "--force", help="Re-translate ignoring checkpoints."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Optional config YAML."),
) -> None:
    """Stage 5: Local-first spiritual translation with automated quality gate & cloud escalation."""
    from h2e.pipeline.translate import run_translate_stage

    ws, cfg = _resolve_workspace(book, config)
    if cloud:
        cfg.translation.cloud_enabled = True
    if max_budget_usd is not None:
        cfg.translation.max_budget_usd = max_budget_usd

    chapter_filter = (
        {int(c.strip()) for c in chapters.split(",") if c.strip()} if chapters else None
    )
    doc = run_translate_stage(ws, cfg, chapter_filter=chapter_filter, polish=polish, force=force)
    state = ProjectState(ws.state_db_path)
    console.print(
        f"[green]Translation complete:[/green] {len(doc.chapters)} chapters written to {ws.chapters_dir}"
    )
    console.print(
        f"Review report: [bold]{ws.review_report_path}[/bold] | "
        f"Cloud spend: [bold]${state.total_cloud_spend():.4f}[/bold]"
    )


@app.command()
def build(
    book: str = typer.Argument(..., help="Book slug or project directory path."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Optional config YAML."),
) -> None:
    """Stage 6: Compile chapters Markdown + figures + glossary into a print-ready PDF via Typst."""
    from h2e.pipeline.compile_pdf import run_build_stage

    ws, cfg = _resolve_workspace(book, config)
    pdf_path = run_build_stage(ws, cfg)
    console.print(f"[green]Print-ready PDF compiled:[/green] {pdf_path}")


@app.command()
def run(
    pdf_path: Path = typer.Argument(..., exists=True, readable=True, help="Input scanned Hindi PDF."),
    slug: Optional[str] = typer.Option(None, "--slug", "-s", help="Project workspace slug."),
    pages: Optional[str] = typer.Option(None, "--pages", "-p", help="Optional page range e.g. '1-10'."),
    cloud: bool = typer.Option(False, "--cloud", help="Enable selective cloud escalation."),
    max_budget_usd: float = typer.Option(2.00, "--max-budget-usd", help="Hard USD cloud cap."),
    engine: Optional[str] = typer.Option(None, "--engine", help="Override OCR engine (surya|tesseract)."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Optional config YAML."),
) -> None:
    """Run the full resumable pipeline end-to-end with M1 subprocess memory isolation."""
    cfg = H2EConfig.load(config)
    ws = BookWorkspace.from_slug(slug or pdf_path.stem, base_dir=Path(cfg.project.workspace_dir))
    cfg.translation.cloud_enabled = cloud or cfg.translation.cloud_enabled
    cfg.translation.max_budget_usd = max_budget_usd
    if engine:
        cfg.ocr.primary_engine = engine
    ws.initialize(source_pdf=pdf_path, config=cfg)
    cfg.save(ws.config_path)

    stages: list[tuple[str, str, list[str]]] = [
        ("ingest", "ingest", ["ingest", str(pdf_path), "--slug", ws.slug] + (["--pages", pages] if pages else [])),
        ("ocr", "ocr", ["ocr", str(ws.root)] + (["--engine", engine] if engine else [])),
        ("glossary", "glossary", ["glossary", str(ws.root)]),
        ("images-extract", "images", ["images", str(ws.root)]),
        (
            "translate",
            "translate",
            ["translate", str(ws.root), "--max-budget-usd", str(max_budget_usd)]
            + (["--cloud"] if cfg.translation.cloud_enabled else []),
        ),
        ("images-render", "images_render", ["images", str(ws.root), "--render-only"]),
        ("build", "build", ["build", str(ws.root)]),
    ]

    log_resume_plan(ws)
    for stage_name, stage_key, args in stages:
        console.rule(f"[bold cyan]Stage: {stage_name}[/bold cyan]")
        if stage_outputs_ready(ws, stage_key):
            log(f"[resume] {stage_name} already completed cleanly; continuing from the next stage")
            continue
        log(f"[resume] running {stage_name} (completed pages and blocks inside it are reused)")
        if cfg.runtime.isolate_ml_stages:
            cmd = [sys.executable, "-m", "h2e.cli", *args]
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                console.print(f"[red]Stage '{stage_name}' failed with exit code {proc.returncode}[/red]")
                raise typer.Exit(code=proc.returncode)
        else:
            # In-process fallback for tests/debugging
            cmd = [sys.executable, "-m", "h2e.cli", *args]
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                raise typer.Exit(code=proc.returncode)

    console.print(f"\n[bold green]Pipeline finished![/bold green] Final PDF: {ws.output_pdf_path}")
    print_quality(assess_workspace(ws))


@app.command()
def status(
    book: str = typer.Argument(..., help="Book slug or project directory path."),
) -> None:
    """Show checkpoint progress and review flags for a book workspace."""
    ws, _ = _resolve_workspace(book)
    state = ProjectState(ws.state_db_path)
    stages = state.get_all_stages()

    table = Table(title=f"Workspace Status: {ws.slug}")
    table.add_column("Stage", style="bold")
    table.add_column("Status")
    table.add_column("Checkpoints")
    table.add_column("Finished At")

    for name in (
        "ingest",
        "ocr",
        "reconstruct",
        "glossary",
        "images",
        "images_render",
        "translate",
        "build",
    ):
        info = stages.get(name, {})
        counts = state.count_checkpoints(name)
        count_str = ", ".join(f"{k}:{v}" for k, v in counts.items()) or "-"
        st = info.get("status", "pending")
        color = {"completed": "green", "running": "yellow", "failed": "red"}.get(st, "dim")
        table.add_row(name, f"[{color}]{st}[/{color}]", count_str, info.get("finished_at") or "-")

    console.print(table)
    flags = state.list_review_flags()
    console.print(
        f"Review flags: [bold]{len(flags)}[/bold] | "
        f"Total cloud spend: [bold]${state.total_cloud_spend():.4f}[/bold]"
    )


@app.command()
def cost(
    book: str = typer.Argument(..., help="Book slug or project directory path."),
) -> None:
    """Display local vs. cloud token usage and USD spend breakdown."""
    ws, cfg = _resolve_workspace(book)
    state = ProjectState(ws.state_db_path)
    rows = state.cost_summary()

    table = Table(title=f"LLM Cost Ledger: {ws.slug}")
    table.add_column("Stage")
    table.add_column("Tier")
    table.add_column("Model")
    table.add_column("Calls", justify="right")
    table.add_column("Prompt Tok", justify="right")
    table.add_column("Comp Tok", justify="right")
    table.add_column("Cached Tok", justify="right")
    table.add_column("Cost (USD)", justify="right")

    total_usd = 0.0
    for r in rows:
        total_usd += float(r["cost_usd"] or 0.0)
        table.add_row(
            str(r["stage"]),
            str(r["tier"]),
            str(r["model"]),
            str(r["calls"]),
            f"{int(r['prompt_tokens'] or 0):,}",
            f"{int(r['completion_tokens'] or 0):,}",
            f"{int(r['cached_tokens'] or 0):,}",
            f"${float(r['cost_usd'] or 0.0):.4f}",
        )

    console.print(table)
    console.print(
        f"Total Cloud Spend: [bold]${total_usd:.4f}[/bold] / "
        f"Budget Cap: [bold]${cfg.translation.max_budget_usd:.2f}[/bold]"
    )


if __name__ == "__main__":
    app()
