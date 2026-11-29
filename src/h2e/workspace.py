"""Project workspace directory structure helper."""

from __future__ import annotations

import re
from pathlib import Path

from h2e.models import BookMetadata, H2EConfig


def slugify(name: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", name.lower()).strip()
    slug = re.sub(r"[-\s]+", "_", slug)
    return slug or "book"


class BookWorkspace:
    """Manages all file paths for a single book translation project."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()

    @classmethod
    def from_slug(cls, slug_or_path: str, base_dir: Path | None = None) -> "BookWorkspace":
        candidate = Path(slug_or_path)
        if candidate.exists() and candidate.is_dir() and (candidate / "config.yaml").exists():
            return cls(candidate)
        workspace_base = base_dir or Path("projects")
        return cls(workspace_base / slugify(slug_or_path))

    @property
    def slug(self) -> str:
        return self.root.name

    @property
    def config_path(self) -> Path:
        return self.root / "config.yaml"

    @property
    def state_db_path(self) -> Path:
        return self.root / "state.sqlite"

    @property
    def metadata_path(self) -> Path:
        return self.root / "book" / "metadata.yaml"

    @property
    def raw_pages_dir(self) -> Path:
        return self.root / "ingest" / "raw_pages"

    @property
    def clean_pages_dir(self) -> Path:
        return self.root / "ingest" / "clean_pages"

    @property
    def ingest_manifest_path(self) -> Path:
        return self.root / "ingest" / "manifest.json"

    @property
    def ocr_dir(self) -> Path:
        return self.root / "ocr"

    @property
    def ocr_crops_dir(self) -> Path:
        return self.root / "ocr" / "crops"

    @property
    def reconstructed_book_path(self) -> Path:
        return self.root / "reconstructed" / "book.json"

    @property
    def figures_dir(self) -> Path:
        return self.root / "figures"

    @property
    def figures_manifest_path(self) -> Path:
        return self.root / "figures" / "figures.json"

    @property
    def glossary_path(self) -> Path:
        return self.root / "glossary.yaml"

    @property
    def translated_book_path(self) -> Path:
        return self.root / "book" / "translated_book.json"

    @property
    def chapters_dir(self) -> Path:
        return self.root / "book" / "chapters"

    @property
    def book_figures_dir(self) -> Path:
        return self.root / "book" / "assets" / "figures"

    @property
    def review_report_path(self) -> Path:
        return self.root / "review_report.md"

    @property
    def quality_report_path(self) -> Path:
        return self.root / "quality_report.json"

    @property
    def typst_source_path(self) -> Path:
        return self.root / "output" / f"{self.slug}.typ"

    @property
    def output_pdf_path(self) -> Path:
        return self.root / "output" / f"{self.slug}.pdf"

    def ensure_dirs(self) -> None:
        for d in (
            self.root,
            self.raw_pages_dir,
            self.clean_pages_dir,
            self.ocr_dir,
            self.ocr_crops_dir,
            self.reconstructed_book_path.parent,
            self.figures_dir,
            self.chapters_dir,
            self.book_figures_dir,
            self.output_pdf_path.parent,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def load_config(self) -> H2EConfig:
        return H2EConfig.load(self.config_path if self.config_path.exists() else None)

    def initialize(
        self,
        source_pdf: Path | None = None,
        config: H2EConfig | None = None,
        title_english: str = "",
        author_english: str = "",
    ) -> H2EConfig:
        self.ensure_dirs()
        cfg = config or H2EConfig.load()
        if not self.config_path.exists():
            cfg.save(self.config_path)
        if not self.metadata_path.exists():
            import yaml

            meta = BookMetadata(
                slug=self.slug,
                title_english=title_english or self.slug.replace("_", " ").title(),
                author_english=author_english,
                source_pdf=str(source_pdf.resolve()) if source_pdf else "",
            )
            self.metadata_path.write_text(
                yaml.safe_dump(meta.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
        return cfg
