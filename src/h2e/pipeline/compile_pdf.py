"""Stage 6: Compile editable Markdown chapters + figures + glossary into print-ready PDF via Typst."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import yaml

from h2e.models import BookGlossary, BookMetadata, H2EConfig
from h2e.state import ProjectState
from h2e.workspace import BookWorkspace


def _escape_typst_string(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"')


def _escape_typst_content(text: str) -> str:
    """Escape Typst markup metacharacters while preserving simple Markdown **bold** and *italic*."""
    # Escape Typst special characters first
    escaped = (
        text.replace("\\", "\\\\")
        .replace("#", "\\#")
        .replace("$", "\\$")
        .replace("@", "\\@")
        .replace("<", "\\<")
        .replace(">", "\\>")
        .replace("[", "\\[")
        .replace("]", "\\]")
    )
    # Convert Markdown **bold** -> #strong[...] and *italic* -> #emph[...]
    escaped = re.sub(r"\*\*(.+?)\*\*", r"#strong[\1]", escaped)
    escaped = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"#emph[\1]", escaped)
    return escaped


def _parse_frontmatter(md_text: str) -> tuple[dict[str, object], str]:
    if not md_text.startswith("---"):
        return {}, md_text
    parts = md_text.split("---", 2)
    if len(parts) < 3:
        return {}, md_text
    meta = yaml.safe_load(parts[1]) or {}
    return meta, parts[2].lstrip("\n")


def _markdown_chapter_to_typst(md_text: str, ws: BookWorkspace, cfg: H2EConfig) -> str:
    """Convert one editable chapter Markdown file into Typst markup."""
    _meta, body = _parse_frontmatter(md_text)
    lines = body.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # 1. Custom verse block: :::verse ... :::
        if stripped == ":::verse":
            i += 1
            deva_lines: list[str] = []
            iast_lines: list[str] = []
            eng_lines: list[str] = []
            in_fence: str | None = None
            while i < n and lines[i].strip() != ":::":
                cur = lines[i]
                cs = cur.strip()
                if cs.startswith("```"):
                    if in_fence is None:
                        in_fence = cs[3:].strip().lower()
                    else:
                        in_fence = None
                elif in_fence == "devanagari":
                    deva_lines.append(cur)
                elif in_fence == "iast":
                    iast_lines.append(cur)
                else:
                    eng_lines.append(cur)
                i += 1
            i += 1  # consume closing :::

            mode = cfg.translation.verse_render_mode
            deva_str = "\n".join(deva_lines).strip() if mode == "bilingual" else ""
            iast_str = "\n".join(iast_lines).strip() if mode in ("bilingual", "iast_english") else ""
            eng_str = "\n".join(eng_lines).strip()
            dev_fonts = ", ".join(f'"{f}"' for f in cfg.pdf.devanagari_font)

            out.append(
                "#verse-block(\n"
                f'  devanagari: "{_escape_typst_string(deva_str)}",\n'
                f'  iast: "{_escape_typst_string(iast_str)}",\n'
                f'  english: "{_escape_typst_string(eng_str)}",\n'
                f"  devanagari-font: ({dev_fonts}),\n"
                ")\n"
            )
            continue

        # 2. Headings (# Chapter, ## Section, ### Subsection)
        if stripped.startswith("# "):
            out.append(f"= {_escape_typst_content(stripped[2:].strip())}\n")
            i += 1
            continue
        if stripped.startswith("## "):
            out.append(f"== {_escape_typst_content(stripped[3:].strip())}\n")
            i += 1
            continue
        if stripped.startswith("### "):
            out.append(f"=== {_escape_typst_content(stripped[4:].strip())}\n")
            i += 1
            continue

        # 3. Embedded figure: ![caption](assets/figures/fig_001.png)
        img_match = re.match(r"^!\[(.*?)\]\((.+?)\)$", stripped)
        if img_match:
            caption = re.sub(r"^(?:Figure|Fig\.?)\s*\d+\s*[:\.\-–—]\s*", "", img_match.group(1).strip(), flags=re.IGNORECASE)
            rel_path = img_match.group(2).strip()
            # Resolve path relative to workspace root for Typst (`--root ws.root`)
            candidate = ws.root / "book" / rel_path
            if candidate.exists():
                typst_img_path = "/" + str(candidate.relative_to(ws.root)).replace("\\", "/")
                out.append(
                    f'#book-figure("{_escape_typst_string(typst_img_path)}", '
                    f'caption: "{_escape_typst_string(caption)}")\n'
                )
            i += 1
            continue

        # 4. Blockquote / Note callout
        if stripped.startswith("> "):
            quote_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            joined = " ".join(quote_lines)
            out.append(f"#note-callout[{_escape_typst_content(joined)}]\n")
            continue

        # 5. Standard paragraph (collect consecutive non-empty plain lines)
        para_lines: list[str] = [stripped]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt.startswith(("#", ">", "![", ":::"))
            ):
                break
            para_lines.append(nxt)
            i += 1
        out.append(_escape_typst_content(" ".join(para_lines)) + "\n")

    return "\n".join(out)


def _glossary_sort_key(text: str) -> str:
    import unicodedata

    return "".join(
        c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn"
    )


def _glossary_to_typst(glossary: BookGlossary, cfg: H2EConfig) -> str:
    if not glossary.entries:
        return ""
    dev_fonts = ", ".join(f'"{f}"' for f in cfg.pdf.devanagari_font)
    lines = ["= Glossary of Spiritual Terms\n"]
    for entry in sorted(glossary.entries, key=lambda e: _glossary_sort_key(e.iast or e.english)):
        term_head = entry.iast or entry.english
        defn = entry.definition or entry.english
        lines.append(
            f"#par(first-line-indent: 0pt)[#strong[{_escape_typst_content(term_head)}] "
            f'(#text(font: ({dev_fonts}), "{_escape_typst_string(entry.hindi)}")) — '
            f"{_escape_typst_content(defn)}]\n"
        )
    return "\n".join(lines)


def generate_typst_source(ws: BookWorkspace, cfg: H2EConfig) -> Path:
    """Assemble the complete Typst `.typ` book manuscript from editable Markdown chapters."""
    chapter_files = sorted(ws.chapters_dir.glob("*.md"))
    if not chapter_files:
        raise FileNotFoundError(
            f"No chapter Markdown files found in {ws.chapters_dir}. Run `h2e translate` first."
        )

    metadata = (
        BookMetadata.model_validate(
            yaml.safe_load(ws.metadata_path.read_text(encoding="utf-8")) or {"slug": ws.slug}
        )
        if ws.metadata_path.exists()
        else BookMetadata(slug=ws.slug, title_english=ws.slug.replace("_", " ").title())
    )

    # Copy template into workspace output directory so `--root ws.root` is completely self-contained
    template_src = Path(cfg.pdf.template)
    if not template_src.is_absolute():
        template_src = Path(__file__).resolve().parents[3] / cfg.pdf.template
    if not template_src.exists():
        raise FileNotFoundError(f"Typst template not found at {template_src}")

    local_template = ws.output_pdf_path.parent / "spiritual_book.typ"
    shutil.copy2(template_src, local_template)

    body_fonts = ", ".join(f'"{f}"' for f in cfg.pdf.body_font + cfg.pdf.devanagari_font)
    deva_fonts = ", ".join(f'"{f}"' for f in cfg.pdf.devanagari_font)

    parts: list[str] = [
        '#import "spiritual_book.typ": spiritual-book, verse-block, book-figure, note-callout',
        "",
        "#show: spiritual-book.with(",
        f'  title-english: "{_escape_typst_string(metadata.title_english or ws.slug)}",',
        f'  title-hindi: "{_escape_typst_string(metadata.title_hindi)}",',
        f'  subtitle: "{_escape_typst_string(metadata.subtitle_english)}",',
        f'  author: "{_escape_typst_string(metadata.author_english)}",',
        f'  translator: "{_escape_typst_string(metadata.translator)}",',
        f"  paper-width: {cfg.pdf.paper_width},",
        f"  paper-height: {cfg.pdf.paper_height},",
        f"  margin-inside: {cfg.pdf.margin_inside},",
        f"  margin-outside: {cfg.pdf.margin_outside},",
        f"  margin-top: {cfg.pdf.margin_top},",
        f"  margin-bottom: {cfg.pdf.margin_bottom},",
        f"  body-font: ({body_fonts}),",
        f"  devanagari-font: ({deva_fonts}),",
        f"  body-size: {cfg.pdf.body_size},",
        f"  include-toc: {'true' if cfg.pdf.include_toc else 'false'},",
        ")",
        "",
    ]

    for ch_file in chapter_files:
        md = ch_file.read_text(encoding="utf-8")
        parts.append(_markdown_chapter_to_typst(md, ws, cfg))

    if cfg.pdf.include_glossary_appendix and ws.glossary_path.exists():
        glossary = BookGlossary.load(ws.glossary_path)
        parts.append(_glossary_to_typst(glossary, cfg))

    ws.typst_source_path.write_text("\n".join(parts), encoding="utf-8")
    return ws.typst_source_path


def run_build_stage(ws: BookWorkspace, cfg: H2EConfig) -> Path:
    """Execute Stage 6: Generate Typst source and compile print-ready English PDF."""
    typst_bin = shutil.which(cfg.pdf.compiler)
    if not typst_bin:
        raise RuntimeError("`typst` binary not found in PATH. Install via: brew install typst")

    state = ProjectState(ws.state_db_path)
    state.mark_stage_started("build")

    try:
        typ_path = generate_typst_source(ws, cfg)
        cmd = [
            typst_bin,
            "compile",
            "--root",
            str(ws.root),
            str(typ_path),
            str(ws.output_pdf_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Typst compilation failed (exit {proc.returncode}):\n{proc.stderr or proc.stdout}"
            )

        if not ws.output_pdf_path.exists() or ws.output_pdf_path.stat().st_size == 0:
            raise RuntimeError("Typst succeeded but produced an empty PDF.")

        state.mark_stage_completed(
            "build",
            {
                "output_pdf": str(ws.output_pdf_path),
                "size_bytes": ws.output_pdf_path.stat().st_size,
            },
        )
        return ws.output_pdf_path
    except Exception as exc:
        state.mark_stage_failed("build", str(exc))
        raise
