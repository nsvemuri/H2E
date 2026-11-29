"""Stage 5: Essence-preserving local-first translation with quality gate & budget-capped cloud router."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path

import httpx

from h2e.llm import HybridLlmClient, LlmResponse
from h2e.models import (
    BookBlock,
    BookDocument,
    BookGlossary,
    Chapter,
    FigureKind,
    FigureRecord,
    GlossaryEntry,
    H2EConfig,
    LayoutLabel,
    QualityCheckResult,
    TranslationConfig,
)
from h2e.progress import Heartbeat, log
from h2e.quality import assess_workspace, print_quality
from h2e.state import BudgetExceededError, ProjectState
from h2e.text_utils import devanagari_ratio
from h2e.workspace import BookWorkspace

# Static cache-friendly system prompt for spiritual prose
_PROSE_SYSTEM_PROMPT = """You are an acclaimed literary translator specializing in Indian spiritual, philosophical, and devotional Hindi and Sanskrit literature.

Your mandate:
1. Preserve the spiritual essence, contemplative cadence, warmth, and philosophical precision of the original author.
2. Render idioms and metaphors naturally into graceful, dignified English—never dry bureaucratic or overly clinical prose.
3. Strictly follow the provided Book Glossary for sacred and philosophical terms.
4. Preserve paragraph breaks, meaning, and nuance completely; do not omit or invent sentences.
5. Output ONLY the translated English text with no preamble, translator commentary, or markdown fences."""

_VERSE_SYSTEM_PROMPT = """You are a scholar-poet translating Sanskrit shlokas and Hindi devotional verses (doha, chaupai, pad) into luminous, accurate English.

Return STRICT JSON with exactly two string keys:
- "iast": faithful IAST transliteration of the Devanagari verse preserving line breaks
- "english": poetic, essence-preserving English rendering preserving line structure and devotional cadence

Strictly honor the provided Book Glossary. Output ONLY valid JSON."""

_LABEL_SYSTEM_PROMPT = """You translate short Hindi diagram/chart labels from an Indian spiritual book into concise English labels that must fit inside compact diagram boxes.

Return STRICT JSON mapping each label_id to a concise English label (1 to 4 words max, honoring the provided glossary). Output ONLY valid JSON."""

_SUMMARY_SYSTEM_PROMPT = (
    "Summarize the following translated spiritual passage in 2 concise sentences capturing "
    "its central philosophical thread and key subjects, solely to maintain continuity for the next section."
)

_POLISH_SYSTEM_PROMPT = """You are a senior literary editor refining an English translation of an Indian spiritual book.
Improve flow, rhythm, and tonal consistency while keeping every philosophical term, verse block, markdown heading, figure link, and footnote intact.
Do not alter factual meaning or remove any content. Return ONLY the polished prose."""


def select_relevant_glossary(text: str, glossary: BookGlossary) -> list[GlossaryEntry]:
    """Return only glossary entries appearing in `text` to keep prompt token count minimal."""
    return [e for e in glossary.entries if e.hindi and e.hindi in text]


def format_glossary_prompt(entries: list[GlossaryEntry], style_notes: str) -> str:
    lines = [f"Style guidance: {style_notes}"]
    if entries:
        lines.append("Required Book Glossary for this passage:")
        for e in entries:
            extra = f" (IAST: {e.iast})" if e.iast else ""
            lines.append(f"- {e.hindi} -> {e.english}{extra}")
    return "\n".join(lines)


def evaluate_translation_quality(
    source_hindi: str,
    translated_english: str,
    relevant_glossary: list[GlossaryEntry],
    cfg: TranslationConfig,
) -> QualityCheckResult:
    """Deterministic automated quality gate to catch leakage, truncation, or glossary drift."""
    issues: list[str] = []
    src = source_hindi.strip()
    out = translated_english.strip()

    if not out:
        return QualityCheckResult(passed=False, issues=["Empty translation output"], length_ratio=0.0)

    leak = devanagari_ratio(out)
    if leak > cfg.max_devanagari_leak_ratio:
        issues.append(f"Devanagari leakage in English output ({leak:.1%})")

    length_ratio = len(out) / max(1, len(src))
    if len(src) >= 40:
        if length_ratio < cfg.min_length_ratio:
            issues.append(f"Suspiciously short output (ratio={length_ratio:.2f})")
        elif length_ratio > cfg.max_length_ratio:
            issues.append(f"Suspiciously verbose/hallucinated output (ratio={length_ratio:.2f})")

    # Check high-priority transliterated spiritual terms (e.g., Brahman, Ātman, Guru, Yoga)
    missing_terms: list[str] = []
    out_lower = out.lower()
    for entry in relevant_glossary:
        if entry.keep_transliterated and entry.iast:
            stem = entry.iast.lower()
            ascii_stem = _strip_diacritics(stem)
            eng_first = entry.english.split("(")[0].strip().lower()
            if (
                stem not in out_lower
                and ascii_stem not in out_lower
                and (not eng_first or eng_first not in out_lower)
            ):
                missing_terms.append(f"{entry.hindi}->{entry.english}")
    if len(missing_terms) >= 2:
        issues.append("Glossary drift: " + ", ".join(missing_terms[:4]))

    return QualityCheckResult(
        passed=len(issues) == 0,
        issues=issues,
        devanagari_leak_ratio=round(leak, 4),
        length_ratio=round(length_ratio, 3),
        missing_glossary_terms=missing_terms,
    )


def _strip_diacritics(text: str) -> str:
    import unicodedata

    return "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )


def _parse_json_object(raw: str) -> dict[str, str]:
    match = re.search(r"\{[\s\S]*\}", raw)
    if not match:
        return {}
    try:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items()}
    except Exception:
        pass
    return {}


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[।॥.!?])\s+|\n+")


def split_translation_chunks(text: str, target_chars: int) -> list[str]:
    """Split a passage on sentence boundaries so each local call stays small enough to finish."""
    cleaned = text.strip()
    target = max(400, target_chars)
    if len(cleaned) <= target:
        return [cleaned] if cleaned else []

    sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(cleaned) if part.strip()]
    if len(sentences) <= 1:
        return _hard_split(cleaned, target)

    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > target:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_hard_split(sentence, target))
            continue
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= target:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def _hard_split(text: str, target_chars: int) -> list[str]:
    return [
        piece.strip()
        for piece in (text[index : index + target_chars] for index in range(0, len(text), target_chars))
        if piece.strip()
    ]


def _local_translate_source(
    llm: HybridLlmClient,
    *,
    system_prompt: str,
    build_user_prompt: Callable[[str], str],
    source: str,
    stage: str,
    item_key: str,
    temperature: float | None = None,
) -> LlmResponse:
    """Call the local model, and split the source if that call times out."""
    try:
        return llm.chat_local(
            system_prompt=system_prompt,
            user_prompt=build_user_prompt(source),
            stage=stage,
            item_key=item_key,
            temperature=temperature,
        )
    except httpx.TimeoutException:
        parts = split_translation_chunks(source, max(400, len(source) // 2))
        if len(parts) < 2:
            log(f"[translate] {item_key} timed out; retrying the same passage once")
            return llm.chat_local(
                system_prompt=system_prompt,
                user_prompt=build_user_prompt(source),
                stage=stage,
                item_key=f"{item_key}_retry",
                temperature=temperature,
            )
        log(
            f"[translate] {item_key} timed out after the local model wait; "
            f"continuing in {len(parts)} smaller parts"
        )
        translated = [
            _local_translate_source(
                llm,
                system_prompt=system_prompt,
                build_user_prompt=build_user_prompt,
                source=part,
                stage=stage,
                item_key=f"{item_key}_p{index}",
                temperature=temperature,
            )
            for index, part in enumerate(parts, start=1)
        ]
        return LlmResponse(
            text="\n\n".join(part.text.strip() for part in translated if part.text.strip()),
            tier="local",
            provider="ollama",
            model=translated[-1].model,
            prompt_tokens=sum(part.prompt_tokens for part in translated),
            completion_tokens=sum(part.completion_tokens for part in translated),
        )


def _translate_verse_block(
    blk: BookBlock,
    glossary: BookGlossary,
    rolling_context: str,
    cfg: H2EConfig,
    llm: HybridLlmClient,
    state: ProjectState,
) -> None:
    relevant = select_relevant_glossary(blk.hindi_text, glossary)
    gloss_str = format_glossary_prompt(relevant, glossary.style_notes)
    chunks = split_translation_chunks(blk.hindi_text, cfg.translation.chunk_target_chars) or [blk.hindi_text]
    if len(chunks) > 1:
        log(f"[translate] {blk.block_id}: splitting verse into {len(chunks)} parts")

    def _verse_prompt(source: str) -> str:
        return (
            f"{gloss_str}\n\n"
            + (f"Preceding context: {rolling_context}\n\n" if rolling_context else "")
            + f"Original Devanagari verse:\n{source}"
        )

    resp: LlmResponse | None = None
    # Tier 2 direct escalation for poetic/Sanskrit verses when cloud is enabled.
    # Long verses stay local and chunked; one cloud call would be the expensive path.
    if cfg.translation.cloud_enabled and cfg.translation.escalate_verses and len(chunks) == 1:
        try:
            resp = llm.chat_cloud(
                system_prompt=_VERSE_SYSTEM_PROMPT,
                user_prompt=_verse_prompt(chunks[0]),
                stage="translate_verse",
                item_key=blk.block_id,
                model_override=cfg.translation.cloud_verse_model,
                notes="Poetic/Sanskrit verse escalation",
            )
        except BudgetExceededError as exc:
            blk.needs_review = True
            blk.review_reasons.append(f"Verse stayed local ({exc})")
        except Exception as exc:
            blk.needs_review = True
            blk.review_reasons.append(f"Cloud verse call failed, used local ({exc})")

    if resp is None:
        parts = [
            _local_translate_source(
                llm,
                system_prompt=_VERSE_SYSTEM_PROMPT,
                build_user_prompt=_verse_prompt,
                source=chunk,
                stage="translate_verse",
                item_key=blk.block_id if len(chunks) == 1 else f"{blk.block_id}_v{index}",
            )
            for index, chunk in enumerate(chunks, start=1)
        ]
        resp = LlmResponse(
            text="\n\n".join(part.text.strip() for part in parts if part.text.strip()),
            tier="local",
            provider="ollama",
            model=parts[-1].model,
            prompt_tokens=sum(part.prompt_tokens for part in parts),
            completion_tokens=sum(part.completion_tokens for part in parts),
        )

    parsed = _parse_json_object(resp.text)
    if parsed.get("english"):
        blk.iast_text = parsed.get("iast", "").strip()
        blk.english_text = parsed["english"].strip()
    else:
        blk.english_text = resp.text.strip()
        blk.needs_review = True
        blk.review_reasons.append("Verse JSON formatting fallback; verify IAST/line breaks")

    blk.translation_tier = resp.tier
    blk.model_used = resp.model

    # Flag verses for optional literary verification in review_report.md
    state.add_review_flag(
        stage="translate",
        item_key=blk.block_id,
        page_number=blk.source_pages[0] if blk.source_pages else None,
        severity="low" if not blk.needs_review else "medium",
        reason="; ".join(blk.review_reasons) or f"Verse block ({resp.tier}: {resp.model})",
        snippet=blk.english_text,
    )


def _translate_prose_block(
    blk: BookBlock,
    glossary: BookGlossary,
    rolling_context: str,
    cfg: H2EConfig,
    llm: HybridLlmClient,
    state: ProjectState,
) -> None:
    relevant = select_relevant_glossary(blk.hindi_text, glossary)
    gloss_str = format_glossary_prompt(relevant, glossary.style_notes)
    kind_hint = {
        LayoutLabel.SECTION_HEADER: "This is a section heading. Keep it concise and dignified.",
        LayoutLabel.FOOTNOTE: "This is a scholarly/scriptural footnote. Translate accurately and concisely.",
        LayoutLabel.QUOTE: "This is a quoted spiritual saying or epigraph.",
    }.get(blk.kind, "Translate this spiritual book passage faithfully into graceful English.")

    chunks = split_translation_chunks(blk.hindi_text, cfg.translation.chunk_target_chars) or [blk.hindi_text]
    if len(chunks) > 1:
        log(
            f"[translate] {blk.block_id}: splitting {len(blk.hindi_text)} characters "
            f"into {len(chunks)} parts"
        )

    def _prose_prompt(source: str) -> str:
        return (
            f"{gloss_str}\n\n"
            + (f"Preceding context: {rolling_context}\n\n" if rolling_context else "")
            + f"{kind_hint}\n\nOriginal Hindi text:\n{source}"
        )

    # Tier 0: Local Ollama gemma3:12b ($0), one short call per chunk.
    parts = [
        _local_translate_source(
            llm,
            system_prompt=_PROSE_SYSTEM_PROMPT,
            build_user_prompt=_prose_prompt,
            source=chunk,
            stage="translate_prose",
            item_key=blk.block_id if len(chunks) == 1 else f"{blk.block_id}_c{index}",
        )
        for index, chunk in enumerate(chunks, start=1)
    ]
    resp = LlmResponse(
        text="\n\n".join(part.text.strip() for part in parts if part.text.strip()),
        tier="local",
        provider="ollama",
        model=parts[-1].model,
        prompt_tokens=sum(part.prompt_tokens for part in parts),
        completion_tokens=sum(part.completion_tokens for part in parts),
    )
    qe = evaluate_translation_quality(blk.hindi_text, resp.text, relevant, cfg.translation)

    # Tier 1: Local corrective retry ($0) if quality gate failed.
    # Skip this for an already-chunked passage; resending the whole block is what timed out.
    retries = 0
    while not qe.passed and retries < cfg.translation.max_local_retries and len(chunks) == 1:
        retries += 1
        issues = "; ".join(qe.issues)
        retry_resp = _local_translate_source(
            llm,
            system_prompt=_PROSE_SYSTEM_PROMPT,
            build_user_prompt=lambda source, issues=issues: (
                f"{_prose_prompt(source)}\n\n"
                f"Previous draft had issues: {issues}.\n"
                "Fix every issue completely. Ensure ZERO Devanagari remains and honor all glossary terms."
            ),
            source=chunks[0],
            stage="translate_retry",
            item_key=blk.block_id,
            temperature=0.15,
        )
        retry_qe = evaluate_translation_quality(
            blk.hindi_text, retry_resp.text, relevant, cfg.translation
        )
        if retry_qe.passed or len(retry_qe.issues) < len(qe.issues):
            resp = retry_resp
            qe = retry_qe

    # Tier 2: Selective Cloud Escalation ONLY if still failing quality gate AND budget permits
    if (
        not qe.passed
        and cfg.translation.cloud_enabled
        and len(chunks) == 1
        and cfg.translation.escalate_on_quality_fail
    ):
        try:
            cloud_resp = llm.chat_cloud(
                system_prompt=_PROSE_SYSTEM_PROMPT,
                user_prompt=_prose_prompt(chunks[0]),
                stage="translate_escalate",
                item_key=blk.block_id,
                notes="Quality gate escalation: " + "; ".join(qe.issues),
            )
            cloud_qe = evaluate_translation_quality(
                blk.hindi_text, cloud_resp.text, relevant, cfg.translation
            )
            if cloud_qe.passed or len(cloud_qe.issues) <= len(qe.issues):
                resp = cloud_resp
                qe = cloud_qe
        except BudgetExceededError as exc:
            blk.needs_review = True
            blk.review_reasons.append(f"Escalation skipped ({exc})")
        except Exception as exc:
            blk.needs_review = True
            blk.review_reasons.append(f"Cloud escalation error ({exc})")

    blk.english_text = resp.text.strip()
    blk.translation_tier = resp.tier
    blk.model_used = resp.model

    if not qe.passed:
        blk.needs_review = True
        blk.review_reasons.extend(qe.issues)
        state.add_review_flag(
            stage="translate",
            item_key=blk.block_id,
            page_number=blk.source_pages[0] if blk.source_pages else None,
            severity="high",
            reason="; ".join(qe.issues),
            snippet=blk.english_text,
        )


def _translate_figures_and_labels(
    ws: BookWorkspace,
    doc: BookDocument,
    glossary: BookGlossary,
    cfg: H2EConfig,
    llm: HybridLlmClient,
    force: bool,
) -> None:
    """Translate figure captions and labeled-diagram text boxes, syncing back to labels.json."""
    figure_ids = list(doc.figures)
    for index, fig_id in enumerate(figure_ids, start=1):
        fig = doc.figures[fig_id]
        # 1. Translate caption
        if fig.caption_hindi and (force or not fig.caption_english):
            log(f"[translate] figure {index}/{len(figure_ids)} {fig_id}: caption")
            relevant = select_relevant_glossary(fig.caption_hindi, glossary)
            with Heartbeat(f"[translate] figure {fig_id} caption is still being translated"):
                resp = llm.chat_local(
                    system_prompt=_PROSE_SYSTEM_PROMPT,
                    user_prompt=(
                        f"{format_glossary_prompt(relevant, glossary.style_notes)}\n\n"
                        f"Translate this figure caption concisely:\n{fig.caption_hindi}"
                    ),
                    stage="translate_caption",
                    item_key=fig_id,
                    temperature=0.15,
                )
            fig.caption_english = resp.text.strip()

        # 2. Batch-translate diagram labels concisely (1 local call per diagram!)
        if fig.kind == FigureKind.LABELED_DIAGRAM and fig.labels:
            pending_labels = [lbl for lbl in fig.labels if force or not lbl.english_text]
            if pending_labels:
                log(
                    f"[translate] figure {index}/{len(figure_ids)} {fig_id}: "
                    f"{len(pending_labels)} diagram labels"
                )
                combined_hi = " ".join(lbl.hindi_text for lbl in pending_labels)
                relevant = select_relevant_glossary(combined_hi, glossary)
                label_map_in = {lbl.label_id: lbl.hindi_text for lbl in pending_labels}
                with Heartbeat(f"[translate] figure {fig_id} labels are still being translated"):
                    resp = llm.chat_local(
                        system_prompt=_LABEL_SYSTEM_PROMPT,
                        user_prompt=(
                            f"{format_glossary_prompt(relevant, glossary.style_notes)}\n\n"
                            f"Diagram caption: {fig.caption_english or fig.caption_hindi}\n"
                            f"Labels JSON to translate:\n{json.dumps(label_map_in, ensure_ascii=False, indent=2)}"
                        ),
                        stage="translate_diagram_labels",
                        item_key=fig_id,
                        temperature=0.1,
                    )
                translated_map = _parse_json_object(resp.text)
                for lbl in pending_labels:
                    if lbl.label_id in translated_map and translated_map[lbl.label_id].strip():
                        lbl.english_text = translated_map[lbl.label_id].strip()
                    else:
                        # Single-label fallback if JSON key was missed
                        fb = llm.chat_local(
                            system_prompt="Translate this Hindi diagram label into 1-4 English words only.",
                            user_prompt=lbl.hindi_text,
                            stage="translate_diagram_labels",
                            item_key=f"{fig_id}_{lbl.label_id}",
                            temperature=0.1,
                        )
                        lbl.english_text = fb.text.strip().splitlines()[0]

                # Write updated editable labels.json for Stage 4 --render-only
                labels_path = ws.figures_dir / f"{fig_id}_labels.json"
                labels_path.write_text(
                    json.dumps(
                        {
                            "figure_id": fig.figure_id,
                            "page_number": fig.page_number,
                            "kind": fig.kind.value,
                            "caption_hindi": fig.caption_hindi,
                            "caption_english": fig.caption_english,
                            "labels": [lbl.model_dump(mode="json") for lbl in fig.labels],
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )


def export_chapters_markdown(ws: BookWorkspace, doc: BookDocument) -> list[Path]:
    """Write human-editable chapter Markdown files to `book/chapters/`."""
    ws.chapters_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for ch in doc.chapters:
        fname = f"{ch.chapter_number:02d}_chapter.md"
        path = ws.chapters_dir / fname
        lines: list[str] = [
            "---",
            f"chapter_number: {ch.chapter_number}",
            f'title_english: "{(ch.title_english or ch.title_hindi).replace(chr(34), chr(39))}"',
            f'title_hindi: "{ch.title_hindi.replace(chr(34), chr(39))}"',
            f"pages: {ch.start_page}-{ch.end_page}",
            "---",
            "",
            f"# {ch.title_english or ch.title_hindi}",
            "",
        ]
        for blk in ch.blocks:
            if blk.kind == LayoutLabel.SECTION_HEADER:
                lines.append(f"## {blk.english_text or blk.hindi_text}")
                lines.append("")
            elif blk.kind == LayoutLabel.VERSE:
                lines.append(":::verse")
                if blk.hindi_text:
                    lines.append("```devanagari")
                    lines.append(blk.hindi_text.strip())
                    lines.append("```")
                if blk.iast_text:
                    lines.append("```iast")
                    lines.append(blk.iast_text.strip())
                    lines.append("```")
                lines.append(blk.english_text.strip())
                lines.append(":::")
                lines.append("")
            elif blk.kind == LayoutLabel.FIGURE and blk.figure_id:
                fig = doc.figures.get(blk.figure_id)
                caption = (fig.caption_english if fig else "") or blk.english_text or (fig.caption_hindi if fig else "")
                rel_asset = f"assets/figures/{blk.figure_id}.png"
                lines.append(f"![{caption}]({rel_asset})")
                lines.append("")
            elif blk.kind == LayoutLabel.FOOTNOTE:
                lines.append(f"> **Note:** {blk.english_text or blk.hindi_text}")
                lines.append("")
            elif blk.kind == LayoutLabel.QUOTE:
                lines.append(f"> {blk.english_text or blk.hindi_text}")
                lines.append("")
            else:
                lines.append(blk.english_text or blk.hindi_text)
                lines.append("")

        path.write_text("\n".join(lines), encoding="utf-8")
        written.append(path)
    return written


def write_review_report(ws: BookWorkspace, state: ProjectState, doc: BookDocument) -> Path:
    """Generate a focused `review_report.md` highlighting only items deserving human eyeballs."""
    flags = state.list_review_flags()
    cost_rows = state.cost_summary()
    quality = assess_workspace(ws)

    lines: list[str] = [
        f"# H2E Review Report: {doc.metadata.title_english or ws.slug}",
        "",
        f"- **Chapters:** {len(doc.chapters)}",
        f"- **Figures:** {len(doc.figures)} "
        f"({sum(1 for f in doc.figures.values() if f.kind == FigureKind.LABELED_DIAGRAM)} localized diagrams, "
        f"{sum(1 for f in doc.figures.values() if f.kind == FigureKind.ARTWORK)} preserved artworks)",
        f"- **Total Cloud Spend:** ${state.total_cloud_spend():.4f}",
        f"- **Flagged Items:** {len(flags)}",
        "",
        quality.markdown() if quality else "",
        "",
        "## How to Review & Rebuild ($0 LLM Cost)",
        "1. Edit any translated prose/verse in `book/chapters/*.md`.",
        "2. Edit any diagram English label in `figures/<fig_id>_labels.json`, then run `h2e images <book> --render-only`.",
        "3. Run `h2e build <book>` to recompile the print-ready PDF in ~1 second.",
        "",
        "## Flagged Items",
        "",
    ]
    if not flags:
        lines.append("No issues were flagged across OCR, figures, or translation.")
    else:
        for fl in flags:
            pg = f"Page {fl['page_number']}" if fl["page_number"] else "General"
            lines.append(
                f"- **[{fl['severity'].upper()}] {fl['stage']} / `{fl['item_key']}` ({pg})**: "
                f"{fl['reason']}"
            )
            if fl["snippet"]:
                snippet_one = fl["snippet"].replace("\n", " ")[:180]
                lines.append(f"  - Preview: _{snippet_one}_")

    if cost_rows:
        lines.extend(["", "## LLM Usage Summary", ""])
        for r in cost_rows:
            lines.append(
                f"- `{r['stage']}` ({r['tier']} / `{r['model']}`): "
                f"{r['calls']} calls, {int(r['prompt_tokens'] or 0):,} in / "
                f"{int(r['completion_tokens'] or 0):,} out, ${float(r['cost_usd'] or 0.0):.4f}"
            )

    ws.review_report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ws.review_report_path


def run_translate_stage(
    ws: BookWorkspace,
    cfg: H2EConfig,
    chapter_filter: set[int] | None = None,
    polish: str = "none",
    force: bool = False,
) -> BookDocument:
    """Execute Stage 5 (Hybrid Spiritual Translation + Editable Markdown + Review Report)."""
    source_path = (
        ws.translated_book_path
        if (ws.translated_book_path.exists() and not force)
        else ws.reconstructed_book_path
    )
    if not source_path.exists():
        raise FileNotFoundError(
            f"Reconstructed book missing at {ws.reconstructed_book_path}. Run `h2e ocr` first."
        )

    doc = BookDocument.model_validate_json(source_path.read_text(encoding="utf-8"))

    # Merge latest figures manifest (e.g. diagram labels extracted by Stage 4)
    if ws.figures_manifest_path.exists():
        raw_figs = json.loads(ws.figures_manifest_path.read_text(encoding="utf-8"))
        for k, v in raw_figs.items():
            doc.figures[k] = FigureRecord.model_validate(v)

    glossary = (
        BookGlossary.load(ws.glossary_path)
        if ws.glossary_path.exists()
        else BookGlossary(book_slug=ws.slug)
    )

    state = ProjectState(ws.state_db_path)
    state.mark_stage_started(
        "translate",
        {"local_model": cfg.translation.local_model, "cloud_enabled": cfg.translation.cloud_enabled},
    )
    if force:
        state.clear_stage_checkpoints("translate")
        state.clear_review_flags("translate")

    llm = HybridLlmClient(cfg.translation, state)

    try:
        target_chapters = [
            ch for ch in doc.chapters if chapter_filter is None or ch.chapter_number in chapter_filter
        ]
        total_blocks = sum(
            1
            for ch in target_chapters
            for blk in ch.blocks
            if blk.kind != LayoutLabel.FIGURE and blk.hindi_text.strip()
        )
        finished_blocks = 0
        log(f"[translate] {total_blocks} text blocks queued")

        for ch in target_chapters:
                # Translate chapter title
                if ch.title_hindi and (force or not ch.title_english):
                    log(f"[translate] chapter {ch.chapter_number} title")
                    rel = select_relevant_glossary(ch.title_hindi, glossary)
                    with Heartbeat("[translate] still waiting on the local model for the chapter title"):
                        resp = llm.chat_local(
                            system_prompt=_PROSE_SYSTEM_PROMPT,
                            user_prompt=(
                                f"{format_glossary_prompt(rel, glossary.style_notes)}\n\n"
                                f"Translate this chapter title gracefully (title only):\n{ch.title_hindi}"
                            ),
                            stage="translate_title",
                            item_key=f"ch_{ch.chapter_number:02d}",
                            temperature=0.15,
                        )
                    ch.title_english = resp.text.strip().strip('"').splitlines()[0]

                rolling_summary = ""
                recent_translated: list[str] = []

                for blk in ch.blocks:
                    if blk.kind == LayoutLabel.FIGURE or not blk.hindi_text.strip():
                        continue
                    finished_blocks += 1
                    if not force and state.is_item_completed("translate", blk.block_id) and blk.english_text:
                        recent_translated.append(blk.english_text)
                        log(
                            f"[translate] block {finished_blocks}/{total_blocks} "
                            f"{blk.block_id}: already translated, skipping"
                        )
                        continue

                    log(
                        f"[translate] block {finished_blocks}/{total_blocks} "
                        f"{blk.block_id} ({blk.kind.value}) via {cfg.translation.local_model}"
                    )
                    with Heartbeat(
                        f"[translate] block {finished_blocks}/{total_blocks} "
                        f"{blk.block_id} is still being translated"
                    ):
                        if blk.kind == LayoutLabel.VERSE:
                            _translate_verse_block(blk, glossary, rolling_summary, cfg, llm, state)
                        else:
                            _translate_prose_block(blk, glossary, rolling_summary, cfg, llm, state)

                    recent_translated.append(blk.english_text)
                    ws.translated_book_path.write_text(doc.model_dump_json(indent=2), encoding="utf-8")
                    state.set_checkpoint(
                        "translate",
                        blk.block_id,
                        "completed",
                        {"tier": blk.translation_tier, "model": blk.model_used},
                    )
                    log(
                        f"[translate] block {finished_blocks}/{total_blocks} "
                        f"{blk.block_id}: saved ({blk.translation_tier})"
                    )

                    # Refresh compact rolling summary every 3 blocks (local $0)
                    if len(recent_translated) >= 3:
                        joined = "\n\n".join(recent_translated[-3:])[:2500]
                        try:
                            sum_resp = llm.chat_local(
                                system_prompt=_SUMMARY_SYSTEM_PROMPT,
                                user_prompt=joined,
                                stage="translate_context",
                                item_key=f"ctx_{blk.block_id}",
                                temperature=0.1,
                            )
                            rolling_summary = sum_resp.text.strip()
                        except Exception:
                            pass
                        recent_translated = recent_translated[-1:]

                # Optional chapter-level polish pass
                if polish in ("local", "cloud"):
                    _polish_chapter(ch, polish, cfg, llm, state)

        # Translate figure captions & diagram labels
        _translate_figures_and_labels(ws, doc, glossary, cfg, llm, force=force)

        # Persist final book JSON, editable Markdown chapters, and review report
        ws.translated_book_path.write_text(doc.model_dump_json(indent=2), encoding="utf-8")
        if doc.figures:
            ws.figures_manifest_path.write_text(
                json.dumps(
                    {k: v.model_dump(mode="json") for k, v in doc.figures.items()},
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        export_chapters_markdown(ws, doc)
        write_review_report(ws, state, doc)
        print_quality(assess_workspace(ws))

        if cfg.runtime.unload_ollama_after_stage:
            llm.unload_local()

        state.mark_stage_completed(
            "translate",
            {
                "chapters": len(target_chapters),
                "cloud_spend_usd": round(state.total_cloud_spend(), 4),
            },
        )
        return doc
    except Exception as exc:
        state.mark_stage_failed("translate", str(exc))
        raise


def _polish_chapter(
    ch: Chapter,
    mode: str,
    cfg: H2EConfig,
    llm: HybridLlmClient,
    state: ProjectState,
) -> None:
    """Optional light editorial polish on prose blocks of a chapter."""
    for blk in ch.blocks:
        if blk.kind != LayoutLabel.TEXT or not blk.english_text:
            continue
        try:
            if mode == "cloud" and cfg.translation.cloud_enabled:
                resp = llm.chat_cloud(
                    system_prompt=_POLISH_SYSTEM_PROMPT,
                    user_prompt=blk.english_text,
                    stage="polish",
                    item_key=blk.block_id,
                    notes="User-requested chapter cloud polish",
                )
            else:
                resp = llm.chat_local(
                    system_prompt=_POLISH_SYSTEM_PROMPT,
                    user_prompt=blk.english_text,
                    stage="polish",
                    item_key=blk.block_id,
                )
            if resp.text.strip():
                blk.english_text = resp.text.strip()
        except BudgetExceededError as exc:
            state.add_review_flag(
                stage="polish",
                item_key=blk.block_id,
                page_number=blk.source_pages[0] if blk.source_pages else None,
                severity="low",
                reason=f"Cloud polish skipped ({exc})",
            )
            break
