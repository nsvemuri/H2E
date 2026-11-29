"""Stage 3: Book-level spiritual & Sanskrit terminology extraction (`glossary.yaml`)."""

from __future__ import annotations

import json
import re
from collections import Counter

from h2e.llm import HybridLlmClient
from h2e.models import BookDocument, BookGlossary, GlossaryEntry, H2EConfig
from h2e.progress import Heartbeat, log
from h2e.state import ProjectState
from h2e.text_utils import extract_devanagari_words
from h2e.workspace import BookWorkspace

# Curated core spiritual/philosophical vocabulary frequently found in Hindi spiritual books.
SEED_SPIRITUAL_TERMS: dict[str, dict[str, object]] = {
    "आत्मा": {
        "iast": "Ātman",
        "english": "Ātman (the Self)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "The indwelling, eternal Self or pure consciousness.",
        "category": "spiritual",
    },
    "परमात्मा": {
        "iast": "Paramātman",
        "english": "Paramātman (the Supreme Self)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "The Supreme Universal Self or Absolute Spirit.",
        "category": "spiritual",
    },
    "ब्रह्म": {
        "iast": "Brahman",
        "english": "Brahman",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "The infinite, unchanging ultimate reality underlying all existence.",
        "category": "spiritual",
    },
    "धर्म": {
        "iast": "Dharma",
        "english": "dharma",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "Righteousness, cosmic order, and sacred duty.",
        "category": "spiritual",
    },
    "कर्म": {
        "iast": "Karma",
        "english": "karma",
        "keep_transliterated": True,
        "footnote_on_first_use": False,
        "definition": "Action and its moral or spiritual consequence.",
        "category": "spiritual",
    },
    "भक्ति": {
        "iast": "Bhakti",
        "english": "bhakti (devotion)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "Loving devotion and self-surrender to the Divine.",
        "category": "practice",
    },
    "ज्ञान": {
        "iast": "Jñāna",
        "english": "jñāna (spiritual wisdom)",
        "keep_transliterated": False,
        "footnote_on_first_use": True,
        "definition": "Direct liberating knowledge of ultimate truth.",
        "category": "spiritual",
    },
    "वैराग्य": {
        "iast": "Vairāgya",
        "english": "vairāgya (dispassion)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "Inner detachment from worldly cravings.",
        "category": "practice",
    },
    "मोक्ष": {
        "iast": "Mokṣa",
        "english": "mokṣa (liberation)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "Ultimate spiritual liberation from the cycle of birth and death.",
        "category": "spiritual",
    },
    "मुक्ति": {
        "iast": "Mukti",
        "english": "liberation (mukti)",
        "keep_transliterated": False,
        "footnote_on_first_use": False,
        "definition": "Freedom from bondage and suffering.",
        "category": "spiritual",
    },
    "प्राण": {
        "iast": "Prāṇa",
        "english": "prāṇa (vital life-force)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "Subtle life energy sustaining body and mind.",
        "category": "practice",
    },
    "समाधि": {
        "iast": "Samādhi",
        "english": "samādhi",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "State of deep meditative absorption and union.",
        "category": "practice",
    },
    "ध्यान": {
        "iast": "Dhyāna",
        "english": "meditation (dhyāna)",
        "keep_transliterated": False,
        "footnote_on_first_use": False,
        "definition": "Sustained contemplative absorption.",
        "category": "practice",
    },
    "साधना": {
        "iast": "Sādhanā",
        "english": "sādhanā (spiritual practice)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "Disciplined daily spiritual practice.",
        "category": "practice",
    },
    "साधक": {
        "iast": "Sādhaka",
        "english": "spiritual seeker (sādhaka)",
        "keep_transliterated": False,
        "footnote_on_first_use": False,
        "definition": "One who undertakes disciplined spiritual practice.",
        "category": "practice",
    },
    "संस्कार": {
        "iast": "Saṃskāra",
        "english": "saṃskāra (subtle impression)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "Subtle mental imprint left by past actions and experiences.",
        "category": "spiritual",
    },
    "माया": {
        "iast": "Māyā",
        "english": "māyā",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "The cosmic veiling power that makes the ephemeral appear absolute.",
        "category": "spiritual",
    },
    "सत्संग": {
        "iast": "Satsaṅga",
        "english": "satsaṅga (company of the wise)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "Fellowship with truth and realized souls.",
        "category": "practice",
    },
    "गुरु": {
        "iast": "Guru",
        "english": "Guru",
        "keep_transliterated": True,
        "footnote_on_first_use": False,
        "definition": "Spiritual preceptor who dispels ignorance.",
        "category": "spiritual",
    },
    "मंत्र": {
        "iast": "Mantra",
        "english": "mantra",
        "keep_transliterated": True,
        "footnote_on_first_use": False,
        "definition": "Sacred syllable or invocation used for contemplation.",
        "category": "practice",
    },
    "चक्र": {
        "iast": "Cakra",
        "english": "chakra",
        "keep_transliterated": True,
        "footnote_on_first_use": False,
        "definition": "Subtle energy center in the yogic body.",
        "category": "practice",
    },
    "कुण्डलिनी": {
        "iast": "Kuṇḍalinī",
        "english": "Kuṇḍalinī",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "Dormant spiritual energy residing at the base of the spine.",
        "category": "practice",
    },
    "अहंकार": {
        "iast": "Ahaṅkāra",
        "english": "ego-sense (ahaṅkāra)",
        "keep_transliterated": False,
        "footnote_on_first_use": True,
        "definition": "The 'I-maker' faculty of individual ego identification.",
        "category": "spiritual",
    },
    "चित्त": {
        "iast": "Citta",
        "english": "mind-stuff (citta)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "The field of consciousness, memory, and mental impressions.",
        "category": "spiritual",
    },
    "विवेक": {
        "iast": "Viveka",
        "english": "viveka (spiritual discernment)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "Discernment between the eternal and the transient.",
        "category": "spiritual",
    },
    "योग": {
        "iast": "Yoga",
        "english": "yoga",
        "keep_transliterated": True,
        "footnote_on_first_use": False,
        "definition": "Spiritual discipline of union with the Divine.",
        "category": "practice",
    },
    "प्राणायाम": {
        "iast": "Prāṇāyāma",
        "english": "prāṇāyāma",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "Yogic regulation and expansion of vital breath.",
        "category": "practice",
    },
    "श्रद्धा": {
        "iast": "Śraddhā",
        "english": "śraddhā (steadfast faith)",
        "keep_transliterated": False,
        "footnote_on_first_use": True,
        "definition": "Deep, trusting reverence grounded in clarity.",
        "category": "spiritual",
    },
    "जीव": {
        "iast": "Jīva",
        "english": "jīva (embodied soul)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "The individual embodied living soul.",
        "category": "spiritual",
    },
    "ईश्वर": {
        "iast": "Īśvara",
        "english": "Īśvara (the Lord)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "The Supreme Personal Lord and ruler of the cosmos.",
        "category": "deity",
    },
    "प्रकृति": {
        "iast": "Prakṛti",
        "english": "Prakṛti (primordial nature)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "Manifest and unmanifest cosmic nature composed of the three guṇas.",
        "category": "spiritual",
    },
    "पुरुष": {
        "iast": "Puruṣa",
        "english": "Puruṣa (pure witness consciousness)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "Pure, unchanging witnessing consciousness.",
        "category": "spiritual",
    },
    "तपस्या": {
        "iast": "Tapasyā",
        "english": "austerity (tapasyā)",
        "keep_transliterated": False,
        "footnote_on_first_use": True,
        "definition": "Focused spiritual discipline and inner fire.",
        "category": "practice",
    },
    "वेद": {
        "iast": "Veda",
        "english": "Vedas",
        "keep_transliterated": True,
        "footnote_on_first_use": False,
        "definition": "Ancient revealed scriptures of India.",
        "category": "scripture",
    },
    "उपनिषद": {
        "iast": "Upaniṣad",
        "english": "Upaniṣads",
        "keep_transliterated": True,
        "footnote_on_first_use": False,
        "definition": "Philosophical treatises forming the culmination of the Vedas.",
        "category": "scripture",
    },
    "गीता": {
        "iast": "Gītā",
        "english": "Bhagavad Gītā",
        "keep_transliterated": True,
        "footnote_on_first_use": False,
        "definition": "The sacred dialogue between Śrī Kṛṣṇa and Arjuna.",
        "category": "scripture",
    },
    "सहस्रार": {
        "iast": "Sahasrāra",
        "english": "Sahasrāra (Crown Chakra)",
        "keep_transliterated": True,
        "footnote_on_first_use": True,
        "definition": "The thousand-petaled lotus center at the crown of the head.",
        "category": "practice",
    },
    "आज्ञा": {
        "iast": "Ājñā",
        "english": "Ājñā (Third-Eye Chakra)",
        "keep_transliterated": True,
        "footnote_on_first_use": False,
        "definition": "The intuitive center between the eyebrows.",
        "category": "practice",
    },
    "अनाहत": {
        "iast": "Anāhata",
        "english": "Anāhata (Heart Chakra)",
        "keep_transliterated": True,
        "footnote_on_first_use": False,
        "definition": "The unstruck-sound center at the spiritual heart.",
        "category": "practice",
    },
    "मूलाधार": {
        "iast": "Mūlādhāra",
        "english": "Mūlādhāra (Root Chakra)",
        "keep_transliterated": True,
        "footnote_on_first_use": False,
        "definition": "The root foundation center at the base of the spine.",
        "category": "practice",
    },
}

_HINDI_STOPWORDS = {
    "और", "है", "हैं", "था", "थी", "थे", "हो", "होता", "होती", "होते", "होना", "हुआ", "हुई", "हुए",
    "का", "की", "के", "को", "में", "से", "पर", "ने", "तक", "लिए", "साथ", "द्वारा", "यह", "वह",
    "ये", "वे", "इस", "उस", "इन", "उन", "जो", "जिस", "जिसे", "जिसका", "जिसकी", "जिसके", "जब",
    "तब", "जहाँ", "वहाँ", "यहाँ", "कि", "तो", "भी", "ही", "नहीं", "न", "ना", "या", "अथवा", "परन्तु",
    "किन्तु", "लेकिन", "क्योंकि", "इसलिए", "तथा", "एवं", "कर", "करना", "करता", "करती", "करते",
    "किया", "किये", "गया", "गयी", "गये", "रहा", "रही", "रहे", "सकता", "सकती", "सकते", "चाहिए",
    "अपने", "अपना", "अपनी", "हमारे", "हमारा", "हमारी", "उनके", "उनका", "उनकी", "उसके", "उसका",
    "उसकी", "इसके", "इसका", "इसकी", "सब", "सभी", "कुछ", "बहुत", "अधिक", "एक", "दो", "तीन",
    "प्रकार", "रूप", "बात", "समय", "अध्याय", "पृष्ठ", "चित्र", "यदि", "फिर", "अब", "सदा",
}

_GLOSSARY_SYSTEM = (
    "You are a scholarly translator of Hindi and Sanskrit spiritual literature. "
    "Given a list of recurring Devanagari words from a spiritual book, identify ONLY the "
    "genuinely domain-specific spiritual, philosophical, scriptural, or proper-name terms "
    "(ignore ordinary everyday Hindi words). Return a strict JSON array of objects with keys: "
    "`hindi`, `iast`, `english`, `keep_transliterated` (bool), `definition` (<= 18 words)."
)


def _collect_book_text(doc: BookDocument) -> str:
    parts: list[str] = []
    for ch in doc.chapters:
        parts.append(ch.title_hindi)
        for blk in ch.blocks:
            if blk.hindi_text:
                parts.append(blk.hindi_text)
    for fig in doc.figures.values():
        if fig.caption_hindi:
            parts.append(fig.caption_hindi)
        for lbl in fig.labels:
            parts.append(lbl.hindi_text)
    return "\n".join(parts)


def _extract_json_array(text: str) -> list[dict[str, object]]:
    match = re.search(r"\[[\s\S]*\]", text)
    if not match:
        return []
    try:
        parsed = json.loads(match.group(0))
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def run_glossary_stage(
    ws: BookWorkspace, cfg: H2EConfig, force: bool = False
) -> BookGlossary:
    """Extract book-level spiritual glossary and save to editable `glossary.yaml`."""
    if ws.glossary_path.exists() and not force:
        glossary = BookGlossary.load(ws.glossary_path)
        ProjectState(ws.state_db_path).mark_stage_completed(
            "glossary",
            {"terms": len(glossary.entries), "resumed": True},
        )
        log(f"[glossary] reusing {ws.glossary_path.name} ({len(glossary.entries)} terms)")
        return glossary

    if not ws.reconstructed_book_path.exists():
        raise FileNotFoundError(
            f"Reconstructed book not found at {ws.reconstructed_book_path}. Run `h2e ocr` first."
        )

    state = ProjectState(ws.state_db_path)
    state.mark_stage_started("glossary")

    try:
        doc = BookDocument.model_validate_json(
            ws.reconstructed_book_path.read_text(encoding="utf-8")
        )
        full_text = _collect_book_text(doc)
        words = extract_devanagari_words(full_text)
        counts = Counter(words)

        entries_by_hi: dict[str, GlossaryEntry] = {}

        # 1. Match curated seed spiritual terms present in the book
        if cfg.glossary.seed_spiritual_terms:
            for term, meta in SEED_SPIRITUAL_TERMS.items():
                freq = counts.get(term, 0)
                if freq == 0 and term in full_text:
                    # Catch compound words like आत्मज्ञान or परमात्म-तत्त्व
                    freq = full_text.count(term)
                if freq >= 1:
                    entries_by_hi[term] = GlossaryEntry(
                        hindi=term,
                        iast=str(meta["iast"]) if cfg.glossary.include_iast else "",
                        english=str(meta["english"]),
                        keep_transliterated=bool(meta["keep_transliterated"]),
                        footnote_on_first_use=bool(meta["footnote_on_first_use"])
                        and cfg.glossary.include_first_occurrence_footnotes,
                        definition=str(meta["definition"]),
                        frequency=freq,
                        category=str(meta["category"]),
                    )

        # 2. Identify top recurring candidate terms not yet covered by seed dictionary
        candidates = [
            (w, c)
            for w, c in counts.most_common(120)
            if c >= cfg.glossary.min_term_frequency
            and len(w) >= 3
            and w not in _HINDI_STOPWORDS
            and w not in entries_by_hi
        ][:35]

        # 3. Single local Ollama call ($0) to filter & enrich book-specific spiritual terms
        llm = HybridLlmClient(cfg.translation, state)
        if candidates and llm.is_ollama_available():
            cand_list = ", ".join(f"{w} ({c})" for w, c in candidates)
            try:
                log(f"[glossary] asking the local model to classify {len(candidates)} recurring terms")
                with Heartbeat("[glossary] still waiting on the local model"):
                    resp = llm.chat_local(
                        system_prompt=_GLOSSARY_SYSTEM,
                        user_prompt=(
                            f"Book title (Hindi): {doc.metadata.title_hindi}\n"
                            f"Candidate recurring terms (with counts): {cand_list}\n"
                            "Return ONLY a JSON array for genuine spiritual/philosophical/proper terms."
                        ),
                        stage="glossary",
                        item_key="term_enrichment",
                        temperature=0.1,
                    )
                for item in _extract_json_array(resp.text):
                    hi = str(item.get("hindi", "")).strip()
                    eng = str(item.get("english", "")).strip()
                    if not hi or not eng or hi in entries_by_hi:
                        continue
                    entries_by_hi[hi] = GlossaryEntry(
                        hindi=hi,
                        iast=str(item.get("iast", "")).strip() if cfg.glossary.include_iast else "",
                        english=eng,
                        keep_transliterated=bool(item.get("keep_transliterated", False)),
                        footnote_on_first_use=False,
                        definition=str(item.get("definition", "")).strip(),
                        frequency=int(counts.get(hi, 1)),
                        category="spiritual",
                    )
            except Exception:
                pass
            finally:
                if cfg.runtime.unload_ollama_after_stage:
                    llm.unload_local()

        sorted_entries = sorted(
            entries_by_hi.values(), key=lambda e: (-e.frequency, e.hindi)
        )[: cfg.glossary.max_terms]

        glossary = BookGlossary(book_slug=ws.slug, entries=sorted_entries)
        glossary.save(ws.glossary_path)
        state.mark_stage_completed("glossary", {"terms": len(sorted_entries)})
        return glossary
    except Exception as exc:
        state.mark_stage_failed("glossary", str(exc))
        raise
