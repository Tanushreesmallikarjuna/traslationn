"""Step 5 - Translation (Kannada / Telugu / Tamil -> English).

Three backends, each with a different trade-off:

  gemini     : cloud LLM. Best quality on manuscript-style sentences.
               Needs GEMINI_API_KEY. (Recommended for the demo.)
  google_web : the public Google Translate web endpoint, no API key.
               Great for a quick working prototype, but it is an UNOFFICIAL
               endpoint: it can rate-limit or change. Do not build a product on
               it - use a paid API for anything real.
  dictionary : fully offline fallback using data/glossary.csv. Word-by-word,
               so the English is rough. It exists so the pipeline still shows
               something when there is no internet, and it makes a good
               "baseline vs model" comparison in the report.

How you would report this: compare gemini vs google_web vs dictionary on the
same 20 sentences using BLEU and chrF (src/metrics.py).
"""
from __future__ import annotations

import csv
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from src import config
from src.metrics import normalize_text

GOOGLE_CODES = {"kn": "kn", "te": "te", "ta": "ta"}
GLOSSARY_PATH = config.PROJECT_ROOT / "data" / "glossary.csv"
MAX_CHUNK_CHARS = 1500


class TranslationError(Exception):
    """Raised with a user-friendly message when translation cannot run."""


@dataclass
class BackendInfo:
    name: str
    label: str
    available: bool
    reason: str
    quality: str


@dataclass
class TranslationResult:
    text: str
    backend: str
    source_lang: str
    warnings: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0


# ------------------------------------------------------------------ status
def backend_status() -> dict[str, BackendInfo]:
    key = bool(os.getenv("GEMINI_API_KEY"))
    try:
        import google.genai  # noqa: F401
        sdk = True
    except Exception:
        sdk = False
    if key and sdk:
        gemini_reason = "Ready."
    elif not key:
        gemini_reason = "Set GEMINI_API_KEY in .env (free key from Google AI Studio)."
    else:
        gemini_reason = "Install the SDK: pip install google-genai"

    return {
        "gemini": BackendInfo("gemini", "Gemini (cloud, best quality)", key and sdk,
                              gemini_reason, "High - handles manuscript style and context."),
        "google_web": BackendInfo(
            "google_web", "Google Translate web endpoint (no key)",
            True, "Needs internet. Unofficial endpoint: may rate-limit; production needs an API key.",
            "Good on modern sentences, weaker on archaic manuscript wording."),
        "dictionary": BackendInfo("dictionary", "Offline glossary (baseline)", True,
                                  "Works with no internet. Word-by-word, so output is rough.",
                                  "Low - use as a comparison baseline."),
    }


def available_backends() -> list[str]:
    return [name for name, info in backend_status().items() if info.available]


# ------------------------------------------------------------------ helpers
def _chunks(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split long text into pieces the HTTP endpoint accepts."""
    sentences = re.split(r"(?<=[.?!।])\s+", normalize_text(text))
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if not sentence:
            continue
        if len(current) + len(sentence) + 1 <= limit:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                chunks.append(current)
            while len(sentence) > limit:            # giant single sentence: hard split
                chunks.append(sentence[:limit])
                sentence = sentence[limit:]
            current = sentence
    if current:
        chunks.append(current)
    return chunks or [normalize_text(text)]


# ------------------------------------------------------------------ backends
def _translate_google_web(text: str, source_lang: str) -> str:
    lines = [line.strip() for line in text.splitlines()]
    translated_lines: list[str] = []
    for line in lines:
        if not line:
            translated_lines.append("")
            continue
        pieces = []
        for chunk in _chunks(line):
            query = urllib.parse.urlencode({"client": "gtx", "sl": GOOGLE_CODES[source_lang],
                                            "tl": "en", "dt": "t", "q": chunk})
            request = urllib.request.Request(
                f"https://translate.googleapis.com/translate_a/single?{query}",
                headers={"User-Agent": "Mozilla/5.0 (manuscript-translator-college-project)"},
            )
            try:
                with urllib.request.urlopen(request, timeout=20) as response:
                    data = json.loads(response.read().decode("utf-8"))
                pieces.append("".join(seg[0] for seg in data[0] if seg and seg[0]))
            except urllib.error.HTTPError as exc:
                raise TranslationError(
                    f"The free translation endpoint returned HTTP {exc.code}. "
                    "It may be rate-limiting you - wait a minute, or use Gemini.") from exc
            except Exception as exc:
                raise TranslationError(
                    "Could not reach the translation service. Check your internet connection, "
                    "or switch to the offline glossary backend.") from exc
        translated_lines.append(" ".join(p.strip() for p in pieces if p.strip()))
    return "\n".join(translated_lines).strip()


def _translate_gemini(text: str, source_lang: str) -> str:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise TranslationError("GEMINI_API_KEY is not set. Add it to your .env file.")
    try:
        from google import genai
        from google.genai import types
    except Exception as exc:
        raise TranslationError("Install the Google SDK: pip install google-genai") from exc
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    from src.language_id import LANGUAGE_NAMES
    name = LANGUAGE_NAMES.get(source_lang, source_lang)
    prompt = (
        f"Translate this {name} manuscript text into clear, natural, grammatically accurate English. "
        "Note that the text may come from OCR of a handwritten manuscript and could contain minor "
        "character-recognition errors, missing vowel signs, or split words; use context to recover "
        "the intended meaning where clear. Preserve the original line breaks. Do not add explanations, "
        "headings, or notes. If a word is completely unrecoverable, put [unclear].\n\nText:\n"
        + text.strip()
    )
    try:
        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=model, contents=prompt,
            config=types.GenerateContentConfig(temperature=0.1),
        )
        return (response.text or "").strip()
    except Exception as exc:
        raise TranslationError(f"Gemini translation failed: {exc}") from exc


@lru_cache(maxsize=1)
def load_glossary() -> dict[str, dict[str, str]]:
    """Read data/glossary.csv into {lang: {indic_word: english}}."""
    if not GLOSSARY_PATH.exists():
        raise TranslationError(f"Glossary file missing: {GLOSSARY_PATH}")
    table: dict[str, dict[str, str]] = {"kn": {}, "te": {}, "ta": {}}
    with open(GLOSSARY_PATH, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            english = (row.get("en") or "").strip()
            for code in table:
                word = (row.get(code) or "").strip()
                if english and word:
                    table[code][word.lower()] = english
    return table


_SUFFIX_RULES: dict[str, list[tuple[str, str]]] = {
    "kn": [
        ("ಗಳಲ್ಲಿ", "in"), ("ಗಳಿಗಾಗಿ", "for"), ("ಗಳಿಗೆ", "to"), ("ಗಳಿಂದ", "from"),
        ("ಗಳನ್ನು", ""), ("ಗಳು", ""), ("ಗಳ", "of"),
        ("ಯಲ್ಲಿ", "in"), ("ನಲ್ಲಿ", "in"), ("ದಲ್ಲಿ", "in"), ("ಲ್ಲಿ", "in"), ("ಅಲ್ಲಿ", "in"),
        ("ಯನ್ನು", ""), ("ವನ್ನು", ""), ("ನ್ನು", ""),
        ("ಯಿಂದ", "from"), ("ನಿಂದ", "from"), ("ದಿಂದ", "from"), ("ಇಂದ", "from"),
        ("ಯಿಗೆ", "to"), ("ನಿಗೆ", "to"), ("ಇಗೆ", "to"), ("ಕ್ಕೆ", "to"), ("ಗೆ", "to"),
        ("ಗಾಗಿ", "for"), ("ಯ", "of"), ("ದ", "of"), ("ನ", "of"),
        ("ುತ್ತೇನೆ", ""), ("ುತ್ತಾರೆ", ""), ("ುತ್ತದೆ", ""), ("ುತ್ತವೆ", ""),
        ("ಯಿರಿ", ""), ("ಇರಿ", ""), ("ಇತು", ""),
    ],
    "te": [
        ("లలో", "in"), ("లకు", "to"), ("లను", ""), ("లతో", "with"), ("లు", ""),
        ("లోపల", "in"), ("లో", "in"), ("నుండి", "from"), ("నుంచి", "from"),
        ("కు", "to"), ("కి", "to"), ("ను", ""), ("ని", ""),
        ("తో", "with"), ("కోసం", "for"), ("యొక్క", "of"),
        ("తున్నాను", ""), ("తున్నారు", ""), ("తుంది", ""), ("అండి", ""),
    ],
    "ta": [
        ("களில்", "in"), ("களுக்கு", "to"), ("களை", ""), ("களின்", "of"), ("கள்", ""),
        ("இல்", "in"), ("ல்", "in"), ("இலிருந்து", "from"), ("லிருந்து", "from"),
        ("உக்கு", "to"), ("க்கு", "to"), ("ஐ", ""), ("உடன்", "with"),
        ("ஆல்", "by"), ("இன்", "of"), ("உடைய", "of"), ("ஆக", ""),
        ("கிறேன்", ""), ("கிறார்", ""), ("கிறது", ""), ("ங்கள்", ""),
    ],
}
_STEM_RESTORE: dict[str, tuple[str, ...]] = {
    "kn": ("", "ು", "ಅ", "ೆ", "ಿ"),
    "te": ("", "ు", "ం", "ి", "ె"),
    "ta": ("", "்", "ம்", "ு", "ை"),
}


def _lookup_glossary_word(word: str, glossary: dict[str, str], source_lang: str) -> str | None:
    key = word.lower()
    if key in glossary:
        return glossary[key]

    rules = sorted(_SUFFIX_RULES.get(source_lang, []), key=lambda r: len(r[0]), reverse=True)
    restores = _STEM_RESTORE.get(source_lang, ("",))
    for suffix, prep in rules:
        if key.endswith(suffix) and len(key) > len(suffix) + 1:
            stem = key[:-len(suffix)]
            for ending in restores:
                candidate = stem + ending
                if candidate in glossary:
                    base = glossary[candidate]
                    return f"{prep} {base}".strip() if prep else base
    return None


_DATIVE_TO_OBJ = {
    "to me": "me",
    "to us": "us",
    "to you": "you",
    "to him": "him",
    "to her": "her",
    "to them": "them",
}
_CLAUSE_VERBS = {
    "give", "gave", "take", "bring", "read", "write", "wrote", "see", "saw",
    "tell", "said", "eat", "drink", "come", "go", "do", "did", "make",
    "want", "do not want", "know", "do not know", "is", "are", "was", "were",
}


def _postprocess_clause(clause: str) -> str:
    """Reorder simple SOV Dravidian word-by-word output into natural English SVO."""
    text = re.sub(r"\s+", " ", clause).strip()
    if not text:
        return ""

    # Collapse repeated "please" (e.g. "please ... please give" -> "please ... give")
    if text.lower().startswith("please "):
        rest = re.sub(r"\bplease\s+", "", text[7:], flags=re.IGNORECASE)
        text = "please " + rest

    # Collapse consecutive duplicate words (e.g. "please please")
    text = re.sub(r"\b(\w+)\s+\1\b", r"\1", text, flags=re.IGNORECASE)

    # Move copula before adverbs (e.g. "weather very is fine" -> "weather is very fine")
    text = re.sub(
        r"\b(very|also|always|still|really|quite)\s+(is|are|was|were)\b",
        r"\2 \1",
        text,
        flags=re.IGNORECASE,
    )

    # Check if clause ends with a known verb (or "please <verb>")
    lower = text.lower()
    matched_verb = None
    prefix = text
    for verb in sorted(_CLAUSE_VERBS, key=len, reverse=True):
        if lower == verb or lower.endswith(" " + verb):
            matched_verb = verb
            prefix = text[: len(text) - len(verb)].strip()
            break

    if matched_verb and prefix:
        # Pull out leading "please" if present
        lead_please = ""
        if prefix.lower().startswith("please "):
            lead_please = "please "
            prefix = prefix[7:].strip()

        # Convert leading dative ("to me water" + "give" -> "give me water")
        reordered = None
        for dative, obj_pron in _DATIVE_TO_OBJ.items():
            if prefix.lower() == dative:
                reordered = f"{lead_please}{matched_verb} {obj_pron}"
                break
            if prefix.lower().startswith(dative + " "):
                obj_rest = prefix[len(dative) + 1:].strip()
                reordered = f"{lead_please}{matched_verb} {obj_pron} {obj_rest}"
                break

        if reordered is None:
            # Handle Subject + Object + Verb (e.g. "I water drink" -> "I drink water")
            words = prefix.split()
            if len(words) >= 2 and words[0].lower() in {"i", "we", "you", "he", "she", "it", "they", "this", "that"}:
                subj = words[0]
                obj = " ".join(words[1:])
                reordered = f"{lead_please}{subj} {matched_verb} {obj}"
            elif matched_verb in {"give", "take", "read", "write", "see", "tell", "eat", "drink", "come", "go", "do", "make"}:
                reordered = f"{lead_please}{matched_verb} {prefix}"

        if reordered:
            text = reordered

    # Insert copula "is" for simple possessive name clauses without a verb ("my name Rama" -> "my name is Rama")
    text = re.sub(
        r"\b(my|your|his|her|their)\s+name\s+(?!is\b|was\b)(\S+)",
        r"\1 name is \2",
        text,
        flags=re.IGNORECASE,
    )

    return text


def _postprocess_dictionary_english(text: str) -> str:
    """Clean up word-by-word glossary output into readable English."""
    if not text.strip():
        return text

    # If the text has sentence-ending punctuation across multiple lines, reorder per sentence;
    # otherwise process line-by-line to preserve intentional line structure.
    has_sentence_punct = bool(re.search(r"[.?!।]", text))
    if has_sentence_punct and "\n" in text:
        working = re.sub(r"\s*\n+\s*", " ", text).strip()
        parts = re.split(r"([.?!।]+)", working)
        out: list[str] = []
        for idx in range(0, len(parts), 2):
            clause = parts[idx].strip()
            punct = parts[idx + 1] if idx + 1 < len(parts) else ""
            if clause:
                out.append(_postprocess_clause(clause) + punct)
        joined = " ".join(out)
    else:
        lines = []
        for line in text.splitlines():
            m = re.match(r"^(.*?)([.?!।]*)$", line.strip())
            clause = m.group(1) if m else line
            punct = m.group(2) if m else ""
            cleaned = _postprocess_clause(clause)
            lines.append((cleaned + punct).strip() if cleaned else "")
        joined = "\n".join(lines)

    # Capitalize sentence starts and standalone 'I'
    joined = re.sub(r"\bi\b", "I", joined)
    joined = re.sub(r"(^|[.?!\n]\s*)([a-z])", lambda m: m.group(1) + m.group(2).upper(), joined)
    return joined.strip()


def _translate_dictionary(text: str, source_lang: str) -> str:
    """Offline word-by-word baseline with phrase, suffix/stem, and English postprocessing."""
    glossary = load_glossary()[source_lang]
    translated_lines: list[str] = []
    for raw_line in text.splitlines():
        line = normalize_text(raw_line)
        if not line:
            translated_lines.append("")
            continue
        tokens = re.findall(r"[\w\u0B80-\u0CFF]+|[.,!?;:|।]+", line)
        out: list[str] = []
        i = 0
        while i < len(tokens):
            token = tokens[i]
            if re.fullmatch(r"[.,!?;:|।]+", token):
                if out:
                    out[-1] = out[-1] + token
                else:
                    out.append(token)
                i += 1
                continue
            # Try 2-word phrase match first (e.g. "చేతిరాత ప్రతి" -> "manuscript")
            if i + 1 < len(tokens) and not re.fullmatch(r"[.,!?;:|।]+", tokens[i + 1]):
                bigram = f"{token.lower()} {tokens[i + 1].lower()}"
                if bigram in glossary:
                    out.append(glossary[bigram])
                    i += 2
                    continue
            english = _lookup_glossary_word(token, glossary, source_lang)
            out.append(english if english else token)
            i += 1
        translated_lines.append(" ".join(out))
    raw_english = "\n".join(translated_lines).strip()
    return _postprocess_dictionary_english(raw_english)


_BACKENDS = {
    "gemini": _translate_gemini,
    "google_web": _translate_google_web,
    "dictionary": _translate_dictionary,
}


def translate(text: str, source_lang: str, backend: str = "auto") -> TranslationResult:
    """Translate manuscript text into English with the chosen backend."""
    if source_lang not in GOOGLE_CODES:
        raise TranslationError(
            f"Cannot translate from '{source_lang}'. Detected language must be kn, te or ta."
        )
    if not normalize_text(text):
        raise TranslationError("There is no text to translate.")
    text = text.strip()

    status = backend_status()
    if backend == "auto":
        order = ["gemini", "google_web", "dictionary"]
        usable = [b for b in order if status[b].available]
        if not usable:
            raise TranslationError("No translation backend is available.")
        backend = usable[0]
    if backend not in _BACKENDS:
        raise TranslationError(f"Unknown translation backend '{backend}'.")
    if not status[backend].available:
        raise TranslationError(f"{status[backend].label} is unavailable. {status[backend].reason}")

    warnings: list[str] = []
    if len(text) > 4000:
        warnings.append("Long text: translation may be truncated or slow.")

    started = time.time()
    try:
        translated = _BACKENDS[backend](text, source_lang)
    except TranslationError:
        raise
    except Exception as exc:
        raise TranslationError(f"Translation failed unexpectedly: {exc}") from exc

    return TranslationResult(text=translated.strip(), backend=backend,
                             source_lang=source_lang, warnings=warnings,
                             elapsed_s=time.time() - started)
