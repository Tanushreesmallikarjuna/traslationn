"""Step 3 - OCR (image -> text).

Handwritten Indic OCR is the hardest step of the project. Rather than betting on
one engine, this module wraps several and lets you COMPARE them (that comparison
is a big part of the report):

  tesseract : offline, free, strong on printed text, weak on handwriting.
  easyocr   : offline, deep-learning based, better on photos, still trained
              mostly on printed text.
  gemini    : cloud vision model, by far the best on handwriting, needs an API key.

Only the engines that are actually installed/runnable are offered, each with a
clear reason when unavailable. Run `python -m src.ocr --check` to see the status.
"""
from __future__ import annotations

import os
import re
import shutil
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageOps

from src import config  # noqa: F401  (loads .env)

# ISO codes used across the project -> Tesseract / EasyOCR codes
TESSERACT_CODES = {"kn": "kan", "te": "tel", "ta": "tam"}
OCR_LANGUAGES = tuple(TESSERACT_CODES)

# Letters of the three scripts (used to clean garbage and to sanity-check output)
SCRIPT_RANGES = {
    "kn": ("\u0C80", "\u0CFF"),
    "te": ("\u0C00", "\u0C7F"),
    "ta": ("\u0B80", "\u0BFF"),
}
_INDIC = re.compile(r"[\u0B80-\u0BFF\u0C00-\u0C7F\u0C80-\u0CFF]")
_DANDA = re.compile(r"[\u0964\u0965]")


class OcrError(Exception):
    """Raised with a user-friendly message when OCR cannot run."""


@dataclass
class EngineInfo:
    name: str
    label: str
    available: bool
    reason: str                     # why it is unavailable / what it needs
    best_for: str


@dataclass
class OcrResult:
    text: str
    engine: str
    image_variant: str              # "clean_gray" or "binary"
    confidence: float | None = None
    warnings: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    raw_text: str = ""


def _find_tesseract_binary() -> str | None:
    """Locate the tesseract executable on PATH or in standard Windows folders."""
    env_cmd = os.getenv("TESSERACT_CMD")
    if env_cmd and os.path.isfile(env_cmd):
        return env_cmd
    found = shutil.which("tesseract")
    if found:
        return found
    candidates = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.join(os.getenv("LOCALAPPDATA", ""), "Programs", "Tesseract-OCR", "tesseract.exe"),
        os.path.join(os.getenv("LOCALAPPDATA", ""), "Tesseract-OCR", "tesseract.exe"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return path
    return None


# --------------------------------------------------------------- availability
def engine_status() -> dict[str, EngineInfo]:
    """Check every engine and explain what is missing. Never raises."""
    status: dict[str, EngineInfo] = {}

    tess_bin = _find_tesseract_binary()
    has_binary = tess_bin is not None
    try:
        import pytesseract
        if tess_bin and tess_bin != "tesseract" and hasattr(pytesseract, "pytesseract"):
            pytesseract.pytesseract.tesseract_cmd = tess_bin
        has_lib = True
    except Exception:
        has_lib = False
    installed_langs: list[str] = []
    if has_binary and has_lib:
        try:
            import pytesseract
            installed_langs = pytesseract.get_languages(config="")
        except Exception:
            installed_langs = []
    missing_langs = [c for c in TESSERACT_CODES.values() if installed_langs and c not in installed_langs]
    if has_binary and has_lib and not missing_langs:
        reason = "Ready."
    elif not has_binary:
        reason = ("The `tesseract` program is not installed. Install it, then the language "
                  "packs: `sudo apt-get install tesseract-ocr tesseract-ocr-kan tesseract-ocr-tel "
                  "tesseract-ocr-tam` (macOS: `brew install tesseract tesseract-lang`).")
    elif not has_lib:
        reason = "Install the Python wrapper: `pip install pytesseract`."
    else:
        reason = f"Missing Tesseract language data: {', '.join(missing_langs)}."
    status["tesseract"] = EngineInfo(
        "tesseract", "Tesseract (offline)", has_binary and has_lib and not missing_langs,
        reason, "Clean printed text; use it as the baseline to compare against.",
    )

    try:
        import easyocr  # noqa: F401
        easy_ok, easy_reason = True, "Ready (first run downloads model weights, ~100 MB)."
    except Exception:
        easy_ok = False
        easy_reason = "Install with: `pip install easyocr` (large download, needs PyTorch)."
    status["easyocr"] = EngineInfo(
        "easyocr", "EasyOCR (offline, deep learning)", easy_ok, easy_reason,
        "Photos of printed text; struggles with handwriting.",
    )

    gemini_ok = bool(os.getenv("GEMINI_API_KEY"))
    try:
        import google.genai  # noqa: F401
        gemini_lib = True
    except Exception:
        gemini_lib = False
    if not gemini_ok:
        gemini_reason = "Set GEMINI_API_KEY in the .env file (free key from Google AI Studio)."
    elif not gemini_lib:
        gemini_reason = "Install the SDK: `pip install google-genai`."
    else:
        gemini_reason = "Ready."
    status["gemini"] = EngineInfo(
        "gemini", "Vision OCR (cloud, best on handwriting)", gemini_ok and gemini_lib,
        gemini_reason, "Handwritten manuscripts - the strongest option here.",
    )

    status["manual"] = EngineInfo(
        "manual", "Manual / pasted text", True,
        "Type or paste text by hand. Useful to test Steps 4-5 without an OCR engine.",
        "Development, testing, correcting OCR output.",
    )
    return status


def available_engine_names() -> list[str]:
    return [name for name, info in engine_status().items() if info.available and name != "manual"]


# ------------------------------------------------------------------ text tools
def script_counts(text: str) -> dict[str, int]:
    """Count letters from each of the three scripts."""
    counts = {code: 0 for code in SCRIPT_RANGES}
    for ch in text or "":
        for code, (lo, hi) in SCRIPT_RANGES.items():
            if lo <= ch <= hi:
                counts[code] += 1
                break
    return counts


def indic_letter_ratio(text: str) -> float:
    """Share of characters that are Kannada/Telugu/Tamil letters (0..1)."""
    letters = [c for c in (text or "") if not c.isspace()]
    if not letters:
        return 0.0
    return len(_INDIC.findall(text or "")) / len(letters)


def clean_ocr_text(raw: str) -> str:
    """Tidy raw engine output WITHOUT deleting real text.

    - normalise newlines and spaces
    - drop control characters and repeated punctuation noise
    - drop lines that contain no Indic letters and are mostly symbols
      (engines often output junk like "### @@@ ~~~" for smudges)
    """
    if not raw:
        return ""
    text = raw.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    cleaned_lines: list[str] = []
    for line in text.split("\n"):
        line = re.sub(r"[ \t]+", " ", line).strip()
        if not line:
            cleaned_lines.append("")
            continue
        has_indic = bool(_INDIC.search(line))
        symbol_ratio = sum(not (c.isalnum() or c.isspace()) for c in line) / len(line)
        if not has_indic and symbol_ratio > 0.5 and len(line) < 40:
            continue                       # junk line, not real content
        cleaned_lines.append(line)
    # Drop stray isolated tilde/caret/underscore/backslash noise inside Indic lines (keep | danda)
    cleaned_lines = [
        re.sub(r"(?<!\S)[~^_`\\]+(?!\S)", "", ln).strip() if _INDIC.search(ln) else ln
        for ln in cleaned_lines
    ]
    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined).strip()
    return joined


def _to_pil(image: Image.Image | np.ndarray) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    arr = np.asarray(image)
    if arr.ndim == 2:
        return Image.fromarray(arr).convert("RGB")
    return Image.fromarray(arr).convert("RGB")


def _prepare_for_tesseract(image: Image.Image | np.ndarray) -> Image.Image:
    """Add a white margin and 300 DPI metadata so Tesseract segments lines cleanly."""
    pil = _to_pil(image)
    padded = ImageOps.expand(pil, border=24, fill=(255, 255, 255))
    padded.info["dpi"] = (300, 300)
    return padded


def _run_tesseract_once(pytesseract, pil: Image.Image, tess_lang: str, psm: int) -> tuple[str, float | None]:
    config_str = f"--oem 3 --psm {psm}"
    data = pytesseract.image_to_data(
        pil, lang=tess_lang, config=config_str, output_type=pytesseract.Output.DICT
    )
    text = pytesseract.image_to_string(pil, lang=tess_lang, config=config_str)
    confs = [float(c) for c in data.get("conf", []) if str(c) not in ("-1", "")]
    confidence = (sum(confs) / len(confs) / 100.0) if confs else None
    return text, confidence


def _score_tesseract_candidate(text: str, confidence: float | None) -> float:
    indic_chars = len(_INDIC.findall(text or ""))
    conf = confidence if confidence is not None else 0.3
    return indic_chars * (0.5 + conf) + (len(text.strip()) * 0.05)


# ------------------------------------------------------------------- the engines
def run_tesseract(image, lang: str | None = None) -> tuple[str, float | None, list[str]]:
    """Offline Tesseract OCR. `lang` is 'kn', 'te', 'ta' or None (try all)."""
    try:
        import pytesseract
    except Exception as exc:
        raise OcrError("Tesseract wrapper not installed (pip install pytesseract).") from exc
    tess_bin = _find_tesseract_binary()
    if tess_bin is None:
        raise OcrError("The tesseract program is not installed on this computer.")
    if tess_bin != "tesseract" and hasattr(pytesseract, "pytesseract"):
        pytesseract.pytesseract.tesseract_cmd = tess_bin

    codes = [TESSERACT_CODES[lang]] if lang in TESSERACT_CODES else list(TESSERACT_CODES.values())
    try:
        installed = pytesseract.get_languages(config="")
    except Exception:
        installed = []
    usable = [c for c in codes if not installed or c in installed]
    warnings: list[str] = []
    if not usable:
        raise OcrError(f"Tesseract language data is missing: need {', '.join(codes)}.")
    if len(usable) < len(codes):
        warnings.append(f"Only these Tesseract languages are installed: {', '.join(usable)}.")

    pil = _prepare_for_tesseract(image)
    best_text, best_conf = "", None
    best_score = -1.0

    # Test each script separately rather than mashing kan+tel+tam together.
    # For a single script, try psm 6 first and fall back to psm 3 if confidence is low.
    try:
        for tess_lang in usable:
            text, conf = _run_tesseract_once(pytesseract, pil, tess_lang, psm=6)
            score = _score_tesseract_candidate(text, conf)
            if score > best_score:
                best_text, best_conf, best_score = text, conf, score
            if len(usable) == 1 and (not text.strip() or (conf is not None and conf < 0.55)):
                for alt_psm in (3, 4):
                    alt_text, alt_conf = _run_tesseract_once(pytesseract, pil, tess_lang, psm=alt_psm)
                    alt_score = _score_tesseract_candidate(alt_text, alt_conf)
                    if alt_score > best_score:
                        best_text, best_conf, best_score = alt_text, alt_conf, alt_score
    except Exception as exc:
        raise OcrError(f"Tesseract failed: {exc}") from exc

    return best_text, best_conf, warnings


def run_easyocr(image, lang: str | None = None) -> tuple[str, float | None, list[str]]:
    """Offline EasyOCR. Slow first run (downloads models)."""
    try:
        import easyocr
    except Exception as exc:
        raise OcrError("EasyOCR is not installed (pip install easyocr).") from exc
    codes = [lang] if lang in TESSERACT_CODES else list(TESSERACT_CODES)
    try:
        reader = easyocr.Reader(codes, gpu=False, verbose=False)
        lines = reader.readtext(np.asarray(_to_pil(image)))
    except Exception as exc:
        raise OcrError(f"EasyOCR failed: {exc}") from exc
    text = "\n".join(item[1] for item in lines)
    confs = [float(item[2]) for item in lines if len(item) > 2]
    return text, (sum(confs) / len(confs) if confs else None), []


def run_gemini(image, lang: str | None = None, model: str | None = None) -> tuple[str, float | None, list[str]]:
    """Cloud OCR with Gemini. Best handwriting accuracy; needs GEMINI_API_KEY."""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise OcrError("GEMINI_API_KEY is not set. Add it to your .env file.")
    try:
        from google import genai
        from google.genai import types
    except Exception as exc:
        raise OcrError("Install the Google SDK: pip install google-genai") from exc
    model = model or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    language_line = (f"The manuscript is in {lang}." if lang else
                     "It is written in Kannada, Telugu or Tamil.")
    prompt = (
        "You are an expert OCR engine for handwritten and printed historical Indian manuscripts. "
        f"{language_line} Carefully transcribe ALL visible text, paying close attention to "
        "conjunct consonants (ottaksharas/vatthu), vowel signs (matras), and anusvara/visarga. "
        "Preserve exact line breaks. Do not translate, do not explain, do not add markdown, "
        "and do not invent punctuation that is not in the image. If a character is unreadable, "
        "write [?]. Return only the transcription."
    )
    pil = _to_pil(image)
    try:
        client = genai.Client(api_key=key)
        response = client.models.generate_content(
            model=model,
            contents=[prompt, pil],
            config=types.GenerateContentConfig(temperature=0.0),
        )
        text = response.text or ""
    except Exception as exc:
        raise OcrError(f"Gemini OCR failed: {exc}") from exc
    text = re.sub(r"^```[a-zA-Z]*\n?|```$", "", text.strip()).strip()
    return text, None, []


_RUNNERS = {"tesseract": run_tesseract, "easyocr": run_easyocr, "gemini": run_gemini}


def run_ocr(image, engine: str = "auto", language_hint: str | None = None,
            image_variant: str = "clean_gray") -> OcrResult:
    """Run one engine (or the first available) on an image and return clean text."""
    status = engine_status()
    if engine == "auto":
        order = ["tesseract", "easyocr", "gemini"]
        usable = [e for e in order if status[e].available]
        if not usable:
            raise OcrError(
                "No OCR engine is available yet. Install Tesseract (offline, free) or set "
                "GEMINI_API_KEY. You can still paste text manually to test Steps 4-5."
            )
        engine = usable[0]
    if engine not in _RUNNERS:
        raise OcrError(f"Unknown OCR engine '{engine}'.")
    if not status[engine].available:
        raise OcrError(f"{status[engine].label} is not available. {status[engine].reason}")

    started = time.time()
    raw, confidence, warnings = _RUNNERS[engine](image, language_hint)
    text = clean_ocr_text(raw)
    if not text:
        warnings.append("The engine returned no text. The image may be too faint or not text.")
    elif indic_letter_ratio(text) < 0.2:
        warnings.append(
            "Very little Indic script was found in the output. Try the other image variant "
            "(binary vs clean grayscale), a better photo, or a stronger OCR engine."
        )
    return OcrResult(text=text, engine=engine, image_variant=image_variant,
                     confidence=confidence, warnings=warnings,
                     elapsed_s=time.time() - started, raw_text=raw)


if __name__ == "__main__":   # `python -m src.ocr` -> print the engine status table
    for name, info in engine_status().items():
        mark = "OK  " if info.available else "MISS"
        print(f"[{mark}] {name:10s} {info.label}\n         best for: {info.best_for}\n         {info.reason}")
