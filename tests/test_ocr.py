"""Tests for Step 3 (OCR).

The real engines are optional (Tesseract binary, EasyOCR, Gemini key), so these
tests check the parts that must always work: engine detection, text cleanup,
and the error messages when an engine is missing. Tesseract itself is mocked.
"""
import sys
import types

import numpy as np
import pytest

from src import ocr
from src.ocr import (OcrError, clean_ocr_text, engine_status, indic_letter_ratio,
                     run_ocr, script_counts)


def fake_image() -> np.ndarray:
    return np.full((100, 300), 255, np.uint8)


# ------------------------------------------------------------------- status
def test_engine_status_never_crashes_and_has_all_engines():
    status = engine_status()
    assert set(status) == {"tesseract", "easyocr", "gemini", "manual"}
    assert status["manual"].available is True
    for info in status.values():
        assert info.reason                      # always explain something


def test_unavailable_engines_give_a_helpful_message():
    status = engine_status()
    for name in ("tesseract", "easyocr", "gemini"):
        if not status[name].available:
            with pytest.raises(OcrError) as err:
                run_ocr(fake_image(), engine=name)
            assert status[name].reason.split(".")[0][:20] in str(err.value)


def test_unknown_engine_rejected():
    with pytest.raises(OcrError, match="Unknown OCR engine"):
        run_ocr(fake_image(), engine="magic")


# ---------------------------------------------------------------- text tools
def test_script_counts():
    kn_text, ta_text, te_text = "ನಮಸ್ಕಾರ", "வணக்கம்", "నమస్కారం"
    counts = script_counts(f"{kn_text} {ta_text} {te_text} hello")
    assert counts["kn"] == len(kn_text)
    assert counts["ta"] == len(ta_text)
    assert counts["te"] == len(te_text)
    assert sum(counts.values()) == len(kn_text + ta_text + te_text)


def test_indic_letter_ratio():
    assert indic_letter_ratio("ಇದು ಪುಸ್ತಕ") > 0.9
    assert indic_letter_ratio("hello world") == 0.0
    assert indic_letter_ratio("") == 0.0


def test_clean_ocr_text_keeps_real_text_and_drops_junk():
    raw = "  ಇದು ಒಂದು ಹಸ್ತಪ್ರತಿ  \r\n### @@@ ~~~\n\n\nನಮಸ್ಕಾರ\n"
    cleaned = clean_ocr_text(raw)
    assert "ಇದು ಒಂದು ಹಸ್ತಪ್ರತಿ" in cleaned
    assert "ನಮಸ್ಕಾರ" in cleaned
    assert "###" not in cleaned
    assert "\r" not in cleaned


def test_clean_ocr_text_handles_empty():
    assert clean_ocr_text("") == ""
    assert clean_ocr_text(None) == ""


def test_clean_ocr_text_preserves_punctuation_and_numbers():
    raw = "ಶ್ಲೋಕ ೧೨: ಧರ್ಮ ಕ್ಷೇತ್ರೇ ಕುರುಕ್ಷೇತ್ರೇ |"
    cleaned = clean_ocr_text(raw)
    assert "೧೨" in cleaned and "|" in cleaned


# ------------------------------------------------------------- mocked engine
def test_run_ocr_with_mocked_tesseract(monkeypatch):
    calls = {}

    def fake_image_to_data(image, lang=None, config=None, output_type=None):
        calls["lang"] = lang
        return {"conf": ["90", "80", "-1", "70"]}

    def fake_image_to_string(image, lang=None, config=None):
        return "ಇದು ಒಂದು ಹಸ್ತಪ್ರತಿ\n###"

    module = types.ModuleType("pytesseract")
    module.Output = types.SimpleNamespace(DICT="dict")
    module.image_to_data = fake_image_to_data
    module.image_to_string = fake_image_to_string
    module.get_languages = lambda config="": ["kan", "tel", "tam"]
    monkeypatch.setitem(sys.modules, "pytesseract", module)
    monkeypatch.setattr(ocr.shutil, "which", lambda name: "/usr/bin/tesseract")

    result = run_ocr(fake_image(), engine="tesseract", language_hint="kn")
    assert result.engine == "tesseract"
    assert result.text == "ಇದು ಒಂದು ಹಸ್ತಪ್ರತಿ"
    assert calls["lang"] == "kan"
    assert result.confidence == pytest.approx(0.8)
    assert result.elapsed_s >= 0
    assert result.raw_text.startswith("ಇದು")


def test_run_ocr_warns_on_empty_result(monkeypatch):
    module = types.ModuleType("pytesseract")
    module.Output = types.SimpleNamespace(DICT="dict")
    module.image_to_data = lambda *a, **k: {"conf": []}
    module.image_to_string = lambda *a, **k: "   "
    module.get_languages = lambda config="": ["kan", "tel", "tam"]
    monkeypatch.setitem(sys.modules, "pytesseract", module)
    monkeypatch.setattr(ocr.shutil, "which", lambda name: "/usr/bin/tesseract")

    result = run_ocr(fake_image(), engine="tesseract")
    assert result.text == ""
    assert any("no text" in w.lower() for w in result.warnings)


def test_run_ocr_auto_lang_picks_best_script_without_mashing(monkeypatch):
    seen_langs = []

    def fake_image_to_data(image, lang=None, config=None, output_type=None):
        seen_langs.append(lang)
        return {"conf": ["85"] if lang == "kan" else ["20"]}

    def fake_image_to_string(image, lang=None, config=None):
        return "ಇದು ಒಂದು ಹಸ್ತಪ್ರತಿ" if lang == "kan" else "###"

    module = types.ModuleType("pytesseract")
    module.Output = types.SimpleNamespace(DICT="dict")
    module.image_to_data = fake_image_to_data
    module.image_to_string = fake_image_to_string
    module.get_languages = lambda config="": ["kan", "tel", "tam"]
    monkeypatch.setitem(sys.modules, "pytesseract", module)
    monkeypatch.setattr(ocr.shutil, "which", lambda name: "/usr/bin/tesseract")

    result = run_ocr(fake_image(), engine="tesseract", language_hint=None)
    assert all("+" not in l for l in seen_langs)
    assert result.text == "ಇದು ಒಂದು ಹಸ್ತಪ್ರತಿ"
