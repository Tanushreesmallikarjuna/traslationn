"""Tests for Step 5 (translation). Network backends are mocked."""
import pytest

from src import translate as tr
from src.translate import (TranslationError, backend_status, load_glossary,
                           translate)


def test_backend_status_is_honest():
    status = backend_status()
    assert set(status) == {"gemini", "google_web", "dictionary"}
    assert status["dictionary"].available is True
    assert status["google_web"].available is True
    for info in status.values():
        assert info.reason and info.quality


def test_dictionary_backend_translates_known_words():
    result = translate("ನೀರು ಮತ್ತು ಪುಸ್ತಕ", "kn", backend="dictionary")
    assert result.backend == "dictionary"
    assert "water" in result.text.lower()
    assert "and" in result.text.lower()
    assert "book" in result.text.lower()
    assert result.warnings == []


def test_dictionary_handles_inflected_words_and_newlines():
    result = translate("ಪುಸ್ತಕವನ್ನು ಮನೆಗೆ\nಗ್ರಾಮದಲ್ಲಿ", "kn", backend="dictionary")
    lines = result.text.splitlines()
    assert len(lines) == 2
    assert "book" in lines[0].lower()
    assert "to house" in lines[0].lower()
    assert "in village" in lines[1].lower()


def test_dictionary_handles_conversational_sentence():
    result = translate("ದಯವಿಟ್ಟು\nನನಗೆ ನೀರು\nಕೊಡಿ.", "kn", backend="dictionary")
    assert result.text == "Please give me water."


def test_dictionary_handles_weather_sentence():
    result = translate("ಇಂದು ಹವಾಮಾನ ತುಂಬಾ ಚೆನ್ನಾಗಿದೆ.", "kn", backend="dictionary")
    assert result.text == "Today weather is very fine."


def test_dictionary_knows_all_three_languages():
    assert "water" in translate("నీరు", "te", backend="dictionary").text.lower()
    assert "water" in translate("நீர்", "ta", backend="dictionary").text.lower()


def test_glossary_loads_all_languages():
    glossary = load_glossary()
    assert set(glossary) == {"kn", "te", "ta"}
    assert len(glossary["kn"]) >= 30


def test_empty_text_rejected():
    with pytest.raises(TranslationError, match="no text"):
        translate("   ", "kn")


def test_unsupported_language_rejected():
    with pytest.raises(TranslationError, match="Cannot translate"):
        translate("hello", "hi")


def test_unknown_backend_rejected():
    with pytest.raises(TranslationError, match="Unknown translation backend"):
        translate("ನೀರು", "kn", backend="magic")


def test_gemini_without_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(TranslationError, match="GEMINI_API_KEY"):
        translate("ನೀರು", "kn", backend="gemini")


def test_google_web_backend_is_called_correctly(monkeypatch):
    seen = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'[[["The water is cold.", "\\u0ca8\\u0cc0\\u0cb0\\u0cc1"]]]'

    def fake_urlopen(request, timeout=None):
        seen["url"] = request.full_url
        return FakeResponse()

    monkeypatch.setattr(tr.urllib.request, "urlopen", fake_urlopen)
    result = translate("ನೀರು", "kn", backend="google_web")
    assert result.text == "The water is cold."
    assert result.warnings == []
    assert "sl=kn" in seen["url"] and "tl=en" in seen["url"]


def test_long_text_is_split_into_chunks():
    text = " ".join(["ಇದು ಒಂದು ವಾಕ್ಯ."] * 300)
    chunks = tr._chunks(text)
    assert len(chunks) > 1
    assert all(len(c) <= tr.MAX_CHUNK_CHARS for c in chunks)
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_network_failure_is_friendly(monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("no internet")

    monkeypatch.setattr(tr.urllib.request, "urlopen", boom)
    with pytest.raises(TranslationError, match="Could not reach"):
        translate("ನೀರು", "kn", backend="google_web")


def test_auto_backend_switches_language_code(monkeypatch):
    """auto must pass the detected language through to the web backend."""
    seen = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'[[["It is water.", "\\u0ba8\\u0bc0\\u0bb0\\u0bcd"]]]'

    def fake_urlopen(request, timeout=None):
        seen["url"] = request.full_url
        return FakeResponse()

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(tr.urllib.request, "urlopen", fake_urlopen)
    result = translate("நீர்", "ta", backend="auto")
    assert "sl=ta" in seen["url"]
    assert result.backend == "google_web"
