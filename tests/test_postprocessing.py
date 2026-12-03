"""Tests for Step 5.5 (English translation postprocessing)."""
from src.postprocessing import PostprocessOptions, postprocess_english


def test_postprocess_cleans_whitespace_punctuation_and_caps():
    raw = "  hello ,world!  i am   here .\nsecond line  is [?] .  "
    res = postprocess_english(raw)
    assert res.text == "Hello, world! I am here.\nSecond line is [unclear]."
    assert "Normalized whitespace" in res.changes_applied
    assert "Fixed punctuation spacing" in res.changes_applied
    assert "Fixed sentence capitalization" in res.changes_applied
    assert "Standardized [unclear] markers" in res.changes_applied


def test_postprocess_merges_broken_lines_when_enabled():
    raw = "This is a\nbroken sentence.\n\nNext paragraph\nhere."
    res = postprocess_english(raw, PostprocessOptions(merge_broken_lines=True))
    assert res.text == "This is a broken sentence.\n\nNext paragraph here."


def test_postprocess_handles_empty_text():
    res = postprocess_english("")
    assert res.text == ""
    assert res.changes_applied == []
