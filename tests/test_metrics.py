"""Tests for the evaluation metrics (used in the report tables)."""
import pytest

from src.metrics import (char_error_rate, chrf, corpus_bleu, edit_distance,
                         normalize_text, sentence_bleu, word_error_rate)


def test_edit_distance_basics():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("abc", "abc") == 0
    assert edit_distance("", "abc") == 3


def test_normalize_collapses_whitespace_and_zero_width():
    # invisible zero-width joiners are removed, runs of whitespace become one space
    assert normalize_text("  hello\u200d world\n\n again ") == "hello world again"
    assert normalize_text(None) == ""


def test_cer_perfect_and_imperfect():
    assert char_error_rate("ಇದು ಒಂದು ಪುಸ್ತಕ", "ಇದು ಒಂದು ಪುಸ್ತಕ") == 0.0
    reference = "ಇದು ಒಂದು ಪುಸ್ತಕ"          # 13 characters excluding spaces
    got = char_error_rate(reference, "ಇದು ಒಂದು ಪುಸ್ತಕ")
    assert got == 0.0
    one_wrong = char_error_rate("ಇದು ಒಂದು ಪುಸ್ತಕ", "ಇದು ಒಂದು ಹುಸ್ತಕ")
    assert one_wrong == pytest.approx(1 / 13, abs=1e-9)
    assert char_error_rate("abc", "") == 1.0


def test_wer_counts_words():
    assert word_error_rate("the quick brown fox", "the quick brown fox") == 0.0
    assert word_error_rate("the quick brown fox", "the quick fox") == 0.25


def test_bleu_and_chrf_ranges():
    reference = "the old manuscript was written on palm leaves"
    assert sentence_bleu(reference, reference) == pytest.approx(100.0, abs=1e-6)
    assert chrf(reference, reference) == pytest.approx(100.0, abs=1e-6)
    partial = sentence_bleu(reference, "the manuscript was written on leaves")
    assert 0 < partial < 100
    assert 0 < chrf(reference, "the manuscript was written on leaves") < 100
    assert sentence_bleu(reference, "") == 0.0
    assert chrf("", "anything") == 0.0


def test_corpus_helpers():
    refs = ["a b c", "d e f"]
    assert corpus_bleu(refs, refs) == pytest.approx(100.0, abs=1e-6)
    assert corpus_bleu([], []) == 0.0
