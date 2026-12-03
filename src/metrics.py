"""Evaluation metrics for the project report.

No heavy dependencies: CER, WER, BLEU and chrF are implemented here in plain
Python so you can explain every line in your viva.

Rules of thumb:
  CER / WER : LOWER is better (0.0 = perfect)
  BLEU/chrF : HIGHER is better (100 = perfect, scores are percentages)
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

_WHITESPACE = re.compile(r"\s+")
_CONTROL = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")


def normalize_text(text: str) -> str:
    """Unicode-normalise and squash whitespace so formatting does not affect scores."""
    text = unicodedata.normalize("NFC", text or "")
    text = _CONTROL.sub("", text)
    return _WHITESPACE.sub(" ", text).strip()


def edit_distance(a, b) -> int:
    """Levenshtein distance: fewest insert/delete/replace steps to turn a into b."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, start=1):
        current = [i]
        for j, item_b in enumerate(b, start=1):
            insert = current[j - 1] + 1
            delete = previous[j] + 1
            replace = previous[j - 1] + (item_a != item_b)
            current.append(min(insert, delete, replace))
        previous = current
    return previous[-1]


def char_error_rate(reference: str, hypothesis: str) -> float:
    """CER = edit distance / length of the reference. 0.0 perfect, can exceed 1.0."""
    ref = _WHITESPACE.sub("", normalize_text(reference))
    hyp = _WHITESPACE.sub("", normalize_text(hypothesis))
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """WER = word-level edit distance / reference word count.

    Warning: Kannada/Telugu/Tamil do not always separate words with spaces, so
    CER is the more trustworthy number for Indic handwriting. Report both.
    """
    ref = normalize_text(reference).split()
    hyp = normalize_text(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


# ------------------------------------------------------------------------- BLEU
def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def sentence_bleu(reference: str, hypothesis: str, max_n: int = 4) -> float:
    """BLEU-4 (0-100) with add-one smoothing so short sentences do not score 0.

    BLEU rewards matching word sequences (precision) and penalises outputs that
    are too short (brevity penalty). Use sacrebleu for publication numbers.
    """
    ref = normalize_text(reference).split()
    hyp = normalize_text(hypothesis).split()
    if not ref or not hyp:
        return 0.0
    precisions = []
    for n in range(1, max_n + 1):
        ref_counts, hyp_counts = _ngrams(ref, n), _ngrams(hyp, n)
        matches = sum(min(c, ref_counts[gram]) for gram, c in hyp_counts.items())
        precisions.append((matches + 1) / (max(sum(hyp_counts.values()), 0) + 1))
    log_sum = sum(math.log(p) for p in precisions) / max_n
    brevity = min(1.0, math.exp(1 - len(ref) / len(hyp)))
    return 100.0 * brevity * math.exp(log_sum)


def corpus_bleu(references: list[str], hypotheses: list[str]) -> float:
    """Average sentence BLEU. Simple and explainable; sacrebleu does true corpus BLEU."""
    if not references:
        return 0.0
    return sum(sentence_bleu(r, h) for r, h in zip(references, hypotheses)) / len(references)


# ------------------------------------------------------------------------- chrF
def chrf(reference: str, hypothesis: str, max_n: int = 6, beta: float = 2.0) -> float:
    """chrF (0-100): character n-gram F-score. Works well for Indic languages.

    It compares characters instead of words, so a partially correct word still
    earns partial credit. That makes it more forgiving than BLEU.
    """
    ref = normalize_text(reference).replace(" ", "")
    hyp = normalize_text(hypothesis).replace(" ", "")
    if not ref or not hyp:
        return 0.0
    scores = []
    for n in range(1, max_n + 1):
        ref_grams, hyp_grams = _ngrams(list(ref), n), _ngrams(list(hyp), n)
        overlap = sum((ref_grams & hyp_grams).values())
        if overlap == 0:
            scores.append(0.0)
            continue
        precision = overlap / sum(hyp_grams.values())
        recall = overlap / sum(ref_grams.values())
        beta2 = beta ** 2
        scores.append((1 + beta2) * precision * recall / (beta2 * precision + recall))
    return 100.0 * sum(scores) / len(scores)


def corpus_chrf(references: list[str], hypotheses: list[str]) -> float:
    if not references:
        return 0.0
    return sum(chrf(r, h) for r, h in zip(references, hypotheses)) / len(references)


def score_all(reference: str, hypothesis: str) -> dict[str, float]:
    """One call for all metrics - handy for report tables."""
    return {
        "CER": round(char_error_rate(reference, hypothesis), 4),
        "WER": round(word_error_rate(reference, hypothesis), 4),
        "BLEU": round(sentence_bleu(reference, hypothesis), 2),
        "chrF": round(chrf(reference, hypothesis), 2),
    }
