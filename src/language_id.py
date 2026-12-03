"""Step 4 - Language identification (Kannada / Telugu / Tamil).

Two methods, so they can be compared in the report:

1. SCRIPT BASELINE (rule-based): count letters in each Unicode block and pick
   the biggest. Kannada  U+0C80-U+0CFF, Telugu U+0C00-U+0C7F, Tamil U+0B80-U+0BFF.
   Very fast and ~100% accurate on clean text, but it says nothing useful when
   scripts are mixed and it cannot tell you "this is not one of my languages"
   in a graded way.

2. TRAINED MODEL (this is your own ML part): character n-gram TF-IDF features
   + Multinomial Naive Bayes from scikit-learn. It is trained on
   data/langid_corpus/{kn,te,ta}.txt (one sentence per line). Swap in a bigger
   public corpus (Wikipedia dumps, IndicCorp, FLORES) by adding lines there or by
   calling save_model() after training with scripts/train_language_id.py.

The predictor is hybrid: the script check acts as a gate (rejects English or
garbage), then the trained model decides and gives probabilities.
"""
from __future__ import annotations

import functools
import pickle
from dataclasses import dataclass, field
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.metrics import normalize_text

LANGUAGE_NAMES = {"kn": "Kannada", "te": "Telugu", "ta": "Tamil"}
SCRIPT_RANGES = {
    "kn": ("\u0C80", "\u0CFF"),
    "te": ("\u0C00", "\u0C7F"),
    "ta": ("\u0B80", "\u0BFF"),
}
CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "langid_corpus"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "language_id.pkl"
UNKNOWN = "unknown"


class LanguageIdError(Exception):
    """Raised when the model or corpus cannot be used."""


@dataclass
class LanguagePrediction:
    language: str                      # "kn" | "te" | "ta" | "unknown"
    name: str                          # "Kannada" | ... | "Unknown"
    confidence: float                  # 0..1, probability of the winning class
    probabilities: dict[str, float] = field(default_factory=dict)
    script_counts: dict[str, int] = field(default_factory=dict)
    baseline: str = UNKNOWN            # what the script-only rule says
    method: str = "hybrid"
    warnings: list[str] = field(default_factory=list)


# ------------------------------------------------------------------- basics
def script_counts(text: str) -> dict[str, int]:
    """Count characters belonging to each script."""
    counts = {code: 0 for code in SCRIPT_RANGES}
    for ch in text or "":
        for code, (lo, hi) in SCRIPT_RANGES.items():
            if lo <= ch <= hi:
                counts[code] += 1
                break
    return counts


def detect_by_script(text: str) -> LanguagePrediction:
    """Rule-based baseline: whichever script block has the most characters."""
    counts = script_counts(text)
    total = sum(counts.values())
    if total == 0:
        return LanguagePrediction(UNKNOWN, "Unknown", 0.0, {}, counts,
                                  UNKNOWN, "script-rule",
                                  ["No Kannada, Telugu or Tamil letters were found."])
    code = max(counts, key=counts.get)
    return LanguagePrediction(code, LANGUAGE_NAMES[code], counts[code] / total,
                              {c: counts[c] / total for c in counts}, counts,
                              code, "script-rule")


def read_corpus(directory: Path | None = None) -> dict[str, list[str]]:
    """Load one sentence per line from data/langid_corpus/<lang>.txt."""
    directory = directory or CORPUS_DIR
    texts: dict[str, list[str]] = {}
    for code in LANGUAGE_NAMES:
        path = directory / f"{code}.txt"
        if not path.exists():
            raise LanguageIdError(f"Missing corpus file: {path}")
        lines = [normalize_text(line) for line in path.read_text(encoding="utf-8").splitlines()]
        texts[code] = [line for line in lines if line]
    if any(len(lines) < 10 for lines in texts.values()):
        raise LanguageIdError("Each language needs at least 10 training lines.")
    return texts


# -------------------------------------------------------------------- model
def train_model(texts_by_language: dict[str, list[str]]) -> Pipeline:
    """Train character n-gram TF-IDF + Naive Bayes.

    Character n-grams (not words) because Indic words are rich in suffixes and
    the character shapes/spellings are what differ between these languages.
    """
    x, y = [], []
    for code, lines in texts_by_language.items():
        x.extend(lines)
        y.extend([code] * len(lines))
    if len(set(y)) < 2:
        raise LanguageIdError("Need at least two languages to train a classifier.")
    model = Pipeline([
        ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(1, 3),
                                  lowercase=False, sublinear_tf=True, min_df=1)),
        ("nb", MultinomialNB(alpha=0.1)),
    ])
    model.fit(x, y)
    return model


@functools.lru_cache(maxsize=1)
def load_default_model() -> Pipeline:
    """Return the model the app should use.

    If you ran scripts/train_language_id.py (it saves models/language_id.pkl),
    that model is used. Otherwise we train from the bundled seed corpus, which
    takes milliseconds.
    """
    if MODEL_PATH.exists():
        try:
            return load_model(MODEL_PATH)
        except Exception:
            pass          # unreadable/old file: fall back to training from the corpus
    return train_model(read_corpus())


def save_model(model: Pipeline, path: Path | None = None) -> Path:
    path = path or MODEL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(model, handle)
    return path


def load_model(path: Path | None = None) -> Pipeline:
    path = path or MODEL_PATH
    if not path.exists():
        raise LanguageIdError(f"No saved model at {path}. Train one first.")
    with open(path, "rb") as handle:
        return pickle.load(handle)


# ---------------------------------------------------------------- prediction
def detect_language(text: str) -> LanguagePrediction:
    """Hybrid prediction: script gate + trained model + confidence."""
    cleaned = normalize_text(text)
    counts = script_counts(cleaned)
    baseline = detect_by_script(cleaned)
    warnings: list[str] = []

    letters = [c for c in cleaned if not c.isspace()]
    if not letters:
        return LanguagePrediction(UNKNOWN, "Unknown", 0.0, {}, counts, UNKNOWN,
                                  "hybrid", ["There is no text to analyse."])

    indic_share = sum(counts.values()) / len(letters)
    if indic_share < 0.35:
        warnings.append(
            f"Only {indic_share:.0%} of the characters belong to these three scripts. "
            "The text looks like English, a transliteration, or OCR noise - so it is "
            "reported as unknown instead of guessing."
        )
        return LanguagePrediction(UNKNOWN, "Unknown", 0.0, {}, counts, baseline.language,
                                  "hybrid", warnings)

    model = load_default_model()
    probabilities_raw = model.predict_proba([cleaned])[0]
    classes = list(model.classes_)
    probabilities = {c: float(p) for c, p in zip(classes, probabilities_raw)}
    code = max(probabilities, key=probabilities.get)
    confidence = probabilities[code]

    if baseline.language != UNKNOWN and baseline.language != code:
        warnings.append(
            f"The script rule says {LANGUAGE_NAMES[baseline.language]} but the model says "
            f"{LANGUAGE_NAMES[code]}. The text may mix scripts."
        )
        confidence *= 0.6

    total_indic = sum(counts.values())
    purity = (counts[code] / total_indic) if total_indic else 0.0
    if total_indic and purity < 0.8:
        others = sorted((c for c in counts if c != code and counts[c]), key=counts.get, reverse=True)
        others_text = ", ".join(f"{LANGUAGE_NAMES[c]} {counts[c]}" for c in others)
        warnings.append(
            f"Mixed scripts: {counts[code]} {LANGUAGE_NAMES[code]} letters vs {others_text}. "
            "Manuscripts sometimes quote Sanskrit or another language; check the language "
            "before trusting the translation."
        )
        confidence *= 0.7
    if counts[code] == 0:
        warnings.append("The predicted language has no characters in the text - treat this as unreliable.")
        confidence *= 0.5
    if len(cleaned) < 12:
        warnings.append("Very short text: language identification is less reliable.")

    return LanguagePrediction(code, LANGUAGE_NAMES[code], round(confidence, 4),
                              {c: round(p, 4) for c, p in probabilities.items()},
                              counts, baseline.language, "hybrid", warnings)


# ---------------------------------------------------------------- evaluation
def evaluate(texts: list[str], labels: list[str], model: Pipeline | None = None) -> dict:
    """Accuracy + confusion matrix - the table for your report."""
    model = model or load_default_model()
    predictions = list(model.predict([normalize_text(t) for t in texts]))
    labels_order = list(model.classes_)
    matrix = confusion_matrix(labels, predictions, labels=labels_order).tolist()
    return {
        "accuracy": round(float(accuracy_score(labels, predictions)), 4),
        "labels": labels_order,
        "confusion_matrix": matrix,
        "n": len(texts),
    }
