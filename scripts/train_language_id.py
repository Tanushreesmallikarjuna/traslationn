"""Train and evaluate the language-ID classifier (Step 4).

Usage:
    python scripts/train_language_id.py                 # evaluate on a split, then save
    python scripts/train_language_id.py --no-save       # evaluate only
    python scripts/train_language_id.py --extra-corpus path/to/folder

The folder must contain kn.txt, te.txt, ta.txt with one sentence per line.
Drop in Wikipedia/FLORES/IndicCorp sentences there to replace the small bundled
seed corpus with real data (much better for your report).

Outputs, ready to paste into your report:
  * accuracy
  * confusion matrix
  * the classes in order
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.model_selection import train_test_split  # noqa: E402

from src.language_id import (LANGUAGE_NAMES, MODEL_PATH, evaluate,  # noqa: E402
                             read_corpus, save_model, train_model)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Kannada/Telugu/Tamil classifier.")
    parser.add_argument("--extra-corpus", type=Path, default=None,
                        help="Extra folder with kn.txt, te.txt, ta.txt")
    parser.add_argument("--no-save", action="store_true", help="Do not write the model file")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    corpus = read_corpus(args.extra_corpus)
    for code, lines in corpus.items():
        print(f"{LANGUAGE_NAMES[code]:8s} {len(lines):5d} sentences")

    texts, labels = [], []
    for code, lines in corpus.items():
        texts.extend(lines)
        labels.extend([code] * len(lines))
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=args.seed, stratify=labels
    )
    # train_model wants a dict {language_code: [sentences]}, so rebuild it from the split
    grouped: dict[str, list[str]] = {}
    for text, label in zip(x_train, y_train):
        grouped.setdefault(label, []).append(text)
    model = train_model(grouped)

    report = evaluate(x_test, y_test, model=model)
    print(f"\nHeld-out accuracy: {report['accuracy']:.2%} on {report['n']} sentences")
    print("Confusion matrix (rows = truth, columns = " + ", ".join(report["labels"]) + ")")
    for code, row in zip(report["labels"], report["confusion_matrix"]):
        print(f"  {code:3s} {row}")

    if not args.no_save:
        path = save_model(model)
        print(f"\nSaved model -> {path}")
        print("The app uses this file automatically if it exists.")

    print("\nRegression check (app model trained on the full corpus):")
    full = evaluate(texts, labels)
    print(f"  training-corpus accuracy: {full['accuracy']:.2%}")
    print(f"  default model path      : {MODEL_PATH}")


if __name__ == "__main__":
    main()
