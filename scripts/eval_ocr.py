"""Measure OCR quality on the synthetic set: the ablation table for your report.

For every labelled image it runs preprocessing (clean grayscale or binary) and
one OCR engine, then computes CER and WER against the known transcription.

Usage:
    python scripts/make_synthetic_ocr_set.py            # once, creates labels.csv
    python scripts/eval_ocr.py --engine tesseract --variant clean
    python scripts/eval_ocr.py --engine tesseract --variant binary
    python scripts/eval_ocr.py --engine gemini

Compare the rows: (no preprocessing vs preprocessing) and (clean vs binary) is
exactly the evidence that Step 2 earns its place in the pipeline.

Writes data/results/ocr_eval_<engine>_<variant>.csv and prints averages.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics import char_error_rate, word_error_rate  # noqa: E402
from src.ocr import OcrError, engine_status, run_ocr  # noqa: E402
from src.preprocessing import PreprocessOptions, preprocess  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR evaluation on the synthetic set.")
    parser.add_argument("--labels", type=Path, default=ROOT / "data" / "synthetic" / "labels.csv")
    parser.add_argument("--engine", default="tesseract")
    parser.add_argument("--variant", choices=["clean", "binary", "none"], default="clean")
    parser.add_argument("--limit", type=int, default=0, help="Use only the first N images")
    parser.add_argument("--no-preprocess", action="store_true",
                        help="Ablation: OCR the raw image, skipping Step 2")
    args = parser.parse_args()

    if not args.labels.exists():
        sys.exit(f"Labels file not found: {args.labels}\nRun scripts/make_synthetic_ocr_set.py first.")
    status = engine_status().get(args.engine)
    if status is None or not status.available:
        reason = status.reason if status else "unknown engine"
        sys.exit(f"Engine '{args.engine}' is not available. {reason}")

    with open(args.labels, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.limit:
        rows = rows[: args.limit]

    results, errors = [], []
    for row in rows:
        image_path = Path(row["path"])
        if not image_path.is_absolute():
            image_path = ROOT / image_path
        image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
        if args.no_preprocess:
            prepared = image
        else:
            processed = preprocess(image, PreprocessOptions())
            prepared = processed.binary if args.variant == "binary" else processed.gray_clean
        try:
            result = run_ocr(prepared, engine=args.engine, language_hint=row["lang"],
                             image_variant=args.variant)
            hypothesis = result.text
        except OcrError as exc:
            hypothesis = ""
            errors.append(str(exc))

        cer = char_error_rate(row["ground_truth_text"], hypothesis)
        wer = word_error_rate(row["ground_truth_text"], hypothesis)
        results.append({"file": image_path.name, "lang": row["lang"], "CER": round(cer, 4),
                        "WER": round(wer, 4), "hypothesis": hypothesis.replace("\n", " ")})

    if not results:
        sys.exit("No results - check the labels file.")

    out_dir = ROOT / "data" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "nopre" if args.no_preprocess else args.variant
    out_path = out_dir / f"ocr_eval_{args.engine}_{tag}.csv"
    with open(out_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["file", "lang", "CER", "WER", "hypothesis"])
        writer.writeheader()
        writer.writerows(results)

    mean_cer = sum(r["CER"] for r in results) / len(results)
    mean_wer = sum(r["WER"] for r in results) / len(results)
    print(f"engine={args.engine} variant={tag} images={len(results)}")
    print(f"mean CER ? {mean_cer:.2%}")
    print(f"mean WER ? {mean_wer:.2%}")
    for code in ("kn", "te", "ta"):
        subset = [r for r in results if r["lang"] == code]
        if subset:
            print(f"  {code}: CER {sum(r['CER'] for r in subset) / len(subset):.2%} "
                  f"({len(subset)} images)")
    if errors:
        print(f"{len(errors)} engine errors, first: {errors[0]}")
    print(f"\nPer-image details -> {out_path}")


if __name__ == "__main__":
    main()
