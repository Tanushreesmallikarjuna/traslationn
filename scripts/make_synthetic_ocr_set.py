"""Build a synthetic OCR test set with known ground truth (Step 3 evaluation).

Why: you do not have time to type correct transcriptions by hand. This script
renders known sentences as images, damages them in realistic ways, and writes a
labels.csv. You then run OCR on the images and compute CER/WER automatically.

Usage:
    python scripts/make_synthetic_ocr_set.py
    python scripts/make_synthetic_ocr_set.py --per-lang 100 --out data/synthetic

Fonts (free, Google Noto - download once into assets/fonts/):
    NotoSansKannada-Regular.ttf
    NotoSansTelugu-Regular.ttf
    NotoSansTamil-Regular.ttf
Get them from https://fonts.google.com/noto (or https://github.com/notofonts).
Languages with a missing font are skipped with a warning.

Output:
    data/synthetic/<lang>/<id>.png
    data/synthetic/labels.csv     columns: path, lang, ground_truth_text
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONTS = {
    "kn": "NotoSansKannada-Regular.ttf",
    "te": "NotoSansTelugu-Regular.ttf",
    "ta": "NotoSansTamil-Regular.ttf",
}


def render(sentence: str, font: ImageFont.FreeTypeFont, width: int, margin: int) -> Image.Image:
    """Draw one sentence on a paper-coloured page."""
    temp = Image.new("RGB", (width, 200), "white")
    bbox = ImageDraw.Draw(temp).textbbox((margin, 0), sentence, font=font)
    height = max(120, bbox[3] - bbox[1] + 6 * margin)
    page = Image.new("RGB", (width, height), (246, 240, 219))       # aged paper
    ImageDraw.Draw(page).text((margin, margin), sentence, font=font, fill=(45, 35, 28))
    return page


def degrade(page: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Apply the damages that preprocessing is supposed to fix."""
    img = np.array(page).astype(np.float32)

    # 1. uneven illumination (a shadow across the page)
    grad = np.linspace(rng.uniform(0.55, 0.75), rng.uniform(0.95, 1.0), img.shape[1], dtype=np.float32)
    img *= grad[None, :, None]

    # 2. faded ink: blend towards the paper colour
    img = img * rng.uniform(0.82, 1.0) + np.array([246, 240, 219], np.float32) * (1 - rng.uniform(0.82, 1.0))

    # 3. salt and pepper (dust)
    noise = rng.random(img.shape[:2])
    img[noise < 0.004] = 20
    img[noise > 0.996] = 250

    # 4. sensor noise
    img += rng.normal(0, 5.0, img.shape)

    # 5. rotation (tilted page)
    angle = float(rng.uniform(-8, 8))
    matrix = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), angle, 1.0)
    img = cv2.warpAffine(img, matrix, (img.shape[1], img.shape[0]),
                         borderValue=(246, 240, 219))

    # 6. blur (out-of-focus photo)
    if rng.random() < 0.7:
        kernel = int(rng.choice([1, 3, 3, 5]))
        img = cv2.GaussianBlur(img, (kernel, kernel), 0)

    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic degraded manuscript images.")
    parser.add_argument("--sentences", type=Path, default=ROOT / "data" / "langid_corpus")
    parser.add_argument("--fonts", type=Path, default=ROOT / "assets" / "fonts")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "synthetic")
    parser.add_argument("--per-lang", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    rows: list[dict[str, str]] = []
    args.out.mkdir(parents=True, exist_ok=True)

    for code, font_name in FONTS.items():
        font_path = args.fonts / font_name
        source = args.sentences / f"{code}.txt"
        if not font_path.exists():
            print(f"SKIP {code}: put {font_name} into {args.fonts}")
            continue
        if not source.exists():
            print(f"SKIP {code}: no sentences at {source}")
            continue

        sentences = [line.strip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not sentences:
            continue
        font = ImageFont.truetype(str(font_path), 34)
        out_dir = args.out / code
        out_dir.mkdir(parents=True, exist_ok=True)

        for index in range(args.per_lang):
            sentence = sentences[index % len(sentences)]
            page = degrade(render(sentence, font, width=1100, margin=45), rng)
            path = out_dir / f"{code}_{index:03d}.png"
            page.save(path)
            try:                       # keep paths short when the output is inside the project
                stored = path.relative_to(ROOT)
            except ValueError:         # custom --out outside the project
                stored = path
            rows.append({"path": str(stored), "lang": code,
                         "ground_truth_text": sentence})
        print(f"{code}: wrote {args.per_lang} images to {out_dir}")

    labels = args.out / "labels.csv"
    with open(labels, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "lang", "ground_truth_text"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} labelled images -> {labels}")
    if not rows:
        sys.exit("No images produced - check the fonts folder.")


if __name__ == "__main__":
    main()
