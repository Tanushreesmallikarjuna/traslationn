# Handwritten Manuscript Translator — Kannada · Telugu · Tamil → English

College project, built step by step. Each step is tested before the next one starts.

```
image/PDF → [1] input → [2] preprocessing → [3] OCR → [4] language ID → [5] translation
```

| Step | Status | File | What it does |
|---|---|---|---|
| 1. Input | ✅ | `src/input_handler.py` | Upload image/PDF/camera, validate, fix rotation, preview |
| 2. Preprocessing | ✅ | `src/preprocessing.py` | Denoise, shadow removal, CLAHE, deskew, binarize |
| 3. OCR | ✅ | `src/ocr.py` | Image → text (Tesseract / EasyOCR / Gemini, switchable) |
| 4. Language identification | ✅ | `src/language_id.py` | Your own trained n-gram classifier + script-rule baseline |
| 5. Translation | ✅ | `src/translate.py` | → English (Gemini / web endpoint / offline glossary) |
| Evaluation | ✅ | `src/metrics.py`, `scripts/` | CER, WER, BLEU, chrF, accuracy, confusion matrix |

`app.py` only draws the screen. Every stage lives in `src/` so it can be tested alone.

## 1. Install

Requires Python 3.10+.

```bash
cd streamlit_app
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Core install gives you: input, preprocessing, language ID, offline glossary
translation, the whole UI and all tests. Nothing else is strictly required.

### Optional: better OCR and translation

```bash
pip install -r requirements-extra.txt      # pytesseract + Google SDK
```

**Tesseract program + Indic language data** (free, offline):

| OS | Command |
|---|---|
| Ubuntu/Debian | `sudo apt-get install tesseract-ocr tesseract-ocr-kan tesseract-ocr-tel tesseract-ocr-tam` |
| macOS | `brew install tesseract tesseract-lang` |
| Windows | Install from the UB-Mannheim build and tick the Indic languages |

Check what the app can use:

```bash
python -m src.ocr
```

**Gemini key** (best handwriting OCR + best translation):

```bash
cp .env.example .env        # then paste your key into .env
```

Free key: <https://aistudio.google.com/apikey>. Never commit `.env`.

## 2. Run

```bash
streamlit run app.py
```

Opens <http://localhost:8501>. Upload an image, check Step 2, click "Extract text",
then read the detected language and translate.

## 3. Test

```bash
pytest -v
```

67 tests cover validation, every preprocessing stage, OCR text cleanup (engines
mocked), the language classifier, translation backends, and all metrics. No API
key or OCR program is needed to run them.

## 4. How each step works (and how to defend it)

### Step 2 — preprocessing
1. **Resize** to ~2500 px long side (OCR likes ~300 DPI).
2. **Grayscale** — colour carries no letter information.
3. **Denoise** (non-local means) — removes camera grain, keeps stroke edges.
4. **Background correction** — a large morphological close erases the ink and
   estimates paper+shadow; dividing by it flattens lighting and yellowing.
5. **CLAHE** — local contrast, so faded ink gets darker.
6. **Deskew** — projection-profile search over ±15°; the angle where text rows
   are most sharply separated wins. Runs *before* binarization so both outputs
   are straight. (Better than `minAreaRect`, which is confused by page borders.)
7. **Binarize** — Sauvola (local) by default, Otsu as the alternative.
8. **Speck removal** — tiny connected components, threshold kept low so Indic
   dots/marks survive.

The pipeline returns **both** `gray_clean` and `binary`, so Step 3 can compare
which one OCR prefers. Binarization can break thin strokes, so this matters.

### Step 3 — OCR
No single engine is best, so the app exposes the ones you actually have:

| Engine | Cost | Printed text | Handwriting | Needs |
|---|---|---|---|---|
| Tesseract | free, offline | good | weak | program + `kan/tel/tam` data |
| EasyOCR | free, offline | good | weak | ~2 GB PyTorch download |
| Gemini Vision | API key | very good | **best** | `GEMINI_API_KEY` |
| Manual/paste | — | — | — | nothing — for testing Steps 4–5 |

`run_ocr()` cleans output before returning it: normalises whitespace, drops junk
lines (`### @@@ ~~~`) that contain no Indic characters, and warns when the result
has almost no Indic script. The app shows the text in an **editable box**, because
OCR is never perfect — correcting it before translation is realistic and honest.

### Step 4 — language identification (your own ML)
- **Baseline:** Unicode script counting — Kannada U+0C80–0CFF, Telugu
  U+0C00–0C7F, Tamil U+0B80–0BFF.
- **Model:** character n-gram TF-IDF (1–3 grams) + Multinomial Naive Bayes,
  trained on `data/langid_corpus/{kn,te,ta}.txt`.
- **Hybrid predictor:** the script check gates the input (English/garbage →
  `unknown` instead of a forced guess), the model gives the language and
  probabilities, and you get warnings for mixed scripts, a model/rule
  disagreement, short text, and text where the predicted script is absent.

The bundled seed corpus is 40 sentences per language. Held-out accuracy is
**100%**, which is expected: the three scripts are distinct Unicode blocks. Say
that in the report — and note the honest limitation: real difficulty appears
with romanised text, mixed-script manuscripts and noisy OCR output.

Add real data (Wikipedia/IndicCorp/FLORES sentences) and retrain:

```bash
# extra folder must contain kn.txt, te.txt, ta.txt
python scripts/train_language_id.py --extra-corpus path/to/folder
```

It prints accuracy + a confusion matrix and saves `models/language_id.pkl`,
which the app then loads automatically.

### Step 5 — translation
| Backend | Quality | Needs |
|---|---|---|
| Gemini | best on manuscript-style sentences | `GEMINI_API_KEY` |
| Google Translate web endpoint | good on modern sentences | internet only (**unofficial**, prototype use) |
| Offline glossary (`data/glossary.csv`) | rough word-by-word baseline | nothing |

Long text is chunked automatically. Every failure raises a readable message
instead of crashing. The offline glossary exists so the pipeline still produces
output without internet, and it is a legitimate baseline to compare against.

## 5. Evaluation — the tables your report needs

### OCR / preprocessing (CER, WER) — no manual labelling
```bash
# 1. put NotoSansKannada-Regular.ttf, NotoSansTelugu-Regular.ttf,
#    NotoSansTamil-Regular.ttf into assets/fonts/  (free: fonts.google.com/noto)
python scripts/make_synthetic_ocr_set.py --per-lang 60
# 2. OCR the synthetic set with and without preprocessing
python scripts/eval_ocr.py --engine tesseract --variant clean
python scripts/eval_ocr.py --engine tesseract --variant binary
python scripts/eval_ocr.py --engine tesseract --no-preprocess
python scripts/eval_ocr.py --engine gemini --variant clean
```
Each run prints mean CER/WER overall and per language, writes
`data/results/ocr_eval_<engine>_<variant>.csv`. The `--no-preprocess` rows are
your ablation: preprocessing vs no preprocessing and clean-grayscale vs binary.
Synthetic images prove that preprocessing removes the degradations it targets;
they do **not** prove handwriting accuracy — state that limitation.

### Language ID
`pytest tests/test_language_id.py -v`, or `scripts/train_language_id.py` for the
accuracy + confusion matrix on a held-out split.

### Translation (BLEU, chrF)
In the app: Step 5 → "Score the translation", paste a human English reference.
For a batch, use `src/metrics.py` (`sentence_bleu`, `chrf`, `corpus_bleu`,
`corpus_chrf`) over your sentences and the backend outputs.

### Real handwriting demo
Use 5–10 real manuscript photos (any archive/collection you have access to),
screenshot the pipeline for each, and discuss the qualitative errors. Keep the
images out of the repo if they are copyrighted; a screenshot in the report is fine.

## 6. Honest limitations (write these down — examiners reward it)
- Handwriting OCR is the weak link. Tesseract/EasyOCR are trained mostly on
  printed text; Gemini is much better but is a cloud service.
- The language classifier is trained on a small seed corpus. It is genuinely
  trained ML, but script-level separation is easy — the interesting cases
  (romanised, mixed-script, noisy) are where it can fail.
- The offline glossary is not a translation system; it is a labelled baseline.
- Synthetic evaluation data is not real handwriting.
- Preprocessing cannot repair badly damaged or very faded manuscripts.

## 7. Project layout
```
streamlit_app/
├── app.py                     # UI only (all 5 steps)
├── src/
│   ├── config.py              # constants + .env loader
│   ├── input_handler.py       # Step 1
│   ├── preprocessing.py       # Step 2
│   ├── ocr.py                 # Step 3
│   ├── language_id.py         # Step 4
│   ├── translate.py           # Step 5
│   └── metrics.py             # CER, WER, BLEU, chrF
├── data/
│   ├── langid_corpus/         # kn.txt, te.txt, ta.txt (seed corpus)
│   └── glossary.csv           # offline baseline
├── scripts/                   # training + evaluation helpers
├── tests/                     # 67 pytest tests
├── requirements.txt / requirements-extra.txt
└── .env.example
```

## 8. Troubleshooting
- **"No OCR engine is available"** → install Tesseract with Indic data, or add
  `GEMINI_API_KEY`. Meanwhile use the manual text box to demo Steps 4–5.
- **OCR output looks like junk** → switch clean grayscale ↔ binary, raise the
  Sauvola window, lower k, or use a better engine for handwriting.
- **Strokes broken in binary** → OCR the clean grayscale variant instead.
- **Translation fails** → no internet; switch to the offline glossary.
- **Wrong language detected** → check the "mixed scripts" warning and the
  character-count table; usually the OCR text is noisy, not the classifier.

## 9. Suggested next additions
- Word-level confidence display and per-line OCR boxes.
- IndicTrans2 / NLLB as an offline translation backend (compare with BLEU/chrF).
- A layout step (line segmentation) to feed OCR one line at a time.
- `scripts/eval_translation.py` for batch backend comparison.
#   t r a s l a t i o n n  
 