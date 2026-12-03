"""Project-wide constants. Change a value here and the whole app follows."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_env_file(path: Path | None = None) -> None:
    """Read KEY=VALUE lines from .env into os.environ (existing values win).

    Streamlit does not load .env by itself, so we do it here with no extra
    dependency. Never commit your real .env file.
    """
    env_path = path or PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


load_env_file()


# --- Input rules -------------------------------------------------------------
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
PDF_EXTENSIONS = {".pdf"}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | PDF_EXTENSIONS

MAX_FILE_MB = 15                      # reject files bigger than this
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024
MAX_PIXELS = 100_000_000              # protects against "decompression bomb" images
MIN_SHORT_SIDE = 600                  # below this we show a low-resolution warning
PDF_RENDER_DPI = 200                  # resolution used when turning PDF pages into images

# --- Pipeline steps shown in the sidebar -------------------------------------
PIPELINE_STEPS = [
    "Input",
    "Preprocessing",
    "OCR",
    "Language identification",
    "Translation",
    "Postprocessing",
    "Manuscript Q&A",
]
