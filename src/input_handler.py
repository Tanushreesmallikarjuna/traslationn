"""Step 1 - Input handling.

This file takes the raw bytes of an uploaded file (image or PDF), checks that
it is safe and valid, and turns it into ONE standard thing: an RGB PIL image.
Everything after this step (preprocessing, OCR...) can then rely on that.

There is NO Streamlit code in here, so it is easy to test.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageOps

from src import config


class InputError(Exception):
    """Raised with a friendly message when the user's file cannot be used."""


@dataclass
class LoadedInput:
    """Everything the rest of the app needs to know about the loaded file."""

    image: Image.Image            # standard RGB image
    filename: str
    file_format: str              # e.g. "JPEG", "PNG", "PDF"
    file_size_bytes: int
    page_count: int = 1           # >1 only for PDFs
    page_index: int = 0           # which PDF page was loaded (0-based)
    warnings: list[str] = field(default_factory=list)

    @property
    def width(self) -> int:
        return self.image.width

    @property
    def height(self) -> int:
        return self.image.height

    @property
    def mode(self) -> str:
        return self.image.mode


# ------------------------------------------------------------------ validation
def get_extension(filename: str) -> str:
    """Return the lower-case extension of a filename, e.g. '.jpg'."""
    return Path(filename or "").suffix.lower()


def validate_basic(filename: str, data: bytes) -> str:
    """Check extension and size. Returns the extension if everything is OK."""
    ext = get_extension(filename)
    if ext not in config.ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(config.ALLOWED_EXTENSIONS))
        raise InputError(
            f"Unsupported file type '{ext or 'none'}'. Please upload one of: {allowed}."
        )
    if not data:
        raise InputError("The file is empty.")
    if len(data) > config.MAX_FILE_BYTES:
        size_mb = len(data) / (1024 * 1024)
        raise InputError(
            f"The file is too large ({size_mb:.1f} MB). "
            f"The maximum allowed size is {config.MAX_FILE_MB} MB."
        )
    return ext


# --------------------------------------------------------------------- images
def _to_rgb(img: Image.Image) -> Image.Image:
    """Convert any PIL image mode into plain 8-bit RGB."""
    # 16-bit / 32-bit grayscale scans: squash into 0-255 first
    if img.mode.startswith("I"):
        arr = np.array(img).astype("float64")
        peak = arr.max() if arr.max() > 0 else 1.0
        img = Image.fromarray((arr / peak * 255).astype("uint8"), mode="L")

    # Transparent images: put them on a white background (not black!)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")

    return img.convert("RGB")


def decode_image(data: bytes) -> tuple[Image.Image, str, int]:
    """Open image bytes safely.

    Returns (rgb_image, original_format, number_of_frames).
    Raises InputError if the file is not a real, readable image.
    """
    try:
        # verify() detects many kinds of corruption, but it "uses up" the file,
        # so we open the image a second time to really read it.
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()

        img = Image.open(io.BytesIO(data))
        if img.width * img.height > config.MAX_PIXELS:
            raise InputError("The image has too many pixels. Please use a smaller image.")
        original_format = img.format or "UNKNOWN"
        frames = getattr(img, "n_frames", 1)
        img.load()  # force reading all pixel data (catches truncated files)
    except InputError:
        raise
    except Exception as exc:  # Pillow raises many different error types
        raise InputError(
            "This file could not be read as an image. It may be corrupted, "
            "or its extension does not match its real content."
        ) from exc

    # Phones store rotation in EXIF metadata; apply it so the image is upright.
    img = ImageOps.exif_transpose(img)
    return _to_rgb(img), original_format, frames


# ----------------------------------------------------------------------- PDFs
def _open_pdf(data: bytes) -> pymupdf.Document:
    if b"%PDF-" not in data[:1024]:
        raise InputError("This file does not look like a real PDF.")
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise InputError("This PDF could not be opened. It may be corrupted.") from exc
    if doc.needs_pass:
        raise InputError("This PDF is password-protected. Please remove the password first.")
    if doc.page_count < 1:
        raise InputError("This PDF has no pages.")
    return doc


def get_pdf_page_count(data: bytes) -> int:
    """How many pages does this PDF have?"""
    with _open_pdf(data) as doc:
        return doc.page_count


def render_pdf_page(data: bytes, page_index: int = 0) -> Image.Image:
    """Turn one PDF page into an RGB image."""
    with _open_pdf(data) as doc:
        if not 0 <= page_index < doc.page_count:
            raise InputError(f"Page {page_index + 1} does not exist in this PDF.")
        try:
            pix = doc[page_index].get_pixmap(dpi=config.PDF_RENDER_DPI, alpha=False)
            return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        except Exception as exc:
            raise InputError("Could not render this PDF page.") from exc


# ----------------------------------------------------------------- main entry
def load_input(filename: str, data: bytes, page_index: int = 0) -> LoadedInput:
    """Validate and load an uploaded file. This is the function the UI calls."""
    ext = validate_basic(filename, data)
    warnings: list[str] = []

    if ext in config.PDF_EXTENSIONS:
        page_count = get_pdf_page_count(data)
        image = render_pdf_page(data, page_index)
        file_format = "PDF"
    else:
        image, file_format, frames = decode_image(data)
        page_count = 1
        page_index = 0
        if frames > 1:
            warnings.append(
                f"This file has {frames} frames/pages. Only the first one is used."
            )

    if min(image.size) < config.MIN_SHORT_SIDE:
        warnings.append(
            f"Low resolution ({image.width}x{image.height}). Text recognition works best "
            f"when the shorter side is at least {config.MIN_SHORT_SIDE} px. "
            "Try a sharper photo or scan."
        )

    return LoadedInput(
        image=image,
        filename=filename,
        file_format=file_format,
        file_size_bytes=len(data),
        page_count=page_count,
        page_index=page_index,
        warnings=warnings,
    )
