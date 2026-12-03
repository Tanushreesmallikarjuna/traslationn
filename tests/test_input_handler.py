"""Tests for Step 1 (input handling). Run with:  pytest -v"""
import io

import pymupdf
import pytest
from PIL import Image

from src import input_handler
from src.input_handler import InputError, get_pdf_page_count, load_input


def make_image_bytes(fmt="PNG", size=(800, 700), color=(240, 230, 200), **save_kwargs) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


def make_pdf_bytes(pages=2) -> bytes:
    doc = pymupdf.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i + 1}")
    return doc.tobytes()


# ---------------------------------------------------------------- valid inputs
def test_valid_png():
    result = load_input("page.png", make_image_bytes("PNG"))
    assert result.image.mode == "RGB"
    assert (result.width, result.height) == (800, 700)
    assert result.file_format == "PNG"
    assert result.warnings == []


def test_valid_jpeg():
    result = load_input("page.JPG", make_image_bytes("JPEG"))   # upper-case extension is fine
    assert result.file_format == "JPEG"


def test_transparent_png_gets_white_background():
    buf = io.BytesIO()
    Image.new("RGBA", (800, 700), (0, 0, 0, 0)).save(buf, format="PNG")
    result = load_input("t.png", buf.getvalue())
    assert result.image.getpixel((10, 10)) == (255, 255, 255)


def test_exif_rotation_is_applied():
    img = Image.new("RGB", (800, 650), (255, 255, 255))
    exif = img.getexif()
    exif[0x0112] = 6                      # "rotate 90 degrees" flag from phones
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    result = load_input("phone.jpg", buf.getvalue())
    assert (result.width, result.height) == (650, 800)    # width and height swapped


# -------------------------------------------------------------- invalid inputs
def test_wrong_extension_rejected():
    with pytest.raises(InputError, match="Unsupported file type"):
        load_input("notes.txt", b"hello")


def test_text_file_pretending_to_be_image_rejected():
    with pytest.raises(InputError, match="could not be read"):
        load_input("fake.jpg", b"this is just text, not an image")


def test_corrupted_image_rejected():
    data = make_image_bytes("PNG")
    with pytest.raises(InputError, match="could not be read"):
        load_input("broken.png", data[: len(data) // 2])   # cut the file in half


def test_empty_file_rejected():
    with pytest.raises(InputError, match="empty"):
        load_input("empty.png", b"")


def test_too_large_file_rejected(monkeypatch):
    monkeypatch.setattr(input_handler.config, "MAX_FILE_BYTES", 1000)
    with pytest.raises(InputError, match="too large"):
        load_input("big.png", make_image_bytes("PNG"))


def test_fake_pdf_rejected():
    with pytest.raises(InputError, match="real PDF"):
        load_input("fake.pdf", b"not a pdf at all")


# -------------------------------------------------------------------- warnings
def test_low_resolution_warning():
    result = load_input("tiny.png", make_image_bytes("PNG", size=(300, 200)))
    assert any("Low resolution" in w for w in result.warnings)


# ------------------------------------------------------------------------ PDFs
def test_pdf_page_count_and_page_selection():
    data = make_pdf_bytes(pages=3)
    assert get_pdf_page_count(data) == 3
    result = load_input("doc.pdf", data, page_index=2)
    assert result.file_format == "PDF"
    assert result.page_count == 3
    assert result.page_index == 2
    assert result.image.mode == "RGB"


def test_pdf_invalid_page_rejected():
    with pytest.raises(InputError, match="does not exist"):
        load_input("doc.pdf", make_pdf_bytes(pages=1), page_index=5)
