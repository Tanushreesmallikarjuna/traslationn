"""Tests for Step 2 (preprocessing). Run with:  pytest -v"""
import cv2
import numpy as np
import pytest

from src.preprocessing import (
    PreprocessOptions,
    binarize,
    correct_background,
    estimate_skew_angle,
    preprocess,
    remove_specks,
    resize_to_target,
    rotate_image,
)


def make_text_page(width=1200, height=900, seed=0) -> np.ndarray:
    """A fake 'manuscript': white page with rows of dark word-like strokes."""
    rng = np.random.default_rng(seed)
    page = np.full((height, width), 255, np.uint8)
    for row_y in range(120, height - 120, 70):
        x = 100
        while x < width - 200:
            word_w = int(rng.integers(40, 140))
            cv2.rectangle(page, (x, row_y), (x + word_w, row_y + 22), 30, -1)
            x += word_w + int(rng.integers(20, 40))
    return page


# ------------------------------------------------------------------- skew angle
@pytest.mark.parametrize("angle", [-6.0, -2.0, 3.0, 5.0, 9.0])
def test_skew_angle_detected(angle):
    page = rotate_image(make_text_page(), angle)      # tilt the page by a known angle
    detected = estimate_skew_angle(page)
    assert detected == pytest.approx(angle, abs=1.0)


def test_straight_page_has_no_skew():
    assert abs(estimate_skew_angle(make_text_page())) < 0.5


def test_blank_page_does_not_crash():
    assert estimate_skew_angle(np.full((500, 500), 255, np.uint8)) == 0.0


# ---------------------------------------------------------------------- stages
def test_resize_upscales_small_and_shrinks_huge():
    small = np.zeros((500, 400), np.uint8)
    assert max(resize_to_target(small, 2500, 3500).shape) == 2500
    huge = np.zeros((6000, 4000), np.uint8)
    assert max(resize_to_target(huge, 2500, 3500).shape) == 3500
    ok = np.zeros((3000, 2000), np.uint8)
    assert resize_to_target(ok, 2500, 3500).shape == ok.shape      # untouched


def test_background_correction_flattens_shadow():
    page = make_text_page().astype(np.float32)
    shadow = np.tile(np.linspace(0.45, 1.0, page.shape[1], dtype=np.float32), (page.shape[0], 1))
    shadowed = (page * shadow).astype(np.uint8)       # dark gradient across the page
    fixed = correct_background(shadowed)
    # Look at an empty strip of paper (no ink): left vs right brightness should now match
    left, right = fixed[20:80, 20:200].mean(), fixed[20:80, -200:-20].mean()
    before_gap = abs(float(shadowed[20:80, 20:200].mean()) - float(shadowed[20:80, -200:-20].mean()))
    assert abs(left - right) < before_gap / 3


def test_binarize_outputs_only_0_and_255():
    gray = make_text_page()
    for method in ("sauvola", "otsu"):
        out = binarize(gray, method)
        assert out.dtype == np.uint8
        assert set(np.unique(out)) <= {0, 255}


def test_remove_specks_removes_dust_keeps_text():
    binary = np.full((200, 200), 255, np.uint8)
    binary[50:70, 50:120] = 0          # a real stroke (big)
    binary[150, 150] = 0               # a 1-pixel speck of dust
    cleaned = remove_specks(binary, min_area=6)
    assert cleaned[150, 150] == 255
    assert cleaned[60, 80] == 0


# ----------------------------------------------------------------- full pipeline
def test_pipeline_outputs():
    rgb = cv2.cvtColor(rotate_image(make_text_page(), 4.0), cv2.COLOR_GRAY2RGB)
    result = preprocess(rgb)
    assert result.gray_clean.ndim == 2 and result.gray_clean.dtype == np.uint8
    assert result.binary.ndim == 2 and set(np.unique(result.binary)) <= {0, 255}
    assert result.detected_skew_angle == pytest.approx(4.0, abs=1.0)
    assert len(result.steps) >= 7
    # the straightened page should be (nearly) level again
    assert abs(estimate_skew_angle(result.gray_clean)) < 1.0


def test_pipeline_with_everything_switched_off():
    rgb = cv2.cvtColor(make_text_page(), cv2.COLOR_GRAY2RGB)
    opts = PreprocessOptions(do_resize=False, do_denoise=False, do_background_correction=False,
                             do_contrast=False, do_deskew=False, do_remove_specks=False)
    result = preprocess(rgb, opts)
    assert result.gray_clean.shape == rgb.shape[:2]
    assert result.detected_skew_angle == 0.0


def test_pipeline_accepts_pil_image():
    from PIL import Image
    result = preprocess(Image.fromarray(make_text_page()).convert("RGB"))
    assert result.binary.shape == result.gray_clean.shape
