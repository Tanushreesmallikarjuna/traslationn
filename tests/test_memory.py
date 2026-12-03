"""Memory-safety tests for Step 2.

These exist because a low-RAM Windows laptop crashed with
`numpy ... Unable to allocate 41.8 MiB`. Preprocessing must stay small enough
to run on an ordinary student machine, and it must never crash the app.
"""
import cv2
import numpy as np

from src.preprocessing import (PreprocessOptions, binarize, limit_working_size,
                               preprocess, preview, sauvola_threshold)


def big_page(width=3000, height=2400) -> np.ndarray:
    """A large fake scan (7.2 MP) - bigger than the default working limit."""
    page = np.full((height, width), 255, np.uint8)
    for y in range(100, height - 100, 80):
        cv2.rectangle(page, (100, y), (width - 150, y + 24), 40, -1)
    return page


def test_sauvola_threshold_is_full_size_and_float32():
    gray = big_page(1200, 900)
    threshold = sauvola_threshold(gray, window=51, k=0.2, max_side=600)
    assert threshold.shape == gray.shape
    assert threshold.dtype == np.float32
    # paper should get a high threshold, ink a low one
    assert threshold[5, 5] > threshold[110, 120]


def test_binarize_big_image_outputs_only_0_and_255():
    gray = big_page()
    binary = binarize(gray, "sauvola", window=51, k=0.2)
    assert binary.shape == gray.shape
    assert binary.dtype == np.uint8
    assert set(np.unique(binary)) <= {0, 255}


def test_binarize_falls_back_to_otsu_when_memory_is_exhausted(monkeypatch):
    def boom(*args, **kwargs):
        raise MemoryError("simulated: cannot allocate array")

    monkeypatch.setattr("src.preprocessing.sauvola_threshold", boom)
    binary = binarize(big_page(600, 400), "sauvola")
    assert set(np.unique(binary)) <= {0, 255}          # still a usable result
    assert (binary == 0).sum() > 0


def test_limit_working_size_shrinks_only_huge_images():
    huge = big_page()
    limited = limit_working_size(huge, max_pixels=4.5e6)
    assert limited.shape[0] * limited.shape[1] <= 4.5e6
    small = big_page(800, 600)
    assert limit_working_size(small, 4.5e6).shape == small.shape


def test_preview_is_small():
    p = preview(big_page(1600, 1200), max_side=700)
    assert max(p.shape) == 700
    tiny = big_page(400, 300)
    assert preview(tiny, 700).shape == tiny.shape


def test_pipeline_caps_size_and_keeps_previews_small():
    """The important guarantee: no full-size stage copies are kept."""
    rgb = cv2.cvtColor(big_page(), cv2.COLOR_GRAY2RGB)
    result = preprocess(rgb, PreprocessOptions())
    h, w = result.gray_clean.shape
    assert h * w <= 4.5e6
    assert result.binary.shape == (h, w)
    assert len(result.steps) >= 7
    for name, image in result.steps.items():
        assert max(image.shape[:2]) <= 700, f"{name} preview is too big"


def test_step_previews_are_not_the_same_object_as_the_output():
    rgb = cv2.cvtColor(big_page(1800, 1400), cv2.COLOR_GRAY2RGB)
    result = preprocess(rgb, PreprocessOptions(target_long_side=1200, max_long_side=1200))
    assert result.steps["8. Specks removed"] is not result.binary
    assert result.steps["8. Specks removed"].shape != result.binary.shape
