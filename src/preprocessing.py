"""Step 2 - Image preprocessing for handwritten manuscripts.

Goal: make the writing as clear as possible BEFORE the OCR step.
Typical problems in manuscript photos: yellowed paper, stains, shadows,
uneven light, faded ink, noise, and a tilted page.

Every stage is a small separate function (image in -> image out), so you
can test and explain them one by one. `preprocess()` chains them together.

Pipeline order:
  1. resize            -> OCR likes ~2500 px on the long side
  2. grayscale         -> colour is not needed for text
  3. denoise           -> remove grain, keep stroke edges
  4. background fix    -> remove shadows / stains / yellow paper
  5. contrast (CLAHE)  -> make faint ink darker
  6. deskew            -> straighten the tilted text lines
  7. binarize          -> pure black text on white (Sauvola / Otsu)
  8. remove specks     -> delete tiny dirt dots

We return BOTH the cleaned grayscale (step 6) and the binary (step 8),
because later we will test which one gives better OCR results.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image


# --------------------------------------------------------------------- options
@dataclass
class PreprocessOptions:
    """All the knobs of the pipeline. Defaults are good starting values."""

    do_resize: bool = True
    target_long_side: int = 2000      # upscale small images up to this
    max_long_side: int = 2400         # shrink huge images down to this (speed + memory)
    max_working_pixels: float = 4.5e6  # hard safety limit (4.5 MP = 4.5 MB per 8-bit array)

    auto_invert: bool = True          # flip images with a dark background

    do_denoise: bool = True
    denoise_strength: int = 6         # higher = smoother, but may blur thin strokes

    do_background_correction: bool = True
    background_kernel_frac: float = 0.06   # bigger = handles bigger stains

    do_contrast: bool = True
    clahe_clip_limit: float = 2.5
    clahe_tile_size: int = 8

    do_deskew: bool = True
    max_skew_degrees: float = 15.0

    binarize_method: str = "sauvola"  # "sauvola" or "otsu"
    sauvola_window: int = 51          # odd number; area used to decide each pixel
    sauvola_k: float = 0.15           # higher = more aggressive (thinner text)

    do_remove_specks: bool = True
    min_speck_area: int = 6           # keep small! Tamil/Kannada dots & marks are tiny


@dataclass
class PreprocessResult:
    """What preprocess() gives back."""

    gray_clean: np.ndarray                 # cleaned grayscale, NOT binarized
    binary: np.ndarray                     # black (0) text on white (255)
    steps: dict[str, np.ndarray] = field(default_factory=dict)   # for visualization
    detected_skew_angle: float = 0.0       # degrees; + means the text was tilted counter-clockwise


# ---------------------------------------------------------------- small helpers
def to_array(image: Image.Image | np.ndarray) -> np.ndarray:
    """Accept a PIL image or numpy array and return a uint8 numpy array."""
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _odd(n: int) -> int:
    """Force a number to be odd (many OpenCV/skimage functions require this)."""
    n = int(n)
    return n if n % 2 == 1 else n + 1


# ------------------------------------------------------------------- the stages
def resize_to_target(img: np.ndarray, target_long_side: int = 2000,
                     max_long_side: int = 2600) -> np.ndarray:
    """Upscale small images (cubic) and shrink huge ones (area averaging)."""
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side < target_long_side:
        scale, interp = target_long_side / long_side, cv2.INTER_CUBIC
    elif long_side > max_long_side:
        scale, interp = max_long_side / long_side, cv2.INTER_AREA
    else:
        return img
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)


def limit_working_size(gray: np.ndarray, max_pixels: float = 6.0e6) -> np.ndarray:
    """Safety net: shrink any image that is too big to process comfortably.

    Every stage keeps a few copies of the image in float32, so peak memory is
    roughly (number of copies) x pixels x 4 bytes. A low-RAM laptop can run out
    of memory on a 12 MP scan. 6 MP is plenty for OCR.
    """
    h, w = gray.shape[:2]
    if h * w <= max_pixels:
        return gray
    scale = (max_pixels / (h * w)) ** 0.5
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def preview(arr: np.ndarray, max_side: int = 700) -> np.ndarray:
    """Small copy used for the UI. Keeps memory low: previews are NOT full size."""
    h, w = arr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale >= 1.0:
        return arr
    return cv2.resize(arr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Colour -> gray. If it is already gray, return it unchanged."""
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def fix_polarity(gray: np.ndarray) -> np.ndarray:
    """If the page is mostly dark (light text on dark), invert so text is dark."""
    return 255 - gray if np.median(gray) < 90 else gray


def denoise(gray: np.ndarray, strength: int = 10) -> np.ndarray:
    """Non-local-means denoising: removes grain but keeps stroke edges sharp."""
    return cv2.fastNlMeansDenoising(gray, None, h=strength,
                                    templateWindowSize=7, searchWindowSize=21)


def correct_background(gray: np.ndarray, kernel_frac: float = 0.06) -> np.ndarray:
    """Remove shadows, stains and yellowed paper.

    Idea: a morphological "close" with a big kernel erases the dark ink, leaving
    only an estimate of the page background (paper + shadows). Dividing the
    image by that background flattens the lighting: paper -> white, ink -> dark.
    We work on a 4x smaller copy because it is much faster and the background
    changes slowly anyway.
    """
    h, w = gray.shape
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    k = max(3, _odd(min(small.shape) * kernel_frac))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    background = cv2.GaussianBlur(background, (0, 0), sigmaX=k / 2)
    background = cv2.resize(background, (w, h), interpolation=cv2.INTER_LINEAR)
    background = np.maximum(background, 1)  # avoid dividing by zero
    return cv2.divide(gray, background, scale=255)


def enhance_contrast(gray: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """CLAHE: boosts contrast locally, so faint ink becomes darker."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    return clahe.apply(gray)


def estimate_skew_angle(gray: np.ndarray, max_angle: float = 15.0) -> float:
    """Find how tilted the text lines are (degrees, + = counter-clockwise tilt).

    Method (projection profile): try many rotation angles on a small copy of
    the ink mask. When text lines are perfectly horizontal, the row-by-row ink
    counts alternate sharply between "text row" and "gap row" -> high variance.
    The angle with the highest variance wins.
    (We use this instead of minAreaRect because that one is fooled by page
    borders and scattered ink on manuscripts.)
    """
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h, w = ink.shape
    scale = min(1.0, 800 / max(h, w))
    small = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if cv2.countNonZero(small) < 50:
        return 0.0  # basically blank page, nothing to measure

    sh, sw = small.shape
    center = (sw / 2, sh / 2)

    def score(angle: float) -> float:
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(small, matrix, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0)
        return float(np.var(rotated.sum(axis=1, dtype=np.float64)))

    # 1) coarse search every 1 degree, 2) fine search every 0.1 degree
    coarse = np.arange(-max_angle, max_angle + 1e-9, 1.0)
    best = float(coarse[int(np.argmax([score(a) for a in coarse]))])
    fine = np.arange(best - 1.0, best + 1.0 + 1e-9, 0.1)
    fine = fine[(fine >= -max_angle) & (fine <= max_angle)]
    best = float(fine[int(np.argmax([score(a) for a in fine]))])

    return -best  # `best` is the straightening rotation; the skew is its opposite


def rotate_image(img: np.ndarray, angle: float, border_value: int = 255) -> np.ndarray:
    """Rotate counter-clockwise by `angle` degrees, enlarging the canvas so nothing is cut off."""
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    matrix[0, 2] += new_w / 2 - w / 2
    matrix[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(img, matrix, (new_w, new_h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)


def deskew(gray: np.ndarray, max_angle: float = 15.0) -> tuple[np.ndarray, float]:
    """Straighten the page. Returns (straightened_image, detected_skew_angle)."""
    skew = estimate_skew_angle(gray, max_angle)
    if abs(skew) < 0.2:          # too small to matter; avoid needless blurring
        return gray, skew
    return rotate_image(gray, -skew), skew


def _otsu(gray: np.ndarray) -> np.ndarray:
    """Global threshold - cheap on memory, the fallback if Sauvola cannot run."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def sauvola_threshold(gray: np.ndarray, window: int = 51, k: float = 0.2,
                      max_side: int = 1200) -> np.ndarray:
    """Sauvola threshold map, computed with OpenCV box filters (memory friendly).

    Formula:  T = mean * (1 + k * (std / R - 1)),  R = 128
    `mean` and `std` come from local window statistics. scikit-image does the
    same maths but allocates several float64 copies of the WHOLE image, which
    can exhaust memory on a big scan. We use float32 box filters instead, and
    compute the threshold on a reduced copy: the threshold map is smooth, so
    upscaling it changes almost nothing but cuts memory use by 4-10x.
    """
    h, w = gray.shape
    scale = min(1.0, max_side / max(h, w))
    small = gray if scale >= 1.0 else cv2.resize(
        gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    data = small.astype(np.float32)
    size = max(3, _odd(round(window * min(1.0, scale))))
    ksize = (size, size)

    mean = cv2.boxFilter(data, -1, ksize, normalize=True, borderType=cv2.BORDER_REPLICATE)
    mean_sq = cv2.boxFilter(data * data, -1, ksize, normalize=True,
                            borderType=cv2.BORDER_REPLICATE)
    variance = mean_sq - mean * mean
    np.maximum(variance, 0, out=variance)          # avoid tiny negative values
    std = np.sqrt(variance, out=variance)          # reuse the same buffer
    threshold = mean * (1.0 + k * (std / 128.0 - 1.0))

    if scale < 1.0:
        threshold = cv2.resize(threshold, (w, h), interpolation=cv2.INTER_LINEAR)
    return threshold


def binarize(gray: np.ndarray, method: str = "sauvola", window: int = 51, k: float = 0.2,
             max_threshold_side: int = 1200) -> np.ndarray:
    """Turn gray into pure black (0) and white (255).

    Sauvola decides the threshold separately for every small neighbourhood, so
    it copes with uneven ink and paper. Otsu uses one global threshold (fast
    fallback for clean images, and the fallback if memory runs out).
    """
    if method == "otsu":
        return _otsu(gray)
    try:
        threshold = sauvola_threshold(gray, window, k, max_threshold_side)
    except MemoryError:
        # Never crash the whole app because of one stage: degrade to Otsu and
        # let the pipeline continue with a usable (if cruder) binary image.
        return _otsu(gray)
    threshold_u8 = np.clip(threshold, 0, 255).astype(np.uint8)
    # cv2.compare writes 0/255 directly - no extra bool mask array needed.
    return cv2.compare(gray, threshold_u8, cv2.CMP_GT)


def remove_specks(binary: np.ndarray, min_area: int = 6) -> np.ndarray:
    """Erase tiny black blobs (dust). Keep min_area small to protect dots/diacritics."""
    if min_area <= 1:
        return binary
    ink = (binary == 0).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    too_small = stats[:, cv2.CC_STAT_AREA] < min_area
    too_small[0] = False                      # label 0 is the background
    cleaned = binary.copy()
    cleaned[too_small[labels]] = 255
    return cleaned


# ------------------------------------------------------------ the full pipeline
def preprocess(image: Image.Image | np.ndarray,
               options: PreprocessOptions | None = None) -> PreprocessResult:
    """Run the whole preprocessing pipeline and return both outputs + all steps.

    Memory note: the working image is capped at `max_working_pixels`. The
    `steps` dict stores only small PREVIEWS (max 700 px) because it exists for
    the UI, not for OCR - full-size copies of 8 stages would use hundreds of MB.
    """
    opts = options or PreprocessOptions()
    steps: dict[str, np.ndarray] = {}

    img = to_array(image)
    if opts.do_resize:
        img = resize_to_target(img, opts.target_long_side, opts.max_long_side)
    steps["1. Resized"] = preview(img)

    gray = to_grayscale(img)
    del img                                    # release the RGB buffer early
    if opts.auto_invert:
        gray = fix_polarity(gray)
    gray = limit_working_size(gray, opts.max_working_pixels)
    steps["2. Grayscale"] = preview(gray)

    if opts.do_denoise:
        gray = denoise(gray, opts.denoise_strength)
        steps["3. Denoised"] = preview(gray)

    if opts.do_background_correction:
        gray = correct_background(gray, opts.background_kernel_frac)
        steps["4. Background corrected"] = preview(gray)

    if opts.do_contrast:
        gray = enhance_contrast(gray, opts.clahe_clip_limit, opts.clahe_tile_size)
        steps["5. Contrast (CLAHE)"] = preview(gray)

    skew = 0.0
    if opts.do_deskew:
        gray, skew = deskew(gray, opts.max_skew_degrees)
        steps["6. Deskewed"] = preview(gray)
    gray_clean = gray

    binary = binarize(gray_clean, opts.binarize_method, opts.sauvola_window, opts.sauvola_k)
    steps["7. Binarized"] = preview(binary)

    if opts.do_remove_specks:
        binary = remove_specks(binary, opts.min_speck_area)
        steps["8. Specks removed"] = preview(binary)

    return PreprocessResult(gray_clean=gray_clean, binary=binary, steps=steps,
                            detected_skew_angle=skew)
