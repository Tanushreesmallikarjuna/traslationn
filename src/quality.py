"""Step 1.5 - Image quality check.

Tells the user (and the report) up front whether a photo can possibly produce
good OCR. This exists because a 478x419 WhatsApp photo can be "accepted" by the
app and still be hopeless: OCR returned 20 characters, language ID had almost
nothing to analyse, and the translation was meaningless.

Three cheap, explainable measures:
  * resolution   - short side in pixels
  * sharpness    - variance of the Laplacian (standard blur detector)
  * contrast     - standard deviation of brightness
Sharpness is measured on a fixed-size copy (short side 600 px) so that a high
resolution photo does not automatically look "sharper".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

SHORT_SIDE_GOOD = 1000      # px, comfortably above the OCR minimum
SHORT_SIDE_MIN = 600        # px, below this OCR degrades badly
SHARPNESS_GOOD = 120.0      # Laplacian variance on a 600 px normalised copy
SHARPNESS_MIN = 45.0
CONTRAST_MIN = 18.0         # std of brightness; lower means washed out / faded


@dataclass
class ImageQuality:
    width: int
    height: int
    short_side: int
    megapixels: float
    sharpness: float
    contrast: float
    rating: str                          # "good" | "fair" | "poor"
    issues: list[str] = field(default_factory=list)
    tips: list[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return self.rating != "poor"

    def as_row(self) -> dict[str, str]:
        return {
            "Resolution": f"{self.width} x {self.height} px ({self.megapixels:.1f} MP)",
            "Sharpness": f"{self.sharpness:.0f}",
            "Contrast": f"{self.contrast:.0f}",
            "Verdict": self.rating.upper(),
        }


def _to_gray(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        arr = np.array(image.convert("RGB"))
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    arr = np.asarray(image)
    if arr.ndim == 3:
        return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    return arr


def assess_image_quality(image: Image.Image | np.ndarray) -> ImageQuality:
    """Measure resolution, sharpness and contrast, then explain the result."""
    gray = _to_gray(image)
    h, w = gray.shape[:2]
    short_side = min(h, w)

    # Normalise size before measuring sharpness, so the number is comparable
    scale = 600 / short_side if short_side else 1.0
    sample = gray if abs(scale - 1.0) < 0.01 else cv2.resize(
        gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sharpness = float(cv2.Laplacian(sample, cv2.CV_64F).var())
    contrast = float(sample.std())

    issues: list[str] = []
    tips: list[str] = []
    poor = False
    fair = False

    if short_side < SHORT_SIDE_MIN:
        poor = True
        issues.append(f"Too small: {w}x{h} px (short side under {SHORT_SIDE_MIN} px).")
        tips.append("Re-take the photo with the page filling the frame, or scan at 300 DPI.")
        tips.append("Avoid sending the image through WhatsApp: it compresses and shrinks photos.")
    elif short_side < SHORT_SIDE_GOOD:
        fair = True
        issues.append(f"Modest resolution: {w}x{h} px. OCR quality will be limited.")
        tips.append(f"Aim for a short side of at least {SHORT_SIDE_GOOD} px.")

    if sharpness < SHARPNESS_MIN:
        poor = True
        issues.append("Blurry or out of focus.")
        tips.append("Hold the phone steady, tap to focus on the writing, and use good light.")
    elif sharpness < SHARPNESS_GOOD:
        fair = True
        issues.append("Slightly soft focus.")
        tips.append("Rest the phone on a surface or brace your elbows to reduce shake.")

    if contrast < CONTRAST_MIN:
        fair = True
        issues.append("Very low contrast (faded ink or flat lighting).")
        tips.append("Increase contrast in preprocessing, or re-photograph with side lighting.")

    rating = "poor" if poor else ("fair" if fair else "good")
    if rating == "good":
        tips.append("Image quality looks good for OCR.")

    return ImageQuality(width=w, height=h, short_side=short_side,
                        megapixels=round(w * h / 1e6, 2), sharpness=round(sharpness, 1),
                        contrast=round(contrast, 1), rating=rating,
                        issues=issues, tips=tips)
