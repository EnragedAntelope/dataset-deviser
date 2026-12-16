"""Advisory image-quality checks.

Cheap, numpy-only estimates used to *label* shots in the curate/export views —
never to delete or block them:

- **sharpness** (variance of the Laplacian) -> "blurry"
- **exposure/contrast** (mean and spread of luminance) -> "dark"/"bright"/"low contrast"
- **tone** (channel spread) -> "black and white"/"sepia"

These are honest heuristics, not a semantic framing model: they catch the common
"something's off with this shot" cases without a heavy dependency. Semantic
framing (face/bust/body/back) would need a detector and is intentionally left out.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from studio.config import settings

# 3x3 discrete Laplacian; high response on edges, so a focused image has a much
# higher variance of the filtered signal than a blurred one.
_LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)


def _convolve3x3(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Valid-region 3x3 convolution using shifted slices (no scipy)."""
    out = np.zeros(
        (gray.shape[0] - 2, gray.shape[1] - 2), dtype=np.float64
    )
    for dy in range(3):
        for dx in range(3):
            k = kernel[dy, dx]
            if k:
                out += k * gray[dy : dy + out.shape[0], dx : dx + out.shape[1]]
    return out


def sharpness(path: Path) -> float:
    """Variance of the Laplacian of the grayscale image. Higher = sharper."""
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L"), dtype=np.float64)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    return float(_convolve3x3(gray, _LAPLACIAN).var())


def is_blurry(path: Path, threshold: float | None = None) -> tuple[bool, float]:
    """Return (blurry?, score). Uses the configured threshold when none given."""
    thr = settings.sharpness_blur_threshold if threshold is None else threshold
    score = sharpness(path)
    return score < thr, score


def exposure(path: Path) -> tuple[float, float]:
    """(mean luminance, luminance std) on 0-255. Low mean = dark, low std = flat."""
    with Image.open(path) as im:
        gray = np.asarray(im.convert("L"), dtype=np.float64)
    return float(gray.mean()), float(gray.std())


# |R-G| + |G-B| per pixel on a 96 px copy: an image is mono when even its 95th
# percentile stays under MONO_SPREAD. The percentile, not the mean: a colourful
# subject on a big grey studio backdrop averages under 12 (31 of 181 real shots
# did), while its p95 never fell below 21. Mean R-B then splits warm/tinted mono
# (sepia) from neutral grey. Strong sepia reads as colour and is missed (safe side).
MONO_SPREAD = 12
SEPIA_WARM = 5


def tone(path: Path) -> str:
    """"colour", "black and white" or "sepia"."""
    with Image.open(path) as im:
        im.draft("RGB", (256, 256))  # JPEG: decode at reduced size, it's only 96 px
        a = np.asarray(im.convert("RGB").resize((96, 96)), dtype=np.float32)
    spread = np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2])
    if np.percentile(spread, 95) >= MONO_SPREAD:
        return "colour"
    return "sepia" if abs(float((a[..., 0] - a[..., 2]).mean())) >= SEPIA_WARM else "black and white"


def composition_flags(path: Path) -> list[str]:
    """Advisory exposure/contrast labels for a shot (empty = nothing notable).

    Thresholds are tunable via `LDS_DARK_LUMA_THRESHOLD` / `LDS_BRIGHT_LUMA_
    THRESHOLD` / `LDS_LOW_CONTRAST_THRESHOLD`.
    """
    mean, std = exposure(path)
    flags: list[str] = []
    if mean <= settings.dark_luma_threshold:
        flags.append("dark")
    elif mean >= settings.bright_luma_threshold:
        flags.append("bright")
    if std <= settings.low_contrast_threshold:
        flags.append("low contrast")
    if (t := tone(path)) != "colour":
        flags.append(t)  # in a colour set it teaches the trigger "sometimes grey"
    try:
        if sparkle(path) >= SPARKLE:
            flags.append("Gemini sparkle mark")
    except (ImportError, OSError):
        pass  # no cv2: the check is advisory
    return flags


# Gemini's visible watermark: a four-point star about 7% in from the bottom-right
# corner, 4-9% of the short side. A LoRA trained on it learns to draw it. Four
# known marked images scored 0.83-0.90; thousands of clean ones at most 0.79.
SPARKLE = 0.81


def _star(size: int) -> np.ndarray:
    r = size / 2
    y, x = np.mgrid[-r:r:complex(0, size), -r:r:complex(0, size)]
    t = ((np.abs(x / r) ** (2 / 3) + np.abs(y / r) ** (2 / 3)) <= 1).astype(np.float32)
    return t - t.mean()


def sparkle(path: Path) -> float:
    """How strongly the bottom-right corner matches the sparkle (0-1)."""
    import cv2

    with Image.open(path) as im:
        im.draft("L", (768, 768))
        gray = im.convert("L")
        gray.thumbnail((768, 768), Image.Resampling.LANCZOS)
        img = np.asarray(gray, dtype=np.float32)
    h, w = img.shape
    side = int(min(h, w) * 0.15)
    corner = img[h - side:, w - side:]
    hp = corner - cv2.GaussianBlur(corner, (0, 0), 6)
    best = 0.0
    for size in range(max(5, int(min(h, w) * 0.04)), int(min(h, w) * 0.09), 3):
        if hp.shape[0] <= size or hp.shape[1] <= size:
            break
        r = cv2.matchTemplate(hp, _star(size), cv2.TM_CCOEFF_NORMED)
        k = np.ones((size, size), np.float32) / size / size
        o = size // 2
        m = cv2.filter2D(hp, -1, k)[o:o + r.shape[0], o:o + r.shape[1]]
        m2 = cv2.filter2D(hp * hp, -1, k)[o:o + r.shape[0], o:o + r.shape[1]]
        r[np.sqrt(np.maximum(m2 - m * m, 0)) < 4] = 0  # a flat patch matches anything
        best = max(best, float(r.max()))
    return best
