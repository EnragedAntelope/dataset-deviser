"""Face likeness and face crops (advisory, local, CPU): OpenCV's YuNet + SFace.

- **Likeness** - cosine similarity between a shot's face and the reference's face
  (SFace embeddings). Used to flag a generated shot whose face drifted. Advisory:
  it never removes anything, and a shot with no detectable face (back view,
  far-away figure) gets no score rather than a bad one.
- **Face crops** - a square head-and-shoulders crop around each face, for a
  likeness-focused training set (a set of good face crops beat the full set in a
  2026-12 likeness test, when there were at least 16 of them).

Both models are small ONNX files from the OpenCV model zoo (YuNet MIT, SFace
Apache-2.0), downloaded once from Hugging Face on first use. cv2 is imported
lazily: the app starts without it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# SFace's published cosine threshold for "same person" (OpenCV model zoo).
SAME_PERSON = 0.363
DETECT_MAX_SIDE = 1280  # detect on a copy this size; faces stay well over 112 px
# A head turned this far (nose offset from the eye midpoint, in eye distances)
# is a three-quarter or profile view: SFace scores drop there, so no flag.
TURNED = 0.3
# Faces under this share of the image height are background faces (a portrait
# on the wall, a passer-by): measured at 1.6-2.0%, against 6.9% for the smallest
# subject face in a full-body shot. Scoring one flagged a good shot.
MIN_FACE_HEIGHT = 0.04

# Face-crop geometry (from a tested face-set recipe): a square 1.9x the face
# box height, centred 0.15 face-heights below the face centre (takes in hair and
# chin). Crops are never upscaled; >= 640 px qualify, 512-639 px fill in.
CROP_SCALE = 1.9
CROP_DROP = 0.15
CROP_GOOD = 640
CROP_MIN = 512
CROP_MAX = 1024


@dataclass
class Face:
    box: np.ndarray  # YuNet row in ORIGINAL image pixels: x, y, w, h, 5 landmarks, score
    turn: float  # signed nose offset from the eye midpoint, in eye distances

    @property
    def turned(self) -> bool:
        return abs(self.turn) >= TURNED


@lru_cache(maxsize=1)
def _models():
    import cv2
    from huggingface_hub import hf_hub_download

    # OpenCV 5 warns on every model load that the new graph engine ignores targets.
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
    det = hf_hub_download("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")
    rec = hf_hub_download("opencv/face_recognition_sface", "face_recognition_sface_2021dec.onnx")
    return (cv2.FaceDetectorYN.create(det, "", (320, 320), 0.7, 0.3, 50),
            cv2.FaceRecognizerSF.create(rec, ""))


def _load_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    return np.ascontiguousarray(rgb[:, :, ::-1])


def _small(bgr: np.ndarray) -> tuple[np.ndarray, float]:
    import cv2

    h, w = bgr.shape[:2]
    scale = min(1.0, DETECT_MAX_SIDE / max(h, w))
    if scale < 1.0:
        bgr = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    return bgr, scale


def _turn(row: np.ndarray) -> float:
    (rex, rey), (lex, ley), (nx, _ny) = row[4:6], row[6:8], row[8:10]
    eye = float(np.hypot(lex - rex, ley - rey)) or 1.0
    return float((nx - (rex + lex) / 2) / eye)


def detect(bgr: np.ndarray) -> tuple[list[Face], np.ndarray, float]:
    """Faces largest first, plus the detection copy and its scale (for embeddings)."""
    det, _ = _models()
    small, scale = _small(bgr)
    det.setInputSize((small.shape[1], small.shape[0]))
    _, rows = det.detect(small)
    faces = []
    for row in [] if rows is None else rows:
        full = row.copy()
        full[:14] /= scale
        if full[3] >= MIN_FACE_HEIGHT * bgr.shape[0]:
            faces.append(Face(full, _turn(row)))
    faces.sort(key=lambda f: -f.box[2] * f.box[3])
    return faces, small, scale


def _embed(small: np.ndarray, scale: float, face: Face) -> np.ndarray:
    _, rec = _models()
    row = face.box.copy()
    row[:14] *= scale
    feat = rec.feature(rec.alignCrop(small, row)).flatten()
    return feat / (np.linalg.norm(feat) or 1.0)


def embedding(path: Path) -> tuple[np.ndarray | None, Face | None]:
    """(unit embedding, face) of the largest face, or (None, None)."""
    faces, small, scale = detect(_load_bgr(path))
    if not faces:
        return None, None
    return _embed(small, scale, faces[0]), faces[0]


def reference_embedding(paths: list[Path]) -> np.ndarray | None:
    """Mean embedding of the references' faces (None if none has a face)."""
    feats = [f for f, _ in map(embedding, paths) if f is not None]
    if not feats:
        return None
    mean = np.mean(feats, axis=0)
    return mean / (np.linalg.norm(mean) or 1.0)


@dataclass
class Likeness:
    score: float | None  # cosine to the reference; None = no face found
    turned: bool = False

    @property
    def flagged(self) -> bool:
        """A frontal face that doesn't match. Turned heads score low anyway."""
        return self.score is not None and not self.turned and self.score < SAME_PERSON


def likeness(paths: list[Path], ref: np.ndarray) -> dict[Path, Likeness]:
    out = {}
    for p in paths:
        try:
            feat, face = embedding(p)
        except Exception:  # one unreadable image is no reason to drop the rest
            feat, face = None, None
        out[p] = (Likeness(float(feat @ ref), face.turned)
                  if feat is not None and face is not None else Likeness(None))
    return out


def check_shots(refs: list[Path], shots: list[Path]) -> dict[Path, Likeness]:
    """Likeness of each shot to the references; {} when it can't run.

    Advisory, so any failure (no cv2, offline, no face in the references) means
    no flags rather than an error in the middle of a generation.
    """
    try:
        ref = reference_embedding(refs[:4])
        return likeness(shots, ref) if ref is not None else {}
    except Exception:
        return {}


def crop_box(face: Face, width: int, height: int) -> tuple[int, int, int, int] | None:
    """The square crop around `face`, shifted to stay inside the image.

    A face filling the frame gets the largest square the image allows. None
    when that is under CROP_MIN px (too small to train on without upscaling).
    """
    x, y, w, h = face.box[:4]
    side = min(round(h * CROP_SCALE), width, height)
    if side < CROP_MIN:
        return None
    cx, cy = x + w / 2, y + h / 2 + h * CROP_DROP
    left = int(min(max(cx - side / 2, 0), width - side))
    top = int(min(max(cy - side / 2, 0), height - side))
    return left, top, left + side, top + side


def face_crop(path: Path) -> tuple[Image.Image, Face] | None:
    """The head-and-shoulders crop of the image's largest face, or None."""
    with Image.open(path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    faces, _, _ = detect(np.ascontiguousarray(np.asarray(img)[:, :, ::-1]))
    if not faces:
        return None
    box = crop_box(faces[0], img.width, img.height)
    if box is None:
        return None
    crop = img.crop(box)
    if crop.width > CROP_MAX:
        crop = crop.resize((CROP_MAX, CROP_MAX), Image.Resampling.LANCZOS)
    return crop, faces[0]


CROP_PREFIX = "face-"
FACE_SET_SIZE = 24  # crops kept; below FACE_SET_MIN the full set trains better
FACE_SET_MIN = 16
MAX_TURNED = 6  # slots for turned heads, then NEUTRAL_SLOTS for non-smiling faces
NEUTRAL_SLOTS = 8
_SMILE = ("smil", "grin", "laugh", "beam")


def _face_sharpness(crop: Image.Image) -> float:
    from studio.quality import _LAPLACIAN, _convolve3x3

    gray = np.asarray(crop.convert("L").resize((256, 256)), dtype=np.float64)
    return float(_convolve3x3(gray, _LAPLACIAN).var())


def _dhash(img: Image.Image) -> int:
    grey = np.asarray(img.convert("L").resize((9, 8), Image.Resampling.BILINEAR), dtype=np.int16)
    return int("".join("1" if b else "0" for b in (grey[:, 1:] > grey[:, :-1]).flatten()), 2)


def write_face_crops(images: list[Path], folder: Path,
                     hint=lambda p: p.stem) -> tuple[list[Path], int]:
    """Write the best face crops as `face-<stem>.png` into `folder`.

    One crop per source image (its largest face), near-duplicates dropped, at
    most FACE_SET_SIZE kept: up to MAX_TURNED turned heads, then NEUTRAL_SLOTS
    faces whose `hint` (caption or file name) doesn't say smiling, then the
    sharpest. Prefers crops >= CROP_GOOD px. Returns (written, qualified count).
    """
    from studio.dedupe import hamming

    found = []
    for p in images:
        if p.name.startswith(CROP_PREFIX):
            continue
        try:
            got = face_crop(p)
        except Exception:  # an unreadable image just yields no crop
            got = None
        if got:
            crop, face = got
            found.append((p, crop, face, _face_sharpness(crop), _dhash(crop)))
    # Big crops first, then sharp ones: that order decides who survives dedupe.
    found.sort(key=lambda t: (t[1].width < CROP_GOOD, -t[3]))
    kept = []
    for item in found:
        if all(hamming(item[4], k[4]) > 10 for k in kept):
            kept.append(item)
    chosen, rest = [], list(kept)
    for want, limit in ((lambda t: t[2].turned, MAX_TURNED),
                        (lambda t: not any(s in str(hint(t[0])).lower() for s in _SMILE),
                         NEUTRAL_SLOTS)):
        picks = [t for t in rest if want(t)][:limit]
        chosen += picks
        rest = [t for t in rest if t not in picks]
    chosen = (chosen + rest)[:FACE_SET_SIZE]
    written = []
    for p, crop, *_ in chosen:
        out = folder / f"{CROP_PREFIX}{p.stem}.png"
        crop.save(out)
        written.append(out)
    return written, len(found)
