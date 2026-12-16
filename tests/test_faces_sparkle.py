"""Face likeness flags, face-crop selection, and the Gemini sparkle check.

The face models are never downloaded here: detection is stubbed, and the
geometry, slot rules and flag logic are tested on their own.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from studio import faces as F
from studio import quality as Q


def _face(x=100, y=100, w=200, h=300, turn=0.0) -> F.Face:
    return F.Face(np.array([x, y, w, h] + [0] * 10 + [0.9], dtype=np.float32), turn)


def test_crop_box_geometry_and_limits() -> None:
    # 1.9 x 300 = 570 px square, centred 45 px below the face centre, inside the frame.
    assert F.crop_box(_face(), 1000, 1000) == (0, 10, 570, 580)
    left, top, right, bottom = F.crop_box(_face(x=400, y=400), 1200, 1200)
    assert right - left == 570 and (top + bottom) / 2 == pytest.approx(400 + 150 + 45, abs=1)
    assert F.crop_box(_face(h=200), 1000, 1000) is None  # 380 px: too small to train on
    assert F.crop_box(_face(h=700), 900, 600) == (0, 0, 600, 600)  # frame-filling face


def test_likeness_flags_only_frontal_mismatches() -> None:
    assert F.Likeness(0.25).flagged
    assert not F.Likeness(0.25, turned=True).flagged  # profiles score low anyway
    assert not F.Likeness(0.70).flagged and not F.Likeness(None).flagged


def test_detect_drops_background_faces(monkeypatch) -> None:
    # A 30 px portrait on the wall of a 1000 px shot is not the subject's face.
    class Det:
        def setInputSize(self, size):
            pass

        def detect(self, img):
            row = lambda h: np.array([10, 10, h, h] + [0] * 10 + [0.9], dtype=np.float32)  # noqa: E731
            return 1, np.stack([row(30), row(90)])

    monkeypatch.setattr(F, "_models", lambda: (Det(), None))
    faces, _, _ = F.detect(np.zeros((1000, 800, 3), dtype=np.uint8))
    assert [f.box[3] for f in faces] == [90]


def test_check_shots_never_raises(monkeypatch, tmp_path: Path) -> None:
    def boom(*a, **k):
        raise RuntimeError("no cv2")

    monkeypatch.setattr(F, "reference_embedding", boom)
    assert F.check_shots([tmp_path / "r.png"], [tmp_path / "s.png"]) == {}


def test_face_crop_slots(monkeypatch, tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    turns, srcs = {}, []
    for i in range(30):
        p = tmp_path / ("smiling" if i % 2 else "plain") / f"{i:02d}.png"
        p.parent.mkdir(exist_ok=True)
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(p)
        turns[p] = 0.5 if i < 10 else 0.0  # ten turned heads, six may be kept
        srcs.append(p)

    def fake_crop(p):
        return Image.open(p).resize((700, 700)), _face(turn=turns[p])

    monkeypatch.setattr(F, "face_crop", fake_crop)
    out = tmp_path / "out"
    out.mkdir()
    written, found = F.write_face_crops(srcs, out, hint=lambda p: p.parent.name)
    assert found == 30 and len(written) == F.FACE_SET_SIZE
    assert all(w.name.startswith(F.CROP_PREFIX) for w in written)
    stems = {w.stem.removeprefix(F.CROP_PREFIX) for w in written}
    assert sum(int(s) < 10 for s in stems) <= F.MAX_TURNED + 4  # turned: 6 slots + fill


def _with_star(size: int = 768, star: bool = True, grain: float = 2.0) -> Image.Image:
    rng = np.random.default_rng(1)
    ramp = np.linspace(90, 140, size)[None, :]  # a smooth backdrop, like a photo's
    arr = ramp + rng.normal(0, grain, (size, size))
    if star:  # Gemini's soft four-point star, 6% of the side, 7% in from the corner
        n = int(size * 0.06)
        y, x = np.mgrid[-1:1:complex(0, n), -1:1:complex(0, n)]
        mask = np.zeros((size, size), np.uint8)
        c = size - int(size * 0.07)
        mask[c - n // 2:c - n // 2 + n, c - n // 2:c - n // 2 + n] = 255 * (
            (np.abs(x) ** (2 / 3) + np.abs(y) ** (2 / 3)) <= 1)
        alpha = np.asarray(Image.fromarray(mask).filter(ImageFilter.GaussianBlur(2))) / 255
        arr = arr * (1 - alpha) + 245 * alpha
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8)).convert("RGB")


def test_sparkle_detects_the_star(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    marked, clean, grainy = tmp_path / "m.png", tmp_path / "c.png", tmp_path / "g.png"
    _with_star().save(marked)
    _with_star(star=False).save(clean)
    _with_star(star=False, grain=30).save(grainy)  # texture must not look like a star
    assert Q.sparkle(marked) >= Q.SPARKLE > max(Q.sparkle(clean), Q.sparkle(grainy))
    assert "Gemini sparkle mark" in Q.composition_flags(marked)
    assert "Gemini sparkle mark" not in Q.composition_flags(clean)


def test_quick_build_unticks_a_drifted_face(monkeypatch, tmp_path: Path) -> None:
    import app
    from studio import pipeline
    from studio.shotplan import Shot

    shot = tmp_path / "angle-front.png"
    Image.new("RGB", (32, 32)).save(shot)
    g = pipeline.GenResult(shot=Shot(id="angle-front", kind="angle", local_prompt="x",
                                     cloud_prompt="x"), path=shot, seed=1)
    start = pipeline.BuildStart(run_dir=tmp_path, reports=[], refs=[], results=[g])
    monkeypatch.setattr(app, "_LIKENESS", {(str(shot), shot.stat().st_mtime): F.Likeness(0.2)})
    rows, keep = app._quick_rows(start)
    assert keep == [] and "face may differ" in rows[0][2]
    assert "angle-front" in app._quick_note(start)


def test_face_check_is_for_characters_only(monkeypatch, tmp_path: Path) -> None:
    import app
    from studio import user_config

    shot = tmp_path / "s.png"
    Image.new("RGB", (32, 32)).save(shot)
    monkeypatch.setattr(F, "check_shots", lambda refs, shots: {shot: F.Likeness(0.1)})
    user_config.set_dataset_type("concept")
    assert app._check_likeness([shot], [shot]) == []  # a watch has no face to drift
    user_config.set_dataset_type("character")
    assert app._check_likeness([shot], [shot]) == [shot]


def test_caption_tab_face_crops_join_the_selection(tmp_path: Path, monkeypatch) -> None:
    """③'s button writes crops next to the images and selects them for captioning;
    ④'s 'Only face crops' picks just those."""
    import app

    for n in ("a.png", "b.png"):
        Image.new("RGB", (64, 64)).save(tmp_path / n)

    def fake_write(images, folder, hint):
        out = folder / f"{F.CROP_PREFIX}a.png"
        Image.new("RGB", (64, 64)).save(out)
        return [out], 1

    monkeypatch.setattr(F, "write_face_crops", fake_write)
    rows, _, picker, note = app.do_face_crops(str(tmp_path), ["a.png"])
    assert picker.value == ["a.png", "face-a.png"]
    assert "Wrote 1 face crop" in note and "keep them mixed in" in note
    assert app._pick_face_crops(rows).value == ["face-a.png"]
