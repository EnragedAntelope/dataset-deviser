"""0.23.0: lessons from a long run of character LoRAs (trainer presets, captions, shot plan)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from studio import captioner as C
from studio.quality import composition_flags, tone
from studio.shotplan import plan_for_type
from studio.trainer_configs import TRAINER_MODELS, TrainConfig, render_aitoolkit_yaml


@pytest.mark.parametrize("raw, expected", [
    ("Ann stands in a field, a photograph, not a render or black-and-white.",
     "Ann stands in a field, a photograph."),
    ("A close-up of Ann, rather than an illustration, in soft light.",
     "A close-up of Ann, in soft light."),
    ("A close-up of Ann's face. She wears no visible clothing in the frame. Soft light.",
     "A close-up of Ann's face. Soft light."),
    ("A head-and-shoulders shot of Ann with no visible clothing, warm light.",
     "A head-and-shoulders shot of Ann, warm light."),
    # Real descriptions stay: only media and clothing are anchored.
    ("Ann is not smiling, drawing a portrait at a desk.",
     "Ann is not smiling, drawing a portrait at a desk."),
])
def test_strip_absences(raw: str, expected: str) -> None:
    assert C.strip_absences(raw) == expected


def test_prose_captions_lose_the_absence_but_tags_are_untouched() -> None:
    prose = C.finalize_caption("Ann sits, not a painting.", "ann", "Ann", C.SUBJECT_ALIASES)
    assert prose == "ann sits."
    assert C.finalize_caption("1girl, not a painting", "ann", "Ann", [], style="tags") \
        == "ann, 1girl, not a painting"


def _save(path: Path, rgb: np.ndarray) -> Path:
    Image.fromarray(rgb.astype(np.uint8)).save(path)
    return path


def test_tone_reads_grey_sepia_and_a_colour_subject_on_a_grey_backdrop(tmp_path: Path) -> None:
    grad = np.tile(np.linspace(0, 255, 64), (64, 1))
    grey = _save(tmp_path / "g.png", np.stack([grad] * 3, -1))
    # A lightly warm-toned print; a strong sepia reads as colour (documented miss).
    sepia = _save(tmp_path / "s.png", np.stack([grad * 1.0, grad * 0.985, grad * 0.955], -1))
    # Mostly flat grey with a small red subject: its mean spread is low, its p95 is not.
    backdrop = np.full((64, 64, 3), 128.0)
    backdrop[20:44, 24:40] = (200, 60, 50)
    colour = _save(tmp_path / "c.png", backdrop)
    assert tone(grey) == "black and white"
    assert tone(sepia) == "sepia"
    assert tone(colour) == "colour"
    assert "black and white" in composition_flags(grey)
    assert C.tone_sentence(grey, "ann sits") == "The image is black and white."
    assert C.tone_sentence(grey, "ann sits, a monochrome photo") == ""
    assert C.tone_sentence(colour, "ann sits") == ""


def test_krea2_aitoolkit_preset_renders_the_tested_recipe(tmp_path: Path) -> None:
    preset = next(p for p in TRAINER_MODELS["ai-toolkit"] if p.key == "krea")
    cfg = TrainConfig(trainer="ai-toolkit", model=preset, dataset_dir=tmp_path, trigger="ann",
                      rank=preset.rank, alpha=preset.alpha, lr=preset.lr, n_images=24)
    proc = yaml.safe_load(render_aitoolkit_yaml(cfg))["config"]["process"][0]
    assert proc["trigger_word"] == "ann"
    assert proc["network"]["linear"] == 32 and proc["train"]["lr"] == 2e-4
    assert proc["train"]["ema_config"] == {"use_ema": True, "ema_decay": 0.99}
    assert proc["train"]["cache_text_embeddings"] is True
    assert preset.target_steps == 2000
    # No trigger: no trigger_word key at all.
    bare = yaml.safe_load(render_aitoolkit_yaml(cfg.model_copy(update={"trigger": ""})))
    assert "trigger_word" not in bare["config"]["process"][0]


def test_finish_exports_around_a_refused_image(tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    from studio import pipeline
    from studio.preprocess import PreprocessReport

    imgs = []
    for name in ("a.png", "b.png"):
        Image.new("RGB", (64, 64), (200, 60, 50)).save(tmp_path / name)
        imgs.append(tmp_path / name)
    report = PreprocessReport(source=imgs[0], output=imgs[0], original_size=(64, 64),
                              final_size=(64, 64), restored=False, reason="ok")
    start = pipeline.BuildStart(tmp_path, [report], [imgs[0]], [])

    def one_refused(images, key, *a, on_item=None, **kw):
        on_item(images[0], "ann, standing")
        raise C.CaptionFailures("1 image(s) failed: b.png (refused)", [(images[0], "ann, standing")])

    monkeypatch.setattr(C, "caption_images", one_refused)
    lines: list[str] = []
    ds, _ = pipeline.build_finish(start, imgs, name="Ann", trigger="ann", captioner="gemini-flash",
                                  output_root=tmp_path / "out", progress=lines.append)
    assert (ds / "01.txt").read_text(encoding="utf-8") == "ann, standing"
    assert not (ds / "02.png").exists()
    assert any("b.png" in line for line in lines)


def test_the_character_plan_has_a_calm_front_close_up() -> None:
    shots = {s.id: s for s in plan_for_type("character", "Ann")}
    assert len(shots) == 24
    assert "emotion-neutral" in shots and "emotion-surprised" not in shots
    assert "facing the camera" in shots["emotion-neutral"].local_prompt
