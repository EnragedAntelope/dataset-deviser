"""Attention-only training, the MOSS / MiniMax-H3 presets and the OneTrainer target."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from PIL import Image

from studio.trainer_configs import (
    TRAINER_MODELS,
    TrainConfig,
    musubi_command,
    render_aitoolkit_yaml,
    render_onetrainer_json,
    write_configs,
)


def _preset(trainer: str, key: str):
    return next(p for p in TRAINER_MODELS[trainer] if p.key == key)


def _cfg(trainer: str, key: str, **kw) -> TrainConfig:
    p = _preset(trainer, key)
    return TrainConfig(trainer=trainer, model=p, dataset_dir=Path("/d"), trigger="mara",
                       rank=p.rank, alpha=p.alpha, lr=p.lr, n_images=20, **kw)


def _network(cfg: TrainConfig) -> dict:
    return yaml.safe_load(render_aitoolkit_yaml(cfg))["config"]["process"][0]["network"]


def test_attention_only_is_off_by_default_and_filters_when_on() -> None:
    assert "network_kwargs" not in _network(_cfg("ai-toolkit", "krea"))
    kw = _network(_cfg("ai-toolkit", "krea", attn_only=True))["network_kwargs"]
    assert kw == {"only_if_contains": ["attn"], "ignore_if_contains": ["txtfusion"]}
    assert _network(_cfg("ai-toolkit", "zimage", attn_only=True))["network_kwargs"] == {
        "only_if_contains": ["attention"]}


def test_attention_only_keeps_a_presets_own_exclusions() -> None:
    # MOSS offers no attention-only filter, and its own block-22 exclusion always stays.
    for attn in (False, True):
        assert _network(_cfg("ai-toolkit", "moss", attn_only=attn))["network_kwargs"] == {
            "ignore_if_contains": ["layers.22."]}


def test_musubi_attention_only_args() -> None:
    def args(key, attn):
        cmd = musubi_command("", Path("/d/dataset.toml"), _cfg("musubi", key, attn_only=attn),
                             Path("/d/p.txt"))
        return [ln.strip() for ln in cmd.splitlines() if "--network_args" in ln]

    assert args("krea2", False) == []
    (krea,) = args("krea2", True)
    assert r"'.*\.mlp\..*'" in krea and r"'txtfusion\..*'" in krea and "include" not in krea
    (qwen,) = args("qwen-image", True)
    assert qwen == (r"""--network_args "exclude_patterns=['.*']" """
                    r""""include_patterns=['.*\.attn\..*']" """ + "\\")
    assert args("flux2", True) == []  # fused single blocks: not offered


def test_moss_and_h3_presets() -> None:
    moss = yaml.safe_load(render_aitoolkit_yaml(_cfg("ai-toolkit", "moss")))
    proc = moss["config"]["process"][0]
    assert proc["model"]["arch"] == "moss_image" and proc["train"]["timestep_type"] == "shift"
    assert proc["sample"]["sample_steps"] == 50 and proc["sample"]["guidance_scale"] == 3
    h3 = yaml.safe_load(render_aitoolkit_yaml(_cfg("ai-toolkit", "h3")))["config"]["process"][0]
    assert h3["model"]["assistant_lora_path"].startswith("ostris/minimax_h3_training_adapter/")
    assert h3["network"]["linear"] == 32 and h3["train"]["cache_text_embeddings"] is True
    assert "sharpened" in _preset("ai-toolkit", "moss").note


def test_onetrainer_config(tmp_path: Path) -> None:
    for i in range(4):
        Image.new("RGB", (64, 64)).save(tmp_path / f"{i:02d}.png")
    p = _preset("onetrainer", "krea2")
    cfg = TrainConfig(trainer="onetrainer", model=p, dataset_dir=tmp_path, name="mara",
                      trigger="mara", resolution=512, rank=16, alpha=1, lr=3e-4,
                      batch_size=2, epochs=12, num_repeats=5)
    written, command = write_configs(cfg)
    assert written[0].name == "onetrainer.json" and "scripts/train.py --config-path" in command
    data = json.loads(written[0].read_text())
    assert data["model_type"] == "KREA_2" and data["compile"] is False
    assert data["concepts"][0]["balancing"] == 5.0 and data["concepts"][0]["path"] == str(tmp_path)
    assert data["layer_filter_preset"] == "attn-mlp" and len(data["samples"]) == 8
    assert "Krea 2 Turbo" in written[2].read_text(encoding="utf-8")  # validation.md
    attn = json.loads(render_onetrainer_json(cfg.model_copy(update={"attn_only": True})))
    assert attn["layer_filter_preset"] == "attn-only" and attn["quantization"]["layer_filter"] == "attn"
