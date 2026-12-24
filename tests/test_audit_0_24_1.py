"""Regression tests for the 0.24.1 audit: private data in shared copies and API calls,
and failures that were hidden or misreported."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image, PngImagePlugin

from studio import captioner as C
from studio import comfy_api, config, pipeline
from studio.config import Settings, api_image
from studio.engines import gemini
from studio.shotplan import Shot


def _png_with_text(path: Path) -> None:
    meta = PngImagePlugin.PngInfo()
    meta.add_text("prompt", "SECRET graph")
    meta.add_itxt("dd_source", "SECRET source name")
    Image.new("RGB", (32, 32), (10, 120, 200)).save(path, pnginfo=meta)


def _photo_with_gps(path: Path) -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # stored sideways
    exif.get_ifd(0x8825)[1] = "N"
    Image.new("RGB", (64, 32)).save(path, "JPEG", exif=exif)


# ---------- nothing private leaves the machine ----------

def test_api_image_sends_no_metadata_and_applies_rotation(tmp_path: Path) -> None:
    photo, png = tmp_path / "p.jpg", tmp_path / "p.png"
    _photo_with_gps(photo)
    data, _ = api_image(photo, 1024)
    with Image.open(io.BytesIO(data)) as im:
        assert im.size == (32, 64) and not im.getexif()

    _png_with_text(png)
    data, mime = api_image(png, 1024)
    assert mime == "image/png" and b"SECRET" not in data
    with Image.open(io.BytesIO(data)) as im, Image.open(png) as src:
        assert im.tobytes() == src.tobytes()


def test_api_image_keeps_the_colour_profile_of_a_reencoded_photo(tmp_path: Path) -> None:
    from PIL import ImageCms

    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    exif = Image.Exif()
    exif[0x010F] = "maker"
    Image.new("RGB", (64, 32)).save(tmp_path / "p.jpg", exif=exif, icc_profile=icc)
    data, _ = api_image(tmp_path / "p.jpg", 1024)
    with Image.open(io.BytesIO(data)) as im:
        assert im.info["icc_profile"] == icc


def _dataset(tmp_path: Path) -> Path:
    ds = tmp_path / "ann-dataset"
    (ds / ".caption-backup" / "s").mkdir(parents=True)
    (ds / "validation").mkdir()
    _png_with_text(ds / "01.png")
    for name in ("01.txt", "metadata.jsonl", "README.txt", "metadata.json",
                 "onetrainer.json", "ai-toolkit.yaml", "train.bat", "01.txt.old",
                 ".caption-backup/s/01.txt", "validation/validation.md"):
        (ds / name).write_text("x", encoding="utf-8")
    return ds


SHARED = ["01.png", "01.txt", "README.txt", "metadata.jsonl"]


def test_zip_holds_only_the_dataset(tmp_path: Path) -> None:
    from studio.package import zip_dataset

    ds = _dataset(tmp_path)
    with zipfile.ZipFile(zip_dataset(ds)) as z:
        assert sorted(z.namelist()) == [f"ann-dataset/{n}" for n in SHARED]
        assert b"SECRET" not in z.read("ann-dataset/01.png")
    assert b"SECRET" in (ds / "01.png").read_bytes()  # the local copy keeps it


def test_hf_publish_uploads_only_the_dataset(tmp_path: Path, monkeypatch) -> None:
    import huggingface_hub

    from studio.hf_publish import publish_dataset

    sent: dict[str, bytes] = {}

    class Api:
        def __init__(self, token: str) -> None: ...
        def dataset_info(self, repo_id: str): raise RuntimeError("404")
        def create_repo(self, *a, **k) -> None: ...
        def upload_folder(self, folder_path: str, **k) -> None:
            sent.update({p.name: p.read_bytes() for p in Path(folder_path).rglob("*")})

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    publish_dataset(_dataset(tmp_path), "u/n", token="t", progress=lambda _: None)
    assert sorted(sent) == SHARED and b"SECRET" not in sent["01.png"]


# ---------- cloud failures say what happened ----------

def test_a_blocked_gemini_image_names_the_reason(tmp_path: Path) -> None:
    resp = SimpleNamespace(prompt_feedback=None, candidates=[SimpleNamespace(
        content=None, finish_reason=SimpleNamespace(name="PROHIBITED_CONTENT"))])
    engine = gemini.GeminiEngine.__new__(gemini.GeminiEngine)
    engine._model = "m"
    engine._client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **k: resp))
    shot = Shot(id="s", kind="angle", local_prompt="l", cloud_prompt="c")
    with pytest.raises(gemini.GenerationError, match="PROHIBITED_CONTENT"):
        engine.generate([], shot, tmp_path / "s.png", 1)


def _openai_captioner(monkeypatch, tmp_path: Path, replies: list[httpx.Response]):
    img = tmp_path / "a.png"
    Image.new("RGB", (8, 8)).save(img)
    monkeypatch.setattr(C.time, "sleep", lambda s: None)

    def post(url: str, **kw: object) -> httpx.Response:
        r = replies.pop(0)
        r.request = httpx.Request("POST", url)
        return r

    monkeypatch.setattr(C.httpx, "post", post)
    cap = C.Captioner("custom", "m", {"base_url": "http://x/v1", "api_key_env": "",
                                      "min_interval_s": 0.0})
    return lambda: cap.caption(img)


def _reply(content: str | None) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_openai_captioner_retries_an_overloaded_server(monkeypatch, tmp_path: Path) -> None:
    ask = _openai_captioner(monkeypatch, tmp_path, [httpx.Response(503), _reply("A cat.")])
    assert ask() == "A cat."


def test_openai_captioner_shows_the_providers_error(monkeypatch, tmp_path: Path) -> None:
    ask = _openai_captioner(monkeypatch, tmp_path, [httpx.Response(400, text="no vision")])
    with pytest.raises(httpx.HTTPStatusError, match="400: no vision"):
        ask()


@pytest.mark.parametrize("content", [None, "", "<think>cut off at the token limit"])
def test_an_empty_reply_is_a_failure_not_a_caption(monkeypatch, tmp_path: Path, content) -> None:
    ask = _openai_captioner(monkeypatch, tmp_path, [_reply(content)])
    with pytest.raises(RuntimeError, match="empty response"):
        ask()


def test_clean_drops_thinking_without_an_opening_tag() -> None:
    assert C._clean("hmm, a cat</think>A cat sits.") == "A cat sits."


def test_a_stale_model_cache_is_used_when_the_api_is_down(monkeypatch, tmp_path: Path) -> None:
    cache = tmp_path / "models.json"
    cache.write_text(json.dumps({"cached_at": "2020-01-01T00:00:00+00:00",
                                 "models": [{"model_id": "from-cache"}]}), encoding="utf-8")
    monkeypatch.setattr(config, "MODEL_CACHE_FILE", cache)
    monkeypatch.setattr(config, "CAPTION_MODEL_CACHE_FILE", cache)
    monkeypatch.setattr(gemini, "settings", SimpleNamespace(
        resolved_gemini_key=lambda: "k", gemini_image_model="auto"))

    def down(key: str):
        raise OSError("offline")

    monkeypatch.setattr(gemini, "gemini_client", down)
    assert [m for _, m in gemini.list_image_models(force_refresh=True)] == ["from-cache"]
    assert [m for _, m in gemini.list_caption_models(force_refresh=True)] == ["from-cache"]


# ---------- captions ----------

def test_names_and_replacements_are_plain_text(tmp_path: Path) -> None:
    from studio import caption_replace

    assert C.finalize_caption("The woman sits.", "t", r"A\1", ["woman"]) == r"t, A\1 sits."
    assert C.finalize_caption("A cat.", "t", "  ", []) == "t, a cat."
    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    (tmp_path / "a.txt").write_text("one two", encoding="utf-8")
    assert caption_replace.plan(tmp_path, "two", r"\1")[0].new == r"one \1"


def test_drop_list_reaches_the_first_tag_without_a_trigger() -> None:
    assert C.drop_blacklisted_tags("solo, cat", ["solo"], "tags", has_trigger=False) == "cat"


def test_lint_finds_the_trigger_behind_a_prefix() -> None:
    from studio.caption_lint import lint_captions

    report = lint_captions([("a", "score_9, ann, sitting"), ("b", "score_9, annika")], "ann")
    assert report.missing_trigger == ["b"]


def test_a_regenerated_shot_retires_its_old_caption_and_face_crop(
        tmp_path: Path, monkeypatch) -> None:
    class Engine:
        def generate(self, sources, shot, out, seed):
            out.write_bytes(b"new")

    monkeypatch.setattr(pipeline, "make_engine", lambda *a, **k: Engine())
    for name in ("s.txt", "face-s.png", "face-s.txt", "other.txt"):
        (tmp_path / name).write_text("old", encoding="utf-8")
    shot = Shot(id="s", kind="angle", local_prompt="l", cloud_prompt="c")
    pipeline.generate_shots([tmp_path / "ref.png"], [shot], "gemini", tmp_path,
                            progress=lambda _: None)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "face-s.png.old", "face-s.txt.old", "other.txt", "s.png", "s.txt.old"]


# ---------- settings and files ----------

def test_plan_names_with_a_dot_stay_apart(tmp_path: Path) -> None:
    from studio.plan_io import plan_path

    assert plan_path(tmp_path / "v1.2").name == "v1.2.yaml"
    assert plan_path(tmp_path / "v1.yml").name == "v1.yml"


def test_comfy_url_loses_its_trailing_slash() -> None:
    assert Settings(comfy_url="http://host:8188/ ").comfy_url == "http://host:8188"


@pytest.mark.parametrize("spec", [[["a", "b"], {}], ["COMBO", {"options": ["a", "b"]}]])
def test_combo_options_reads_both_comfyui_shapes(monkeypatch, spec) -> None:
    monkeypatch.setattr(comfy_api, "_combo_cache", {})
    monkeypatch.setattr(comfy_api.httpx, "get", lambda *a, **k: SimpleNamespace(
        json=lambda: {"N": {"input": {"required": {"k": spec}}}}))
    assert comfy_api._combo_options("N", "k") == ["a", "b"]


@pytest.mark.parametrize("args", [
    ["caption", ".", "--captioner", "nope"],
    ["build", "README.md", "--trainer", "kohya", "--model", "nope"],
    ["build", "README.md", "--model", "sdxl"],
])
def test_cli_refuses_unknown_keys(args: list[str]) -> None:
    from typer.testing import CliRunner

    import cli

    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 2, result.output


def test_cli_can_reset_the_endpoint_spacing(monkeypatch) -> None:
    from typer.testing import CliRunner

    import cli
    from studio import user_config

    monkeypatch.setattr(user_config, "get_custom_captioner", lambda: {
        "base_url": "http://x", "model": "m", "min_interval_s": 3.0})
    saved: list = []
    monkeypatch.setattr(user_config, "set_custom_captioner", lambda *a: saved.append(a))
    CliRunner().invoke(cli.app, ["custom-endpoint", "--spacing", "0"])
    assert saved[0][3] == 0
