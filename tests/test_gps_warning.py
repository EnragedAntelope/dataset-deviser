"""0.23.1: GPS-tagged photos are named before they are zipped or published."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from studio.package import gps_tagged, gps_warning


def _jpeg(path: Path, gps: bool) -> Path:
    exif = Image.Exif()
    if gps:
        exif.get_ifd(0x8825).update({1: "N", 2: (40.0, 0.0, 0.0)})
    Image.new("RGB", (8, 8)).save(path, "JPEG", exif=exif)
    return path


def test_only_images_with_a_gps_ifd_are_named(tmp_path: Path) -> None:
    tagged = _jpeg(tmp_path / "phone.jpg", gps=True)
    clean = _jpeg(tmp_path / "clean.jpg", gps=False)
    png = tmp_path / "prepped.png"
    Image.new("RGB", (8, 8)).save(png)
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not an image")
    assert gps_tagged([tagged, clean, png, broken]) == ["phone.jpg"]


def test_warning_is_empty_without_gps_and_caps_the_list(tmp_path: Path) -> None:
    assert gps_warning([_jpeg(tmp_path / "c.jpg", gps=False)]) == ""
    imgs = [_jpeg(tmp_path / f"{i}.jpg", gps=True) for i in range(7)]
    text = gps_warning(imgs)
    assert text.startswith("7 image(s)") and "and 2 more" in text


def test_publish_warns_before_uploading(monkeypatch, tmp_path: Path) -> None:
    import huggingface_hub

    from studio.hf_publish import publish_dataset

    _jpeg(tmp_path / "01.jpg", gps=True)
    events: list[str] = []

    class FakeApi:
        def __init__(self, token):
            pass

        def dataset_info(self, repo_id):
            raise RuntimeError("404")

        def create_repo(self, *a, **k):
            events.append("create")

        def upload_folder(self, **k):
            events.append("upload")

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    publish_dataset(tmp_path, "u/n", token="t", progress=events.append)
    warn = next(i for i, e in enumerate(events) if e.startswith("[warning]") and "01.jpg" in e)
    assert warn < events.index("upload")


def test_publish_result_keeps_the_warnings(monkeypatch, tmp_path: Path) -> None:
    import app
    import studio.hf_publish as hf

    def fake_publish(ds_dir, repo_id, private=True, progress=print):
        progress("Creating dataset repo u/n (private)...")
        progress("[warning] 1 image(s) carry a GPS location")
        return "https://huggingface.co/datasets/u/n"

    monkeypatch.setattr(hf, "publish_dataset", fake_publish)
    out = app.do_publish_hf(str(tmp_path), "u/n", True, progress=lambda *a, **k: None)
    assert "Warning: 1 image(s) carry a GPS location" in out
    assert "Creating dataset repo" not in out
