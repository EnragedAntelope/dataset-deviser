"""Export: assemble the final ready-to-train dataset folder.

Standalone like every other stage: `resolve_export_items()` + `package_dataset()`
export any images that have .txt caption sidecars (however they were produced).
"""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from studio.config import IMAGE_EXTS, strip_png_text

# What a zip or an HF publish contains: the images, captions, metadata.jsonl and the
# readmes. A list of what goes in, not of what stays out: metadata.json, every Train
# config, the hand-off sidecar and the caption backups hold local paths or old text,
# and each new one of those used to leak until someone listed it.
SHARED_EXTS = IMAGE_EXTS | {".txt", ".jsonl", ".md"}


def shared_files(ds_dir: Path) -> Iterator[tuple[str, bytes]]:
    """(name, bytes) of each file that may leave this machine, PNG text removed."""
    for f in sorted(Path(ds_dir).iterdir()):
        if f.is_file() and f.suffix.lower() in SHARED_EXTS:
            yield f.name, strip_png_text(f.read_bytes())


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "character"


def normalize_suffix(suffix: str) -> str:
    """Lowercase an image extension, collapsing `.jpeg` to `.jpg`.

    Export copies source bytes verbatim, so the extension it writes has to be the
    source's real one — it used to hard-code `.png`, which mislabelled every JPEG
    and WEBP source as PNG. Normalising keeps a folder from ending up half `.JPG`
    and half `.jpeg` for the same format. BMP and TIFF map to `.png`: export
    re-encodes them, because ai-toolkit reads only jpg/jpeg/png/webp and skips
    anything else without a word.
    """
    suffix = (suffix or "").lower()
    if suffix in (".jpeg", ".jfif"):
        return ".jpg"
    return ".png" if suffix in _REENCODE or not suffix else suffix


_REENCODE = {".bmp", ".tif", ".tiff"}


def _write_image(src: Path, dst: Path) -> None:
    """Copy the source bytes, or re-encode a BMP/TIFF to PNG."""
    if src.suffix.lower() not in _REENCODE:
        shutil.copy2(src, dst)
        return
    from PIL import Image, ImageOps

    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im)  # the PNG has no rotation tag to carry it
        im.convert("RGBA" if "A" in im.getbands() else "RGB").save(dst, "PNG")


def gps_tagged(images: Iterable[Path]) -> list[str]:
    """Names of the images whose EXIF carries a GPS location.

    Export copies JPEG/WebP bytes verbatim, so a phone photo that skipped Preprocess
    keeps where it was taken, and a zip or an HF publish shares it. Preprocess PNGs
    carry none.
    """
    from PIL import Image

    names = []
    for img in images:
        try:
            with Image.open(img) as im:
                if im.getexif().get_ifd(0x8825):  # GPSInfo IFD
                    names.append(img.name)
        except Exception:  # an unreadable file is no location leak
            continue
    return names


def gps_warning(images: Iterable[Path]) -> str:
    """One warning line naming the GPS-tagged images, or ""."""
    names = gps_tagged(images)
    if not names:
        return ""
    more = f" and {len(names) - 5} more" if len(names) > 5 else ""
    return (f"{len(names)} image(s) carry a GPS location in their EXIF: "
            f"{', '.join(names[:5])}{more}. A zip or an HF publish shares it. Run them "
            f"through Preprocess (it writes clean PNGs) or remove the location first.")


@dataclass
class ExportResolution:
    """Classification of candidate export images by caption sidecar state."""
    items: list[tuple[Path, str]]  # (image, non-empty caption) -> exported
    empties: list[str]             # sidecar present but blank (image name)
    missing: list[str]             # no .txt sidecar (image name)


def resolve_export_items(image_paths: Iterable[Path]) -> ExportResolution:
    """Read each image's sibling .txt and classify it for export.

    Order-preserving. Full paths in, so identically-named files in different
    folders never collide. Only `items` are packaged; `empties`/`missing`
    surface as pre-export warnings.
    """
    from studio.config import read_caption

    items: list[tuple[Path, str]] = []
    empties: list[str] = []
    missing: list[str] = []
    for img in image_paths:
        txt = img.with_suffix(".txt")
        if not txt.exists():
            missing.append(img.name)
            continue
        caption = read_caption(img)
        if caption:
            items.append((img, caption))
        else:
            empties.append(img.name)
    return ExportResolution(items=items, empties=empties, missing=missing)


def _provenance(img: Path) -> dict:
    """① provenance of an image file, or {} for generated shots / unreadables."""
    from PIL import Image

    from studio.dataset_stats import provenance

    try:
        with Image.open(img) as im:
            return provenance(im)
    except Exception:  # never fail an export over metadata
        return {}


def _heldout_dir(ds_dir: Path) -> Path:
    return ds_dir.parent / f"{ds_dir.name}-heldout"


def _area(origin: dict) -> int:
    try:
        return int(origin.get("w", 0)) * int(origin.get("h", 0))
    except (TypeError, ValueError):
        return 0


def _hold_out(items: list[tuple[Path, str]], holdout: int, origins: dict[Path, dict]):
    """Split off up to `holdout` real photos (largest originals first).

    Only ①'s photos qualify — a generated shot is no test of likeness — and at
    least one image always stays in the training set.
    """
    real = sorted((it for it in items if origins[it[0]]), key=lambda it: -_area(origins[it[0]]))
    held = real[:max(0, min(holdout, len(items) - 1))]
    return [it for it in items if it not in held], held


def package_dataset(
    items: list[tuple[Path, str]],  # (image_path, final_caption)
    output_root: Path,
    character_name: str,
    trigger: str,
    metadata: dict,
    holdout: int = 0,
) -> Path:
    """Write the dataset folder; `holdout` real photos go to a sibling instead.

    Held-out photos are copied to `<dataset>-heldout/`, outside the folder any
    trainer reads, so they stay a fair likeness test for the finished LoRA.
    """
    ds_name = f"{slugify(character_name or trigger or 'character')}-dataset"
    ds_dir = output_root / ds_name
    n = 1
    # Never clobber an existing dataset, nor a held-out folder whose dataset was deleted.
    while ds_dir.exists() or _heldout_dir(ds_dir).exists():
        n += 1
        ds_dir = output_root / f"{ds_name}-{n}"
    ds_dir.mkdir(parents=True)

    origins = {img: _provenance(img) for img, _ in items}
    items, held = _hold_out(items, holdout, origins) if holdout else (items, [])
    if held:
        held_dir = _heldout_dir(ds_dir)
        held_dir.mkdir()
        names = []
        for k, (img, caption) in enumerate(held, start=1):
            name = f"{k:02d}-{img.name}"  # numbered: sources may share a name
            shutil.copy2(img, held_dir / name)
            (held_dir / name).with_suffix(".txt").write_text(caption, encoding="utf-8")
            names.append(name)
        metadata = {**metadata, "heldout": {"dir": str(held_dir), "files": names}}

    jsonl_lines: list[str] = []
    sources: list[dict] = []
    for i, (img, caption) in enumerate(items, start=1):
        stem = f"{i:02d}"
        filename = f"{stem}{normalize_suffix(img.suffix)}"
        _write_image(img, ds_dir / filename)
        (ds_dir / f"{stem}.txt").write_text(caption, encoding="utf-8")
        # HuggingFace `imagefolder` caption metadata, so the dataset also loads
        # directly via datasets.load_dataset("imagefolder", ...) with captions.
        # file_name is resolved literally, so it must be the name actually written.
        jsonl_lines.append(json.dumps({"file_name": filename, "text": caption}))
        if origins[img]:
            sources.append({"file": filename, **origins[img]})
    (ds_dir / "metadata.jsonl").write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
    if sources:  # which files are real photos, and how big they started
        metadata = {**metadata, "provenance": sources}
    # Sources are copied verbatim, so a mixed-format folder exports mixed
    # extensions. ".png", or ".png/.jpg" when they differ.
    extensions = sorted({normalize_suffix(img.suffix) for img, _ in items})
    ext_note = "/".join(extensions) or ".png"

    # Record the detected caption style (tags vs prose) unless the caller already
    # supplied one — so the ⑤ Train tab (and a human reader) can sanity-check it
    # against the chosen base model. Detection reuses the tag-vs-prose heuristic.
    if "caption_style" not in metadata:
        from studio.caption_lint import looks_like_tags

        captions = [c for _, c in items if c.strip()]
        if captions:
            metadata = {**metadata, "caption_style": "tags" if looks_like_tags(captions)
                        else "prose"}
    # Name ourselves in the file so a downstream tool (or a human, months later)
    # can tell where the folder came from instead of guessing from its shape —
    # and so a bug report can name the version that wrote it. No reader is known
    # to require these; extra keys are ignored by every trainer we generate for.
    from studio import __version__

    metadata = {"generator": "dataset-deviser", "generator_version": __version__,
                "created": datetime.now().isoformat(timespec="seconds"), **metadata}
    (ds_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    readme = [
        f"LoRA training dataset for: {character_name or '(unnamed character)'}",
        f"Trigger word: {trigger or '(none)'}",
        f"Images: {len(items)} (each image NN{ext_note} pairs with caption NN.txt)",
        "",
        "Generated by Dataset Deviser.",
        "Folder format is directly usable by ai-toolkit and OneTrainer",
        "(point the trainer at this folder; captions are the .txt files).",
        "metadata.jsonl mirrors the captions in HuggingFace 'imagefolder' form.",
    ]
    (ds_dir / "README.txt").write_text("\n".join(readme), encoding="utf-8")
    return ds_dir


def zip_dataset(ds_dir: Path) -> Path:
    """Zip a packaged dataset folder into a sibling `<name>.zip` (non-clobbering).

    Entries are stored under the dataset folder's own name, so it extracts into a
    tidy folder rather than a pile of loose files. Only the dataset itself goes in
    (see SHARED_EXTS), and arcnames are derived from `ds_dir` (never absolute), so the
    archive has no path-traversal surface. Convenient for uploading to a cloud trainer.
    """
    ds_dir = Path(ds_dir)
    if not ds_dir.is_dir():
        raise RuntimeError(f"Not a dataset folder: {ds_dir}")
    zip_path = ds_dir.parent / f"{ds_dir.name}.zip"
    n = 1
    while zip_path.exists():  # never clobber an existing archive
        n += 1
        zip_path = ds_dir.parent / f"{ds_dir.name}-{n}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in shared_files(ds_dir):
            zf.writestr(f"{ds_dir.name}/{name}", data)
    return zip_path
