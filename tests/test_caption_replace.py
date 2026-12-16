"""Bulk caption find & replace: preview writes nothing, apply backs up, undo restores."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from studio import caption_replace as CR
from studio.config import list_images


def _ds(tmp_path: Path, captions: dict[str, bytes]) -> Path:
    for stem, raw in captions.items():
        Image.new("RGB", (8, 8)).save(tmp_path / f"{stem}.png")
        (tmp_path / f"{stem}.txt").write_bytes(raw)
    return tmp_path


def test_preview_apply_undo_round_trip(tmp_path: Path) -> None:
    raw_b = "mara, red hair, redhead vibe\r\n".encode("utf-8-sig")  # BOM + CRLF
    ds = _ds(tmp_path, {"a": b"mara, red sweater, smiling", "b": raw_b, "c": b"mara, blue"})
    changes = CR.plan(ds, "red", "auburn")
    assert {c.name for c in changes} == {"a.txt", "b.txt"}
    assert (ds / "a.txt").read_bytes() == b"mara, red sweater, smiling"  # preview only
    b = next(c for c in changes if c.name == "b.txt")
    assert b.new == "mara, auburn hair, redhead vibe"  # whole words: redhead untouched

    backup = CR.apply(ds, changes)
    assert (ds / "a.txt").read_text(encoding="utf-8") == "mara, auburn sweater, smiling"
    assert backup.parent.name == CR.BACKUP_DIR
    assert len(list_images(ds)) == 3  # the backup is invisible to the dataset

    assert CR.undo_last(ds) == 2
    assert (ds / "b.txt").read_bytes() == raw_b  # byte-exact, BOM and CRLF kept
    assert not (ds / CR.BACKUP_DIR).exists()
    assert CR.undo_last(ds) == 0


def test_delete_a_tag_tidies_commas(tmp_path: Path) -> None:
    ds = _ds(tmp_path, {"a": b"mara, simple background, standing, simple background"})
    (ch,) = CR.plan(ds, "simple background", "")
    assert ch.new == "mara, standing"


def test_regex_and_errors(tmp_path: Path) -> None:
    ds = _ds(tmp_path, {"a": b"mara wearing a red coat"})
    (ch,) = CR.plan(ds, r"wearing a (\w+) coat", r"in a \1 jacket", regex=True)
    assert ch.new == "mara in a red jacket"
    with pytest.raises(ValueError, match="regular expression"):
        CR.plan(ds, "(", "", regex=True)
    with pytest.raises(ValueError, match="text to find"):
        CR.plan(ds, "", "x")


def test_ui_handler(tmp_path: Path) -> None:
    import app

    ds = _ds(tmp_path, {"a": b"mara, red sweater"})
    assert "1 caption(s) would change" in app.find_replace(str(ds), "red", "green", False, True)
    assert "Changed 1" in app.find_replace(str(ds), "red", "green", False, True, write=True)
    assert "Restored 1" in app.find_replace_undo(str(ds))
    assert (ds / "a.txt").read_bytes() == b"mara, red sweater"
