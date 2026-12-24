"""Bulk find & replace across a folder's caption sidecars, with preview and undo.

Every apply first copies the captions it will change into
`<folder>/.caption-backup/<stamp>/`, so "Undo last replace" restores them byte for
byte (original encoding and line endings included). A changed caption is
written as UTF-8, keeping its own line endings. The backup folder is a dot
folder: `list_images` never sees it and ④ never exports it.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from studio.config import list_images

BACKUP_DIR = ".caption-backup"


@dataclass
class Change:
    name: str  # the .txt file name
    old: str
    new: str
    hits: int


def _pattern(find: str, regex: bool, whole_words: bool) -> re.Pattern:
    """The compiled search; raises ValueError with a readable message."""
    if not find:
        raise ValueError("Enter the text to find.")
    body = find if regex else re.escape(find)
    if whole_words:
        body = rf"(?<!\w)(?:{body})(?!\w)"
    try:
        return re.compile(body)
    except re.error as e:
        raise ValueError(f"Not a valid regular expression: {e}") from e


def _tidy(text: str) -> str:
    """Clean up what deleting a tag leaves behind: ', ,' and doubled spaces."""
    text = re.sub(r"\s*,(\s*,)+", ",", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\s+([,.])", r"\1", text)
    return text.strip().strip(",").strip()


def _read(txt: Path) -> str:
    with open(txt, encoding="utf-8-sig", errors="replace", newline="") as f:
        return f.read()


def plan(folder: Path, find: str, replace: str, regex: bool = False,
         whole_words: bool = True) -> list[Change]:
    """What a replace would change, without writing anything."""
    pat = _pattern(find, regex, whole_words)
    changes = []
    for img in list_images(folder):
        txt = img.with_suffix(".txt")
        if not txt.is_file():
            continue
        old = _read(txt)
        try:
            # Without regex the replacement is plain text too: a backslash stays one.
            new, hits = pat.subn(replace if regex else lambda _: replace, old)
        except (re.error, IndexError) as e:  # a bad \1 in the replacement
            raise ValueError(f"Bad replacement text: {e}") from e
        if hits:
            new = _tidy(new)
            if new != old.strip():
                changes.append(Change(txt.name, old.strip(), new, hits))
    return changes


def apply(folder: Path, changes: list[Change]) -> Path:
    """Back up then rewrite the changed captions; returns the backup folder."""
    backup = folder / BACKUP_DIR / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    backup.mkdir(parents=True)
    for ch in changes:
        shutil.copy2(folder / ch.name, backup / ch.name)
    for ch in changes:
        tmp = folder / (ch.name + ".tmp")
        tmp.write_text(ch.new, encoding="utf-8", newline="")
        tmp.replace(folder / ch.name)
    return backup


def undo_last(folder: Path) -> int:
    """Restore the newest backup and remove it; returns how many files came back."""
    root = folder / BACKUP_DIR
    stamps = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if not stamps:
        return 0
    last = stamps[-1]
    files = [p for p in last.iterdir() if p.is_file()]
    for p in files:
        shutil.copy2(p, folder / p.name)
    shutil.rmtree(last)
    if not any(root.iterdir()):
        root.rmdir()
    return len(files)


def preview_markdown(changes: list[Change], limit: int = 12) -> str:
    if not changes:
        return "No caption in this folder matches."
    hits = sum(c.hits for c in changes)
    lines = [f"**{len(changes)} caption(s) would change** ({hits} match(es)):"]
    for c in changes[:limit]:
        lines.append(f"- `{c.name}`: {_clip(c.old)}  \n  becomes: {_clip(c.new)}")
    if len(changes) > limit:
        lines.append(f"- ... and {len(changes) - limit} more")
    return "\n".join(lines)


def _clip(text: str, n: int = 160) -> str:
    return text if len(text) <= n else text[: n - 3] + "..."
