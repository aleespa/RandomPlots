"""
Which version of a script a finished video shows.

A full run of `main.py` writes `outputs/<name>/<name>_render.json`: a short hash of every
top-level definition of the script (constants, functions, imports). `changed_since_render`
compares it with the script as it is now, so `tools.post_reel` can refuse a video that
predates an edit. Dates can't tell: `git pull` and caption edits touch the script too.

Not part of a definition: comments, formatting, docstrings (the caption is one), the
posting constants COVER_SECONDS and COLLABORATORS, and the `hook...` arguments of
`render_frames`, which `tools.add_hook` writes. Changes in `common/` are not tracked.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

POSTING_ONLY = {"COVER_SECONDS", "COLLABORATORS"}
HOOK_NAMES = {"HOOK", "HOOK_Y", "HOOK_COLOUR"}


def _names(node) -> str:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return "imports"
    targets = getattr(node, "targets", None) or [getattr(node, "target", None)]
    names = [n.id for t in targets if t for n in ast.walk(t) if isinstance(n, ast.Name)]
    return ", ".join(names) or "module code"


def definitions(script: Path) -> dict[str, str]:
    """{name: hash} for the top-level definitions of `script`."""
    tree = ast.parse(script.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)):
            if ast.get_docstring(node, clean=False) is not None:
                node.body = node.body[1:]
        elif isinstance(node, ast.Call):
            node.keywords = [
                k
                for k in node.keywords
                if k.arg not in ("hook", "hook_y", "hook_colour")
            ]
    code = {}
    for node in tree.body:
        name = _names(node)
        if name not in POSTING_ONLY:
            code[name] = code.get(name, "") + ast.dump(node)
    return {n: hashlib.sha256(c.encode()).hexdigest()[:16] for n, c in code.items()}


def _path(folder: Path) -> Path:
    return folder / f"{folder.name}_render.json"


def _load(folder: Path) -> dict | None:
    path = _path(folder)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _save(folder: Path, record: dict):
    _path(folder).write_text(json.dumps(record, indent=1), encoding="utf-8")


def record_render(folder: Path, definitions_now: dict):
    """After a full run: picture and sound both come from this version of the script."""
    _save(folder, {"picture": definitions_now, "sound": definitions_now})


def record_soundtrack(folder: Path, definitions_now: dict):
    """After an audio-only run: the sound is current, the picture is still the old one."""
    record = _load(folder)
    if record:
        _save(folder, {**record, "sound": definitions_now})


def record_hook(folder: Path, script: Path):
    """After `tools.add_hook` drew the script's current hook onto the frames."""
    record = _load(folder)
    if record:
        now = definitions(script)
        for part in record.values():
            for name in HOOK_NAMES:
                part.pop(name, None)
                if name in now:
                    part[name] = now[name]
        _save(folder, record)


def changed_since_render(folder: Path, script: Path):
    """
    (stale, unclear): names of definitions edited since the video was made, and those
    edited since the frames but before the last audio-only run, which are fine only if
    they affect nothing but the music. None when the video has no record.
    """
    record = _load(folder)
    if record is None:
        return None
    now = definitions(script)
    picture, sound = record["picture"], record["sound"]
    names = sorted(now.keys() | picture.keys() | sound.keys())
    stale = [n for n in names if now.get(n) not in (picture.get(n), sound.get(n))]
    unclear = [n for n in names if n not in stale and now.get(n) != picture.get(n)]
    return stale, unclear
