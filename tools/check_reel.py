"""
Check a finished Reel before anyone watches it, and draw a contact sheet to look at.

    uv run python -m tools.check_reel 2026-12-29                 # the scheduled Reel
    uv run python -m tools.check_reel 2026-12-29 --name preview  # a preview in outputs/preview

Checks: codec, size, 60 fps and frame count, colour label, script unchanged since the
render, caption limits, cover inside the video and not black, soundtrack present, as long as
the picture, near -14 LUFS and not starting silent, and the seam of a loop. Exits 1 when
something needs fixing. With `--name`, what only matters for posting (60 fps, sound) is a note.

It can't see text that overlaps, runs off the subject or is hard to read. That is what the
sheet is for, `outputs/<name>/<name>_check.png`: the cover with Instagram's interface marked,
then 12 moments. Red shading is covered by Instagram's top bar, buttons and caption (the
buttons' outline is approximate); the yellow lines are the 3:4 crop of the profile grid.
"""

import argparse
import datetime as dt
import re
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np
from loguru import logger

from common.audio import SAMPLE_RATE, loudness
from common.video import HOOK_FADE, HOOK_HOLD, HOOK_SIZE, HOOK_Y, hook_masks
from tools.post_reel import (
    ROOT,
    caption_for,
    check_caption,
    check_ready,
    has_audio,
    has_old_colours,
    probe,
    reel_paths,
    schedule_row,
    script_constant,
    video_stream,
)

TEXT_TOP, TEXT_BOTTOM = 230, 1250  # where text is clear of Instagram's interface
BUTTONS = (930, 1000)  # left and top of the like/comment/share column, approximate
GRID_TOP, GRID_BOTTOM = 240, 1680  # the 3:4 crop on the profile grid
RED, YELLOW = (60, 60, 255), (0, 230, 255)  # BGR

SECONDS = 15.0
TARGET_LUFS = -14.0
QUIET_START_DB = 15.0  # first second this far below the whole track: starts too quietly
SEAM_RATIO = 2.0  # last-to-first jump, in normal frame-to-frame steps
MIN_STEP = 0.05  # grey levels; slower motion than this is lost in compression noise


class Frames:
    """Frames of the MP4 itself, by index."""

    def __init__(self, video: Path):
        self.capture = cv2.VideoCapture(str(video))
        self.count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)

    def __getitem__(self, index: int) -> np.ndarray:
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = self.capture.read()
        if not ok:
            raise SystemExit(f"Can't read frame {index} of {self.count}")
        return image

    def at(self, seconds: float) -> np.ndarray:
        return self[min(self.count - 1, max(0, round(seconds * self.fps)))]


def read_audio(video: Path) -> np.ndarray:
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:a:0",
         "-f", "f32le", "-ac", "2", "-ar", str(SAMPLE_RATE), "-"],
        capture_output=True, check=True,
    )  # fmt: skip
    return np.frombuffer(out.stdout, np.float32).reshape(-1, 2).astype(np.float64)


def check_audio(video: Path, picture_seconds: float):
    """(problems, summary) of the soundtrack."""
    track = read_audio(video)
    seconds = len(track) / SAMPLE_RATE
    level = loudness(track)
    if not np.isfinite(level):
        return ["the soundtrack is silent"], "silent"
    db = lambda x: 20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-9)
    start = db(track[:SAMPLE_RATE]) - db(track)
    problems = []
    if abs(level - TARGET_LUFS) > 1.5:
        problems.append(f"loudness {level:.1f} LUFS (target {TARGET_LUFS:g})")
    if start < -QUIET_START_DB:
        problems.append(f"quiet start: first second {-start:.0f} dB below the track")
    if abs(seconds - picture_seconds) > 0.1:
        problems.append(f"sound lasts {seconds:.2f} s, picture {picture_seconds:.2f} s")
    return problems, f"{level:.1f} LUFS, first second {start:+.0f} dB"


def seam_ratio(frames: Frames, script: Path) -> float:
    """
    The jump from the last frame to the first, in normal frame-to-frame steps (about 1
    for a clean loop). The hook's band is left out: only the opening frames have it.
    """
    keep = np.ones(1920, bool)
    hook = script_constant(script, "HOOK")
    if hook:
        top = script_constant(script, "HOOK_Y") or HOOK_Y
        height = sum(int(m.shape[0] * 1.25) for m in hook_masks(hook, HOOK_SIZE))
        keep[max(0, top - 40) : top + height + 40] = False
    small = lambda i: cv2.resize(
        frames[i][keep], None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    step = lambda i, j: float(np.abs(small(i) - small(j)).mean())
    last = frames.count - 1
    usual = max(step(0, 1), step(last - 1, last), MIN_STEP)
    return step(last, 0) / usual


def is_loop(script: Path) -> bool | None:
    """What the script says about itself: loop, one-shot, or None when unclear."""
    text = script.read_text(encoding="utf-8").lower()
    if re.search(r"one[- ]shot", text):
        return False
    return True if re.search(r"\bloops?\b|seamless", text) else None


def shade(image, top, bottom, left=0, right=1080):
    region = image[top:bottom, left:right]
    region[:] = (0.65 * region + 0.35 * np.array(RED)).astype(np.uint8)


def label(image, text):
    for colour, width in (((0, 0, 0), 7), ((255, 255, 255), 2)):
        cv2.putText(image, text, (12, image.shape[0] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, colour, width, cv2.LINE_AA)  # fmt: skip


def contact_sheet(frames: Frames, cover: float, path: Path):
    big = frames.at(cover).copy()
    shade(big, 0, TEXT_TOP)
    shade(big, TEXT_BOTTOM, 1920)
    shade(big, BUTTONS[1], TEXT_BOTTOM, BUTTONS[0])
    for y in (GRID_TOP, GRID_BOTTOM):
        cv2.line(big, (0, y), (1080, y), YELLOW, 5)
    big = cv2.resize(big, (720, 1280), interpolation=cv2.INTER_AREA)
    label(big, f"cover {cover:g} s")

    # More of the opening, where people decide to stay; then evenly to the last frame.
    end = (frames.count - 1) / frames.fps
    opening = [0.0, 1.0, HOOK_HOLD + HOOK_FADE / 2]
    tiles = []
    for seconds in [*opening, *np.linspace(4.0, end, 9)]:
        tile = cv2.resize(frames.at(seconds), (360, 640), interpolation=cv2.INTER_AREA)
        for y in (TEXT_TOP, TEXT_BOTTOM):
            cv2.line(tile, (0, y // 3), (360, y // 3), RED, 1)
        label(tile, f"{seconds:.1f} s")
        tiles.append(tile)
    rows = [np.hstack(tiles[i : i + 6]) for i in (0, 6)]
    if not cv2.imwrite(str(path), np.hstack([big, np.vstack(rows)])):
        raise OSError(f"Could not write {path}")


@logger.catch(reraise=False, onerror=lambda _: sys.exit(1))
def main():
    parser = argparse.ArgumentParser(description="Check a finished Reel.")
    parser.add_argument("date", help="posting date YYYY-MM-DD")
    parser.add_argument("--name", help="output folder of a preview (main.py --name)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    _, cells = schedule_row(dt.date.fromisoformat(args.date))
    script = ROOT / cells[-3].strip("`")
    name, video = reel_paths(script)
    if args.name:
        name, video = args.name, ROOT / "outputs" / args.name / f"{args.name}.mp4"
    if not video.exists():
        raise SystemExit(f"Missing {video}: render it first")

    summary, problems = probe(video)
    not_ready, notes = check_ready(video, script)
    problems += check_caption(caption_for(script))
    if args.name:
        notes += not_ready
    else:
        problems += not_ready

    stream = video_stream(video)
    fps = float(Fraction(stream["r_frame_rate"]))
    count = int(stream["nb_frames"])
    if count != round(SECONDS * fps):
        notes.append(f"{count} frames, {count / fps:.2f} s (a Reel is usually 15 s)")
    pngs = len(list((video.parent / "frames").glob("frame*.png")))
    if pngs and pngs != count:
        problems.append(f"{pngs} frames were rendered but the video has {count}")
    if has_old_colours(video):
        notes.append("older encode without a colour label; corrected when posting")

    frames = Frames(video)
    cover = script_constant(script, "COVER_SECONDS")
    if cover is None:
        notes.append("no COVER_SECONDS: Instagram uses the first frame")
        cover = 0.0
    if not 0 <= cover < count / fps:
        problems.append(f"cover at {cover:g} s is outside the video")
        cover = 0.0
    if frames.at(cover)[GRID_TOP:GRID_BOTTOM].max(2).mean() < 6:
        problems.append(f"the cover ({cover:g} s) is almost black")

    sound = "none"
    if has_audio(video):
        audio_problems, sound = check_audio(video, count / fps)
        problems += audio_problems

    ratio, loop = seam_ratio(frames, script), is_loop(script)
    seam = f"last to first frame is {ratio:.1f} normal steps"
    if loop and ratio > SEAM_RATIO:
        problems.append(f"the loop doesn't close: {seam}")

    sheet = video.parent / f"{name}_check.png"
    contact_sheet(frames, cover, sheet)

    kind = {True: "loop", False: "one-shot", None: "loop or one-shot not stated"}[loop]
    logger.info(f"{args.date} {cells[-2]}: {summary}")
    logger.info(f"Sound: {sound} | {kind if loop is False else f'{kind}: {seam}'}")
    for note in notes:
        logger.warning(note)
    for problem in problems:
        logger.error(problem)
    logger.info(f"Look at the sheet for overlapping or unreadable text: {sheet}")
    if problems:
        raise SystemExit(f"{len(problems)} to fix")
    logger.success("Automatic checks passed")


if __name__ == "__main__":
    main()
