"""
Daily posting: approved Reels wait in a Google Drive folder and GitHub posts them when asked.

    uv run python -m tools.drive_queue add 2026-12-30         # check a Reel, copy it to Drive
    uv run python -m tools.drive_queue status                 # what is ready for the next days
    uv run python -m tools.drive_queue post --dry-run         # today's Reel, publishing nothing
    uv run python -m tools.drive_queue post 2026-12-30        # what the GitHub run does

`add` runs on this PC. It takes only rows that are `music ok`, runs every `post_reel` check, and
copies the video to FOLDER (Google Drive for desktop uploads it) with its `_render.json`, the
script version it shows. Older encodes are copied with their colours corrected. Adding a Reel
again replaces the copy. Files are named after the script, so a Reel that changes date in
SCHEDULE.md needs nothing done here.

`post` runs in `.github/workflows/post_reel.yml`, with this PC off. It finds the date's Reel in
the folder, downloads it, repeats the checks and hands Instagram the Drive link. It does nothing
if the Reel is already on Instagram, and fails, which makes GitHub send an email, if the row
is not `music ok` or the video is not in the folder.

The folder is shared as "Anyone with the link" and listed without a Google account. Its ID is in
DRIVE_FOLDER_ID (`.env` here, a secret on GitHub): the repository is public, and the ID would let
anyone watch the Reels before they are posted.
"""

import argparse
import datetime as dt
import html
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

from loguru import logger

from tools.post_reel import (
    READY,
    ROOT,
    caption_for,
    client,
    colour_corrected,
    drive_download,
    has_old_colours,
    read_env,
    reel_paths,
    schedule_row,
)

FOLDER = Path("G:/My Drive/RandomPlots")
TIMEZONE = "Europe/London"


def today() -> dt.date:
    return dt.datetime.now(ZoneInfo(TIMEZONE)).date()


def reel(date: dt.date):
    """(title, status, script, output name, video) of the date's row."""
    _, cells = schedule_row(date)
    script = ROOT / cells[-3].strip("`")
    return cells[-2], cells[-1], script, *reel_paths(script)


def folder_files(folder_id: str) -> dict[str, str]:
    """{file name: file ID} of a Drive folder shared by link, read signed out."""
    url = "https://drive.google.com/embeddedfolderview?id=" + urllib.parse.quote(
        folder_id
    )
    with urllib.request.urlopen(url, timeout=60) as resp:
        page = resp.read().decode("utf-8", errors="replace")
    if "flip-entries" not in page:
        raise SystemExit("Can't list the Drive folder: is it still shared by link?")
    found = re.findall(
        r'id="entry-([\w-]+)".*?class="flip-entry-title">([^<]*)<', page, re.S
    )
    files = {}
    for file_id, name in found:
        name = html.unescape(name)
        if name in files:
            raise SystemExit(f"Two files called {name} in the Drive folder: delete one")
        files[name] = file_id
    return files


def folder_id(env) -> str:
    if not env.get("DRIVE_FOLDER_ID"):
        raise SystemExit("DRIVE_FOLDER_ID is not set (.env, or a GitHub secret)")
    return env["DRIVE_FOLDER_ID"]


def already_live(ig, script: Path):
    """Permalink of a recent post with this script's title, or None."""
    title = caption_for(script).split("\n")[0].strip().casefold()
    recent = ig.get(f"{ig.user_id}/media", fields="caption,permalink", limit=50)
    for post in recent["data"]:
        # A caption can lose its line breaks, so compare its beginning, not its first line.
        if (post.get("caption") or "").strip().casefold().startswith(title):
            return post["permalink"]
    return None


def run_post_reel(date: dt.date, *flags) -> int:
    command = [sys.executable, "-m", "tools.post_reel", date.isoformat(), *flags]
    return subprocess.run(command, cwd=ROOT).returncode


def add(date: dt.date):
    title, _, _, name, video = reel(date)
    if run_post_reel(date, "--dry-run"):
        raise SystemExit(f"{date} {title}: not added")
    if not FOLDER.is_dir():
        raise SystemExit(f"{FOLDER} is missing: is Google Drive for desktop running?")
    source = colour_corrected(video) if has_old_colours(video) else video
    record = video.with_name(f"{name}_render.json")
    copied = FOLDER / record.name
    if record.exists():
        shutil.copyfile(record, copied)
    else:
        copied.unlink(missing_ok=True)
    shutil.copyfile(source, FOLDER / f"{name}.mp4")
    logger.success(f"{date} {title}: {name}.mp4 is in {FOLDER}, uploading to Drive")


def status(days: int):
    files = folder_files(folder_id(read_env()))
    for i in range(days):
        date = today() + dt.timedelta(days=i)
        try:
            title, state, _, name, _ = reel(date)
        except SystemExit:
            print(f"{date}  no row in SCHEDULE.md")
            continue
        if state == "posted":
            verdict = "posted"
        elif state != READY:
            verdict = f"WON'T POST: {state}"
        elif f"{name}.mp4" not in files:
            verdict = "WON'T POST: not in Drive"
        else:
            verdict = "ready"
        print(f"{date}  {verdict:26}  {title or '(untitled)'}")


def post(date: dt.date, dry_run: bool):
    env = read_env()
    title, state, script, name, video = reel(date)
    if state == "posted":
        logger.info(f"{date} {title} is already marked posted")
        return
    if state != READY:
        raise SystemExit(f"{date} {title or '(untitled)'} is '{state}', not '{READY}'")
    live = already_live(client(env), script)
    if live:
        raise SystemExit(f"{title} is already on Instagram ({live}): fix SCHEDULE.md")

    files = folder_files(folder_id(env))
    if f"{name}.mp4" not in files:
        raise SystemExit(f"{name}.mp4 ({title}) is not in the Drive folder")
    file_id = files[f"{name}.mp4"]
    if os.environ.get("GITHUB_ACTIONS"):
        print(f"::add-mask::{file_id}", flush=True)  # the logs are public
        video.parent.mkdir(parents=True, exist_ok=True)
        video.write_bytes(drive_download(file_id, "video/mp4"))
        record = f"{name}_render.json"
        if record in files:
            print(f"::add-mask::{files[record]}", flush=True)
            (video.parent / record).write_bytes(drive_download(files[record]))
    flags = ["--drive-file", file_id] + (["--dry-run"] if dry_run else [])
    if run_post_reel(date, *flags):
        raise SystemExit(f"{date} {title} was not posted")


def main():
    parser = argparse.ArgumentParser(description="Reels waiting in Google Drive.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("add", "post"):
        command = commands.add_parser(name)
        command.add_argument(
            "date",
            nargs="+" if name == "add" else "?",
            type=dt.date.fromisoformat,
            help="posting date YYYY-MM-DD",
        )
    command.add_argument("--dry-run", action="store_true", help="publish nothing")
    commands.add_parser("status").add_argument("--days", type=int, default=14)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.command == "add":
        for date in args.date:
            add(date)
    elif args.command == "status":
        status(args.days)
    else:
        post(args.date or today(), args.dry_run)


if __name__ == "__main__":
    main()
