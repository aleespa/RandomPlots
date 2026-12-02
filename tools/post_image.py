"""
Publish a still image to Instagram, as a feed post or a Story, through the Graph API.

    uv run python -m tools.post_image lab.2026.1123_fibonacci --dry-run   # caption + checks
    uv run python -m tools.post_image lab.2026.1123_fibonacci             # feed post
    uv run python -m tools.post_image lab.2026.1123_fibonacci_story --story
    uv run python -m tools.post_image lab.2026.1123_fibonacci --image outputs/x/y.png

The module names everything: the image is the newest PNG/JPEG in its output folder
(`lab.2026.1123_fibonacci` -> `outputs/20261123_fibonacci/`, as `main.py` names it) unless
`--image` picks one, and a feed post's caption is the module docstring, checked like a
Reel's (length, at most five hashtags). Stories take no caption.

The API only accepts JPEG, by URL. The image is converted to a JPEG next to it
(`<name>_ig.jpg`: quality 95, no chroma subsampling, area-averaged down to Instagram's
1440 px width for feed posts and 1080 px for Stories, so Instagram does not resample it
again), then served for a few seconds through the same temporary `cloudflared` tunnel as
`tools.post_reel`. Feed images must be between 4:5 (portrait) and 1.91:1 (landscape);
Stories should be 9:16.

After publishing, `<name>.posted.json` (media id, permalink, kind, time) is written next to
the image, and the same image is refused a second time unless `--force` is given.
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from loguru import logger
from PIL import Image

from tools.post_reel import (
    ROOT,
    caption_for,
    check_caption,
    client,
    read_env,
    tunnel,
)

FEED_WIDTH = 1440  # px: Instagram's largest feed width
STORY_WIDTH = 1080
MAX_JPEG_BYTES = 8 * 1024**2  # the API's limit for image_url
ASPECT_RANGE = (4 / 5, 1.91)  # feed: width / height
STORY_ASPECT = 9 / 16


def output_folder(module: str) -> Path:
    """The folder main.py writes a module's output to (lab.2026.0314 -> outputs/20260314)."""
    names = module.split(".")
    return ROOT / "outputs" / ("".join(names[1:]) or names[0])


def script_path(module: str) -> Path:
    path = ROOT / Path(*module.split(".")).with_suffix(".py")
    if not path.exists():
        raise SystemExit(f"No script {path.relative_to(ROOT)} for module {module}")
    return path


def newest_image(folder: Path) -> Path:
    images = [
        p
        for p in folder.glob("*")
        if p.suffix.lower() in (".png", ".jpg", ".jpeg") and not p.stem.endswith("_ig")
    ]
    if not images:
        raise SystemExit(
            f"No image in {folder.relative_to(ROOT)}: run the module first"
        )
    return max(images, key=lambda p: p.stat().st_mtime)


def instagram_jpeg(image: Path, width: int) -> Path:
    """`<name>_ig.jpg`: sRGB JPEG, quality 95, 4:4:4, at most `width` px wide."""
    out = image.with_name(f"{image.stem}_ig.jpg")
    with Image.open(image) as im:
        im = im.convert("RGB")
        if im.width > width:
            height = round(im.height * width / im.width)
            im = im.resize((width, height), Image.Resampling.LANCZOS, reducing_gap=3.0)
        im.save(out, "JPEG", quality=95, subsampling=0, optimize=True)
    return out


def check_image(jpeg: Path, story: bool) -> tuple[str, list[str]]:
    with Image.open(jpeg) as im:
        w, h = im.size
    size = jpeg.stat().st_size
    aspect = w / h
    summary = f"{w}x{h} JPEG, {size / 1e6:.1f} MB, aspect {aspect:.3f}"
    problems = []
    if size > MAX_JPEG_BYTES:
        problems.append(f"JPEG is {size / 1e6:.1f} MB (max 8)")
    if story:
        if abs(aspect - STORY_ASPECT) > 0.01:
            logger.warning(
                f"Story is {w}x{h}, not 9:16: Instagram will crop or letterbox it"
            )
    elif not ASPECT_RANGE[0] - 1e-3 <= aspect <= ASPECT_RANGE[1] + 1e-3:
        problems.append(f"aspect {aspect:.3f} outside 4:5 .. 1.91:1 for feed posts")
    return summary, problems


def publish(instagram, jpeg: Path, caption: str | None, story: bool):
    with tunnel(jpeg) as url:
        params = {"image_url": url}
        if story:
            params["media_type"] = "STORIES"
        else:
            params["caption"] = caption
        cid = instagram.post(f"{instagram.user_id}/media", **params)["id"]
        logger.info(f"Container {cid} created")
        instagram.wait_until_finished(cid)
    media_id = instagram.post(f"{instagram.user_id}/media_publish", creation_id=cid)[
        "id"
    ]
    try:
        permalink = instagram.get(media_id, fields="permalink").get("permalink")
    except Exception:  # Stories may not report one
        permalink = None
    return media_id, permalink


@logger.catch(reraise=False, onerror=lambda _: sys.exit(1))
def main():
    parser = argparse.ArgumentParser(
        description="Publish an image to Instagram (feed post or Story)."
    )
    parser.add_argument(
        "module", help="the figure module, e.g. lab.2026.1123_fibonacci"
    )
    parser.add_argument("--image", help="image file (default: newest in the output)")
    parser.add_argument("--story", action="store_true", help="post as a Story")
    parser.add_argument("--dry-run", action="store_true", help="checks only, no upload")
    parser.add_argument(
        "--force", action="store_true", help="post even if already posted"
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    script = script_path(args.module)
    image = Path(args.image) if args.image else newest_image(output_folder(args.module))
    image = image if image.is_absolute() else ROOT / image
    if not image.exists():
        raise SystemExit(f"Missing {image}")
    marker = image.with_name(f"{image.stem}.posted.json")
    if marker.exists() and not args.force:
        done = json.loads(marker.read_text(encoding="utf-8"))
        raise SystemExit(
            f"{image.name} was already posted ({done.get('permalink') or done['id']}); "
            "use --force to post it again"
        )

    kind = "story" if args.story else "feed post"
    jpeg = instagram_jpeg(image, STORY_WIDTH if args.story else FEED_WIDTH)
    summary, problems = check_image(jpeg, args.story)
    caption = None
    if not args.story:
        caption = caption_for(script)
        problems += check_caption(caption)
        print(f"\n----- caption ({len(caption)} chars) -----\n{caption}\n{'-' * 30}")
    logger.info(f"{kind}: {image.relative_to(ROOT)} -> {jpeg.name} | {summary}")
    if problems:
        raise SystemExit("Not postable: " + "; ".join(problems))
    if args.dry_run:
        logger.success("Dry run OK, nothing uploaded")
        return

    media_id, permalink = publish(client(read_env()), jpeg, caption, args.story)
    marker.write_text(
        json.dumps(
            {
                "id": media_id,
                "permalink": permalink,
                "kind": kind,
                "module": args.module,
                "posted": dt.datetime.now().isoformat(timespec="seconds"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.success(f"Published {kind} {media_id}: {permalink or '(no permalink)'}")


if __name__ == "__main__":
    main()
