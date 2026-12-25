"""
Draw the greetings of lab/2026/1225_christmas.py once and store them as masks.

    uv run python -m tools.christmas_letters

Writes lab/2026/1225_christmas.npz: one greeting and one language name per language, as
8-bit alpha masks. The Reel only reads that file, so rendering it needs neither the fonts
nor a text-shaping library. Run this again only to change a greeting or a font. The fonts
(all SIL Open Font License) are downloaded from Google Fonts into a temporary folder.
Arabic and Hindi letters join up, so Pillow needs its Raqm layout engine
(`PIL.features.check("raqm")`).
"""

import re
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image, ImageDraw, ImageFont, features

OUTPUT = Path(__file__).parents[1] / "lab" / "2026" / "1225_christmas.npz"

LATIN = "Lobster"
LABEL_LATIN = "Playball"
MAX_WIDTH, MAX_HEIGHT = 940, 470  # px: the box every greeting must fit
INK = 104_000  # px² of ink every greeting aims for, so the lights are equally dense
LINE_GAP = 0.10  # between two lines, as a fraction of the font size
WIDE_GAP = {"ar": 0.36}  # languages whose dots hang below the line
LABEL_SIZE = 58  # px

# (language, its own name, greeting, font, font of the name, direction)
GREETINGS = [
    ("en", "English", "Merry\nChristmas", LATIN, LABEL_LATIN, "ltr"),
    ("es", "Español", "Feliz\nNavidad", LATIN, LABEL_LATIN, "ltr"),
    ("ja", "日本語", "メリー\nクリスマス", "Mochiy+Pop+One", "Mochiy+Pop+One", "ltr"),
    ("fr", "Français", "Joyeux\nNoël", LATIN, LABEL_LATIN, "ltr"),
    (
        "ar",
        "العربية",
        "عيد ميلاد\nمجيد",
        "Lemonada:wght@700",
        "Lemonada:wght@700",
        "rtl",
    ),
    ("de", "Deutsch", "Frohe\nWeihnachten", LATIN, LABEL_LATIN, "ltr"),
    ("hi", "हिन्दी", "क्रिसमस की\nशुभकामनाएँ", "Yatra+One", "Yatra+One", "ltr"),
    ("it", "Italiano", "Buon\nNatale", LATIN, LABEL_LATIN, "ltr"),
    ("uk", "Українська", "Щасливого\nРіздва", LATIN, LATIN, "ltr"),
    ("zh", "中文", "圣诞\n快乐", "ZCOOL+KuaiLe", "ZCOOL+KuaiLe", "ltr"),
    ("pt", "Português", "Feliz\nNatal", LATIN, LABEL_LATIN, "ltr"),
    ("ko", "한국어", "메리\n크리스마스", "Jua", "Jua", "ltr"),
]


def fetch_font(name: str, folder: Path) -> Path:
    path = folder / f"{re.sub(r'[^A-Za-z0-9]', '_', name)}.ttf"
    if not path.exists():
        url = f"https://fonts.googleapis.com/css2?family={name}"
        css = urllib.request.urlopen(url, timeout=30).read().decode()
        font_url = re.search(r"url\((https://[^)]+)\)", css).group(1)
        path.write_bytes(urllib.request.urlopen(font_url, timeout=60).read())
    return path


def draw_line(text: str, font, direction: str) -> np.ndarray:
    left, top, right, bottom = font.getbbox(text, direction=direction)
    image = Image.new("L", (int(right - left) + 40, int(bottom - top) + 40))
    ImageDraw.Draw(image).text(
        (20 - left, 20 - top), text, font=font, fill=255, direction=direction
    )
    mask = np.asarray(image)
    rows, cols = np.flatnonzero(mask.max(1)), np.flatnonzero(mask.max(0))
    return mask[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def draw_text(text: str, path: Path, size: int, direction: str, gap=LINE_GAP):
    """The lines of `text`, centred under each other, cropped to the ink."""
    font = ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.RAQM)
    lines = [draw_line(line, font, direction) for line in text.split("\n")]
    gap = int(gap * size)
    width = max(line.shape[1] for line in lines)
    height = sum(line.shape[0] for line in lines) + gap * (len(lines) - 1)
    out, y = np.zeros((height, width), np.uint8), 0
    for line in lines:
        x = (width - line.shape[1]) // 2
        out[y : y + line.shape[0], x : x + line.shape[1]] = line
        y += line.shape[0] + gap
    return out


def fit(text: str, path: Path, direction: str, gap: float) -> np.ndarray:
    """The largest drawing that stays within the box and the ink budget."""
    probe = draw_text(text, path, 200, direction, gap)
    scale = min(
        MAX_WIDTH / probe.shape[1],
        MAX_HEIGHT / probe.shape[0],
        np.sqrt(INK / (probe.sum() / 255)),
    )
    return draw_text(text, path, int(200 * scale), direction, gap)


def main():
    if not features.check("raqm"):
        raise SystemExit("Pillow was built without Raqm: Arabic and Hindi would break")
    arrays = {}
    with tempfile.TemporaryDirectory() as folder:
        for code, name, text, font, label_font, direction in GREETINGS:
            gap = WIDE_GAP.get(code, LINE_GAP)
            mask = fit(text, fetch_font(font, Path(folder)), direction, gap)
            label = draw_text(
                name, fetch_font(label_font, Path(folder)), LABEL_SIZE, direction
            )
            arrays[f"{code}_text"], arrays[f"{code}_label"] = mask, label
            logger.info(f"{code}: {mask.shape[::-1]}, {mask.sum() / 255:.0f} px of ink")
    np.savez_compressed(OUTPUT, order=[g[0] for g in GREETINGS], **arrays)
    logger.success(f"{OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
