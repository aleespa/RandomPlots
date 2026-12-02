"""
Happy Fibonacci Day: 11/23, or 1, 1, 2, 3.

A sunflower packs its seeds by turning about 137.5° between one seed and the next, the
golden angle. Nothing in that rule mentions Fibonacci, yet the seeds line up in spirals,
and when you count them you always get Fibonacci numbers: here, 34 spirals one way and
55 the other.

This window is 1,200 seeds placed by that one rule, each given the patch of glass closest
to it and leaded like stained glass. The colours follow the 34 spirals, the light and
shade the 55, and the border has 55 panes.

Made with Python, NumPy & OpenCV.
#fibonacciday #phyllotaxis #fibonacci #mathart #randomplots
"""

import gc

import cv2
import numpy as np
from loguru import logger
from scipy.spatial import cKDTree

from common.image_processing import ImageProcessingSettings

SIZE = 2160  # output px (square)
RENDER = 2700  # px: drawn at this size, then averaged down to SIZE
SEEDS = 1200  # panes inside the window
GOLDEN_ANGLE = np.pi * (3 - np.sqrt(5))  # 137.507...°
RADIUS = 0.40  # of the image: the rim of the seed disc
LEAD = 0.11  # lead half-width, in seed spacings
BORDER_PANES = 55
BACKGROUND = "#07080d"
# a cyclic ramp, by position among the 34 spirals: teal, violet, rose, coral, gold, back
SPIRALS = [
    "#063a4a",
    "#0f6b78",
    "#5a3b86",
    "#b23a6a",
    "#ec6a46",
    "#fbbf55",
    "#ec6a46",
    "#b23a6a",
    "#5a3b86",
    "#0f6b78",
    "#063a4a",
]
BORDER = ["#f6b545", "#e8673f", "#8a3a7c", "#0f6b78", "#8a3a7c"]  # 11 times round
BOSS = "#ffd27a"  # the glass boss at the centre


def rgb(hex_colour: str) -> np.ndarray:
    h = hex_colour.lstrip("#")
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], np.float32) / 255


def ramp(stops: list[str], t: np.ndarray) -> np.ndarray:
    """Piecewise-linear colour ramp through `stops` at t in [0, 1]; (..., 3) RGB."""
    colours = np.stack([rgb(s) for s in stops])
    x = np.clip(t, 0, 1) * (len(stops) - 1)
    i = np.minimum(x.astype(int), len(stops) - 2)
    f = (x - i)[..., None]
    return colours[i] * (1 - f) + colours[i + 1] * f


def glass_texture(rng: np.random.Generator, size: int) -> np.ndarray:
    """Slow streaks and seeds in the glass: blurred noise around 1."""
    noise = rng.standard_normal((size, size)).astype(np.float32)
    streak = cv2.GaussianBlur(noise, (0, 0), size / 300)
    streak = cv2.GaussianBlur(streak, (0, 0), size / 900)
    return 1 + 0.6 * streak / (np.abs(streak).max() + 1e-6)


def leaded(colour, edge, width, shade_depth):
    """
    Glass of `colour` lit from behind, brightest mid-pane, in anti-aliased lead with a
    faint bevel. `edge` is the distance (px) to the nearest lead line (negative beyond
    it, which is all lead).
    """
    inner = np.clip(edge / shade_depth, 0, 1)
    lit = colour * (0.45 + 0.75 * inner**0.7)[..., None]
    lead = np.clip((width - edge) / 1.2 + 0.5, 0, 1)[..., None]
    bevel = 0.10 * np.exp(-(((edge - 0.55 * width) / (0.25 * width)) ** 2))[..., None]
    return lit * (1 - lead) + (0.035 + bevel) * lead


def generate(settings: ImageProcessingSettings = None):
    """
    Vogel's phyllotaxis rendered as a leaded stained-glass window. Seed n (of 1200,
    plus 720 more outside the rim so the outer cells close) sits at radius
    R sqrt((n + 1/2) / 1200), angle n times the golden angle. Every pixel finds its two
    nearest seeds (scipy cKDTree): the nearest gives the pane (the Voronoi cell), and
    (d2^2 - d1^2) / (2 |p2 - p1|) is its exact distance to the cell wall, which makes the
    lead lines (constant width, anti-aliased, a faint bevel) and the light in the glass
    (darker towards the lead).

    Colour: a cyclic teal-violet-rose-coral-gold ramp at (n mod 34)/34 + 0.3 sqrt(n/N),
    so the 34-spiral family carries the hue; brightness x (0.7 + 0.3 cos(2 pi (n mod
    55)/55)) weaves the 55 family across it, and a radial falloff lights the window from
    behind its centre. Pane-to-pane variation and glass streaks come from settings.rng.
    A ring of 55 panes (5 colours, 11 times round) frames the disc, and a gold boss sits
    at the centre. Then bloom (two blurs of the brightest light), a vignette and a filmic
    tone curve. Drawn at 2700 px, area-averaged to 2160 px.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    S = RENDER
    R = RADIUS * S
    centre = S / 2
    spacing = R * np.sqrt(np.pi / SEEDS)  # typical distance between seeds
    width = LEAD * spacing

    # --- seeds and panes ---
    total = int(SEEDS * 1.6)
    n = np.arange(total)
    u = np.sqrt((n + 0.5) / SEEDS)  # 0 at the centre, 1 at the rim
    angle = n * GOLDEN_ANGLE
    seeds = np.stack(
        [centre + R * u * np.cos(angle), centre + R * u * np.sin(angle)], -1
    )
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) + 0.5
    pixels = np.stack([xx.ravel(), yy.ravel()], -1)
    dist, nearest = cKDTree(seeds).query(pixels, k=2, workers=-1)
    gap = np.linalg.norm(seeds[nearest[:, 1]] - seeds[nearest[:, 0]], axis=1)
    edge = ((dist[:, 1] ** 2 - dist[:, 0] ** 2) / (2 * gap)).reshape(S, S)
    pane = nearest[:, 0].reshape(S, S)
    del pixels, dist, nearest, gap

    colour = ramp(SPIRALS, ((n % 34) / 34 + 0.30 * u) % 1)
    colour *= (0.70 + 0.30 * (0.5 + 0.5 * np.cos(2 * np.pi * (n % 55) / 55)))[:, None]
    colour *= (1.25 - 0.45 * u**1.5)[:, None]  # lit from behind the centre
    colour *= (0.9 + 0.2 * rng.random(total))[:, None]
    texture = glass_texture(rng, S)[..., None]
    image = leaded(colour[pane] * texture, edge, width, 0.42 * spacing)
    del pane, edge

    # --- the gold boss at the centre, in its own lead ring ---
    rr = np.hypot(xx - centre, yy - centre)
    boss_r = 1.25 * spacing
    boss = (rr < boss_r + 2 * width)[..., None]
    boss_glass = rgb(BOSS) * texture * 1.15
    image = np.where(
        boss, leaded(boss_glass, boss_r - rr, 1.6 * width, 0.8 * boss_r), image
    )

    # --- the border: 55 panes between two lead rings ---
    r0, r1 = R + 0.15 * spacing, R + 2.6 * spacing
    turns = (np.arctan2(yy - centre, xx - centre) + np.pi) / (2 * np.pi) * BORDER_PANES
    k = np.floor(turns).astype(int) % BORDER_PANES
    frac = turns - np.floor(turns)
    side = np.minimum(frac, 1 - frac) * (2 * np.pi * rr / BORDER_PANES)
    border_edge = np.minimum.reduce([side, rr - r0, r1 - rr])
    palette = np.stack([rgb(c) for c in BORDER])
    border_glass = palette[k % len(BORDER)] * 0.78 * texture
    in_border = ((rr > r0 - width) & (rr < r1 + 2 * width))[..., None]
    image = np.where(
        in_border,
        leaded(border_glass, border_edge, 1.6 * width, 0.45 * spacing),
        image,
    )
    del turns, k, frac, side, border_edge, border_glass, texture

    # --- the dark wall around it, light, tone ---
    rim = r1 + 1.6 * width
    window = np.clip((rim - rr) / (0.5 * spacing), 0, 1)[..., None] ** 1.5
    image = image * window + rgb(BACKGROUND) * (1 - window)
    light = np.clip(image - 0.55, 0, None).astype(np.float32)
    image = (
        image
        + 1.1 * cv2.GaussianBlur(light, (0, 0), S / 120)
        + 0.8 * cv2.GaussianBlur(light, (0, 0), S / 30)
    )
    image *= (1 - 0.35 * (rr / (0.75 * S)) ** 2)[..., None]
    image = (1 - np.exp(-1.35 * image)) / (1 - np.exp(-1.35))
    image = cv2.resize(
        image.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA
    )

    path = settings.output_path / settings.filename / "fibonacci_rose_window.png"
    out = (np.clip(image, 0, 1) * 255 + 0.5).astype(np.uint8)
    cv2.imwrite(str(path), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    logger.info(f"{SEEDS} panes, lead {2 * width:.1f} px at {S} px -> {path}")
    gc.collect()


if __name__ == "__main__":
    generate()
