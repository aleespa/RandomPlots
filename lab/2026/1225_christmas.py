"""
12 Ways to Say Merry Christmas, 12 Ideas From Maths

Merry Christmas in 12 languages, written with 4,000 lights. Every change of language
is a different piece of mathematics:

English → Spanish: the Koch snowflake
→ Japanese: the Lorenz attractor
→ French: Fourier circles
→ Arabic: the golden-angle spiral of a sunflower
→ German: a cube turning in four dimensions
→ Hindi: the Hilbert curve, a line that fills a square
→ Italian: the bell curve
→ Ukrainian: a Sierpinski Christmas tree
→ Chinese: a Möbius transformation
→ Portuguese: Conway's Game of Life
→ Korean: the Mandelbrot set
→ English: a trefoil knot

Which one is your favourite?

The tune is We Wish You a Merry Christmas, synthesized in NumPy.

Made with Python, NumPy, SciPy, Numba & OpenCV.
#merrychristmas #fractals #mathart #generativeart #randomplots
"""

import gc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from loguru import logger
from numba import njit
from scipy.optimize import linear_sum_assignment
from scipy.signal import convolve2d
from scipy.spatial import cKDTree

from common import audio
from common.image_processing import ImageProcessingSettings
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    frame_count,
    hex_to_bgr,
    render_frames,
    smoothstep,
)

# The video opens on the words "Merry Christmas", so it needs no HOOK line.

# --- Timing: a loop -----------------------------------------------------------------
STEP = 5.0 / 3.0  # seconds per language (two bars of a carol in 3/4 at 216 BPM)
LANGUAGES = 12
DURATION = STEP * LANGUAGES  # 20 s
FRAME_COUNT = frame_count(DURATION)
HOLD = 0.5  # s a greeting stands complete; the rest of STEP is the morph

# --- The greetings ------------------------------------------------------------------
LETTERS = Path(__file__).with_suffix(".npz")  # drawn by tools.christmas_letters
LIGHTS = 4000
RELAXATIONS = 25  # Lloyd steps that spread the lights evenly over the letters
TEXT_Y = 720  # px: centre of the greeting
LABEL_Y = 1060  # px: centre of the language's name

# --- The Fourier series ---------------------------------------------------------------
SAMPLES = 2048  # points along every outline
HARMONICS = 400  # circles per direction of rotation in a complete outline
FILL_FROM = 0.80  # the lights inside the letters fade in over the last part of the sum
EPICYCLES = 9  # circles drawn per outline, slowest first
MIN_RADIUS = 2.5  # px: smaller circles are not drawn
PEN_TURNS = 1.5  # turns of every pen during one morph
PEN_TAIL = 0.07  # length of the pen's bright tail, in turns
LINE_GAIN, PEN_GAIN = 0.32, 2.2  # brightness of the outline, and of the pen on top
LINE_COLOUR, PEN_COLOUR = "#ffc861", "#fff4d8"
CIRCLE_COLOUR, CIRCLE_GAIN = "#8fd0ff", 0.7

# --- The other morphs: the lights fly into a shape, it moves, and they fly out ------------
ARRIVE, LEAVE = 0.30, 0.70  # parts of a morph: lights all in the shape, start to leave
CENTRE = np.array([WIDTH / 2, 705.0])  # px: middle of every shape
RADIUS = 335.0  # px: its size
AUCTION_EPS = 2000.0, 0.5  # px²: first and last bid increment (see transport)
TRAIL = 4  # positions per frame along a light's path (motion blur)
SHUTTER = 1.0 / 50  # s covered by them
CELL = 8  # px: one cell of the Game of Life
GENERATIONS = 11  # steps of Life played forwards from one text, then back to the next
POLES = 540 + 385j, 540 + 1040j  # px: source and sink of the Möbius flow
FLOW = 4.6 + 4.2j  # log of its multiplier over one morph: stretch + i·turn

# --- Sound: We Wish You a Merry Christmas, traditional, in G ---------------------------
SOUND = "music_box"  # a key of SOUNDS; an --audio-only tag naming one overrides it
SOUNDS = {  # tag: (lead voice, its octave, sustained voice, its level)
    "music_box": (audio.bell, 1, audio.choir, 0.34),
    "piano": (audio.piano, 0, audio.strings, 0.30),
}
# (MIDI note, beats), starting on the upbeat
VERSE = [(62, 1), (67, 1), (67, 0.5), (69, 0.5), (67, 0.5), (66, 0.5)]
VERSE += [
    (64, 1),
    (64, 1),
    (64, 1),
    (69, 1),
    (69, 0.5),
    (71, 0.5),
    (69, 0.5),
    (67, 0.5),
]
VERSE += [
    (66, 1),
    (62, 1),
    (62, 1),
    (71, 1),
    (71, 0.5),
    (72, 0.5),
    (71, 0.5),
    (69, 0.5),
]
VERSE += [(67, 1), (64, 1), (62, 0.5), (62, 0.5), (64, 1), (69, 1), (66, 1), (67, 2)]
TIDINGS = [
    (62, 1),
    (67, 1),
    (67, 1),
    (67, 1),
    (66, 2),
    (66, 1),
    (67, 1),
    (66, 1),
    (64, 1),
]
TIDINGS += [(62, 2), (69, 1), (71, 1), (69, 1), (67, 1), (74, 1), (62, 1), (62, 0.5)]
TIDINGS += [(62, 0.5), (64, 1), (69, 1), (66, 1), (67, 2)]
TUNE = VERSE + TIDINGS + VERSE
HARMONY = "G C A D B Em C+D G  G D A D G D C+D G  G C A D B Em C+D G"  # one per bar
CHORDS = {  # root, third and fifth, in close position
    "G": (55, 59, 62),
    "C": (60, 64, 67),
    "A": (57, 61, 64),
    "D": (62, 66, 69),
    "B": (59, 63, 66),
    "Em": (52, 55, 59),
}

# --- The scene ----------------------------------------------------------------------
HORIZON = 1230  # px: the far shore of the frozen lake
SKY = ["#040817", "#0a1a3a", "#16375c", "#2c5a78"]  # top to horizon
LIGHT_COLOURS = [  # (colour, share of the lights)
    ("#ffb638", 0.60),
    ("#ffe3a8", 0.16),
    ("#ff2a20", 0.14),
    ("#1fe06a", 0.10),
]
LABEL_COLOUR = "#e8eef8"
CORE_SIGMA = 1.55  # px: radius of one light
CORE_GAIN = 27.0
BLOOMS = [(7, 4.0), (38, 6.5)]  # (sigma in px, gain) of the glow around the lights
REFLECTION = 0.5
SNOWLIGHT = 2.6  # how strongly the greeting lights up the snow below it
STARS = 420
FLAKES = [(150, 1.6, 1, 0.45), (90, 2.8, 2, 0.6), (34, 5.5, 3, 0.55)]
# (number, radius px, falls per loop, opacity), far to near


def spread_points(mask, count, rng):
    """`count` points spread evenly over the ink of `mask` (Lloyd relaxation), (x, y)."""
    ys, xs = np.nonzero(mask > 127)
    ink = np.stack([xs, ys], 1).astype(np.float64)
    points = ink[rng.choice(len(ink), count, replace=False)]
    for _ in range(RELAXATIONS):
        nearest = cKDTree(points).query(ink, workers=-1)[1]
        n = np.bincount(nearest, minlength=count)
        total = np.stack([np.bincount(nearest, ink[:, k], count) for k in (0, 1)], 1)
        points = np.where(n[:, None] > 0, total / np.maximum(n, 1)[:, None], points)
    return points


def outlines(mask, corner):
    """
    The closed outlines of a greeting as Fourier coefficients: a complex array (outline,
    SAMPLES) in FFT order, z(θ) = Σ c_n e^{inθ}, and whether each one is a hole. Every
    outline is sampled evenly along its length and runs the same way round.
    """
    zoom = 4
    big = cv2.resize(mask, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    big = np.pad(cv2.GaussianBlur(big, (0, 0), 2.0), 4)
    ink = (big > 127).astype(np.uint8)
    found, tree = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    series, holes = [], []
    for contour, (_, _, _, parent) in zip(found, tree[0]):
        if cv2.contourArea(contour) < 30 * zoom**2:
            continue
        z = contour[:, 0, 0] + 1j * contour[:, 0, 1]
        z = (z - 4 * (1 + 1j) + 0.5) / zoom + complex(*corner)
        if np.sum((np.conj(z) * np.roll(z, -1)).imag) < 0:
            z = z[::-1]
        closed = np.append(z, z[0])
        along = np.concatenate([[0], np.cumsum(np.abs(np.diff(closed)))])
        z = np.interp(np.arange(SAMPLES) / SAMPLES * along[-1], along, closed)
        series.append(np.fft.fft(z) / SAMPLES)
        holes.append(parent >= 0)
    return np.array(series), np.array(holes)


def pair_up(a, holes_a, b, holes_b):
    """
    Which outline turns into which, by least total cost. Every outline of both greetings
    is used; where one side has fewer, some of its outlines split in two or more.
    """
    if len(a) > len(b):
        j, i = pair_up(b, holes_b, a, holes_a)
        return i, j
    copies = int(np.ceil(len(b) / len(a)))
    distance = np.abs(a[:, None, 0] - b[None, :, 0])
    size = np.abs(np.abs(a[:, None, 1]) - np.abs(b[None, :, 1]))
    cost = (distance + size + 60 * (holes_a[:, None] != holes_b[None])) ** 2
    tiled = np.concatenate([cost + (c > 0) * 1e9 for c in range(copies)])
    rows, cols = linear_sum_assignment(tiled)
    return rows % len(a), cols


def align(a, b):
    """
    Start `b` at the point of its outline that makes its ellipse (n = ±1) closest to the
    ellipse of `a`, so that the morph doesn't spin it.
    """
    n = np.fft.fftfreq(SAMPLES, 1 / SAMPLES)
    phi = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    gap = np.abs(a[1] - b[1] * np.exp(1j * phi)) ** 2
    gap += np.abs(a[-1] - b[-1] * np.exp(-1j * phi)) ** 2
    return b * np.exp(1j * n * phi[np.argmin(gap)])


@njit(nogil=True, cache=True, fastmath=True)
def transport(a, b, eps_start, eps_end):
    """
    The order of `b` that minimises the summed squared distance from `a`, by Bertsekas'
    auction with ε-scaling: every light bids for the place it values most, raising its
    price, until all are settled. The mean squared distance is within `eps_end` px² of
    the optimum. (Same answer as scipy's linear_sum_assignment, far sooner.)
    """
    n = len(a)
    price = np.zeros(n)
    place = np.empty(n, np.int64)  # light -> place
    owner = np.empty(n, np.int64)  # place -> light
    queue = np.empty(n, np.int64)
    eps = eps_start
    while True:
        place[:] = -1
        owner[:] = -1
        queue[:] = np.arange(n)
        waiting = n
        while waiting > 0:
            waiting -= 1
            i = queue[waiting]
            x, y = a[i, 0], a[i, 1]
            best, second, j = np.inf, np.inf, -1
            for k in range(n):
                dx, dy = x - b[k, 0], y - b[k, 1]
                value = dx * dx + dy * dy + price[k]
                if value < second:
                    if value < best:
                        second, best, j = best, value, k
                    else:
                        second = value
            price[j] += second - best + eps
            if owner[j] >= 0:
                place[owner[j]] = -1
                queue[waiting] = owner[j]
                waiting += 1
            owner[j] = i
            place[i] = j
        if eps <= eps_end:
            return place
        eps = max(eps / 5.0, eps_end)


def splat(px, py, colours, height, width):
    """Add points at sub-pixel positions (bilinear) to a new (height, width, 3) image."""
    x0, y0 = np.floor(px).astype(np.int64), np.floor(py).astype(np.int64)
    fx, fy = px - x0, py - y0
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < width - 1) & (y0 < height - 1)
    x0, y0, fx, fy, colours = x0[ok], y0[ok], fx[ok], fy[ok], colours[ok]
    base = y0 * width + x0
    index = np.concatenate([base, base + 1, base + width, base + width + 1])
    share = np.concatenate([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
    out = np.empty((height * width, 3), np.float32)
    for c in range(3):
        weights = share * np.tile(colours[:, c], 4)
        out[:, c] = np.bincount(index, weights, height * width)
    return out.reshape(height, width, 3)


def linear(colour):
    """'#rrggbb' as linear-light BGR."""
    return (np.array(hex_to_bgr(colour), np.float32) / 255) ** 2.2


def pine(canvas, x, base, height, colour, snow, rng):
    """One snow-dusted pine on a 2x supersampled canvas."""
    tiers = 9
    for k in range(tiers):
        u = k / tiers
        top = base - height * (1 - 0.86 * u)
        low = top + height * (0.16 + 0.10 * u)
        half = height * (0.035 + 0.20 * u) * rng.uniform(0.88, 1.1)
        droop = 0.03 * height
        tier = np.array(
            [
                [x, top],
                [x + half, low],
                [x + 0.45 * half, low - droop],
                [x, low + 0.3 * droop],
                [x - 0.45 * half, low - droop],
                [x - half, low],
            ]
        )
        cv2.fillPoly(canvas, [np.int32(tier)], colour, cv2.LINE_AA)
        for side in (-1, 1):  # snow along the outer edge of both sides
            cap = np.array(
                [
                    [x, top],
                    [x + side * half, low],
                    [x + side * 0.72 * half, low - 0.55 * droop],
                    [x + side * 0.42 * half, low - 2.2 * droop],
                ]
            )
            cv2.fillPoly(canvas, [np.int32(cap)], snow, cv2.LINE_AA)


def scenery(rng):
    """
    The static landscape down to the horizon: sky, hills and pines, as linear-light
    BGR, and a mask of what stands in front of the stars.
    """
    stops = np.array([linear(c) for c in SKY])
    y = np.linspace(0, 1, HORIZON) ** 1.3
    column = np.stack(
        [np.interp(y, np.linspace(0, 1, len(stops)), stops[:, c]) for c in range(3)], 1
    )
    sky = np.repeat(column[:, None, :], WIDTH, 1).astype(np.float32)

    layer = np.zeros((2 * HORIZON, 2 * WIDTH, 3), np.uint8)
    cover = np.zeros((2 * HORIZON, 2 * WIDTH), np.uint8)
    x = np.arange(0, 2 * WIDTH + 8, 8)

    def ridge(level, amplitude, colour):
        phases = rng.uniform(0, 2 * np.pi, 3)
        waves = sum(
            np.sin(x / (2 * WIDTH) * 2 * np.pi * f + p) / f
            for f, p in zip((0.8, 1.7, 3.1), phases)
        )
        line = 2 * (HORIZON - level) - 2 * amplitude * waves
        shape = np.concatenate(
            [np.stack([x, line], 1), [[2 * WIDTH, 2 * HORIZON], [0, 2 * HORIZON]]]
        )
        cv2.fillPoly(layer, [np.int32(shape)], colour, cv2.LINE_AA)
        cv2.fillPoly(cover, [np.int32(shape)], 255, cv2.LINE_AA)
        return line

    def trees(xs, heights, line, colour, snow):
        for tx, th in zip(xs, heights):
            base = np.interp(tx, x, line) + 6
            pine(layer, tx, base, th, colour, snow, rng)

    far = ridge(74, 26, hex_to_bgr("#3b6180"))
    trees(
        rng.uniform(0, 2 * WIDTH, 60),
        rng.uniform(50, 100, 60),
        far,
        hex_to_bgr("#27465f"),
        hex_to_bgr("#4d728e"),
    )
    near = ridge(26, 10, hex_to_bgr("#6f8fa9"))
    # A forest that is tall at the sides and opens in the middle, under the text.
    side = np.concatenate(
        [rng.uniform(-60, 620, 17), rng.uniform(2 * WIDTH - 620, 2 * WIDTH + 60, 17)]
    )
    edge = np.clip(1 - np.minimum(side, 2 * WIDTH - side) / 620, 0, 1)
    order = np.argsort(edge)
    trees(
        side[order],
        (90 + 330 * edge**1.4 * rng.uniform(0.7, 1.1, len(side)))[order],
        near,
        hex_to_bgr("#0d2233"),
        hex_to_bgr("#7d9db6"),
    )
    drawn = np.maximum(cover, (layer.max(2) > 0).astype(np.uint8) * 255)
    drawn = cv2.resize(drawn, (WIDTH, HORIZON), interpolation=cv2.INTER_AREA)
    layer = cv2.resize(layer, (WIDTH, HORIZON), interpolation=cv2.INTER_AREA)
    alpha = drawn[:, :, None].astype(np.float32) / 255
    # `layer` is already premultiplied by the 2x coverage, on black
    land = (layer.astype(np.float32) / 255) ** 2.2
    return sky * (1 - alpha) + land, alpha


# --- Shapes ------------------------------------------------------------------------------
# Each returns `shape(u)`: where the LIGHTS are at u in [0, 1] of the morph, centred on 0
# with radius about 1 (y up), and optionally their brightness.


def settle(levels, x):
    """Glide through a list of arrays: x = 0 is the first, 1 the last."""
    x = np.clip(x, 0, 1) * (len(levels) - 1)
    i = min(int(x), len(levels) - 2)
    return levels[i] + (levels[i + 1] - levels[i]) * smoothstep(x - i)


def koch_snowflake(rng):
    """Every side grows a smaller triangle on its middle third, four times over."""
    curve = np.exp(1j * (np.pi / 2 - 2 * np.pi / 3 * np.arange(4)))
    levels = [curve]
    for _ in range(4):
        a, d = curve[:-1], (curve[1:] - curve[:-1]) / 3
        peak = a + d + d * np.exp(1j * np.pi / 3)
        curve = np.append(np.stack([a, a + d, peak, a + 2 * d], 1).ravel(), curve[-1])
        levels.append(curve)
    rings = []
    for size, share in ((1.0, 0.60), (0.60, 0.27), (0.30, 0.13)):
        n = round(share * LIGHTS)
        # the same light keeps the same place in the subdivision at every level
        place = np.arange(n) / n
        ring = [
            size
            * np.interp(place * (len(c) - 1), np.arange(len(c)), c)
            * np.exp(1j * (size < 0.9) * np.pi / 6)
            for c in levels
        ]
        rings.append(ring)
    levels = [np.concatenate(parts) for parts in zip(*rings)]
    return lambda u: settle(levels, (u - 0.18) / 0.42) * np.exp(1j * (u - 0.5))


def lorenz_attractor(rng):
    """All the lights ride one orbit of Lorenz's equations (σ = 10, ρ = 28, β = 8/3)."""

    def flow(p):
        return np.array(
            [
                10 * (p[1] - p[0]),
                p[0] * (28 - p[2]) - p[1],
                p[0] * p[1] - 8 / 3 * p[2],
            ]
        )

    dt, every = 0.004, 4
    p, orbit = np.array([1.0, 1.0, 20.0]), []
    for step in range(2000 + (LIGHTS + 400) * every):
        k1 = flow(p)
        k2 = flow(p + dt / 2 * k1)
        k3 = flow(p + dt / 2 * k2)
        k4 = flow(p + dt * k3)
        p = p + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if step >= 2000:
            orbit.append(p)
    orbit = np.array(orbit)
    ticks = np.arange(LIGHTS)

    def shape(u):
        at = ticks * every + 1000 * u  # orbit steps
        i = at.astype(int)
        q = orbit[i] + (orbit[i + 1] - orbit[i]) * (at - i)[:, None]
        turn = 0.9 * (u - 0.5)
        x = q[:, 0] * np.cos(turn) - q[:, 1] * np.sin(turn)
        return (x + 1j * (q[:, 2] - 25)) / 21

    return shape


def golden_spiral(rng):
    """Light n sits at n times one fixed angle, which winds up to the golden angle."""
    n = np.arange(LIGHTS)
    golden = np.pi * (3 - np.sqrt(5))
    radius = np.sqrt((n + 0.5) / LIGHTS)

    def shape(u):
        off = 0.0035 * (1 - smoothstep(u / 0.55))
        return radius * np.exp(1j * (n * (golden + off) + 0.8 * u))

    return shape


def tesseract(rng):
    """The 32 edges of a 4D cube, turning in two planes at once, in perspective."""
    corners = np.array(
        [[(c >> b & 1) * 2 - 1 for b in range(4)] for c in range(16)], float
    )
    edges = [(c, c | 1 << b) for c in range(16) for b in range(4) if not c >> b & 1]
    which = np.arange(LIGHTS) % len(edges)
    place = (np.arange(LIGHTS) // len(edges) + 0.5) / (LIGHTS / len(edges))
    a, b = np.array(edges)[which].T
    p = corners[a] + (corners[b] - corners[a]) * place[:, None]

    def shape(u):
        q = p.copy()
        for i, j, turn in ((0, 3, 1.9 * u + 0.3), (1, 2, 1.1 * u + 0.5), (0, 2, 0.6)):
            c, s = np.cos(turn), np.sin(turn)
            q[:, i], q[:, j] = c * q[:, i] - s * q[:, j], s * q[:, i] + c * q[:, j]
        q = q[:, :3] / (3.0 - q[:, 3:])
        depth = 1 / (3.2 - q[:, 2])
        return 3.0 * (q[:, 0] + 1j * q[:, 1]) * depth, 2.9 * depth

    return shape


def hilbert_curve(rng):
    """One line that visits every cell of an ever finer grid: orders 1 to 5."""

    def curve(order):
        z = np.array([0j])
        for _ in range(order):  # four copies, the outer two turned
            flip = 1j * np.conj(z)
            z = np.concatenate([flip - 1 - 1j, z - 1 + 1j, z + 1 + 1j, 1 - 1j - flip])
            z = z / 2
        return z

    place = np.arange(LIGHTS) / (LIGHTS - 1)
    levels = []
    for order in range(1, 6):
        z = curve(order)
        levels.append(np.interp(place * (len(z) - 1), np.arange(len(z)), z))
    return lambda u: settle(levels, (u - 0.18) / 0.45)


def bell_curve(rng):
    """Each light falls left or right 30 times: the piles follow the binomial law."""
    columns, across = 31, 6
    column = rng.binomial(columns - 1, 0.5, LIGHTS)
    stack = np.zeros(LIGHTS)
    for c in range(columns):
        inside = np.flatnonzero(column == c)
        stack[inside] = np.arange(len(inside))
    x = (column - (columns - 1) / 2) * 29 + (stack % across - (across - 1) / 2) * 4.5
    y = (stack // across) * 4.8
    rest = (x + 1j * (y - 280)) / RADIUS
    late = 0.30 * y / y.max() + 0.06 * rng.random(LIGHTS)

    def shape(u):
        fall = np.clip((u - late) / 0.24, 0, 1)
        return rest + 1j * 2.2 * (1 - fall**2)

    return shape


def sierpinski_tree(rng):
    """Cut the middle out of a triangle, then out of the three left, and so on."""
    corners = np.array([1.05j, -0.86 - 0.95j, 0.86 - 0.95j])
    a, b = rng.random(LIGHTS), rng.random(LIGHTS)
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    seed = corners[0] + a * (corners[1] - corners[0]) + b * (corners[2] - corners[0])
    digits = np.stack([rng.permutation(np.arange(LIGHTS) % 3) for _ in range(6)])
    levels = []
    for depth in range(7):
        z = seed
        for d in digits[:depth][::-1]:
            z = (z + corners[d]) / 2
        levels.append(z)
    trunk = np.arange(LIGHTS) < 160
    block = rng.uniform(-0.09, 0.09, 160) + 1j * rng.uniform(-1.14, -0.97, 160)
    for z in levels:
        z[trunk] = block
    return lambda u: settle(levels, (u - 0.15) / 0.45)


def mandelbrot_set(rng):
    """
    The curves |z_n(c)| = 2 for z ↦ z² + c close in on the Mandelbrot set as n grows. The
    last two levels are the points at a small estimated distance from the set, which
    keeps its thin antenna.
    """
    zoom = 400  # px per unit
    x, y = np.meshgrid(np.arange(-2.3, 1.6, 1 / zoom), np.arange(-1.9, 1.9, 1 / zoom))
    c = x + 1j * y
    z, dz = np.zeros_like(c), np.zeros_like(c)
    inside = np.ones(c.shape, bool)
    masks = []
    for n in range(1, 151):
        dz = np.where(inside, 2 * z * dz + 1, dz)
        z = np.where(inside, z * z + c, z)
        inside &= np.abs(z) <= 2
        if n in (2, 3, 4, 5, 6, 8, 10, 13):
            masks.append(inside.copy())
    c, w, dw = c.ravel(), z.ravel(), dz.ravel()
    for _ in range(4):  # a few steps more make the distance estimate accurate
        w, dw = np.where(np.abs(w) > 2, w * w + c, w), np.where(
            np.abs(w) > 2, 2 * w * dw + 1, dw
        )
    size = np.abs(w)
    distance = np.where(
        size > 2, size * np.log(np.maximum(size, 2)) / np.maximum(np.abs(dw), 1), 0
    ).reshape(inside.shape)
    masks += [distance < 0.012, distance < 0.005]
    levels = []
    for mask in masks:
        found, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        edge = max(found, key=len)[:, 0].astype(float)
        edge = edge[:, 0] / zoom - 2.3 + 1j * (edge[:, 1] / zoom - 1.9)
        if np.sum((np.conj(edge) * np.roll(edge, -1)).imag) < 0:
            edge = edge[::-1]
        # start on the real axis, at the right; smooth away the pixel steps
        start = np.argmin(np.where(edge.real > 0, np.abs(edge.imag), 9))
        edge = np.roll(edge, -start)
        ring = np.concatenate([edge[-2:], edge, edge[:2]])
        edge = np.convolve(ring, np.ones(5) / 5, "valid")
        edge = np.append(edge, edge[0])
        length = np.concatenate([[0], np.cumsum(np.abs(np.diff(edge)))])
        at = np.linspace(0, length[-1], LIGHTS, endpoint=False)
        levels.append((np.interp(at, length, edge) + 0.72) * 0.80)
    count = len(levels) - 1

    def shape(u):
        x = np.clip((u - 0.10) / 0.45, 0, 1) * count
        i = min(int(x), count - 1)
        return levels[i] + (levels[i + 1] - levels[i]) * (x - i)

    return shape


def trefoil_knot(rng):
    """A tube of lights around the simplest knot, turning in space."""
    turns = np.arange(LIGHTS) / LIGHTS * 2 * np.pi
    around = np.arange(LIGHTS) * np.pi * (3 - np.sqrt(5))

    def knot(t):
        return np.stack(
            [
                np.sin(t) + 2 * np.sin(2 * t),
                np.cos(t) - 2 * np.cos(2 * t),
                -np.sin(3 * t),
            ],
            1,
        )

    tangent = knot(turns + 1e-3) - knot(turns - 1e-3)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = np.cross(tangent, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    up = np.cross(side, tangent)
    tube = np.cos(around)[:, None] * side + np.sin(around)[:, None] * up
    p = (knot(turns) + 0.30 * tube) / 3.1

    def shape(u):
        yaw, spin = 1.5 * (u - 0.5), 1.0 * u
        x = p[:, 0] * np.cos(spin) - p[:, 1] * np.sin(spin)
        y = p[:, 0] * np.sin(spin) + p[:, 1] * np.cos(spin)
        x, z = (
            x * np.cos(yaw) + p[:, 2] * np.sin(yaw),
            p[:, 2] * np.cos(yaw) - x * np.sin(yaw),
        )
        return x + 1j * y, np.clip(0.95 + 1.5 * z, 0.12, 1.7)

    return shape


def life(mask, corner):
    """Conway's Game of Life started from a text: the live cells' centres, in px."""
    h, w = mask.shape
    x0, y0 = corner[0] % CELL, corner[1] % CELL
    page = np.zeros((HORIZON // CELL + 1, WIDTH // CELL + 1), np.uint8)
    big = np.zeros((page.shape[0] * CELL, page.shape[1] * CELL), np.float32)
    x, y = int(corner[0]), int(corner[1])
    big[y : y + h, x : x + w] = mask / 255
    page = cv2.resize(big, page.shape[::-1], interpolation=cv2.INTER_AREA) > 0.45
    history = []
    ring = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]])
    for _ in range(GENERATIONS + 1):
        rows, cols = np.nonzero(page)
        history.append((cols, rows))
        near = convolve2d(page.astype(int), ring, "same")
        page = (near == 3) | (page & (near == 2))
    return history


SHAPES = {
    "snowflake": koch_snowflake,
    "lorenz": lorenz_attractor,
    "golden": golden_spiral,
    "tesseract": tesseract,
    "hilbert": hilbert_curve,
    "bell": bell_curve,
    "tree": sierpinski_tree,
    "mandelbrot": mandelbrot_set,
    "knot": trefoil_knot,
}
MORPHS = ["snowflake", "lorenz", "fourier", "golden", "tesseract", "hilbert", "bell"]
MORPHS += ["tree", "mobius", "life", "mandelbrot", "knot"]  # one per change of language


def damped(note, seconds):
    """A struck note that a hand mutes after `seconds`: cut, with a soft 0.2 s fade."""
    n, fade = int(seconds * audio.SAMPLE_RATE), int(0.2 * audio.SAMPLE_RATE)
    note = note[:n].copy()
    note[-fade:] *= np.cos(np.linspace(0, np.pi / 2, fade)) ** 2
    return note


def soundtrack(sound, rng):
    """
    The traditional carol We Wish You a Merry Christmas, in 24 bars of 3/4 that fill the
    loop: every greeting lands on a downbeat and holds two bars. A struck lead plays
    TUNE; a harp plays bass and chord (oom-pah-pah), a soft choir or string section holds
    the harmony, and sleigh bells mark the beats.
    """
    lead, octave, bed, level = sound
    beat = STEP / 6
    track = audio.silence(DURATION)
    at = -1.0  # the upbeat; it wraps to the end of the loop
    for note, length in TUNE:
        hz = float(audio.midi_to_hz(note + 12 * octave))
        accent = 0.62 if at % 3 == 0 else 0.48
        audio.add(
            track,
            audio.pan(damped(lead(hz, accent), 1.1), 0.12),
            (at * beat) % DURATION,
        )
        sparkle = damped(audio.bell(2 * hz, 0.10), 1.1)
        audio.add(track, audio.pan(sparkle, -0.4), (at * beat) % DURATION)
        at += length
    assert at == 71, at  # 24 bars of 3 beats, less the upbeat

    chords = [bar.split("+") for bar in HARMONY.split()]
    for bar, names in enumerate(chords):
        for b in range(3):
            root, third, fifth = CHORDS[names[-1] if b == 2 else names[0]]
            when = (3 * bar + b) * beat
            if b == 0 or (b == 2 and len(names) > 1):
                bass = damped(audio.pluck(float(audio.midi_to_hz(root - 12)), 0.5), 1.0)
                audio.add(track, audio.pan(bass, 0.0), when)
            if b > 0:
                for note, side in ((third, -0.3), (fifth, 0.3)):
                    chord = damped(
                        audio.pluck(float(audio.midi_to_hz(note)), 0.24), 0.7
                    )
                    audio.add(track, audio.pan(chord, side), when)
        for j, name in enumerate(names):
            length = 3 * beat if len(names) == 1 else (2 - j) * beat
            start = (3 * bar + 2 * j) * beat
            for note in CHORDS[name]:
                hz = float(audio.midi_to_hz(note))
                audio.add(
                    track, bed(hz, length, level, attack=0.25, release=0.6), start
                )
    for b in range(72):
        ring = audio.tick(rng, 0.30 if b % 3 == 0 else 0.16, decay=0.07, tone=7500.0)
        audio.add(track, audio.pan(ring, 0.25), b * beat)
    return audio.master(audio.reverb(track, rng, 2.2, 0.25, tone=5000.0))


def generate(settings: ImageProcessingSettings = None):
    """
    A loop through LANGUAGES greetings, each change of language (MORPHS) being a
    different mathematical object.

    Lights: LIGHTS points spread by Lloyd relaxation over the ink of each greeting
    (LETTERS). For the morphs in SHAPES they fly from A into a moving shape and out to B;
    who goes where is the assignment with the least total squared distance. Lights keep
    their colour and twinkle; on the last morph these cross-fade to those of frame 0.

    fourier: each outline is z(θ) = Σ c_n e^{inθ}, |n| ≤ N. N falls to 1 with A's
    coefficients, leaving ellipses, and climbs back with B's; the circles are drawn.
    mobius: every point z follows (w - p)/(w - q) = e^{τ·FLOW} (z - p)/(z - q), so A
    spirals into the sink q while B unwinds out of the source p.
    life: A's cells run GENERATIONS steps of Conway's rules, then B's run backwards.

    Render: additive points in linear light, splatted at TRAIL positions within the
    shutter, with blooms at quarter size. The lake is the scene above HORIZON mirrored
    through a remap whose ripples have integer cycles; stars and snow also have integer
    cycles per loop. Every frame is a pure function of t, so frames render on the thread
    pool.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    # --- Outlines, their pairs, and the lights inside ---
    letters = np.load(LETTERS)
    codes = [str(c) for c in letters["order"]]
    assert len(codes) == LANGUAGES
    masks = [letters[f"{code}_text"] for code in codes]
    corners = [
        np.array([(WIDTH - m.shape[1]) / 2, TEXT_Y - m.shape[0] / 2]) for m in masks
    ]
    points = [spread_points(m, LIGHTS, rng) + c for m, c in zip(masks, corners)]

    # Fourier: outlines of the two greetings, paired
    k = MORPHS.index("fourier")
    a, holes_a = outlines(masks[k], corners[k])
    b, holes_b = outlines(masks[k + 1], corners[k + 1])
    i, j = pair_up(a, holes_a, b, holes_b)
    target = np.array([align(a[p], b[q]) for p, q in zip(i, j)])
    circles = a[i], target, 1 / np.bincount(i)[i], 1 / np.bincount(j)[j]

    # Life: the history of both greetings
    k = MORPHS.index("life")
    lives = [life(masks[q], corners[q]) for q in (k, k + 1)]

    # Shapes, and which light takes which place in them
    shapes = {name: make(rng) for name, make in SHAPES.items()}

    def place(name, u):
        """Screen positions and brightness of a shape's lights."""
        found = shapes[name](u)
        z, shade = found if isinstance(found, tuple) else (found, None)
        xy = CENTRE + RADIUS * np.stack([z.real, -z.imag], 1)
        return xy, (np.ones(LIGHTS) if shade is None else shade)

    jobs = {}
    with ThreadPoolExecutor() as pool:
        for k, name in enumerate(MORPHS):
            if name in shapes:
                come = place(name, ARRIVE)[0]
                go = place(name, LEAVE)[0]
                jobs[k] = (
                    pool.submit(transport, points[k], come, *AUCTION_EPS),
                    pool.submit(
                        transport, go, points[(k + 1) % LANGUAGES], *AUCTION_EPS
                    ),
                )
    seats = {k: (enter.result(), leave.result()) for k, (enter, leave) in jobs.items()}
    # who[k][i]: which light stands at point i of greeting k
    who = [np.arange(LIGHTS)]
    for k in range(LANGUAGES):
        ident = who[-1].copy()
        if k in seats:
            enter, leave = seats[k]
            ident[leave[enter]] = who[-1]
        who.append(ident)
    order_n = np.abs(np.fft.fftfreq(SAMPLES, 1 / SAMPLES))
    theta = np.arange(SAMPLES) / SAMPLES  # in turns
    epicycles = [n for m in range(1, EPICYCLES) for n in (m, -m)][:EPICYCLES]

    shares = np.array([share for _, share in LIGHT_COLOURS])
    palette = np.array([linear(c) for c, _ in LIGHT_COLOURS])
    colours = palette[rng.choice(len(palette), LIGHTS, p=shares / shares.sum())]
    twinkle_rate = rng.integers(8, 26, LIGHTS)
    twinkle_phase = rng.uniform(0, 2 * np.pi, LIGHTS)

    # --- Scenery ---
    land, cover = scenery(rng)
    star_xy = np.stack([rng.uniform(0, WIDTH, STARS), rng.uniform(0, 1050, STARS)], 1)
    star_size = rng.pareto(2.2, STARS).clip(0, 5) * 0.5 + 0.25
    star_rate = rng.integers(3, 12, STARS)
    star_phase = rng.uniform(0, 2 * np.pi, STARS)
    flakes = []
    for number, radius, falls, opacity in FLAKES:
        flakes.append(
            (
                rng.uniform(0, 1, (number, 2)),
                radius * rng.uniform(0.7, 1.3, number),
                falls + rng.integers(0, 2, number),
                rng.uniform(0, 2 * np.pi, number),
                rng.integers(2, 5, number),
                opacity,
            )
        )
    labels = [letters[f"{code}_label"].astype(np.float32) / 255 for code in codes]
    label_ink = linear(LABEL_COLOUR)

    depth = np.arange(HEIGHT - HORIZON, dtype=np.float32)
    grid_x, grid_d = np.meshgrid(np.arange(WIDTH, dtype=np.float32), depth)
    nearness = grid_d / depth[-1]
    fade = (REFLECTION * (1 - 0.55 * nearness))[:, :, None]
    ice = linear("#274a66") * 0.35
    dither = rng.uniform(-0.7, 0.7, (HEIGHT, WIDTH, 1)).astype(np.float32)

    line_ink, pen_ink = linear(LINE_COLOUR), linear(PEN_COLOUR)
    circle_ink = linear(CIRCLE_COLOUR) * CIRCLE_GAIN

    p, q = POLES

    def progress(seconds):
        """Greeting k and morph position m in [0, 1]."""
        k, u = divmod(seconds % DURATION, STEP)
        return int(k) % LANGUAGES, float(np.clip((u - HOLD) / (STEP - HOLD), 0, 1))

    def light_ink(k, t):
        """Colours of the lights standing at the points of greeting k."""
        glow = 1 + 0.35 * np.sin(2 * np.pi * twinkle_rate * t + twinkle_phase)
        return (colours * glow[:, None])[who[k]]

    def through_shape(k, m, t):
        a, b = points[k], points[(k + 1) % LANGUAGES]
        enter, leave = seats[k]
        shape, shade = place(MORPHS[k], m)
        shape, shade = shape[enter], shade[enter]
        come = smoothstep(m / ARRIVE)
        go = smoothstep((m - LEAVE) / (1 - LEAVE))
        landing = leave[enter]
        xy = a + (shape - a) * come
        xy = xy + (b[landing] - xy) * go
        ink = light_ink(k, t)
        if k == LANGUAGES - 1:  # hand the lights over to frame 0
            ink = ink + (light_ink(0, t)[landing] - ink) * go
        return xy, ink * (1 + (shade - 1) * come * (1 - go))[:, None]

    def through_fourier(k, m, t):
        a, b, share_a, share_b = circles
        level = float(smoothstep(abs(2 * m - 1)))
        count = HARMONICS**level
        slide = float(smoothstep((m - 0.32) / 0.36))
        keep = np.clip(count - order_n + 0.5, 0, 1)  # n = 0, ±1 are set below
        c = (a if m < 0.5 else b) * keep
        low = [0, 1, -1]
        c[:, low] = a[:, low] + (b[:, low] - a[:, low]) * slide
        share = share_a + (share_b - share_a) * slide
        z = np.fft.ifft(c, axis=1) * SAMPLES

        # Outline: brightness per unit length, with the pen's tail on top
        active = float(smoothstep(m / 0.12) * smoothstep((1 - m) / 0.12))
        length = np.abs(np.roll(z, -1, 1) - np.roll(z, 1, 1)) / 2
        pen = (PEN_TURNS * m) % 1.0
        tail = np.exp(-((pen - theta) % 1.0) / PEN_TAIL)
        weight = active * (length * share[:, None])[:, :, None]
        ink = weight * (
            LINE_GAIN * line_ink + PEN_GAIN * LINE_GAIN * tail[None, :, None] * pen_ink
        )
        inside = float(smoothstep((level - FILL_FROM) / (1 - FILL_FROM)))
        side = k if m < 0.5 else k + 1
        xy = np.concatenate(
            [np.stack([z.real.ravel(), z.imag.ravel()], 1), points[side]]
        )
        ink = np.concatenate([ink.reshape(-1, 3), inside * light_ink(side, t)])

        # The circles that carry each pen
        wheels = np.zeros((HORIZON, WIDTH), np.uint8)
        for row, s in zip(c, share):
            tone = int(255 * active * (0.45 + 0.55 * s))
            centre = row[0]
            for n in epicycles:
                radius = abs(row[n])
                tip = centre + row[n] * np.exp(2j * np.pi * n * pen)
                if radius >= MIN_RADIUS and tone > 0:
                    at = (int(centre.real * 16), int(centre.imag * 16))
                    to = (int(tip.real * 16), int(tip.imag * 16))
                    cv2.circle(wheels, at, int(radius * 16), tone, 2, cv2.LINE_AA, 4)
                    cv2.line(wheels, at, to, tone, 2, cv2.LINE_AA, 4)
                centre = tip
        return xy, ink, wheels

    def through_mobius(k, m, t):
        ease = m * m * (3 - 2 * m)
        xy, ink = [], []
        for side, tau in ((k, ease), (k + 1, ease - 1)):
            z = points[side] @ np.array([1, 1j])
            w = np.exp(tau * FLOW) * (z - p) / (z - q)
            moved = (p - w * q) / (1 - w)
            # brightness follows the area the flow gives to each light
            scale = np.abs((moved - p) * (moved - q) / ((z - p) * (z - q)))
            shown = smoothstep((0.95 - m if side == k else m - 0.05) / 0.35)
            scale = scale * float(shown) ** 0.67
            xy.append(np.stack([moved.real, moved.imag], 1))
            ink.append(light_ink(side, t) * np.clip(scale, 0, 1.6)[:, None] ** 1.5)
        return np.concatenate(xy), np.concatenate(ink)

    def stream_lines(m):
        """The spirals of the Möbius flow, from source to sink, turning with it."""
        lines = np.zeros((HORIZON, WIDTH), np.uint8)
        tone = int(150 * smoothstep(m / 0.2) * smoothstep((1 - m) / 0.2))
        s = np.linspace(-1.3, 1.3, 400)
        for j in range(10):
            w = np.exp(s * FLOW + 2j * np.pi * (j / 10 + 0.4 * m))
            z = (p - w * q) / (1 - w)
            # cut the spiral where it passes through infinity
            breaks = np.flatnonzero(np.abs(np.diff(z)) > 400) + 1
            for part in np.split(np.stack([z.real, z.imag], 1), breaks):
                line = np.int32(np.clip(part, -9000, 9000) * 16)
                cv2.polylines(lines, [line], False, tone, 2, cv2.LINE_AA, 4)
        return lines

    def through_life(k, m, t):
        x = m * (2 * GENERATIONS + 1)
        step = int(x)
        first = step <= GENERATIONS
        cols, rows = (
            lives[0][step] if first else lives[1][max(2 * GENERATIONS + 1 - step, 0)]
        )
        side = k if first else k + 1
        cells = np.stack([cols, rows], 1).astype(float) * CELL
        xy = [cells + [2 + 4 * dx, 2 + 4 * dy] for dx in (0, 1) for dy in (0, 1)]
        lit = float(smoothstep(m / 0.08) * smoothstep((1 - m) / 0.08))
        tint = colours[(cols * 7919 + rows * 104729) % LIGHTS]
        ink = [lit * 1.4 * tint] * 4
        return (
            np.concatenate(xy + [points[side]]),
            np.concatenate(ink + [(1 - lit) * light_ink(side, t)]),
        )

    special = {"mobius": through_mobius, "life": through_life}

    def light_layer(seconds):
        """The lights of a frame, splatted, and its thin blue lines (uint8) if any."""
        t = seconds / DURATION
        k, m = progress(seconds)
        wheels = None
        if m == 0:
            xy, ink = points[k], light_ink(k, t)
        elif MORPHS[k] == "fourier":
            xy, ink, wheels = through_fourier(k, m, t)
        else:
            move = special.get(MORPHS[k], through_shape)
            parts = []
            for j in range(TRAIL):
                later = seconds + (j / (TRAIL - 1) - 0.5) * SHUTTER
                k_j, m_j = progress(later)
                m_j = m_j if k_j == k else float(later > seconds)
                parts.append(move(k, m_j, t))
            xy = np.concatenate([part[0] for part in parts])
            ink = np.concatenate([part[1] for part in parts]) / TRAIL
            if MORPHS[k] == "mobius":
                wheels = stream_lines(m)
        return splat(xy[:, 0], xy[:, 1], ink, HORIZON, WIDTH), wheels

    def render(frame):
        t = frame / FRAME_COUNT
        seconds = t * DURATION
        raw, wheels = light_layer(seconds)
        small = cv2.resize(raw, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)

        # Warm light on the snow and the trees, strongest under the greeting
        spill = cv2.GaussianBlur(small.mean(0, keepdims=True), (0, 0), 30)
        spill = cv2.resize(spill, (WIDTH, 1)) * 40
        scene = land * (1 + SNOWLIGHT * cover * spill)

        # Stars
        shine = star_size * (0.7 + 0.3 * np.sin(2 * np.pi * star_rate * t + star_phase))
        dots = splat(
            star_xy[:, 0],
            star_xy[:, 1],
            np.repeat(shine[:, None], 3, 1),
            HORIZON,
            WIDTH,
        )
        scene += 2.2 * cv2.GaussianBlur(dots, (0, 0), 1.0) * (1 - cover)

        # The lights and their glow
        for sigma, gain in BLOOMS:
            bloom = cv2.GaussianBlur(small, (0, 0), sigma / 4)
            scene += gain * cv2.resize(bloom, (WIDTH, HORIZON))
        scene += CORE_GAIN * cv2.GaussianBlur(raw, (0, 0), CORE_SIGMA)

        if wheels is not None:
            scene += (wheels[:, :, None].astype(np.float32) / 255) * circle_ink

        # The language's name, while its greeting is there to read
        k, m = progress(seconds)
        alpha = 1 - float(smoothstep(min(m, 1 - m) / 0.15))
        if alpha > 0:
            mask = labels[k if m < 0.5 else (k + 1) % LANGUAGES]
            h, w = mask.shape
            y0, x0 = LABEL_Y - h // 2, (WIDTH - w) // 2
            spot = scene[y0 : y0 + h, x0 : x0 + w]
            spot += alpha * mask[:, :, None] * (label_ink - spot)

        # The frozen lake: the scene mirrored, rippling more towards the viewer
        ripple = np.zeros_like(grid_d)
        for f, q, p in ((0.055, 9, 0.0), (0.021, 5, 1.7), (0.11, 14, 4.0)):
            wave = f * grid_d / (0.35 + nearness)
            ripple += np.sin(wave + 0.004 * grid_x + 2 * np.pi * q * t + p)
        map_x = grid_x + (1.0 + 9.0 * nearness) * ripple
        map_y = HORIZON - 1 - 1.12 * grid_d + (0.8 + 5.0 * nearness) * ripple
        mirror = cv2.remap(
            scene, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
        )
        mirror = cv2.GaussianBlur(mirror, (0, 0), 1.6, sigmaY=4.0)
        image = np.concatenate([scene, mirror * fade + ice])

        # Filmic shoulder on the brightest channel, so the lights keep their colour
        # with a little white in the hottest ones; display gamma; dither against banding
        peak = image.max(2, keepdims=True)
        gain = (1 - np.exp(-1.25 * peak)) / np.maximum(peak, 1e-6)
        image = image * gain + 0.13 * np.maximum(peak - 1, 0)
        image = np.power(np.minimum(image, 1), 1 / 2.2) * 255 + dither

        # Snow, on top of everything
        snow = np.zeros((HEIGHT, WIDTH), np.uint8)
        for xy, radius, falls, phase, sways, opacity in flakes:
            y = ((xy[:, 1] + falls * t) % 1.0) * (HEIGHT + 60) - 30
            x = xy[:, 0] * WIDTH + 26 * np.sin(2 * np.pi * sways * t + phase)
            for cx, cy, r in zip(x, y, radius):
                centre = (int(round(cx * 16)), int(round(cy * 16)))
                cv2.circle(
                    snow, centre, int(r * 16), int(255 * opacity), -1, cv2.LINE_AA, 4
                )
        soft = cv2.GaussianBlur(snow, (0, 0), 1.3).astype(np.float32)[:, :, None] / 255
        image += soft * (np.float32([255, 250, 244]) - image)
        return np.clip(image + 0.5, 0, 255).astype(np.uint8)

    render_frames(settings, render, FRAME_COUNT)
    tag = settings.audio_tag if settings.audio_tag in SOUNDS else SOUND
    track = soundtrack(SOUNDS[tag], settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


if __name__ == "__main__":
    generate()
