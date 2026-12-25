"""
Every Merry Christmas Is a Sum of Circles

Merry Christmas in 12 languages, and every letter is a Fourier series: circles riding
on circles, each spinning at a whole-number speed, with a pen of light on the last one.
Enough circles can draw any outline, in any alphabet.

To change language, the circles are taken away, the fastest first. The letters lose
their corners, then their shape, until two circles are left and every shape is just
an ellipse. Then the circles of the next language join in, and the ellipses grow
into its letters. The formula shows how many are spinning.

English, Spanish, Japanese, French, Arabic, German, Hindi, Italian, Ukrainian,
Chinese, Portuguese and Korean. Which one is missing?

The tune is We Wish You a Merry Christmas, synthesized in NumPy.

Made with Python, NumPy, SciPy & OpenCV.
#fourierseries #merrychristmas #mathart #generativeart #randomplots
"""

import gc
from pathlib import Path

import cv2
import numpy as np
from loguru import logger
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from common import audio
from common.image_processing import ImageProcessingSettings
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    frame_count,
    hex_to_bgr,
    latex_mask,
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
FORMULA_SIZE = 46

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
    A loop through LANGUAGES greetings whose letters are truncated Fourier series.

    Outlines: every closed outline of a greeting (LETTERS), sampled evenly along its
    length, is z(θ) = Σ c_n e^{inθ}, the path of a pen on circles of radius |c_n| turning
    n times. Consecutive greetings A and B have their outlines paired by least cost.

    Morph: the sum keeps |n| ≤ N. N falls from HARMONICS to 1, evenly in log N with a
    rest at 1, using A's coefficients, and climbs back using B's. With N = 1 an outline
    is exactly an ellipse, c_0 + c_1 e^{iθ} + c_-1 e^{-iθ}; around that moment these three
    coefficients slide from A to B. A harmonic enters or leaves by scaling its radius.

    Render: outlines are dense additive points whose brightness is set per unit length,
    with a bright tail behind each pen, plus the first EPICYCLES circles of each. When
    the sum is nearly complete, LIGHTS points spread by Lloyd relaxation fill the ink.
    The lake is the scene above HORIZON mirrored through a remap whose ripples have
    integer cycles; stars and snow also have integer cycles per loop. Every frame is a
    pure function of t, so frames render on the thread pool.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    # --- Outlines, their pairs, and the lights inside ---
    letters = np.load(LETTERS)
    codes = [str(c) for c in letters["order"]]
    assert len(codes) == LANGUAGES
    points, series = [], []
    for code in codes:
        mask = letters[f"{code}_text"]
        corner = [(WIDTH - mask.shape[1]) / 2, TEXT_Y - mask.shape[0] / 2]
        points.append(spread_points(mask, LIGHTS, rng) + corner)
        series.append(outlines(mask, corner))
    morphs = []  # (coefficients of A, of B, brightness share of A, of B) per pair
    for k in range(LANGUAGES):
        (a, holes_a), (b, holes_b) = series[k], series[(k + 1) % LANGUAGES]
        i, j = pair_up(a, holes_a, b, holes_b)
        target = np.array([align(a[p], b[q]) for p, q in zip(i, j)])
        morphs.append((a[i], target, 1 / np.bincount(i)[i], 1 / np.bincount(j)[j]))
    logger.info(f"Outlines per greeting: {[len(s[0]) for s in series]}")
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

    def progress(seconds):
        """Greeting k, morph position m in [0, 1], log N / log HARMONICS, and N."""
        k, u = divmod(seconds, STEP)
        m = np.clip((u - HOLD) / (STEP - HOLD), 0, 1)
        level = float(smoothstep(abs(2 * m - 1)))
        return int(k) % LANGUAGES, m, level, HARMONICS**level

    def formula(count):
        tex = rf"$\sum_{{|n|\,\leq\,{count}}}\ c_n\,e^{{in\theta}}$"
        return latex_mask(tex, FORMULA_SIZE)

    shown = {
        round(progress(frame / FRAME_COUNT * DURATION)[3])
        for frame in range(FRAME_COUNT)
    }
    formulas = {} if settings.audio_only else {n: formula(n) for n in sorted(shown)}
    widest = max((mask.shape[1] for mask in formulas.values()), default=0)
    formulas = {  # flush right, so c_n e^{inθ} stays put while the count changes
        n: np.pad(mask, ((0, 0), (widest - mask.shape[1], 0)))
        for n, mask in formulas.items()
    }

    def light_layer(seconds):
        """The outlines, their pens and the lights inside, and the epicycles (uint8)."""
        t = seconds / DURATION
        k, m, level, count = progress(seconds)
        a, b, share_a, share_b = morphs[k]
        slide = float(smoothstep((m - 0.32) / 0.36))
        keep = np.clip(count - order_n + 0.5, 0, 1)  # n = 0, ±1 are set below
        c = (a if m < 0.5 else b) * keep
        low = [0, 1, -1]
        c[:, low] = a[:, low] + (b[:, low] - a[:, low]) * slide
        share = share_a + (share_b - share_a) * slide
        z = np.fft.ifft(c, axis=1) * SAMPLES

        # Outline: brightness per unit length; the pen's tail on top, only in the morph
        active = float(smoothstep(m / 0.12) * smoothstep((1 - m) / 0.12))
        length = np.abs(np.roll(z, -1, 1) - np.roll(z, 1, 1)) / 2
        pen = (PEN_TURNS * m) % 1.0
        tail = np.exp(-((pen - theta) % 1.0) / PEN_TAIL) * active
        weight = (length * share[:, None])[:, :, None]
        ink = weight * (
            LINE_GAIN * line_ink + PEN_GAIN * LINE_GAIN * tail[None, :, None] * pen_ink
        )
        x, y, inks = [z.real.ravel()], [z.imag.ravel()], [ink.reshape(-1, 3)]

        # The lights inside the letters
        inside = float(smoothstep((level - FILL_FROM) / (1 - FILL_FROM)))
        if inside > 0:
            xy = points[k if m < 0.5 else (k + 1) % LANGUAGES]
            glow = 1 + 0.35 * np.sin(2 * np.pi * twinkle_rate * t + twinkle_phase)
            x.append(xy[:, 0])
            y.append(xy[:, 1])
            inks.append(colours * (inside * glow)[:, None])
        raw = splat(
            np.concatenate(x), np.concatenate(y), np.concatenate(inks), HORIZON, WIDTH
        )

        # The circles that carry each pen
        wheels = np.zeros((HORIZON, WIDTH), np.uint8)
        if active > 0:
            for row, s in zip(c, share):
                tone = int(255 * active * (0.45 + 0.55 * s))
                centre = row[0]
                for n in epicycles:
                    radius = abs(row[n])
                    tip = centre + row[n] * np.exp(2j * np.pi * n * pen)
                    if radius >= MIN_RADIUS:
                        at = (int(centre.real * 16), int(centre.imag * 16))
                        to = (int(tip.real * 16), int(tip.imag * 16))
                        cv2.circle(
                            wheels, at, int(radius * 16), tone, 2, cv2.LINE_AA, 4
                        )
                        cv2.line(wheels, at, to, tone, 2, cv2.LINE_AA, 4)
                    centre = tip
        return raw, wheels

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

        scene += (wheels[:, :, None].astype(np.float32) / 255) * circle_ink

        # The language's name under a complete greeting, the formula under a morph
        k, m, _, count = progress(seconds)
        name = 1 - float(smoothstep(min(m, 1 - m) / 0.13))
        for mask, alpha in (
            (labels[k if m < 0.5 else (k + 1) % LANGUAGES], name),
            (formulas[round(count)], float(smoothstep((min(m, 1 - m) - 0.12) / 0.10))),
        ):
            if alpha > 0:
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
