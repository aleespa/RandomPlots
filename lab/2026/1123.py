"""
The Primes Are Made of Waves

How the zeros of the zeta function build the prime numbers. Part 3 of 3.

The ink curve counts the primes up to x. It starts as Riemann's smooth guess, R(x), which
knows roughly how many primes there are but not where they are. Then the waves come in:
each zero of the zeta function, ½ + iγ, adds one wave, and its height γ is the wave's
frequency. Ten waves, and steps begin to appear at 2, 3, 5 and 7. A thousand waves, and
the curve is a perfect staircase: it climbs by exactly one at every prime, 2, 3, 5, 7,
11, … 97, and stays flat in between.

This is Riemann's explicit formula from 1859: π(x) = R(x) − Σ R(xᵖ), one term for every
zero ρ. The Riemann hypothesis says every zero sits on the line ½, so every wave grows
only like √x: the primes are as orderly as they can possibly be. In November 2026 that
was proved, with a computer-checked proof in Lean.

Send this to someone who thinks the primes are random.

Made with Python, NumPy & OpenCV.
#primenumbers #riemannhypothesis #numbertheory #mathart #randomplots
"""

import gc
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import mpmath
import numpy as np
from loguru import logger
from scipy.special import exp1
from scipy.special import zeta as real_zeta

from common import audio
from common.image_processing import ImageProcessingSettings
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    blit_mask,
    frame_count,
    hex_to_bgr,
    latex_mask,
    render_frames,
    smoothstep,
)

DURATION = 36.0  # seconds
FRAME_COUNT = frame_count(DURATION)

HOOK = "The Riemann Hypothesis"  # the title, on screen throughout
HOOK_Y = 230  # the title
SUBTITLE_Y = 312  # "the primes are made of waves", under the title
CAPTION_Y = 385  # the explanation, two lines under the subtitle
HOOK_COLOUR = "#f4f0e7"
COVER_SECONDS = 25.0  # grid cover (tools.post_reel): the staircase, every prime lit

# dark: "paper" is the background, "ink" the curve and text
PAPER = "#060912"
INK = "#f4f0e7"
RED = "#ff6f61"
WAVE = "#5fc9e0"
MUTED = "#7c8396"

X_MIN, X_MAX = 1.5, 100.0  # the count π(x) is drawn on this range
SAMPLES = 2400  # points of x
MOBIUS_TERMS = 8  # R(x^ρ) = Σ_m μ(m)/m Ei(ρ ln x / m), m ≤ this
ZEROS = 1000  # waves used at most
CACHE = Path("outputs") / "_cache"
# the plot: x from 0 to 100 across, π from 0 to 26 up
PLOT = (110, 990, 1390, 620)  # x0, x1, y(π=0), y(π=26)
PI_TOP = 26.0
WAVE_PANEL = (1475, 1625)  # y range of the newest-wave panel
SUPERSAMPLE = 2  # curves are drawn at this multiple of the frame size
# phases (seconds)
STAIRS = (0.0, 2.8)  # the true count, lit: it steps up by 1 at every prime
GUESS = (2.8, 5.6)  # Riemann's smooth R(x) fades in
FIRST = (6.2, 13.2)  # waves 1-10 come in one at a time, 0.7 s each
MANY = (13.2, 20.5)  # 10 -> 1000 waves
PRIMES = (20.5, 24.5)  # each prime lights up on its step
FORMULA = (25.5, 32.5)
WAVE_IN = 0.45  # seconds for a wave to fade fully into the sum (first phase)
# the explanation under the title: (start, end, [(LaTeX, colour[, size])]); colours
# are names of the palette above
CAPTIONS = [
    (
        -1.0,
        STAIRS[1],
        [
            (r"$\mathrm{Count\ the\ primes\ up\ to\ }x{:}$", "red"),
            (r"$\mathrm{the\ line\ steps\ up\ by\ 1\ at\ every\ prime}$", "ink"),
        ],
    ),
    (
        GUESS[0],
        GUESS[1],
        [
            (r"$\mathrm{Riemann\text{'}s\ smooth\ guess\ }R(x){:}$", "ink"),
            (r"$\mathrm{close{,}\ but\ it\ can\text{'}t\ see\ the\ primes}$", "ink"),
        ],
    ),
    (
        GUESS[1],
        FIRST[1],
        [
            (r"$\mathrm{Now\ add\ one\ wave\ for\ each\ zero\ of\ }\zeta{:}$", "wave"),
            (
                r"$\mathrm{the\ zero\ }\frac{1}{2}+i\gamma\mathrm{\ gives\ a\ wave\ of\ frequency\ }\gamma$",
                "ink",
            ),
        ],
    ),
    (
        MANY[0],
        17.0,
        [
            (r"$\mathrm{More\ zeros{,}\ more\ waves{:}}$", "wave"),
            (r"$\mathrm{steps\ appear\ at\ 2{,}\ 3{,}\ 5{,}\ 7\ \ldots}$", "ink"),
        ],
    ),
    (
        17.0,
        PRIMES[0],
        [
            (r"$\mathrm{With\ a\ thousand\ waves}$", "wave"),
            (r"$\mathrm{it\ climbs\ by\ exactly\ 1\ at\ every\ prime}$", "ink"),
        ],
    ),
    (
        PRIMES[0],
        FORMULA[0],
        [
            (r"$\mathrm{Every\ step\ is\ a\ prime{,}}$", "red"),
            (r"$\mathrm{and\ every\ prime\ is\ a\ step}$", "ink"),
        ],
    ),
    (
        FORMULA[0],
        29.0,
        [
            (r"$\pi(x)\ =\ R(x)\ -\ \sum_{\rho}\ R(x^{\rho})$", "ink", 48),
            (r"$\mathrm{Riemann\text{'}s\ explicit\ formula{,}\ 1859}$", "muted"),
        ],
    ),
    (
        29.0,
        FORMULA[1],
        [
            (r"$\mathrm{Every\ zero\ on\ the\ line\ }\frac{1}{2}{:}$", "red"),
            (r"$\mathrm{every\ wave\ grows\ only\ like\ }\sqrt{x}$", "ink"),
        ],
    ),
    (
        FORMULA[1],
        99.0,
        [
            (r"$\mathrm{The\ primes\ are\ as\ orderly\ as\ they\ can\ be}$", "ink"),
            (r"$\mathrm{proved\ in\ November\ 2026}$", "red"),
        ],
    ),
]

MU = {1: 1, 2: -1, 3: -1, 4: 0, 5: -1, 6: 1, 7: -1, 8: 0, 9: 0, 10: 1}


def ei(z: np.ndarray) -> np.ndarray:
    """The exponential integral Ei of a complex argument off the real axis."""
    z = np.asarray(z, complex)
    return -exp1(-z) + 1j * np.pi * np.sign(z.imag)


def riemann_r(x: np.ndarray, terms: int = 100) -> np.ndarray:
    """Riemann's R(x) = 1 + Σ_k (ln x)^k / (k k! ζ(k+1)) (Gram series)."""
    lx = np.log(x)
    total = np.ones_like(x)
    term = np.ones_like(x)
    for k in range(1, terms + 1):
        term = term * lx / k
        total = total + term / (k * real_zeta(k + 1))
    return total


def zero_heights(count: int = ZEROS) -> np.ndarray:
    """γ_1 < γ_2 < ... of the first `count` zeros ½ + iγ, cached (mpmath is slow)."""
    path = CACHE / f"zeta_zeros_{count}.npy"
    if path.exists():
        return np.load(path)
    with ThreadPoolExecutor(8) as pool:
        heights = list(
            pool.map(lambda k: float(mpmath.zetazero(k).imag), range(1, count + 1))
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.array(heights))
    return np.array(heights)


def waves(x: np.ndarray, gammas: np.ndarray) -> np.ndarray:
    """
    W_k(x) = -2 Re R(x^ρ_k) for ρ_k = ½ + iγ_k: the k-th zero's wave (with its
    conjugate zero), so that π(x) ≈ R(x) + Σ_k W_k(x) + small terms. Cached.
    """
    path = CACHE / f"prime_waves_{len(gammas)}_{len(x)}_{MOBIUS_TERMS}.npy"
    if path.exists():
        return np.load(path)
    lx = np.log(x)

    def one(g):
        rho = 0.5 + 1j * g
        total = np.zeros_like(x, dtype=complex)
        for m in range(1, MOBIUS_TERMS + 1):
            if MU[m]:
                total += MU[m] / m * ei(rho * lx / m)
        return (-2 * total.real).astype(np.float32)

    with ThreadPoolExecutor(16) as pool:
        table = np.stack(list(pool.map(one, gammas)))
    np.save(path, table)
    return table


def primes_below(n: int) -> list[int]:
    sieve = np.ones(n + 1, bool)
    sieve[:2] = False
    for p in range(2, int(n**0.5) + 1):
        if sieve[p]:
            sieve[p * p :: p] = False
    return [int(p) for p in np.flatnonzero(sieve)]


def halo(mask, sigma=6, gain=2.0):
    pad = int(2 * sigma)
    return np.clip(cv2.GaussianBlur(np.pad(mask, pad), (0, 0), sigma) * gain, 0, 1)


def window(seconds, start, end, fade=0.4):
    rise = smoothstep(np.clip((seconds - start) / fade, 0, 1))
    fall = 1 - smoothstep(np.clip((seconds - end + fade) / fade, 0, 1))
    return float(rise * fall)


def shown_count(c: float) -> int:
    """The counter: waves in the sum, counting one that is still fading in."""
    return int(np.ceil(c - 1e-9)) if c < ZEROS else ZEROS


def wave_count(seconds: float) -> float:
    """How many waves are in the sum at a moment (fractional while one fades in)."""
    if seconds < FIRST[0]:
        return 0.0
    if seconds < FIRST[1]:
        step = (FIRST[1] - FIRST[0]) / 10
        k, into = divmod(seconds - FIRST[0], step)
        return k + smoothstep(min(into / WAVE_IN, 1.0))
    if seconds < MANY[1]:
        u = smoothstep((seconds - MANY[0]) / (MANY[1] - MANY[0]))
        return 10.0 * (ZEROS / 10.0) ** u
    return float(ZEROS)


# --- soundtrack: ambient, in D like Parts 1 and 2, resolving on "proved" ---
MUSIC = "glass"  # default; `--audio-only <tag>` picks "choir" or "zeros"
KEY = 50  # D3
QUALITY = {"maj": (0, 4, 7), "min": (0, 3, 7), "sus4": (0, 5, 7)}
# (start s, root above D, quality, loudness): Bm G | D Bm G Asus4 while the waves
# come in | D when the staircase is exact | G Asus4 | D, held, on "proved"
CHORDS = [
    (0.0, 9, "min", 0.30),
    (STAIRS[1], 5, "maj", 0.32),  # G (5 above D)
    (FIRST[0], 0, "maj", 0.36),
    (FIRST[0] + 3.5, 9, "min", 0.38),
    (MANY[0], 5, "maj", 0.40),
    (16.9, 7, "sus4", 0.42),  # A sus4 (A is 7 above D)
    (MANY[1], 0, "maj", 0.46),
    (FORMULA[0], 5, "maj", 0.44),
    (29.0, 7, "sus4", 0.46),
    (FORMULA[1], 0, "maj", 0.60),
]
PENTATONIC = (0, 2, 4, 7, 9)  # D major pentatonic
MILESTONES = (25, 50, 100, 250, 500, 1000)  # wave counts that chime


def voice_lead(previous, pitch_classes, low=57, high=76):
    """Each upper voice moves to the nearest chord tone, avoiding doubled notes."""
    options = [n for n in range(low, high + 1) if n % 12 in pitch_classes]
    voices, used = [], set()
    for prev in previous:
        ranked = sorted(options, key=lambda n: (n % 12 in used, abs(n - prev)))
        voices.append(ranked[0])
        used.add(ranked[0] % 12)
    return voices


def pentatonic_above(midi: float, floor: int) -> int:
    """The nearest D-major-pentatonic note to `midi` that is above `floor`."""
    notes = [
        KEY + 12 * o + d
        for o in range(-1, 6)
        for d in PENTATONIC
        if KEY + 12 * o + d > floor
    ]
    return min(notes, key=lambda n: abs(n - midi))


def arrival(k: int) -> float:
    """When the k-th wave (1-based) starts to enter the sum."""
    if k <= 10:
        return FIRST[0] + (k - 1) * (FIRST[1] - FIRST[0]) / 10
    u = np.log(k / 10.0) / np.log(ZEROS / 10.0)  # wave_count = 10 * 100^smoothstep
    lo, hi = 0.0, 1.0
    for _ in range(40):  # invert smoothstep by bisection
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if smoothstep(mid) < u else (lo, mid)
    return MANY[0] + lo * (MANY[1] - MANY[0])


def tone(freq: float, start: float, end: float, velocity: float) -> np.ndarray:
    """A pure sine from `start` to `end` with slow swells (the zeros variant). Mono."""
    t = np.arange(int((DURATION - start) * audio.SAMPLE_RATE)) / audio.SAMPLE_RATE
    rise = np.clip(t / 1.2, 0, 1)
    fall = np.clip(1 - (t - (end - start)) / 3.0, 0, 1)
    shape = (0.5 - 0.5 * np.cos(np.pi * rise)) * (0.5 - 0.5 * np.cos(np.pi * fall))
    return velocity * shape * np.sin(2 * np.pi * freq * t)


def soundtrack(variant: str, rng: np.random.Generator) -> np.ndarray:
    """
    Ambient, one-shot, in D. A soft pad bed (bass on the root, three voice-led upper
    voices) follows CHORDS, opening up (brighter) as waves are added and resolving to
    D major, with a high octave, on "proved in November 2026".

    "glass": each of the first ten waves rings a soft bell as it enters, its pitch the
    zero's height as an interval above the first (12 log2(γ_k/γ_1) semitones), snapped
    upwards onto the D-major pentatonic, so higher zeros ring higher; quiet high chimes
    when the wave count passes 25, 50, 100, 250, 500 and 1000; a faint bell for each
    prime as it lights, climbing the scale. "choir": the same, with an "oo" choir
    doubling the upper voices and a vibraphone (motor off) for the bells. "zeros": no
    bells for the waves; every zero up to the 150th sounds as a pure tone at
    D3 · γ_k/γ_1, entering with its wave and quieter as k grows (k^-0.75), so the
    inharmonic cluster is the sum being built; it dissolves into the D-major chord when
    the staircase is exact; the primes ring as in "glass".
    """
    track = audio.silence(DURATION)
    gammas = zero_heights()
    upper = [59, 62, 66]
    for i, (start, root, quality, loud) in enumerate(CHORDS):
        end = CHORDS[i + 1][0] if i + 1 < len(CHORDS) else DURATION
        last = i + 1 == len(CHORDS)
        pcs = {(KEY + root + q) % 12 for q in QUALITY[quality]}
        upper = voice_lead(upper, pcs)
        bass = KEY - 12 + root if root <= 7 else KEY - 24 + root
        notes = [(bass, 1.0)] + [(n, 0.7) for n in upper]
        if last:
            notes.append((upper[-1] + 12, 0.35))
        length = (DURATION - start) if last else (end - start + 0.6)
        n_waves = max(wave_count(start), 1.0)
        bright = 0.15 + 0.4 * np.log10(n_waves) / 3.0 + (0.1 if last else 0.0)
        for midi, weight in notes:
            hz = float(audio.midi_to_hz(midi))
            if variant == "zeros" and FIRST[0] <= start < MANY[1] and midi != bass:
                weight *= 0.45  # the zeros carry the middle of the piece
            sound = audio.pad(
                hz,
                length,
                velocity=loud * weight,
                attack=2.5 if start == 0 else (0.8 if last else 1.6),
                release=2.0 if not last else 3.0,
                brightness=bright,
                detune=6.0,
            )
            audio.add(track, sound, start, circular=False)
            if variant == "choir" and midi != bass:
                voice = audio.choir(hz, length, velocity=0.4 * loud * weight, vowel="u")
                audio.add(track, voice, start, circular=False)

    def ring(midi, when, velocity, position=0.0):
        hz = float(audio.midi_to_hz(min(midi, 96)))
        if variant == "choir":
            note = audio.vibraphone(hz, velocity=velocity, length=4.0, tremolo=0.0)
        else:
            note = audio.bell(hz, velocity=velocity, length=4.0)
        audio.add(track, audio.pan(note, position), when, circular=False)

    if variant == "zeros":
        f0 = float(audio.midi_to_hz(KEY))
        for k in range(1, 151):
            freq = f0 * gammas[k - 1] / gammas[0]
            mono = tone(freq, arrival(k), MANY[1] + 0.3, 0.05 / k**0.75)
            audio.add(
                track,
                audio.pan(mono, 0.5 * np.sin(1.3 * k)),
                arrival(k),
                circular=False,
            )
    else:
        floor = KEY + 11
        for k in range(10):  # the first ten waves
            semis = 12 * np.log2(gammas[k] / gammas[0])
            midi = pentatonic_above(KEY + 12 + semis, floor)
            floor = midi
            ring(midi, arrival(k + 1), 0.26, 0.3 * np.sin(1.7 * k))
        for j, n in enumerate(MILESTONES):  # the count passing milestones
            ring(KEY + 36 + PENTATONIC[j % 5], arrival(n), 0.12, 0.4 * (-1) ** j)
    primes = primes_below(int(X_MAX))
    step = (PRIMES[1] - PRIMES[0]) / len(primes)
    for k in range(len(primes)):
        degree = k // 3
        midi = KEY + 19 + PENTATONIC[degree % 5] + 12 * (degree // 5)
        ring(midi, PRIMES[0] + k * step, 0.10, 0.35 * np.sin(2.1 * k))

    track = audio.delay(track, 0.42, feedback=0.3, wet=0.18, circular=False)
    track = audio.reverb(track, rng, rt60=4.0, wet=0.4, circular=False)
    audio.fade(track, 0.01, 1.0)  # out with the picture's fade
    return audio.master(track, loop=False)


def generate(settings: ImageProcessingSettings = None):
    """
    Riemann's explicit formula for the prime-counting function,
    π(x) ≈ R(x) - Σ_ρ R(x^ρ) - 1/ln x + arctan(π/ln x)/π, with R(x) by the Gram series
    and R(x^ρ) = Σ_{m≤8} μ(m)/m Ei(ρ ln x / m) (Ei of complex argument through
    scipy's exp1); each zero ρ = ½ + iγ (with its conjugate) contributes the wave
    W_k(x) = -2 Re R(x^ρ_k). The first 1000 zeros (mpmath.zetazero) and the 1000 x 2400
    wave table are cached in outputs/_cache; partial sums are cumulative, so a frame
    with N(t) waves is one row plus a fraction of the next.

    The title and subtitle stay on screen throughout, with a two-line caption under them
    for each step (CAPTIONS). 0-5.6 s: the true staircase lit, then R(x) fading in over it.
    6.2-13.2 s: waves 1-10 fade in one at a time (each over 0.45 s), the newest drawn
    alone in a panel under the plot (normalised) with its zero and frequency. 13.2-20.5 s:
    N grows as 10 * 100^smoothstep(u) to 1000. 20.5-24.5 s: each prime's step corner
    lights in red with its label, and the count of them stays. 25.5-32.5 s: the explicit
    formula and the hypothesis; then the close. The true staircase is a faint red ghost
    throughout.

    Rendering: cv2 on a thread pool, curves drawn at 2x and averaged down, text as
    LaTeX masks built once. Frames are pure functions of t.
    """
    settings = settings or ImageProcessingSettings(1)
    if settings.audio_only:  # the soundtrack needs none of the picture's arrays
        track = soundtrack(settings.audio_tag or MUSIC, settings.audio_rng)
        settings.save_video(fps=FPS, crf=18, audio=track)
        return

    x = np.linspace(X_MIN, X_MAX, SAMPLES)
    gammas = zero_heights()
    table = waves(x, gammas)  # (ZEROS, SAMPLES)
    partial = np.vstack([np.zeros(SAMPLES, np.float32), np.cumsum(table, axis=0)])
    lx = np.log(x)
    base = riemann_r(x) - 1 / lx + np.arctan(np.pi / lx) / np.pi
    primes = primes_below(int(X_MAX))
    true_count = np.searchsorted(primes, x, side="right").astype(float)
    full = base + partial[-1]
    off = np.abs(full - true_count)[np.abs(x - np.round(x)) > 0.3]  # away from jumps
    logger.info(
        f"{len(gammas)} zeros up to γ = {gammas[-1]:.1f}; with all of them the formula "
        f"is within {off.max():.3f} of π(x) away from the jumps; {len(primes)} primes"
    )

    # --- geometry and colours ---
    px0, px1, py0, py1 = PLOT
    sx = px0 + (px1 - px0) * x / X_MAX
    to_y = lambda v: py0 - (py0 - py1) * v / PI_TOP
    paper = np.array(hex_to_bgr(PAPER), np.float32)
    ink = np.array(hex_to_bgr(INK), np.float32)
    red = np.array(hex_to_bgr(RED), np.float32)
    blue = np.array(hex_to_bgr(WAVE), np.float32)
    muted = np.array(hex_to_bgr(MUTED), np.float32)
    background = np.empty((HEIGHT, WIDTH, 3), np.float32)
    background[:] = paper
    # axes and the true staircase (faint), drawn once
    fixed = 4 * SUPERSAMPLE

    def pts(xs, ys):
        return np.round(np.stack([xs, ys], -1) * fixed).astype(np.int32)

    big = np.zeros((HEIGHT * SUPERSAMPLE, WIDTH * SUPERSAMPLE, 3), np.float32)
    big[:] = paper
    grey = tuple(float(v) for v in muted)
    cv2.line(
        big,
        *[tuple(p) for p in pts(np.array([px0, px1]), np.array([py0, py0]))],
        grey,
        SUPERSAMPLE,
        cv2.LINE_AA,
        2,
    )
    cv2.line(
        big,
        *[tuple(p) for p in pts(np.array([px0, px0]), np.array([py0, py1]))],
        grey,
        SUPERSAMPLE,
        cv2.LINE_AA,
        2,
    )
    stair_x = [0.0]
    stair_y = [0.0]
    for k, p in enumerate(primes, start=1):
        stair_x += [p, p]
        stair_y += [k - 1, k]
    stair_x.append(X_MAX)
    stair_y.append(len(primes))
    ghost_colour = tuple(float(0.35 * r + 0.65 * q) for r, q in zip(red, paper))
    cv2.polylines(
        big,
        [pts(px0 + (px1 - px0) * np.array(stair_x) / X_MAX, to_y(np.array(stair_y)))],
        False,
        ghost_colour,
        2 * SUPERSAMPLE,
        cv2.LINE_AA,
        2,
    )
    for k, p in enumerate(primes):  # red ticks under the axis
        tx = px0 + (px1 - px0) * p / X_MAX
        cv2.line(
            big,
            *[tuple(q) for q in pts(np.array([tx, tx]), np.array([py0 + 4, py0 + 14]))],
            ghost_colour,
            SUPERSAMPLE,
            cv2.LINE_AA,
            2,
        )
    background = cv2.resize(big, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    stair_big = np.zeros((HEIGHT * SUPERSAMPLE, WIDTH * SUPERSAMPLE), np.float32)
    cv2.polylines(
        stair_big,
        [pts(px0 + (px1 - px0) * np.array(stair_x) / X_MAX, to_y(np.array(stair_y)))],
        False,
        1.0,
        3 * SUPERSAMPLE,
        cv2.LINE_AA,
        2,
    )
    stair_mask = cv2.resize(stair_big, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    del stair_big
    del big

    # --- text, built once ---
    halo_light = lambda m: halo(m, 7, 2.2)
    title = latex_mask(r"$\mathrm{The\ Riemann\ Hypothesis}$", 64)
    title_halo = halo_light(title)
    subtitle = latex_mask(r"$\mathrm{the\ primes\ are\ made\ of\ waves}$", 42)
    palette = {"ink": ink, "red": red, "wave": blue, "muted": muted}
    captions = [
        (
            start,
            end,
            [
                (
                    latex_mask(line[0], line[2] if len(line) > 2 else 40),
                    palette[line[1]],
                )
                for line in lines
            ],
        )
        for start, end, lines in CAPTIONS
    ]
    axis_labels = [
        (latex_mask(r"$x$", 40), px1 + 14, py0 - 22),
        (latex_mask(r"$\pi(x)$", 40), px0 - 20, py1 - 56),
    ]
    tick_labels = [
        (latex_mask(rf"$\mathrm{{{v}}}$", 30), v) for v in (0, 25, 50, 75, 100)
    ]
    count_masks = {}  # built for every count shown

    seconds_all = np.arange(FRAME_COUNT) / (FRAME_COUNT - 1) * DURATION
    counts = [wave_count(s) for s in seconds_all]
    for c in counts:
        n = shown_count(c)
        if n not in count_masks:
            word = "wave" if n == 1 else "waves"  # one line: one baseline
            count_masks[n] = latex_mask(rf"$\mathrm{{{n}\ {word}}}$", 46)
    newest_masks = {
        k: latex_mask(
            rf"$\mathrm{{zero\ {k + 1}{{:}}\ \ }}\frac{{1}}{{2}}+{gammas[k]:.2f}\,i"
            rf"\ \ \to\ \ \mathrm{{a\ wave\ of\ frequency\ {gammas[k]:.2f}}}$",
            36,
        )
        for k in range(10)
    }
    prime_masks = [latex_mask(rf"$\mathrm{{{p}}}$", 30) for p in primes]
    primes_count = latex_mask(rf"$\mathrm{{{len(primes)}\ primes\ below\ 100}}$", 46)
    credit = latex_mask(r"$\mathrm{@random\_plot}$", 36)  # below the plot at the end
    halos = {
        id(m): halo_light(m)
        for m in [credit, primes_count, subtitle]
        + [m for _, _, lines in captions for m, _ in lines]
    }

    def text(image, mask, x0, y0, colour, alpha, anchor="centre"):
        if alpha <= 0:
            return
        g = halos.get(id(mask))
        if g is not None:
            pad = (g.shape[0] - mask.shape[0]) // 2
            gx = x0 - pad if anchor == "left" else x0
            blit_mask(image, g, gx, y0 - pad, paper, 0.85 * alpha, anchor)
        blit_mask(image, mask, x0, y0, colour, alpha, anchor)

    def render(frame):
        seconds = seconds_all[frame]
        c = counts[frame]
        n = int(np.floor(c + 1e-9)) if c < ZEROS else ZEROS
        frac = c - n if n < ZEROS else 0.0
        y_count = base + partial[n] + (frac * table[n] if n < ZEROS else 0)
        image = background.copy()

        # the count, drawn at 2x
        big = np.zeros((HEIGHT * SUPERSAMPLE, WIDTH * SUPERSAMPLE, 3), np.float32)
        y_screen = np.clip(to_y(y_count), py1 - 80, py0 + 60)
        cv2.polylines(
            big,
            [pts(sx, y_screen)],
            False,
            (1.0, 1.0, 1.0),
            round(3 * SUPERSAMPLE),
            cv2.LINE_AA,
            2,
        )
        # the newest wave, alone, in the panel below (first phase), or the latest
        if seconds < MANY[1] + 0.5 and n >= 1 or (FIRST[0] < seconds and frac > 0):
            k = min(max(n - 1 + (1 if frac > 0 else 0), 0), ZEROS - 1)
            w = table[k]
            w = w / (np.abs(w).max() + 1e-9)
            mid = 0.5 * (WAVE_PANEL[0] + WAVE_PANEL[1])
            amp = 0.45 * (WAVE_PANEL[1] - WAVE_PANEL[0])
            a = window(seconds, FIRST[0], MANY[1] + 0.3, 0.4)
            panel = np.zeros_like(big)
            cv2.polylines(
                panel,
                [pts(sx, mid - amp * w)],
                False,
                (1.0, 1.0, 1.0),
                round(2 * SUPERSAMPLE),
                cv2.LINE_AA,
                2,
            )
            mask_panel = cv2.resize(
                panel[..., 0], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA
            )
            image += (a * mask_panel)[..., None] * (blue - image)
        mask_curve = cv2.resize(
            big[..., 0], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA
        )
        a_stairs = window(seconds, -1.0, GUESS[1], 0.6)
        if a_stairs > 0:  # the true count, lit while it is explained
            image += (0.85 * a_stairs * stair_mask)[..., None] * (red - image)
        a_curve = smoothstep(np.clip((seconds - GUESS[0]) / 0.7, 0, 1))
        mask_curve = a_curve * mask_curve
        image += mask_curve[..., None] * (ink - image)
        small = cv2.resize(
            mask_curve, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA
        )
        glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 2.5), (WIDTH, HEIGHT))
        image += (0.9 * glow)[..., None] * (ink - paper) * 0.5  # a soft glow

        # axes labels and ticks
        for m, ax, ay in axis_labels:
            blit_mask(image, m, int(ax), int(ay), muted, 1.0)
        for m, v in tick_labels:
            blit_mask(
                image,
                m,
                int(px0 + (px1 - px0) * v / X_MAX),
                py0 + 20,
                muted,
                1.0,
                "centre",
            )

        # the newest wave's zero (first phase)
        if FIRST[0] <= seconds < FIRST[1] + 0.4:
            k = min(int(np.ceil(c)) - 1, 9)
            if k >= 0:
                a = window(seconds, FIRST[0], FIRST[1] + 0.4, 0.3)
                blit_mask(image, newest_masks[k], px0, WAVE_PANEL[1] + 20, blue, a)

        # the wave count
        a_count = window(seconds, FIRST[0] - 0.3, FORMULA[0], 0.5)
        if a_count > 0:
            m = count_masks[shown_count(c)]
            y0 = py1 - 60  # above the plot, right
            blit_mask(image, m, px1 - m.shape[1], y0, ink, a_count)

        # primes light up on their steps
        if seconds >= PRIMES[0]:
            step = (PRIMES[1] - PRIMES[0]) / len(primes)
            for k, p in enumerate(primes):
                t_on = PRIMES[0] + k * step
                a = smoothstep(np.clip((seconds - t_on) / 0.25, 0, 1)) * window(
                    seconds, PRIMES[0], 99, 0.3
                )
                if a <= 0:
                    continue
                cx = int(px0 + (px1 - px0) * p / X_MAX)
                cy = int(to_y(k + 1))
                cv2.circle(
                    image,
                    (cx, cy),
                    6,
                    tuple(
                        float(v) for v in (image[cy, cx] + a * (red - image[cy, cx]))
                    ),
                    -1,
                    cv2.LINE_AA,
                )
                m = prime_masks[k]
                blit_mask(image, m, cx - 10 - m.shape[1], cy - m.shape[0] - 4, red, a)
            text(
                image,
                primes_count,
                WIDTH // 2,
                WAVE_PANEL[0] + 30,
                red,
                window(seconds, PRIMES[1] - 0.3, 99, 0.4),  # stays to the end
            )

        # the title throughout, and under it the caption for this moment
        pad = (title_halo.shape[0] - title.shape[0]) // 2
        blit_mask(image, title_halo, WIDTH // 2, HOOK_Y - pad, paper, 0.8, "centre")
        blit_mask(image, title, WIDTH // 2, HOOK_Y, ink, 1.0, "centre")
        text(image, subtitle, WIDTH // 2, SUBTITLE_Y, blue, 1.0)
        for start, end, lines in captions:
            a = window(seconds, start, end, 0.4)
            if a <= 0:
                continue
            yy = CAPTION_Y
            for mask, colour in lines:
                text(image, mask, WIDTH // 2, yy, colour, a)
                yy += mask.shape[0] + 12
        a_close = window(seconds, FORMULA[1] + 0.5, 99, 0.6)
        text(image, credit, WIDTH // 2, WAVE_PANEL[0] + 100, muted, a_close)
        fade = 1 - smoothstep(np.clip((seconds - (DURATION - 0.5)) / 0.5, 0, 1))
        return np.clip(image * fade + paper * (1 - fade), 0, 255)

    render_frames(settings, render, FRAME_COUNT)
    track = soundtrack(MUSIC, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


if __name__ == "__main__":
    generate()
