"""
Can AI Break Quantum-Proof Encryption?

This week an AI found a new quantum attack on lattice cryptography: Anthropic
says an internal Claude model discovered it. Lattices are the math behind
ML-KEM, the post-quantum encryption now protecting web traffic. Here is how
lattice cryptography hides a message.

Every dot is a point of a lattice: all the whole-number mixes of two arrows,
b1 and b2. Give every dot a letter. To encrypt QUANTUM SAFE, take each
letter's dot and nudge it by a little random noise. To decrypt, round each
point back to the nearest dot. With the private key, two short arrows, every
letter comes back.

The public key describes exactly the same dots with long, nearly parallel
arrows. Rounding with it lands on the wrong dots, and the message comes out as
garbage. In two dimensions a computer can repair a bad key instantly.
ML-KEM-768 works in 768 dimensions, where no practical algorithm can, classical
or quantum.

So is quantum-proof encryption broken? No. The new attack is theoretical:
reviewers estimate that breaking even the smallest ML-KEM with it would take
more than 2^1000 quantum operations, far beyond any computer that could ever
be built. Today's keys are not at risk from it.

(Simplified: this is the oldest version of the idea, GGH from 1997. ML-KEM is
built on its cousin, Learning With Errors.)

Listen: an acid-bass beat follows the story. Every letter plays its own note,
and the wrong decodes play sour.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#postquantumcryptography #cryptography #quantumcomputing #ai #cybersecurity
"""

import gc
import os
import threading

import cv2
import matplotlib
import numpy as np
from loguru import logger
from matplotlib.ft2font import FT2Font, LoadFlags

from common import audio
from common.image_processing import ImageProcessingSettings
from common.music import Scale
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    blit_mask,
    frame_count,
    hex_to_bgr,
    palette_lut,
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "How quantum-proof encryption hides a message"
HOOK_Y = 720
HOOK_COLOUR = "#f4f0e7"

DURATION = 32.0
FRAME_COUNT = frame_count(DURATION)

# --- Story timeline (s) ----------------------------------------------------------------
T_ARROWS = (1.0, 2.0)  # the private key grows in
T_WALK = (3.0, 6.2)  # a walker hops 3 b1 + 2 b2 to a dot
T_ENCRYPT = (7.0, 9.8)  # letters pop off their dots, staggered
T_TILES = (11.0, 12.2)  # the rounding tiles fade in
T_SHEAR = (15.0, 22.0)  # the key is reshuffled into the public one
T_DIMENSION = (24.6, 26.4)  # the dimension ticker runs 2 -> 768
T_REWIND = (28.5, 29.6)  # the shears are undone
T_RETRACT = (29.6, 30.6)  # tiles, particles and arrows go
T_CLEAR = (30.6, 31.4)  # the console clears; the rest of the loop is still

TERMINAL = [  # (start s, line): typed at TYPE_RATE characters per second
    (0.2, "$ ./lattice --explain"),
    (1.0, "a lattice: every whole-number mix of b1, b2"),
    (3.2, "e.g. 3 b1 + 2 b2 lands exactly on a dot"),
    (7.0, "encrypt: each letter -> its dot + small noise"),
    (11.0, "decrypt: round back to the nearest dot"),
    (12.6, "private key (short b1, b2): every letter back"),
    (15.0, "public key: the same dots, long skewed b1, b2"),
    (18.6, "rounding with it lands on the wrong dots"),
    (23.0, "in 2D a computer fixes a bad key instantly"),
    (24.6, "real keys, ML-KEM-768: 768 dimensions. there"),
    (25.6, "no known algorithm, classical or quantum, can"),
]
TYPE_RATE = 48.0
TERMINAL_LINES = 5  # lines visible at once

# --- The lattice and the key -------------------------------------------------------------
SPACING = 112.0  # px between neighbouring dots
GOOD = np.array([[1.0, 0.0], [0.5, -np.sqrt(3) / 2]]) * SPACING  # rows b1, b2 (private)
SHEARS = [(1, +1), (0, +1), (1, +1), (0, +1), (1, +1), (0, +1)]  # b_k += b_other
CENTRE = np.array([WIDTH / 2, 1000.0])  # the lattice origin on screen
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MESSAGE = "QUANTUM SAFE"

# --- Ciphertexts -------------------------------------------------------------------------
NOISE = 0.24  # max error, in units of SPACING: the private key always decodes
SPIN = (1, 2, -1, -2)  # whole turns per loop of each error vector
TRAFFIC = 0.45  # share of the other dots that carry a faint ciphertext too

# --- Look --------------------------------------------------------------------------------
BACKGROUND = "#05060b"
TILES = ["#0d2240", "#143058", "#0a1a33", "#1c3d66", "#0f2a4a"]  # blueprint navies
EDGE = "#5d6fa8"
DOT = "#f4f0ff"
CIPHER = "#3ee0ff"
LOST = "#ff4d5e"
RIGHT = "#7dffb0"
KEY_GOOD, KEY_BAD = "#7dffb0", "#ffb347"
WALK = "#ffd27a"
CONSOLE, CONSOLE_DIM = "#d8fff0", "#6fae9f"
PANEL, PANEL_EDGE = "#04070c", "#2d4a5a"
FROST, FROST_EDGE = "#8fb0c8", "#7fa3bd"  # tint of the frosted glass, its top highlight
GLOW_SIGMA, GLOW_GAIN = 2.6, 1.2  # at half size
BLOOM_SIGMA, BLOOM_GAIN = 7.0, 0.5  # at quarter size

# --- Layout (px) -------------------------------------------------------------------------
KEY_BOX = (28, 140, 532, 410)  # x0, y0, x1, y1
STATS_BOX = (548, 140, 1052, 410)
TERM_BOX = (28, 1436, 936, 1664)
MESSAGE_BOX = (200, 442, 880, 558)
MESSAGE_Y = 524  # baseline of the big decoded line
FONT, FONT_BIG, FONT_LETTER = 25, 56, 17
LINE_H = 38


# --- Timeline helpers --------------------------------------------------------------------
def ramp(s, span):
    """0 -> 1 eased over span = (start, end)."""
    return float(smoothstep((s - span[0]) / (span[1] - span[0])))


def progress(s):
    """How many shears are applied at time s, continuous in [0, len(SHEARS)]."""
    n = len(SHEARS)
    if s < T_REWIND[0]:
        u = np.clip((s - T_SHEAR[0]) / (T_SHEAR[1] - T_SHEAR[0]), 0, 1) * n
        whole = min(int(u), n)
        return whole + (float(smoothstep(u - whole)) if whole < n else 0.0)
    return n * (1 - ramp(s, T_REWIND))


def basis(p):
    """Rows b1, b2 after p shears: whole ones applied, the next one a fraction in."""
    b = GOOD.copy()
    for i, (which, sign) in enumerate(SHEARS):
        lam = np.clip(p - i, 0.0, 1.0)
        if lam <= 0:
            break
        b[which] = b[which] + sign * lam * b[1 - which]
    return b


def letter_of(ij):
    """The letters living on dots i b1 + j b2 (good coordinates, rows of ij)."""
    ij = np.asarray(ij).astype(int)
    return np.array(list(ALPHABET))[(ij[:, 0] + 5 * ij[:, 1]) % 26]


# --- Console text: Computer Modern Typewriter, rendered per thread -------------------------
_FONT_PATH = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "cmtt10.ttf")
_local = threading.local()


def tt(text, size):
    """
    `text` in cmtt10 (LaTeX's typewriter face) at `size` px: (alpha mask, advance px,
    baseline row in the mask). Each render thread keeps its own FT2Font and a cache.
    """
    if not hasattr(_local, "fonts"):
        _local.fonts, _local.cache = {}, {}
    key = (text, size)
    if key in _local.cache:
        return _local.cache[key]
    font = _local.fonts.get(size)
    if font is None:
        font = _local.fonts[size] = FT2Font(_FONT_PATH)
        font.set_size(size, 72)
    font.clear()
    font.set_text(text, 0.0, flags=LoadFlags.NO_HINTING)
    font.draw_glyphs_to_bitmap(antialiased=True)
    mask = np.asarray(font.get_image(), np.float32) / 255
    advance = font.get_width_height()[0] / 64
    baseline = mask.shape[0] - font.get_descent() / 64
    _local.cache[key] = out = (mask, advance, baseline)
    return out


def write(image, text, x, baseline, size, colour, alpha=1.0):
    """Draw `text` with its baseline at y = `baseline`; returns its advance in px."""
    if not text.strip():
        return tt(text, size)[1] if text else 0.0
    mask, advance, base = tt(text, size)
    blit_mask(image, mask, int(round(x)), int(round(baseline - base)), colour, alpha)
    return advance


def char_advance(size):
    """The monospace advance of cmtt10 at `size` px."""
    return tt("M" * 10, size)[1] / 10


# --- Sound: energetic IDM (drill'n'bass beats, detuned arps, acid bass) -------------------
BPM = 165  # 22 bars in the 32 s loop, so the grid closes
STEP = 60 / BPM / 4  # a sixteenth, s
BARS = 22
SOUND = "acid"  # lead voice: "bells", "keys" or "acid"; an --audio-only tag picks one
ROOTS = (57, 58, 59, 60, 62)  # MIDI roots for the Dorian scale
CHORDS = (0, 0, 6, 6, 3, 3, 2, 2)  # scale-degree roots, one per bar, cycled
ARP = (0, 2, 4, 7, 4, 9, 7, 2, 0, 4, 7, 11, 9, 7, 4, 2)  # chord-relative degrees
KICKS = (0, 6, 10)  # sixteenths in a bar
SNARES = (4, 12)
BASS_LINE = (0, None, 0, 7, None, 0, 3, None, 0, None, 7, 0, None, 5, 0, None)


def _acid_cache():
    if not hasattr(_acid_cache, "notes"):
        _acid_cache.notes = {}
    return _acid_cache.notes


def acid(freq, length, cutoff, accent=0.0, sr=48_000):
    """
    A 303-ish bass note by additive synthesis: a sawtooth whose harmonics pass a
    resonant low-pass that sweeps down from cutoff·(1 + 3·accent) to cutoff. Mono,
    cached on its rounded arguments.
    """
    key = (round(freq, 2), round(length, 3), round(cutoff, -1), round(accent, 2))
    cache = _acid_cache()
    if key in cache:
        return cache[key]
    t = np.arange(int((length + 0.03) * sr)) / sr
    fc = cutoff * (1 + 3 * accent * np.exp(-t / 0.07))
    note = np.zeros_like(t)
    for k in range(1, int(7000 / freq) + 1):
        f = k * freq
        gain = (
            1
            / (1 + (f / fc) ** 4)
            * (1 + 2.2 * np.exp(-(((f - fc) / (0.25 * fc)) ** 2)))
        )
        note += np.sin(2 * np.pi * f * t) * gain / k
    env = np.minimum(1, t / 0.003) * np.exp(-t / (0.5 * length + 0.05))
    env *= np.clip((length + 0.03 - t) / 0.03, 0, 1)
    cache[key] = out = 0.35 * (0.6 + 0.4 * accent) * note * env
    return out


def tape_stop(freq, length, sr=48_000):
    """A held saw note slowing to a halt, like a tape machine switched off. Mono."""
    t = np.arange(int(length * sr)) / sr
    u = t / length
    f = freq * (1 - u) ** 2
    phase = 2 * np.pi * np.cumsum(f) / sr
    saw = sum(np.sin(k * phase) / k for k in range(1, 12))
    return 0.3 * saw * (1 - u) * np.minimum(1, t / 0.005)


def soundtrack(story, tag, rng):
    """
    Energetic IDM in the spirit of drill'n'bass, following the story on a 165 BPM grid
    (22 bars in the loop; everything wraps, `master(loop=True)`):

    - Intro (lattice, and again from the reset): a detuned lead arpeggio in eighths
      over the Dorian chords CHORDS, a quiet pad, soft key ticks for every character
      the terminal types (panned left). The walker's five hops play a rising figure.
    - Encrypt: each letter of the message plays its own note (A..Z up the scale) as it
      pops off its dot, on the grid, panned by the dot's x; kick and snare enter.
    - Decrypt: the same eleven notes replay intact in sixteenths as the tiles arrive;
      the arp goes to sixteenths and the acid bass enters.
    - Public key: the beat gets chopped (random snare ghosts, 32nd hat rolls, a snare
      ratchet as each shear lands), the acid cutoff opens with the key's skew, and
      every time a letter flips to a wrong decode a buzzy 8-bit stab plays its note a
      semitone sour (flips found by sampling the same decode as the frames).
    - ML-KEM-768: a choir chord swells, hats double, a snare roll accelerates into
      the rewind, where everything cuts and a tape-stop falls; the home chord returns.

    `tag` picks the lead voice (SOUND): glassy bells, a Rhodes, or a thin pulse lead.
    """
    sr = audio.SAMPLE_RATE
    scale = Scale(int(rng.choice(ROOTS)), "dorian")
    lead_name = tag if tag in ("bells", "keys", "acid") else SOUND
    lead = {
        "bells": lambda f, v: audio.bell(f * 2, v, 0.6),
        "keys": lambda f, v: audio.rhodes(f, v, 0.7),
        "acid": lambda f, v: audio.chip(f * 2, 0.6 * v, 0.07, 0.125),
    }[lead_name]
    drums = audio.silence(DURATION)
    wet = audio.silence(DURATION)  # lead, pad: through the delay and the room
    bass = audio.silence(DURATION)

    def bar_of(t):
        return int(t / (16 * STEP)) % BARS

    def chord(bar):
        return CHORDS[bar % len(CHORDS)]

    def in_beat(t):  # drums play from the encryption to the rewind
        return T_ENCRYPT[0] - 0.4 <= t < T_REWIND[0]

    # The lead arpeggio, detuned: two copies a few cents apart.
    steps = int(round(DURATION / STEP))
    for n in range(steps):
        t = n * STEP
        busy = T_TILES[0] <= t < T_REWIND[0]
        if not busy and n % 2:
            continue  # eighths in the intro and outro
        if T_REWIND[0] <= t < T_RETRACT[1]:
            continue  # silence for the tape stop
        bar = bar_of(t)
        deg = chord(bar) + ARP[n % 16]
        vel = (0.32 if n % 4 == 0 else 0.2) * (1.15 if busy else 0.8)
        if T_SHEAR[0] <= t < T_SHEAR[1] and rng.random() < 0.18:  # glitch: stutter
            for r in range(4):
                note = lead(scale.hz(deg), vel * (1 - 0.2 * r))
                audio.add(wet, audio.pan(note, 0.3), t + r * STEP / 4)
            continue
        if T_SHEAR[0] <= t < T_DIMENSION[1] and rng.random() < 0.12:
            deg += 7  # octave leaps
        for cents, side in ((-7, -0.35), (7, 0.35)):
            f = scale.hz(deg) * 2 ** (cents / 1200)
            audio.add(wet, audio.pan(lead(f, vel), side), t)

    # Pad underneath: one chord per two bars, choir for ML-KEM-768.
    for bar in range(0, BARS, 2):
        t = bar * 16 * STEP
        length = 32 * STEP
        for note in scale.chord(chord(bar), 3, octave=-1):
            f = float(audio.midi_to_hz(note))
            if T_DIMENSION[0] - 1.5 <= t < T_REWIND[0]:
                audio.add(wet, audio.choir(f, length, 0.35, attack=1.2, vowel="o"), t)
            else:
                audio.add(wet, audio.pad(f, length, 0.16, attack=0.8, release=1.2), t)

    # Typing: a soft tick per character, panned towards the terminal.
    for start, line in story["terminal"]:
        for c in range(len(line)):
            when = start + c / TYPE_RATE
            if when < T_CLEAR[0]:
                click = audio.tick(rng, 0.05 + 0.03 * rng.random(), 0.008, 6500)
                audio.add(drums, audio.pan(click, -0.55), when)

    # The walker: five rising hops and a landing chord.
    for h in range(5):
        when = T_WALK[0] + 0.45 * (h + 1)
        audio.add(wet, audio.pan(lead(scale.hz(2 * h), 0.45), -0.2 + 0.1 * h), when)
    for d in (0, 2, 4):
        audio.add(wet, lead(scale.hz(7 + d), 0.4), T_WALK[0] + 0.45 * 5 + STEP)

    # The message: one note per letter at its pop, then replayed when decrypted.
    def snap(t):
        return round(t / STEP) * STEP

    melody = [scale.hz(ALPHABET.index(ch) % 10) for ch in MESSAGE.replace(" ", "")]
    for m, (when, x) in enumerate(zip(story["pop"], story["x"])):
        audio.add(wet, audio.pan(lead(melody[m], 0.55), 0.8 * x), snap(when))
        audio.add(
            wet, audio.pan(lead(melody[m], 0.5), 0.8 * x), snap(T_TILES[1]) + m * STEP
        )
    last, latest = (
        {},
        -1.0,
    )  # a letter stabs at most every 1.5 s, all at most 8 a second
    for when, m in story["flips"]:
        if when - last.get(m, -9) < 1.5 or when - latest < 0.125:
            continue
        last[m], latest = when, when
        stab = audio.chip(melody[m] * 2 ** (1 / 12), 0.35, 0.09, 0.125)
        audio.add(drums, audio.pan(stab, 0.8 * story["x"][m]), snap(when))

    # Drums.
    for n in range(steps):
        t = n * STEP
        if not in_beat(t):
            continue
        s16 = n % 16
        bar = bar_of(t)
        full = t >= T_TILES[0]
        chopped = T_SHEAR[0] <= t < T_REWIND[0]
        if s16 in KICKS or (chopped and s16 == 13 and rng.random() < 0.5):
            audio.add(drums, audio.kick(0.9, 50), t)
        if s16 in SNARES and (full or bar % 2):
            audio.add(drums, 0.5 * audio.chip_noise(0.7, 0.07, 3200), t)
            audio.add(drums, audio.tick(rng, 0.45, 0.06, 2200), t)  # layered snare
        elif chopped and rng.random() < 0.14:  # ghost snares
            audio.add(drums, audio.pan(audio.tick(rng, 0.18, 0.05, 2600), 0.2), t)
        hat = (0.16 if s16 % 4 == 2 else 0.09) * (1 if full else 0.7)
        audio.add(drums, audio.pan(audio.tick(rng, hat, 0.014, 8000), 0.25), t)
        if (chopped and rng.random() < 0.2) or t >= T_DIMENSION[0]:  # 32nd rolls
            audio.add(
                drums,
                audio.pan(audio.tick(rng, 0.7 * hat, 0.01, 9000), -0.25),
                t + STEP / 2,
            )
    for i in range(len(SHEARS)):  # a snare ratchet as each shear lands
        land = T_SHEAR[0] + (i + 1) * (T_SHEAR[1] - T_SHEAR[0]) / len(SHEARS)
        for r in range(6):
            audio.add(
                drums,
                audio.chip_noise(0.15 + 0.08 * r, 0.03, 3600),
                snap(land) - (6 - r) * STEP / 3,
            )
    roll_start = T_REWIND[0] - 16 * STEP  # an accelerating snare roll into the rewind
    t, gap = roll_start, STEP
    while t < T_REWIND[0] - 0.02:
        v = 0.15 + 0.5 * (t - roll_start) / (T_REWIND[0] - roll_start)
        audio.add(drums, audio.chip_noise(v, 0.04, 3400), t)
        t += gap
        gap = max(STEP / 3, gap * 0.93)

    # Acid bass from the decrypt to the rewind; its cutoff opens with the key's skew.
    for n in range(steps):
        t = n * STEP
        if not (T_TILES[0] <= t < T_REWIND[0]):
            continue
        deg = BASS_LINE[n % 16]
        if deg is None:
            continue
        skew = float(np.interp(t, story["times"], story["skew"]))
        cutoff = 500 + 900 * min(1.0, np.log(skew) / np.log(200))
        accent = 0.8 if n % 4 == 0 else 0.25 * rng.random()
        f = scale.hz(chord(bar_of(t)) + deg, octave=-2)
        audio.add(bass, acid(f, STEP * 1.6, cutoff, accent), t)
    audio.add(
        bass,
        tape_stop(scale.hz(chord(bar_of(T_REWIND[0])), octave=-1), 1.0),
        T_REWIND[0],
    )
    audio.add(wet, audio.bell(scale.hz(0, octave=1), 0.5, 3.0), T_RETRACT[1])

    wet = audio.delay(wet, 3 * STEP, feedback=0.3, wet=0.22)
    wet = audio.reverb(wet, rng, rt60=1.8, wet=0.25, tone=5500.0)
    track = wet + drums + bass
    logger.info(
        f"Soundtrack: {lead_name} lead, root {scale.note(0)}, {BPM} BPM, {len(story['flips'])} flips"
    )
    return audio.master(track)


def generate(settings: ImageProcessingSettings = None):
    """
    The closest-vector problem told as a story, a 32 s loop (a news special).

    Lattice L = {i b1 + j b2}; every dot carries the letter ALPHABET[(i + 5j) mod 26].
    The message QUANTUM SAFE is encrypted letter by letter as c = v + e: the dot v of
    that letter (picked near the centre with settings.rng) plus an error |e| ≤ NOISE
    that spins whole turns per loop. Faint "traffic" ciphertexts ride on a share of
    the other dots. Decryption is Babai rounding in the current basis B,
    d = B·round(B⁻¹c), read back as the letter of the nearest good-basis dot.

    Every pixel is shaded by the tile it rounds into (Babai cells; colour from a
    smooth field at the tile centre, so sliding tiles change colour continuously; a
    bevel; anti-aliased edges measured in px through the tile heights det/|b|). The
    private key is the hexagonal GOOD basis (always decodes); six integer shears
    b_k += b_other (eased, so rows of tiles slide and re-land on the same dots) turn
    it into the public key, Fibonacci-long and nearly parallel, which decodes to
    garbage.

    The soundtrack (`soundtrack`, energetic IDM; --audio-only bells / keys / acid picks
    the lead) reads the story from `story()`, the same closed forms as the frames, and
    uses settings.audio_rng only.

    The story beats (T_* constants) gate what is drawn: the key arrows, a walker
    showing 3 b1 + 2 b2, encryption, the tiles, the shears, a 2 -> 768 dimension
    ticker; then everything is undone so the loop closes on a still frame. Corner
    panels print the live key (b1, b2 in lattice units, the unimodular U = B·GOOD⁻¹,
    angle, det) and stats (dimension, noise, orthogonality defect "skew", letters
    decrypted); a terminal types the narration. Console text is cmtt10 through
    FT2Font, one instance per render thread.

    Rendering: per-pixel float32 arithmetic for the tiles only while they are
    visible, cv2 for marks, glow at half and quarter size; a pure function of the
    frame index on the render_frames thread pool. --seed picks the message dots,
    the traffic and the noise.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    def bgr(c):
        return np.array(hex_to_bgr(c), np.float32)

    bg = bgr(BACKGROUND)
    lut = (palette_lut(TILES, 256)[:, ::-1] * 255).astype(np.uint8)[:, None, :]
    edge, dot, cipher = bgr(EDGE), bgr(DOT), bgr(CIPHER)
    lost, right_c = bgr(LOST), bgr(RIGHT)
    key_good, key_bad, walk = bgr(KEY_GOOD), bgr(KEY_BAD), bgr(WALK)
    console, console_dim = bgr(CONSOLE), bgr(CONSOLE_DIM)
    panel, panel_edge = bgr(PANEL), bgr(PANEL_EDGE)
    frost_tint, frost_edge = bgr(FROST), bgr(FROST_EDGE)
    grain = rng.normal(0, 2.2, (600, 1100, 1)).astype(np.float32)  # the glass texture

    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    X, Y = xs - CENTRE[0], ys - CENTRE[1]

    # Dots on screen, in good coordinates.
    inv_good = np.linalg.inv(GOOD)
    corners = np.array([[0, 0], [WIDTH, 0], [0, HEIGHT], [WIDTH, HEIGHT]]) - CENTRE
    span = corners @ inv_good
    lo, hi = np.floor(span.min(0)) - 1, np.ceil(span.max(0)) + 1
    grid = np.array(
        [(i, j) for i in range(int(lo[0]), int(hi[0]) + 1)
         for j in range(int(lo[1]), int(hi[1]) + 1)], float,
    )  # fmt: skip
    pos = grid @ GOOD
    on = (np.abs(pos[:, 0]) < WIDTH / 2 + 30) & (
        np.abs(pos[:, 1] + CENTRE[1] - HEIGHT / 2) < HEIGHT / 2 + 30
    )
    grid, pos = grid[on], pos[on]
    letters = letter_of(grid)
    reveal = np.hypot(*pos.T) / 1400  # the twinkle runs out in rings from the origin

    # The message: each letter on a dot of that letter near the middle.
    central = (np.abs(pos[:, 0]) < 400) & (pos[:, 1] > -360) & (pos[:, 1] < 380)
    taken = []
    for ch in MESSAGE.replace(" ", ""):
        options = [
            k for k in np.flatnonzero(central & (letters == ch)) if k not in taken
        ]
        if not options:  # none free in the middle: the nearest free dot of that letter
            free = [k for k in np.flatnonzero(letters == ch) if k not in taken]
            options = [min(free, key=lambda k: np.hypot(*pos[k]))]
        taken.append(int(rng.choice(options)))
    msg_dots = np.array(taken)
    others = np.array([k for k in range(len(grid)) if k not in taken])
    traffic = others[rng.random(len(others)) < TRAFFIC]
    carriers = np.concatenate([msg_dots, traffic])  # message first
    n_msg, n_all = len(msg_dots), len(carriers)
    radius = NOISE * SPACING * np.sqrt(rng.uniform(0.2, 1.0, n_all))
    phase = rng.uniform(0, 2 * np.pi, n_all)
    spin = rng.choice(SPIN, n_all)
    pop = T_ENCRYPT[0] + np.concatenate(
        [np.linspace(0, 1.6, n_msg), rng.uniform(1.0, 2.6, len(traffic))]
    )
    logger.info(
        f"{len(grid)} dots, {n_msg} letters, {len(traffic)} traffic ciphertexts"
    )

    k1 = 2 * np.pi / (2.6 * SPACING) * np.array([0.83, 0.56])
    k2 = 2 * np.pi / (3.4 * SPACING) * np.array([-0.38, 0.92])
    walk_path = [np.zeros(2)]
    for v in [GOOD[0]] * 3 + [GOOD[1]] * 2:
        walk_path.append(walk_path[-1] + v)

    # The letters on the dots, typeset once: faint, the alphabet of this lattice.
    letter_alpha = np.zeros((HEIGHT, WIDTH, 1), np.float32)
    for k in range(len(pos)):
        q = pos[k] + CENTRE
        write(letter_alpha, str(letters[k]), q[0] + 8, q[1] + 22, FONT_LETTER, (0.34,))

    def px(v):
        return tuple(int(round(a * 4)) for a in v)  # cv2 shift = 2

    def arrow(layer, a, b, colour, thick=2, head=18):
        a, b = np.asarray(a, float), np.asarray(b, float)
        length = np.linalg.norm(b - a)
        if length < 1:
            return
        cv2.line(layer, px(a), px(b), colour, thick, cv2.LINE_AA, 2)
        d = (b - a) / length
        nrm = np.array([-d[1], d[0]])
        h = min(head, 0.45 * length)
        tri = [px(b), px(b - h * d + 0.45 * h * nrm), px(b - h * d - 0.45 * h * nrm)]
        cv2.fillPoly(layer, [np.array(tri, np.int32)], colour, cv2.LINE_AA, 2)

    def tiles(b, alpha):
        inv = np.linalg.inv(b).astype(np.float32)
        det = abs(np.linalg.det(b))
        heights = det / np.linalg.norm(b, axis=1)
        c0 = X * inv[0, 0] + Y * inv[1, 0]
        c1 = X * inv[0, 1] + Y * inv[1, 1]
        n0, n1 = np.floor(c0 + 0.5), np.floor(c1 + 0.5)
        u0, u1 = np.abs(c0 - n0), np.abs(c1 - n1)
        a1, a2 = (b @ k1).astype(np.float32), (b @ k2).astype(np.float32)
        f = 0.5 + 0.5 * np.sin(n0 * a1[0] + n1 * a1[1] + 0.7) * np.cos(
            n0 * a2[0] + n1 * a2[1] - 0.4
        )
        idx = np.clip(f * 255, 0, 255).astype(np.uint8)
        colour = cv2.LUT(cv2.merge([idx, idx, idx]), lut).astype(np.float32)
        bevel = 1 - (2 * np.maximum(u0, u1)) ** 4
        colour *= (0.55 + 0.45 * bevel)[..., None]
        dist = np.minimum((0.5 - u0) * heights[1], (0.5 - u1) * heights[0])
        fade = min(1.0, heights.min() / 40.0) ** 2
        line = (np.clip(1.4 - dist, 0, 1) * (0.55 * fade))[..., None]
        colour += line * (edge - colour)
        return bg + alpha * (np.maximum(colour, bg) - bg)

    def box(image, text, rect, title, alpha=1.0):
        """A console window: dark glass, a thin frame, the title set into the frame."""
        x0, y0, x1, y1 = rect
        # Frosted glass: what is behind, blurred, darkened towards the panel colour,
        # lifted by a pale tint and a fixed grain; a light line along the top edge.
        pad = 40
        ya, yb = max(y0 - pad, 0), min(y1 + pad, HEIGHT)
        xa, xb = max(x0 - pad, 0), min(x1 + pad, WIDTH)
        blur = cv2.GaussianBlur(image[ya:yb, xa:xb], (0, 0), 13)
        behind = blur[y0 - ya : y1 - ya, x0 - xa : x1 - xa]
        frost = (
            0.5 * behind + 0.5 * panel + 0.07 * frost_tint + grain[: y1 - y0, : x1 - x0]
        )
        region = image[y0:y1, x0:x1]
        region += alpha * (frost - region)
        frame_colour = (region.mean((0, 1)) * (1 - alpha) + alpha * panel_edge).tolist()
        cv2.rectangle(image, (x0, y0), (x1, y1), frame_colour, 1, cv2.LINE_AA)
        top = image[y0 + 1, x0 + 1 : x1]
        top += 0.35 * alpha * (frost_edge - top)
        label = f" {title} "
        w = tt(label, FONT - 4)[1]
        cut = image[y0 - 1 : y0 + 2, x0 + 16 : x0 + 18 + int(w)]
        cut += alpha * (panel - cut)
        write(text, label, x0 + 18, y0 + 7, FONT - 4, console_dim, alpha)

    def render(frame: int) -> np.ndarray:
        s = frame / FRAME_COUNT * DURATION
        p = progress(s)
        b = basis(p)
        inv = np.linalg.inv(b)
        tile_alpha = ramp(s, T_TILES) * (1 - ramp(s, T_RETRACT))
        if tile_alpha > 0.002:
            image = tiles(b, tile_alpha)
        else:
            image = np.empty((HEIGHT, WIDTH, 3), np.float32)
            image[:] = bg
        layer = np.zeros((HEIGHT, WIDTH, 3), np.float32)
        o = CENTRE

        # Ciphertexts grow out of their dots, spin, and are decoded with the key.
        grow = smoothstep(np.clip((s - pop) / 0.6, 0, 1)) * (1 - ramp(s, T_RETRACT))
        angle = phase + 2 * np.pi * spin * s / DURATION
        base = pos[carriers]
        ct = base + (grow * radius)[:, None] * np.stack(
            [np.cos(angle), np.sin(angle)], 1
        )
        decoded = np.floor(ct @ inv + 0.5) @ b
        dec_letters = letter_of(np.floor(decoded @ inv_good + 0.5))
        wrong = np.linalg.norm(decoded - base, axis=1) > 0.25 * SPACING
        shown = np.flatnonzero(grow > 0.01)

        if tile_alpha > 0.01:  # threads from each ciphertext to where it decodes
            for k in shown:
                faint = 1.0 if k < n_msg else 0.45
                a, d = ct[k] + o, decoded[k] + o
                c = (lost if wrong[k] else cipher) * (0.55 * faint * tile_alpha)
                cv2.line(layer, px(a), px(d), c.tolist(), 2, cv2.LINE_AA, 2)
                if k < n_msg or wrong[k]:
                    ring = (lost if wrong[k] else right_c) * (0.85 * faint * tile_alpha)
                    cv2.circle(layer, px(d), 4 * 10, ring.tolist(), 2, cv2.LINE_AA, 2)

        # The dots, with a slow twinkle running out from the origin.
        twinkle = 0.75 + 0.25 * np.cos(2 * np.pi * (2 * s / DURATION - 3 * reveal))
        for k in range(len(pos)):
            colour = (dot * twinkle[k]).tolist()
            cv2.circle(layer, px(pos[k] + o), 4 * 4, colour, -1, cv2.LINE_AA, 2)

        # Encryption: each letter's dot rings gold as its ciphertext leaves it.
        for m in range(n_msg):
            if s >= pop[m] - 0.05:
                flash = np.exp(-(s - pop[m] + 0.05) / 0.5)
                if flash > 0.02:
                    colour = (walk * flash).tolist()
                    cv2.circle(
                        layer,
                        px(pos[carriers[m]] + o),
                        4 * 15,
                        colour,
                        2,
                        cv2.LINE_AA,
                        2,
                    )

        for k in shown:
            colour = lost if (wrong[k] and tile_alpha > 0.5) else cipher
            colour = colour * (1.0 if k < n_msg else 0.6)
            size = 7 if k < n_msg else 4
            cv2.circle(
                layer, px(ct[k] + o), 4 * size, colour.tolist(), -1, cv2.LINE_AA, 2
            )

        # The walker: 3 b1 + 2 b2, hop by hop from the origin, then it fades.
        if T_WALK[0] <= s < T_WALK[1] + 0.8:
            fading = (1 - ramp(s, (T_WALK[1], T_WALK[1] + 0.8))) * walk
            hops = np.clip((s - T_WALK[0]) / 0.45, 0, len(walk_path) - 1)
            for h in range(int(np.ceil(hops))):
                f = min(1.0, hops - h)
                a = walk_path[h] + o
                end = walk_path[h] + f * (walk_path[h + 1] - walk_path[h]) + o
                arrow(layer, a, end, fading.tolist(), 3, 16)
            if hops >= len(walk_path) - 1:
                cv2.circle(
                    layer,
                    px(walk_path[-1] + o),
                    4 * 16,
                    fading.tolist(),
                    3,
                    cv2.LINE_AA,
                    2,
                )

        # The key: green and short -> amber and long; grows in, shrinks at the end.
        size = ramp(s, T_ARROWS) * (1 - ramp(s, T_RETRACT))
        badness = float(
            np.clip((np.linalg.norm(b, axis=1).max() / SPACING - 1) / 6, 0, 1)
        )
        key = key_good + (key_bad - key_good) * badness
        if size > 0.01:
            for v in b:
                arrow(layer, o, o + size * v, key.tolist(), 5, 24)

        # Glow at half and quarter size.
        half = cv2.resize(
            layer, (WIDTH // 2, HEIGHT // 2), interpolation=cv2.INTER_AREA
        )
        glow = cv2.resize(cv2.GaussianBlur(half, (0, 0), GLOW_SIGMA), (WIDTH, HEIGHT))
        quarter = cv2.resize(
            half, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA
        )
        bloom = cv2.resize(
            cv2.GaussianBlur(quarter, (0, 0), BLOOM_SIGMA), (WIDTH, HEIGHT)
        )
        image += layer + GLOW_GAIN * glow + BLOOM_GAIN * bloom

        # The letters on the dots: crisp, faint, the alphabet of this lattice.
        image += letter_alpha * (console - image)

        # --- Console ---------------------------------------------------------------------
        text = np.zeros_like(image)
        mono = char_advance(FONT)

        box(image, text, KEY_BOX, "key")
        x0, y0 = KEY_BOX[0] + 22, KEY_BOX[1] + 56
        name = "public" if p > 0.5 else "private"
        bu = b / SPACING * np.array([1, -1])  # lattice units, y up
        bu = np.where(np.abs(bu) < 0.005, 0.0, bu)  # no "-0.00"
        lengths = np.linalg.norm(bu, axis=1)
        cosang = bu[0] @ bu[1] / (lengths[0] * lengths[1])
        angle_deg = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        det = abs(np.linalg.det(bu))
        U = (b @ inv_good).round(1) + 0.0
        rows = [
            (f"type  {name}", key),
            (f"b1 ({bu[0, 0]:+6.2f},{bu[0, 1]:+6.2f})  |b1|{lengths[0]:6.2f}", console),
            (f"b2 ({bu[1, 0]:+6.2f},{bu[1, 1]:+6.2f})  |b2|{lengths[1]:6.2f}", console),
            (
                f"U  [{U[0, 0]:+5.1f}{U[0, 1]:+5.1f} ;{U[1, 0]:+5.1f}{U[1, 1]:+5.1f} ]",
                console,
            ),
            (f"angle {angle_deg:5.1f} deg   det {det:4.2f}", console),
            ("det U  +1   -> the same dots", console_dim),
        ]
        for r, (line, colour) in enumerate(rows):
            write(text, line, x0, y0 + r * LINE_H, FONT, colour)

        box(image, text, STATS_BOX, "stats")
        x0 = STATS_BOX[0] + 22
        dim = 2 + int(round(766 * ramp(s, T_DIMENSION) * (1 - ramp(s, T_REWIND))))
        decrypting = tile_alpha > 0.5
        n_right = int(np.sum(~wrong[:n_msg])) if decrypting else None
        skew = lengths[0] * lengths[1] / det
        if n_right is None:
            decrypted, d_colour = "--", console
        else:
            decrypted = f"{n_right}/{n_msg}"
            d_colour = right_c if n_right == n_msg else lost
        real = ramp(s, T_DIMENSION) * (1 - ramp(s, T_REWIND)) > 0.02
        scheme = "ML-KEM-768" if real else "toy 2D"
        stats = [
            (f"scheme {scheme:>11}", key_bad if real else console),
            (f"dimension  {dim:>6}", console if dim == 2 else key_bad),
            (f"noise     <= {NOISE:.2f}", console),
            (f"skew       {skew:6.2f}", console if skew < 1.5 else key_bad),
            (f"letters    {n_msg:>6}", console),
            (f"decrypted  {decrypted:>6}", d_colour),
        ]
        for r, (line, colour) in enumerate(stats):
            write(text, line, x0, y0 + r * LINE_H, FONT, colour)

        # The big line: the message, then what the current key decrypts it to.
        big = char_advance(FONT_BIG)
        left = WIDTH / 2 - big * len(MESSAGE) / 2
        shown_msg = ramp(s, (T_ENCRYPT[0] - 0.6, T_ENCRYPT[0])) * (
            1 - ramp(s, T_RETRACT)
        )
        if shown_msg > 0.01:
            if not decrypting:
                label, chars = "message", [(ch, console) for ch in MESSAGE]
            else:
                label = f"decrypted with the {name} key"  # the window title
                chars, m = [], 0
                for ch in MESSAGE:
                    if ch == " ":
                        chars.append((" ", console))
                        continue
                    got = str(dec_letters[m])
                    chars.append((got, right_c if got == ch else lost))
                    m += 1
            box(image, text, MESSAGE_BOX, label, shown_msg)
            for c_i, (ch, colour) in enumerate(chars):
                write(
                    text, ch, left + c_i * big, MESSAGE_Y, FONT_BIG, colour, shown_msg
                )

        # The terminal: narration typed line by line, scrolling, with a cursor.
        box(image, text, TERM_BOX, "terminal")
        typed = []
        for start, line in TERMINAL:
            if s >= start:
                n = int((s - start) * TYPE_RATE)
                typed.append((line[: min(n, len(line))], n < len(line), line))
        clear = 1 - ramp(s, T_CLEAR)
        tx, ty = TERM_BOX[0] + 22, TERM_BOX[1] + 56
        visible = typed[-TERMINAL_LINES:] if clear > 0.01 else []
        cursor_on = (s * 2) % 1 < 0.5
        for r, (line, typing, full) in enumerate(visible):
            last = r == len(visible) - 1
            prompt = full.startswith("$")
            body = line if prompt else "> " + line
            w = write(
                text,
                body,
                tx,
                ty + r * LINE_H,
                FONT,
                console if last else console_dim,
                clear,
            )
            if last and (typing or cursor_on):
                cx, cy = int(tx + w + 3), int(ty + r * LINE_H)
                cv2.rectangle(text, (cx, cy - 20), (cx + int(mono) - 3, cy + 4),
                              (console * clear).tolist(), -1)  # fmt: skip
        if not visible and cursor_on:
            cv2.rectangle(
                text, (tx, ty - 20), (tx + int(mono) - 3, ty + 4), console.tolist(), -1
            )

        # Phosphor: the console text over a soft glow of itself.
        cover = np.clip(text.max(-1, keepdims=True) / 200, 0, 1)
        image = image * (1 - cover) + text + 0.4 * cv2.GaussianBlur(text, (0, 0), 3.0)
        return image

    def story():
        """What the music needs from the maths: the same closed forms as the frames."""
        times = np.arange(0, DURATION, 1 / 120)
        skews, flips, before = [], [], np.zeros(n_msg, bool)
        base = pos[msg_dots]
        for t in times:
            b = basis(progress(t))
            inv = np.linalg.inv(b)
            bu = b / SPACING
            lengths = np.linalg.norm(bu, axis=1)
            skews.append(lengths[0] * lengths[1] / abs(np.linalg.det(bu)))
            grow = smoothstep(np.clip((t - pop[:n_msg]) / 0.6, 0, 1))
            grow = grow * (1 - ramp(t, T_RETRACT))
            ang = phase[:n_msg] + 2 * np.pi * spin[:n_msg] * t / DURATION
            ct = base + (grow * radius[:n_msg])[:, None] * np.stack(
                [np.cos(ang), np.sin(ang)], 1
            )
            decoded = np.floor(ct @ inv + 0.5) @ b
            wrong = np.linalg.norm(decoded - base, axis=1) > 0.25 * SPACING
            wrong &= ramp(t, T_TILES) * (1 - ramp(t, T_RETRACT)) > 0.5
            flips += [(t, m) for m in np.flatnonzero(wrong & ~before)]
            before = wrong
        return {
            "terminal": TERMINAL, "pop": pop[:n_msg], "x": base[:, 0] / (WIDTH / 2),
            "times": times, "skew": np.array(skews), "flips": flips,
        }  # fmt: skip

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    track = soundtrack(story(), settings.audio_tag, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


if __name__ == "__main__":
    generate()
