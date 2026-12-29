"""
The Proof Is 200 Terabytes Long

Colour every whole number red or blue so that no Pythagorean triple (a² + b² = c², like
3, 4, 5) is all one colour. How far can you go? Each glass bead is a number, 1 to 7,824,
and each faint triangle a Pythagorean triple. This colouring works for all of them.

Then comes 7,825. Make it red and 625² + 7800² = 7825² is all red. Make it blue and
5180² + 5865² = 7825² is all blue. In 2016 Marijn Heule, Oliver Kullmann and Victor Marek
proved that all 2^7825 colourings fail, settling a question Ronald Graham had put a $100
prize on. A SAT solver took about two days on 800 cores, and its proof is almost 200
terabytes long, one of the largest proofs ever.

Listen: a glass bell for the first triples over a low choir, a clash at each failed
colour, and the chord resolving on the proof.

Made with Python, NumPy, Numba & OpenCV. Sound synthesized in NumPy.
#pythagoreantriples #satsolver #mathart #generativeart #randomplots
"""

import base64
import gc

import cv2
import numpy as np
from loguru import logger
from numba import njit

from common import audio
from common.image_processing import ImageProcessingSettings
from common.music import Scale
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    blit_mask,
    frame_count,
    latex_mask,
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "This proof is\n200 terabytes long"
HOOK_Y = 236
HOOK_COLOUR = "#fff3e4"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 5.36  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The maths ----------------------------------------------------------------------
N_OK = 7824  # 1..7824 can be coloured with no one-colour triple
N_BAD = 7825  # 1..7825 cannot (Heule, Kullmann & Marek 2016)
RED_TRIPLE = (625, 7800)  # 625^2 + 7800^2 = 7825^2, both red below
BLUE_TRIPLE = (5180, 5865)  # 5180^2 + 5865^2 = 7825^2, both blue below
# A valid red/blue colouring of 1..7824 (bit n-1 = 1: red), found with CaDiCaL on
# Heule's backbone7824.cnf (cs.utexas.edu/~marijn/ptn) and re-checked in `colouring`
# against every Pythagorean triple.
COLOURING_B64 = (
    "973uz7d/la56zyA33n6Xk/b/Kv7/FO+2Ktz0jyveDPTvel75sH/u36f89Ojnm+mu/J9sve7X+ub/Lzv3V+Hu"
    "XVv+wZ16/7U+a+vOs+33/9/3uOf7zvY9Pxv/0u2m+571s+56dret//DH3LM2eV2umQh+38Yc7+fWs2/3P93V"
    "aWn77q+x7zveNzz/c5i+3f563fK/7eHFN/yH391W/e/gNvYs2+uP8q3ldNJXrGy7rv/8521/8z4sfvz+rv/r"
    "Uz+8bm/T97zz+Vsi4n966s81//q8Z+52W+b3OE//vvX3y7rZ57Xvyt739M7+Fz29q2mbbf9vd1b2mO773vt+"
    "7fnP/7jH2t/2Hb/y95bgiz/fb/asP0bm2M347ua/p2nwf5/2Xlv+yf56X/a/KvKa/Hnuv993qWxulaeJ5nvf"
    "ezHqMsc2+u9+vGcNhuve48//b/2m3+y61/D89t79t/XOX2/zPa7rt//8qXv29s6/eeb37a17/ua9aT7WVvnv"
    "n5y80e/7u398rzju/c/uv9Z2L3vv+uL0/PsOk/7ru/X9NT/6yv2uwmP/oK3+697n/Kte/29Zijv3vq7rY9T+"
    "Oa9yX63+r3LeM2z+P1r+V//78v/837XfT50+f89WO7ty13d960tfm7vncM/5fW5q1+307m/fdn1qt99+v797"
    "n2q9r2++1X95+49/HfZnWtf/oavc82+s+73n2/8/vOX8ZnvL90u8Gt/9ff7in/V97yvOh7Lv/iT+9f/rf2Pd"
    "yzOHc7XuO942vWfb1u+/CzG+9j/veZzzvfwa37e2zvtP8q1da973fflz/O789+nfd7RrN97n9/967/f0q1ve"
    "wT38/v2Ozfd62rLR43pfMr/s21/lPby63eE47js/dy9m+572bO86//ZN/jeWrnfsNt52fe/7T/+bz2ve/37o"
    "/R3+/8961rb4f/L/g/nme+rnOI570Kf633vW/z9ve73fGa9z3vN9tXvWl9z3e3/2/bd7h9bT/nF99/7+eve2"
    "l+973pk95vnbt6RPap922m3J3/+973fft7T6Pznzue7yu7b85nnbr/3ufM5ffav717as32v7d7lu+8/+vf97"
    "/7c3tzvedq/uqs329PW3D9f1a3+ui+vXB96yt7Vu3+D/7+neXbF/W3z/tflj9v/86nsO9u7/Uo+U/f15X/X/"
    "b7r++a+vf91reWc7v/fzz3udtjy3/86/yeVY2ve59Xm+871OE96yd+5Znt+8p1uO/78+ec82PW5pn/H//2ve"
    "/n/rX/v2va76W/V8759t5/7vftv+s99/zv8r7XtbUrXQ"
)

# --- Timeline (s) -------------------------------------------------------------------
N_START = 6  # numbers already lit at frame 0 (with 3, 4, 5 joined)
FILL_END = 3.6  # every number up to 7,824 is lit
FILL_EASE = 1.35  # >1 eases the growth of log n into its end
APPEAR = 3.95  # 7,825 appears
RED_TRY = (4.3, 5.85)  # 7,825 made red
BLUE_TRY = (5.95, 7.5)  # 7,825 made blue
BOTH = 7.6  # neither: both triangles, the bead flickers
PROOF = 10.0  # the proof's numbers
FADE_OUT = 0.35  # s to black at the very end

# --- Layout -------------------------------------------------------------------------
CX, CY = WIDTH / 2, 835.0  # centre of the sunflower spiral
DISC = 418.0  # px radius of the whole spiral at zoom 1
SPACING = DISC / np.sqrt(N_BAD)  # n sits at radius SPACING sqrt(n - 1/2)
GOLDEN = np.pi * (3 - np.sqrt(5))  # the golden angle
BEAD = 0.45 * SPACING * np.sqrt(np.pi)  # bead radius at zoom 1 (~3.8 px)
FRONT = 335.0  # px: while filling, the newest beads sit this far from the centre
SPIN = 0.035  # rad/s the spiral turns
TARGET_ANGLE = -0.75  # rad (screen, y down): where 7,825 sits during the tries
LABEL_MIN, LABEL_FULL = 32.0, 40.0  # bead radius at which digits fade in / are full
TOP_Y = 250  # top text band
RULE_Y = 1280  # the rule under the spiral; all text ends above Instagram's caption
COUNT_Y = 1365  # the counter under it
COUNT_X = 390  # its left edge
LABEL_BOTTOM = 1240  # number labels stay above this

# --- Look: glass beads on a dark field ----------------------------------------------
RED = np.array([1.0, 0.13, 0.10])  # linear RGB, glass body tints
BLUE = np.array([0.16, 0.46, 1.0])
NEUTRAL = np.array([0.78, 0.80, 0.86])
BEAD_GAIN = 1.25
FLASH, FLASH_DECAY = 2.2, 0.22  # a new bead flares white, decaying over this many s
WEB = 0.16  # brightness of a settled triangle
WEB_FLASH = 0.6  # and of a new one
WEB_FLASH_AGE = 0.35  # s a new triangle stays bright
DIM = 0.42  # everything else during the tries
BG_TOP = np.array([0.010, 0.010, 0.022])
BG_GLOW = np.array([0.030, 0.018, 0.050])
TEXT = np.array([1.75, 1.62, 1.45])  # warm white, before the tone map
TEXT_RED = np.array([2.6, 0.55, 0.42])
TEXT_BLUE = np.array([0.55, 1.15, 2.6])
SHADOW = 0.9  # how dark the halo behind text gets
EXPOSURE = 1.0
WORKERS = 6  # threads (other renders share the machine)

# --- Sound --------------------------------------------------------------------------
ROOT = 50  # D3: D dorian
BELL_GAP = 0.2  # at most one bell per this many s while filling


def colouring():
    """colour[n] for n = 0..N_OK: 1 red, 0 blue (index 0 unused)."""
    bits = np.unpackbits(
        np.frombuffer(base64.b64decode("".join(COLOURING_B64)), np.uint8)
    )
    return np.concatenate([[0], bits[:N_OK]]).astype(np.uint8)


def pythagorean_triples(n):
    """All (a, b, c) with a < b < c <= n and a^2 + b^2 = c^2, sorted by c."""
    out = []
    for c in range(5, n + 1):
        a = np.arange(1, int(c / np.sqrt(2)) + 1, dtype=np.int64)
        b2 = c * c - a * a
        b = np.round(np.sqrt(b2)).astype(np.int64)
        hit = (b * b == b2) & (b > a)
        out.extend((int(x), int(y), c) for x, y in zip(a[hit], b[hit]))
    return np.array(out, np.int64)


def fill_curve():
    """(times, log n): log n grows from log N_START at t=0 to log N_OK at FILL_END."""
    u = np.linspace(0.0, 1.0, 20001)
    g = 1 - (1 - u) ** FILL_EASE
    return u * FILL_END, np.log(N_START) + (np.log(N_OK) - np.log(N_START)) * g


def bead_sprites(radius, colours, offsets):
    """
    Glass beads of `radius` px as emission images: (len(colours) + 1) x offsets^2
    sprites of shape (h, h, 3), the last kind the white flare. Each is shifted by a
    sub-pixel offset (offsets per axis) so small beads move smoothly. The body darkens
    to the middle and brightens at the rim (Fresnel), light focuses into a caustic on
    the far side, and a small specular highlight sits up-left.
    """
    h = int(np.ceil(2 * radius + 4))
    sub = (np.arange(offsets) / offsets)[:, None] * np.ones(offsets)
    kinds = len(colours) + 1
    out = np.zeros((kinds, offsets * offsets, h, h, 3), np.float32)
    yy, xx = np.mgrid[0:h, 0:h].astype(np.float32)
    for k, (oy, ox) in enumerate(zip(sub.ravel(), sub.T.ravel())):
        u = (xx - (h - 1) / 2 - ox) / radius
        v = (yy - (h - 1) / 2 - oy) / radius
        d2 = u * u + v * v
        d = np.sqrt(d2)
        aa = np.clip(radius * (1 - d) + 0.5, 0, 1)
        body = 0.10 + 0.25 * (1 - d2).clip(0) + 0.6 * d2**3
        caustic = 0.95 * np.exp(-((u - 0.28) ** 2 + (v - 0.36) ** 2) / 0.09)
        spec = 2.4 * np.exp(
            -((u + 0.36) ** 2 + (v + 0.40) ** 2) / 0.012
        ) + 0.3 * np.exp(-((u + 0.3) ** 2 + (v + 0.3) ** 2) / 0.07)
        for c, colour in enumerate(colours):
            out[c, k] = aa[..., None] * (
                (body + caustic)[..., None] * colour + spec[..., None] * 0.9
            )
        out[-1, k] = (aa * (0.55 + 0.8 * d2))[..., None] * np.array([1.0, 0.95, 0.9])
    return out.reshape(kinds * offsets * offsets, h, h, 3)


@njit(nogil=True, cache=False)
def paste(canvas, sprites, x0, y0, index, gain):
    """Add sprites[index[i]] * gain[i] with top-left (x0[i], y0[i]), clipped."""
    height, width = canvas.shape[0], canvas.shape[1]
    h = sprites.shape[1]
    for i in range(len(x0)):
        g = gain[i]
        if g <= 0:
            continue
        s = sprites[index[i]]
        for dy in range(h):
            y = y0[i] + dy
            if y < 0 or y >= height:
                continue
            for dx in range(h):
                x = x0[i] + dx
                if x < 0 or x >= width:
                    continue
                for c in range(3):
                    canvas[y, x, c] += g * s[dy, dx, c]


def digit_masks(size):
    """Masks of 0..9 in Computer Modern, each in an equal-width cell on one baseline."""
    row = latex_mask(r"$0\,1\,2\,3\,4\,5\,6\,7\,8\,9$", size)
    ink = row.max(0) > 0.02
    edges = np.flatnonzero(np.diff(ink.astype(int)))
    starts, ends = edges[0::2] + 1, edges[1::2] + 1
    cell = int(0.5 * size) + 4
    digits = []
    for a, b in zip(starts, ends):
        glyph = row[:, a:b]
        box = np.zeros((row.shape[0], cell), np.float32)
        x = (cell - glyph.shape[1]) // 2
        box[:, x : x + glyph.shape[1]] = glyph
        digits.append(box)
    assert len(digits) == 10, len(digits)
    return digits


def halo_of(mask, sigma=13.0):
    """A soft dark halo under a text mask, padded so it can spread."""
    pad = int(3 * sigma)
    halo = cv2.GaussianBlur(np.pad(mask, pad), (0, 0), sigma)
    return np.clip(halo * 2.6, 0, 1), pad


class Text:
    """A LaTeX line with its halo, ready to composite."""

    def __init__(self, tex, size, colour=TEXT):
        self.mask = latex_mask(tex, size)
        self.halo, self.pad = halo_of(self.mask)
        self.colour = np.asarray(colour, np.float32)

    def put(self, image, x, y, alpha, anchor="centre"):
        if alpha <= 0.003:
            return
        x, y = int(round(x)), int(round(y))
        if anchor == "left":
            x += self.mask.shape[1] // 2
        dark = np.zeros(3, np.float32)
        blit_mask(image, self.halo, x, y - self.pad, dark, SHADOW * alpha, "centre")
        blit_mask(image, self.mask, x, y, self.colour, alpha, "centre")


def window(s, start, end, rise=0.35, fall=0.35):
    """1 inside [start, end], with smoothstep edges of `rise` and `fall` s."""
    return float(smoothstep((s - start) / rise)) * (
        1 - float(smoothstep((s - end) / fall))
    )


def generate(settings: ImageProcessingSettings = None):
    """
    The boolean Pythagorean triples problem (Heule, Kullmann & Marek, SAT 2016), as a
    one-shot: {1..7824} can be 2-coloured with no monochromatic a^2 + b^2 = c^2, and
    {1..7825} cannot.

    The numbers sit on a sunflower (Vogel) spiral, n at radius SPACING sqrt(n - 1/2)
    and angle n * golden angle, so the disc fills evenly as n grows. Each n is a glass
    bead in its colour from COLOURING_B64, a valid colouring of 1..7824 (found with
    CaDiCaL on Heule's backbone7824.cnf; `generate` re-checks it against all 9,465
    triples with c <= 7824). Each triple is drawn as a faint triangle joining its three
    beads, tinted by its majority colour.

    Time: log n grows from log N_START to log N_OK over FILL_END s (eased at the end),
    so bead n lights at a known time t_n and flares white, decaying by FLASH_DECAY; a
    triangle lights with its largest number. The camera zoom keeps the newest beads at
    FRONT px (smooth max with 1), so frame 0 shows a few big marbles with their digits
    and the 3-4-5 triangle, and it pulls back to the whole disc by FILL_END. The disc
    turns at SPIN rad/s, phased so 7,825 lands at TARGET_ANGLE. Then 7,825 appears: made
    red, the all-red triangle 625, 7800, 7825 draws itself in thick glowing lines; made
    blue, 5180, 5865, 7825 does (these are 7825's only triples whose other two numbers
    share a colour in this colouring, as the code checks). Then both, the bead flickering
    between colours, and the proof's facts. All of it is a closed form in t.

    Render: NumPy + cv2 + a Numba sprite paster per frame on WORKERS threads. Beads are
    sprites of the frame's radius (sub-pixel variants when small) pasted additively,
    triangles cv2.polylines (anti-aliased) into per-colour layers; a three-scale bloom,
    then the LaTeX text over soft dark halos, then tone-mapped with 1 - exp(-x). The
    only randomness is the soundtrack's (settings.audio_rng); the frames are the same
    for every seed. The posted video is `--seed 0` with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)

    colour = colouring()
    triples = pythagorean_triples(N_BAD)
    ok = triples[triples[:, 2] <= N_OK]
    mono = colour[ok[:, 0]] == colour[ok[:, 1]]
    mono &= colour[ok[:, 1]] == colour[ok[:, 2]]
    assert not mono.any(), "the colouring has a one-colour triple"
    last = triples[triples[:, 2] == N_BAD]
    for (a, b), c in ((RED_TRIPLE, 1), (BLUE_TRIPLE, 0)):
        assert a * a + b * b == N_BAD**2 and colour[a] == colour[b] == c
    logger.info(
        f"{len(ok):,} triples up to {N_OK}, all two-coloured; {len(last)} more with "
        f"c = {N_BAD}: {[tuple(int(x) for x in t) for t in last]}"
    )
    colour = np.concatenate([colour, [2]])  # 7825: neutral glass until it's tried

    # --- When each number lights --------------------------------------------------
    grid_t, grid_log = fill_curve()
    n_all = np.arange(1, N_BAD + 1)
    lit = np.interp(np.log(np.maximum(n_all, 1)), grid_log, grid_t)
    lit[n_all <= N_START] = -10.0
    lit[N_BAD - 1] = APPEAR
    lit_at = np.concatenate([[-10.0], lit])  # indexed by n
    tri = ok
    tri_lit = lit_at[tri[:, 2]]
    tri_red = (colour[tri[:, 0]] + colour[tri[:, 1]] + colour[tri[:, 2]]) >= 2

    radius = SPACING * np.sqrt(n_all - 0.5)
    angle = n_all * GOLDEN
    rot0 = TARGET_ANGLE - angle[-1] - SPIN * 0.5 * (RED_TRY[0] + BLUE_TRY[1])

    def camera(s):
        """(zoom, rotation) at time s."""
        log_n = np.interp(s, grid_t, grid_log)
        z_fill = FRONT / (SPACING * np.sqrt(np.exp(log_n)))
        zoom = (1 + z_fill**8) ** (1 / 8)
        return zoom, rot0 + SPIN * s

    def positions(s):
        zoom, rot = camera(s)
        x = CX + zoom * radius * np.cos(angle + rot)
        y = CY + zoom * radius * np.sin(angle + rot)
        return x, y, zoom

    # --- Text, built once ---------------------------------------------------------
    digits = digit_masks(120)

    def number_mask(n):
        return np.hstack([digits[int(d)] for d in str(n)])

    def count_at(s):
        """The counter's value at time s: the largest number lit."""
        if s >= APPEAR:
            return N_BAD
        log_n = np.interp(s, grid_t, grid_log)
        return int(min(np.floor(np.exp(log_n) + 1e-6), N_OK))

    # every value the counter shows, typeset up front (mathtext isn't thread-safe)
    counters = {
        n: Text(rf"$n = {n:,}$".replace(",", "{,}"), 74)
        for n in {
            count_at(DURATION * f / (FRAME_COUNT - 1)) for f in range(FRAME_COUNT)
        }
    }

    label_numbers = np.arange(1, 160)
    bead_labels = {int(n): number_mask(int(n)) for n in label_numbers}
    highlight_labels = {
        n: Text(rf"${n}$", 64, c)
        for n, c in (
            (625, TEXT_RED),
            (7800, TEXT_RED),
            (5180, TEXT_BLUE),
            (5865, TEXT_BLUE),
            (N_BAD, TEXT),
        )
    }
    rule = Text(r"$\mathrm{no}\ a^2+b^2=c^2\ \mathrm{all\ one\ colour}$", 66)
    possible = Text(r"$1\ \mathrm{to}\ 7{,}824{:}\ \mathrm{it\ works}$", 72)
    red_head = Text(r"$\mathrm{Make\ 7{,}825\ red{:}}$", 68, TEXT_RED)
    red_eq = Text(r"$625^2+7800^2=7825^2$", 72, TEXT_RED)
    blue_head = Text(r"$\mathrm{Make\ it\ blue{:}}$", 68, TEXT_BLUE)
    blue_eq = Text(r"$5180^2+5865^2=7825^2$", 72, TEXT_BLUE)
    stuck = Text(r"$\mathrm{7{,}825\ has\ no\ colour\ left}$", 72)
    every = [
        Text(r"$\mathrm{All}\ 2^{7825}\ \mathrm{colourings\ fail}$", 74),
        Text(r"$\mathrm{(a\ number\ with\ 2{,}356\ digits)}$", 58),
    ]
    authors = [
        Text(r"$\mathrm{Heule{,}\ Kullmann\ and\ Marek{,}\ 2016}$", 62),
    ]
    proof = [
        Text(r"$\mathrm{The\ proof{:}\ almost\ 200\ terabytes}$", 72),
        Text(r"$\mathrm{a\ SAT\ solver{,}\ 800\ cores{,}\ about\ 2\ days}$", 58),
    ]

    # --- Static layers --------------------------------------------------------------
    rows_, cols_ = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    glow = np.exp(-(((cols_ - CX) / 650) ** 2) - ((rows_ - CY) / 820) ** 2)
    background = (
        BG_TOP[None, None, :] + glow[..., None] * BG_GLOW[None, None, :]
    ).astype(np.float32)
    colours = [BLUE, RED, NEUTRAL]
    red_set = {625, 7800}
    blue_set = {5180, 5865}

    def bloom(image):
        small = cv2.resize(
            image, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA
        )
        b1 = cv2.GaussianBlur(small, (0, 0), 1.6)
        b2 = cv2.GaussianBlur(small, (0, 0), 6.0)
        tiny = cv2.resize(
            small, (WIDTH // 16, HEIGHT // 16), interpolation=cv2.INTER_AREA
        )
        b3 = cv2.GaussianBlur(tiny, (0, 0), 5.0)
        up = lambda im: cv2.resize(im, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        return 0.45 * up(b1) + 0.4 * up(b2) + 0.35 * up(b3)

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)
        x, y, zoom = positions(s)
        r_bead = BEAD * zoom
        canvas = np.zeros((HEIGHT, WIDTH, 3), np.float32)

        red_w = window(s, RED_TRY[0], RED_TRY[1], 0.25, 0.3)
        blue_w = window(s, BLUE_TRY[0], BLUE_TRY[1], 0.25, 0.3)
        both_w = float(smoothstep((s - BOTH) / 0.5))
        trying = max(red_w, blue_w)
        dim = 1 - (1 - DIM) * max(
            trying, 0.7 * both_w * (1 - float(smoothstep((s - PROOF) / 0.8)))
        )

        # 7,825's colour now: neutral, red, blue, or flickering between them
        if s < RED_TRY[0]:
            c_last = 2
        elif s < 0.5 * (RED_TRY[1] + BLUE_TRY[0]):
            c_last = 1
        elif s < BLUE_TRY[1] + 0.05:
            c_last = 0
        else:
            c_last = 1 if np.sin(2 * np.pi * 1.6 * (s - BOTH)) > 0 else 0

        # --- the triangles ------------------------------------------------------------
        web_red = np.zeros((HEIGHT, WIDTH), np.float32)
        web_blue = np.zeros((HEIGHT, WIDTH), np.float32)
        web_new = np.zeros((HEIGHT, WIDTH), np.float32)
        shown = tri_lit <= s
        if shown.any():
            pts = np.stack([x[tri[shown] - 1], y[tri[shown] - 1]], -1)
            pts = np.round(pts * 16).astype(np.int32)
            on = (
                (pts[..., 0].max(1) > -16 * 50)
                & (pts[..., 0].min(1) < 16 * (WIDTH + 50))
                & (pts[..., 1].max(1) > -16 * 50)
                & (pts[..., 1].min(1) < 16 * (HEIGHT + 50))
            )
            age = s - tri_lit[shown]
            new = age < WEB_FLASH_AGE
            thick = 1 if zoom < 6 else 2
            for layer, sel in (
                (web_red, on & tri_red[shown] & ~new),
                (web_blue, on & ~tri_red[shown] & ~new),
                (web_new, on & new),
            ):
                if sel.any():
                    cv2.polylines(
                        layer, list(pts[sel]), True, 1.0, thick, cv2.LINE_AA, 4
                    )
        web_gain = WEB * dim * (1 + 2.0 * max(0.0, 1 - s / 1.2))
        canvas += web_gain * (
            web_red[..., None] * RED + web_blue[..., None] * BLUE
        ).astype(np.float32)
        new_gain = (
            WEB_FLASH
            * min(1.0, max(0.15, r_bead / 30))
            * (1 - float(smoothstep((s - FILL_END) / 0.4)))
        )
        canvas += (new_gain * web_new[..., None] * np.array([1.0, 0.85, 0.95])).astype(
            np.float32
        )

        # --- the two failing triangles, thick and bright ---------------------------
        hot = np.zeros((HEIGHT, WIDTH), np.float32)
        hot_blue = np.zeros((HEIGHT, WIDTH), np.float32)
        for (a, b), w, layer, start in (
            (RED_TRIPLE, max(red_w, both_w * 0.8), hot, RED_TRY[0]),
            (BLUE_TRIPLE, max(blue_w, both_w * 0.8), hot_blue, BLUE_TRY[0]),
        ):
            if w <= 0.003:
                continue
            p = np.array(
                [
                    [x[N_BAD - 1], y[N_BAD - 1]],
                    [x[a - 1], y[a - 1]],
                    [x[b - 1], y[b - 1]],
                ]
            )
            # the triangle draws itself: 7825 -> a -> b -> 7825 over 0.45 s
            grow = float(smoothstep((s - start - 0.1) / 0.45)) if s < BOTH else 1.0
            edges = [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])]
            for k, (p0, p1) in enumerate(edges):
                f = np.clip(grow * 3 - k, 0, 1)
                if f <= 0:
                    continue
                q1 = p0 + (p1 - p0) * f
                cv2.line(
                    layer,
                    tuple(np.round(p0 * 16).astype(int)),
                    tuple(np.round(q1 * 16).astype(int)),
                    w,
                    4,
                    cv2.LINE_AA,
                    4,
                )
        canvas += 1.6 * hot[..., None] * RED.astype(np.float32)
        canvas += 1.6 * hot_blue[..., None] * BLUE.astype(np.float32)

        # --- the beads -----------------------------------------------------------
        offsets = 4 if r_bead < 8 else 1
        sprites = bead_sprites(r_bead, colours, offsets)
        per_kind = offsets * offsets
        h = sprites.shape[1]
        visible = (lit <= s) & (x > -h) & (x < WIDTH + h) & (y > -h) & (y < HEIGHT + h)
        visible[N_BAD - 1] = False  # drawn on its own, bigger
        special = list(red_set | blue_set)
        idx = np.flatnonzero(visible)
        idx = idx[~np.isin(idx + 1, special)] if s >= RED_TRY[0] else idx
        cx = x[idx] - (h - 1) / 2
        cy = y[idx] - (h - 1) / 2
        x0 = np.floor(cx).astype(np.int64)
        y0 = np.floor(cy).astype(np.int64)
        sub = np.minimum((cy - y0) * offsets, offsets - 1).astype(
            np.int64
        ) * offsets + np.minimum((cx - x0) * offsets, offsets - 1).astype(np.int64)
        if offsets == 1:
            sub[:] = 0
        age = s - lit[idx]
        flash = (
            FLASH
            * min(1.0, max(0.1, r_bead / 40))
            * np.exp(-np.maximum(age, 0) / FLASH_DECAY)
            * (age >= 0)
        )
        kind = colour[idx + 1].astype(np.int64)
        gain = np.full(len(idx), BEAD_GAIN * dim)
        paste(canvas, sprites, x0, y0, kind * per_kind + sub, gain)
        paste(
            canvas,
            sprites,
            x0,
            y0,
            np.full(len(idx), 3 * per_kind, np.int64) + sub,
            flash * dim,
        )

        # the beads in play: bigger, brighter
        big = bead_sprites(max(r_bead * 1.9, 7.0), colours, 1)
        hb = big.shape[1]
        play = []
        if s >= APPEAR - 0.05:
            pulse = 1 + 0.25 * np.sin(2 * np.pi * 1.2 * (s - APPEAR))
            appear = float(smoothstep((s - APPEAR) / 0.25))
            play.append(
                (
                    N_BAD,
                    c_last,
                    1.5 * appear * pulse,
                    3.0 * np.exp(-max(s - APPEAR, 0) / 0.3),
                )
            )
        if s >= RED_TRY[0]:
            for n in special:
                w = red_w if n in red_set else blue_w
                w = max(w, both_w * 0.8)
                base = BEAD_GAIN * dim
                play.append((n, int(colour[n]), base + 1.3 * w, 0.4 * w))
        for n, c, g, fl in play:
            bx = int(np.floor(x[n - 1] - (hb - 1) / 2))
            by = int(np.floor(y[n - 1] - (hb - 1) / 2))
            for k, gg in ((c, g), (3, fl)):
                paste(
                    canvas,
                    big,
                    np.array([bx]),
                    np.array([by]),
                    np.array([k], np.int64),
                    np.array([gg]),
                )

        image = background + canvas + bloom(canvas)

        # --- digits on the big early beads ----------------------------------------
        label_alpha = float(smoothstep((r_bead - LABEL_MIN) / (LABEL_FULL - LABEL_MIN)))
        if label_alpha > 0.003:
            for n in label_numbers:
                if lit[n - 1] > s:
                    continue
                bx, by = x[n - 1], y[n - 1]
                if not (
                    -r_bead < bx < WIDTH + r_bead and -r_bead < by < HEIGHT + r_bead
                ):
                    continue
                mask = bead_labels[int(n)]
                scale = min(
                    0.62 * r_bead / mask.shape[0] * 1.6, 1.25 * r_bead / mask.shape[1]
                )
                size = (
                    max(1, int(mask.shape[1] * scale)),
                    max(1, int(mask.shape[0] * scale)),
                )
                m = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
                halo, pad = halo_of(m, max(3.0, 0.12 * r_bead))
                top = int(by - m.shape[0] / 2)
                blit_mask(
                    image,
                    halo,
                    int(bx),
                    top - pad,
                    (0, 0, 0),
                    0.75 * label_alpha,
                    "centre",
                )
                blit_mask(image, m, int(bx), top, TEXT, label_alpha, "centre")

        # labels beside the beads in play
        for n, w in (
            (625, red_w),
            (7800, red_w),
            (5180, blue_w),
            (5865, blue_w),
            (
                N_BAD,
                float(smoothstep((s - APPEAR) / 0.3))
                * (1 - float(smoothstep((s - PROOF) / 0.5))),
            ),
        ):
            if n != N_BAD:
                w = max(w, both_w * (1 - float(smoothstep((s - PROOF) / 0.5))))
            if w <= 0.003:
                continue
            lab = highlight_labels[n]
            dx, dy = x[n - 1] - CX, y[n - 1] - CY
            dist = np.hypot(dx, dy) + 1e-6
            off = 2.2 * r_bead + 18 + 0.5 * lab.mask.shape[1]
            lx = np.clip(
                x[n - 1] + dx / dist * off,
                0.5 * lab.mask.shape[1] + 12,
                WIDTH - 0.5 * lab.mask.shape[1] - 12,
            )
            ly = y[n - 1] + dy / dist * (2.2 * r_bead + 22) - lab.mask.shape[0] / 2
            if ly + lab.mask.shape[0] > LABEL_BOTTOM:  # inward, clear of the rule
                lx = np.clip(
                    x[n - 1] - dx / dist * off,
                    0.5 * lab.mask.shape[1] + 12,
                    WIDTH - 0.5 * lab.mask.shape[1] - 12,
                )
                ly = y[n - 1] - dy / dist * (2.2 * r_bead + 22) - lab.mask.shape[0] / 2
            lab.put(image, lx, ly, w)

        # --- text bands ---------------------------------------------------------------
        rule_w = window(s, -1.0, BOTH + 0.3, 0.3, 0.4)
        rule.put(image, CX, RULE_Y, rule_w)
        count_w = window(s, -1.0, BOTH + 0.3, 0.3, 0.4)
        if count_w > 0.003:
            n_now = count_at(s)
            counters[n_now].put(image, COUNT_X, COUNT_Y, count_w, "left")
        possible.put(
            image,
            CX,
            TOP_Y + 20,
            window(s, FILL_END - 0.1, RED_TRY[0] - 0.3, 0.25, 0.25),
        )
        red_head.put(image, CX, TOP_Y, red_w)
        red_eq.put(image, CX, TOP_Y + 90, red_w)
        blue_head.put(image, CX, TOP_Y, blue_w)
        blue_eq.put(image, CX, TOP_Y + 90, blue_w)
        stuck.put(image, CX, TOP_Y + 20, window(s, BOTH, PROOF - 0.4, 0.4, 0.4))
        every_w = window(s, BOTH + 0.6, PROOF - 0.4, 0.4, 0.4)
        every[0].put(image, CX, RULE_Y - 10, every_w)
        every[1].put(image, CX, RULE_Y + 82, every_w)
        end_w = window(s, PROOF, DURATION + 1, 0.5, 0.1)
        authors[0].put(image, CX, TOP_Y + 20, end_w)
        proof[0].put(image, CX, RULE_Y - 10, end_w)
        proof[1].put(
            image, CX, RULE_Y + 82, window(s, PROOF + 0.5, DURATION + 1, 0.5, 0.1)
        )

        image = 1.0 - np.exp(-EXPOSURE * np.maximum(image, 0))
        fade = 1 - float(smoothstep((s - (DURATION - FADE_OUT)) / FADE_OUT))
        return image * (255.0 * fade)

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        rgb=True,
        workers=WORKERS,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    track = soundtrack(lit_at, tri, positions, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(lit_at, tri, positions, rng):
    """
    Ambient, D dorian: a sustained choir ("u") and low strings bed whose chords follow
    the story, with sparse glass bells on top. While the numbers fill, a bell sounds
    when a primitive Pythagorean triple lights (its largest number's time t_c, at most
    one per BELL_GAP s), pitched by where that bead sits around the disc (angle ->
    scale degree) and panned by its x. The chord moves from Dm9 (filling) to a tense
    Bbmaj7#11 when 7,825 appears; each failed colour is a struck minor-second clash as
    its triangle closes; a dark A sus chord holds while 7,825 has no colour left, and
    the proof lands on D major, with a rising bell arpeggio, ringing out.
    settings.audio_rng only humanises timing and touch and seeds the reverb.
    One-shot: circular=False everywhere, master(loop=False).
    """
    track = audio.silence(DURATION)
    scale = Scale(ROOT + 12, "dorian")

    def bell(midi, when, velocity, position=0.0, length=4.0):
        when = max(0.0, when + float(rng.normal(0, 0.006)))
        velocity = float(np.clip(velocity + rng.normal(0, 0.02), 0.05, 0.9))
        note = audio.bell(float(audio.midi_to_hz(midi)), round(velocity, 2), length)
        audio.add(track, audio.pan(note, position), when, circular=False)

    def chord(notes, start, end, velocity, voice="choir", release=2.0):
        for midi in notes:
            f = float(audio.midi_to_hz(midi))
            if voice == "choir":
                sound = audio.choir(
                    f, end - start, velocity, attack=0.8, release=release, vowel="u"
                )
            else:
                sound = audio.strings(
                    f,
                    end - start,
                    velocity,
                    attack=0.6,
                    release=release,
                    brightness=0.3,
                )
            audio.add(track, sound, start, circular=False)

    # the bed
    chord((50, 57, 60, 64, 65), 0.0, APPEAR + 0.2, 0.30)
    chord((38,), 0.0, APPEAR + 0.2, 0.22, "strings")
    chord((46, 53, 57, 64), APPEAR, BOTH + 0.1, 0.30)
    chord((34, 46), APPEAR, BOTH + 0.1, 0.26, "strings")
    chord((45, 50, 52, 55), BOTH, PROOF + 0.1, 0.32)
    chord((33, 45), BOTH, PROOF + 0.1, 0.28, "strings")
    chord((50, 57, 62, 66, 69), PROOF, DURATION - 1.2, 0.34, release=2.6)
    chord((38, 50), PROOF, DURATION - 1.2, 0.3, "strings", release=2.6)

    # bells for the primitive triples as they light
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    primitive = np.gcd(a, b) == 1
    times = np.maximum(lit_at[c[primitive]], 0.04)
    order = np.argsort(times, kind="stable")
    next_free, count = 0.0, 0
    for i in order:
        when = float(times[i])
        if when > FILL_END - 0.1:
            break
        if when < next_free:
            continue
        n = int(c[primitive][i])
        x, y, _ = positions(when)
        ang = (np.arctan2(y[n - 1] - CY, x[n - 1] - CX) + np.pi) / (2 * np.pi)
        degree = int(ang * 9)
        velocity = 0.42 - 0.12 * when / FILL_END
        bell(
            scale.note(degree),
            when,
            velocity,
            float(np.clip((x[n - 1] - CX) / CX, -1, 1)) * 0.7,
        )
        next_free = when + BELL_GAP
        count += 1

    # 7,825 appears, then fails twice
    bell(ROOT + 31, APPEAR, 0.45, 0.4, 5.0)  # A5
    for start, pair, side in (
        (RED_TRY[0], (76, 77), -0.3),
        (BLUE_TRY[0], (71, 72), 0.3),
    ):
        close = start + 0.55
        for k, midi in enumerate(pair):
            bell(midi, close + 0.02 * k, 0.5, side)
        bell(ROOT - 12 + 24, close, 0.35, 0.0, 5.0)
    # the proof: a rising D major arpeggio
    for k, midi in enumerate((74, 78, 81, 86)):
        bell(midi, PROOF + 0.18 * k, 0.42 - 0.04 * k, -0.4 + 0.27 * k, 5.0)

    track = audio.highpass(track, 45.0, circular=False)
    track = audio.lowpass(track, 6500.0, circular=False)
    track = audio.delay(track, 0.375, feedback=0.3, wet=0.14, circular=False)
    track = audio.reverb(track, rng, rt60=4.5, wet=0.45, tone=3800.0, circular=False)
    logger.info(f"Soundtrack: D dorian choir and strings, {count} triple bells")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
