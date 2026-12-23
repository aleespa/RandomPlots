"""
You Hear a Note That Isn't There

Delete the lowest note from a sound and you still hear it. This is the missing
fundamental, drawn: eight harmonics of one low note f₀, each in its own colour of the
spectrum (f₀, 2f₀, 3f₀ ... 8f₀), and in front their sum, the white wave.

Then the fundamental is deleted. The wave changes shape but keeps repeating at the
same rate: every harmonic still passes through zero together at the glass panes, once
per period of the missing note. Delete four more and only 6f₀, 7f₀ and 8f₀ are left,
yet sin 6θ + sin 7θ + sin 8θ = sin 7θ · (1 + 2 cos θ). The missing note's cos θ is
back, as the red envelope. Your ear follows that repetition, which is how a phone
speaker too small for a bass note still lets you hear the bass.

Listen: the soundtrack is these harmonics as pure tones on a low note. They drop out
with the picture, lowest first, and the pitch you hear stays down at the missing note.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#missingfundamental #harmonics #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
from loguru import logger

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

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "Delete the lowest note.\nYou still hear it."
HOOK_Y = 250
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0
COVER_SECONDS = 4.29  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- Timeline (s) ------------------------------------------------------------------
HARMONICS = 8
REMOVE = (2.3, 5.4, 6.9, 8.4, 9.9)  # harmonics 1..5 start to fade out at these times
FADE = 1.0  # s each fade takes
PAYOFF = (3.4, 3.9)  # "still repeats every 1/f0" fades in
ENVELOPE_IN = (3.6, 4.6)  # the envelope appears (half strength) ...
FINALE = (10.9, 11.7)  # ... and at full strength with the closing identity
FORMULA_IN = (2.9, 3.4)
END_FADE = 0.45  # s: fade to black at the very end

# --- World (x: time in periods of f0, y: amplitude, z: depth) -----------------------
SCROLL = 0.22  # periods per second: the waves slide left like an oscilloscope trace
X_HALF = 1.62  # the ribbons span x in [-X_HALF, X_HALF]
TAPER = 0.32  # periods of soft fade at each end of a ribbon
SAMPLES = 1100
STRAND_A = 0.13  # amplitude of each harmonic
SUM_A = 0.27  # amplitude of the (normalised) sum
Z0, DZ = 0.66, 0.37  # harmonic k sits at depth Z0 + DZ (k - 1); the sum at z = 0
PANE_Y = 0.40  # half-height of the glass panes at every period

# --- Camera: an orbit round TARGET, eased over the whole video -----------------------
TARGET = np.array([0.0, 0.0, 1.45])
RADIUS = 4.3
ELEVATION = (40.0, 31.0)  # degrees above the horizon, start -> end
YAW = (10.0, -8.0)  # degrees round the vertical, start -> end
FOCAL = 1180.0  # px
CENTRE = (540.0, 820.0)  # where TARGET lands on screen

# --- Look --------------------------------------------------------------------------
SS = 2  # supersampling of every stroke
SPECTRUM = [  # harmonic k = 1..8: red .. violet, a prism's order
    "#ff2a3c",
    "#ff7a1c",
    "#ffcf2a",
    "#86ff3c",
    "#22f2c4",
    "#2fb2ff",
    "#5068ff",
    "#a64cff",
]
BG_CENTRE, BG_EDGE = "#0d0a24", "#010103"
PANE_TINT = "#9fc4ff"
WHITE = np.array([1.0, 1.0, 1.0], np.float32)
EXPOSURE = 1.25

# --- Sound -------------------------------------------------------------------------
ROOTS = (33, 34, 36, 38)  # MIDI f0: A1, Bb1, C2, D2 (55-73 Hz, below a phone speaker)


def weights(s):
    """
    Weight of each harmonic k = 1..HARMONICS at time(s) s: 1 while it plays, eased to 0
    over FADE from its REMOVE time; harmonics 6..8 are never removed. Shape (8,) + s.shape.
    """
    s = np.asarray(s, float)
    w = np.ones((HARMONICS,) + s.shape)
    for k, start in enumerate(REMOVE):
        w[k] = 1 - smoothstep((s - start) / FADE)
    return w


def pulses(s):
    """A flash that decays after the payoff and after each removal completes."""
    times = np.array([PAYOFF[0]] + [r + FADE for r in REMOVE[1:]])
    s = np.asarray(s, float)
    dt = s[..., None] - times
    return np.where(dt >= 0, np.exp(-np.maximum(dt, 0) / 0.55), 0).sum(-1)


def camera(s):
    """Camera position and its right, up, forward unit vectors at time s."""
    u = float(smoothstep(s / DURATION))
    elev = np.radians(ELEVATION[0] + (ELEVATION[1] - ELEVATION[0]) * u)
    yaw = np.radians(YAW[0] + (YAW[1] - YAW[0]) * u)
    radius = RADIUS - 0.25 * float(smoothstep((s - 9.0) / 4.0))  # a slow push in
    offset = np.array(
        [np.cos(elev) * np.sin(yaw), np.sin(elev), -np.cos(elev) * np.cos(yaw)]
    )
    position = TARGET + radius * offset
    forward = (TARGET - position) / np.linalg.norm(TARGET - position)
    right = np.cross([0.0, 1.0, 0.0], forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    return position, right, up, forward


def project(cam, x, y, z):
    """World points -> screen x, y (px) and depth along the view axis."""
    position, right, up, forward = cam
    d = np.stack(np.broadcast_arrays(x, y, z), -1) - position
    depth = d @ forward
    sx = CENTRE[0] + FOCAL * (d @ right) / depth
    sy = CENTRE[1] - FOCAL * (d @ up) / depth
    return sx, sy, depth


def fixed(v, origin):
    """Screen px -> cv2 fixed-point ints (2 fractional bits) on the SS-times canvas."""
    return np.round((np.asarray(v) - origin) * SS * 4).astype(np.int32)


def roi_of(xs, ys, pad):
    """Integer box [x0, x1) x [y0, y1) around points, padded, clipped to the frame."""
    x0 = int(max(np.floor(np.min(xs) - pad), 0))
    y0 = int(max(np.floor(np.min(ys) - pad), 0))
    x1 = int(min(np.ceil(np.max(xs) + pad), WIDTH))
    y1 = int(min(np.ceil(np.max(ys) + pad), HEIGHT))
    return x0, y0, x1, y1


def raster(box, draw):
    """
    Anti-aliased coverage in [0, 1] over `box` (1x px): `draw(canvas, ox, oy)` paints
    255s on a uint8 canvas SS times larger, with fixed() coordinates relative to
    (ox, oy); it is box-filtered back down.
    """
    x0, y0, x1, y1 = box
    canvas = np.zeros(((y1 - y0) * SS, (x1 - x0) * SS), np.uint8)
    draw(canvas, x0, y0)
    small = cv2.resize(canvas, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) * (1 / 255)


def over(image, box, mask, colour, alpha):
    """Composite a flat colour through `mask` over `image` (glass: it dims what's behind)."""
    x0, y0, x1, y1 = box
    a = alpha * mask[..., None]
    region = image[y0:y1, x0:x1]
    region *= 1 - a
    region += a * colour


def glow_add(image, box, mask, colour, gain):
    """Add light through `mask`."""
    x0, y0, x1, y1 = box
    image[y0:y1, x0:x1] += (gain * mask)[..., None] * colour


def generate(settings: ImageProcessingSettings = None):
    """
    The missing fundamental, as a one-shot in a 3D glass scene.

    Harmonic k = 1..8 of a note f0 is the ribbon y = w_k(s) A sin(2π k (x + v s)) in the
    plane z = Z0 + DZ (k - 1), x being time in periods of f0 (so the trace slides left
    at v = SCROLL periods/s, like an oscilloscope), coloured red .. violet like a
    prism's spectrum. Every ribbon is equal in amplitude. In front (z = 0) is their sum,
    normalised by Σ w_k: S = Σ w_k sin(2π k φ) / Σ w_k, φ = x + v s, white with a
    chromatic fringe, and its envelope E = |Σ w_k e^{2πikφ}| / Σ w_k (the modulus of
    the analytic signal), drawn as a red glass tube ±E. For equal weights on k = m..8,
    S = sin((m+8)πφ) · sin((9-m)πφ)/sin(πφ) / (9-m): a carrier at the mean harmonic
    times a Dirichlet envelope whose period is always one period of f0; for m = 6 it is
    sin 7θ (1 + 2 cos θ) / 3, with θ = 2πφ, the closing identity on screen.
    Glass panes stand at φ = n, where every sine is zero at once; glowing dots mark
    each ribbon's crossing.

    Time (s): all eight play; w_1 fades over REMOVE[0] .. + FADE and leaves a dashed red
    ghost; then w_2 .. w_5 fade at REMOVE[1:], each completion (and the payoff text)
    flashing the panes (`pulses`). The envelope fades in at half strength at
    ENVELOPE_IN and fully at FINALE, with the identity replacing the formula at the
    top. The camera orbits TARGET (elevation and yaw eased over the whole video, a
    slow push in from 9 s); the last END_FADE s fade to black. The opening hook is
    drawn by render_frames.

    Rendering: each ribbon is projected per frame (pinhole camera), rasterised as 2x
    supersampled uint8 coverage masks in its bounding box (cv2 fillPoly / polylines,
    INTER_AREA down), composited back to front: a translucent glass curtain from the
    baseline to the curve ("over"), a halo and a white-hot core (added). Strokes also
    go to an emission buffer that gets a three-scale Gaussian bloom; the result is
    tone-mapped with 1 - exp(-EXPOSURE x). Text: Computer Modern masks (latex_mask)
    built once. All a pure function of the frame index on the render_frames thread
    pool. Nothing is random: --seed does not change the picture.

    Sound (`soundtrack`, Harmonic series): the same eight partials k f0 as pure tones
    with the picture's weights w_k(s), f0 a low A1..D2 picked by settings.audio_rng.
    The posted soundtrack is `--seed 0` with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)

    hues = np.array([hex_to_bgr(c) for c in SPECTRUM], np.float32) / 255
    pane_tint = np.array(hex_to_bgr(PANE_TINT), np.float32) / 255
    xs = np.linspace(-X_HALF, X_HALF, SAMPLES)
    taper = smoothstep((X_HALF - np.abs(xs)) / TAPER)
    depths = Z0 + DZ * np.arange(HARMONICS)

    # Background: a deep indigo glow fading to black, linear light.
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    r = np.hypot((cols - CENTRE[0]) / (0.9 * WIDTH), (rows - 900) / (0.62 * HEIGHT))
    t = smoothstep(np.clip(r, 0, 1))[..., None]
    centre, edge = (
        np.array(hex_to_bgr(c), np.float32) / 255 for c in (BG_CENTRE, BG_EDGE)
    )
    background = (centre * (1 - t) + edge * t).astype(np.float32)

    # Text, typeset once.
    labels = [latex_mask(r"$f_0$" if k == 1 else rf"${k}f_0$", 44) for k in range(1, 9)]
    formulas = [
        latex_mask(rf"$\sum_{{k={m}}}^{{8}}\ \sin(2\pi k f_0 t)$", 60)
        for m in range(1, 7)
    ]
    identity_left = latex_mask(
        r"$\sin 6\theta + \sin 7\theta + \sin 8\theta = \sin 7\theta\,$", 52
    )
    identity = latex_mask(
        r"$\sin 6\theta + \sin 7\theta + \sin 8\theta = \sin 7\theta\,(1 + 2\cos\theta)$",
        52,
    )
    split = identity_left.shape[1] - 2  # columns right of this are the envelope term
    period_label = latex_mask(r"$1/f_0$", 46)
    theta_line = latex_mask(r"$\theta = 2\pi f_0 t$", 40)
    status = {
        "start": latex_mask(r"$\mathrm{eight\ harmonics\ of\ one\ note}\ f_0$", 46),
        "payoff": latex_mask(
            r"$\mathrm{no}\ f_0\mathrm{{,}\ yet\ it\ still\ repeats\ every}\ 1/f_0$", 46
        ),
        "end": latex_mask(r"$\mathrm{the\ missing\ note\ is\ the\ envelope}$", 50),
    }
    red = hues[0]
    text_white = np.array([1.0, 0.97, 0.95], np.float32)
    identity_colour = np.where(
        (np.arange(identity.shape[1]) > split)[:, None], red * 1.1 + 0.15, text_white
    ).astype(np.float32)

    def blit_tinted(image, mask, colours, x, y, alpha):
        """Like blit_mask, with one colour per column (top-left x, y)."""
        h, w = mask.shape
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, WIDTH), min(y + h, HEIGHT)
        a = alpha * mask[y0 - y : y1 - y, x0 - x : x1 - x, None]
        region = image[y0:y1, x0:x1]
        region *= 1 - a
        region += a * colours[None, x0 - x : x1 - x]

    def text(base, emit, mask, x, y, colour, alpha, anchor="centre", glow=0.35):
        blit_mask(base, mask, x, y, colour, alpha, anchor)
        blit_mask(emit, mask, x, y, colour, glow * alpha, anchor)

    def ribbon(
        base, emit, cam, ys, z, colour, weight, fill=0.10, core=1.0, dashed=False
    ):
        """One wave ribbon at depth z: glass curtain, halo, core. Returns nothing."""
        sx, sy, depth = project(cam, xs, ys, z)
        bx, by, _ = project(cam, xs, 0.0 * xs, z)
        scale = RADIUS / float(np.mean(depth))
        halo_w = max(1, int(round(7 * scale * SS)))
        core_w = max(1, int(round(2.0 * scale * SS)))
        box = roi_of(np.r_[sx, bx], np.r_[sy, by], 8 * scale + 4)
        if box[0] >= box[2] or box[1] >= box[3]:
            return
        order = np.argsort(sx)
        columns = np.arange(box[0], box[2]) + 0.5
        fade = np.interp(columns, sx[order], taper[order], 0, 0).astype(np.float32)
        curve = np.stack([sx, sy], 1)
        if dashed:
            chunks = [curve[i : i + 9] for i in range(0, SAMPLES - 9, 18)]
        else:
            chunks = [curve]

        def poly(points, ox, oy):
            return np.stack([fixed(points[:, 0], ox), fixed(points[:, 1], oy)], 1)

        if fill > 0:
            outline = np.r_[curve, np.stack([bx, by], 1)[::-1]]
            m = raster(box, lambda c, ox, oy: cv2.fillPoly(
                c, [poly(outline, ox, oy)], 255, cv2.LINE_AA, 2))  # fmt: skip
            over(base, box, m * fade, colour, fill * weight)
        m = raster(box, lambda c, ox, oy: cv2.polylines(
            c, [poly(p, ox, oy) for p in chunks], False, 255, halo_w, cv2.LINE_AA, 2))  # fmt: skip
        m *= fade
        glow_add(base, box, m, colour, 0.22 * weight)
        glow_add(emit, box, m, colour, 0.25 * weight)
        m = raster(box, lambda c, ox, oy: cv2.polylines(
            c, [poly(p, ox, oy) for p in chunks], False, 255, core_w, cv2.LINE_AA, 2))  # fmt: skip
        m *= fade
        hot = colour * 0.55 + 0.45 * WHITE
        glow_add(base, box, m, hot, core * weight)
        glow_add(emit, box, m, colour, 0.8 * core * weight)

    def dot(base, emit, cam, x, y, z, colour, gain, radius=3.2):
        sx, sy, depth = project(cam, x, y, z)
        rad = radius * RADIUS / float(depth)
        box = roi_of([sx], [sy], rad + 3)
        if box[0] >= box[2] or box[1] >= box[3]:
            return
        m = raster(box, lambda c, ox, oy: cv2.circle(
            c, (int(fixed(sx, ox)), int(fixed(sy, oy))), int(rad * SS * 4), 255, -1,
            cv2.LINE_AA, 2))  # fmt: skip
        glow_add(base, box, m, colour * 0.5 + 0.5 * WHITE, gain)
        glow_add(emit, box, m, colour, 1.2 * gain)

    def line3d(base, emit, cam, a, b, colour, gain, width=1.2):
        sx, sy, depth = project(cam, *np.array([a, b]).T)
        w = max(1, int(round(width * RADIUS / float(np.mean(depth)) * SS)))
        box = roi_of(sx, sy, 6)
        if box[0] >= box[2] or box[1] >= box[3]:
            return
        m = raster(box, lambda c, ox, oy: cv2.line(
            c, (int(fixed(sx[0], ox)), int(fixed(sy[0], oy))),
            (int(fixed(sx[1], ox)), int(fixed(sy[1], oy))), 255, w, cv2.LINE_AA, 2))  # fmt: skip
        glow_add(base, box, m, colour, gain)
        glow_add(emit, box, m, colour, 0.7 * gain)

    def pane(base, emit, cam, x, alpha, flash):
        """A glass pane at x spanning every ribbon: tinted fill, lit edges, zero line."""
        z_front, z_back = -0.14, depths[-1] + 0.16
        corners = [
            (x, -PANE_Y, z_front),
            (x, PANE_Y, z_front),
            (x, PANE_Y, z_back),
            (x, -PANE_Y, z_back),
        ]
        sx, sy, _ = project(cam, *np.array(corners).T)
        box = roi_of(sx, sy, 3)
        if box[0] >= box[2] or box[1] >= box[3]:
            return
        quad = np.stack([sx, sy], 1)
        m = raster(box, lambda c, ox, oy: cv2.fillConvexPoly(
            c, np.stack([fixed(quad[:, 0], ox), fixed(quad[:, 1], oy)], 1), 255,
            cv2.LINE_AA, 2))  # fmt: skip
        over(base, box, m, pane_tint, (0.05 + 0.05 * flash) * alpha)
        # A soft reflection streak across the upper front of the glass.
        streak = [
            (x, 0.12 * PANE_Y, z_front),
            (x, PANE_Y, z_front),
            (x, PANE_Y, z_front + 1.1),
            (x, 0.55 * PANE_Y, z_front + 1.1),
        ]
        qx, qy, _ = project(cam, *np.array(streak).T)
        box2 = roi_of(qx, qy, 3)
        if box2[0] < box2[2] and box2[1] < box2[3]:
            m2 = raster(box2, lambda c, ox, oy: cv2.fillConvexPoly(
                c, np.stack([fixed(qx, ox), fixed(qy, oy)], 1), 255, cv2.LINE_AA, 2))  # fmt: skip
            m2 = cv2.GaussianBlur(m2, (0, 0), 2.5)
            glow_add(base, box2, m2, pane_tint, (0.035 + 0.04 * flash) * alpha)
        edge_gain = (0.10 + 0.25 * flash) * alpha
        for i in range(4):
            gain = edge_gain * (1.8 if i == 0 else 1.0)
            line3d(base, emit, cam, corners[i], corners[(i + 1) % 4], pane_tint, gain)
        line3d(
            base, emit, cam, (x, 0, z_front), (x, 0, z_back), pane_tint,
            (0.18 + 0.5 * flash) * alpha, 1.0,
        )  # fmt: skip

    logger.info(
        f"Harmonics 1..5 fade at {REMOVE} s; payoff {PAYOFF[0]} s; finale {FINALE[0]} s"
    )

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)  # one-shot: both ends included
        cam = camera(s)
        w = weights(s)
        flash = float(min(pulses(s), 1.2))
        phase = xs + SCROLL * s
        base = background.copy()
        emit = np.zeros_like(base)

        # Glass panes at every period of f0, behind the ribbons' light.
        first = int(np.ceil(-X_HALF + SCROLL * s))
        last = int(np.floor(X_HALF + SCROLL * s))
        pane_x = [n - SCROLL * s for n in range(first, last + 1)]
        for x in pane_x:
            alpha = float(smoothstep((X_HALF - abs(x)) / TAPER))
            pane(base, emit, cam, x, alpha, flash)

        # Harmonics, back to front; the deleted fundamental leaves a dashed ghost.
        for k in range(HARMONICS, 0, -1):
            wk = float(w[k - 1])
            z = depths[k - 1]
            if k == 1 and wk < 1:
                ghost = (1 - wk) * (
                    0.55 + 0.45 * float(smoothstep((s - FINALE[0]) / 0.8))
                )
                ribbon(base, emit, cam, STRAND_A * np.sin(2 * np.pi * phase), z,
                       hues[0], 0.6 * ghost, fill=0.0, core=0.7, dashed=True)  # fmt: skip
            if wk > 0.003:
                ys = STRAND_A * wk * np.sin(2 * np.pi * k * phase)
                ribbon(base, emit, cam, ys, z, hues[k - 1], wk)
            for x in pane_x:  # where this harmonic crosses zero on a pane
                alpha = float(smoothstep((X_HALF - abs(x)) / TAPER))
                live = wk if k > 1 else max(wk, 0.5 * (1 - wk))
                dot(
                    base,
                    emit,
                    cam,
                    x,
                    0.0,
                    z,
                    hues[k - 1],
                    (0.35 + 0.6 * flash) * alpha * live,
                )

        # The sum and its envelope, in front.
        wsum = float(w.sum())
        k_all = np.arange(1, HARMONICS + 1)[:, None]
        terms = w[:, None] * np.exp(2j * np.pi * k_all * phase[None])
        analytic = terms.sum(0) / wsum
        total, envelope = analytic.imag, np.abs(analytic)
        env = 0.45 * float(
            smoothstep((s - ENVELOPE_IN[0]) / (ENVELOPE_IN[1] - ENVELOPE_IN[0]))
        )
        env += 0.55 * float(smoothstep((s - FINALE[0]) / (FINALE[1] - FINALE[0])))
        if env > 0:
            for sign in (1, -1):
                ribbon(base, emit, cam, sign * SUM_A * envelope, 0.0, red, env,
                       fill=0.07, core=0.55)  # fmt: skip
        sx, sy, depth = project(cam, xs, SUM_A * total, 0.0)
        bx, by, _ = project(cam, xs, 0.0 * xs, 0.0)
        ribbon(
            base, emit, cam, SUM_A * total, 0.0, WHITE * 0.9, 1.0, fill=0.05, core=0.0
        )
        # The white-hot core with a prism fringe: red above, blue below.
        scale = RADIUS / float(np.mean(depth))
        box = roi_of(sx, sy, 10)
        order = np.argsort(sx)
        columns = np.arange(box[0], box[2]) + 0.5
        fade = np.interp(columns, sx[order], taper[order], 0, 0).astype(np.float32)
        pts = lambda ox, oy: np.stack([fixed(sx, ox), fixed(sy, oy)], 1)  # noqa: E731
        width = max(1, int(round(3.0 * scale * SS)))
        m = raster(box, lambda c, ox, oy: cv2.polylines(
            c, [pts(ox, oy)], False, 255, width, cv2.LINE_AA, 2)) * fade  # fmt: skip
        shift = max(1, int(round(2.0 * scale)))
        fringe = np.stack([np.roll(m, shift, 0), m, np.roll(m, -shift, 0)], -1)  # B G R
        x0, y0, x1, y1 = box
        base[y0:y1, x0:x1] += 1.15 * fringe
        emit[y0:y1, x0:x1] += 0.9 * fringe
        for x in pane_x:
            alpha = float(smoothstep((X_HALF - abs(x)) / TAPER))
            dot(base, emit, cam, x, 0.0, 0.0, WHITE, (0.5 + 0.7 * flash) * alpha, 4.0)

        # The period, measured between two panes under the sum.
        a_bracket = float(smoothstep((s - PAYOFF[0]) / (PAYOFF[1] - PAYOFF[0])))
        for x in pane_x:
            mid = x + 0.5
            alpha = a_bracket * float(smoothstep((0.8 - abs(mid)) / 0.35))
            if alpha <= 0.01:
                continue
            y_b = -SUM_A * 1.2
            colour = text_white * (0.55 + 0.35 * flash)
            line3d(base, emit, cam, (x, y_b, 0), (x + 1, y_b, 0), colour, 0.8 * alpha)
            for end in (x, x + 1):
                line3d(base, emit, cam, (end, y_b - 0.03, 0), (end, y_b + 0.03, 0),
                       colour, 0.8 * alpha)  # fmt: skip
            lx, ly, _ = project(cam, mid, y_b, 0.0)
            text(base, emit, period_label, int(lx), int(ly) + 12, text_white, alpha)

        # Labels: k f0 at the left end of each ribbon, scaled by depth.
        for k in range(1, HARMONICS + 1):
            wk = float(w[k - 1])
            alpha = 0.25 + 0.75 * wk if k > 1 else 0.55 + 0.45 * wk
            lx, ly, ld = project(cam, -X_HALF - 0.04, 0.0, depths[k - 1])
            size = float(np.clip(RADIUS / ld * 0.95, 0.55, 1.2))
            mask = labels[k - 1]
            mask = cv2.resize(
                mask, None, fx=size, fy=size, interpolation=cv2.INTER_AREA
            )
            colour = hues[k - 1] * 0.6 + 0.4 * WHITE
            x = int(lx) - mask.shape[1] - 12
            y = int(ly) - mask.shape[0] // 2
            text(base, emit, mask, max(x, 14), y, colour, alpha, "left", 0.5)

        # The formula at the top, then the identity.
        if s >= FORMULA_IN[0]:
            a_in = float(
                smoothstep((s - FORMULA_IN[0]) / (FORMULA_IN[1] - FORMULA_IN[0]))
            )
            a_out = float(smoothstep((s - FINALE[0] + 0.5) / 0.45))
            a_fin = float(smoothstep((s - FINALE[0]) / (FINALE[1] - FINALE[0])))
            gone = [float(1 - w[k]) for k in range(5)]  # how far harmonic k+1 has faded
            stage = sum(gone)  # 0..5: continuous index into formulas
            i = int(min(np.floor(stage), 4))
            frac = stage - i
            for j, a in ((i, 1 - frac), (i + 1, frac)):
                if a > 0.01:
                    text(base, emit, formulas[j], WIDTH // 2, 300, text_white,
                         a * a_in * (1 - a_out))  # fmt: skip
            if a_fin > 0:
                x = WIDTH // 2 - identity.shape[1] // 2
                blit_tinted(base, identity, identity_colour, x, 290, a_fin)
                blit_tinted(emit, identity, identity_colour, x, 290, 0.45 * a_fin)
                text(base, emit, theta_line, WIDTH // 2, 290 + identity.shape[0] + 26,
                     text_white * 0.8, a_fin)  # fmt: skip

        # Status line under the sum.
        a_start = float(
            smoothstep((s - 0.3) / 0.5) * (1 - smoothstep((s - REMOVE[0]) / 0.5))
        )
        a_pay = float(smoothstep((s - PAYOFF[0]) / (PAYOFF[1] - PAYOFF[0])))
        a_pay *= 1 - float(smoothstep((s - FINALE[0] + 0.3) / 0.5))
        a_end = float(smoothstep((s - FINALE[0] - 0.3) / 0.6))
        for key, a, colour in (
            ("start", a_start, text_white),
            ("payoff", a_pay, text_white),
            ("end", a_end, red * 0.9 + 0.25),
        ):
            if a > 0:
                text(base, emit, status[key], WIDTH // 2, 1430, colour, a)

        light = emit
        bloom = 0.55 * cv2.GaussianBlur(light, (0, 0), 3.0)
        small = cv2.resize(
            light, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA
        )
        bloom += 0.6 * cv2.resize(
            cv2.GaussianBlur(small, (0, 0), 5.0),
            (WIDTH, HEIGHT),
            interpolation=cv2.INTER_LINEAR,
        )
        tiny = cv2.resize(
            small, (WIDTH // 16, HEIGHT // 16), interpolation=cv2.INTER_AREA
        )
        bloom += 0.45 * cv2.resize(
            cv2.GaussianBlur(tiny, (0, 0), 3.0),
            (WIDTH, HEIGHT),
            interpolation=cv2.INTER_LINEAR,
        )
        image = base + bloom
        image = 1 - np.exp(-EXPOSURE * image)
        image *= 1 - float(smoothstep((s - (DURATION - END_FADE)) / END_FADE))
        return 255 * image

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    track = soundtrack(settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soft_tone(freq, length, attack=0.3, ring=2.5, sr=audio.SAMPLE_RATE):
    """A pure tone that swells in over `attack` s and dies away (no strike). Mono."""
    t = np.arange(int(length * sr)) / sr
    shape = (1 - np.exp(-t / attack)) * np.exp(-t / ring)
    shape *= np.clip((length - t) / 0.5, 0, 1)  # no cut at the end
    return shape * (np.sin(2 * np.pi * freq * t) + 0.12 * np.sin(4 * np.pi * freq * t))


def soundtrack(rng):
    """
    Harmonic series, from the picture's own weights. One-shot: circular=False, loop=False.

    - The stack: the eight partials k f0 as pure in-phase sines, Σ w_k(s) sin(2π k f0 s),
      the very sum the picture draws, equal in amplitude; f0 is a low A1..D2. As w_1 ..
      w_5 fade, the partials leave lowest first, and the residue pitch stays at f0.
      Panned a little apart by k; a gentle swell at each pane flash (`pulses`).
    - The bed: a soft, dark `pad` on each harmonic still playing (held until it fades),
      and a quiet "u" choir on 6 f0 and 8 f0, which never leave.
    - Accents (sparse, no strikes): when harmonic k has gone, a soft swelling tone on
      2 (k + 1) f0, the octave of the new lowest partial; at the finale a slow pad
      chord on 12, 14, 16 f0 (the octave of what is left) rings out.
    Delay and a long reverb; master(loop=False).
    """
    f0 = float(audio.midi_to_hz(int(rng.choice(ROOTS))))
    sr = audio.SAMPLE_RATE
    track = audio.silence(DURATION)
    n = len(track)
    s = np.arange(n) / sr
    w = weights(s)
    swell = 1 + 0.22 * np.minimum(pulses(s), 1.2)
    comp = (HARMONICS / w.sum(0)) ** 0.3  # keep the stack's loudness roughly even
    ends = smoothstep(s / 0.08) * (1 - smoothstep((s - 13.7) / 1.2))
    for k in range(1, HARMONICS + 1):
        partial = w[k - 1] * np.sin(2 * np.pi * k * f0 * s) * comp * swell * ends
        position = 0.0 if k == 1 else 0.35 * np.sin(1.9 * k)
        track += 0.11 * audio.pan(partial, position)

    for k in range(1, HARMONICS + 1):
        # A removed harmonic's pad releases over the same FADE as its picture.
        held, release = (REMOVE[k - 1], FADE) if k <= len(REMOVE) else (12.4, 1.4)
        bed = audio.pad(
            k * f0, held, 0.16, attack=1.0, release=release, brightness=0.08, detune=5.0
        )
        audio.add(track, bed, 0.0, circular=False)
    for k in (6, 8):
        voice = audio.choir(
            k * f0, DURATION - 3.0, 0.07, attack=2.5, release=2.0, vowel="u"
        )
        audio.add(track, voice, 0.8, circular=False)

    for i, start in enumerate(REMOVE):
        k = i + 1  # harmonic k has just gone; the lowest left is k + 1
        when = start + FADE
        note = soft_tone(2 * (k + 1) * f0, 4.0, attack=0.35, ring=2.0)
        audio.add(track, audio.pan(0.07 * note, 0.4 * (-1) ** k), when, circular=False)
    for j, k in enumerate((12, 14, 16)):
        chord = audio.pad(k * f0, DURATION - FINALE[0] - 1.8, 0.1, attack=1.4, release=1.5,
                          brightness=0.1)  # fmt: skip
        audio.add(track, chord, FINALE[0] + 0.15 * j, circular=False)

    track = audio.lowpass(track, 3800.0, circular=False)
    # The room: the effects send is high-passed above f0, so once the fundamental is
    # deleted no echo or reverb tail of it lingers. Only the dry stack ever plays f0.
    send = audio.highpass(track, 1.5 * f0, order=4, circular=False)
    echoes = audio.delay(send, 0.42, feedback=0.35, wet=1.0, circular=False) - send
    room = audio.reverb(
        send + 0.5 * echoes, rng, rt60=4.5, wet=1.0, tone=3200.0, circular=False
    )
    track = 0.8 * track + 0.12 * echoes + 0.5 * room
    logger.info(f"Soundtrack: f0 {f0:.2f} Hz, partials up to {HARMONICS * f0:.0f} Hz")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
