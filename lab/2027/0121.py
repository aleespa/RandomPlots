"""
The Fastest Way Down Isn't a Straight Line

Four beads race without friction to a finish one metre lower. The winner is the
cycloid, and the straight line, the shortest path, comes last. A cycloid is the curve
traced by a point on a rolling wheel: it drops steeply to build speed, then coasts in.
Johann Bernoulli set this "brachistochrone" puzzle in 1696; Newton, Leibniz and Jakob
Bernoulli all solved it. Galileo had guessed a circle.

The same curve hides a second surprise, published by Huygens in 1673: on a cycloid a
bead reaches the bottom in the same time from any height, π√(r/g), here 0.709 s. Let
five go at once and they always arrive together.

Listen: a soft choir and a dark pad under a handpan. Each finish rings a note; in the
cycloid bowl the five beads land on one chord, and the harmony comes home on their
last meeting.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#brachistochrone #calculusofvariations #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
from loguru import logger
from scipy.spatial import cKDTree

from common import audio
from common.image_processing import ImageProcessingSettings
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
HOOK = "Which bead reaches the bottom first?"
HOOK_Y = 262
HOOK_COLOUR = "#f6eee0"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 4.29  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)
WORKERS = 6  # modest: other renders share the machine

# --- Physics (SI units) -----------------------------------------------------------
G = 9.81  # m/s^2
R_M = 0.5  # m: the rolling circle of the cycloid; the drop is 2r = 1 m
DEEP = 0.7  # the "deeper dip": y = 2r (u + DEEP sin(pi u)), x = pi r u
SLOW = 5.5  # race slow motion: screen seconds per real second
RACE_LEAD = 0.33  # screen s: the race started this long before frame 0
SLOW2 = 2.5  # tautochrone slow motion
RELEASE = 4.8  # screen s: the five beads on the cycloid bowl are let go
BOWL_S0 = (-1.0, 0.8, -0.55, 0.32, -0.18)  # start, as a fraction of 4r of arc length

# --- Layout (px) ------------------------------------------------------------------
RACE_SCALE = 530.0  # px per metre: r = 265 px, drop 530 px, width 833 px
AX, AY = 112.0, 452.0  # the start A; the finish B is (AX + pi r, AY + 2r)
BOWL_SCALE = 280.0  # px per metre: r = 140 px
BOWL_X, BOWL_Y = WIDTH / 2, 1478.0  # bottom of the cycloid bowl
TUBE_W = 9.0  # px, half-width of a race track's glass tube
BOWL_W = 8.0
BEAD_R = 16.0
BOWL_BEAD_R = 13.5

# --- Look: dark glass -------------------------------------------------------------
# RGB, linear light, tone-mapped with 1 - exp(-x).
TRACKS = (  # drawn back to front; the order of the results is by time
    ("line", r"\mathrm{straight\ line}", (0.50, 0.66, 1.00)),
    ("deep", r"\mathrm{deeper\ dip}", (0.95, 0.34, 0.86)),
    ("circle", r"\mathrm{circle}", (0.22, 0.95, 0.82)),
    ("cycloid", r"\mathrm{cycloid}", (1.00, 0.70, 0.22)),
)
BOWL_TINT = (1.00, 0.70, 0.22)
BOWL_BEADS = (
    (1.00, 0.74, 0.30),
    (1.00, 0.38, 0.48),
    (0.30, 0.82, 1.00),
    (0.55, 1.00, 0.50),
    (0.72, 0.50, 1.00),
)
LIGHT = np.array([-0.55, -0.83])  # light from the upper left (screen y down)
EXPOSURE = 1.0
TRAIL_DECAY = 0.055  # real s: how fast a lit stretch of tube fades behind a bead
SHADOW = 0.85  # how dark the halo behind text gets
TEXT = (246, 238, 224)  # RGB display colour of plain text
FADE_OUT = 0.4  # s to black at the very end
# The bowl waits dimmed during the race; then the race dims.
BOWL_DIM, RACE_DIM = 0.42, 0.78
Y0, Y1 = 360, 1560  # rows that ever change (the race, the bowl and their glow)

# --- Timing (screen s) ------------------------------------------------------------
WHEEL = (8.4, 12.3)  # the wheel rolls from A to B, its rim point tracing the cycloid
TITLE_IN = 3.75  # "The fastest is the cycloid" + its equation
BOWL_TEXT_IN = 4.5  # "On a cycloid, from any height,"

# --- Sound ------------------------------------------------------------------------
KEY = 62  # D4
# Pad chords (MIDI, low voicing), changing at release and at every meeting: D Bm G A D
BED = (
    (50, 57, 62, 66),
    (47, 54, 59, 62),
    (43, 50, 55, 59),
    (45, 52, 57, 61),
    (50, 57, 62, 66),
)
# Handpan chords struck when the five beads meet (the bed's new chord: G, A, D), one
# note per bead, the highest release on the highest note
MEET_CHORDS = ((71, 67, 62, 59, 55), (73, 69, 64, 61, 57), (74, 69, 66, 62, 57))
FINISH_NOTES = (74, 69, 66, 62)  # handpan, in order of arrival: D5 A4 F#4 D4


# ----------------------------------------------------------------------------------
# The tracks: parametric curves in metres from A, y downwards
# ----------------------------------------------------------------------------------
def track_xy(name, p):
    """Point at parameter p in [0, 1] on a track, in metres from A (y down)."""
    r = R_M
    if name == "line":
        return np.pi * r * p, 2 * r * p
    if name == "cycloid":
        th = np.pi * p
        return r * (th - np.sin(th)), 2 * r * np.sin(th / 2) ** 2  # = r(1 - cos)
    if name == "circle":
        # The circle through A and B with a vertical tangent at A: centre (c, 0).
        X, H = np.pi * r, 2 * r
        c = (X**2 + H**2) / (2 * X)
        phi_b = np.arctan2(-H, X - c) % (2 * np.pi)  # about 295 degrees
        phi = np.pi + (phi_b - np.pi) * p
        return c + c * np.cos(phi), -c * np.sin(phi)
    if name == "deep":
        return np.pi * r * p, 2 * r * (p + DEEP * np.sin(np.pi * p))
    raise ValueError(name)


def descent(name, n=400_000):
    """
    Arc length s(p) and the time t(p) a bead starting at rest takes to get there,
    t = integral ds / sqrt(2 g y). Samples are clustered at the start (p = q^2) where
    the speed is zero; the midpoint rule never evaluates 1/sqrt(0).
    """
    q = np.linspace(0, 1, n)
    p = q**2
    x, y = track_xy(name, p)
    xm, ym = track_xy(name, ((q[1:] + q[:-1]) / 2) ** 2)
    ds = np.hypot(np.diff(x), np.diff(y))
    dt = ds / np.sqrt(2 * G * ym)
    s = np.concatenate([[0], np.cumsum(ds)])
    t = np.concatenate([[0], np.cumsum(dt)])
    return x, y, s, t


def bowl_s(s0, tau):
    """Tautochrone: arc length from the bottom, s = s0 cos(w tau), w = sqrt(g / 4r)."""
    return s0 * np.cos(np.sqrt(G / (4 * R_M)) * np.maximum(tau, 0.0))


def bowl_xy(s):
    """Point on the cycloid bowl at arc length s from the bottom: metres, y up."""
    th = 2 * np.arcsin(np.clip(s / (4 * R_M), -1, 1))
    return R_M * (th + np.sin(th)), R_M * (1 - np.cos(th))


# ----------------------------------------------------------------------------------
# Glass tubes: per-pixel data from the nearest point of a densely sampled curve
# ----------------------------------------------------------------------------------
def tube_pixels(px, py, w, margin=3.0):
    """
    Pixels within w + margin of the polyline (px, py): their flat indices, distance d
    to the curve, signed offset towards the light, and the index of the nearest sample.
    """
    mask = np.zeros((HEIGHT, WIDTH), np.uint8)
    pts = np.stack([px, py], 1)
    cv2.polylines(
        mask, [np.round(pts).astype(np.int32)], False, 255, int(2 * (w + margin + 2))
    )
    ys, xs = np.nonzero(mask)
    tree = cKDTree(pts)
    d, idx = tree.query(np.stack([xs, ys], 1).astype(np.float64))
    keep = d < w + margin
    xs, ys, d, idx = xs[keep], ys[keep], d[keep], idx[keep]
    tangent = np.gradient(pts, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-12
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], 1)
    flip = (normal @ LIGHT) < 0
    normal[flip] *= -1  # the side facing the light
    offset = np.stack([xs - pts[idx, 0], ys - pts[idx, 1]], 1)
    signed = np.sum(offset * normal[idx], 1)
    return ys * WIDTH + xs, d, signed, idx


def glass_tube(layer, alpha_acc, flat, d, signed, w, tint):
    """Paint a glass tube into an additive emission layer and an opacity buffer."""
    tint = np.asarray(tint, np.float32)
    cover = np.clip(w - d + 0.5, 0, 1)
    u = np.clip(d / w, 0, 1)
    emission = (
        tint[None] * (0.05 + 0.16 * u**2)[:, None]  # the body: darker in the middle
        + tint[None] * (1.15 * np.exp(-(((d - (w - 1.3)) / 1.15) ** 2)))[:, None]  # rim
        + tint[None] * (0.45 * np.exp(-(((signed + 0.5 * w) / 1.7) ** 2)))[:, None]
        + 1.7 * np.exp(-(((signed - 0.42 * w) / 0.95) ** 2))[:, None]  # specular
    ) * cover[:, None]
    flat_layer = layer.reshape(-1, 3)
    flat_layer[flat] = flat_layer[flat] * (1 - 0.7 * cover[:, None]) + emission
    alpha = alpha_acc.reshape(-1)
    alpha[flat] = np.maximum(alpha[flat], cover)


def background():
    """Linear RGB backdrop: a deep blue-black gradient, two soft pools of light."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    v = yy / HEIGHT
    bg = np.stack(
        [0.006 + 0.006 * v, 0.008 + 0.006 * v, 0.020 + 0.010 * (1 - v)], -1
    ).astype(np.float32)
    for cx, cy, rad, col in (
        (520, 760, 520, (0.020, 0.026, 0.050)),
        (540, 1380, 420, (0.030, 0.022, 0.012)),
    ):
        g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad**2))
        bg += g[..., None] * np.array(col, np.float32)
    r = np.hypot((xx - WIDTH / 2) / WIDTH, (yy - HEIGHT / 2) / HEIGHT)
    bg *= (1 - 0.55 * np.clip(r - 0.25, 0, 1))[..., None]
    return bg


def bloom(layer, strength=(0.35, 0.22)):
    """Two-scale glow computed at quarter resolution (sigma 10 and 36 px)."""
    h, w = layer.shape[:2]
    small = cv2.resize(layer, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    a = cv2.GaussianBlur(small, (0, 0), 2.5)
    b = cv2.GaussianBlur(small, (0, 0), 9.0)
    glow = strength[0] * a + strength[1] * b
    return cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)


# ----------------------------------------------------------------------------------
# Beads: glass spheres drawn analytically on a small patch
# ----------------------------------------------------------------------------------
def bead(image, glow, x, y, radius, tint, gain=1.0):
    """Composite a glass bead centred at (x, y) px into `image`; its halo into `glow`."""
    tint = np.asarray(tint, np.float32)
    half = int(radius * 3.2) + 2
    x0, y0 = int(np.floor(x)) - half, int(np.floor(y)) - half
    x1, y1 = x0 + 2 * half + 1, y0 + 2 * half + 1
    cx0, cy0 = max(x0, 0), max(y0, 0)
    cx1, cy1 = min(x1, image.shape[1]), min(y1, image.shape[0])
    if cx0 >= cx1 or cy0 >= cy1:
        return
    yy, xx = np.mgrid[cy0:cy1, cx0:cx1].astype(np.float32)
    dx, dy = (xx - x) / radius, (yy - y) / radius
    dist = np.sqrt(dx * dx + dy * dy)
    cover = np.clip((1 - dist) * radius + 0.5, 0, 1)
    rim = np.exp(-(((1 - dist) / 0.13) ** 2))
    spec = np.exp(-(((dx + 0.36) ** 2 + (dy + 0.40) ** 2) / (2 * 0.16**2)))
    caustic = np.exp(-(((dx - 0.30) ** 2 + (dy - 0.34) ** 2) / (2 * 0.26**2)))
    body = 0.10 + 0.25 * dist**2
    emission = (
        tint * (body + 1.6 * rim + 0.9 * caustic)[..., None] + 3.2 * spec[..., None]
    ) * (gain * cover)[..., None]
    region = image[cy0:cy1, cx0:cx1]
    region *= 1 - 0.85 * cover[..., None]
    region += emission
    halo = np.exp(-(dist**2) / (2 * 1.1**2))
    glow[cy0:cy1, cx0:cx1] += (0.3 * gain) * halo[..., None] * tint


def ring(image, x, y, radius, width, colour, gain):
    """An additive glowing ring (a finish flash)."""
    if gain <= 0.002:
        return
    half = int(radius + 4 * width) + 2
    x0, y0 = max(int(x) - half, 0), max(int(y) - half, 0)
    x1, y1 = min(int(x) + half + 1, image.shape[1]), min(
        int(y) + half + 1, image.shape[0]
    )
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = np.hypot(xx - x, yy - y)
    band = np.exp(-(((d - radius) / width) ** 2))
    image[y0:y1, x0:x1] += gain * band[..., None] * np.asarray(colour, np.float32)


# ----------------------------------------------------------------------------------
# Text
# ----------------------------------------------------------------------------------
class Label:
    """A LaTeX mask with its soft dark halo, composited onto display-space frames."""

    def __init__(self, tex, size):
        self.mask = latex_mask(tex, size)
        pad = 18
        halo = cv2.GaussianBlur(np.pad(self.mask, pad), (0, 0), 9)
        self.halo = np.clip(halo * 2.4, 0, 1)
        self.pad = pad

    @property
    def width(self):
        return self.mask.shape[1]

    @property
    def height(self):
        return self.mask.shape[0]

    def draw(self, image, x, y, colour, alpha, anchor="left"):
        if alpha <= 0.002:
            return
        xx = x - self.width // 2 if anchor == "centre" else x
        xx = xx - self.width if anchor == "right" else xx
        shade = self.halo * (SHADOW * alpha)
        h, w = shade.shape
        x0, y0 = xx - self.pad, y - self.pad
        sx0, sy0 = max(x0, 0), max(y0, 0)
        sx1, sy1 = min(x0 + w, WIDTH), min(y0 + h, HEIGHT)
        if sx0 < sx1 and sy0 < sy1:
            image[sy0:sy1, sx0:sx1] *= (
                1 - shade[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0, None]
            )
        blit_mask(image, self.mask, xx, y, colour, alpha)


class Counter:
    """A running clock t = 0.000 s from per-glyph masks, bottom-aligned on the baseline."""

    def __init__(self, size):
        self.digits = [latex_mask(rf"$\mathrm{{{d}}}$", size) for d in range(10)]
        self.point = latex_mask(r"$.$", size)
        self.prefix = latex_mask(r"$t\,=$", size)
        self.unit = latex_mask(r"$\mathrm{s}$", size)
        self.cell = max(m.shape[1] for m in self.digits)
        self.base = max(m.shape[0] for m in self.digits)
        self.size = size

    def mask(self, value):
        """The clock reading `value` seconds, as one mask (digits in equal cells)."""
        gap = int(0.06 * self.size)
        parts = [(self.prefix, self.prefix.shape[1] + int(0.30 * self.size))]
        for ch in f"{value:.3f}":
            if ch == ".":
                parts.append((self.point, self.point.shape[1] + gap))
            else:
                parts.append((self.digits[int(ch)], self.cell + gap))
        parts.append((self.unit, self.unit.shape[1] + int(0.2 * self.size)))
        width = sum(advance for _, advance in parts) + int(0.2 * self.size)
        out = np.zeros((self.base + 4, width), np.float32)
        x = 0
        for m, advance in parts:
            h, w = m.shape
            if m is self.unit:
                x += int(0.2 * self.size)
            ox = x + (advance - w) // 2 if m is not self.prefix else x
            top = self.base - h  # every glyph sits on the baseline
            out[top : top + h, ox : ox + w] = np.maximum(
                out[top : top + h, ox : ox + w], m
            )
            x += advance
        return out


def blit_counter(image, mask, x, y, colour, alpha):
    pad = 18
    halo = np.clip(cv2.GaussianBlur(np.pad(mask, pad), (0, 0), 9) * 2.4, 0, 1)
    h, w = halo.shape
    x0, y0 = x - pad, y - pad
    image[y0 : y0 + h, x0 : x0 + w] *= 1 - SHADOW * alpha * halo[..., None]
    blit_mask(image, mask, x, y, colour, alpha)


# ----------------------------------------------------------------------------------
def generate(settings: ImageProcessingSettings = None):
    """
    The brachistochrone race and the tautochrone, one-shot, 15 s at 60 fps, 1080x1920.
    Seed: the picture uses no randomness (any --seed gives the same frames; the
    soundtrack's reverb uses settings.audio_rng; the published render used --seed 0).

    Top: four frictionless tracks from A to B, a drop of 2r = 1 m and a width of
    pi r = 1.571 m (r = 0.5 m, g = 9.81 m/s^2): a straight line, the circle through A
    and B with a vertical tangent at A, a deeper curve y = 2r(u + 0.7 sin(pi u)),
    x = pi r u, and the cycloid x = r(th - sin th), y = r(1 - cos th). For each track the
    descent time t(s) = integral ds / sqrt(2 g y) is integrated once on 400k samples
    clustered at the start (midpoint rule; line and cycloid match their closed forms,
    0.8408 s and pi sqrt(r/g) = 0.7093 s; circle 0.7272 s, deeper dip 0.7582 s), and
    inverted by interpolation, so each bead's position is a pure function of real
    time tau = (t_screen + RACE_LEAD) / SLOW. Beads stop at B.

    Bottom: the full cycloid bowl, x = r(th + sin th), y = r(1 - cos th), five beads let
    go from rest at RELEASE at arc lengths s0 = 4r * BOWL_S0. On a cycloid
    s(tau) = s0 cos(sqrt(g / 4r) tau) exactly, so all reach the bottom at
    tau = pi sqrt(r/g) = 0.709 s, again every 2 * 0.709 s (slow motion SLOW2):
    meetings at 6.57, 10.12 and 13.67 s on screen. During WHEEL a wheel of radius r
    rolls along the underside of the line through A, centre (AX + r th, AY + r); its
    rim point (centre - r (sin th, cos th)) retraces the race's cycloid from A to B,
    lighting the gold tube behind it.

    Timeline: 0-4.3 s the race (cycloid first at 3.57 s, then circle, deeper dip,
    line at 4.29 s), with the clock and results; 3.75 s the verdict and the equation;
    4.8 s the bowl's beads let go, 6.57 s first meeting and pi sqrt(r/g) = 0.709 s;
    8.4-12.3 s the rolling wheel; 13.67 s last meeting; fade over the last 0.4 s.

    Look: CPU, NumPy + cv2 on a thread pool. Glass tubes are shaded per pixel from the
    distance to the curve (cKDTree on the dense samples): a dark body, a rim line, a
    specular stripe on the side facing the light and a tinted inner reflection, with a
    two-scale bloom, all precomputed. Per frame: each tube pixel lights up from the
    time since its bead passed (race) or from a short comet of Gaussians at the
    beads' recent arc lengths (bowl); glass beads are drawn analytically on patches
    (rim, specular, caustic, halo); finish rings flash; quarter-resolution bloom of
    the moving light; tone map 1 - exp(-x); LaTeX text with soft dark halos.
    """
    settings = settings or ImageProcessingSettings(1)

    # --- the race ---------------------------------------------------------------
    race = {}
    for name, tex, tint in TRACKS:
        x, y, s, t = descent(name)
        race[name] = dict(x=x, y=y, s=s, t=t, T=t[-1], tint=tint, tex=tex)
        logger.info(f"{name}: {t[-1]:.4f} s, length {s[-1]:.4f} m")
    order = sorted(race, key=lambda n: race[n]["T"])
    t_cyc = np.pi * np.sqrt(R_M / G)

    def race_tau(ts):
        return (ts + RACE_LEAD) / SLOW

    def race_screen(tau):
        return tau * SLOW - RACE_LEAD

    # dense, roughly arc-length-uniform samples for tube pixels
    tubes = {}
    layer_race = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    alpha_all = np.zeros((HEIGHT, WIDTH), np.float32)
    for name, tex, tint in TRACKS:
        tr = race[name]
        su = np.linspace(0, tr["s"][-1], 5000)
        p_idx = np.searchsorted(tr["s"], su).clip(0, len(tr["s"]) - 1)
        sx = AX + RACE_SCALE * tr["x"][p_idx]
        sy = AY + RACE_SCALE * tr["y"][p_idx]
        flat, d, signed, idx = tube_pixels(sx, sy, TUBE_W)
        glass_tube(layer_race, alpha_all, flat, d, signed, TUBE_W, tint)
        tubes[name] = dict(
            flat=flat,
            t_pass=tr["t"][p_idx][idx].astype(np.float32),
            inner=np.exp(-((d / TUBE_W) ** 2)).astype(np.float32),
            path=(sx, sy, tr["t"][p_idx]),
            s=su[idx].astype(np.float32),
        )
    # the bowl
    s_bowl = np.linspace(-4 * R_M, 4 * R_M, 6000)
    bx, by = bowl_xy(s_bowl)
    bpx, bpy = BOWL_X + BOWL_SCALE * bx, BOWL_Y - BOWL_SCALE * by
    layer_bowl = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    flat_b, d_b, signed_b, idx_b = tube_pixels(bpx, bpy, BOWL_W)
    glass_tube(layer_bowl, alpha_all, flat_b, d_b, signed_b, BOWL_W, BOWL_TINT)
    bowl_pix = dict(
        flat=flat_b,
        s=s_bowl[idx_b].astype(np.float32),
        inner=np.exp(-((d_b / BOWL_W) ** 2)).astype(np.float32),
    )

    # end markers: a faint glowing ring at A and a finish tick at B
    bx_px = AX + RACE_SCALE * np.pi * R_M
    by_px = AY + RACE_SCALE * 2 * R_M
    ring(layer_race, AX, AY, 15, 1.6, (0.7, 0.75, 0.9), 0.5)
    cv2.line(
        layer_race,
        (int(bx_px), int(by_px - 30)),
        (int(bx_px), int(by_px + 30)),
        (0.35, 0.35, 0.40),
        2,
        cv2.LINE_AA,
    )
    # the 1 m dimension bar at the right
    bar_x = int(bx_px + 50)
    cv2.line(
        layer_race,
        (bar_x, int(AY)),
        (bar_x, int(by_px)),
        (0.16, 0.16, 0.2),
        2,
        cv2.LINE_AA,
    )
    for yy in (int(AY), int(by_px)):
        cv2.line(
            layer_race,
            (bar_x - 10, yy),
            (bar_x + 10, yy),
            (0.16, 0.16, 0.2),
            2,
            cv2.LINE_AA,
        )
    cv2.line(
        layer_race,
        (int(AX), int(AY)),
        (bar_x - 14, int(AY)),
        (0.05, 0.05, 0.07),
        1,
        cv2.LINE_AA,
    )

    layer_race += bloom(layer_race)
    layer_bowl += bloom(layer_bowl)
    base = background() * (1 - 0.6 * alpha_all)[..., None]
    del alpha_all
    # Everything that moves lives in the band Y0..Y1; outside it the frame is static.
    band = slice(Y0, Y1)
    pre = base + layer_race + BOWL_DIM * layer_bowl  # before the bowl lights up
    post = base + RACE_DIM * layer_race + layer_bowl  # after
    static_display = 255.0 * (1 - np.exp(-EXPOSURE * pre))
    pre, post = pre[band].copy(), post[band].copy()
    layer_race, layer_bowl, base = layer_race[band], layer_bowl[band], base[band]
    for tb in (*tubes.values(), bowl_pix):
        tb["flat"] = tb["flat"] - Y0 * WIDTH

    # --- text, built once ---------------------------------------------------------
    counter = Counter(54)
    t1 = Label(r"$\mathrm{The\ fastest\ is\ the\ cycloid}$", 64)
    t2 = Label(r"$x = r(\theta - \sin\theta),\quad y = r(1 - \cos\theta)$", 50)
    names = {n: Label(f"${race[n]['tex']}$", 50) for n in race}
    times = {n: Label(rf"$\mathrm{{{race[n]['T']:.3f}\ s}}$", 50) for n in race}
    metre = Label(r"$\mathrm{1\ m}$", 50)
    bowl1 = Label(r"$\mathrm{On\ a\ cycloid{,}\ from\ any\ height{,}}$", 50)
    bowl2 = Label(r"$\mathrm{every\ bead\ arrives\ in}$", 50)
    bowl3 = Label(rf"$\pi\sqrt{{r/g}} = \mathrm{{{t_cyc:.3f}\ s}}$", 54)
    track_labels = {  # on-track names, (x, y, anchor)
        "line": (290, 500, "left"),
        "cycloid": (440, 800, "left"),
        "circle": (300, 1000, "left"),
        "deep": (650, 1140, "centre"),
    }

    def display(tint, lift=0.25):
        c = np.asarray(tint)
        c = c + lift * (1 - c)
        return tuple(float(v) for v in 255 * c)

    # --- the bowl's events --------------------------------------------------------
    q_bowl = np.pi * np.sqrt(R_M / G)  # quarter period, real s
    meetings = [RELEASE + SLOW2 * q_bowl * (2 * k + 1) for k in range(3)]
    turns = [RELEASE + SLOW2 * q_bowl * 2 * (k + 1) for k in range(2)]
    logger.info(f"bowl meetings at {[round(m, 2) for m in meetings]} s")
    s0s = np.array(BOWL_S0) * 4 * R_M

    def render(frame):
        ts = frame / (FRAME_COUNT - 1) * DURATION
        tau = race_tau(ts)
        k_bowl = float(smoothstep(np.clip((ts - 3.9) / 0.9, 0, 1)))
        k_race = float(smoothstep(np.clip((ts - 5.0) / 1.5, 0, 1)))
        g_bowl = BOWL_DIM + (1 - BOWL_DIM) * k_bowl
        g_race = 1.0 - (1 - RACE_DIM) * k_race
        if k_bowl == 0 and k_race == 0:
            img = pre.copy()
        elif k_bowl == 1 and k_race == 1:
            img = post.copy()
        else:
            img = base + g_race * layer_race + g_bowl * layer_bowl
        dyn = np.zeros_like(img)
        flat_img = dyn.reshape(-1, 3)

        # race: tubes light up behind each bead
        for name in race:
            tb, tr = tubes[name], race[name]
            age = tau - tb["t_pass"]
            light = np.where(
                age >= 0, np.exp(-age / TRAIL_DECAY), np.exp(-((age / 0.006) ** 2))
            )
            flat_img[tb["flat"]] += (
                (1.6 * g_race) * (light * tb["inner"])[:, None] * np.asarray(tr["tint"])
            )
        # bowl: comets along the tube
        tau2 = (ts - RELEASE) / SLOW2
        sb = bowl_pix["s"]
        for b, s0 in enumerate(s0s):
            col = np.asarray(BOWL_BEADS[b], np.float32)
            acc = np.zeros_like(sb)
            for k in range(7):
                sk = bowl_s(s0, tau2 - k * 0.014)
                acc += 0.78**k * np.exp(-(((sb - sk) / 0.035) ** 2))
            flat_img[bowl_pix["flat"]] += (
                (1.3 * g_bowl) * (acc * bowl_pix["inner"])[:, None] * col
            )

        # the rolling wheel: a point on its rim retraces the cycloid
        wheel_a = float(
            smoothstep(np.clip((ts - WHEEL[0] + 0.5) / 0.5, 0, 1))
            * (1 - smoothstep(np.clip((ts - WHEEL[1] - 0.2) / 0.8, 0, 1)))
        )
        if wheel_a > 0:
            th = np.pi * float(
                smoothstep(np.clip((ts - WHEEL[0]) / (WHEEL[1] - WHEEL[0]), 0, 1))
            )
            rp = RACE_SCALE * R_M
            cx, cy = AX + rp * th, AY + rp - Y0
            px, py = cx - rp * np.sin(th), cy - rp * np.cos(th)
            ring(dyn, cx, cy, rp, 1.6, (0.85, 0.80, 0.70), 0.55 * wheel_a)
            ring(dyn, cx, cy, 5, 1.5, (0.85, 0.80, 0.70), 0.8 * wheel_a)
            for spoke in range(6):  # faint spokes show the turning
                phi = th + spoke * np.pi / 3
                cv2.line(
                    dyn,
                    (int(round(cx)), int(round(cy))),
                    (
                        int(round(cx - rp * np.sin(phi))),
                        int(round(cy - rp * np.cos(phi))),
                    ),
                    tuple(0.10 * wheel_a * c for c in (0.85, 0.80, 0.70)),
                    2,
                    cv2.LINE_AA,
                )
            cv2.line(  # the ceiling it rolls along
                dyn,
                (int(AX) - 20, int(AY - Y0)),
                (int(AX + np.pi * rp) + 20, int(AY - Y0)),
                tuple(0.25 * wheel_a * c for c in (0.85, 0.80, 0.70)),
                2,
                cv2.LINE_AA,
            )
            tb = tubes["cycloid"]
            th_pix = 2 * np.arccos(np.clip(1 - tb["s"] / (4 * R_M), -1, 1))
            behind = th - th_pix
            trace = np.where(behind >= 0, 0.45 + 1.2 * np.exp(-behind / 0.35), 0.0)
            flat_img[tb["flat"]] += (wheel_a * trace * tb["inner"])[
                :, None
            ] * np.asarray(race["cycloid"]["tint"], np.float32)
            wheel_point = (px, py)
        else:
            wheel_point = None
        # finish flashes at B
        for rank, name in enumerate(order):
            tr = race[name]
            since = ts - race_screen(tr["T"])
            if 0 <= since < 1.2:
                k = since / 1.2
                ring(
                    dyn,
                    bx_px,
                    by_px - Y0,
                    18 + 90 * k**0.6,
                    2.2 + 3 * k,
                    tr["tint"],
                    1.4 * (1 - k) ** 2,
                )
        # meeting flashes at the bottom of the bowl
        for m in meetings:
            since = ts - m
            if 0 <= since < 1.3:
                k = since / 1.3
                ring(
                    dyn,
                    BOWL_X,
                    BOWL_Y - Y0,
                    16 + 110 * k**0.6,
                    2.4 + 3 * k,
                    (1.0, 0.85, 0.6),
                    1.6 * (1 - k) ** 2,
                )

        glow = dyn  # bead halos only feed the bloom and the additive light
        # race beads
        for name, tex, tint in TRACKS:
            sx, sy, st = tubes[name]["path"]
            tt = min(tau, race[name]["T"])
            x = np.interp(tt, st, sx)
            y = np.interp(tt, st, sy)
            bead(img, glow, x, y - Y0, BEAD_R, tint, g_race)
        if wheel_point is not None:
            bead(img, glow, *wheel_point, 12.0, (1.0, 0.85, 0.55), wheel_a)
        # bowl beads
        for b, s0 in enumerate(s0s):
            x, y = bowl_xy(bowl_s(s0, tau2))
            bead(
                img,
                glow,
                BOWL_X + BOWL_SCALE * x,
                BOWL_Y - BOWL_SCALE * y - Y0,
                BOWL_BEAD_R,
                BOWL_BEADS[b],
                g_bowl,
            )

        img += dyn
        img += bloom(dyn, (0.6, 0.45))
        out = static_display.copy()
        out[band] = 255.0 * (1 - np.exp(-EXPOSURE * img))
        if ts > DURATION - FADE_OUT:
            pass  # text fades with the picture below

        # --- text (display space, RGB) ---
        clock = min(tau, race[order[-1]]["T"])
        cm = counter.mask(clock)
        blit_counter(out, cm, 585, 432, TEXT, 1.0)
        for name in race:
            lx, ly, anchor = track_labels[name]
            a = 0.92
            if name == "line":  # gives way to the results list
                a *= 1 - float(smoothstep(np.clip((ts - 3.25) / 0.3, 0, 1)))
            names[name].draw(out, lx, ly, display(race[name]["tint"], 0.3), a, anchor)
        for rank, name in enumerate(order):
            since = ts - race_screen(race[name]["T"])
            a = float(smoothstep(np.clip(since / 0.25, 0, 1)))
            if a > 0:
                y = 506 + 56 * rank
                names[name].draw(out, 585, y, display(race[name]["tint"], 0.3), a)
                times[name].draw(
                    out, 1025, y, display(race[name]["tint"], 0.3), a, "right"
                )
        metre.draw(out, bar_x - 16, 800, (170, 170, 185), 0.9, "right")
        a = float(smoothstep(np.clip((ts - TITLE_IN) / 0.4, 0, 1)))
        t1.draw(out, WIDTH // 2, 252, TEXT, a, "centre")
        t2.draw(
            out, WIDTH // 2, 340, display(race["cycloid"]["tint"], 0.35), a, "centre"
        )
        a = float(smoothstep(np.clip((ts - BOWL_TEXT_IN) / 0.4, 0, 1)))
        bowl1.draw(out, WIDTH // 2, 1222, TEXT, a, "centre")
        a = float(smoothstep(np.clip((ts - meetings[0] + 0.15) / 0.35, 0, 1)))
        bowl2.draw(out, WIDTH // 2, 1290, TEXT, a, "centre")
        bowl3.draw(out, WIDTH // 2, 1346, display(BOWL_TINT, 0.35), a, "centre")

        fade = float(smoothstep(np.clip((DURATION - ts) / FADE_OUT, 0, 1)))
        if fade < 1:
            out *= fade
        return out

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
    track = soundtrack(
        [race_screen(race[n]["T"]) for n in order], meetings, turns, settings.audio_rng
    )
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(finishes, meetings, turns, rng):
    """
    Ambient bed + sparse handpan, all timed from the closed forms (one-shot).

    Bed: a soft choir ("u") over a dark pad holding D | Bm | G | A | D, changing at the
    bowl's release and at each meeting of its five beads, so the harmony comes home on
    the last meeting. A low handpan D at frame 0 starts the race; each race finish rings
    one handpan note in order of arrival (D5 A4 F#4 D4: the winner highest). When the
    five bowl beads reach the bottom together, one handpan chord is struck, a note per
    bead (higher release, higher note) panned where it came from; at their turning
    points (all at rest at once) soft glass bells answer, and a bell marks the rolling
    wheel's point landing on B.
    """
    track = audio.silence(DURATION)
    changes = [0.0, RELEASE, *meetings, DURATION + 1]
    for i, chord in enumerate(BED):
        start, end = changes[i], changes[i + 1]
        length = max(end - start, 0.5) + 0.6
        at = max(start - 0.3, 0.0)
        attack = 0.6 if i else 0.25
        vel = 0.24 if i < 4 else 0.3
        for j, note in enumerate(chord):
            hz = float(audio.midi_to_hz(note))
            if j >= 2:  # the upper two tones sung, the lower two on a dark pad
                sound = audio.choir(hz, length, vel, attack, release=1.6, vowel="u")
            else:
                sound = audio.pad(hz, length, 0.8 * vel, attack, 1.8, 0.2)
            audio.add(track, sound, at, circular=False)
    hp = audio.handpan(float(audio.midi_to_hz(KEY - 12)), 0.55)
    audio.add(track, audio.pan(hp, 0.0), 0.02, circular=False)
    for when, note in zip(finishes, FINISH_NOTES):
        hp = audio.handpan(float(audio.midi_to_hz(note)), 0.6)
        audio.add(track, audio.pan(hp, 0.55), when, circular=False)
    order = np.argsort(-np.abs(BOWL_S0))  # highest release first
    for when, chord in zip(meetings, MEET_CHORDS):
        for rank, b in enumerate(order):
            hp = audio.handpan(float(audio.midi_to_hz(chord[rank])), 0.42)
            audio.add(
                track, audio.pan(hp, 0.5 * np.sign(BOWL_S0[b])), when, circular=False
            )
    for when in turns:
        for rank, b in enumerate(order[:3]):
            note = (86, 81, 78)[rank]
            bl = audio.bell(float(audio.midi_to_hz(note)), 0.16, length=3.0)
            audio.add(
                track, audio.pan(bl, -0.6 * np.sign(BOWL_S0[b])), when, circular=False
            )
    hp = audio.handpan(float(audio.midi_to_hz(KEY - 12)), 0.35)
    audio.add(track, audio.pan(hp, 0.0), RELEASE, circular=False)
    for note, vel in ((86, 0.2), (74, 0.3)):  # the wheel's point lands on B
        bl = audio.bell(float(audio.midi_to_hz(note)), vel, length=3.0)
        audio.add(track, audio.pan(bl, 0.6), WHEEL[1], circular=False)
    track = audio.lowpass(track, 7000.0, circular=False)
    track = audio.reverb(track, rng, rt60=4.0, wet=0.35, tone=4200.0, circular=False)
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
