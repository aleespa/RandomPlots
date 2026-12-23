"""
Every Triangle Hides an Equilateral Triangle

Take any triangle and cut each angle into three equal parts. The six lines meet in
pairs at three points, and those points always form an equilateral triangle. This is
Morley's trisector theorem, found by Frank Morley in 1899.

The outer triangle's angles swing from sharp to wide, yet the middle triangle stays at
60°, 60°, 60°. Then a whole floor of different triangles, each with an equilateral
triangle inside. Its side is s = 8R·sin(A/3)·sin(B/3)·sin(C/3), with A, B, C the outer
angles and R the radius of the circle through the corners.

Listen: a piano note whenever an outer angle passes a multiple of 15°, over a choir.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#morleystheorem #triangle #geometry #mathart #randomplots
"""

import gc

import cv2
import numpy as np
from loguru import logger

from common import audio
from common.image_processing import ImageProcessingSettings
from common.music import Scale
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

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "Every triangle hides\nan equilateral triangle"
HOOK_Y = 250
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0
COVER_SECONDS = 5.36  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)
WORKERS = 6  # other renders share the machine

# --- Timeline (s) ------------------------------------------------------------------
IGNITE = 1.25  # the hero's six trisectors meet and its middle triangle lights up
INTRO_OUT = (1.45, 1.85)  # "split every angle ..." fades out
READOUT = (1.9, 2.3, 8.9, 9.3)  # angle readout: fade in, fade out
TITLE = (3.1, 3.6, 8.9, 9.3)  # "Morley's theorem, 1899"
BLEND = (8.6, 10.2)  # the hero eases onto its place in the floor
ZOOM = (9.1, 11.6)  # the camera pulls back
MESH_IN = 9.3  # floor edges start to appear (rippling outward)
MESH_IGNITE = 10.0  # first floor triangle lights up; later ones by distance
RIPPLE = 0.30  # s per lattice spacing of distance from the hero
FORMULA_IN = (10.5, 11.0)
FINAL_IN = (11.0, 11.5)
END_FADE = 0.45

# --- World and camera --------------------------------------------------------------
CENTRE = np.array([490.0, 860.0])  # screen position of the hero's circumcentre
ZOOM_PX = (430.0, 122.0)  # px per world unit (the hero's circumradius is 1)
LATTICE = np.sqrt(3.0)  # floor spacing: the hero's equilateral side
JITTER = 0.23  # floor vertex offsets, in lattice spacings
WOBBLE = 0.10  # floor vertex motion amplitude, in lattice spacings
SPREAD = 28.0  # degrees: how far the hero's angles swing from 60
SPIN = 0.09  # rad/s: the hero turns slowly
SS = 2  # supersampling

# --- Look --------------------------------------------------------------------------
BG_CENTRE, BG_EDGE = "#0d1030", "#020205"
EDGE = "#b9c4ff"  # ice-lavender glass edges
RAY = "#3fd2ff"  # cyan trisectors
GEM = "#ffbf57"  # gold middle triangle
GEM_RIM = "#fff1cf"
GLASS = "#1b2560"
TEXT = "#f2f4ff"
EXPOSURE = 1.3

# --- Sound -------------------------------------------------------------------------
ROOTS = (50, 52, 53, 55)  # MIDI roots: D3, E3, F3, G3
MODE = "lydian"


def cross2(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def corner_angle(p, q, r):
    """The angle at p of the triangle p q r, radians (arrays of points, last axis xy)."""
    u, v = q - p, r - p
    return np.arctan2(np.abs(cross2(u, v)), (u * v).sum(-1))


def rotate(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def morley_point(b, c, a):
    """Where the trisectors of b and c next to side bc meet."""
    beta, gamma = corner_angle(b, c, a), corner_angle(c, b, a)
    side = np.sign(cross2(c - b, a - b))
    u = (c - b) / np.linalg.norm(c - b, axis=-1, keepdims=True)
    db = rotate(u, side * beta / 3)
    dc = rotate(-u, -side * gamma / 3)
    t = cross2(c - b, dc) / cross2(db, dc)
    return b + t[..., None] * db


def morley(v):
    """(..., 3, 2) triangles A B C -> their Morley points next to BC, CA, AB."""
    a, b, c = v[..., 0, :], v[..., 1, :], v[..., 2, :]
    return np.stack([morley_point(b, c, a), morley_point(c, a, b), morley_point(a, b, c)], -2)  # fmt: skip


def ease_out(x):
    x = np.clip(x, 0.0, 1.0)
    return 1 - (1 - x) ** 2


def fade_window(s, a, b, c=None, d=None):
    """0 -> 1 over [a, b], and back to 0 over [c, d] if given."""
    v = smoothstep((s - a) / (b - a))
    if c is not None:
        v *= 1 - smoothstep((s - c) / (d - c))
    return float(v)


class Scene:
    """Everything drawn from the seed once: the hero's motion and the floor of triangles."""

    def __init__(self, rng):
        self.psi = rng.uniform(0, 2 * np.pi, 2)
        self.weights = (1.0, 0.45)
        self.speeds = (0.62, 1.37)  # rad/s
        self.spin0 = rng.uniform(-0.3, 0.3)

        # The floor: a triangular lattice, the hero's slot is the up-pointing triangle
        # (0, -1), (0.866, 0.5), (-0.866, 0.5) = p(1, 0), p(1, 1), p(0, 1).
        a1 = np.array([LATTICE, 0.0])
        a2 = np.array([LATTICE / 2, 1.5])
        origin = np.array([-LATTICE, -1.0])
        n = 9
        index = {}
        points = []
        for j in range(-n, n + 1):
            for i in range(-n - 4, n + 5):
                p = origin + i * a1 + j * a2
                if abs(p[0]) < 7.5 and abs(p[1]) < 10.5:
                    index[(i, j)] = len(points)
                    points.append(p)
        self.base = np.array(points)
        tris = []
        for (i, j), k in index.items():
            down = (index.get((i + 1, j)), index.get((i, j + 1)))
            up = (
                index.get((i + 1, j)),
                index.get((i + 1, j + 1)),
                index.get((i, j + 1)),
            )
            if None not in down:
                tris.append((k, down[0], down[1]))
            if None not in up:
                tris.append(up)
        self.tris = np.array(tris)
        self.hero_slot = int(
            np.flatnonzero(
                (self.tris == [index[(1, 0)], index[(1, 1)], index[(0, 1)]]).all(1)
            )[0]
        )
        m = len(self.base)
        self.jitter = rng.uniform(-1, 1, (m, 2)) * JITTER * LATTICE
        slot = self.tris[self.hero_slot]
        self.jitter[slot] *= 0.3  # the hero's own corners stay near equilateral
        self.wob_phase = rng.uniform(0, 2 * np.pi, (m, 2, 2))
        self.wob_speed = rng.uniform(0.35, 0.75, (m, 2, 2))
        centroids = self.base[self.tris].mean(1)
        self.distance = np.linalg.norm(centroids, axis=1) / LATTICE
        self.ignite = MESH_IGNITE + RIPPLE * self.distance
        self.ignite[self.hero_slot] = IGNITE

    def angles(self, s):
        """The hero's three angles at time(s) s, radians; they always sum to pi."""
        s = np.asarray(s, float)
        grow = 0.45 + 0.55 * smoothstep(s / 2.2)  # moving from frame 0, then wider
        k = np.arange(3).reshape((3,) + (1,) * s.ndim)
        swing = sum(
            w * np.cos(v * s + p + 2 * np.pi * k / 3)
            for w, v, p in zip(self.weights, self.speeds, self.psi)
        )
        return np.radians(60.0 + SPREAD * grow * swing)

    def hero(self, s):
        """The hero's corners on its unit circumcircle (screen orientation, y down)."""
        a = self.angles(s)
        phi0 = -np.pi / 2 + self.spin0 * np.sin(0.4 * s) + SPIN * s
        phi = np.array([phi0, phi0 + 2 * a[2], phi0 + 2 * a[2] + 2 * a[0]])
        return np.stack([np.cos(phi), np.sin(phi)], -1)

    def floor(self, s):
        """Floor vertices at time s: lattice + jitter + a slow sum-of-sines wobble."""
        wob = (np.sin(self.wob_speed * s + self.wob_phase) * [1.0, 0.5]).sum(-1)
        return self.base + self.jitter + WOBBLE * LATTICE * wob / 1.5

    def triangles(self, s):
        """All triangles at time s, (N, 3, 2); the hero's slot is blended in."""
        v = self.floor(s)[self.tris]
        b = float(smoothstep((s - BLEND[0]) / (BLEND[1] - BLEND[0])))
        v[self.hero_slot] = (1 - b) * self.hero(s) + b * v[self.hero_slot]
        return v


def camera(s):
    """px per world unit and the world point shown at CENTRE."""
    u = float(smoothstep((s - ZOOM[0]) / (ZOOM[1] - ZOOM[0])))
    zoom = np.exp(np.log(ZOOM_PX[0]) * (1 - u) + np.log(ZOOM_PX[1]) * u)
    zoom *= 1 - 0.06 * float(smoothstep((s - ZOOM[1]) / (DURATION - ZOOM[1])))
    look = np.array([0.0, 0.25 * u])
    return zoom, look


def to_screen(points, zoom, look):
    return CENTRE + zoom * (points - look)


def window(xy):
    """Soft elliptical stage for the floor: 1 inside, 0 off the edges and the right bar."""
    r = np.hypot((xy[..., 0] - 475) / 465, (xy[..., 1] - 880) / 570)
    return smoothstep((1.0 - r) / 0.22)


def fixed(points):
    """Screen px -> cv2 fixed-point ints (2 fractional bits) on the SS canvas."""
    return np.round(np.asarray(points) * SS * 4).astype(np.int32)


def colour(hex_colour):
    return np.array(hex_to_bgr(hex_colour), np.float32) / 255


def halo_of(mask):
    halo = cv2.GaussianBlur(np.pad(mask, 16), (0, 0), 8)
    return np.clip(halo * 2.4, 0, 1)


def put(image, mask, x, y, rgb, alpha):
    """Composite `mask` at top-left (x, y) over a float image, clipped."""
    h, w = mask.shape
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, WIDTH), min(y + h, HEIGHT)
    if x0 >= x1 or y0 >= y1 or alpha <= 0:
        return
    a = alpha * mask[y0 - y : y1 - y, x0 - x : x1 - x, None]
    region = image[y0:y1, x0:x1]
    region *= 1 - a
    region += a * rgb


def generate(settings: ImageProcessingSettings = None):
    """
    Morley's trisector theorem, as a one-shot over glass triangles.

    For a triangle with angles A, B, C, the trisectors of B and C next to side BC
    meet at a point; doing this for all three sides gives three points that always
    form an equilateral triangle of side 8R sin(A/3) sin(B/3) sin(C/3) (R the
    circumradius). Each Morley point is the intersection of two rays: from B, the
    direction of BC turned towards A by B/3; from C, CB turned towards A by C/3.

    The hero triangle has its corners on a unit circle: angle_k(s) = 60° + SPREAD g(s)
    Σ_m w_m cos(v_m s + ψ_m + 2πk/3), which sums to 180° for every s (the 2πk/3 phases
    cancel); its corners sit at φ0, φ0 + 2C, φ0 + 2C + 2A (inscribed angles), with φ0
    turning slowly. Its six trisectors grow from the corners from frame 0 and meet at
    IGNITE, when the middle triangle lights up. A readout shows the outer angles
    (rounded) next to the middle triangle's, measured from the drawn points.

    From BLEND the hero eases onto its slot in a floor of triangles: a triangular
    lattice with random offsets (JITTER) and a sum-of-sines wobble (WOBBLE), so every
    floor triangle is a different shape. The camera pulls back (ZOOM, exponential in
    the zoom), floor edges appear and each floor triangle's trisectors grow and its
    Morley triangle lights up in a ripple outwards from the hero (RIPPLE s per spacing).

    Rendering: per frame, each layer (glass bodies, edges, trisectors, Morley facets,
    Morley rims) is rasterised with cv2 at 2x on one uint8 canvas (intensity = the
    stroke's brightness) and box-filtered down; layers are composited in linear light:
    a tinted glass body with an inner rim glow, edges lit by a slowly turning light
    (specular per edge), and each Morley triangle as a three-facet gold gem whose
    facets are shaded by the same light. Strokes feed an emission buffer with a
    three-scale bloom; tone-mapped by 1 - exp(-EXPOSURE x). Text (latex_mask) goes on
    last with a dark halo. All a pure function of the frame index on the thread pool.

    Randomness (settings.rng): the hero's swing phases and the floor's offsets and
    wobble phases. The posted video is `--seed 0` with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)
    scene = Scene(settings.rng)

    edge_c, ray_c, gem_c = colour(EDGE), colour(RAY), colour(GEM)
    rim_c, glass_c, text_c = colour(GEM_RIM), colour(GLASS), colour(TEXT)

    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    r = np.hypot(
        (cols - CENTRE[0]) / (0.85 * WIDTH), (rows - CENTRE[1]) / (0.6 * HEIGHT)
    )
    t = smoothstep(np.clip(r, 0, 1))[..., None]
    background = (colour(BG_CENTRE) * (1 - t) + colour(BG_EDGE) * t).astype(np.float32)

    # Text, typeset once.
    def make(tex, size):
        mask = latex_mask(tex, size)
        return mask, halo_of(mask)

    intro = make(r"$\mathrm{split\ every\ angle\ into\ three\ equal\ parts}$", 48)
    label_outer = make(r"$\mathrm{outer\ angles}$", 50)
    label_inner = make(r"$\mathrm{middle\ triangle}$", 50)
    title = make(r"$\mathrm{Morley\text{'}s\ theorem{,}\ 1899}$", 58)
    formula = make(r"$s = 8R\ \sin\frac{A}{3}\ \sin\frac{B}{3}\ \sin\frac{C}{3}$", 56)
    final = make(r"$\mathrm{every\ one\ hides\ an\ equilateral\ triangle}$", 48)

    # Degree readouts for every value the hero takes before the readout fades.
    times = np.linspace(0, READOUT[3], 2000)
    heroes = np.stack([scene.triangles(s)[scene.hero_slot] for s in times])
    outer_deg = np.degrees(
        corner_angle(heroes, np.roll(heroes, -1, 1), np.roll(heroes, 1, 1))
    )
    inner = morley(heroes)
    inner_deg = np.degrees(
        corner_angle(inner, np.roll(inner, -1, 1), np.roll(inner, 1, 1))
    )
    values = set(np.round(outer_deg).astype(int).ravel()) | set(
        np.round(inner_deg).astype(int).ravel()
    )
    degrees = {v: make(rf"${v}^\circ$", 50) for v in sorted(values)}
    logger.info(
        f"Hero angles {outer_deg.min():.1f}..{outer_deg.max():.1f}°, middle "
        f"{inner_deg.min():.4f}..{inner_deg.max():.4f}°; {len(scene.tris)} floor triangles"
    )

    def text(image, item, x, y, rgb, alpha, anchor="centre"):
        mask, halo = item
        if anchor == "centre":
            x -= mask.shape[1] // 2
        elif anchor == "right":
            x -= mask.shape[1]
        put(image, halo, x - 16, y - 16, np.zeros(3, np.float32), 0.7 * alpha)
        put(image, mask, x, y, rgb, alpha)

    def layer(draw):
        canvas = np.zeros((HEIGHT * SS, WIDTH * SS), np.uint8)
        draw(canvas)
        small = cv2.resize(canvas, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        return small.astype(np.float32) * (1 / 255)

    # Each layer's colour into the image (base) and into the bloom (emit), one matmul.
    base_mix = np.stack([
        0.45 * glass_c, 0.55 * edge_c, 0.95 * (edge_c * 0.6 + 0.4),
        0.9 * (ray_c * 0.8 + 0.2), 0.95 * gem_c, 1.0 * rim_c,
    ]).astype(np.float32)  # fmt: skip
    emit_mix = np.stack([
        0 * glass_c, 0 * edge_c, 0.55 * edge_c, 0.6 * ray_c, 1.2 * gem_c, 1.0 * gem_c,
    ]).astype(np.float32)  # fmt: skip
    glass_dim = 0.45 * background  # the glass body hides part of what is behind it

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)  # one-shot: both ends included
        zoom, look = camera(s)
        tris = scene.triangles(s)
        pts = morley(tris)
        scr = to_screen(tris, zoom, look)
        mor = to_screen(pts, zoom, look)
        cen = scr.mean(1)
        stage = window(cen)

        # Per-triangle levels: body/edges, trisector progress, gem.
        hero = scene.hero_slot
        dist = scene.distance
        edges_a = smoothstep((s - (MESH_IN + 0.22 * dist)) / 0.6) * stage
        prog = ease_out((s - (scene.ignite - 0.55)) / 0.55)
        gem = smoothstep((s - scene.ignite) / 0.1) * np.minimum(1.0, 1.6 * edges_a)
        since = np.maximum(s - scene.ignite, 0)
        flash = np.where(s >= scene.ignite, np.exp(-since / 0.4), 0.0)
        edges_a[hero] = 1.0
        prog[hero] = 0.2 + 0.8 * ease_out(s / IGNITE)
        gem[hero] = float(smoothstep((s - IGNITE) / 0.08))
        live = np.flatnonzero(edges_a > 0.004)

        light = -2.3 + 0.32 * s
        ldir = np.array([np.cos(light), np.sin(light)])
        core_px = float(np.clip(0.0072 * zoom, 1.0, 3.1))
        ray_px = float(np.clip(0.0042 * zoom, 0.8, 1.9))

        def body(canvas):
            for i in live:
                cv2.fillConvexPoly(canvas, fixed(scr[i]), int(255 * edges_a[i]),
                                   cv2.LINE_AA, 2)  # fmt: skip

        def edges(canvas):
            w = max(1, int(round(core_px * SS)))
            for i in live:
                for k in range(3):
                    p, q = scr[i, k], scr[i, (k + 1) % 3]
                    n = np.array([q[1] - p[1], p[0] - q[0]])
                    n /= np.linalg.norm(n) + 1e-9
                    if np.dot(n, (p + q) / 2 - cen[i]) < 0:
                        n = -n
                    spec = max(0.0, float(np.dot(n, ldir))) ** 2
                    level = edges_a[i] * (0.5 + 0.5 * spec)
                    cv2.line(canvas, tuple(fixed(p)), tuple(fixed(q)), int(255 * level),
                             w, cv2.LINE_AA, 2)  # fmt: skip

        def rays(canvas):
            w = max(1, int(round(ray_px * SS)))
            pairs = ((0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1))  # corner, point
            for i in live:
                if prog[i] <= 0:
                    continue
                glow = 0.75 + 0.25 * flash[i] if i == hero else 0.4 + 0.6 * flash[i]
                level = int(255 * min(1.0, edges_a[i] * glow))
                for k, m in pairs:
                    a = scr[i, k]
                    b = a + prog[i] * (mor[i, m] - a)
                    cv2.line(canvas, tuple(fixed(a)), tuple(fixed(b)), level, w,
                             cv2.LINE_AA, 2)  # fmt: skip
            # The hero's angle marks: three equal arcs at every corner.
            arcs = 1 - float(smoothstep((s - 8.3) / 0.7))
            if arcs > 0:
                radius = 0.17 * zoom
                for k in range(3):
                    a = scr[hero, k]
                    u = scr[hero, (k + 1) % 3] - a
                    v = scr[hero, (k + 2) % 3] - a
                    a0, a1 = np.degrees(np.arctan2(u[1], u[0])), np.degrees(
                        np.arctan2(v[1], v[0])
                    )
                    d = (a1 - a0 + 540) % 360 - 180
                    start = a0 if d > 0 else a1
                    span = abs(d) / 3
                    for j in range(3):
                        cv2.ellipse(canvas, tuple(fixed(a)), (int(radius * SS * 4),) * 2, 0,
                                    start + j * span + 0.06 * span,
                                    start + (j + 1) * span - 0.06 * span,
                                    int(255 * arcs), max(1, w), cv2.LINE_AA, 2)  # fmt: skip

        def facets(canvas):
            for i in live:
                if gem[i] <= 0:
                    continue
                g = mor[i].mean(0)
                for k in range(3):
                    p, q = mor[i, k], mor[i, (k + 1) % 3]
                    n = (p + q) / 2 - g
                    n /= np.linalg.norm(n) + 1e-9
                    shade = 0.32 + 0.68 * max(0.0, float(np.dot(n, ldir))) ** 1.3
                    level = gem[i] * min(1.0, shade * (0.75 + 0.6 * flash[i]))
                    cv2.fillConvexPoly(canvas, fixed(np.array([g, p, q])), int(255 * level),
                                       cv2.LINE_AA, 2)  # fmt: skip

        def rims(canvas):
            w = max(1, int(round(0.8 * core_px * SS)))
            for i in live:
                if gem[i] <= 0:
                    continue
                level = gem[i] * min(1.0, 0.7 + 0.5 * flash[i])
                cv2.polylines(canvas, [fixed(mor[i])], True, int(255 * level), w,
                              cv2.LINE_AA, 2)  # fmt: skip
            # The hero's ignition ring.
            t_h = s - IGNITE
            if 0 <= t_h < 1.6:
                g = mor[hero].mean(0)
                radius = zoom * (0.12 + 0.9 * ease_out(t_h / 1.6))
                cv2.circle(canvas, tuple(fixed(g)), int(radius * SS * 4),
                           int(200 * np.exp(-t_h / 0.45)), max(1, w), cv2.LINE_AA, 2)  # fmt: skip

        m_body, m_edge = layer(body), layer(edges)
        m_ray, m_facet, m_rim = layer(rays), layer(facets), layer(rims)

        # Glass: a tinted body with light gathered along its inside edges.
        sigma = max(2.0, 0.035 * zoom)
        small = cv2.resize(
            m_edge, (WIDTH // 2, HEIGHT // 2), interpolation=cv2.INTER_AREA
        )
        inner = cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / 2), (WIDTH, HEIGHT))
        first = cv2.merge([m_body, inner * m_body, m_edge])
        second = cv2.merge([m_ray, m_facet, m_rim])
        base = background + cv2.transform(first, base_mix[:3].T)
        base += cv2.transform(second, base_mix[3:].T)
        base -= m_body[..., None] * glass_dim
        emit = cv2.transform(first, emit_mix[:3].T) + cv2.transform(
            second, emit_mix[3:].T
        )

        bloom = 0.5 * cv2.GaussianBlur(emit, (0, 0), 3.0)
        small = cv2.resize(
            emit, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA
        )
        bloom += 0.6 * cv2.resize(cv2.GaussianBlur(small, (0, 0), 5.0), (WIDTH, HEIGHT))
        tiny = cv2.resize(
            small, (WIDTH // 16, HEIGHT // 16), interpolation=cv2.INTER_AREA
        )
        bloom += 0.45 * cv2.resize(cv2.GaussianBlur(tiny, (0, 0), 3.0), (WIDTH, HEIGHT))
        image = 1 - np.exp(-EXPOSURE * (base + bloom))

        # Text, with a dark halo.
        intro_a = 1 - fade_window(s, *INTRO_OUT)
        text(image, intro, 490, 1360, text_c, intro_a)
        ro = fade_window(s, *READOUT)
        if ro > 0:
            outer = np.degrees(corner_angle(scr[hero], np.roll(scr[hero], -1, 0),
                                            np.roll(scr[hero], 1, 0)))  # fmt: skip
            mids = np.degrees(corner_angle(mor[hero], np.roll(mor[hero], -1, 0),
                                           np.roll(mor[hero], 1, 0)))  # fmt: skip
            text(image, label_outer, 95, 1330, text_c, ro, "left")
            text(image, label_inner, 95, 1412, gem_c * 0.5 + 0.5, ro, "left")
            for k in range(3):
                x = 690 + 125 * k
                text(image, degrees[int(round(outer[k]))], x, 1330, text_c, ro, "right")
                text(image, degrees[int(round(mids[k]))], x, 1412, gem_c * 0.5 + 0.5,
                     ro, "right")  # fmt: skip
        text(image, title, 490, 292, text_c, fade_window(s, *TITLE))
        text(image, formula, 490, 262, text_c, fade_window(s, *FORMULA_IN))
        text(image, final, 490, 1452, text_c, fade_window(s, *FINAL_IN))

        image *= 1 - float(smoothstep((s - (DURATION - END_FADE)) / END_FADE))
        return 255 * image

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        workers=WORKERS,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    track = soundtrack(scene, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(scene, rng):
    """
    Ambient: a held choir bed with sparse felt-piano accents, from the picture's maths.
    One-shot: circular=False everywhere, master(loop=False).

    - Bed: a soft "u" choir on the home chord (lydian, root from ROOTS by
      settings.audio_rng) from the start, low strings on the root; it moves to the
      lydian II chord (the raised fourth) while the floor appears and settles home.
    - Ignition (IGNITE): a rolled piano triad with a low root, as the hero's middle
      triangle lights up.
    - Angles: whenever one of the hero's three angles crosses a multiple of 15° (found
      by sampling the closed form), a soft piano note; wider angle = lower note,
      panned by which corner.
    - Floor: each floor triangle that lights up on screen (its ripple time and stage
      window) is grouped into 0.2 s bins; each bin strikes one note climbing the
      scale, louder for fuller bins.
    Delay and a long reverb; master(loop=False).
    """
    scale = Scale(int(rng.choice(ROOTS)), MODE)
    track = audio.silence(DURATION)

    home = scale.chord(0, 4)
    lift = scale.chord(1, 3)
    for j, note in enumerate(home):
        voice = audio.choir(audio.midi_to_hz(note), 9.2, 0.16, attack=0.5, release=2.0,
                            vowel="u")  # fmt: skip
        audio.add(track, voice, 0.0 + 0.05 * j, circular=False)
    # Frame 0: the hero's three corners, one soft piano note each as its trisectors start.
    for k, degree in enumerate((4, 2, 0)):
        note = audio.piano(scale.hz(degree), 0.3)
        audio.add(
            track, audio.pan(note, (-0.4, 0.4, 0.0)[k]), 0.02 + 0.33 * k, circular=False
        )
    for j, note in enumerate(lift):
        voice = audio.choir(audio.midi_to_hz(note), 1.8, 0.14, attack=0.9, release=1.6,
                            vowel="u")  # fmt: skip
        audio.add(track, voice, 9.6 + 0.05 * j, circular=False)
    for j, note in enumerate(home):
        voice = audio.choir(audio.midi_to_hz(note + 12 * (j == 0)), 2.6, 0.15,
                            attack=1.0, release=1.6, vowel="o")  # fmt: skip
        audio.add(track, voice, 11.6 + 0.05 * j, circular=False)
    low = audio.strings(scale.hz(0, octave=-1), DURATION - 1.5, 0.07, attack=0.6,
                        release=1.4, brightness=0.2)  # fmt: skip
    audio.add(track, low, 0.0, circular=False)

    for j, degree in enumerate((0, 2, 4, 7)):
        note = audio.piano(scale.hz(degree, octave=1), 0.5 - 0.05 * j)
        audio.add(track, audio.pan(note, -0.3 + 0.2 * j), IGNITE + 0.07 * j, circular=False)  # fmt: skip
    audio.add(track, audio.pan(audio.piano(scale.hz(0, octave=-1), 0.5), 0.0), IGNITE,
              circular=False)  # fmt: skip

    s = np.linspace(IGNITE + 0.3, READOUT[2], 6000)
    deg = np.degrees(scene.angles(s))  # (3, n)
    level = np.floor(deg / 15.0)
    count = 0
    for k in range(3):
        for i in np.flatnonzero(np.diff(level[k]) != 0):
            when = s[i + 1]
            value = 15.0 * max(level[k, i], level[k, i + 1])
            degree = int(round((105.0 - value) / 15.0)) + 2
            note = audio.piano(scale.hz(degree, octave=1), 0.32)
            audio.add(track, audio.pan(note, (-0.5, 0.0, 0.5)[k]), when, circular=False)
            count += 1

    shown = window(
        to_screen(scene.base[scene.tris].mean(1), ZOOM_PX[1], np.array([0, 0.25]))
    )
    times = scene.ignite[
        (shown > 0.5) & (np.arange(len(scene.tris)) != scene.hero_slot)
    ]
    bins = np.bincount(np.floor((times - MESH_IGNITE) / 0.2).astype(int))
    for b, n in enumerate(bins):
        if n == 0:
            continue
        when = MESH_IGNITE + 0.2 * b + 0.05
        velocity = float(np.clip(0.18 + 0.05 * np.sqrt(n), 0.2, 0.42))
        note = audio.piano(scale.hz(b % 8, octave=1), velocity)
        audio.add(track, audio.pan(note, 0.35 * np.sin(1.7 * b)), when, circular=False)

    track = audio.lowpass(track, 5000.0, circular=False)
    echoes = audio.delay(track, 0.375, feedback=0.3, wet=1.0, circular=False) - track
    room = audio.reverb(track + 0.4 * echoes, rng, rt60=3.8, wet=1.0, tone=3500.0,
                        circular=False)  # fmt: skip
    track = 0.8 * track + 0.12 * echoes + 0.45 * room
    logger.info(
        f"Soundtrack: root {scale.root}, {count} angle notes, {len(bins)} floor bins"
    )
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
