"""
Look studies for the ten 3D Art Reels of January 10 to February 6, 2027

Not a post: four moments of each idea, side by side, to choose and correct the looks before
any of them is animated. Columns are ideas, rows are moments.
"""

import gc
import math

import cv2
import numpy as np
import torch
import warp as wp
from loguru import logger
from scipy.ndimage import gaussian_filter

from common.image_processing import ImageProcessingSettings
from common.render3d import (
    Canvas,
    Material,
    Studio,
    View,
    backdrop,
    box,
    camera,
    lit_kernel,
    primary,
    smooth_min,
    soft_step,
    noise3,
    spectrum,
    studio,
    studio_light,
    unit,
)
from common.video import HEIGHT, WIDTH, latex_mask

SAMPLES = 6


def sphere_points(count):
    k = np.arange(count) + 0.5
    z = 1 - 2 * k / count
    a = k * math.pi * (3 - math.sqrt(5))
    return np.stack(
        [np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1
    )


def longest_view(field, where, count=1500, reach=12.0):
    """The direction in which one sees furthest from `where` inside a distance field."""
    d = sphere_points(count)
    t = np.full(count, 0.01)
    for _ in range(160):
        h = field(np.asarray(where) + t[:, None] * d)
        t = np.where((h > 0.004) & (t < reach), t + 0.8 * h, t)
    return d[t.argmax()], t.max()


# --- January 10: an impossible triangle ---------------------------------------------


@wp.func
def triangle_field(p: wp.vec3, s: Studio):
    """Three square bars end to end along x, y, z: open, but closed seen along (1, 1, 1)."""
    w = 0.21
    size = 2.0
    half = 0.5 * size + w
    d = box(p - wp.vec3(0.5 * size, 0.0, 0.0), wp.vec3(half, w, w), 0.004)
    d = wp.min(d, box(p - wp.vec3(size, 0.5 * size, 0.0), wp.vec3(w, half, w), 0.004))
    last = box(p - wp.vec3(size, size, 0.5 * size), wp.vec3(w, w, half), 0.004)
    # the notch in the near end, its walls parallel to the view, lets the far bar show
    q = p - wp.vec3(size, size, size)
    notch = wp.max(q[1] - q[0], wp.max(q[2] - q[0], q[0] - q[2] - 2.0 * w)) * 0.7071
    return wp.min(d, wp.max(last, -notch))


@wp.func
def brass(p: wp.vec3, n: wp.vec3, d: wp.vec3, s: Studio):
    m = Material()
    m.colour = wp.vec3(1.0, 0.68, 0.28)
    m.metal = 0.93
    m.rough = 0.12
    m.gloss = 0.05
    m.glow = wp.vec3(0.0, 0.0, 0.0)
    return m


def triangle():
    kernel = lit_kernel(triangle_field, brass)
    middle = np.array([1.5, 1.0, 0.5])
    for turn, drop, roll, tall in (
        (0, 0, -30, 2.5),
        (14, -2, -26, 2.6),
        (48, -10, -12, 3.1),
        (112, -6, 0, 3.3),
    ):
        azimuth, height = math.radians(45 + turn), math.radians(35.2644 + drop)
        away = np.array(
            [
                math.cos(height) * math.cos(azimuth),
                math.cos(height) * math.sin(azimuth),
                math.sin(height),
            ]
        )
        view = camera(middle + 12 * away, middle, ortho=tall, roll=math.radians(roll))
        # no shadows while the trick holds: one across the gap would give it away
        light = studio(
            key=(0.35, 0.75, 1.0),
            rim=(0.9, -0.5, 0.2),
            key_colour=(1.0, 0.95, 0.88),
            rim_colour=(0.45, 0.60, 1.0),
            sky=(0.75, 0.72, 0.70),
            ground=(0.20, 0.13, 0.10),
            back=(0.008, 0.020, 0.034),
            shadow=min(1.0, turn / 50),
            bounces=1 if turn > 30 else 0,
        )
        yield kernel, (view, light), {}


# --- January 13: a magnet and a black liquid ------------------------------------------


@wp.func
def liquid_height(x: float, y: float, s: Studio):
    """A swell carrying a hexagonal crown of sharp spikes; s.a is how far it has risen."""
    r = wp.sqrt(x * x + y * y)
    k = 15.0
    v = (
        wp.cos(k * x)
        + wp.cos(k * (0.5 * x + 0.8660254 * y))
        + wp.cos(k * (0.5 * x - 0.8660254 * y))
    )
    v = (v + 1.5) / 4.5
    q = r / 1.50
    crown = wp.exp(-q * q * q * q)
    spike = wp.exp(-2.1 * wp.sqrt(1.010 - v))
    h = (
        s.a
        * crown
        * (0.30 * wp.exp(-0.9 * r * r) + (0.42 + 0.60 * wp.exp(-0.8 * r * r)) * spike)
    )
    return h + 0.010 * wp.sin(10.0 * r - s.b) * wp.exp(-0.7 * r) * (1.0 - s.a)


@wp.func
def liquid_field(p: wp.vec3, s: Studio):
    lean = 1.0 - 0.12 * wp.max(p[2], 0.0)  # outer spikes lean outwards
    x = p[0] * lean
    y = p[1] * lean
    h = liquid_height(x, y, s)
    gx = (liquid_height(x + 0.004, y, s) - h) / 0.004
    gy = (liquid_height(x, y + 0.004, s) - h) / 0.004
    top = (p[2] - h) / wp.sqrt(1.0 + gx * gx + gy * gy)
    r = wp.sqrt(p[0] * p[0] + p[1] * p[1])
    pool = -smooth_min(-top, 1.95 - r, 0.10)
    pool = wp.max(pool, -p[2] - 0.30)
    # a thin glass dish around it
    ring = wp.vec2(r - 2.03, wp.max(wp.abs(p[2] + 0.13) - 0.20, 0.0))
    return wp.min(pool, wp.length(ring) - 0.035)


@wp.func
def black_liquid(p: wp.vec3, n: wp.vec3, d: wp.vec3, s: Studio):
    m = Material()
    m.colour = wp.vec3(0.004, 0.005, 0.008)
    m.metal = 0.0
    m.rough = 0.02
    m.gloss = 0.30
    m.glow = wp.vec3(0.0, 0.0, 0.0)
    return m


def magnet():
    kernel = lit_kernel(liquid_field, black_liquid)
    for rise, eye, aim, lens in (
        (0.0, (0.0, -5.3, 4.9), (0, 0, 0.0), 0.50),
        (0.45, (0.6, -5.3, 4.6), (0, 0, 0.1), 0.50),
        (1.0, (1.2, -5.0, 3.6), (0, 0, 0.2), 0.48),
        (1.0, (0.8, -2.5, 1.6), (0, 0, 0.35), 0.46),
    ):
        light = studio(
            key=(-0.75, -0.1, 0.72),
            rim=(0.75, 0.65, 0.2),
            key_colour=(1.0, 0.86, 0.72),
            rim_colour=(0.10, 0.75, 0.95),
            sky=(0.035, 0.055, 0.09),
            ground=(0.01, 0.01, 0.02),
            back=(0.012, 0.030, 0.040),
            stride=0.5,
            fog=0.0,
            far=24.0,
            bounces=3,
            a=rise,
            b=1.3,
        )
        yield kernel, (camera(eye, aim, lens), light), {"bloom": 0.2}


# --- January 19: the two labyrinths of a gyroid ----------------------------------------


@wp.func
def gyroid(p: wp.vec3):
    return (
        wp.sin(p[0]) * wp.cos(p[1])
        + wp.sin(p[1]) * wp.cos(p[2])
        + wp.sin(p[2]) * wp.cos(p[0])
    )


@wp.func
def maze_field(p: wp.vec3, s: Studio):
    wall = wp.abs(gyroid(p * 3.5)) / (3.5 * 1.55) - 0.018
    return wp.max(wall, wp.length(p) - s.a)


@wp.func
def pearl(p: wp.vec3, n: wp.vec3, d: wp.vec3, s: Studio):
    look = wp.abs(wp.dot(n, d))
    film = spectrum(0.55 + 0.55 * look + 0.10 * wp.sin(1.3 * p[2] + p[0]))
    side = gyroid((p + 0.05 * n) * 3.5)
    gold = wp.vec3(1.0, 0.45, 0.09)
    blue = wp.vec3(0.08, 0.34, 1.0)
    lamp = blue
    other = gold
    if side > 0.0:
        lamp = gold
        other = blue
    m = Material()
    m.colour = wp.vec3(0.36, 0.35, 0.40) * 0.55 + film * 0.30
    m.metal = 0.0
    m.rough = 0.03
    m.gloss = 0.10
    # each maze is lit in its own colour, and a little of the other soaks through the wall
    m.glow = wp.cw_mul(
        m.colour, lamp * (0.95 * s.b) + other * (0.22 * s.b * (1.0 - look))
    )
    return m


def mazes():
    kernel = lit_kernel(maze_field, pearl)

    def field(p):
        x, y, z = (p * 3.5).T
        g = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
        return np.abs(g) / (3.5 * 1.55) - 0.018

    gold = np.full(3, math.pi / 4) / 3.5
    blue = -gold
    shots = [
        ((4.2, -7.4, 3.4), (0, 0, 0), 0.42, 2.0, 1.0),
        ((1.6, -3.9, 1.5), (0.1, 0, 0.05), 0.42, 2.0, 1.1),
    ]
    for place in (gold, blue):
        way, _ = longest_view(field, place)
        shots.append((place, place + way, 0.85, 40.0, 1.5))
    for eye, aim, lens, radius, glow in shots:
        light = studio(
            sky=(0.20, 0.22, 0.34),
            back=(0.016, 0.014, 0.040),
            rim_colour=(0.8, 0.4, 0.9),
            stride=0.85,
            fog=0.0 if radius < 10 else 0.16,
            shadow=1.0 if radius < 10 else 0.0,
            bounces=1,
            a=radius,
            b=glow,
        )
        yield kernel, (camera(eye, aim, lens, up=(0.1, 0.05, 1)), light), {}


# --- January 22: ten thousand pins ----------------------------------------------------


@wp.func
def pin_height(i: float, j: float, s: Studio):
    x = i * 0.1
    y = j * 0.1
    r1 = wp.sqrt((x + 2.2) * (x + 2.2) + (y - 1.4) * (y - 1.4))
    r2 = wp.sqrt((x - 2.6) * (x - 2.6) + (y + 1.6) * (y + 1.6))
    a = wp.sin(3.0 * r1 - s.a) * wp.exp(-0.16 * r1)
    b = wp.sin(3.0 * r2 - s.a - 1.0) * wp.exp(-0.16 * r2)
    return 0.62 + 0.30 * s.b * (a + b)


@wp.func
def pin_field(p: wp.vec3, s: Studio):
    u = p[0] / 0.1
    v = p[1] / 0.1
    best = float(box(p, wp.vec3(5.06, 5.06, 0.05), 0.01))
    i0 = wp.floor(u - 0.5)
    j0 = wp.floor(v - 0.5)
    for a in range(2):
        for b in range(2):
            i = wp.clamp(i0 + float(a), -50.0, 49.0)
            j = wp.clamp(j0 + float(b), -50.0, 49.0)
            h = pin_height(i, j, s)
            dx = p[0] - i * 0.1 - 0.0
            dy = p[1] - j * 0.1 - 0.0
            flat = wp.sqrt(dx * dx + dy * dy)
            z = p[2] - wp.min(p[2], h - 0.044)
            best = wp.min(best, wp.sqrt(flat * flat + z * z) - 0.044)
    return best


@wp.func
def pin_metal(p: wp.vec3, n: wp.vec3, d: wp.vec3, s: Studio):
    lift = wp.clamp((p[2] - 0.15) / 0.95, 0.0, 1.0)
    m = Material()
    m.colour = (
        wp.vec3(0.55, 0.20, 0.09) * (1.0 - lift) + wp.vec3(1.0, 0.74, 0.34) * lift
    )
    m.metal = 0.55
    m.rough = 0.16
    m.gloss = 0.05
    m.glow = wp.vec3(0.0, 0.0, 0.0)
    if p[2] < 0.03:
        m.colour = wp.vec3(0.01, 0.01, 0.015)
        m.metal = 0.0
    return m


def pins():
    kernel = lit_kernel(pin_field, pin_metal)
    for phase, swing, eye, aim, lens in (
        (0.0, 0.3, (6.4, -8.6, 8.4), (0, 0, 0.0), 0.62),
        (2.0, 1.0, (4.6, -8.2, 6.6), (0, 0, 0.1), 0.56),
        (4.1, 1.0, (1.9, -5.6, 2.5), (0.0, -0.6, 0.3), 0.44),
        (5.6, 1.0, (1.1, -3.1, 1.35), (-0.2, 0.0, 0.45), 0.50),
    ):
        light = studio(
            key=(-0.9, 0.35, 0.42),
            rim=(0.7, 0.8, 0.3),
            key_colour=(1.9, 1.5, 1.05),
            rim_colour=(0.25, 0.45, 1.0),
            sky=(0.16, 0.20, 0.36),
            back=(0.012, 0.010, 0.022),
            stride=0.75,
            softness=22.0,
            fog=0.015,
            bounces=1,
            a=phase,
            b=swing,
        )
        yield kernel, (camera(eye, aim, lens), light), {}


# --- January 28: halls inside an equation ------------------------------------------------


@wp.func
def halls(p: wp.vec3, grow: float):
    """Fold space into a cell, turn it inside out in a sphere, repeat: an Apollonian maze."""
    q = wp.vec3(p[0], p[1], p[2])
    scale = float(1.0)
    trap = float(10.0)
    for _ in range(8):
        q = wp.vec3(
            q[0] - 2.0 * wp.floor(0.5 * q[0] + 0.5),
            q[1] - 2.0 * wp.floor(0.5 * q[1] + 0.5),
            q[2] - 2.0 * wp.floor(0.5 * q[2] + 0.5),
        )
        r2 = wp.dot(q, q)
        trap = wp.min(trap, r2)
        k = grow / r2
        q = q * k
        scale = scale * k
    return wp.vec2(0.25 * wp.abs(q[2]) / scale, trap)


@wp.func
def halls_field(p: wp.vec3, s: Studio):
    inside = halls(p, s.b)
    return wp.max(inside[0], wp.length(p) - s.a)


@wp.func
def old_stone(p: wp.vec3, n: wp.vec3, d: wp.vec3, s: Studio):
    trap = wp.clamp(wp.sqrt(halls(p, s.b)[1]), 0.0, 1.0)
    m = Material()
    m.colour = wp.vec3(0.42, 0.34, 0.26) * (0.35 + 0.75 * trap)
    m.metal = 0.0
    m.rough = 0.3
    m.gloss = 0.0
    ember = wp.exp(-9.0 * trap)
    m.glow = wp.vec3(1.0, 0.36, 0.07) * (1.5 * ember * s.c)
    return m


def cathedral():
    kernel = lit_kernel(halls_field, old_stone)
    grow = 1.18

    def field(p):
        q, scale = p.copy(), np.ones(len(p))
        for _ in range(8):
            q = q - 2 * np.floor(0.5 * q + 0.5)
            k = grow / (q**2).sum(1)
            q, scale = q * k[:, None], scale * k
        return 0.25 * np.abs(q[:, 2]) / scale

    # the roomiest places in the middle of the planet, each looking down its longest hall
    rng = np.random.default_rng(4)
    spots = rng.uniform(-1.3, 1.3, (6000, 3))
    spots = spots[np.argsort(-field(spots))]
    first = spots[0]
    second = next(p for p in spots if np.linalg.norm(p - first) > 0.9)
    shots = [
        ((3.0, -6.2, 2.5), (0, 0, 0), 0.42, 2.25, 1.0, 0.0),
        ((1.3, -3.1, 1.0), (0.0, 0.2, 0.0), 0.45, 2.25, 1.2, 0.0),
    ]
    for p in (first, second):
        way, _ = longest_view(field, p)
        shots.append((p, p + way, 0.85, 60.0, 2.2, 0.085))
    for eye, aim, lens, radius, ember, fog in shots:
        light = studio(
            key=(-0.6, -0.55, 0.7),
            key_colour=(1.0, 0.88, 0.74),
            rim_colour=(0.25, 0.60, 0.75),
            sky=(0.22, 0.34, 0.42) if radius < 10 else (0.75, 0.85, 0.95),
            ground=(0.14, 0.08, 0.05) if radius < 10 else (0.38, 0.22, 0.13),
            back=(0.018, 0.034, 0.044) if radius < 10 else (0.10, 0.16, 0.19),
            stride=0.8,
            fog=fog,
            bounces=0,
            a=radius,
            b=grow,
            c=ember,
        )
        yield kernel, (camera(eye, aim, lens, up=(0.02, 0.03, 1)), light), {
            "bloom": 0.2
        }


# --- February 3: a solid block that opens -------------------------------------------------


@wp.func
def turned(p: wp.vec3, angle: float):
    """p turned about the cube's diagonal (1, 1, 1)."""
    c = wp.cos(angle)
    k = wp.sin(angle) * 0.57735027
    m = (1.0 - c) / 3.0
    return wp.vec3(
        (c + m) * p[0] + (m - k) * p[1] + (m + k) * p[2],
        (m + k) * p[0] + (c + m) * p[1] + (m - k) * p[2],
        (m - k) * p[0] + (m + k) * p[1] + (c + m) * p[2],
    )


@wp.func
def block_field(p: wp.vec3, s: Studio):
    """Cubes turned by s.a, alternately left and right, spaced so that they just touch (s.b)."""
    cell = 2.0 * s.b
    i0 = wp.floor(p[0] / cell)
    j0 = wp.floor(p[1] / cell)
    k0 = wp.floor(p[2] / cell)
    best = float(1e9)
    for a in range(2):
        for b in range(2):
            for c in range(2):
                i = wp.clamp(i0 + float(a), -2.0, 2.0)
                j = wp.clamp(j0 + float(b), -2.0, 2.0)
                k = wp.clamp(k0 + float(c), -2.0, 2.0)
                q = wp.vec3(p[0] - i * cell, p[1] - j * cell, p[2] - k * cell)
                odd = i + j + k
                way = 1.0 - 2.0 * (odd - 2.0 * wp.floor(0.5 * odd))
                best = wp.min(
                    best, box(turned(q, way * s.a), wp.vec3(0.25, 0.25, 0.25), 0.018)
                )
    return best


@wp.func
def enamel(p: wp.vec3, n: wp.vec3, d: wp.vec3, s: Studio):
    cell = 2.0 * s.b
    i = wp.floor(p[0] / cell + 0.5)
    j = wp.floor(p[1] / cell + 0.5)
    k = wp.floor(p[2] / cell + 0.5)
    t = 0.5 + 0.17 * (k + 0.5 * i - 0.5 * j)
    teal = wp.vec3(0.0, 0.16, 0.22)
    cream = wp.vec3(0.62, 0.40, 0.18)
    coral = wp.vec3(0.58, 0.035, 0.03)
    low = wp.clamp(2.0 * t, 0.0, 1.0)
    high = wp.clamp(2.0 * t - 1.0, 0.0, 1.0)
    colour = (teal * (1.0 - low) + cream * low) * (1.0 - high) + coral * high
    look = wp.abs(wp.dot(n, d))
    m = Material()
    m.colour = colour * 0.62
    m.metal = 0.0
    m.rough = 0.02
    m.gloss = 0.09
    m.glow = colour * (0.04 + 0.10 * (1.0 - look))
    return m


def breathe():
    kernel = lit_kernel(block_field, enamel)
    for angle, azimuth in ((0.0, -58), (20.0, -52), (42.0, -45), (60.0, -36)):
        a = math.radians(angle)
        # half the space a turned cube takes up along an axis
        half = 0.25 * sum(
            abs(x)
            for x in (
                (1 + 2 * math.cos(a)) / 3,
                (1 - math.cos(a)) / 3 + math.sin(a) / math.sqrt(3),
                (1 - math.cos(a)) / 3 - math.sin(a) / math.sqrt(3),
            )
        )
        z = math.radians(azimuth)
        light = studio(
            key=(-0.25, -0.75, 0.85),
            key_colour=(1.0, 0.94, 0.86),
            rim_colour=(0.9, 0.45, 0.55),
            sky=(0.22, 0.26, 0.34),
            back=(0.030, 0.020, 0.032),
            softness=10.0,
            bounces=2,
            a=a,
            b=half + 0.0015,
        )
        view = camera((11.5 * math.cos(z), 11.5 * math.sin(z), 6.9), (0, 0, 0), 0.36)
        yield kernel, (view, light), {}


# --- January 16: a wormhole -----------------------------------------------------------


@wp.func
def star_layer(d: wp.vec3, cells: float, state: wp.uint32, spread: float):
    """Stars scattered on the sky sphere, `cells` across."""
    q = d * cells
    total = wp.vec3(0.0, 0.0, 0.0)
    base = wp.vec3(wp.floor(q[0]), wp.floor(q[1]), wp.floor(q[2]))
    for a in range(2):
        for b in range(2):
            for c in range(2):
                i = wp.int32(base[0] + wp.floor(q[0] - base[0] + 0.5)) - a
                j = wp.int32(base[1] + wp.floor(q[1] - base[1] + 0.5)) - b
                k = wp.int32(base[2] + wp.floor(q[2] - base[2] + 0.5)) - c
                r = wp.rand_init(wp.int32(state), i * 7919 + j * 104729 + k * 1299709)
                at = wp.vec3(
                    float(i) + wp.randf(r),
                    float(j) + wp.randf(r),
                    float(k) + wp.randf(r),
                )
                light = wp.randf(r)
                tint = wp.randf(r)
                away = wp.length(q - at)
                shine = wp.pow(light, 9.0) * wp.exp(-away * away * spread)
                total += shine * (
                    wp.vec3(1.0, 0.78, 0.58) * tint
                    + wp.vec3(0.62, 0.80, 1.0) * (1.0 - tint)
                )
    return total


@wp.func
def sky_here(d: wp.vec3, state: wp.uint32):
    """Our side: cold blue stars and a faint band of dust."""
    band = wp.dot(d, wp.normalize(wp.vec3(0.35, 0.25, 0.9)))
    dust = noise3(d * 2.6, state)
    haze = wp.exp(-9.0 * (band + 0.16 * dust) * (band + 0.16 * dust))
    lanes = wp.clamp(
        0.6 + 1.1 * noise3(d * 6.0 + wp.vec3(4.0, 1.0, 2.0), state), 0.0, 1.0
    )
    out = wp.vec3(0.006, 0.012, 0.032) + wp.vec3(0.05, 0.11, 0.26) * haze * lanes
    out += (
        star_layer(d, 26.0, state, 260.0) * 7.0 + star_layer(d, 70.0, state, 60.0) * 1.6
    )
    return out


@wp.func
def sky_there(d: wp.vec3, state: wp.uint32):
    """The far side: a spiral galaxy in gold over rose-coloured gas."""
    gas = wp.clamp(0.45 + 0.9 * noise3(d * 2.1, state), 0.0, 1.5)
    veil = wp.clamp(
        0.5 + 1.2 * noise3(d * 4.5 + wp.vec3(9.0, 2.0, 5.0), state), 0.0, 1.5
    )
    out = (
        wp.vec3(0.030, 0.008, 0.022)
        + wp.vec3(0.34, 0.07, 0.13) * gas * gas * veil * 0.55
    )
    out += wp.vec3(0.10, 0.05, 0.22) * (1.0 - wp.min(gas, 1.0)) * 0.35
    g = wp.normalize(wp.vec3(0.10, 1.0, 0.16))
    e1 = wp.normalize(wp.cross(g, wp.vec3(0.5, 0.0, 0.86)))
    e2 = wp.cross(e1, g)
    z = wp.max(wp.dot(d, g), 0.0)
    if z > 0.2:
        u = wp.dot(d, e1) / z
        v = wp.dot(d, e2) / z * 2.3  # seen at a slant
        r = wp.sqrt(u * u + v * v) + 1e-4
        arms = wp.cos(2.0 * wp.atan2(v, u) - 5.2 * wp.log(r) + 0.8 * gas)
        disc = wp.exp(-3.4 * r) * (0.55 + 0.75 * arms * wp.min(r * 7.0, 1.0))
        out += wp.vec3(1.0, 0.62, 0.30) * 1.5 * wp.max(disc, 0.0) * (0.55 + 0.6 * veil)
        out += wp.vec3(1.0, 0.86, 0.62) * 2.6 * wp.exp(-22.0 * r)
    out += star_layer(d, 24.0, state + wp.uint32(7), 260.0) * 6.0
    return out + star_layer(d, 66.0, state + wp.uint32(3), 60.0) * 1.6


@wp.kernel(module="unique")
def wormhole_kernel(
    image: wp.array2d(dtype=wp.vec3), view: View, place: float, samples: int, seed: int
):
    """
    Light in Ellis's wormhole, r^2 = 1 + l^2: l runs from our side (positive) through the
    throat at 0 to the other side. The camera sits at l = place on the y axis; a ray keeps
    to its own plane, so it is two numbers to follow: l and the angle turned.
    """
    y, x = wp.tid()
    state = wp.rand_init(11)
    out_axis = wp.vec3(0.0, -1.0, 0.0)  # from the wormhole to the camera
    total = wp.vec3(0.0, 0.0, 0.0)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        o, d = primary(
            view,
            float(x) + u,
            float(y) + v,
            float(image.shape[1]),
            float(image.shape[0]),
        )
        radial = wp.dot(d, out_axis)
        across = d - radial * out_axis
        sideways = wp.length(across)
        t_axis = across / wp.max(sideways, 1e-6)
        l = float(place)
        p = float(radial)
        b = sideways * wp.sqrt(1.0 + l * l)
        angle = float(0.0)
        for _ in range(700):
            r2 = 1.0 + l * l
            h = 0.035 * wp.sqrt(r2)
            p += 0.5 * h * b * b * l / (r2 * r2)
            l += h * p
            r2 = 1.0 + l * l
            angle += h * b / r2
            p += 0.5 * h * b * b * l / (r2 * r2)
            if wp.abs(l) > 60.0:
                break
        r = wp.sqrt(1.0 + l * l)
        c = wp.cos(angle)
        s = wp.sin(angle)
        outward = c * out_axis + s * t_axis
        round_ = c * t_axis - s * out_axis
        away = wp.normalize(wp.abs(p) * outward + (b / r) * round_)
        if l > 0.0:
            total += wp.min(sky_here(away, state), wp.vec3(4.0, 4.0, 4.0))
        else:
            # straight through comes out straight ahead
            away = away - 2.0 * wp.dot(away, out_axis) * out_axis
            total += wp.min(sky_there(away, state), wp.vec3(4.0, 4.0, 4.0))
    image[y, x] = total / float(samples)


def wormhole():
    for place, lens, aim in (
        (6.5, 0.42, (0.0, 1.0, 0.0)),
        (2.3, 0.55, (0.03, 1.0, 0.02)),
        (0.25, 0.95, (0.05, 1.0, 0.05)),
        (-4.0, 0.60, (0.10, 1.0, 0.16)),
    ):
        yield wormhole_kernel, (camera((0, 0, 0), aim, lens), place), {"bloom": 0.25}


# --- January 25: a mirrored room in curved space ------------------------------------------

PHI = (1 + math.sqrt(5)) / 2


def dodecahedron():
    """
    The twelve walls of the right-angled dodecahedron of hyperbolic space, as spacelike unit
    vectors (x, y, z | time): eight such rooms meet round every corner without a gap.
    """
    u = []
    for a in (-1, 1):
        for b in (-PHI, PHI):
            u += [(0, a, b), (a, b, 0), (b, 0, a)]
    u = np.array([unit(v) for v in u])
    a = 1 / math.sqrt(1 - 1 / math.sqrt(5))
    return np.concatenate([a * u, np.full((12, 1), a / 5**0.25)], 1)


@wp.func
def lorentz(a: wp.vec4, b: wp.vec4):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] - a[3] * b[3]


@wp.kernel(module="unique")
def room_kernel(
    image: wp.array2d(dtype=wp.vec3),
    frame: wp.array(dtype=wp.vec4),
    walls: wp.array(dtype=wp.vec4),
    lens: float,
    mirror: float,
    samples: int,
    seed: int,
):
    """Straight lines of hyperbolic space bouncing between twelve dark mirrors."""
    y, x = wp.tid()
    half = 0.5 * float(image.shape[0])
    total = wp.vec3(0.0, 0.0, 0.0)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        px = (float(x) + u - 0.5 * float(image.shape[1])) / half * lens
        py = (half - float(y) - v) / half * lens
        size = 1.0 / wp.sqrt(1.0 + px * px + py * py)
        o = frame[0]
        d = (frame[1] + px * frame[2] + py * frame[3]) * size
        through = float(1.0)
        gone = float(0.0)
        out = wp.vec3(0.0, 0.0, 0.0)
        last = int(-1)
        for _ in range(26):
            best = float(1e9)
            wall = int(-1)
            for i in range(12):
                toward = lorentz(d, walls[i])
                if i != last and toward > 1e-6:
                    t = -lorentz(o, walls[i]) / toward
                    if t > -1e-4 and t < best:
                        best = t
                        wall = i
            if wall < 0 or best >= 0.99999:
                break
            best = wp.max(best, 0.0)
            length = 0.5 * wp.log((1.0 + best) / (1.0 - best))
            c = 1.0 / wp.sqrt(1.0 - best * best)
            s = best * c
            p = c * o + s * d
            d = s * o + c * d
            o = p
            gone += length
            n = walls[wall]
            facing = lorentz(d, n)
            edge = float(1e9)
            other = int(0)
            for i in range(12):
                if i != wall:
                    gap = -lorentz(p, walls[i])
                    if gap < edge:
                        edge = gap
                        other = i
            fade = wp.exp(-0.36 * gone)
            tone = float((wall * 5 + other * 5) % 12) / 12.0
            warm = wp.vec3(1.0, 0.36, 0.10)
            cool = wp.vec3(0.10, 0.62, 1.0)
            neon = warm * (1.0 - tone) + cool * tone
            thin = 0.018 + 0.0018 * gone
            bar = wp.exp(-(edge / thin) * (edge / thin))
            halo = 0.055 * wp.exp(-edge * 7.0)
            out += through * fade * neon * (2.6 * bar + halo)
            out += through * fade * wp.vec3(0.010, 0.014, 0.030) * (1.0 - facing * 0.6)
            glance = wp.pow(1.0 - wp.min(facing, 1.0), 5.0)
            through = through * (mirror + (0.97 - mirror) * glance) * (1.0 - 0.9 * bar)
            if through * fade < 0.008:
                break
            d = d - 2.0 * facing * n
            # float error must not push the ray off the hyperboloid
            o = o / wp.sqrt(wp.max(-lorentz(o, o), 1e-6))
            d = d + lorentz(d, o) * o
            d = d / wp.sqrt(wp.max(lorentz(d, d), 1e-6))
            last = wall
        total += wp.min(out, wp.vec3(4.0, 4.0, 4.0))
    image[y, x] = total / float(samples)


def mirrors():
    walls = None
    for where, aim, lens, mirror in (
        ((0.0, -0.42, 0.05), (0.15, 1.0, 0.0), 0.95, 0.02),
        ((0.05, -0.36, 0.05), (0.2, 1.0, 0.08), 0.95, 0.38),
        ((0.12, -0.20, 0.05), (0.32, 1.0, 0.20), 0.95, 0.80),
        ((0.20, 0.10, 0.08), (0.75, 0.8, 0.45), 0.80, 0.86),
    ):
        if walls is None:
            wp.init()
            walls = wp.array(
                dodecahedron().astype(np.float32), dtype=wp.vec4, device="cuda"
            )
        # carry a camera from the middle of the room to `where` by a boost
        r = np.linalg.norm(where)
        way = np.asarray(where) / r
        boost = np.eye(4)
        boost[:3, :3] += (math.cosh(r) - 1) * np.outer(way, way)
        boost[:3, 3] = boost[3, :3] = math.sinh(r) * way
        boost[3, 3] = math.cosh(r)
        f = unit(aim)
        right = unit(np.cross(f, (0.1, 0, 1)))
        rows = [(0, 0, 0, 1), (*f, 0), (*right, 0), (*np.cross(right, f), 0)]
        frame = wp.array(
            (np.array(rows) @ boost.T).astype(np.float32), dtype=wp.vec4, device="cuda"
        )
        yield room_kernel, (frame, walls, lens, mirror), {"bloom": 0.35}


# --- January 31: a soap film on a knot ----------------------------------------------------


@wp.func
def knot_value(p: wp.vec3):
    """
    z^3 + w^2 on the 3-sphere, seen in ordinary space by stereographic projection. It is
    zero on a trefoil knot, and each value of its angle is a smooth surface spanning it.
    """
    r2 = wp.dot(p, p)
    k = 1.0 / (1.0 + r2)
    a = 2.0 * p[0] * k
    b = 2.0 * p[1] * k
    c = 2.0 * p[2] * k
    e = (1.0 - r2) * k
    re = a * a * a - 3.0 * a * b * b + c * c - e * e
    im = 3.0 * a * a * b - b * b * b + 2.0 * c * e
    return wp.vec2(re, im)


@wp.func
def knot_gap(p: wp.vec3):
    """About the distance to the knot."""
    f = knot_value(p)
    h = 0.002
    gx = (knot_value(p + wp.vec3(h, 0.0, 0.0)) - f) / h
    gy = (knot_value(p + wp.vec3(0.0, h, 0.0)) - f) / h
    gz = (knot_value(p + wp.vec3(0.0, 0.0, h)) - f) / h
    steep = wp.sqrt(0.5 * (wp.dot(gx, gx) + wp.dot(gy, gy) + wp.dot(gz, gz)))
    return wp.length(f) / wp.max(steep, 1e-4)


@wp.func
def page(p: wp.vec3, turn: wp.vec2):
    """Re, Im of the knot's function turned so that the film is Im = 0, Re > 0."""
    f = knot_value(p)
    return wp.vec2(f[0] * turn[0] + f[1] * turn[1], f[1] * turn[0] - f[0] * turn[1])


@wp.func
def film_ray(o: wp.vec3, d: wp.vec3, turn: wp.vec2, s: Studio, radius: float):
    """Light along a ray through the film and its wire, and what share of it gets past."""
    out = wp.vec3(0.0, 0.0, 0.0)
    through = float(1.0)
    b = wp.dot(o, d)
    q = b * b - wp.dot(o, o) + radius * radius
    if q > 0.0:
        t = wp.max(-b - wp.sqrt(q), 0.0)
        end = -b + wp.sqrt(q)
        before = page(o + t * d, turn)
        for _ in range(420):
            p = o + t * d
            gap = knot_gap(p)
            if gap < 0.046:
                e = 0.004
                n = wp.normalize(
                    wp.vec3(
                        knot_gap(p + wp.vec3(e, 0.0, 0.0))
                        - knot_gap(p - wp.vec3(e, 0.0, 0.0)),
                        knot_gap(p + wp.vec3(0.0, e, 0.0))
                        - knot_gap(p - wp.vec3(0.0, e, 0.0)),
                        knot_gap(p + wp.vec3(0.0, 0.0, e))
                        - knot_gap(p - wp.vec3(0.0, 0.0, e)),
                    )
                )
                r = d - 2.0 * wp.dot(d, n) * n
                metal = wp.cw_mul(wp.vec3(1.0, 0.72, 0.40), studio_light(r, s))
                out += through * (metal * 1.1 + wp.vec3(0.10, 0.06, 0.03))
                through = 0.0
                break
            step = wp.clamp(0.45 * gap, 0.006, 0.045)
            t += step
            if t > end:
                break
            now = page(o + t * d, turn)
            if before[1] * now[1] < 0.0 and before[0] + now[0] > 0.0:
                u = t - step * now[1] / (now[1] - before[1])
                h = o + u * d
                e = 0.003
                n = wp.normalize(
                    wp.vec3(
                        page(h + wp.vec3(e, 0.0, 0.0), turn)[1]
                        - page(h - wp.vec3(e, 0.0, 0.0), turn)[1],
                        page(h + wp.vec3(0.0, e, 0.0), turn)[1]
                        - page(h - wp.vec3(0.0, e, 0.0), turn)[1],
                        page(h + wp.vec3(0.0, 0.0, e), turn)[1]
                        - page(h - wp.vec3(0.0, 0.0, e), turn)[1],
                    )
                )
                if wp.dot(n, d) > 0.0:
                    n = -n
                look = -wp.dot(n, d)
                glance = wp.pow(1.0 - look, 3.0)
                thick = (
                    0.75
                    + 0.55 * look
                    - 0.28 * h[2]
                    + 0.10 * wp.sin(3.0 * h[0] + 2.0 * h[1])
                )
                colour = spectrum(thick)
                r = d + 2.0 * look * n
                cover = 0.20 + 0.65 * glance
                lit = wp.cw_mul(colour, studio_light(r, s)) * 2.0
                lit += wp.cw_mul(colour, s.sky * 0.9 + s.rim_colour * 0.25)
                out += through * cover * lit
                through = through * (1.0 - 0.75 * cover)
                if through < 0.03:
                    break
            before = now
    return wp.vec4(out[0], out[1], out[2], through)


@wp.kernel(module="unique")
def film_kernel(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    s: Studio,
    turn: wp.vec2,
    lift: float,
    samples: int,
    seed: int,
):
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    up = wp.vec3(0.0, 0.0, lift)  # how high the knot hangs over the water, z = 0
    total = wp.vec3(0.0, 0.0, 0.0)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        o, d = primary(view, float(x) + u, float(y) + v, width, height)
        behind = backdrop(float(x) + u, float(y) + v, width, height, s)
        water = float(1e9)
        if d[2] < -1e-4:
            water = -o[2] / d[2]
        seen = film_ray(o - up, d, turn, s, 2.75)
        # what is under the surface stays hidden: cut the knot at the water line
        if water < 1e8:
            p = o + water * d
            away = wp.sqrt(p[0] * p[0] + p[1] * p[1])
            n = wp.normalize(
                wp.vec3(
                    0.020 * wp.sin(7.0 * p[0] + 2.0 * p[1]),
                    0.016 * wp.sin(8.0 * p[1] - 3.0 * p[0]),
                    1.0,
                )
            )
            r = d - 2.0 * wp.dot(d, n) * n
            twin = film_ray(p - up, r, turn, s, 2.75)
            glance = 0.10 + 0.9 * wp.pow(1.0 - wp.abs(wp.dot(d, n)), 4.0)
            mirror = wp.vec3(twin[0], twin[1], twin[2]) + twin[3] * (
                studio_light(r, s) * 0.25 + behind
            )
            behind = mirror * glance * wp.exp(-0.02 * away * away) + behind * 0.25
        c = wp.vec3(seen[0], seen[1], seen[2]) + seen[3] * behind
        total += wp.min(c, wp.vec3(4.0, 4.0, 4.0))
    image[y, x] = total / float(samples)


def film():
    for angle, azimuth, height, distance in (
        (-60, -90, 24, 9.5),
        (-10, -66, 28, 9.2),
        (48, -40, 34, 8.8),
        (74, -16, 40, 7.6),
    ):
        a, h = math.radians(azimuth), math.radians(height)
        eye = distance * np.array(
            [math.cos(h) * math.cos(a), math.cos(h) * math.sin(a), math.sin(h)]
        )
        light = studio(
            key=(-0.5, -0.4, 0.8),
            rim=(0.8, 0.6, 0.3),
            rim_colour=(0.45, 0.55, 1.0),
            sky=(0.34, 0.42, 0.60),
            back=(0.008, 0.022, 0.030),
        )
        turn = wp.vec2(math.cos(math.radians(angle)), math.sin(math.radians(angle)))
        view = camera(eye + [0, 0, 2.1], (0, 0, 2.1), 0.46)
        yield film_kernel, (view, light, turn, 2.35), {"bloom": 0.25}


# --- February 6: the oloid ------------------------------------------------------------------


def oloid(count=240):
    """
    The hull of two circles of radius 1, each through the other's centre, crossing at right
    angles. Its skin is made of straight lines: line k joins A[k] on one circle to B[k] on
    the other, and touches the ground along its whole length. Returns both ends of every
    line, in rolling order, and the outward normal along it.
    """
    limit = 2 * math.pi / 3
    t = np.linspace(-limit, limit, count)
    c = np.clip(np.cos(t), -0.5, 1)
    a = np.stack([np.sin(t), -0.5 - np.cos(t), np.zeros(count)], 1)
    b = np.stack(
        [
            np.zeros(count),
            0.5 - c / (1 + c),
            np.sqrt(np.clip(1 + 2 * c, 0, None)) / (1 + c),
        ],
        1,
    )
    low = b * [1, 1, -1]
    a = np.concatenate([a, a[::-1]])
    b = np.concatenate([b, low[::-1]])
    tangent = np.stack(
        [np.cos(np.r_[t, t[::-1]]), np.sin(np.r_[t, t[::-1]]), np.zeros(2 * count)], 1
    )
    n = np.cross(tangent, b - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    n *= np.sign((n * (a + b)).sum(1, keepdims=True) + 1e-12)
    return a, b, n


def unroll(a, b, turns):
    """The same lines laid flat on the ground one after another, as rolling prints them."""
    flat_a, flat_b = [np.zeros(2)], [np.array([np.linalg.norm(b[0] - a[0]), 0.0])]
    order = np.tile(np.arange(len(a)), turns)

    def corner(p, q, rp, rq):
        """The point at distances rp, rq from p, q, on the left of p -> q."""
        line = q - p
        size = np.linalg.norm(line)
        along = (rp**2 - rq**2 + size**2) / (2 * size)
        off = math.sqrt(max(rp**2 - along**2, 0.0))
        e = line / size
        return p + along * e + off * np.array([-e[1], e[0]])

    for i, j in zip(order[:-1], order[1:]):
        pa, pb = flat_a[-1], flat_b[-1]
        na = corner(pa, pb, np.linalg.norm(a[j] - a[i]), np.linalg.norm(a[j] - b[i]))
        nb = corner(na, pb, np.linalg.norm(b[j] - a[j]), np.linalg.norm(b[j] - b[i]))
        flat_a.append(na)
        flat_b.append(nb)
    return np.array(flat_a), np.array(flat_b), order


@wp.kernel(module="unique")
def sand_kernel(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    s: Studio,
    mesh: wp.uint64,
    normals: wp.array(dtype=wp.vec3),
    sand: wp.array2d(dtype=float),
    corner: wp.vec2,
    scale: float,
    samples: int,
    seed: int,
):
    """A steel solid (mesh) on a bed of sand (a height map), with soft light and mirrors."""
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    rng = wp.rand_init(seed, y * image.shape[1] + x)
    shift = wp.randf(rng)
    state = wp.rand_init(5)
    m = wp.mesh_get(mesh)
    total = wp.vec3(0.0, 0.0, 0.0)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        o, d = primary(view, float(x) + u, float(y) + v, width, height)
        through = wp.vec3(1.0, 1.0, 1.0)
        out = wp.vec3(0.0, 0.0, 0.0)
        for bounce in range(4):
            ground = float(1e9)
            if d[2] < -1e-4:
                ground = -o[2] / d[2]
            hit = wp.mesh_query_ray(mesh, o, d, wp.min(ground, 60.0))
            if hit.result:
                i0 = m.indices[3 * hit.face]
                i1 = m.indices[3 * hit.face + 1]
                i2 = m.indices[3 * hit.face + 2]
                n = wp.normalize(
                    hit.u * normals[i0]
                    + hit.v * normals[i1]
                    + (1.0 - hit.u - hit.v) * normals[i2]
                )
                if wp.dot(n, d) > 0.0:
                    n = -n
                p = o + hit.t * d
                look = -wp.dot(n, d)
                steel = wp.vec3(0.80, 0.84, 0.90)
                glance = wp.pow(1.0 - look, 5.0)
                through = wp.cw_mul(
                    through, steel + (wp.vec3(1.0, 1.0, 1.0) - steel) * glance
                )
                d = wp.normalize(d + 2.0 * look * n)
                o = p + 0.002 * n
                continue
            if ground > 1e8:
                if bounce == 0:
                    out += backdrop(float(x) + u, float(y) + v, width, height, s)
                else:
                    out += wp.cw_mul(through, studio_light(d, s))
                break
            p = o + ground * d
            gx = (p[0] - corner[0]) * scale
            gy = (p[1] - corner[1]) * scale
            slope = wp.vec2(0.0, 0.0)
            dent = float(0.0)
            if (
                gx > 2.0
                and gy > 2.0
                and gx < float(sand.shape[1]) - 3.0
                and gy < float(sand.shape[0]) - 3.0
            ):
                i = wp.int32(gx)
                j = wp.int32(gy)
                fx = gx - float(i)
                fy = gy - float(j)
                h00 = sand[j, i]
                h10 = sand[j, i + 1]
                h01 = sand[j + 1, i]
                h11 = sand[j + 1, i + 1]
                slope = wp.vec2(
                    ((h10 - h00) * (1.0 - fy) + (h11 - h01) * fy) * scale,
                    ((h01 - h00) * (1.0 - fx) + (h11 - h10) * fx) * scale,
                )
                dent = h00
            grain = wp.vec2(
                wp.noise(state, wp.vec3(p[0] * 55.0, p[1] * 55.0, 0.3)),
                wp.noise(state, wp.vec3(p[0] * 55.0, p[1] * 55.0, 7.7)),
            )
            dune = 0.06 * wp.cos(
                2.2 * p[0]
                + 0.9 * p[1]
                + 1.5 * wp.noise(state, wp.vec3(p[0] * 0.5, p[1] * 0.5, 2.0))
            )
            n = wp.normalize(
                wp.vec3(
                    -slope[0] - dune - 0.20 * grain[0], -slope[1] - 0.20 * grain[1], 1.0
                )
            )
            turn = 2.3999632 * float(k) + 6.2831853 * shift
            wide = 0.10 * wp.sqrt(u)
            key = wp.normalize(
                s.key + wp.vec3(wide * wp.cos(turn), wide * wp.sin(turn), 0.0)
            )
            lit = 1.0
            if wp.mesh_query_ray(mesh, p + wp.vec3(0.0, 0.0, 0.002), key, 20.0).result:
                lit = 0.0
            # how much sky the solid hides from this patch of sand
            near = wp.mesh_query_point_no_sign(mesh, p, 1.2)
            hidden = 1.0
            if near.result:
                at = wp.mesh_eval_position(mesh, near.face, near.u, near.v)
                hidden = wp.clamp(0.25 + 1.1 * wp.length(at - p), 0.0, 1.0)
            colour = wp.vec3(0.56, 0.38, 0.23) * (1.0 + 0.16 * (grain[0] + grain[1]))
            light = (
                s.key_colour * 2.5 * wp.max(wp.dot(n, key), 0.0) * lit + s.sky * hidden
            )
            light += s.rim_colour * 0.5 * wp.max(wp.dot(n, s.rim), 0.0) * hidden
            fade = wp.exp(-s.fog * ground)
            out += wp.cw_mul(
                through, wp.cw_mul(colour, light) * fade + s.back * (1.0 - fade)
            )
            break
        total += wp.min(out, wp.vec3(4.0, 4.0, 4.0))
    image[y, x] = total / float(samples)


def rolling():
    wp.init()
    a, b, n = oloid()
    flat_a, flat_b, order = unroll(a, b, 2)
    # straighten the trail: its overall direction becomes x
    way = flat_a[len(a)] - flat_a[0]
    c, s_ = way / np.linalg.norm(way)
    flat_a, flat_b = [
        (f - flat_a[0]) @ np.array([[c, -s_], [s_, c]]) for f in (flat_a, flat_b)
    ]
    size, scale = 2048, 2048 / 20.0
    corner = np.array([-5.0, -10.0])
    step = 2 * np.arange(len(a) - 1)[:, None]
    faces = np.concatenate([step + [0, 1, 3], step + [0, 3, 2]]).astype(np.int32)
    for part, back, lens in (
        (0.05, (-3.0, -5.6, 2.6), 0.40),
        (0.37, (-3.6, -6.2, 3.8), 0.46),
        (0.60, (-4.6, -6.0, 5.4), 0.50),
        (0.90, (-5.2, -5.4, 8.6), 0.56),
    ):
        k = int(part * (len(order) - 1))
        i = order[k]
        # stand the solid on line k: its ends on the printed line, its normal straight down
        along = unit(b[i] - a[i])
        body = np.stack([along, n[i], np.cross(along, n[i])], 1)
        line = np.append(flat_b[k] - flat_a[k], 0.0)
        aim = np.append((flat_a[k] + flat_b[k]) / 2, 0.45) - [
            0.55 * part * 2.6,
            0.0,
            0.0,
        ]
        line = unit(line)
        world = np.stack([line, (0, 0, -1), np.cross(line, (0, 0, -1))], 1)
        turn = world @ body.T
        put = lambda p: (p - a[i]) @ turn.T + np.append(flat_a[k], 0.0)
        points = np.stack([put(a), put(b)], 1).reshape(-1, 3)
        facing = np.repeat(n @ turn.T, 2, axis=0)
        mesh = wp.Mesh(
            points=wp.array(points.astype(np.float32), dtype=wp.vec3, device="cuda"),
            indices=wp.array(faces.ravel(), dtype=wp.int32, device="cuda"),
        )
        # the print so far: pressed flat, with a low wall pushed up around it
        mask = np.zeros((size, size), np.uint8)
        quads = [
            np.array([flat_a[j], flat_b[j], flat_b[j + 1], flat_a[j + 1]])
            for j in range(k)
        ]
        for q in quads:
            cv2.fillConvexPoly(
                mask,
                np.round((q - corner) * scale * 16).astype(np.int32),
                1,
                cv2.LINE_8,
                4,
            )
        soft = gaussian_filter(mask.astype(np.float32), 2.2)
        bed = (
            -0.055 * soft
            + 0.030
            * np.clip(gaussian_filter(mask.astype(np.float32), 6.0) - soft, 0, 1)
            * 2
        )
        for j in range(0, k, 12):  # the lines it stood on, faintly
            p, q = [
                np.round((f[j] - corner) * scale * 16).astype(int)
                for f in (flat_a, flat_b)
            ]
            ridge = np.zeros((size, size), np.uint8) if j == 0 else ridge
            cv2.line(
                ridge, tuple(map(int, p)), tuple(map(int, q)), 255, 1, cv2.LINE_AA, 4
            )
        if k:
            bed = bed + 0.010 * gaussian_filter(ridge.astype(np.float32) / 255, 1.2)
        light = studio(
            key=(-0.75, 0.35, 0.50),
            rim=(0.7, -0.5, 0.3),
            key_colour=(1.0, 0.80, 0.58),
            rim_colour=(0.35, 0.50, 1.0),
            sky=(0.20, 0.28, 0.46),
            ground=(0.20, 0.13, 0.08),
            back=(0.055, 0.050, 0.070),
            fog=0.018,
        )
        inputs = (
            camera(aim + back, aim, lens),
            light,
            mesh.id,
            wp.array(facing.astype(np.float32), dtype=wp.vec3, device="cuda"),
            wp.array(bed.astype(np.float32), dtype=float, device="cuda"),
            wp.vec2(*corner),
            float(scale),
        )
        yield sand_kernel, inputs, {}
        del mesh


SCENES = {
    "triangle": (triangle, "Impossible triangle"),
    "magnet": (magnet, "Magnet liquid"),
    "wormhole": (wormhole, "Wormhole"),
    "mazes": (mazes, "Two mazes"),
    "pins": (pins, "Ten thousand pins"),
    "mirrors": (mirrors, "Mirrored room"),
    "cathedral": (cathedral, "Inside an equation"),
    "film": (film, "Knotted soap film"),
    "breathe": (breathe, "Breathing block"),
    "rolling": (rolling, "Rolling oloid"),
}


def shots(name, width=WIDTH, height=HEIGHT):
    """The four finished frames of an idea, as RGB tensors 0..255."""
    canvas = Canvas(width, height)
    for i, (kernel, inputs, finish) in enumerate(SCENES[name][0]()):
        canvas.draw(kernel, *inputs, SAMPLES, i)
        yield canvas.finish(i, **finish)


def generate(settings: ImageProcessingSettings = None):
    """
    Renders every scene's four moments at 1080x1920 into outputs/<name>/frames/ and joins
    them in matrix.png: one column per idea, one row per moment, titles above.
    """
    settings = settings or ImageProcessingSettings(1)
    folder = settings.output_path / settings.filename
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    w, h, gap, top = 360, 640, 10, 92
    sheet = np.full((top + 4 * (h + gap), 10 * (w + gap) + gap, 3), 12, np.uint8)
    for column, (name, (_, title)) in enumerate(SCENES.items()):
        left = gap + column * (w + gap)
        for row, frame in enumerate(shots(name)):
            image = frame.flip(-1).byte().cpu().numpy()
            cv2.imwrite(
                str(folder / "frames" / f"{column + 1:02d}_{name}_{row + 1}.png"), image
            )
            small = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
            y = top + row * (h + gap)
            sheet[y : y + h, left : left + w] = small
        text = title.replace(" ", r"\ ")
        mask = latex_mask(rf"$\mathrm{{{column + 1}.\ {text}}}$", 34)
        x = left + (w - mask.shape[1]) // 2
        y = (top - mask.shape[0]) // 2
        sheet[y : y + mask.shape[0], x : x + mask.shape[1]] += (
            mask[..., None] * 230
        ).astype(np.uint8)
        logger.info(f"{title}: done")
    cv2.imwrite(str(folder / "matrix.png"), sheet)
    gc.collect()


if __name__ == "__main__":
    generate()
