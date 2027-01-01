"""
Falling Through a Wormhole

A wormhole would not look like a hole. It would look like a ball, and inside the ball you
would see another sky. Here we fall straight in, come out beside a golden spiral galaxy, then
turn round and see our own blue stars held in a sphere behind us.

Every ray of light in this picture is bent by the same curved space: the Ellis wormhole, a
solution of Einstein's equations published by Homer Ellis in 1973. That bending wraps the
stars around the edge in arcs, and squeezes a whole sky into the disc.

Nobody has ever observed a wormhole. The equations allow one, but holding it open would take
a kind of negative energy that we have never found in the amounts needed. The skies here are
invented. The bending of the light is computed.

Listen: an ambient chord that swells each time we pass through the throat of the wormhole.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#wormhole #generalrelativity #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import torch
import warp as wp
from scipy.interpolate import CubicSpline

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import Canvas, View, camera, unit
from common.video import FPS, HEIGHT, WIDTH, frame_count, render_frames

HOOK = "Falling through\na wormhole"
HOOK_Y = 236
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 1.2
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 6  # rays per pixel where the sky is squeezed; elsewhere one is exact enough
SHUTTER = 0.5  # of a frame, for the streaks of stars when the camera turns

# --- The fall ---------------------------------------------------------------------
# (seconds, l): the distance walked from the throat, whose radius is 1. Positive is our side.
FALL = (
    (0.0, 5.6),
    (2.0, 4.1),
    (3.6, 2.05),
    (4.6, 0.85),
    (5.3, 0.0),
    (6.1, -1.15),
    (7.4, -3.6),
    (9.2, -8.0),
    (10.6, -7.4),
    (11.7, -4.2),
    (12.5, -1.3),
    (13.1, 0.0),
    (13.8, 1.7),
    (14.5, 4.6),
)
# Seconds: the two half turns, to look back at the wormhole and, at home, to face it again
TURNS = ((8.7, 11.0), (12.55, 15.15))
LENS = (  # (seconds, tan of half the vertical field of view): wide in the throat
    (0.0, 0.44),
    (2.5, 0.46),
    (5.2, 0.82),
    (7.5, 0.66),
    (9.2, 0.56),
    (10.8, 0.52),
    (12.9, 0.80),
    (14.3, 0.58),
)

# --- The far side -----------------------------------------------------------------
GALAXY_AWAY = 25.0  # distance of the galaxy from the throat, in throat radii
GALAXY_SIZE = 34.0  # the radius at which its arms end
GALAXY_AT = (0.05, 1.0, 0.085)  # its direction
GALAXY_NORMAL = (0.42, -0.50, 0.76)  # the way its disc faces
GALAXY_TEXELS = 4096
GALAXY_SPAN = 1.25  # half the side of its picture, in units of GALAXY_SIZE
LEVELS = 11


# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {
    "drift": ("lydian", 50, "pad", "choir"),
    "abyss": ("minor", 45, "choir", "pad"),
}
SOUND = "drift"
CHORDS = (  # (start, length in seconds, scale degrees)
    (13.0, 3.6, (0, 4, 8, 9)),
    (3.4, 4.8, (-3, 2, 5, 8)),
    (8.0, 2.8, (-2, 3, 4, 8)),
    (10.8, 2.0, (-3, 1, 4, 9)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_BRIGHT = ((0, 0.3), (4.7, 1), (8, 0.75), (9.8, 0.5), (12, 1), (13.6, 0.35))
SOUND_SHIMMER = ((1, 0.1), (4.9, 1), (7, 0.35), (10, 0.3), (12.1, 1), (13.8, 0.15))
SOUND_WEIGHT = ((2, 0.1), (4.9, 1), (7, 0.2), (10, 0.2), (12.1, 1), (14, 0.1))


@wp.struct
class Sky:
    galaxy: wp.array(dtype=wp.vec3h)
    texels: int
    centre: wp.vec3
    normal: wp.vec3
    e1: wp.vec3
    e2: wp.vec3
    size: float
    pixel: float  # angle it spans in the middle of the picture
    span: float
    star_gain: float


@wp.struct
class Ray:
    """Where a ray of light ends up."""

    far: int  # 1 if in the other universe
    away: wp.vec3  # its direction out there
    angle: float  # turned round the wormhole on the way
    impact: float  # above 1 it is turned back at the throat, below 1 it goes through
    offset: wp.vec3  # the point nearest the wormhole on the line it follows


# --- Light in curved space --------------------------------------------------------


@wp.func
def carlson(x0: wp.float64, y0: wp.float64):
    """Carlson's symmetric elliptic integral R_F(x, y, 1)."""
    quarter = wp.float64(0.25)
    x = x0 * wp.float64(1.0)
    y = y0 * wp.float64(1.0)
    z = wp.float64(1.0) * wp.float64(1.0)
    for _ in range(7):
        a = wp.sqrt(x)
        b = wp.sqrt(y)
        c = wp.sqrt(z)
        k = a * b + b * c + c * a
        x = (x + k) * quarter
        y = (y + k) * quarter
        z = (z + k) * quarter
    m = (x + y + z) / wp.float64(3.0)
    dx = wp.float64(1.0) - x / m
    dy = wp.float64(1.0) - y / m
    dz = wp.float64(1.0) - z / m
    e2 = dx * dy - dz * dz
    e3 = dx * dy * dz
    return (wp.float64(1.0) - e2 / wp.float64(10.0) + e3 / wp.float64(14.0)) / wp.sqrt(
        m
    )


@wp.func
def bend(place: float, d: wp.vec3):
    """
    Follow a ray from l = place on the y axis to infinity, in Ellis's wormhole
    r^2 = 1 + l^2. It stays in one plane and turns through an elliptic integral.
    """
    one = wp.float64(1.0)
    two = wp.float64(2.0)
    across = wp.vec3(d[0], 0.0, d[2])
    sine = wp.length(across)
    t_axis = across / wp.max(sine, 1e-7)
    s = wp.min(wp.float64(sine), one)
    l2 = wp.float64(place) * wp.float64(place)
    r2 = one + l2
    b2 = s * s * r2
    turned = s * carlson(wp.max(one - s * s, wp.float64(0.0)), l2 / r2)
    side = 0
    if place < 0.0:
        side = 1
    inward = d[1] * wp.where(place < 0.0, -1.0, 1.0) > 0.0
    if inward:
        zero = wp.float64(0.0)
        tiny = wp.float64(1e-13)
        if b2 < one:
            turned = two * wp.sqrt(b2) * carlson(zero, one - b2 + tiny) - turned
            side = 1 - side
        else:
            turned = two * carlson(zero, one - one / b2 + tiny) - turned
    angle = float(turned)
    flip = wp.where(side == 1, 1.0, -1.0)
    c = wp.cos(angle)
    sn = wp.sin(angle)
    ray = Ray()
    ray.far = side
    ray.angle = angle
    ray.impact = float(wp.sqrt(b2))
    ray.away = wp.vec3(sn * t_axis[0], flip * c, sn * t_axis[2])
    along = wp.vec3(c * t_axis[0], -flip * sn, c * t_axis[2])
    ray.offset = -float(wp.sqrt(b2)) * along
    return ray


# --- Painting ---------------------------------------------------------------------


@wp.func
def clouds(p: wp.vec3, footprint: float, octaves: int, seed: int):
    """Smooth noise, about -1..1; waves finer than the pixel's footprint are left out."""
    state = wp.rand_init(seed)
    total = float(0.0)
    size = float(0.9)
    q = wp.vec3(p[0], p[1], p[2])
    width = float(footprint)
    for _ in range(octaves):
        seen = wp.clamp(1.6 - 2.6 * width, 0.0, 1.0)
        if seen <= 0.0:
            break
        total += seen * size * wp.noise(state, q)
        q = wp.vec3(
            0.80 * q[0] + 0.60 * q[1],
            -0.48 * q[0] + 0.64 * q[1] + 0.60 * q[2],
            0.36 * q[0] - 0.48 * q[1] + 0.80 * q[2],
        ) * 2.07 + wp.vec3(3.1, 1.7, 5.3)
        width = width * 2.07
        size = size * 0.54
    return total


@wp.func
def blob(x: float, y: float, cover: wp.vec3):
    """
    A star seen through the pixel: a Gaussian with covariance (xx, xy, yy) = cover, holding
    a fixed amount of light.
    """
    det = wp.max(cover[0] * cover[2] - cover[1] * cover[1], 1e-20)
    q = (cover[2] * x * x - 2.0 * cover[1] * x * y + cover[0] * y * y) / det
    if q > 16.0:
        return 0.0
    return wp.exp(-0.5 * q) / wp.sqrt(det)


@wp.func
def star_tint(k: float):
    if k < 0.5:
        return wp.vec3(1.0, 0.66 + 0.5 * k, 0.40 + 0.9 * k)
    return wp.vec3(1.30 - 0.9 * k + 0.2, 0.98 - 0.10 * k, 1.1)


@wp.func
def stars(
    d: wp.vec3,
    e1: wp.vec3,
    e2: wp.vec3,
    cover: wp.vec3,
    reach: float,
    cells: float,
    power: float,
    seed: int,
):
    """One star or none per cell of a grid `cells` fine, where it meets the sky sphere."""
    fine = wp.clamp(2.2 - reach * cells * 11.0, 0.0, 1.0)
    total = wp.vec3(0.0, 0.0, 0.0)
    if fine <= 0.0:
        return total
    q = d * cells
    bx = wp.int32(wp.floor(q[0] + 0.5))
    by = wp.int32(wp.floor(q[1] + 0.5))
    bz = wp.int32(wp.floor(q[2] + 0.5))
    for a in range(2):
        for b in range(2):
            for c in range(2):
                i = bx - a
                j = by - b
                k = bz - c
                r = wp.rand_init(seed, i * 7919 + j * 104729 + k * 1299709)
                at = wp.vec3(
                    float(i) + wp.randf(r),
                    float(j) + wp.randf(r),
                    float(k) + wp.randf(r),
                )
                if wp.abs(wp.length(at) - cells) > 0.25:
                    continue
                gap = wp.normalize(at) - d
                g = blob(wp.dot(gap, e1), wp.dot(gap, e2), cover)
                if g > 0.0:
                    light = wp.pow(wp.randf(r), power)
                    total += g * light * star_tint(wp.randf(r))
    return total * fine


@wp.func
def sharp(wide: float):
    """1 where a pixel sees one place in the sky, 0 where it holds a large part of it."""
    return 1.0 - wp.clamp(8.0 * wide - 0.4, 0.0, 1.0)


@wp.func
def sky_here(d: wp.vec3, wide: float):
    """Our side: a cold blue Milky Way, torn by dark lanes."""
    axis = wp.normalize(wp.vec3(0.34, 0.26, 0.90))
    lat = wp.dot(d, axis)
    warp_ = clouds(d * 2.2, 2.2 * wide, 4, 11)
    fine = clouds(d * 5.5 + warp_ * wp.vec3(0.5, 0.2, -0.4), 5.5 * wide, 5, 12)
    wisps = clouds(d * 3.1 + fine * wp.vec3(0.25, 0.3, 0.2), 3.1 * wide, 5, 15)
    y = lat + 0.13 * warp_
    clear = sharp(wide)
    band = 0.35 + (wp.exp(-7.0 * y * y) - 0.35) * clear
    spine = 0.1 + (wp.exp(-60.0 * (y - 0.02) * (y - 0.02)) - 0.1) * clear
    dust = wp.clamp(1.0 - 1.9 * wp.abs(fine + 0.25 * warp_), 0.0, 1.0)
    dust = clear * dust * dust * wp.exp(-22.0 * (y + 0.03) * (y + 0.03))
    light = band * (0.55 + 0.55 * fine + 0.35 * wisps)
    light = wp.max(light, 0.0)
    out = wp.vec3(0.0035, 0.0085, 0.027)
    out += wp.vec3(0.030, 0.082, 0.225) * light
    out += wp.vec3(0.16, 0.27, 0.46) * spine * wp.max(0.45 + 0.8 * fine, 0.0) * 0.55
    veil = wp.max(wisps, 0.0)
    out += wp.vec3(0.020, 0.075, 0.140) * veil * veil
    # a nebula lit by the young stars in it, met while turning round
    off = wp.length(d - wp.normalize(wp.vec3(-1.0, -0.25, 0.10)))
    grain = clouds(d * 13.0 + fine * wp.vec3(1.4, -1.0, 1.2), 13.0 * wide, 6, 16)
    thread = wp.clamp(1.0 - 2.6 * wp.abs(grain), 0.0, 1.0)
    lit = wp.exp(-7.0 * off * off) * wp.max(0.35 + 1.1 * fine + 0.6 * wisps, 0.0)
    lit = clear * lit * (0.72 + 0.40 * thread * thread + 0.5 * grain)
    out += wp.vec3(0.030, 0.20, 0.40) * lit * 0.85
    out += wp.vec3(0.34, 0.52, 0.74) * lit * wp.exp(-30.0 * off * off) * 0.9
    return wp.cw_mul(
        out,
        wp.vec3(wp.exp(-2.2 * dust), wp.exp(-1.8 * dust), wp.exp(-1.35 * dust)),
    )


@wp.func
def gas_there(d: wp.vec3, wide: float):
    """The far side: rose-coloured gas in the dark of a plum sky."""
    bend_ = clouds(d * 1.5 + wp.vec3(4.0, 0.0, 1.0), 1.5 * wide, 3, 21)
    q = d * 2.3 + bend_ * wp.vec3(0.55, -0.35, 0.45)
    gas = wp.clamp(0.40 + 0.95 * clouds(q, 2.3 * wide, 6, 22), 0.0, 1.6)
    veil = clouds(q * 2.4 + wp.vec3(9.0, 2.0, 5.0), 5.5 * wide, 5, 23)
    ridge = wp.clamp(1.0 - 2.4 * wp.abs(veil), 0.0, 1.0)
    off = wp.length(d - wp.normalize(wp.vec3(1.0, -0.1, 0.05)))
    near = sharp(wide) * wp.exp(
        -4.5 * off * off
    )  # the thick of it, met while turning round
    gas = gas * (1.0 + 0.45 * near)
    out = wp.vec3(0.021, 0.007, 0.024)
    out += (
        wp.vec3(0.75, 0.30, 0.16)
        * near
        * near
        * wp.max(0.35 + 0.9 * veil, 0.0)
        * wp.min(gas, 1.3)
        * 0.55
    )
    out += wp.vec3(0.20, 0.036, 0.080) * gas * gas * (0.55 + 0.7 * veil)
    out += wp.vec3(0.34, 0.075, 0.095) * gas * gas * gas * ridge * ridge * 0.42
    cool = wp.max(1.0 - gas, 0.0)
    out += wp.vec3(0.050, 0.022, 0.125) * cool * (0.55 + 0.5 * veil)
    return wp.vec3(wp.max(out[0], 0.004), wp.max(out[1], 0.002), wp.max(out[2], 0.008))


@wp.func
def texel(sky: Sky, level: int, u: float, v: float):
    n = sky.texels >> level
    start = (4 * (sky.texels * sky.texels - n * n)) // 3
    x = (0.5 + 0.5 * u / sky.span) * float(n) - 0.5
    y = (0.5 + 0.5 * v / sky.span) * float(n) - 0.5
    i = wp.int32(wp.floor(x))
    j = wp.int32(wp.floor(y))
    fx = x - float(i)
    fy = y - float(j)
    total = wp.vec3(0.0, 0.0, 0.0)
    for b in range(2):
        for a in range(2):
            if i + a < 0 or j + b < 0 or i + a >= n or j + b >= n:
                continue
            c = sky.galaxy[start + (j + b) * n + i + a]
            w = wp.where(a == 1, fx, 1.0 - fx) * wp.where(b == 1, fy, 1.0 - fy)
            total += w * wp.vec3(float(c[0]), float(c[1]), float(c[2]))
    return total


@wp.func
def galaxy(sky: Sky, u: float, v: float, size: float):
    """The galaxy's picture at (u, v), averaged over a spot `size` wide."""
    step = 2.0 * sky.span / float(sky.texels)
    level = wp.clamp(
        wp.log(wp.max(size / step, 1.0)) / 0.6931472, 0.0, float(LEVELS) - 1.01
    )
    k = wp.int32(level)
    f = level - float(k)
    return texel(sky, k, u, v) * (1.0 - f) + texel(sky, k + 1, u, v) * f


@wp.func
def on_disc(sky: Sky, ray: Ray):
    """Where the ray crosses the galaxy's disc: (u, v, distance), distance < 0 for never."""
    slope = wp.dot(ray.away, sky.normal)
    if wp.abs(slope) < 1e-4:
        return wp.vec3(0.0, 0.0, -1.0)
    s = wp.dot(sky.centre - ray.offset, sky.normal) / slope
    p = ray.offset + s * ray.away - sky.centre
    return wp.vec3(wp.dot(p, sky.e1) / sky.size, wp.dot(p, sky.e2) / sky.size, s)


@wp.func
def disc_stars(
    u: float, v: float, cover: wp.vec3, reach: float, cells: float, seed: int
):
    """Single stars of the galaxy, scattered over its disc."""
    fine = wp.clamp(2.2 - reach * cells * 11.0, 0.0, 1.0)
    total = wp.vec3(0.0, 0.0, 0.0)
    if fine <= 0.0:
        return total
    bx = wp.int32(wp.floor(u * cells + 0.5))
    by = wp.int32(wp.floor(v * cells + 0.5))
    for a in range(2):
        for b in range(2):
            i = bx - a
            j = by - b
            r = wp.rand_init(seed, i * 7919 + j * 104729)
            x = (float(i) + wp.randf(r)) / cells - u
            y = (float(j) + wp.randf(r)) / cells - v
            g = blob(x, y, cover)
            if g > 0.0:
                total += g * wp.pow(wp.randf(r), 7.0) * star_tint(wp.randf(r))
    return total * fine


@wp.func
def look(sky: Sky, ray: Ray, rx: Ray, ry: Ray, before: Ray, samples: int):
    """Light arriving along `ray`; rx and ry are the rays of the next pixels over and down."""
    d = ray.away
    helper = wp.vec3(0.0, 0.0, 1.0)
    if wp.abs(d[2]) > 0.8:
        helper = wp.vec3(1.0, 0.0, 0.0)
    e1 = wp.normalize(wp.cross(d, helper))
    e2 = wp.cross(d, e1)
    gx = rx.away - d
    gy = ry.away - d
    gm = before.away - d
    jump = 0.3
    # at the rim a pixel holds the whole sky, several times over
    swirl = wp.max(wp.abs(rx.angle - ray.angle), wp.abs(ry.angle - ray.angle))
    rim = swirl > 0.4 or rx.far != ray.far or ry.far != ray.far
    if rim:
        gx = jump * e1
        gy = jump * e2
    if before.far != ray.far or wp.length(gm) > 0.12:
        gm = wp.vec3(0.0, 0.0, 0.0)
    gm = gm * SHUTTER * 0.29
    # the pixel, as an ellipse on the sky
    w = 0.78
    ax = wp.dot(gx, e1) * w
    ay = wp.dot(gx, e2) * w
    bx = wp.dot(gy, e1) * w
    by = wp.dot(gy, e2) * w
    mx = wp.dot(gm, e1)
    my = wp.dot(gm, e2)
    disc = 2.0e-4 * 2.0e-4  # a star's own size
    cover = wp.vec3(
        ax * ax + bx * bx + mx * mx + disc,
        ax * ay + bx * by + mx * my,
        ay * ay + by * by + my * my + disc,
    )
    reach = wp.sqrt(cover[0] + cover[2])
    # where the sky is squeezed together its stars would fade away: keep some of their light
    area = wp.length(wp.cross(gx, gy)) / (sky.pixel * sky.pixel)
    lift = wp.pow(wp.clamp(area, 1.0, 60.0), 0.42)
    wide = wp.sqrt(wp.length_sq(gx) + wp.length_sq(gy)) / wp.sqrt(float(samples))
    if rim:
        wide = 0.4
    if ray.far == 0:
        out = sky_here(d, wide)
        glow = stars(d, e1, e2, cover, reach, 11.0, 6.0, 101) * 14.0
        glow += stars(d, e1, e2, cover, reach, 24.0, 6.0, 102) * 5.0
        glow += stars(d, e1, e2, cover, reach, 60.0, 4.0, 103) * 1.1
        glow += stars(d, e1, e2, cover, reach, 130.0, 3.0, 104) * 0.35
        off = wp.length(d - wp.normalize(wp.vec3(-1.0, -0.25, 0.10)))
        glow = glow * (1.0 + 2.5 * wp.exp(-22.0 * off * off))  # its young stars
        return out + glow * sky.star_gain * lift
    out = gas_there(d, wide)
    glow = stars(d, e1, e2, cover, reach, 11.0, 7.0, 201) * 12.0
    glow += stars(d, e1, e2, cover, reach, 24.0, 9.0, 202) * 4.0
    glow += stars(d, e1, e2, cover, reach, 60.0, 6.0, 203) * 1.0
    glow += stars(d, e1, e2, cover, reach, 130.0, 3.0, 204) * 0.3
    hit = on_disc(sky, ray)
    if hit[2] > 0.0 and wp.abs(hit[0]) < sky.span and wp.abs(hit[1]) < sky.span:
        hx = on_disc(sky, rx) - hit
        hy = on_disc(sky, ry) - hit
        hm = (on_disc(sky, before) - hit) * SHUTTER * 0.29
        if rim or wp.abs(hx[0]) + wp.abs(hx[1]) > 0.3:
            hx = wp.vec3(0.3, 0.0, 0.0)
        if rim or wp.abs(hy[0]) + wp.abs(hy[1]) > 0.3:
            hy = wp.vec3(0.0, 0.3, 0.0)
        if before.far == 0 or wp.abs(hm[0]) + wp.abs(hm[1]) > 0.1:
            hm = wp.vec3(0.0, 0.0, 0.0)
        size = wp.sqrt(
            hx[0] * hx[0] + hx[1] * hx[1] + hy[0] * hy[0] + hy[1] * hy[1]
        ) / wp.sqrt(2.0 * float(samples))
        if rim:
            size = 0.6
        light = galaxy(sky, hit[0], hit[1], size)
        part = wp.vec3(
            (hx[0] * hx[0] + hy[0] * hy[0]) * w * w + hm[0] * hm[0] + 1.0e-8,
            (hx[0] * hx[1] + hy[0] * hy[1]) * w * w + hm[0] * hm[1],
            (hx[1] * hx[1] + hy[1] * hy[1]) * w * w + hm[1] * hm[1] + 1.0e-8,
        )
        broad = wp.sqrt(part[0] + part[2])
        smooth = galaxy(sky, hit[0], hit[1], wp.max(size, 0.012))
        crowd = wp.min((smooth[0] + smooth[1] + smooth[2]) * 0.8, 1.2)
        points = disc_stars(hit[0], hit[1], part, broad, 90.0, 301) * 2.0
        points += disc_stars(hit[0], hit[1], part, broad, 260.0, 302) * 0.8
        hidden = wp.min((smooth[0] + smooth[1] + smooth[2]) * 2.2, 0.92)
        out = out * (1.0 - hidden) + light
        glow = glow * (1.0 - 0.6 * hidden) + points * crowd
    return out + glow * sky.star_gain * lift


@wp.kernel(module="unique")
def wormhole_kernel(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    place: float,
    last_view: View,
    last_place: float,
    sky: Sky,
    samples: int,
):
    y, x = wp.tid()
    half = 0.5 * float(image.shape[0])
    middle = 0.5 * float(image.shape[1])
    total = wp.vec3(0.0, 0.0, 0.0)
    count = int(1)
    done = int(0)
    while done < count:
        u = float(0.5)
        v = float(0.5)
        if done > 0:
            u = 0.7548777 * float(done) + 0.5
            v = 0.5698403 * float(done) + 0.5
            u = u - wp.floor(u)
            v = v - wp.floor(v)
        px = (float(x) + u - middle) / half * view.lens
        py = (half - float(y) - v) / half * view.lens
        step = view.lens / half
        d = view.forward + px * view.right + py * view.up
        ray = bend(place, wp.normalize(d))
        rx = bend(place, wp.normalize(d + step * view.right))
        ry = bend(place, wp.normalize(d - step * view.up))
        px = px / view.lens * last_view.lens
        py = py / view.lens * last_view.lens
        before = bend(
            last_place,
            wp.normalize(last_view.forward + px * last_view.right + py * last_view.up),
        )
        if done == 0:
            squeeze = wp.max(
                wp.length(rx.away - ray.away), wp.length(ry.away - ray.away)
            )
            thin = wp.length(wp.cross(rx.away - ray.away, ry.away - ray.away))
            count = wp.clamp(
                wp.int32(0.6 * squeeze * squeeze / wp.max(thin, 1e-12)), 1, samples
            )
            if wp.abs(ray.impact - 1.0) < 1.5 * step * wp.sqrt(1.0 + place * place):
                count = samples
        c = look(sky, ray, rx, ry, before, count)
        total += wp.min(c, wp.vec3(9.0, 9.0, 9.0))
        done += 1
    image[y, x] = total / float(count)


# --- The galaxy's picture, painted once ---------------------------------------------


@wp.kernel(module="unique")
def paint_galaxy(image: wp.array2d(dtype=wp.vec3), span: float):
    """
    Two log-spiral arms over an old golden disc: dust on their inner edges, then blue young
    stars and pink gas in knots along them.
    """
    j, i = wp.tid()
    n = float(image.shape[0])
    u = (2.0 * (float(i) + 0.5) / n - 1.0) * span
    v = (2.0 * (float(j) + 0.5) / n - 1.0) * span
    r = wp.sqrt(u * u + v * v) + 1e-5
    wind = 2.9 * wp.log(r + 0.03)
    c = wp.cos(wind)
    s = wp.sin(wind)
    # coordinates that spiral with the arms, so clouds are drawn out along them
    q = wp.vec3(c * u + s * v, c * v - s * u, 0.0)
    p = wp.vec3(u, v, 0.0)
    big = clouds(p * 4.0 + wp.vec3(0.0, 0.0, 7.0), 0.0, 4, 31)
    mid = clouds(q * 9.0 + 0.8 * big * wp.vec3(1.0, 1.0, 0.0), 0.0, 7, 32)
    fine = clouds(p * 26.0 + mid * wp.vec3(0.8, -0.6, 0.0), 0.0, 7, 33)
    lace = clouds(q * 22.0 + fine * wp.vec3(0.5, 0.5, 0.0), 0.0, 6, 34)
    angle = wp.atan2(v, u)
    phase = angle - wind + 0.30 * big + 0.10 * mid
    # distance round from the crest of the nearest arm, -pi..pi
    a = 2.0 * phase
    a = a - 6.2831853 * wp.floor(a / 6.2831853 + 0.5)
    arm = wp.exp(-wp.where(a > 0.0, 0.55, 1.5) * a * a)
    crest = wp.exp(-4.5 * (a + 0.10) * (a + 0.10))
    # a fainter spur between the arms
    spur = wp.exp(-3.0 * (wp.abs(a) - 2.3) * (wp.abs(a) - 2.3)) * 0.35
    edge = 1.0 / (1.0 + wp.exp((r - 0.80 - 0.12 * big) * 11.0))
    grown = wp.clamp((r - 0.045) / 0.10, 0.0, 1.0)
    disc = wp.exp(-4.3 * r) * edge
    body = wp.max(0.85 + 0.5 * mid + 0.35 * fine, 0.05)
    core = 1.0 / (1.0 + (r / 0.020) * (r / 0.020))
    bulge = wp.exp(-r / 0.052)
    old = disc * (0.16 + grown * (1.15 * arm + 0.25 * spur) * body)
    young = wp.exp(-2.7 * r) * edge * grown * crest * wp.max(0.45 + 0.9 * mid, 0.0)
    # knots: clumps along the crest of the arms
    lump = clouds(p * 34.0 + wp.vec3(5.0, 1.0, 2.0), 0.0, 3, 35)
    knots = wp.clamp(2.6 * lump - 0.35, 0.0, 1.6)
    knots = knots * knots * wp.exp(-5.5 * (a - 0.05) * (a - 0.05)) * grown
    spark = clouds(p * 47.0 + wp.vec3(1.0, 8.0, 4.0), 0.0, 4, 36)
    blue = wp.clamp(2.8 * spark - 0.25, 0.0, 1.8)
    blue = blue * blue * wp.exp(-3.5 * (a + 0.28) * (a + 0.28)) * grown
    out = wp.vec3(1.0, 0.475, 0.215) * 1.65 * old
    out += wp.vec3(1.0, 0.70, 0.50) * 0.34 * young
    out += (
        wp.vec3(0.38, 0.62, 1.25)
        * (0.42 * young + 1.1 * blue * wp.exp(-1.9 * r))
        * edge
    )
    out += wp.vec3(1.0, 0.20, 0.36) * 1.5 * knots * wp.exp(-1.9 * r) * edge
    out += wp.vec3(1.0, 0.76, 0.46) * 1.15 * bulge
    # dust: a dark lane inside each arm, feathers leaving it, and threads near the core
    lane = wp.exp(-7.0 * (a - 0.62 - 0.25 * mid) * (a - 0.62 - 0.25 * mid))
    thread = wp.clamp(1.0 - 3.0 * wp.abs(lace), 0.0, 1.0)
    feather = wp.clamp(1.0 - 3.2 * wp.abs(mid + 0.35 * fine), 0.0, 1.0)
    smoke = lane * (0.9 + 1.3 * thread + 0.8 * fine) * 1.5
    smoke += (0.30 + 0.70 * arm) * (1.15 * feather * feather + 0.55 * thread * thread)
    smoke = wp.max(smoke, 0.0) * edge * wp.clamp((r - 0.022) / 0.06, 0.0, 1.0)
    out = wp.cw_mul(
        out,
        wp.vec3(wp.exp(-0.80 * smoke), wp.exp(-1.25 * smoke), wp.exp(-1.45 * smoke)),
    )
    out += wp.vec3(1.0, 0.86, 0.64) * 2.6 * core * wp.exp(-r * 9.0)
    fade = 1.0 - wp.clamp((r - 0.95) / 0.25, 0.0, 1.0)
    image[j, i] = out * fade


def galaxy_picture(device):
    """The galaxy and its halves, quarters, ... in one flat half-precision array."""
    side = GALAXY_TEXELS
    picture = torch.zeros(side, side, 3, device=device)
    wp.launch(
        paint_galaxy,
        dim=(side, side),
        inputs=[wp.from_torch(picture, dtype=wp.vec3), GALAXY_SPAN],
        device=device,
    )
    wp.synchronize()
    levels = []
    for _ in range(LEVELS):
        levels.append(picture.reshape(-1, 3).half())
        planes = torch.nn.functional.avg_pool2d(picture.permute(2, 0, 1)[None], 2)
        picture = planes[0].permute(1, 2, 0)
    return torch.cat(levels).contiguous()


def turned(t):
    """Smooth step from 0 to 1 with no jerk at either end."""
    t = np.clip(t, 0, 1)
    return t * t * t * (t * (6 * t - 15) + 10)


def around(keys):
    """A smooth periodic curve through (seconds, value) keys."""
    times, values = zip(*keys, (DURATION + keys[0][0], keys[0][1]))
    return CubicSpline(times, values, bc_type="periodic")


class Scene:
    def __init__(self, width=WIDTH, height=HEIGHT):
        self.canvas = Canvas(width, height)
        self.steps = around(tuple((t, math.asinh(l)) for t, l in FALL))
        self.lens_curve = around(tuple((t, math.log(v)) for t, v in LENS))
        self.store = galaxy_picture(self.canvas.device)
        sky = Sky()
        sky.galaxy = wp.from_torch(self.store, dtype=wp.vec3h)
        sky.texels = GALAXY_TEXELS
        normal = unit(GALAXY_NORMAL)
        e1 = unit(np.cross(normal, (0.3, 0.2, 1.0)))
        self.galaxy_at = GALAXY_AWAY * unit(GALAXY_AT)
        sky.centre = wp.vec3(*self.galaxy_at)
        sky.normal = wp.vec3(*normal)
        sky.e1 = wp.vec3(*e1)
        sky.e2 = wp.vec3(*np.cross(normal, e1))
        sky.size = GALAXY_SIZE
        sky.span = GALAXY_SPAN
        self.sky = sky

    def place(self, t):
        return float(np.sinh(self.steps(t % DURATION)))

    def turn(self, t):
        """Radians turned since the start: half a turn on each side."""
        t = t % DURATION
        total = 0.0
        for start, end in TURNS:
            total += turned((t - start) / (end - start))
            total += turned((t + DURATION - start) / (end - start)) - 1
        return math.pi * total

    def view(self, t):
        t = t % DURATION
        place = self.place(t)
        # the galaxy is the target from the throat on, until the camera turns away
        galaxy = self.galaxy_at - np.array([0.0, max(-place, 0.0), 0.0])
        yaw_to = math.atan2(galaxy[0], galaxy[1])
        rise_to = math.atan2(galaxy[2], math.hypot(galaxy[0], galaxy[1]))
        near = turned((t - 3.4) / 2.6) * (1 - turned((t - 8.6) / 1.9))
        sway = 2 * math.pi * t / DURATION
        yaw = near * yaw_to + 0.018 * math.sin(sway) + self.turn(t)
        rise = near * rise_to - (1 - near) * 0.030 + 0.010 * math.sin(2 * sway)
        forward = (
            math.sin(yaw) * math.cos(rise),
            math.cos(yaw) * math.cos(rise),
            math.sin(rise),
        )
        roll = 0.16 * math.sin(sway + 0.5)
        lens = math.exp(float(self.lens_curve(t)))
        return camera((0, 0, 0), forward, lens, roll=roll), lens, place

    def render(self, t, seed=0):
        view, lens, place = self.view(t)
        last_view, _, last_place = self.view(t - 1 / 60)
        pixel = 0.44 / (0.5 * HEIGHT)  # stars are as bright as in the opening view
        self.sky.star_gain = pixel * pixel * 1.25 * (lens / 0.44) ** 1.5
        self.sky.pixel = lens / (0.5 * HEIGHT)
        self.canvas.draw(
            wormhole_kernel, view, place, last_view, last_place, self.sky, SAMPLES
        )
        return self.canvas.finish(seed, bloom=0.20)


def soundtrack(sound, rng):
    """
    Ambient loop. The chords open and the drone swells at both passages through the throat.
    """
    mode, root, bed, air = sound
    return ambient_loop(
        DURATION,
        Scale(root, mode),
        CHORDS,
        rng,
        bright=envelope(SOUND_BRIGHT, DURATION),
        shimmer=envelope(SOUND_SHIMMER, DURATION),
        bed=bed,
        air=air,
        weight=envelope(SOUND_WEIGHT, DURATION),
    )


def generate(settings: ImageProcessingSettings = None):
    """
    Light in the Ellis wormhole, dl^2 + (1 + l^2) dOmega^2: l runs from our side through the
    throat at 0 to the other side. A ray stays in one plane, and the angle it turns on its way
    to infinity is an elliptic integral, evaluated exactly with Carlson's R_F, so there is no
    step size and the crossing of l = 0 is seamless.

    Each pixel follows its own ray, those of its two neighbours and the one it had a frame
    earlier. They give the patch of sky the pixel covers, so stars are drawn with just that
    shape: points stay crisp, stretch into arcs where the lens stretches them, streak when the
    camera turns, and never flicker. Clouds drop the detail a pixel cannot hold. The galaxy
    is painted once (log-spiral arms, dust, knots of young stars and gas) and stands at a
    finite distance on the far side, so it grows because the camera flies towards it.

    Place, direction and lens are smooth periodic curves: in, half a turn on the far side, out,
    half a turn at home, so the video loops.
    """
    settings = settings or ImageProcessingSettings(1)
    scene = Scene()

    def render(frame):
        return scene.render(frame * DURATION / FRAME_COUNT, seed=frame)

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        parallel=False,
        rgb=True,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    sound = SOUNDS.get(settings.audio_tag, SOUNDS[SOUND])
    track = soundtrack(sound, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


if __name__ == "__main__":
    generate()
