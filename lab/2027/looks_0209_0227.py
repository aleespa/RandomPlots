"""
Look studies for the seven 3D Art Reels of February 9 to 27, 2027

Not a post: four moments of each idea, to choose and correct the looks before any of them is
animated. Columns are ideas, rows are moments.
"""

import gc
import math

import cv2
import numpy as np
import torch
import warp as wp
from loguru import logger

from common.image_processing import ImageProcessingSettings
from common.render3d import (
    Canvas,
    Material,
    Studio,
    View,
    backdrop,
    camera,
    lit_kernel,
    noise3,
    primary,
    smooth_min,
    spectrum,
    studio,
    studio_light,
    unit,
)
from common.video import HEIGHT, WIDTH, latex_mask

SAMPLES = 8


# --- meshes: one renderer for shells, paper and pipes ---------------------------------------


@wp.kernel(module="unique")
def mesh_kernel(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    s: Studio,
    mesh: wp.uint64,
    normals: wp.array(dtype=wp.vec3),
    colours: wp.array(dtype=wp.vec4),
    metal: float,
    gloss: float,
    thin: float,
    samples: int,
    seed: int,
):
    """
    A triangle mesh in the studio: soft key shadow, sky light, mirror bounces. The fourth
    colour channel makes a point glow; `thin` lets light soak through, as in paper or shell.
    """
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    rng = wp.rand_init(seed, y * image.shape[1] + x)
    shift = wp.randf(rng)
    m = wp.mesh_get(mesh)
    total = wp.vec3(0.0, 0.0, 0.0)
    white = wp.vec3(1.0, 1.0, 1.0)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        o, d = primary(view, float(x) + u, float(y) + v, width, height)
        through = wp.vec3(1.0, 1.0, 1.0)
        out = wp.vec3(0.0, 0.0, 0.0)
        for bounce in range(s.bounces + 1):
            hit = wp.mesh_query_ray(mesh, o, d, 60.0)
            if not hit.result:
                if bounce == 0:
                    out += backdrop(float(x) + u, float(y) + v, width, height, s)
                else:
                    out += wp.cw_mul(through, studio_light(d, s))
                break
            a = m.indices[3 * hit.face]
            b = m.indices[3 * hit.face + 1]
            c = m.indices[3 * hit.face + 2]
            w = 1.0 - hit.u - hit.v
            n = wp.normalize(hit.u * normals[a] + hit.v * normals[b] + w * normals[c])
            paint = hit.u * colours[a] + hit.v * colours[b] + w * colours[c]
            colour = wp.vec3(paint[0], paint[1], paint[2])
            if wp.dot(n, d) > 0.0:
                n = -n
            p = o + hit.t * d
            turn = 2.3999632 * float(k) + 6.2831853 * shift
            size = 0.09 * wp.sqrt(u)
            side = wp.normalize(wp.cross(s.key, wp.vec3(0.31, 0.17, 0.93)))
            key = wp.normalize(
                s.key
                + size * (wp.cos(turn) * side + wp.sin(turn) * wp.cross(s.key, side))
            )
            facing = wp.dot(n, key)
            lit = 1.0
            start = p + 0.003 * n * wp.sign(facing)
            if wp.mesh_query_ray(mesh, start, key, 30.0).result:
                lit = 0.0
            # one ray to the open sky, spread over the half-sphere by the samples
            z = wp.sqrt(1.0 - v)
            e1 = wp.normalize(wp.cross(n, wp.vec3(0.43, 0.71, 0.55)))
            e2 = wp.cross(n, e1)
            sky = wp.normalize(
                z * n + wp.sqrt(v) * (wp.cos(turn * 1.7) * e1 + wp.sin(turn * 1.7) * e2)
            )
            open_ = 1.0
            if wp.mesh_query_ray(mesh, p + 0.003 * n, sky, 1.6).result:
                open_ = 0.12
            lift = 0.5 + 0.5 * n[2]
            light = (
                s.key_colour
                * 2.4
                * lit
                * (wp.max(facing, 0.0) + thin * wp.max(-facing, 0.0))
            )
            light += (s.sky * lift + s.ground * (1.0 - lift)) * open_
            light += s.rim_colour * 0.8 * wp.max(wp.dot(n, s.rim), 0.0) * open_
            look = -wp.dot(n, d)
            glance = wp.pow(1.0 - look, 5.0)
            shown = wp.cw_mul(colour, light) * (1.0 - metal) + colour * paint[3]
            out += wp.cw_mul(through, shown)
            mirror = (colour + (white - colour) * glance) * metal
            mirror += (
                white
                * (gloss + (1.0 - gloss) * glance * wp.min(1.0, 14.0 * gloss))
                * (1.0 - metal)
            )
            through = wp.cw_mul(through, mirror) * (0.3 + 0.7 * open_)
            if wp.max(through[0], wp.max(through[1], through[2])) < 0.012:
                break
            d = wp.normalize(d + 2.0 * look * n)
            if bounce == s.bounces:
                out += wp.cw_mul(through, studio_light(d, s))
                break
            o = p + 0.003 * n
        total += wp.min(out, wp.vec3(5.0, 5.0, 5.0))
    image[y, x] = total / float(samples)


def grid_mesh(points, colours, smooth=True):
    """Warp arrays of a (rows, columns, 3) sheet of points with (..., 4) colours."""
    rows, columns = points.shape[:2]
    g = np.arange(rows * columns).reshape(rows, columns)
    quad = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], -1).reshape(-1, 4)
    faces = quad[:, [0, 1, 2, 0, 2, 3]].reshape(-1)
    n = np.cross(np.gradient(points, axis=0), np.gradient(points, axis=1)).reshape(
        -1, 3
    )
    points, colours = points.reshape(-1, 3), colours.reshape(-1, 4)
    if not smooth:  # every facet keeps its own corners
        points, colours = points[faces], colours[faces]
        faces = np.arange(len(points))
        t = points.reshape(-1, 3, 3)
        n = np.repeat(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), 3, axis=0)
    n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    on = lambda a, kind: wp.array(np.ascontiguousarray(a), dtype=kind, device="cuda")
    mesh = wp.Mesh(
        points=on(points.astype(np.float32), wp.vec3),
        indices=on(faces.astype(np.int32), wp.int32),
    )
    return (
        mesh,
        on(n.astype(np.float32), wp.vec3),
        on(colours.astype(np.float32), wp.vec4),
    )


# --- February 9: a shape from the fourth dimension ---------------------------------------------


@wp.func
def four_field(p: wp.vec3, s: Studio):
    """A 3D slice of a quaternion Julia set; s.a and s.b turn it in two planes of 4D."""
    ca = wp.cos(s.a)
    sa = wp.sin(s.a)
    cb = wp.cos(s.b)
    sb = wp.sin(s.b)
    q = wp.vec4(ca * p[0], p[1] * cb, p[2], sa * p[0] + sb * p[1] * ca)
    dr = float(1.0)
    r2 = wp.dot(q, q)
    for _ in range(11):
        dr = 4.0 * r2 * dr
        q = wp.vec4(
            q[0] * q[0] - q[1] * q[1] - q[2] * q[2] - q[3] * q[3] - 0.291,
            2.0 * q[0] * q[1] - 0.399,
            2.0 * q[0] * q[2] + 0.339,
            2.0 * q[0] * q[3] + 0.437,
        )
        r2 = wp.dot(q, q)
        if r2 > 16.0:
            break
    return wp.max(0.25 * wp.sqrt(r2 / dr) * wp.log(wp.max(r2, 1.0001)), 0.0)


@wp.func
def dark_glass(p: wp.vec3, n: wp.vec3, d: wp.vec3, s: Studio):
    look = wp.abs(wp.dot(n, d))
    film = spectrum(0.55 + 0.45 * look + 0.25 * p[2])
    m = Material()
    m.colour = wp.vec3(0.012, 0.05, 0.07) + film * 0.06
    m.metal = 0.0
    m.rough = 0.02
    m.gloss = 0.22
    edge = (1.0 - look) * (1.0 - look)
    m.glow = wp.cw_mul(film, wp.vec3(0.35, 0.75, 1.0)) * (0.09 + 1.0 * edge)
    return m


def fourth():
    kernel = lit_kernel(four_field, dark_glass)
    for a, b, azimuth in (
        (0.0, 0.0, -70),
        (0.55, 0.2, -62),
        (1.05, 0.55, -54),
        (0.35, 1.15, -46),
    ):
        z = math.radians(azimuth)
        light = studio(
            key_colour=(1.0, 0.82, 0.66),
            rim_colour=(0.45, 0.35, 1.0),
            sky=(0.10, 0.20, 0.30),
            back=(0.010, 0.016, 0.032),
            stride=0.8,
            bounces=2,
            a=a,
            b=b,
        )
        yield kernel, (
            camera((4.6 * math.cos(z), 4.6 * math.sin(z), 1.7), (0, 0, 0), 0.46),
            light,
        ), {"bloom": 0.25}


# --- February 12: a black hole -------------------------------------------------------------------


@wp.func
def disc_light(p: wp.vec3, d: wp.vec3, spin: float, state: wp.uint32):
    """Colour and cover of the glowing disc where a ray (direction d) crosses it."""
    r = wp.sqrt(p[0] * p[0] + p[1] * p[1])
    angle = wp.atan2(p[1], p[0]) + spin * wp.pow(r, -1.5) * 10.0
    wind = angle + 2.2 * wp.log(r)
    q = wp.vec3(2.4 * wp.cos(wind), 2.4 * wp.sin(wind), 1.3 * r)
    streak = (
        0.55
        + 0.75 * noise3(q * 1.5, state)
        + 0.35 * noise3(wp.vec3(q[0], q[1], 5.5 * r), state)
    )
    inner = wp.clamp((r - 2.9) / 0.5, 0.0, 1.0)
    outer = wp.clamp((11.5 - r) / 6.0, 0.0, 1.0)
    cover = wp.clamp(streak, 0.06, 1.3) * inner * inner * outer * outer
    hot = wp.pow(3.2 / r, 0.75)
    # gas coming towards us is brighter and bluer, going away dimmer and redder
    v = wp.sqrt(0.5 / (r - 1.0))
    round_ = wp.vec3(-p[1] / r, p[0] / r, 0.0)
    g = wp.sqrt(wp.max(1.0 - 1.5 / r, 0.01)) / (1.0 + v * wp.dot(round_, d))
    heat = hot * g
    colour = wp.vec3(1.0, 0.42 * wp.pow(heat, 0.8) + 0.06, 0.14 * heat * heat * heat)
    colour += wp.vec3(0.3, 0.55, 0.85) * wp.max(heat - 0.95, 0.0) * 1.3
    bright = 1.9 * wp.pow(g, 3.0) * wp.pow(hot, 1.6)
    return wp.vec4(
        colour[0] * bright, colour[1] * bright, colour[2] * bright, wp.min(cover, 1.0)
    )


@wp.func
def far_stars(d: wp.vec3, state: wp.uint32):
    total = wp.vec3(0.004, 0.005, 0.012)
    band = wp.dot(d, wp.vec3(0.42, 0.36, 0.83)) + 0.15 * noise3(d * 2.5, state)
    total += (
        wp.vec3(0.05, 0.05, 0.09)
        * wp.exp(-12.0 * band * band)
        * (0.6 + 0.8 * noise3(d * 6.0, state))
    )
    for layer in range(2):
        cells = 30.0 + 45.0 * float(layer)
        q = d * cells
        i = wp.int32(wp.floor(q[0]))
        j = wp.int32(wp.floor(q[1]))
        k = wp.int32(wp.floor(q[2]))
        r = wp.rand_init(layer + 5, i * 7919 + j * 104729 + k * 1299709)
        at = wp.vec3(
            float(i) + 0.2 + 0.6 * wp.randf(r),
            float(j) + 0.2 + 0.6 * wp.randf(r),
            float(k) + 0.2 + 0.6 * wp.randf(r),
        )
        light = wp.pow(wp.randf(r), 7.0)
        away = wp.length(q - at)
        total += wp.vec3(0.9, 0.93, 1.0) * light * wp.exp(-away * away * 130.0) * 5.0
    return total


@wp.kernel(module="unique")
def hole_kernel(
    image: wp.array2d(dtype=wp.vec3), view: View, spin: float, samples: int, seed: int
):
    """Light round a black hole of radius 1: each ray's path bent by -1.5 h^2 x / r^5."""
    y, x = wp.tid()
    state = wp.rand_init(3)
    total = wp.vec3(0.0, 0.0, 0.0)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        p, d = primary(
            view,
            float(x) + u,
            float(y) + v,
            float(image.shape[1]),
            float(image.shape[0]),
        )
        h = wp.cross(p, d)
        h2 = wp.dot(h, h)
        through = float(1.0)
        out = wp.vec3(0.0, 0.0, 0.0)
        lost = int(0)
        for _ in range(420):
            r = wp.length(p)
            if r < 1.02:
                lost = 1
                break
            if r > 40.0 and wp.dot(p, d) > 0.0:
                break
            step = wp.clamp(0.07 * r, 0.02, 1.2)
            if wp.abs(p[2]) < 1.2:
                step = wp.min(step, 0.16)
            middle = p + 0.5 * step * d
            rm = wp.length(middle)
            bend = middle * (-1.5 * h2 / (rm * rm * rm * rm * rm))
            later = d + step * bend
            q = p + step * 0.5 * (d + later)
            if p[2] * q[2] < 0.0:
                t = p[2] / (p[2] - q[2])
                c = p + t * (q - p)
                rc = wp.sqrt(c[0] * c[0] + c[1] * c[1])
                if rc > 2.9 and rc < 11.5:
                    g = disc_light(c, wp.normalize(d), spin, state)
                    out += through * g[3] * wp.vec3(g[0], g[1], g[2])
                    through = through * (1.0 - 0.85 * g[3])
            p = q
            d = later
        if lost == 0:
            out += through * far_stars(wp.normalize(d), state)
        total += wp.min(out, wp.vec3(5.0, 5.0, 5.0))
    image[y, x] = total / float(samples)


def hole():
    for eye, aim, lens, spin, roll in (
        ((0.0, -27.0, 3.2), (0, 0, 0), 0.46, 0.0, 0.10),
        ((7.0, -17.0, 5.6), (0, 0, 0), 0.52, 1.0, 0.20),
        ((9.0, -7.5, 1.3), (0, 0, 0.3), 0.62, 2.0, 0.30),
        ((2.0, -7.4, 8.6), (0, 0, 0), 0.72, 3.0, 0.42),
    ):
        yield hole_kernel, (camera(eye, aim, lens, roll=roll), spin), {"bloom": 0.35}


# --- February 14: a heart of liquid metal -----------------------------------------------------------


@wp.func
def heart_value(p: wp.vec3):
    """
    Taubin's heart, a^3 = c z^3, written as a = z c^(1/3): the same surface, but with a
    slope that never vanishes on it, so its distance can be estimated everywhere.
    """
    a = p[0] * p[0] + 2.25 * p[1] * p[1] + p[2] * p[2] - 1.0
    return a - p[2] * wp.pow(p[0] * p[0] + 0.1125 * p[1] * p[1] + 1e-5, 1.0 / 3.0)


@wp.func
def heart_distance(p: wp.vec3):
    r = wp.length(p)
    if r > 1.75:
        return r - 1.55
    f = heart_value(p)
    e = 0.004
    g = wp.vec3(
        heart_value(p + wp.vec3(e, 0.0, 0.0)) - heart_value(p - wp.vec3(e, 0.0, 0.0)),
        heart_value(p + wp.vec3(0.0, e, 0.0)) - heart_value(p - wp.vec3(0.0, e, 0.0)),
        heart_value(p + wp.vec3(0.0, 0.0, e)) - heart_value(p - wp.vec3(0.0, 0.0, e)),
    ) / (2.0 * e)
    return f / (wp.length(g) + 0.05)


@wp.func
def heart_field(p: wp.vec3, s: Studio):
    """Drops that run together into a heart: s.a from 0 (drops) to 1 (the heart)."""
    shrink = 0.30 + 0.70 * s.a
    d = heart_distance(p / shrink) * shrink
    for i in range(11):
        k = float(i)
        angle = 2.3999632 * k + 1.3 * s.b
        lift = 1.0 - 2.0 * (k + 0.5) / 11.0
        ring = wp.sqrt(1.0 - lift * lift)
        far = (1.0 - s.a) * (1.25 + 0.35 * wp.sin(2.4 * k)) + s.a * 0.30
        at = far * wp.vec3(ring * wp.cos(angle), ring * wp.sin(angle), lift)
        size = (0.20 + 0.10 * wp.sin(1.7 * k + 1.0)) * (1.0 - 0.9 * s.a)
        d = smooth_min(d, wp.length(p - at) - size, 0.34 * (1.0 - s.a) + 0.02)
    return d + 0.012 * wp.sin(5.0 * p[0] + s.b) * wp.sin(5.0 * p[2] - s.b) * (
        1.0 - 0.7 * s.a
    )


@wp.func
def red_chrome(p: wp.vec3, n: wp.vec3, d: wp.vec3, s: Studio):
    m = Material()
    m.colour = wp.vec3(0.90, 0.035, 0.055)
    m.metal = 0.94
    m.rough = 0.02
    m.gloss = 0.05
    m.glow = wp.vec3(0.030, 0.0, 0.002)
    return m


def heart():
    kernel = lit_kernel(heart_field, red_chrome)
    for form, flow, azimuth in (
        (0.0, 0.0, -84),
        (0.42, 1.2, -76),
        (0.8, 2.3, -66),
        (1.0, 3.2, -98),
    ):
        z = math.radians(azimuth)
        light = studio(
            key=(-0.45, -0.55, 0.75),
            rim=(0.85, 0.35, 0.25),
            key_colour=(1.0, 0.93, 0.90),
            rim_colour=(1.0, 0.45, 0.62),
            sky=(0.34, 0.20, 0.26),
            ground=(0.10, 0.02, 0.05),
            back=(0.040, 0.008, 0.020),
            stride=0.7,
            bounces=3,
            a=form,
            b=flow,
        )
        yield kernel, (
            camera((6.2 * math.cos(z), 6.2 * math.sin(z), 0.7), (0, 0, 0.05), 0.48),
            light,
        ), {"bloom": 0.2}


# --- February 18: every shell is one formula ----------------------------------------------------------


def shell(grow, wide, rise, turns, ribs, stripes, tint):
    """
    Raup's shell: a circle that swells by `grow` every turn while it circles an axis at
    `wide` times its radius and slides along it by `rise`.
    """
    t = np.linspace(-turns * 2 * np.pi, 0, int(170 * turns))[:, None]
    u = np.linspace(0, 2 * np.pi, 121)[None]
    size = grow ** (t / (2 * np.pi))
    body = size * (1 + ribs * np.maximum(np.cos(26 * t), 0) ** 3 * 0.10)
    r = size * wide + body * np.cos(u)
    z = -rise * size + body * np.sin(u) * 1.04
    points = np.stack(np.broadcast_arrays(r * np.cos(t), r * np.sin(t), z), -1)
    wave = np.sin(stripes * t + 2.4 * np.sin(u) + 0.6 * np.sin(3 * u))
    band = (
        1 / (1 + np.exp(-7 * (wave - 0.15))) * (0.35 + 0.65 * (np.cos(u - 0.4) > -0.55))
    )
    pale = np.array([0.62, 0.50, 0.36])
    colour = pale * (1 - band[..., None]) + np.array(tint) * band[..., None]
    low, high = points.reshape(-1, 3).min(0), points.reshape(-1, 3).max(0)
    points = (points - (low + high) / 2) * 2.7 / (high - low).max()
    return points, np.concatenate(
        [np.broadcast_to(colour, points.shape), np.zeros((*points.shape[:2], 1))], -1
    )


def shells():
    for spec, eye in (
        ((3.1, 0.92, 0.0, 3.2, 0.0, 9, (0.30, 0.055, 0.015)), (1.6, 4.0, 4.6)),
        ((1.75, 1.9, 0.0, 5.5, 1.0, 5, (0.17, 0.075, 0.04)), (2.0, 4.2, 4.2)),
        ((1.95, 1.05, 1.9, 5.0, 0.6, 7, (0.36, 0.07, 0.03)), (2.4, 5.6, -0.6)),
        ((1.30, 1.02, 5.6, 11.0, 0.0, 4, (0.20, 0.06, 0.035)), (2.2, 5.8, -0.4)),
    ):
        points, colours = shell(*spec)
        mesh, normals, paint = grid_mesh(points, colours)
        light = studio(
            key=(-0.35, 0.75, 0.70),
            rim=(0.9, -0.3, 0.2),
            sky=(0.20, 0.26, 0.36),
            ground=(0.10, 0.08, 0.07),
            back=(0.010, 0.032, 0.040),
            rim_colour=(0.45, 0.65, 0.95),
            bounces=1,
        )
        yield mesh_kernel, (
            camera(eye, (0, 0, 0), 0.42, up=(0, 0.05, 1)),
            light,
            mesh.id,
            normals,
            paint,
            0.0,
            0.07,
            0.25,
        ), {}
        del mesh


# --- February 21: glass that hides a picture in its light -------------------------------------------------


def lotus(size):
    """The picture to hide: a lotus, as a brightness map."""
    y, x = np.mgrid[0:size, 0:size] / size * 2 - 1
    x, y = x * 1.25, -y * 1.25 + 0.0
    out = np.zeros((size, size))
    for length, width, angles, level in (
        (0.98, 0.30, (-68, -44, 44, 68), 0.45),
        (0.95, 0.30, (-30, 30, -12, 12), 0.7),
        (0.88, 0.27, (0, -20, 20), 1.0),
    ):
        for a in angles:
            c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
            u, v = c * x - s * (y + 0.55), s * x + c * (y + 0.55)
            t = np.clip(v / length, 0, 1)
            edge = width * np.sin(np.pi * t**0.75) ** 0.8
            inside = np.clip((edge - np.abs(u)) * 60, 0, 1) * (v > 0) * (v < length)
            rim = (
                np.exp(-(((edge - np.abs(u)) / 0.022) ** 2))
                + 0.5 * np.exp(-((u / 0.012) ** 2)) * t
            )
            out = np.where(
                inside > 0,
                out * (1 - inside) + inside * level * (0.35 + 0.9 * np.clip(rim, 0, 1)),
                out,
            )
    for k, w in enumerate((0.95, 0.68, 0.40)):
        out += 0.6 * np.exp(-(((y + 0.66 + 0.10 * k) / 0.016) ** 2)) * (np.abs(x) < w)
    return cv2.GaussianBlur(out, (0, 0), size / 400)


def magic_sheet(size=1024, steps=40):
    """
    Where each bit of an evenly lit sheet must send its light to draw the picture: light is
    carried along a flow whose density goes from even to the picture (Moser), and the total
    push is the slope the glass needs there. Returns it as two (size, size) maps in pixels.
    """
    target = 0.06 + lotus(size)
    target = target / target.mean()
    k = np.fft.fftfreq(size) * 2 * np.pi
    kx, ky = np.meshgrid(k, k)
    k2 = kx**2 + ky**2
    k2[0, 0] = 1
    f = np.fft.fft2(target - 1) / k2
    f[0, 0] = 0
    vx, vy = [np.real(np.fft.ifft2(1j * a * f)).astype(np.float32) for a in (kx, ky)]
    target = target.astype(np.float32)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    px, py = x.copy(), y.copy()
    look = lambda image: cv2.remap(
        image, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP
    )
    for i in range(steps):
        density = 1 + (i + 0.5) / steps * (look(target) - 1)
        dx, dy = look(vx) / density, look(vy) / density
        px, py = px + dx / steps, py + dy / steps
    return px - x, py - y


@wp.kernel(module="unique")
def glass_sheet_kernel(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    s: Studio,
    wall: wp.array2d(dtype=float),
    relief: wp.array2d(dtype=wp.vec2),
    centre: wp.vec3,
    right: wp.vec3,
    up: wp.vec3,
    samples: int,
    seed: int,
):
    """A plaster wall at y = 0 lit through a sheet of wavy glass that floats before it."""
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    size = float(wall.shape[0])
    state = wp.rand_init(4)
    total = wp.vec3(0.0, 0.0, 0.0)
    out_of = wp.normalize(wp.cross(right, up))
    e1 = wp.normalize(right)
    e2 = wp.normalize(up)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        o, d = primary(view, float(x) + u, float(y) + v, width, height)
        out = wp.vec3(0.0, 0.0, 0.0)
        through = float(1.0)
        t = wp.dot(centre - o, out_of) / wp.dot(d, out_of)
        p = o + t * d - centre
        a = wp.dot(p, right) / wp.dot(right, right)
        b = wp.dot(p, up) / wp.dot(up, up)
        edge = wp.max(wp.abs(a), wp.abs(b))
        if t > 0.0 and edge < 1.0:
            i = wp.clamp(wp.int32((0.5 - 0.5 * b) * size), 0, wall.shape[0] - 1)
            j = wp.clamp(wp.int32((0.5 + 0.5 * a) * size), 0, wall.shape[1] - 1)
            g = relief[i, j]
            n = wp.normalize(out_of + 0.55 * g[0] * e1 - 0.55 * g[1] * e2)
            if wp.dot(n, d) > 0.0:
                n = -n
            look = -wp.dot(n, d)
            glance = 0.05 + 0.95 * wp.pow(1.0 - look, 5.0)
            r = d + 2.0 * look * n
            out += glance * studio_light(r, s) * 2.2
            out += wp.vec3(0.30, 0.55, 0.60) * wp.exp(
                -(1.0 - edge) * 45.0
            ) * 1.1 + wp.vec3(0.012, 0.022, 0.026)
            d = wp.normalize(d + 0.22 * (g[0] * e1 - g[1] * e2))
            o = centre + p
            through = 0.86 * (1.0 - glance)
        tw = -o[1] / d[1]
        q = o + tw * d
        grain = 1.0 + 0.10 * noise3(wp.vec3(q[0] * 9.0, q[2] * 9.0, 1.0), state)
        light = s.sky[0] * 0.5
        i = wp.int32((0.5 - q[2] / 4.4) * size)
        j = wp.int32((0.5 + q[0] / 4.4) * size)
        if i >= 0 and j >= 0 and i < wall.shape[0] and j < wall.shape[1]:
            light += wall[i, j]
        spill = wp.exp(-0.10 * (q[0] * q[0] + q[2] * q[2]))
        warm = wp.vec3(1.0, 0.80, 0.52) * light + s.back * (0.5 + spill)
        out += through * grain * warm * 0.20
        total += wp.min(out, wp.vec3(5.0, 5.0, 5.0))
    image[y, x] = total / float(samples)


def sheet():
    slope = magic_sheet()
    size = slope[0].shape[0]
    relief = np.stack(slope, -1)
    relief = relief / np.abs(relief).max()
    rng = np.random.default_rng(2)
    n = 9_000_000
    a, b = rng.uniform(0, size, (2, n)).astype(np.float32)
    i, j = b.astype(int), a.astype(int)
    dx, dy = slope[0][i, j].astype(np.float32), slope[1][i, j].astype(np.float32)
    for focus, turn, eye in (
        (0.0, 32, (1.5, -7.6, 0.2)),
        (0.45, 18, (1.1, -7.6, 0.1)),
        (1.0, 0, (0.8, -7.6, 0.0)),
        (1.0, 0, (0.3, -4.6, 0.7)),
    ):
        # where the light lands: the sheet's own square, each ray pushed by the local slope
        c = math.cos(math.radians(turn))
        px = ((a + focus * dx - size / 2) * c * 2 / size + 0.0) / 4.4 * size + size / 2
        py = ((b + focus * dy - size / 2) * 2 / size) / 4.4 * size + size / 2
        light = np.histogram2d(py, px, bins=size, range=((0, size), (0, size)))[0]
        light = light / (n / size**2) / 1.0
        light = cv2.GaussianBlur(light.astype(np.float32), (0, 0), 0.8)
        angle = math.radians(turn)
        right, up = 0.72 * np.array([math.cos(angle), math.sin(angle), 0.0]), np.array(
            [0.0, 0.0, 0.72]
        )
        s = studio(
            key=(-0.5, -0.8, 0.5),
            rim=(0.8, -0.6, 0.2),
            sky=(0.05, 0.05, 0.06),
            back=(0.020, 0.018, 0.030),
            rim_colour=(0.4, 0.7, 1.0),
        )
        on = lambda q, kind: wp.array(
            np.ascontiguousarray(q.astype(np.float32)), dtype=kind, device="cuda"
        )
        view = camera(eye, (0.15, 0, -0.55) if eye[1] < -5 else (0.0, 0, 0.75), 0.48)
        centre = (0.55, -2.6, -1.35) if eye[1] < -5 else (9.0, -2.6, -9.0)
        yield glass_sheet_kernel, (
            view,
            s,
            on(light, float),
            on(relief, wp.vec2),
            wp.vec3(*centre),
            wp.vec3(*right),
            wp.vec3(*up),
        ), {"bloom": 0.3}


# --- February 24: one sheet of paper ------------------------------------------------------------------------


def miura(fold, count=26, lean=math.radians(62)):
    """The Miura fold: a sheet of parallelograms that closes with one motion, fold 0..1."""
    t = fold * math.radians(86)
    k = math.sqrt(1 + (math.cos(t) * math.tan(lean)) ** 2)
    high = math.sin(t) * math.sin(lean)
    wide = math.cos(t) * math.tan(lean) / k
    long = math.sqrt(1 - (math.sin(t) * math.sin(lean)) ** 2)
    shift = 1 / k
    i, j = np.meshgrid(np.arange(count + 1), np.arange(count + 1), indexing="ij")
    p = np.stack([wide * i, long * j + shift * (i % 2), high * (j % 2)], -1).astype(
        float
    )
    return (p - (p.reshape(-1, 3).min(0) + p.reshape(-1, 3).max(0)) / 2) * 0.215


def paper():
    for fold, eye, lens in (
        (0.10, (-2.9, -6.0, 7.6), 0.50),
        (0.45, (-3.2, -5.9, 7.0), 0.48),
        (0.78, (-3.3, -5.4, 5.4), 0.42),
        (0.55, (-1.2, -2.5, 1.5), 0.50),
    ):
        p = miura(fold)
        u = np.linspace(0, 1, len(p))
        ramp = u[:, None, None] * 0.6 + u[None, :, None] * 0.4
        colour = (
            np.array([0.50, 0.045, 0.030]) * (1 - ramp)
            + np.array([0.66, 0.30, 0.075]) * ramp
        )
        colours = np.concatenate([colour, np.zeros((*p.shape[:2], 1))], -1)
        mesh, normals, paint = grid_mesh(p, colours, smooth=False)
        light = studio(
            key=(-0.85, 0.25, 0.48),
            key_colour=(1.0, 0.90, 0.76),
            sky=(0.20, 0.26, 0.42),
            ground=(0.10, 0.06, 0.06),
            back=(0.020, 0.026, 0.050),
            bounces=0,
        )
        yield mesh_kernel, (
            camera(eye, (0, 0, 0), lens),
            light,
            mesh.id,
            normals,
            paint,
            0.0,
            0.01,
            0.35,
        ), {}
        del mesh


# --- February 27: one pipe that fills a cube -------------------------------------------------------------------


def hilbert(order):
    """The corners of the 3D Hilbert curve, in order (Skilling's transform)."""
    out = []
    for h in range(8**order):
        x = [0, 0, 0]
        for b in range(3 * order):
            if h >> (3 * order - 1 - b) & 1:
                x[b % 3] |= 1 << (order - 1 - b // 3)
        t = x[2] >> 1
        for i in (2, 1):
            x[i] ^= x[i - 1]
        x[0] ^= t
        q = 2
        while q != 2 << (order - 1):
            p = q - 1
            for i in (2, 1, 0):
                if x[i] & q:
                    x[0] ^= p
                else:
                    t = (x[0] ^ x[i]) & p
                    x[0] ^= t
                    x[i] ^= t
            q <<= 1
        out.append(x)
    return np.array(out, float)


def pipe(order, part, radius=0.30):
    """A round tube along the first `part` of the curve, corners rounded."""
    c = hilbert(order)
    middle = (c[1:] + c[:-1]) / 2
    path = [c[:1]]
    for k in range(
        1, len(c) - 1
    ):  # each corner becomes a small curve between mid-edges
        t = np.linspace(0, 1, 9)[:-1, None]
        path.append(
            (1 - t) ** 2 * middle[k - 1] + 2 * t * (1 - t) * c[k] + t**2 * middle[k]
        )
    path = np.concatenate([*path, middle[-1:], c[-1:]])
    path = path[: max(12, int(part * len(path)))]
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = np.zeros_like(path)
    side[0] = np.cross(tangent[0], (0.3, 0.5, 0.8))
    for k in range(1, len(path)):  # carry the side vector along without twisting
        side[k] = side[k - 1] - side[k - 1] @ tangent[k] * tangent[k]
        side[k] /= np.linalg.norm(side[k])
    side[0] /= np.linalg.norm(side[0])
    other = np.cross(tangent, side)
    a = np.linspace(0, 2 * np.pi, 21)
    ring = (
        side[:, None] * np.cos(a)[None, :, None]
        + other[:, None] * np.sin(a)[None, :, None]
    )
    points = path[:, None] + radius * ring
    size = 2**order - 1
    t = np.linspace(0, part, len(path))[:, None, None]
    stops = np.array(
        [[0.02, 0.42, 0.55], [0.16, 0.10, 0.75], [0.85, 0.10, 0.40], [1.0, 0.52, 0.12]]
    )
    colour = np.stack(
        [np.interp(t[..., 0], np.linspace(0, 1, 4), stops[:, i]) for i in range(3)], -1
    )
    head = np.exp(-(((t - part) / 0.018) ** 2)) * (part < 1) * 3.0
    colours = np.concatenate(
        [
            np.broadcast_to(colour, points.shape),
            np.broadcast_to(head, (*points.shape[:2], 1)),
        ],
        -1,
    )
    return (points - size / 2) * 2.5 / size, colours


def pipes():
    for part, azimuth, distance, lens in (
        (0.16, -66, 8.4, 0.46),
        (0.52, -56, 8.4, 0.46),
        (1.0, -46, 8.4, 0.46),
        (1.0, -36, 2.9, 0.55),
    ):
        points, colours = pipe(3, part)
        mesh, normals, paint = grid_mesh(points, colours)
        z = math.radians(azimuth)
        light = studio(
            key=(-0.2, -0.75, 0.8),
            sky=(0.26, 0.28, 0.40),
            ground=(0.06, 0.05, 0.09),
            back=(0.016, 0.012, 0.034),
            rim_colour=(0.55, 0.60, 1.0),
            bounces=2,
        )
        eye = (distance * math.cos(z), distance * math.sin(z), 0.52 * distance)
        yield mesh_kernel, (
            camera(eye, (0, 0, 0), lens),
            light,
            mesh.id,
            normals,
            paint,
            0.35,
            0.08,
            0.0,
        ), {"bloom": 0.25}
        del mesh


SCENES = {
    "fourth": (fourth, "Fourth dimension"),
    "hole": (hole, "Black hole"),
    "heart": (heart, "Liquid heart"),
    "shells": (shells, "Seashells"),
    "sheet": (sheet, "Hidden picture"),
    "paper": (paper, "One sheet of paper"),
    "pipes": (pipes, "One endless pipe"),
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
    sheet_ = np.full(
        (top + 4 * (h + gap), len(SCENES) * (w + gap) + gap, 3), 12, np.uint8
    )
    for column, (name, (_, title)) in enumerate(SCENES.items()):
        left = gap + column * (w + gap)
        for row, frame in enumerate(shots(name)):
            image = frame.flip(-1).byte().cpu().numpy()
            cv2.imwrite(
                str(folder / "frames" / f"{column + 1}_{name}_{row + 1}.png"), image
            )
            y = top + row * (h + gap)
            sheet_[y : y + h, left : left + w] = cv2.resize(
                image, (w, h), interpolation=cv2.INTER_AREA
            )
        text = title.replace(" ", r"\ ")
        mask = latex_mask(rf"$\mathrm{{{column + 1}.\ {text}}}$", 34)
        x, y = left + (w - mask.shape[1]) // 2, (top - mask.shape[0]) // 2
        sheet_[y : y + mask.shape[0], x : x + mask.shape[1]] += (
            mask[..., None] * 230
        ).astype(np.uint8)
        logger.info(f"{title}: done")
    cv2.imwrite(str(folder / "matrix.png"), sheet_)
    gc.collect()


if __name__ == "__main__":
    generate()
