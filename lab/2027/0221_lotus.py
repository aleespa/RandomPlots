"""
This Glass Hides a Picture in Its Light

A slab of clear glass hides a picture, and only its light can show it. The surface is so gently
wavy that the glass looks plain. But every little slope bends the light a tiny bit, and on the
wall all that bent light gathers into a lotus.

It is the same effect that draws bright, dancing lines on the bottom of a swimming pool: each
wave acts as a weak lens. Here the waves are not left to chance. We start from the drawing and
compute where each ray has to land, then let the surface shift slowly so the flower can open.

The idea is very old. More than a thousand years ago, craftsmen in China made bronze "magic
mirrors", later made in Japan too. They look smooth, yet sunlight reflected from them shows a
hidden pattern. In 2006 the physicist Michael Berry worked out how their faint relief makes
the image.

Listen: soft strings that open as the ripples gather into the lotus.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#magicmirror #optics #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import torch
import warp as wp
from scipy.interpolate import CubicSpline

from common.gpu import blur, gaussian_kernel
from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import Canvas, View, camera, noise3, primary
from common.video import FPS, HEIGHT, WIDTH, frame_count, render_frames

HOOK = "This glass is hiding\na picture"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 7.0
FRAME_COUNT = frame_count(DURATION)

# --- The drawing ------------------------------------------------------------------
SCALE = 1.28  # size of the flower on the wall
WATER = -0.56  # height of the water line in the drawing
# From the back of the flower to the front, right half only (the left mirrors it):
# lean from upright and bend when closed, the same when open, length, width, brightness
PETALS = (
    (4, 0.1, 11, 0.1, 1.28, 0.25, 0.50),
    (10, 0.0, 33, 0.1, 1.25, 0.26, 0.50),
    (16, -0.2, 56, -0.1, 1.20, 0.25, 0.48),
    (0, 0.0, 0, 0.0, 1.22, 0.27, 0.62),
    (9, -0.1, 22, 0.1, 1.17, 0.27, 0.66),
    (15, -0.3, 44, -0.1, 1.15, 0.27, 0.64),
    (30, -0.6, 74, -0.55, 1.18, 0.24, 0.60),
    # the heart glows here, behind the petals that follow
    (7, -0.2, 13, 0.1, 0.92, 0.26, 0.80),
    (14, -0.4, 34, -0.1, 0.96, 0.27, 0.84),
    (24, -0.7, 60, -0.45, 1.00, 0.25, 0.82),
    (40, -0.9, 88, -0.95, 1.10, 0.20, 0.74),
    (16, -0.6, 27, -0.3, 0.66, 0.22, 0.98),
    (30, -0.9, 52, -0.7, 0.74, 0.21, 0.95),
    (0, 0.0, 0, 0.0, 0.70, 0.25, 1.05),
)
HEART = 7  # petals drawn before the heart


# --- The sound --------------------------------------------------------------------
# tag: scale, root note, voice of the chords, voice of the high notes
SOUNDS = {
    "lotus": ("lydian", 50, "strings", "choir"),
}
SOUND = "lotus"
CHORDS = (  # (start, length in seconds, scale degrees); the second opens with the lotus
    (13.6, 4.4, (-3, 1, 4, 8)),
    (3.2, 5.4, (0, 4, 8, 9)),
    (7.6, 4.2, (-2, 3, 5, 8)),
    (10.8, 3.8, (-3, 2, 4, 7)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_BRIGHT = ((0.5, 0.25), (3.1, 0.3), (4.9, 1), (9.5, 0.8), (12.6, 0.3))
SOUND_SHIMMER = ((1, 0.12), (3.4, 0.15), (5.2, 1), (8.8, 0.7), (12.4, 0.12))
SOUND_WEIGHT = ((1.5, 0.3), (3.3, 0.2), (5.0, 1), (10, 0.5), (13, 0.25))


@wp.struct
class Flower:
    petals: wp.array2d(dtype=float)  # lean, bend, length, width, brightness
    heart: int
    water: float
    time: float  # turns of the ripples
    glow: float


@wp.func
def petal_place(x: float, z: float, lean: float, bend: float):
    """(along, across) the curved middle line of a petal rooted at the origin."""
    c = wp.cos(lean)
    s = wp.sin(lean)
    u = c * x - s * z
    v = s * x + c * z
    if wp.abs(bend) < 0.01:
        return wp.vec2(v, u)
    side = wp.sign(bend)
    r = 1.0 / wp.abs(bend)
    u = u * side
    return wp.vec2(
        r * wp.atan2(v, r - u), side * (r - wp.sqrt((u - r) * (u - r) + v * v))
    )


@wp.func
def flower_at(f: Flower, x: float, z: float, fine: float, behind: float):
    """Brightness of the lotus at (x, z) above its root, painted over `behind`."""
    x = wp.abs(x)
    out = float(behind)
    for k in range(f.petals.shape[0]):
        if k == f.heart:
            r2 = x * x + (z - 0.62) * (z - 0.62) * 0.8
            out += f.glow * (0.9 * wp.exp(-r2 / 0.06) + 0.35 * wp.exp(-r2 / 0.25))
        at = petal_place(x, z, f.petals[k, 0], f.petals[k, 1])
        length = f.petals[k, 2]
        t = at[0] / length
        if t <= 0.0 or t >= 1.3:
            continue
        tt = wp.min(t, 0.9999)
        # round at the root, drawn out to a point
        wide = wp.pow(tt, 0.62) * wp.pow(1.0 - tt, 0.80) * 1.95
        wide = f.petals[k, 3] * wide * (1.0 - 0.22 * tt * tt)
        away = wp.abs(at[1]) - wide
        if t > 1.0:
            away = wp.sqrt(away * away + (t - 1.0) * (t - 1.0) * length * length)
        # the petal's shadow on those behind it
        out = out * (1.0 - 0.72 * wp.exp(-wp.max(away, 0.0) / 0.040))
        if t > 1.0:
            continue
        inside = wp.clamp(0.5 - away / fine, 0.0, 1.0)
        if inside <= 0.0:
            continue
        q = wp.clamp(at[1] / wp.max(wide, 1e-4), -1.0, 1.0)
        level = 0.07 + 0.62 * wp.pow(tt, 2.1)
        level = level * (0.80 + 0.42 * q * q) * (1.0 - 0.10 * q)
        lines = wp.pow(0.5 + 0.5 * wp.cos(6.2831853 * 4.5 * q), 7.0)
        fade = wp.clamp(tt * 4.0, 0.0, 1.0) * wp.clamp((1.0 - tt) * 2.6, 0.0, 1.0)
        level += 0.17 * lines * fade * (0.30 + tt)
        rim = wp.exp(-away * away / (0.0085 * 0.0085))
        level += rim * (0.22 + 0.85 * tt)
        level += 0.8 * wp.exp(-(1.0 - tt) * (1.0 - tt) / 0.006)
        out = out * (1.0 - inside) + inside * level * f.petals[k, 4]
    return out


@wp.kernel(module="unique")
def draw_kernel(image: wp.array2d(dtype=float), f: Flower, wide: float):
    """The lotus, its broken reflection, and rings spreading over the water."""
    i, j = wp.tid()
    cell = 2.0 * wide / float(image.shape[1])
    x = (float(j) + 0.5 - 0.5 * float(image.shape[1])) * cell
    z = (0.5 * float(image.shape[0]) - float(i) - 0.5) * cell
    fine = cell * 2.0
    depth = f.water - z
    # rings on the water, ellipses round the root
    r = wp.sqrt(x * x + 16.0 * (depth - 0.02) * (depth - 0.02))
    wave = wp.cos(6.2831853 * (r * 2.3 - f.time))
    ring = wp.pow(0.5 + 0.5 * wave, 8.0) * wp.exp(-1.25 * r * r)
    out = 0.60 * ring * wp.clamp(r * 2.0, 0.0, 1.0)
    if depth > 0.0:
        sway = wp.sin(92.0 * depth / (0.4 + depth) - 6.2831853 * f.time)
        sway = 0.035 * sway * wp.clamp(depth * 5.0, 0.0, 1.0)
        mirrored = flower_at(
            f, x + sway * (0.5 + wp.abs(x)), depth * 1.7, 4.0 * fine, 0.0
        )
        bands = 0.70 + 0.30 * wp.sin(150.0 * depth / (0.6 + depth) + 6.2831853 * f.time)
        out += mirrored * 0.48 * bands * wp.exp(-2.6 * depth)
    else:
        out = flower_at(f, x, -depth, fine, out)
    image[i, j] = out


def draw(flower, device):
    image = torch.zeros(ROWS, COLUMNS, device=device)
    wp.launch(
        draw_kernel,
        dim=image.shape,
        inputs=[wp.from_torch(image), flower, PATCH[0] / SCALE],
        device=device,
    )
    wp.synchronize()
    return image


def flower(opened, time, device):
    """The lotus from half closed (0) to open (1)."""
    rows = []
    for a, ka, b, kb, length, width, level in PETALS:
        lean = math.radians(a + (b - a) * opened)
        rows.append((lean, ka + (kb - ka) * opened, length, width, level))
    f = Flower()
    f.petals = wp.array(np.array(rows, np.float32), dtype=float, device=device)
    f.heart, f.water, f.time = HEART, WATER, float(time)
    f.glow = 0.9 + 0.4 * opened
    return f


# --- The room ---------------------------------------------------------------------
# x to the right, z up; the wall is y = 0 and everything stands in front of it (y < 0)
PICTURE = np.array([0.0, 0.0, 0.95])  # middle of the picture on the wall
GLASS = np.array([0.42, -2.7, -0.66])  # middle of the slab
THROW = 1.85  # the picture is this much larger than the glass
LAMP = GLASS + (GLASS - PICTURE) / (THROW - 1)
HALF = (1.02, 0.15, 0.98)  # half sizes of the slab: width, thickness, height
BEVEL = 0.09
INDEX = 1.5
SPREAD = 0.012  # how much more blue is bent than green, and green than red
PATCH = (THROW * (HALF[0] - BEVEL), THROW * (HALF[2] - BEVEL))  # half its lit wall
COLUMNS = 1280  # cells of light across the glass
ROWS = 4 * round(COLUMNS / 4 * PATCH[1] / PATCH[0])
CELL = 2 * PATCH[0] / COLUMNS  # on the wall
MAP = 2048  # texels of the wall's light, along each side
REACH = 2.6  # half the side of the square of wall they cover
DARK = 0.005  # light left between the petals
# the picture, blurred by this many cells, at each stage of the flow: far moves come first,
# while it is smooth, and the fine lines need only short ones
BLURS = (192, 96, 48, 24, 12, 6, 3, 1.3)
STEPS = 5  # in each stage
WAVES = 14  # in the surface while it only ripples


@wp.struct
class Bench:
    """The lamp, the glass and where the light goes."""

    lamp: wp.vec3
    picture: wp.vec3
    glass: wp.vec3
    half: wp.vec3
    bevel: float
    e1: wp.vec3  # the slab's own axes: width,
    e2: wp.vec3  # thickness,
    e3: wp.vec3  # and height
    throw_: float
    cell: float
    reach: float


@wp.func
def weights(f: float):
    """Cubic B-spline weights of the four points around."""
    g = 1.0 - f
    return wp.vec4(
        g * g * g / 6.0,
        (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0,
        (4.0 - 6.0 * g * g + 3.0 * g * g * g) / 6.0,
        f * f * f / 6.0,
    )


@wp.func
def mirror(i: int, n: int):
    if i < 0:
        return -1 - i
    if i >= n:
        return 2 * n - 1 - i
    return i


@wp.func
def spline(field: wp.array2d(dtype=wp.vec4), p: wp.vec2):
    rows = field.shape[0]
    columns = field.shape[1]
    x = wp.clamp(p[0], -0.5, float(columns) - 0.5)
    y = wp.clamp(p[1], -0.5, float(rows) - 0.5)
    j = wp.int32(wp.floor(x))
    i = wp.int32(wp.floor(y))
    wx = weights(x - float(j))
    wy = weights(y - float(i))
    total = wp.vec4(0.0, 0.0, 0.0, 0.0)
    for b in range(4):
        row = mirror(i + b - 1, rows)
        line = wp.vec4(0.0, 0.0, 0.0, 0.0)
        for a in range(4):
            line += wx[a] * field[row, mirror(j + a - 1, columns)]
        total += wy[b] * line
    return total


@wp.kernel(module="unique")
def flow_kernel(
    push: wp.array2d(dtype=wp.vec2),
    field: wp.array2d(dtype=wp.vec4),
    steps: int,
    coarse: float,
):
    """
    Carry each cell of light along v / density, where the density goes from one picture to
    another while t goes from 0 to 1. `field` holds (vx, vy, first picture, second) on a grid
    `coarse` times wider than the cells.
    """
    i, j = wp.tid()
    shift = wp.vec2(0.5, 0.5)
    home = wp.vec2(float(j), float(i))
    at = (home + push[i, j] + shift) / coarse - shift
    h = 1.0 / float(steps)
    for k in range(steps):
        t = float(k) * h
        a = spline(field, at)
        half = at + wp.vec2(a[0], a[1]) * (0.5 * h / (a[2] + t * (a[3] - a[2])))
        t = t + 0.5 * h
        b = spline(field, half)
        at = at + wp.vec2(b[0], b[1]) * (h / (b[2] + t * (b[3] - b[2])))
    push[i, j] = (at + shift) * coarse - shift - home


@wp.kernel(module="unique")
def land_kernel(
    land: wp.array2d(dtype=wp.vec2),
    push: wp.array2d(dtype=wp.vec2),
    b: Bench,
    index: float,
):
    """Where the light through cell (i, j) of the glass meets the wall: (x, z) from PICTURE."""
    i, j = wp.tid()
    u = (float(j) + 0.5 - 0.5 * float(land.shape[1])) * b.cell
    w = (0.5 * float(land.shape[0]) - float(i) - 0.5) * b.cell
    hit = b.glass + (u * b.e1 + w * b.e3) / b.throw_
    d = wp.normalize(hit - b.lamp)
    ci = wp.abs(wp.dot(d, b.e2))
    # how strongly a slope of the surface turns a ray at this slant, and when the slab
    # faces the wall
    power = wp.sqrt(index * index - 1.0 + ci * ci) - ci
    face = b.glass + wp.vec3(u, 0.0, w) / b.throw_ - b.lamp
    cf = face[1] / wp.length(face)
    usual = wp.sqrt(INDEX * INDEX - 1.0 + cf * cf) - cf
    ahead = -b.glass[1] / cf
    s = push[i, j] * b.cell
    d = d + power / usual / ahead * (s[0] * b.e1 - s[1] * b.e3)
    spot = hit - hit[1] / d[1] * d - b.picture
    land[i, j] = wp.vec2(spot[0], spot[2])


@wp.kernel(module="unique")
def splat_kernel(
    wall: wp.array3d(dtype=float),
    channel: int,
    land: wp.array2d(dtype=wp.vec2),
    b: Bench,
):
    """Each cell's light spread over the patch of wall it lands on, as a small ellipse."""
    i, j = wp.tid()
    rows = land.shape[0]
    columns = land.shape[1]
    size = wall.shape[1]
    scale = 0.5 * float(size) / b.reach
    i0 = wp.max(i - 1, 0)
    i1 = wp.min(i + 1, rows - 1)
    j0 = wp.max(j - 1, 0)
    j1 = wp.min(j + 1, columns - 1)
    here = land[i, j]
    lx = (land[i, j1] - land[i, j0]) * (scale / float(j1 - j0))
    ly = (land[i1, j] - land[i0, j]) * (scale / float(i1 - i0))
    s2 = 0.36
    cxx = s2 * (lx[0] * lx[0] + ly[0] * ly[0]) + 0.30
    cyy = s2 * (lx[1] * lx[1] + ly[1] * ly[1]) + 0.30
    cxy = -s2 * (lx[0] * lx[1] + ly[0] * ly[1])
    det = cxx * cyy - cxy * cxy
    rx = wp.min(2.9 * wp.sqrt(cxx), 60.0)
    ry = wp.min(2.9 * wp.sqrt(cyy), 60.0)
    x = (b.reach + here[0]) * scale - 0.5
    y = (b.reach - here[1]) * scale - 0.5
    x0 = wp.max(wp.int32(wp.ceil(x - rx)), 0)
    x1 = wp.min(wp.int32(wp.floor(x + rx)), size - 1)
    y0 = wp.max(wp.int32(wp.ceil(y - ry)), 0)
    y1 = wp.min(wp.int32(wp.floor(y + ry)), size - 1)
    light = wp.abs(wp.dot(wp.normalize(b.glass - b.lamp), b.e2))
    light = light / wp.abs(wp.normalize(b.glass - b.lamp)[1])
    gain = light * b.cell * b.cell * scale * scale / (6.2831853 * wp.sqrt(det)) * 1.015
    for v in range(y0, y1 + 1):
        for u in range(x0, x1 + 1):
            dx = float(u) - x
            dy = float(v) - y
            e = (cyy * dx * dx - 2.0 * cxy * dx * dy + cxx * dy * dy) / det
            if e < 8.4:
                wp.atomic_add(wall, channel, v, u, gain * wp.exp(-0.5 * e))


def turned_axes(yaw, pitch):
    """The slab's width, thickness and height axes, turned away from facing the wall."""
    c, s = math.cos(yaw), math.sin(yaw)
    k, h = math.cos(pitch), math.sin(pitch)
    return (c, s, 0.0), (-s * k, c * k, h), (s * h, -c * h, k)


class Light:
    """The picture's light on the wall, from the drawing and the turn of the glass."""

    def __init__(self, device):
        self.device = device
        b = Bench()
        b.lamp, b.picture, b.glass = (wp.vec3(*v) for v in (LAMP, PICTURE, GLASS))
        b.half, b.bevel, b.throw_ = wp.vec3(*HALF), BEVEL, THROW
        b.cell, b.reach = CELL, REACH
        self.bench = b
        self.face(0.0)
        self.stages = [
            self.stage(big, small) for big, small in zip((None, *BLURS), BLURS)
        ]
        line = [
            (torch.arange(n, device=device) + 0.5 - n / 2) * CELL
            for n in (COLUMNS, ROWS)
        ]
        self.x, self.y = line[0][None], line[1][:, None]
        # the darkness is deepest towards the edges of the glass
        self.rim = ((self.x / PATCH[0]) ** 4 + (self.y / PATCH[1]) ** 4).clamp(0, 1)
        self.land = wp.zeros((ROWS, COLUMNS), dtype=wp.vec2, device=device)
        self.wall = torch.zeros(3, MAP, MAP, device=device)
        self.warp_wall = wp.from_torch(self.wall)

    def face(self, yaw, pitch=0.0):
        b = self.bench
        b.e1, b.e2, b.e3 = (wp.vec3(*v) for v in turned_axes(yaw, pitch))

    def stage(self, big, small):
        """
        Fourier filters that turn the picture into the fields of one stage of the flow: the
        push (a Poisson equation with no flow through the edges) and the two densities.
        """
        coarse = 4 if small > 10 else 1  # smooth stages fit on a coarser grid
        rows, columns = 2 * ROWS // coarse, 2 * COLUMNS // coarse
        ky = torch.fft.fftfreq(rows, coarse, device=self.device)[:, None] * 2 * math.pi
        kx = torch.fft.rfftfreq(columns, coarse, device=self.device)[None] * 2 * math.pi
        k2 = kx**2 + ky**2
        second = torch.exp(-0.5 * k2 * small**2)
        first = torch.exp(-0.5 * k2 * big**2) if big else torch.zeros_like(k2)
        first[0, 0] = k2[0, 0] = 1
        # spline weights, and the centres of the coarse cells
        ready = 9 / ((2 + torch.cos(coarse * kx)) * (2 + torch.cos(coarse * ky)))
        ready = ready * torch.exp(0.5j * (coarse - 1) * (kx + ky)) / coarse**2
        flow = 1j * (second - first) / k2 / coarse
        return coarse, torch.stack((kx * flow, ky * flow, first + 0j, second)) * ready

    def push(self, picture):
        """
        How far, in cells of wall, each cell of the glass has to send its light to draw
        `picture`: even light carried along a flow that ends as the picture (Moser).
        """
        goal = picture + DARK * (1 - 0.6 * self.rim)
        goal = goal / goal.mean()
        wide = torch.cat((goal, goal.flip(1)), 1)
        waves = torch.fft.rfft2(torch.cat((wide, wide.flip(0)), 0))
        push = torch.zeros(ROWS, COLUMNS, 2, device=self.device)
        for coarse, filters in self.stages:
            rows, columns = ROWS // coarse, COLUMNS // coarse
            part = waves
            if coarse > 1:
                part = torch.cat((waves[:rows], waves[-rows:]))[:, : columns + 1]
            fields = torch.fft.irfft2(part * filters, s=(2 * rows, 2 * columns))
            fields = fields[:, :rows, :columns].permute(1, 2, 0).contiguous()
            wp.launch(
                flow_kernel,
                dim=(ROWS, COLUMNS),
                inputs=[
                    wp.from_torch(push, dtype=wp.vec2),
                    wp.from_torch(fields, dtype=wp.vec4),
                    STEPS,
                    float(coarse),
                ],
                device=self.device,
            )
            wp.synchronize()
        return push

    def water(self, turns):
        """A push like a pool's: waves running every way, `turns` of the loop along."""
        rng = np.random.default_rng(5)
        px = torch.zeros(ROWS, COLUMNS, device=self.device)
        py = torch.zeros_like(px)
        for k in range(WAVES):
            angle = 2.399963 * k + rng.uniform(-0.4, 0.4)
            length = 0.42 * (1.5 / 0.42) ** rng.uniform()
            pace = max(1, round(2.2 * (0.6 / length) ** 0.5))
            a, b = math.cos(angle), math.sin(angle)
            phase = (a * self.x + b * self.y) / length - pace * turns + rng.uniform()
            wave = torch.cos(2 * math.pi * phase) * 0.025 * length**0.35
            px += a * wave
            py += b * wave
        return torch.stack((px, py), -1) / CELL

    def shine(self, push):
        """Fill `wall` with the light, one plane per colour."""
        self.wall.zero_()
        push = wp.from_torch(push.contiguous(), dtype=wp.vec2)
        for channel in range(3):
            index = INDEX * (1 + SPREAD * (channel - 1) / 3)
            wp.launch(
                land_kernel,
                dim=(ROWS, COLUMNS),
                inputs=[self.land, push, self.bench, index],
                device=self.device,
            )
            wp.launch(
                splat_kernel,
                dim=(ROWS, COLUMNS),
                inputs=[self.warp_wall, channel, self.land, self.bench],
                device=self.device,
            )
        wp.synchronize()
        return self.wall


# --- What the camera sees ---------------------------------------------------------
TINT = (1.05, 0.27, 0.25)  # how fast glass swallows red, green and blue, per unit
WAVY = 0.30  # the relief is drawn this strong in the glass itself, or it would hardly look clear


@wp.struct
class Room:
    wall: wp.array3d(dtype=float)
    plaster: wp.array2d(dtype=wp.vec2)
    grain: float  # size of the plaster's tile
    planes: wp.array(dtype=wp.vec4)  # of the slab: normal and distance, on its own axes
    push: wp.array2d(dtype=wp.vec2)
    gain: float
    index: float
    tint: wp.vec3


@wp.func
def wall_light(room: Room, b: Bench, x: float, z: float):
    """The light that lands at (x, z), one number per colour."""
    size = room.wall.shape[1]
    scale = 0.5 * float(size) / b.reach
    u = (b.reach + x - b.picture[0]) * scale - 0.5
    v = (b.reach - z + b.picture[2]) * scale - 0.5
    j = wp.int32(wp.floor(u))
    i = wp.int32(wp.floor(v))
    if i < 0 or j < 0 or i >= size - 1 or j >= size - 1:
        return wp.vec3(0.0, 0.0, 0.0)
    fx = u - float(j)
    fy = v - float(i)
    out = wp.vec3(0.0, 0.0, 0.0)
    for c in range(3):
        top = room.wall[c, i, j] * (1.0 - fx) + room.wall[c, i, j + 1] * fx
        low = room.wall[c, i + 1, j] * (1.0 - fx) + room.wall[c, i + 1, j + 1] * fx
        out[c] = top * (1.0 - fy) + low * fy
    return out


@wp.func
def lamp_colour(light: wp.vec3):
    """Rose where there is little light, gold where there is more, white where it is hot."""
    level = (light[0] + light[1] + light[2]) / 3.0
    rose = wp.vec3(0.95, 0.30, 0.27)
    gold = wp.vec3(1.10, 0.49, 0.085)
    white = wp.vec3(1.20, 0.88, 0.56)
    a = wp.smoothstep(0.0, 1.5, level)
    b = wp.smoothstep(2.6, 8.5, level)
    tone = rose * (1.0 - a) + gold * a
    tone = tone * (1.0 - b) + white * b
    # like film: dim light a little dimmer, so the bright lines stand out
    return wp.cw_mul(tone, light) * (0.42 + 0.58 * wp.smoothstep(0.1, 2.0, level))


@wp.func
def wall_colour(room: Room, b: Bench, x: float, z: float):
    n = room.plaster.shape[0]
    u = x / room.grain * float(n)
    v = z / room.grain * float(n)
    j = wp.int32(wp.floor(u))
    i = wp.int32(wp.floor(v))
    fx = u - float(j)
    fy = v - float(i)
    j0 = ((j % n) + n) % n
    i0 = ((i % n) + n) % n
    j1 = (j0 + 1) % n
    i1 = (i0 + 1) % n
    top = room.plaster[i0, j0] * (1.0 - fx) + room.plaster[i0, j1] * fx
    low = room.plaster[i1, j0] * (1.0 - fx) + room.plaster[i1, j1] * fx
    slope = top * (1.0 - fy) + low * fy
    toward = wp.normalize(b.lamp - wp.vec3(x, 0.0, z))
    # bumps facing the lamp, which shines up from below
    relief = wp.clamp(
        1.0 + 1.6 * (slope[0] * toward[0] + slope[1] * toward[2]), 0.3, 1.8
    )
    light = lamp_colour(wall_light(room, b, x, z))
    far = x * x + (z - 0.6) * (z - 0.6)
    dim = wp.vec3(0.0105, 0.0100, 0.0200) * (0.35 + wp.exp(-0.10 * far))
    sky = 1.0 + 1.0 * slope[1] - 0.5 * slope[0]
    return 0.235 * light * relief + dim * sky


@wp.func
def window(x: float, low: float, high: float, soft: float):
    return wp.smoothstep(low - soft, low + soft, x) * (
        1.0 - wp.smoothstep(high - soft, high + soft, x)
    )


@wp.func
def room_light(b: Bench, o: wp.vec3, d: wp.vec3, sparks: float):
    """The dark room on the camera's side: two soft boxes, a strip, and the lamp."""
    p = o - b.glass
    # where the ray meets a big ball round the glass, so near lights shift as they should
    k = wp.dot(p, d)
    t = -k + wp.sqrt(wp.max(k * k - wp.dot(p, p) + 36.0, 0.0))
    q = wp.normalize(p + t * d)
    side = wp.atan2(q[0], -q[1])
    rise = wp.asin(wp.clamp(q[2], -1.0, 1.0))
    out = wp.vec3(0.010, 0.010, 0.020) * (1.0 + q[2])
    left = window(side, -0.98, -0.74, 0.03) * window(rise, -0.25, 0.85, 0.05)
    out += wp.vec3(1.0, 0.86, 0.68) * left * (1.5 + 2.6 * rise)
    right = window(side, 0.66, 0.86, 0.03) * window(rise, -0.5, 1.0, 0.05)
    out += wp.vec3(0.45, 0.72, 1.0) * right * (1.5 + 1.6 * rise)
    top = window(rise, 0.95, 1.25, 0.05)
    out += wp.vec3(0.55, 0.70, 1.0) * top * 1.4
    # small lamps far back in the room, which only the cut edges of the glass pick up
    spark = wp.sin(side * 7.0 + 1.0) * wp.sin(rise * 9.0 + 0.6 + 2.0 * side)
    out += wp.vec3(1.0, 0.74, 0.46) * wp.smoothstep(0.93, 0.99, spark) * 7.0 * sparks
    to = wp.normalize(b.lamp - o)
    off = wp.acos(wp.clamp(wp.dot(to, d), -1.0, 1.0))
    out += wp.vec3(1.0, 0.72, 0.42) * (
        22.0 * wp.exp(-off * off / 0.0009) + 2.2 * wp.exp(-off / 0.10)
    )
    return out


@wp.func
def seen(room: Room, b: Bench, o: wp.vec3, d: wp.vec3, sparks: float):
    """Light along a ray that is outside the glass."""
    if d[1] > 1e-4:
        t = -o[1] / d[1]
        p = o + t * d
        return wall_colour(room, b, p[0], p[2])
    return room_light(b, o, d, sparks)


@wp.func
def waves_at(room: Room, b: Bench, u: float, w: float):
    """Slope of the glass's gently wavy faces at (u, w)."""
    rows = room.push.shape[0]
    columns = room.push.shape[1]
    x = u * b.throw_ / b.cell + 0.5 * float(columns) - 0.5
    y = 0.5 * float(rows) - 0.5 - w * b.throw_ / b.cell
    if x < 0.0 or y < 0.0 or x >= float(columns) - 1.0 or y >= float(rows) - 1.0:
        return wp.vec2(0.0, 0.0)
    j = wp.int32(x)
    i = wp.int32(y)
    fx = x - float(j)
    fy = y - float(i)
    top = room.push[i, j] * (1.0 - fx) + room.push[i, j + 1] * fx
    low = room.push[i + 1, j] * (1.0 - fx) + room.push[i + 1, j + 1] * fx
    s = (top * (1.0 - fy) + low * fy) * room.gain
    return wp.vec2(s[0], -s[1])


@wp.func
def mirror_part(c: float, index: float):
    """Fresnel: the share of light a clean glass surface reflects at cosine c, from outside."""
    g = wp.sqrt(index * index - 1.0 + c * c)
    a = (g - c) / (g + c)
    e = (c * (g + c) - 1.0) / (c * (g - c) + 1.0)
    return 0.5 * a * a * (1.0 + e * e)


@wp.func
def through_glass(room: Room, b: Bench, o: wp.vec3, d: wp.vec3, colour: wp.vec3):
    """
    Trace a ray into the slab, an exact convex solid of flat planes, and through its
    reflections inside. Returns false when it misses.
    """
    at = o - b.glass
    p = wp.vec3(wp.dot(at, b.e1), wp.dot(at, b.e2), wp.dot(at, b.e3))
    v = wp.vec3(wp.dot(d, b.e1), wp.dot(d, b.e2), wp.dot(d, b.e3))
    enter = float(-1e9)
    leave = float(1e9)
    face = int(-1)
    for k in range(room.planes.shape[0]):
        q = room.planes[k]
        n = wp.vec3(q[0], q[1], q[2])
        speed = wp.dot(n, v)
        gap = q[3] - wp.dot(n, p)
        if wp.abs(speed) < 1e-7:
            continue
        t = gap / speed
        if speed < 0.0:
            if t > enter:
                enter = t
                face = k
        else:
            leave = wp.min(leave, t)
    if enter >= leave or enter < 0.0:
        return wp.vec4(0.0, 0.0, 0.0, 0.0)
    p = p + enter * v
    q = room.planes[face]
    n = wp.vec3(q[0], q[1], q[2])
    if face < 2:
        s = waves_at(room, b, p[0], p[2])
        n = wp.normalize(n + wp.vec3(s[0], 0.0, s[1]))
    c = wp.max(-wp.dot(n, v), 1e-3)
    share = mirror_part(c, room.index)
    r = v + 2.0 * c * n
    cut = wp.where(face < 2, 0.0, 1.0)
    out = share * seen(
        room, b, b.glass + p[0] * b.e1 + p[1] * b.e2 + p[2] * b.e3,
        r[0] * b.e1 + r[1] * b.e2 + r[2] * b.e3, cut,
    )  # fmt: skip
    eta = 1.0 / room.index
    v = wp.normalize(eta * v + (eta * c - wp.sqrt(1.0 - eta * eta * (1.0 - c * c))) * n)
    part = wp.cw_mul(wp.vec3(1.0, 1.0, 1.0), colour) * (1.0 - share)
    for bounce in range(7):
        run = float(1e9)
        side = int(0)
        for k in range(room.planes.shape[0]):
            q = room.planes[k]
            n = wp.vec3(q[0], q[1], q[2])
            speed = wp.dot(n, v)
            if speed > 1e-6:
                t = (q[3] - wp.dot(n, p)) / speed
                if t < run:
                    run = t
                    side = k
        run = wp.max(run, 0.0)
        p = p + run * v
        fade = wp.vec3(
            wp.exp(-run * room.tint[0]),
            wp.exp(-run * room.tint[1]),
            wp.exp(-run * room.tint[2]),
        )
        # a little light is always wandering about inside the slab
        glow = wp.vec3(0.004, 0.030, 0.032) * (1.0 - wp.exp(-0.9 * run))
        out += wp.cw_mul(part, glow)
        part = wp.cw_mul(part, fade)
        q = room.planes[side]
        n = wp.vec3(q[0], q[1], q[2])
        if side < 2:
            s = waves_at(room, b, p[0], p[2])
            n = wp.normalize(n + wp.vec3(s[0], 0.0, s[1]))
        c = wp.max(wp.dot(n, v), 1e-4)
        k2 = 1.0 - room.index * room.index * (1.0 - c * c)
        share = float(1.0)
        if k2 > 0.0:
            outside = wp.sqrt(k2)
            share = mirror_part(wp.max(outside, 1e-3), room.index)
            e = room.index * v + (outside - room.index * c) * n
            light = seen(
                room, b, b.glass + p[0] * b.e1 + p[1] * b.e2 + p[2] * b.e3,
                wp.normalize(e[0] * b.e1 + e[1] * b.e2 + e[2] * b.e3),
                wp.where(side < 2, cut, 1.0),
            )  # fmt: skip
            out += wp.cw_mul(part, light) * (1.0 - share)
        part = part * share
        if wp.max(part[0], wp.max(part[1], part[2])) < 0.01:
            break
        v = v - 2.0 * c * n
        v = wp.normalize(v)
    return wp.vec4(out[0], out[1], out[2], 1.0)


@wp.kernel(module="unique")
def look_kernel(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    b: Bench,
    room: Room,
    beam: wp.array2d(dtype=float),
    few: int,
    many: int,
):
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    total = wp.vec3(0.0, 0.0, 0.0)
    count = int(few)
    done = int(0)
    white = wp.vec3(1.0, 1.0, 1.0)
    while done < count:
        u = 0.7548777 * float(done) + 0.5
        v = 0.5698403 * float(done) + 0.5
        u = u - wp.floor(u)
        v = v - wp.floor(v)
        o, d = primary(view, float(x) + u, float(y) + v, width, height)
        got = through_glass(room, b, o, d, white)
        if got[3] > 0.0:
            count = many
            c = wp.vec3(got[0], got[1], got[2])
        else:
            c = seen(room, b, o, d, 0.0)
        total += wp.min(c, wp.vec3(6.0, 6.0, 6.0))
        done += 1
    # the beam was drawn at half size
    fx = wp.clamp(0.5 * float(x) - 0.25, 0.0, float(beam.shape[1]) - 1.001)
    fy = wp.clamp(0.5 * float(y) - 0.25, 0.0, float(beam.shape[0]) - 1.001)
    j = wp.int32(fx)
    i = wp.int32(fy)
    fx = fx - float(j)
    fy = fy - float(i)
    haze = (beam[i, j] * (1.0 - fx) + beam[i, j + 1] * fx) * (1.0 - fy)
    haze += (beam[i + 1, j] * (1.0 - fx) + beam[i + 1, j + 1] * fx) * fy
    image[y, x] = total / float(count) + haze * wp.vec3(1.0, 0.68, 0.38)


@wp.kernel(module="unique")
def beam_kernel(
    beam: wp.array2d(dtype=float),
    view: View,
    b: Bench,
    soft: wp.array2d(dtype=float),
    turn: float,
    steps: int,
):
    """Dust in the lamp's beam: even up to the glass, then gathering into the picture."""
    y, x = wp.tid()
    o, d = primary(
        view, float(x) + 0.5, float(y) + 0.5, float(beam.shape[1]), float(beam.shape[0])
    )
    far = float(12.0)
    if d[1] > 1e-4:
        far = wp.min(far, -o[1] / d[1])
    size = float(soft.shape[0])
    state = wp.rand_init(3)
    drift = wp.vec3(wp.cos(6.2831853 * turn), wp.sin(6.2831853 * turn), 0.0) * 0.35
    step = far / float(steps)
    total = float(0.0)
    for k in range(steps):
        p = o + (float(k) + 0.5) * step * d
        a = p - b.lamp
        run = wp.dot(b.glass - b.lamp, b.e2) / wp.dot(a, b.e2)
        if run <= 0.0:
            continue
        hit = b.lamp + run * a - b.glass
        u = wp.abs(wp.dot(hit, b.e1)) / (b.half[0] - b.bevel)
        w = wp.abs(wp.dot(hit, b.e3)) / (b.half[2] - b.bevel)
        inside = (1.0 - wp.smoothstep(0.90, 1.06, u)) * (
            1.0 - wp.smoothstep(0.90, 1.06, w)
        )
        # `run` is above 1 before the glass and below 1 behind it
        before = wp.smoothstep(0.94, 1.06, run)
        total += before * inside * wp.min(run * run, 9.0) * 0.16
        if before >= 1.0:
            continue
        goal = b.lamp - b.lamp[1] / a[1] * a - b.picture
        fx = (0.5 + 0.5 * goal[0] / b.reach) * size - 0.5
        fy = (0.5 - 0.5 * goal[2] / b.reach) * size - 0.5
        light = float(0.0)
        if fx >= 0.0 and fy >= 0.0 and fx < size - 1.001 and fy < size - 1.001:
            j = wp.int32(fx)
            i = wp.int32(fy)
            fx = fx - float(j)
            fy = fy - float(i)
            light = (soft[i, j] * (1.0 - fx) + soft[i, j + 1] * fx) * (1.0 - fy)
            light += (soft[i + 1, j] * (1.0 - fx) + soft[i + 1, j + 1] * fx) * fy
        near = hit + b.glass - b.lamp
        whole = wp.length(b.lamp - b.lamp[1] / near[1] * near - b.lamp) - wp.length(
            near
        )
        part = wp.clamp(
            (wp.length(a) - wp.length(near)) / wp.max(whole, 1e-3), 0.0, 1.0
        )
        part = wp.smoothstep(0.0, 0.85, part)
        dust = 1.0 + 0.5 * noise3(p * 1.1 + drift, state)
        total += (
            (1.0 - before)
            * (0.5 * inside * (1.0 - part) + light * part)
            * run
            * run
            * dust
            * 1.7
        )
    beam[y, x] = total * step


def slab_planes():
    """The glass as 18 planes: six faces (the two large ones first), bevels, blunt corners."""
    a, h, c = HALF
    planes = [(0, 1, 0, h), (0, -1, 0, h), (1, 0, 0, a), (-1, 0, 0, a), (0, 0, 1, c), (0, 0, -1, c)]  # fmt: skip
    deep = 0.62 * BEVEL
    size = math.hypot(deep, BEVEL)
    for front in (1, -1):
        for side in (1, -1):
            lean, up = side * deep / size, front * BEVEL / size
            planes.append((lean, up, 0, (a * deep + (h - deep) * BEVEL) / size))
            planes.append((0, up, lean, (c * deep + (h - deep) * BEVEL) / size))
    k = 1 / math.sqrt(2)
    for side in (1, -1):
        for top in (1, -1):
            planes.append((side * k, 0, top * k, (a + c - 0.05) * k))
    return np.array(planes, np.float32)


def plaster_slopes(device, size=1024, seed=4):
    """Slopes of a hand-trowelled plaster wall, as a tile that repeats without a seam."""
    rng = torch.Generator(device).manual_seed(seed)
    white = torch.fft.rfft2(torch.randn(3, size, size, generator=rng, device=device))
    ky = torch.fft.fftfreq(size, 1 / size, device=device)[:, None]
    kx = torch.fft.rfftfreq(size, 1 / size, device=device)[None]
    k = torch.sqrt(kx**2 + ky**2)
    along, across = 0.8 * kx + 0.6 * ky, 0.8 * ky - 0.6 * kx
    strokes = torch.exp(-((along / 12) ** 2) - (across / 26) ** 2)
    lumps = torch.exp(-((k / 22) ** 2))
    sand = torch.exp(-((k / 150) ** 2)) * (k > 30)
    slopes = []
    height = sum(
        level * w * f / torch.sqrt((f**2 * k**2).mean())
        for level, w, f in zip((0.7, 0.7, 0.7), white, (strokes, lumps, sand))
    )
    for q in (kx, ky):
        slopes.append(torch.fft.irfft2(1j * q * height, s=(size, size)))
    slopes = torch.stack(slopes, -1)
    return (slopes / slopes.std() * 0.085).contiguous()


def turned(t):
    """Smooth step from 0 to 1 with no jerk at either end."""
    t = np.clip(t, 0, 1)
    return t * t * t * (t * (6 * t - 15) + 10)


def around(keys):
    """A smooth periodic curve through (seconds, values...) keys."""
    times = [k[0] for k in keys] + [DURATION + keys[0][0]]
    values = np.array([k[1:] for k in keys] + [keys[0][1:]], float)
    return CubicSpline(times, values, bc_type="periodic")


# --- The story --------------------------------------------------------------------
# (seconds, yaw, pitch) of the slab in degrees; 0, 0 faces the wall
TURN = (
    (0.0, -34, -8),
    (1.7, -34, 6),
    (3.3, -13, 7),
    (4.7, 0, 0),
    (7.5, 1.5, -1),
    (10.3, 0, 0),
    (11.8, 20, -2),
    (13.3, 14, -17),
)
# (seconds, eye x, y, z, target x, z)
CAMERA = (
    (0.0, 3.0, -7.5, 0.9, 0.16, 0.12),
    (2.5, 2.7, -7.6, 0.75, 0.14, 0.12),
    (5.0, 1.6, -7.5, 0.9, 0.10, 0.25),
    (7.6, -0.5, -5.7, 1.75, 0.0, 0.85),
    (9.6, -0.35, -5.4, 1.75, 0.0, 0.90),
    (12.3, 1.3, -7.1, 1.15, 0.16, 0.25),
)
LENS = 0.44  # tangent of half the vertical field of view
GATHER = (2.9, 4.7)  # seconds: the ripples become the picture
SCATTER = (10.6, 12.6)  # and the picture ripples again
BLOOM = (3.3, 8.2)  # the lotus opens
SHIMMER = 0.07  # of the ripples stays in the picture


class Scene:
    def __init__(self, width=WIDTH, height=HEIGHT):
        self.canvas = Canvas(width, height)
        device = self.device = self.canvas.device
        self.light = Light(device)
        self.turn, self.path = around(TURN), around(CAMERA)
        self.beam = torch.zeros(height // 2, width // 2, device=device)
        self.warp_beam = wp.from_torch(self.beam)
        self.plaster = plaster_slopes(device)
        room = Room()
        room.wall = self.light.warp_wall
        room.plaster = wp.from_torch(self.plaster, dtype=wp.vec2)
        room.grain = 2.6
        room.planes = wp.array(slab_planes(), dtype=wp.vec4, device=device)
        room.index, room.tint = INDEX, wp.vec3(*TINT)
        # half of the bending at each face; push is in cells of wall, 3.2 away
        room.gain = WAVY * CELL / 3.2 / (INDEX - 1) / 2
        self.room = room
        self.haze = gaussian_kernel(3.0, torch.device(device))

    def picture_part(self, t):
        rise, fall = GATHER, SCATTER
        return float(
            turned((t - rise[0]) / (rise[1] - rise[0]))
            * (1 - turned((t - fall[0]) / (fall[1] - fall[0])))
        )

    def render(self, t, seed=0):
        t = t % DURATION
        light = self.light
        yaw, pitch = np.radians(self.turn(t))
        light.face(yaw, pitch)
        part = self.picture_part(t)
        push = light.water(t / DURATION) * (1 - (1 - SHIMMER) * part)
        if part > 0:
            opened = 0.36 + 0.64 * turned((t - BLOOM[0]) / (BLOOM[1] - BLOOM[0]))
            # ripples leave the flower about once a second
            drawing = draw(flower(opened, 14 * t / DURATION, self.device), self.device)
            push = push + part * light.push(drawing)
        wall = light.shine(push)
        self.room.push = wp.from_torch(push.contiguous(), dtype=wp.vec2)

        *eye, tx, tz = self.path(t)
        view = camera(eye, (tx, 0.0, tz), LENS)
        small = torch.nn.functional.avg_pool2d(wall.mean(0)[None, None], 8)[0, 0]
        small = blur(small[..., None], self.haze)[..., 0].contiguous()
        wp.launch(
            beam_kernel,
            dim=self.beam.shape,
            inputs=[
                self.warp_beam,
                view,
                light.bench,
                wp.from_torch(small),
                t / DURATION,
                128,
            ],
            device=self.device,
        )
        self.beam *= 0.044 * (1 - 0.74 * part)  # the eye adapts to the bright flower
        self.canvas.draw(
            look_kernel, view, light.bench, self.room, self.warp_beam, 4, 10
        )
        return self.canvas.finish(seed, bloom=0.16)


def soundtrack(sound, rng):
    """Ambient loop. The chords, the choir and the drone open as the lotus appears."""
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
    A magic window. Each frame draws a lotus (curved petals, a reflection, rings on water) and
    finds where even light must go to draw it, with Moser's density flow: v = grad(phi) /
    density, where phi solves a Poisson equation with no flow through the edges (FFT of the
    mirrored picture). The flow runs in stages from a very blurred picture to the sharp one,
    so the long moves happen while everything is smooth; the result is free of ripples and
    grain. Each ray's push on the wall, divided by the distance, is the slope it needs.

    The light is then followed from the lamp through the slab, at whatever angle it stands,
    with Snell's law for a weak slope and a little dispersion, and every cell of light is
    spread over the wall as the small ellipse the mapping makes of it, so folds become true
    caustics. The camera's rays are traced through the slab as an exact solid of 18 planes
    with Fresnel reflection, total internal reflection and absorption.

    Liberties: the slopes come from the flow as they are (they are not exactly the gradient
    of one height map), the relief is drawn in the glass at WAVY of its strength, the lamp
    lights only the slab, and the surface changes from plain waves to the lotus and back as
    the glass turns. Everything is a periodic function of time, so the video loops.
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
