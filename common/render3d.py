"""
A small studio for the 3D Art Reels (docs/3D_ART_GUIDE.md), on NVIDIA Warp.

`lit_kernel(distance, material)` turns two Warp functions into a complete renderer: it
marches rays through a distance field and lights what they hit with a large soft key, a sky
fill, a rim light, ambient occlusion, soft shadows and mirror reflections of a studio.
Scenes that need their own ray logic (curved space, transparent films, meshes) use the
pieces: `View`, `Studio`, `primary`, `studio_light`, `backdrop`.

    @wp.func
    def ball(p: wp.vec3, s: Studio): return wp.length(p) - s.a
    @wp.func
    def brass(p: wp.vec3, n: wp.vec3, d: wp.vec3, s: Studio): ...   # returns a Material
    shade = lit_kernel(ball, brass)
"""

import math

import numpy as np
import torch
import warp as wp

from common.gpu import blur, develop, gaussian_kernel, wide_blur
from common.video import HEIGHT, WIDTH


@wp.struct
class View:
    eye: wp.vec3
    forward: wp.vec3
    right: wp.vec3
    up: wp.vec3
    lens: float  # tan(half the vertical field of view)
    ortho: float  # above 0: parallel rays, this half-height in scene units


@wp.struct
class Studio:
    key: wp.vec3  # direction of the main light
    rim: wp.vec3
    key_colour: wp.vec3
    rim_colour: wp.vec3
    sky: wp.vec3  # fill light from above
    ground: wp.vec3  # and from below
    back: wp.vec3  # backdrop colour
    fog: float
    shadow: float  # 0 no shadows, 1 full
    softness: float  # of the shadows: 8 soft, 60 hard
    stride: float  # fraction of the distance to step; below 1 for approximate fields
    far: float
    bounces: int
    # free numbers for the scene
    a: float
    b: float
    c: float
    d: float
    e: float


@wp.struct
class Material:
    colour: wp.vec3
    metal: float
    rough: float
    gloss: float  # reflectance seen face on, for non-metals
    glow: wp.vec3


@wp.func
def soft_step(x: float, edge: float, sharp: float):
    return 1.0 / (1.0 + wp.exp(-(x - edge) * sharp))


@wp.func
def smooth_min(a: float, b: float, k: float):
    h = wp.max(k - wp.abs(a - b), 0.0) / k
    return wp.min(a, b) - h * h * k * 0.25


@wp.func
def box(p: wp.vec3, half: wp.vec3, bevel: float):
    q = wp.vec3(
        wp.abs(p[0]) - half[0] + bevel,
        wp.abs(p[1]) - half[1] + bevel,
        wp.abs(p[2]) - half[2] + bevel,
    )
    outside = wp.length(
        wp.vec3(wp.max(q[0], 0.0), wp.max(q[1], 0.0), wp.max(q[2], 0.0))
    )
    return outside + wp.min(wp.max(q[0], wp.max(q[1], q[2])), 0.0) - bevel


@wp.func
def spectrum(x: float):
    """Soap-film colours for a film `x` wavelengths thick."""
    return wp.vec3(
        0.5 - 0.5 * wp.cos(6.2831853 * x),
        0.5 - 0.5 * wp.cos(6.2831853 * x * 1.20),
        0.5 - 0.5 * wp.cos(6.2831853 * x * 1.45),
    )


@wp.func
def noise3(p: wp.vec3, state: wp.uint32):
    """Four octaves of smooth noise, about -1..1."""
    total = float(0.0)
    size = float(0.55)
    q = wp.vec3(p[0], p[1], p[2])
    for _ in range(4):
        total += size * wp.noise(state, q)
        q = q * 2.03 + wp.vec3(3.1, 1.7, 5.3)
        size = size * 0.5
    return total * 1.6


@wp.func
def primary(view: View, x: float, y: float, width: float, height: float):
    """Origin and direction of the ray through pixel (x, y)."""
    px = (x - 0.5 * width) / (0.5 * height)
    py = (0.5 * height - y) / (0.5 * height)
    o = view.eye
    d = wp.normalize(
        view.forward + px * view.lens * view.right + py * view.lens * view.up
    )
    if view.ortho > 0.0:
        o = view.eye + view.ortho * (px * view.right + py * view.up)
        d = view.forward
    return o, d


@wp.func
def studio_light(d: wp.vec3, s: Studio):
    """What a mirror sees: a big soft key, a tall rim strip, a dim sky, a dark floor."""
    lift = 0.5 + 0.5 * d[2]
    out = s.ground * (1.0 - lift) * 0.5 + s.sky * lift * lift * 0.7
    out += s.key_colour * 2.2 * soft_step(wp.dot(d, s.key), 0.88, 38.0)
    flat = wp.vec3(s.rim[0], s.rim[1], 0.0)
    side = wp.dot(wp.normalize(wp.vec3(d[0], d[1], 1e-5)), wp.normalize(flat))
    tall = soft_step(d[2], -0.15, 14.0) * (1.0 - soft_step(d[2], 0.80, 14.0))
    out += s.rim_colour * 1.6 * soft_step(side, 0.955, 90.0) * tall
    return out


@wp.func
def near_light(view: View, p: wp.vec3, d: wp.vec3):
    """With parallel rays, bend a mirror direction by the place on screen, as near lamps would."""
    if view.ortho <= 0.0:
        return d
    q = p - view.eye
    side = wp.dot(q, view.right)
    rise = wp.dot(q, view.up)
    return wp.normalize(d + 0.30 * (side * view.right + rise * view.up))


@wp.func
def backdrop(x: float, y: float, width: float, height: float, s: Studio):
    px = (x - 0.5 * width) / (0.5 * height)
    py = (0.5 * height - y) / (0.5 * height)
    return s.back * (0.35 + 1.1 * wp.exp(-3.2 * (px * px * 1.4 + py * py)))


def lit_kernel(distance, material):
    """A Warp kernel shading the surface distance(p, studio) = 0 made of material(...)."""

    @wp.kernel(module="unique")
    def shade(
        image: wp.array2d(dtype=wp.vec3), view: View, s: Studio, samples: int, seed: int
    ):
        y, x = wp.tid()
        width = float(image.shape[1])
        height = float(image.shape[0])
        rng = wp.rand_init(seed, y * image.shape[1] + x)
        shift = wp.randf(rng)
        total = wp.vec3(0.0, 0.0, 0.0)
        for k in range(samples):
            u = (float(k) + 0.5) / float(samples)
            v = 0.6180340 * float(k) + 0.37
            v = v - wp.floor(v)
            o, d = primary(view, float(x) + u, float(y) + v, width, height)
            pixel = view.lens / (0.5 * height)
            through = wp.vec3(1.0, 1.0, 1.0)
            out = wp.vec3(0.0, 0.0, 0.0)
            travelled = float(0.0)
            for bounce in range(s.bounces + 1):
                t = float(0.0)
                hit = int(0)
                for _ in range(260):
                    h = distance(o + t * d, s)
                    eps = 0.0003 + 0.35 * pixel * (travelled + t)
                    if view.ortho > 0.0:
                        eps = 0.0006
                    if h < eps:
                        hit = 1
                        break
                    t += h * s.stride
                    if t > s.far:
                        break
                if hit == 0:
                    if bounce == 0:
                        out += backdrop(float(x) + u, float(y) + v, width, height, s)
                    else:
                        out += wp.cw_mul(
                            through, studio_light(near_light(view, o, d), s)
                        )
                    break
                p = o + t * d
                travelled += t
                e = wp.max(0.0005, 0.5 * pixel * travelled)
                n = wp.normalize(
                    wp.vec3(1.0, -1.0, -1.0)
                    * distance(p + e * wp.vec3(1.0, -1.0, -1.0), s)
                    + wp.vec3(-1.0, -1.0, 1.0)
                    * distance(p + e * wp.vec3(-1.0, -1.0, 1.0), s)
                    + wp.vec3(-1.0, 1.0, -1.0)
                    * distance(p + e * wp.vec3(-1.0, 1.0, -1.0), s)
                    + wp.vec3(1.0, 1.0, 1.0)
                    * distance(p + e * wp.vec3(1.0, 1.0, 1.0), s)
                    + wp.vec3(1e-9, 0.0, 0.0)
                )
                m = material(p, n, d, s)
                open_ = float(1.0)
                reach = float(0.02)
                for _ in range(5):
                    gap = distance(p + reach * n, s)
                    open_ -= 0.17 * wp.max(reach - gap, 0.0) / reach
                    reach = reach * 2.1
                open_ = wp.max(open_, 0.04)
                facing = wp.max(wp.dot(n, s.key), 0.0)
                lit = float(1.0)
                if facing > 0.0 and s.shadow > 0.0 and bounce < 2:
                    q = float(0.01)
                    for _ in range(70):
                        h = distance(p + (2.0 * e) * n + q * s.key, s)
                        lit = wp.min(lit, s.softness * h / q)
                        q += wp.max(h * s.stride, 0.006)
                        if lit < 0.003 or q > 7.0:
                            break
                    lit = 1.0 - s.shadow * (1.0 - wp.clamp(lit, 0.0, 1.0))
                back = wp.max(wp.dot(n, s.rim), 0.0)
                lift = 0.5 + 0.5 * n[2]
                light = s.key_colour * 2.4 * facing * lit
                light += (s.sky * lift + s.ground * (1.0 - lift)) * open_
                light += s.rim_colour * 0.8 * back * open_
                look = wp.max(-wp.dot(n, d), 0.0)
                glance = (1.0 - look) * (1.0 - look)
                glance = glance * glance * (1.0 - look)
                fade = wp.exp(-s.fog * travelled)
                part = wp.cw_mul(m.colour, light) * (1.0 - m.metal) + m.glow
                shown = part * fade + s.back * 1.1 * (1.0 - fade)
                out += wp.cw_mul(through, shown)
                white = wp.vec3(1.0, 1.0, 1.0)
                mirror = (m.colour + (white - m.colour) * glance) * m.metal
                sheen = m.gloss + (1.0 - m.gloss) * glance * wp.min(1.0, m.gloss * 14.0)
                mirror += white * sheen * (1.0 - m.metal)
                through = wp.cw_mul(through, mirror) * fade * (0.35 + 0.65 * open_)
                if wp.max(through[0], wp.max(through[1], through[2])) < 0.012:
                    break
                if (
                    bounce == s.bounces
                ):  # out of bounces: the studio stands in for the rest
                    mirrored = wp.normalize(d + 2.0 * look * n)
                    out += wp.cw_mul(
                        through, studio_light(near_light(view, p, mirrored), s)
                    )
                    break
                # rough surfaces scatter the mirror ray a little, evenly over the samples
                turn = 2.3999632 * float(k) + 6.2831853 * shift
                size = m.rough * wp.sqrt(u)
                side = wp.normalize(wp.cross(n, wp.vec3(0.31, 0.17, 0.93)))
                d = d + 2.0 * look * n
                d = wp.normalize(
                    d + size * (wp.cos(turn) * side + wp.sin(turn) * wp.cross(n, side))
                )
                o = p + (3.0 * e) * n
            total += wp.min(out, wp.vec3(5.0, 5.0, 5.0))
        image[y, x] = total / float(samples)

    return shade


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def camera(eye, target, lens=0.4, up=(0, 0, 1), roll=0.0, ortho=0.0) -> View:
    forward = unit(np.subtract(target, eye))
    right = unit(np.cross(forward, up))
    above = np.cross(right, forward)
    view = View()
    view.eye, view.forward = wp.vec3(*map(float, eye)), wp.vec3(*forward)
    c, s = math.cos(roll), math.sin(roll)
    view.right, view.up = wp.vec3(*(c * right + s * above)), wp.vec3(
        *(c * above - s * right)
    )
    view.lens, view.ortho = float(lens), float(ortho)
    return view


def studio(**changes) -> Studio:
    """A gallery by default: warm key high on the left, cool rim behind, navy backdrop."""
    values = dict(
        key=(-0.55, -0.5, 0.8),
        rim=(0.8, 0.75, 0.25),
        key_colour=(1.0, 0.93, 0.84),
        rim_colour=(0.35, 0.55, 1.0),
        sky=(0.16, 0.22, 0.36),
        ground=(0.05, 0.04, 0.05),
        back=(0.010, 0.015, 0.034),
        fog=0.0,
        shadow=1.0,
        softness=14.0,
        stride=1.0,
        far=30.0,
        bounces=2,
    )
    values.update(changes)
    s = Studio()
    for name, value in values.items():
        if name in ("key", "rim"):
            value = unit(value)
        if not np.isscalar(value):
            value = wp.vec3(*map(float, value))
        setattr(s, name, value)
    return s


class Canvas:
    """The image a kernel writes, and the finish: bloom, tone mapping, dither."""

    def __init__(self, width=WIDTH, height=HEIGHT):
        wp.init()
        self.device = "cuda" if wp.is_cuda_available() else "cpu"
        where = torch.device(self.device)
        self.image = torch.zeros(height, width, 3, device=where)
        self.warp = wp.from_torch(self.image, dtype=wp.vec3)
        self.size = (height, width)
        self.tight = gaussian_kernel(5.0, where)

    def draw(self, kernel, *inputs):
        wp.launch(
            kernel, dim=self.size, inputs=[self.warp, *inputs], device=self.device
        )
        wp.synchronize()

    def finish(self, seed=0, bloom=0.12, exposure=1.0):
        image = self.image * exposure
        hot = (image - 0.85).clamp(0, 3)
        image = (
            image + bloom * blur(hot, self.tight) + 0.8 * bloom * wide_blur(hot, 48, 8)
        )
        return develop(image, seed)
