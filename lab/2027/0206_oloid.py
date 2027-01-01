"""
The Shape That Rolls on Its Whole Skin

A ball touches the ground at a point, and a wheel always rolls on the same narrow strip. This
steel shape, the oloid, is different: as it rolls, every single point of its surface gets its
turn on the sand.

Take two equal circles, each passing through the centre of the other, standing at right
angles. Stretch a skin tightly round them both. That skin is made entirely of straight lines,
so the oloid always rests on one of them, and it has to wobble from side to side to move from
each line to the next.

What it prints is its own skin, unrolled flat, again and again. One full print has exactly the
surface area of a ball with the same radius as the circles. The sculptor and inventor Paul
Schatz found the shape around 1930.

Listen: desert-dusk ambient strings that rock with every roll.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#oloid #geometry #mathart #generativeart #randomplots
"""

import gc
import math

import cv2
import numpy as np
import warp as wp
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt, gaussian_filter

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import Canvas, View, camera, primary, soft_step, unit
from common.video import FPS, frame_count, render_frames

HOOK = "It rolls on\nits whole skin"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 4.0
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 8  # rays per pixel

TURNS = 3  # full rolls in one loop; each prints the whole skin once
LINES = 4096  # straight lines of the skin used for the motion and the print
FACETS = 1024  # of them, used for the steel's mesh
BEVEL = 0.012  # width of the eased edge that catches the light
LIVELY = (
    1.0  # kinetic energy left at the slowest moment, in units of the climb's energy
)
SINK = 0.035  # how deep it presses into the sand
MARKS = 44  # faint lines left in each print, where the oloid stood

# --- The camera -------------------------------------------------------------------
# (seconds, position relative to the rolling oloid, aim relative to it, lens). It rolls
# towards +x and its print trails away towards -x.
CAMERA = (
    (0.0, (1.0, -5.3, 1.15), (0.0, 0.0, 0.66), 0.50),
    (2.2, (-0.7, -5.9, 2.1), (0.0, 0.0, 0.50), 0.50),
    (4.6, (-4.6, -5.6, 5.2), (-0.9, 0.0, 0.10), 0.52),
    (7.2, (-8.6, -2.9, 8.6), (-2.4, 0.0, 0.0), 0.56),
    (9.4, (-10.2, 0.6, 10.6), (-3.5, 0.0, 0.0), 0.58),
    (11.6, (-6.8, -3.9, 7.0), (-1.6, 0.0, 0.1), 0.55),
    (13.5, (-0.6, -5.8, 2.6), (-0.1, 0.0, 0.50), 0.51),
)

GRAIN = 2048  # texels across the repeating patch of sand grain
BED = (3072, 2816)  # texels of the print's map: along, across
BED_HALF = 3.0  # half its width, in scene units


# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {
    "dune": ("dorian", 50, "strings", "choir"),
    "dusk": ("minor", 47, "pad", "choir"),
}
SOUND = "dune"
CHORDS = (  # (start, length in seconds, scale degrees)
    (12.8, 3.8, (0, 4, 7, 9)),
    (3.0, 3.6, (-2, 2, 4, 8)),
    (6.8, 3.4, (-3, 1, 4, 7)),
    (10.2, 2.8, (-4, 0, 3, 8)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_SHIMMER = ((1, 0.1), (5, 0.4), (9.4, 1), (13, 0.2))
SOUND_WEIGHT = ((0.5, 0.7), (5, 0.4), (9.4, 0.1), (13.5, 0.7))


@wp.struct
class Sand:
    grain: wp.array(dtype=wp.vec3)  # slopes and shade of the grain, then its mip levels
    dune: wp.array2d(dtype=wp.vec3)  # slopes and height of the ripples
    bed: wp.array2d(dtype=wp.vec3)  # the print: height, when it is made, 1 inside it
    stride: float  # length of one print, the period of `bed` along x and twice that of `grain`
    span: float  # period of `dune`
    half: float  # half the width of `bed`
    lap: float  # seconds per print
    now: float


@wp.struct
class Light:
    sun: wp.vec3
    sun_colour: wp.vec3
    rim: wp.vec3
    rim_colour: wp.vec3
    zenith: wp.vec3
    horizon: wp.vec3
    fog: float


@wp.func
def wrap(x: float, period: float):
    return x - period * wp.floor(x / period)


@wp.func
def grain_at(s: Sand, x: float, y: float, foot: float):
    """The grain averaged over a patch `foot` wide, so that it never flickers."""
    patch = 0.5 * s.stride
    size = 2048.0 / patch
    level = wp.clamp(wp.log2(wp.max(foot * size, 1.0)), 0.0, 8.0)
    total = wp.vec3(0.0, 0.0, 0.0)
    low = wp.int32(level)
    part = level - float(low)
    for k in range(2):
        l = wp.min(low + k, 8)
        n = 2048 >> l
        start = (4 * (2048 * 2048 - n * n)) // 3
        fx = wrap(x, patch) * float(n) / patch
        fy = wrap(y, patch) * float(n) / patch
        i = wp.int32(wp.floor(fx))
        j = wp.int32(wp.floor(fy))
        ax = fx - float(i)
        ay = fy - float(j)
        i0 = i % n
        j0 = j % n
        i1 = (i + 1) % n
        j1 = (j + 1) % n
        top = (
            s.grain[start + j0 * n + i0] * (1.0 - ax)
            + s.grain[start + j0 * n + i1] * ax
        )
        low_ = (
            s.grain[start + j1 * n + i0] * (1.0 - ax)
            + s.grain[start + j1 * n + i1] * ax
        )
        weight = part
        if k == 0:
            weight = 1.0 - part
        total += (top * (1.0 - ay) + low_ * ay) * weight
    return total


@wp.func
def dune_at(s: Sand, x: float, y: float):
    n = s.dune.shape[0]
    fx = wrap(x, s.span) * float(n) / s.span
    fy = wrap(y, s.span) * float(n) / s.span
    i = wp.int32(wp.floor(fx))
    j = wp.int32(wp.floor(fy))
    ax = fx - float(i)
    ay = fy - float(j)
    i0 = i % n
    j0 = j % n
    i1 = (i + 1) % n
    j1 = (j + 1) % n
    return (s.dune[j0, i0] * (1.0 - ax) + s.dune[j0, i1] * ax) * (1.0 - ay) + (
        s.dune[j1, i0] * (1.0 - ax) + s.dune[j1, i1] * ax
    ) * ay


@wp.func
def pressed(s: Sand, x: float, y: float):
    """(height of the sand, 1 where it is pressed flat) at this moment."""
    rows = s.bed.shape[0]
    cols = s.bed.shape[1]
    fy = (y + s.half) / (2.0 * s.half) * float(rows) - 0.5
    if fy < 1.0 or fy > float(rows) - 3.0:
        return wp.vec2(0.0, 0.0)
    lap = wp.floor(x / s.stride)
    fx = (x - lap * s.stride) / s.stride * float(cols) - 0.5
    i = wp.int32(wp.floor(fx))
    j = wp.int32(wp.floor(fy))
    ax = fx - float(i)
    ay = fy - float(j)
    total = wp.vec2(0.0, 0.0)
    for dj in range(2):
        for di in range(2):
            c = i + di
            turn = lap
            if c < 0:
                c += cols
                turn -= 1.0
            if c >= cols:
                c -= cols
                turn += 1.0
            cell = s.bed[j + dj, c]
            age = s.now - (cell[1] + turn * s.lap)
            made = wp.clamp(age / 0.10, 0.0, 1.0)
            made = made * made * (3.0 - 2.0 * made)
            made = made * (1.0 - wp.clamp((age - 20.0) / 14.0, 0.0, 1.0))
            weight = (1.0 - ax + float(di) * (2.0 * ax - 1.0)) * (
                1.0 - ay + float(dj) * (2.0 * ay - 1.0)
            )
            total += wp.vec2(cell[0], cell[2]) * (weight * made)
    return total


@wp.func
def sky(d: wp.vec3, l: Light):
    lift = wp.sqrt(wp.max(d[2], 0.0))
    return l.horizon * (1.0 - lift) + l.zenith * lift


@wp.func
def studio_sky(d: wp.vec3, l: Light):
    """What the steel sees above the horizon: dusk, a wide warm panel and two cool strips."""
    out = sky(d, l) * 0.55
    panel = 0.35 + 2.4 * wp.clamp((wp.dot(d, l.sun) - 0.76) / 0.24, 0.0, 1.0)
    out += l.sun_colour * panel * soft_step(wp.dot(d, l.sun), 0.80, 110.0)
    along = wp.normalize(wp.vec3(l.rim[0], l.rim[1], 0.0))
    side = wp.dot(wp.normalize(wp.vec3(d[0], d[1], 1e-5)), along)
    tall = soft_step(d[2], 0.06, 60.0) * (1.0 - soft_step(d[2], 0.82, 30.0))
    out += l.rim_colour * 2.0 * soft_step(side, 0.95, 160.0) * tall
    other = wp.dot(d, wp.normalize(wp.vec3(0.10, -0.55, 0.83)))
    out += l.rim_colour * 0.55 * soft_step(other, 0.965, 220.0)
    top = wp.dot(d, wp.normalize(wp.vec3(0.75, -0.10, 0.65)))
    out += l.rim_colour * 0.9 * soft_step(top, 0.95, 200.0)
    return out


@wp.kernel(module="unique")
def shade(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    l: Light,
    s: Sand,
    mesh: wp.uint64,
    normals: wp.array(dtype=wp.vec3),
    place: wp.transform,
    samples: int,
    seed: int,
):
    """
    A steel solid (a mesh, carried to `place`) on sand, with soft sunlight and mirrors.
    The mesh keeps still; rays are carried into its frame.
    """
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    rng = wp.rand_init(seed, y * image.shape[1] + x)
    shift = wp.randf(rng)
    m = wp.mesh_get(mesh)
    back = wp.transform_inverse(place)
    pixel = view.lens / (0.5 * height)
    total = wp.vec3(0.0, 0.0, 0.0)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        o, d = primary(view, float(x) + u, float(y) + v, width, height)
        through = wp.vec3(1.0, 1.0, 1.0)
        out = wp.vec3(0.0, 0.0, 0.0)
        travelled = float(0.0)
        for bounce in range(4):
            # the sand: walk down through the thin layer that holds its relief
            ground = float(1e9)
            if d[2] < -1e-4:
                t0 = wp.max((0.03 - o[2]) / d[2], 0.0)
                t1 = (-0.045 - o[2]) / d[2]
                ground = t1
                last = float(t0)
                above = float(1.0)
                steps = 9
                if t0 > 40.0:
                    steps = 1
                    ground = -o[2] / d[2]
                for i in range(1, steps + 1):
                    if steps == 1:
                        break
                    t = t0 + (t1 - t0) * float(i) / float(steps)
                    q = o + t * d
                    gap = q[2] - pressed(s, q[0], q[1])[0]
                    if gap < 0.0:
                        ground = last + (t - last) * above / (above - gap + 1e-9)
                        break
                    last = t
                    above = gap
            o2 = wp.transform_point(back, o)
            d2 = wp.transform_vector(back, d)
            hit = wp.mesh_query_ray(mesh, o2, d2, wp.min(ground, 80.0))
            if hit.result:
                i0 = m.indices[3 * hit.face]
                i1 = m.indices[3 * hit.face + 1]
                i2 = m.indices[3 * hit.face + 2]
                n = wp.normalize(
                    hit.u * normals[i0]
                    + hit.v * normals[i1]
                    + (1.0 - hit.u - hit.v) * normals[i2]
                )
                n = wp.normalize(wp.transform_vector(place, n))
                look = wp.max(-wp.dot(n, d), 0.02)
                p = o + hit.t * d
                travelled += hit.t
                steel = wp.vec3(0.42, 0.46, 0.53)
                glance = wp.pow(1.0 - look, 5.0)
                through = wp.cw_mul(
                    through, steel + (wp.vec3(1.0, 1.0, 1.0) - steel) * glance
                )
                d = wp.normalize(d + 2.0 * look * n)
                o = p + 0.003 * n
                continue
            if ground > 1e8:
                if bounce == 0:
                    out += sky(d, l)
                else:
                    out += wp.cw_mul(through, studio_sky(d, l))
                break
            p = o + ground * d
            travelled += ground
            foot = pixel * travelled / wp.sqrt(wp.max(-d[2], 0.05))
            bed = pressed(s, p[0], p[1])
            e = wp.max(0.004, 0.7 * foot)
            slope = wp.vec2(
                (pressed(s, p[0] + e, p[1])[0] - pressed(s, p[0] - e, p[1])[0]),
                (pressed(s, p[0], p[1] + e)[0] - pressed(s, p[0], p[1] - e)[0]),
            ) / (2.0 * e)
            grain = grain_at(s, p[0], p[1], 0.8 * foot)
            dune = dune_at(s, p[0], p[1])
            calm = 1.0 - 0.75 * bed[1]
            near_track = 0.25 + 0.75 * wp.clamp((wp.abs(p[1]) - 1.2) / 2.5, 0.0, 1.0)
            rough = 1.0 - 0.55 * bed[1]
            n = wp.normalize(
                wp.vec3(
                    -slope[0] - dune[0] * calm * near_track - grain[0] * rough,
                    -slope[1] - dune[1] * calm * near_track - grain[1] * rough,
                    1.0,
                )
            )
            turn = 2.3999632 * float(k) + 6.2831853 * shift
            wide = 0.07 * wp.sqrt(u)
            sun = wp.normalize(
                l.sun + wp.vec3(wide * wp.cos(turn), wide * wp.sin(turn), 0.0)
            )
            lit = float(1.0)
            start = wp.transform_point(back, p + wp.vec3(0.0, 0.0, 0.003))
            if wp.mesh_query_ray(
                mesh, start, wp.transform_vector(back, sun), 20.0
            ).result:
                lit = 0.0
            elif bounce == 0 and travelled < 25.0:  # the print's walls shade its floor
                for i in range(1, 6):
                    q = p + sun * (0.022 * (float(i) - 0.5 * shift))
                    over = pressed(s, q[0], q[1])[0] - q[2]
                    lit = wp.min(lit, 1.0 - wp.clamp(over / 0.006, 0.0, 1.0))
            hidden = float(1.0)  # sky left open by the solid above this patch
            near = wp.mesh_query_point_no_sign(mesh, start, 1.4)
            if near.result:
                at = wp.mesh_eval_position(mesh, near.face, near.u, near.v)
                hidden = wp.clamp(0.10 + 0.95 * wp.length(at - start), 0.0, 1.0)
            colour = wp.vec3(0.50, 0.315, 0.175) * (1.0 + grain[2] * rough)
            colour = colour * (1.0 - 0.14 * bed[1])
            light = l.sun_colour * 2.5 * wp.max(wp.dot(n, sun), 0.0) * lit
            light += (l.zenith * 2.6 + l.horizon * 0.5) * hidden * (0.6 + 0.4 * n[2])
            light += l.rim_colour * 0.25 * wp.max(wp.dot(n, l.rim), 0.0) * hidden
            fade = wp.exp(-l.fog * travelled)
            shown = wp.cw_mul(colour, light) * fade + l.horizon * (1.0 - fade)
            if bounce > 0:  # polished steel gives the warm sand back dark and cool
                shown = wp.cw_mul(shown, wp.vec3(0.40, 0.62, 1.08))
            out += wp.cw_mul(through, shown)
            break
        total += wp.min(out, wp.vec3(4.0, 4.0, 4.0))
    image[y, x] = total / float(samples)


def skin(count):
    """
    The straight lines of the oloid's skin in rolling order, a closed sequence of `count`.
    Circle one has centre (0, -1/2, 0) in the plane z = 0, circle two (0, 1/2, 0) in x = 0;
    both have radius 1. Line k joins a[k] on the first to b[k] on the second and has the
    outward normal n[k] all along it.
    """
    limit = 2 * math.pi / 3
    half = count // 2
    q = -math.pi / 2 + math.pi * np.arange(half) / half
    t = np.r_[limit * np.sin(q), limit * np.sin(q[::-1] + math.pi / half)]
    side = np.repeat([1.0, -1.0], half)
    c = np.clip(np.cos(t), -0.5, 1)
    zero = np.zeros(count)
    a = np.stack([np.sin(t), -0.5 - np.cos(t), zero], 1)
    b = np.stack(
        [
            zero,
            0.5 - c / (1 + c),
            side * np.sqrt(np.clip(1 + 2 * c, 0, None)) / (1 + c),
        ],
        1,
    )
    # the plane touching the skin along a line holds the line and a circle's tangent
    ta = np.stack([np.cos(t), np.sin(t), zero], 1)
    tb = np.stack([zero, -b[:, 2], b[:, 1] - 0.5], 1)
    na, nb = np.cross(ta, b - a), np.cross(tb, b - a)
    better = np.linalg.norm(na, axis=1) > np.linalg.norm(nb, axis=1)
    n = np.where(better[:, None], na, nb)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n *= np.sign((n * (a + b)).sum(1, keepdims=True))
    return a, b, n


def unroll(a, b):
    """
    The lines laid flat on the ground one after another, as rolling prints them: one full
    turn, closed by the first line again. Turned so that the turn's shift is along +x.
    """
    flat = [(np.zeros(2), np.array([np.linalg.norm(b[0] - a[0]), 0.0]))]
    dist = lambda p, q: float(np.linalg.norm(p - q))

    def corner(p, q, rp, rq):
        """The point at distances rp, rq from p, q, on the left of p -> q."""
        size = np.linalg.norm(q - p)
        along = (rp**2 - rq**2 + size**2) / (2 * size)
        off = math.sqrt(max(rp**2 - along**2, 0.0))
        e = (q - p) / size
        return p + along * e + off * np.array([-e[1], e[0]])

    for i in range(len(a)):
        j = (i + 1) % len(a)
        pa, pb = flat[-1]
        na = corner(pa, pb, dist(a[j], a[i]), dist(a[j], b[i]))
        flat.append((na, corner(na, pb, dist(b[j], a[j]), dist(b[j], b[i]))))
    fa, fb = (np.array(f) for f in zip(*flat))
    c, s = unit(fa[-1] - fa[0])
    turn = np.array([[c, -s], [s, c]])
    fa, fb = (fa @ turn), (fb @ turn)
    middle = (fa[:-1, 1].mean() + fb[:-1, 1].mean()) / 2
    return fa - [0, middle], fb - [0, middle]


def solid_mesh(a, b, n):
    """Triangles and normals of the skin, with the sharp edges' normals eased."""
    way = (b - a) / np.linalg.norm(b - a, axis=1, keepdims=True)
    points = np.stack([a, a + BEVEL * way, b - BEVEL * way, b], 1)
    edge_a, edge_b = n * [1, 1, 0], n * [0, 1, 1]
    edge_a /= np.linalg.norm(edge_a, axis=1, keepdims=True) + 1e-9
    edge_b /= np.linalg.norm(edge_b, axis=1, keepdims=True) + 1e-9
    facing = np.stack([edge_a, n, n, edge_b], 1)
    k = np.arange(len(a))[:, None]
    after = (k + 1) % len(a)
    faces = []
    for i in range(3):
        faces += [
            np.hstack([4 * k + i, 4 * k + i + 1, 4 * after + i + 1]),
            np.hstack([4 * k + i, 4 * after + i + 1, 4 * after + i]),
        ]
    return points.reshape(-1, 3), facing.reshape(-1, 3), np.concatenate(faces)


def matrix_to_quat(r):
    """Unit quaternion (x, y, z, w) of each rotation matrix, signs kept continuous."""
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(r).as_quat()
    flips = np.sign((q[1:] * q[:-1]).sum(1))
    q[1:] *= np.cumprod(flips)[:, None]
    return q


class Rolling:
    """Where the oloid is at any moment, rolling without slipping at constant energy."""

    def __init__(self):
        a, b, n = skin(LINES)
        self.a, self.b, self.n = a, b, n
        self.flat_a, self.flat_b = unroll(a, b)
        self.stride = float(self.flat_a[-1, 0] - self.flat_a[0, 0])
        again = np.arange(LINES + 1) % LINES
        # stand the solid on each line: the line on its print, its normal straight down
        down = np.array([0.0, 0.0, -1.0])
        along = (b - a)[again]
        along /= np.linalg.norm(along, axis=1, keepdims=True)
        line = np.pad(self.flat_b - self.flat_a, ((0, 0), (0, 1)))
        line /= np.linalg.norm(line, axis=1, keepdims=True)
        body = np.stack([along, n[again], np.cross(along, n[again])], 2)
        world = np.stack([line, np.tile(down, (len(line), 1)), np.cross(line, down)], 2)
        turn = world @ body.transpose(0, 2, 1)
        self.centre = np.pad(self.flat_a, ((0, 0), (0, 1))) - np.einsum(
            "kij,kj->ki", turn, a[again]
        )
        self.quat = matrix_to_quat(turn)
        # constant energy: it slows as its weight climbs, and speeds up as it sinks
        points, _, faces = solid_mesh(a[::8], b[::8], n[::8])
        v = points[faces]
        volume = np.abs(np.linalg.det(v))
        total = v.sum(1)
        spread = np.einsum("f,fki,fkj->ij", volume, v, v)
        spread = (spread + np.einsum("f,fi,fj->ij", volume, total, total)) / 120
        spread /= volume.sum() / 6  # mean of x x^T over the solid
        inertia = np.trace(spread) * np.eye(3) - spread
        foot = np.cross(along, -a[again])
        about_line = np.einsum("ki,ij,kj->k", along, inertia, along) + (foot**2).sum(1)
        climb = self.centre[:, 2]
        energy = LIVELY * np.ptp(climb) + climb.max() - climb
        spin = np.sqrt(2 * energy / about_line)
        angle = np.linalg.norm(np.diff(n[again], axis=0), axis=1)
        clock = np.r_[0, np.cumsum(angle * 0.5 * (1 / spin[1:] + 1 / spin[:-1]))]
        self.lap = DURATION / TURNS
        self.clock = clock / clock[-1] * self.lap
        self.angle = np.r_[0, np.cumsum(angle)]

    def at(self, t):
        """(position of the centre, orientation quaternion) at t seconds."""
        laps, rest = divmod(t, self.lap)
        q = np.array([np.interp(rest, self.clock, c) for c in self.quat.T])
        p = np.array([np.interp(rest, self.clock, c) for c in self.centre.T])
        return p + [laps * self.stride, 0, -SINK], q / np.linalg.norm(q)


def print_map(roll):
    """
    The print of one full turn as a map that repeats along x: its height, the moment each
    spot is pressed, and 1 inside it. The sand is flat where the skin lay, with a low lip
    pushed up around it and a faint mark at every few degrees of the roll.
    """
    cols, rows = BED
    sx, sy = cols / roll.stride, rows / (2 * BED_HALF)
    wide = np.full((rows, 3 * cols), np.nan, np.float32)
    marks = np.zeros((rows, 3 * cols), np.uint8)
    place = lambda p: np.stack(
        [(p[..., 0] + roll.stride) * sx - 0.5, (p[..., 1] + BED_HALF) * sy - 0.5], -1
    )
    fixed = lambda p: np.round(place(p) * 256).astype(np.int32)
    fa, fb = roll.flat_a, roll.flat_b
    for k in range(LINES):
        quad = np.array([fa[k], fb[k], fb[k + 1], fa[k + 1]])
        when = 0.5 * (roll.clock[k] + roll.clock[k + 1])
        cv2.fillConvexPoly(wide, fixed(quad), float(when), cv2.LINE_8, 8)
    for turn in np.linspace(0, roll.angle[-1], MARKS, endpoint=False):
        k = int(np.searchsorted(roll.angle, turn))
        p, q = fixed(fa[k]), fixed(fb[k])
        cv2.line(marks, tuple(map(int, p)), tuple(map(int, q)), 255, 2, cv2.LINE_AA, 8)
    made = np.full((rows, cols), np.nan, np.float32)
    lines = np.zeros((rows, cols), np.float32)
    for m in (-1, 0, 1):
        part = wide[:, (m + 1) * cols : (m + 2) * cols] - m * roll.lap
        made = np.where(np.isnan(made), part, made)
        lines = np.maximum(lines, marks[:, (m + 1) * cols : (m + 2) * cols] / 255)
    pad = lambda f, **how: np.pad(f, ((0, 0), (200, 200)), mode="wrap")
    inside = ~np.isnan(pad(made))
    out, nearest = distance_transform_edt(~inside, return_indices=True)
    signed = gaussian_filter(out - distance_transform_edt(inside), 1.6) / sx
    laps = np.repeat([-1.0, 0.0, 1.0], [200, cols, 200]) * roll.lap
    when = pad(made) + laps
    when = when[nearest[0], nearest[1]] - laps
    floor = 1 / (1 + np.exp(np.clip(signed / 0.0055, -40, 40)))
    lip = np.exp(-(((signed - 0.026) / 0.024) ** 2)) * (1 - floor)
    relief = -SINK * floor + 0.021 * lip
    relief += 0.0045 * gaussian_filter(pad(lines), 1.5) * floor
    bed = np.stack([relief, when, floor], -1)[:, 200:-200]
    return bed.astype(np.float32)


def noise(rng, n, low, high):
    """Smooth random n x n field that repeats, with features `low`..`high` texels wide."""
    f = np.fft.rfft2(rng.standard_normal((n, n)))
    k = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.rfftfreq(n)[None])
    f *= np.exp(-((k * low * 1.5) ** 2)) * (1 - np.exp(-((k * high) ** 2)))
    g = np.fft.irfft2(f, (n, n))
    return g / g.std()


def slopes(h, size):
    """Gradient of a repeating height field `size` scene units across."""
    step = 2 * size / len(h)
    return [(np.roll(h, -1, axis) - np.roll(h, 1, axis)) / step for axis in (1, 0)]


class Scene:
    def __init__(self, rng=None):
        rng = rng or np.random.default_rng(1)
        self.canvas = Canvas()
        where = self.canvas.device
        self.roll = Rolling()
        vec = lambda f: wp.array(f.astype(np.float32), dtype=wp.vec3, device=where)
        step = LINES // FACETS
        points, facing, faces = solid_mesh(
            self.roll.a[::step], self.roll.b[::step], self.roll.n[::step]
        )
        self.points = points
        self.normals = vec(facing)
        self.mesh = wp.Mesh(
            points=vec(points),
            indices=wp.array(
                faces.astype(np.int32).ravel(), dtype=wp.int32, device=where
            ),
        )
        # fine grain, and smaller and smaller averages of it for the distance
        height = noise(rng, GRAIN, 2.4, 7.0) + 1.2 * noise(rng, GRAIN, 7.0, 24.0)
        gx, gy = slopes(height, self.roll.stride / 2)
        scale = 0.17 / gx.std()
        speck = 0.10 * noise(rng, GRAIN, 2.0, 8.0) + 0.04 * noise(rng, GRAIN, 9.0, 60.0)
        level = np.stack([gx * scale, gy * scale, speck], -1)
        levels = []
        for _ in range(9):
            levels.append(level.reshape(-1, 3))
            level = (
                level[::2, ::2]
                + level[1::2, ::2]
                + level[::2, 1::2]
                + level[1::2, 1::2]
            ) / 4
        sand = Sand()
        sand.grain = vec(np.concatenate(levels))
        # ripples made by the wind, and slow swells, repeating once per loop
        span = self.roll.stride * TURNS
        n = 2048
        gy_, gx_ = np.mgrid[0:n, 0:n] / n
        warp = noise(rng, n, 260, 900)
        phase = 2 * np.pi * (26 * gx_ + 9 * gy_) + 1.5 * warp
        ripple = 0.020 * (np.sin(phase) + 0.25 * np.sin(2 * phase + 1.0))
        ripple = ripple * (0.75 + 0.25 * noise(rng, n, 200, 700))
        dx, dy = slopes(ripple + 0.035 * noise(rng, n, 300, 900), span)
        sand.dune = vec(np.stack([dx, dy, ripple], -1))
        sand.bed = vec(print_map(self.roll))
        sand.stride, sand.span, sand.half = self.roll.stride, span, BED_HALF
        sand.lap = self.roll.lap
        self.sand = sand
        light = Light()
        light.sun = wp.vec3(*unit((-0.72, 0.52, 0.40)))
        light.sun_colour = wp.vec3(1.0, 0.76, 0.50)
        light.rim = wp.vec3(*unit((0.75, 0.62, 0.30)))
        light.rim_colour = wp.vec3(0.42, 0.62, 1.0)
        light.zenith = wp.vec3(0.030, 0.042, 0.085)
        light.horizon = wp.vec3(0.19, 0.115, 0.105)
        light.fog = 0.022
        self.light = light
        keys = [(t, *eye, *aim, lens) for t, eye, aim, lens in CAMERA]
        keys.append((DURATION, *keys[0][1:]))
        keys = np.array(keys)
        self.path = CubicSpline(keys[:, 0], keys[:, 1:], bc_type="periodic")

    def view(self, t):
        """The camera travels with the oloid's average speed, so the wobble stays visible."""
        q = self.path(t % DURATION)
        along = np.array([self.roll.stride * t / self.roll.lap + self.start, 0, 0])
        return camera(q[:3] + along, q[3:6] + along, q[6])

    @property
    def start(self):
        """Middle of the oloid's travel within a turn, at t = 0."""
        r = self.roll
        mean = np.trapezoid(r.centre[:, 0], r.clock) / r.lap
        return mean - r.stride / 2

    def render(self, t, seed=0):
        centre, q = self.roll.at(t)
        place = wp.transform(wp.vec3(*centre), wp.quat(*q))
        self.sand.now = float(t)
        self.canvas.draw(
            shade,
            self.view(t),
            self.light,
            self.sand,
            self.mesh.id,
            self.normals,
            place,
            SAMPLES,
            seed,
        )
        return self.canvas.finish(seed)


def soundtrack(sound, rng):
    """
    Ambient loop. The chords rock gently, twice per roll, and a shimmer comes in as the camera climbs.
    """
    mode, root, bed, air = sound
    return ambient_loop(
        DURATION,
        Scale(root, mode),
        CHORDS,
        rng,
        bright=lambda t: 0.55 - 0.25 * np.cos(4 * np.pi * TURNS * t / DURATION),
        shimmer=envelope(SOUND_SHIMMER, DURATION),
        bed=bed,
        air=air,
        weight=envelope(SOUND_WEIGHT, DURATION),
    )


def generate(settings: ImageProcessingSettings = None):
    """
    An oloid, the convex hull of two unit circles through each other's centres in
    perpendicular planes, rolling on sand without slipping. Its skin is a developable strip
    of straight lines of length sqrt(3): laid flat one after another they give the print,
    and at each moment the solid stands on one of them. It moves at constant energy, slower
    when its centre is high, and after one full turn it has printed its whole skin (area
    4 pi) and moved on by exactly one period of the print.

    A Warp kernel traces SAMPLES rays per pixel: the steel is a mesh with mirror bounces, the
    sand a relief map (walls, lip and floor of the print, which repeats with the period and
    appears as the line of contact passes) with wind ripples and a mip-mapped grain that
    averages out with distance, so it doesn't flicker. TURNS full turns later every pattern
    in the sand repeats, and the camera, which follows at the average speed, is back where it
    started, so the video loops.
    """
    settings = settings or ImageProcessingSettings(1)
    scene = Scene(settings.rng)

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
