"""
One Pipe Fills This Cube

This is a Hilbert curve in 3D: one single pipe that fills a cube. The cube is divided into
512 small cells, 8 along every side. The pipe visits each of them exactly once, always steps
to a neighbour, and never crosses itself.

The rule is a pattern inside a pattern. Take a path through 8 cells. Replace every cell by a
small turned copy of the whole path, and join the ends. Do it again and you have this cube.
Every further step fills it more finely.

The mathematician David Hilbert drew the flat version in 1891. Today such curves help
computers store maps and other spatial data in one long line, because places that are close
together in space mostly stay close together along the curve.

Listen: an ambient choir that shimmers when the light runs through the pipe.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#hilbertcurve #spacefillingcurve #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import warp as wp
from scipy.interpolate import CubicSpline, PchipInterpolator

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import Canvas, Studio, View, backdrop, camera, primary, studio
from common.render3d import soft_step
from common.video import FPS, frame_count, render_frames

HOOK = "One pipe\nfills this cube"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 8.6
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 12  # rays per pixel

ORDER = 3  # of the curve: 2 ** ORDER cells along each side
RADIUS = 0.30  # of the pipe, in cells
CUBE = 2.5  # from the first cell's centre to the last, in scene units
RINGS, AROUND = 20, 48  # mesh: rings per cell of length, and corners of each ring
CAP = 14  # rings in each rounded end
SOFT_RINGS, SOFT_AROUND, SOFT_RAYS = 6, 16, 96  # grid and rays of the soft light

# --- The story --------------------------------------------------------------------
# A new pipe starts at NEW, before the end of the loop, while the old one runs out.
# (seconds, part built); times below 0 belong to the end of the loop
HEAD = (
    (-1.3, 0.0),
    (0.0, 0.065),
    (1.0, 0.145),
    (2.2, 0.27),
    (5.0, 0.62),
    (7.0, 0.93),
    (7.7, 1.0),
)
TAIL = ((11.9, 0.0), (12.5, 0.10), (13.9, 0.82), (14.5, 1.0))  # (seconds, part gone)
WAVES = (  # two pulses of light: back from the head's end, then forward again
    ((7.6, 1.03), (8.6, 0.68), (10.2, -0.05)),
    ((9.6, -0.05), (10.8, 0.66), (12.1, 1.05)),
)
GLOW = 6.0  # cells of light behind the head
# (seconds, azimuth, elevation, distance, target x, y, z, lens); angles in degrees
CAMERA = (
    (0.0, -70, 30, 6.9, -0.40, -0.35, -0.45, 0.46),
    (3.0, -62, 29, 8.8, -0.05, -0.05, -0.05, 0.46),
    (6.0, -51, 27, 8.8, 0.0, 0.0, 0.0, 0.46),
    (8.3, -42, 26, 8.6, 0.0, 0.0, 0.0, 0.46),
    (10.2, -34, 29, 3.8, 0.1, -0.1, 0.1, 0.50),
    (11.6, -50, 24, 3.5, 0.2, -0.3, 0.0, 0.50),
    (13.3, -66, 28, 8.2, 0.0, 0.0, 0.0, 0.46),
)

# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {"pipe": ("dorian", 50, "pad", "choir")}
SOUND = "pipe"
CHORDS = (  # (start, length in seconds, scale degrees)
    (13.6, 4.2, (0, 4, 7, 9)),
    (3.0, 4.0, (-2, 2, 4, 8)),
    (6.6, 3.6, (-3, 1, 4, 9)),
    (9.8, 4.2, (-4, 0, 3, 8)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_BRIGHT = ((0.3, 0.2), (7.6, 0.9), (9.0, 1), (11.6, 0.7), (14.0, 0.25))
SOUND_SHIMMER = ((0.5, 0.15), (5.5, 0.3), (8.6, 1), (10.0, 0.5), (11.2, 1), (13.6, 0.2))
SOUND_WEIGHT = ((0.5, 0.2), (7.8, 0.8), (10.8, 1), (13.8, 0.15))


@wp.struct
class Path:
    """The middle line of the pipe at even steps of its length, with a frame that never twists."""

    at: wp.array(dtype=wp.vec3)
    side: wp.array(dtype=wp.vec3)
    other: wp.array(dtype=wp.vec3)
    per_unit: float  # samples per cell of length
    before: float  # length of the straight extension at each end
    length: float
    scale: float  # scene units per cell
    radius: float


@wp.struct
class Moment:
    """What is there now: [0, head] of the new pipe and [tail, length] of the old one."""

    head: float
    head_size: float  # 0..1, as it appears
    head_light: float
    tail: float
    tail_size: float
    tail_light: float
    wave: wp.vec2  # where the two pulses are
    glow: float


@wp.struct
class Pipe:
    mesh: wp.uint64
    normals: wp.array(dtype=wp.vec3)
    place: wp.array(dtype=wp.vec2)  # length along the pipe, turn round it (0..1)
    soft: wp.array2d(dtype=wp.vec3)
    length: float


@wp.struct
class Spot:
    n: wp.vec3
    colour: wp.vec3
    light: wp.vec3  # its own
    soft: wp.vec3


@wp.func
def along(line: wp.array(dtype=wp.vec3), path: Path, s: float):
    x = wp.clamp((s + path.before) * path.per_unit, 0.0, float(line.shape[0]) - 1.001)
    i = wp.int32(x)
    return line[i] * (1.0 - (x - float(i))) + line[i + 1] * (x - float(i))


@wp.func
def around(path: Path, s: float, turn: float):
    a = 6.2831853 * turn
    return wp.normalize(
        along(path.side, path, s) * wp.cos(a) + along(path.other, path, s) * wp.sin(a)
    )


@wp.kernel(module="unique")
def skin(
    points: wp.array(dtype=wp.vec3),
    normals: wp.array(dtype=wp.vec3),
    place: wp.array(dtype=wp.vec2),
    path: Path,
    now: Moment,
    rings: int,
    row: int,
    cap: int,
):
    """
    The pipe's surface now. Rings of the missing part shrink to points, which no ray can hit,
    so the mesh never has to be rebuilt; four rounded caps close the two pipes' ends.
    """
    ring, corner = wp.tid()
    turn = float(corner) / float(row - 1)
    last = path.length
    s = float(0.0)
    size = float(0.0)
    lean = float(0.0)  # how far the normal leans along the pipe
    if ring < rings:
        step = last / float(rings - 1)
        s = float(ring) * step
        if s <= now.head:
            size = now.head_size
        elif s - step < now.head:
            s = now.head
            size = now.head_size
        if s >= now.tail:
            size = now.tail_size
        elif s + step > now.tail and size == 0.0:
            s = now.tail
            size = now.tail_size
    else:
        which = (ring - rings) // cap
        part = float((ring - rings) % cap) / float(cap - 1)
        lean = wp.sin(1.5707963 * part)
        size = now.head_size
        s = 0.0
        if which >= 2:
            size = now.tail_size
        if which == 1:
            s = now.head
        if which == 2:
            s = now.tail
        if which == 3:
            s = last
        if which == 0 or which == 2:
            lean = -lean
        s = s + lean * size * path.radius
        if part == 1.0:
            lean = lean * 0.99999
    out = around(path, s, turn)
    flat = wp.sqrt(wp.max(1.0 - lean * lean, 0.0))
    tangent = wp.normalize(
        along(path.at, path, s + 0.02) - along(path.at, path, s - 0.02)
    )
    index = ring * row + corner
    points[index] = (
        along(path.at, path, s) + out * (size * path.radius * flat)
    ) * path.scale
    normals[index] = wp.normalize(out * flat + tangent * lean)
    place[index] = wp.vec2(s, turn)


@wp.func
def paint(x: float):
    """Teal, indigo, magenta, vermilion, amber along the pipe (x from 0 to 1)."""
    teal = wp.vec3(0.004, 0.34, 0.40)
    indigo = wp.vec3(0.06, 0.07, 0.74)
    magenta = wp.vec3(0.66, 0.012, 0.38)
    red = wp.vec3(0.84, 0.030, 0.018)
    amber = wp.vec3(0.98, 0.34, 0.010)
    if x < 0.34:
        return wp.lerp(teal, indigo, wp.smoothstep(0.0, 0.34, x))
    if x < 0.62:
        return wp.lerp(indigo, magenta, wp.smoothstep(0.34, 0.62, x))
    if x < 0.80:
        return wp.lerp(magenta, red, wp.smoothstep(0.62, 0.80, x))
    return wp.lerp(red, amber, wp.smoothstep(0.80, 1.0, x))


@wp.func
def inner_light(s: float, now: Moment):
    """Light inside the pipe at s: behind the head, ahead of the tail, and in the pulses."""
    total = float(0.0)
    if s <= now.head + 1.0:
        total += now.head_light * wp.exp(-wp.max(now.head - s, 0.0) / now.glow)
    if s >= now.tail - 1.0:
        total += now.tail_light * wp.exp(-wp.max(s - now.tail, 0.0) / now.glow)
    for k in range(2):
        x = wp.abs(s - now.wave[k])
        total += 1.5 * wp.exp(-x * x / 30.0) + 0.6 * wp.exp(-x / 9.0)
    return total


@wp.func
def soft_at(pipe: Pipe, s: float, turn: float):
    rows = pipe.soft.shape[0]
    cols = pipe.soft.shape[1]
    fy = wp.clamp(s / pipe.length, 0.0, 1.0) * (float(rows) - 1.001)
    fx = turn * float(cols)
    j = wp.int32(fy)
    i = wp.int32(fx)
    ay = fy - float(j)
    ax = fx - float(i)
    i0 = i % cols
    i1 = (i + 1) % cols
    return (pipe.soft[j, i0] * (1.0 - ax) + pipe.soft[j, i1] * ax) * (1.0 - ay) + (
        pipe.soft[j + 1, i0] * (1.0 - ax) + pipe.soft[j + 1, i1] * ax
    ) * ay


@wp.func
def spot(pipe: Pipe, now: Moment, face: int, u: float, v: float, d: wp.vec3):
    m = wp.mesh_get(pipe.mesh)
    a = m.indices[3 * face]
    b = m.indices[3 * face + 1]
    c = m.indices[3 * face + 2]
    w = 1.0 - u - v
    out = Spot()
    out.n = wp.normalize(
        u * pipe.normals[a] + v * pipe.normals[b] + w * pipe.normals[c]
    )
    at = u * pipe.place[a] + v * pipe.place[b] + w * pipe.place[c]
    out.colour = paint(at[0] / pipe.length)
    look = wp.abs(wp.dot(out.n, d))
    level = inner_light(at[0], now)
    hot = out.colour * 1.2 + wp.vec3(0.05, 0.42, 0.05) * wp.min(level, 1.5)
    out.light = hot * (level * (0.22 + 0.62 * look * look))
    out.soft = soft_at(pipe, at[0], at[1])
    return out


@wp.func
def lamps(d: wp.vec3, s: Studio):
    """What the enamel mirrors: a window of light with crisp edges, a cool strip, a dim room."""
    lift = 0.5 + 0.5 * d[2]
    out = s.ground * (1.0 - lift) * 0.4 + s.sky * lift * lift * 0.45
    side = wp.normalize(wp.cross(wp.vec3(0.0, 0.0, 1.0), s.key))
    up = wp.cross(s.key, side)
    depth = wp.dot(d, s.key)
    if depth > 0.1:
        a = wp.abs(wp.dot(d, side)) / depth
        b = wp.dot(d, up) / depth
        pane = soft_step(-a, -0.52, 90.0) * soft_step(-wp.abs(b), -0.36, 90.0)
        out += s.key_colour * pane * (3.4 + 2.2 * b)
    flat = wp.normalize(wp.vec3(s.rim[0], s.rim[1], 0.0))
    beside = wp.dot(wp.normalize(wp.vec3(d[0], d[1], 1e-5)), flat)
    tall = soft_step(d[2], -0.25, 40.0) * (1.0 - soft_step(d[2], 0.75, 40.0))
    out += s.rim_colour * 2.2 * soft_step(beside, 0.965, 220.0) * tall
    other = wp.normalize(wp.vec3(-flat[1] - 0.9, -0.15, 0.0))
    beside = wp.dot(wp.normalize(wp.vec3(d[0], d[1], 1e-5)), other)
    out += s.rim_colour * 0.7 * soft_step(beside, 0.985, 300.0) * tall
    return out


@wp.func
def room(d: wp.vec3, s: Studio):
    """Soft light that reaches a matt surface from direction d."""
    up = 0.5 + 0.5 * d[2]
    return (
        s.sky * up
        + s.ground * (1.0 - up)
        + s.rim_colour * 0.9 * wp.pow(wp.max(wp.dot(d, s.rim), 0.0), 3.0)
    )


@wp.kernel(module="unique")
def bake(
    soft: wp.array2d(dtype=wp.vec3),
    pipe: Pipe,
    path: Path,
    now: Moment,
    s: Studio,
    rays: int,
):
    """Soft light all over the pipe: the open room, and what the other turns give back."""
    j, i = wp.tid()
    at = pipe.length * float(j) / (float(soft.shape[0]) - 1.001)
    turn = float(i) / float(soft.shape[1])
    n = around(path, at, turn)
    start = (along(path.at, path, at) + n * (path.radius * 1.01)) * path.scale
    e1 = wp.normalize(along(path.at, path, at + 0.02) - along(path.at, path, at - 0.02))
    e2 = wp.cross(n, e1)
    total = wp.vec3(0.0, 0.0, 0.0)
    for k in range(rays):
        r = (float(k) + 0.5) / float(rays)
        spin = 2.3999632 * float(k)
        d = wp.normalize(
            wp.sqrt(1.0 - r) * n + wp.sqrt(r) * (wp.cos(spin) * e1 + wp.sin(spin) * e2)
        )
        hit = wp.mesh_query_ray(pipe.mesh, start, d, 20.0)
        if hit.result:
            other = spot(pipe, now, hit.face, hit.u, hit.v, d)
            total += other.light * 1.5
            total += wp.cw_mul(other.colour, room(other.n, s)) * 0.16
        else:
            total += room(d, s)
    soft[j, i] = total / float(rays)


@wp.kernel(module="unique")
def shade(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    s: Studio,
    pipe: Pipe,
    now: Moment,
    samples: int,
    seed: int,
):
    """Glossy enamel: soft key shadow, baked soft light, light inside, mirror bounces."""
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    rng = wp.rand_init(seed, y * image.shape[1] + x)
    shift = wp.randf(rng)
    white = wp.vec3(1.0, 1.0, 1.0)
    total = wp.vec3(0.0, 0.0, 0.0)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        o, d = primary(view, float(x) + u, float(y) + v, width, height)
        through = white
        out = wp.vec3(0.0, 0.0, 0.0)
        for bounce in range(s.bounces + 1):
            hit = wp.mesh_query_ray(pipe.mesh, o, d, 60.0)
            if not hit.result:
                if bounce == 0:
                    out += backdrop(float(x) + u, float(y) + v, width, height, s)
                else:
                    out += wp.cw_mul(through, lamps(d, s))
                break
            at = spot(pipe, now, hit.face, hit.u, hit.v, d)
            n = at.n
            if wp.dot(n, d) > -0.01:  # a grazing normal that looks away: bend it back
                n = wp.normalize(n - (wp.dot(n, d) + 0.01) * d)
            p = o + hit.t * d
            turn = 2.3999632 * float(k) + 6.2831853 * shift
            size = 0.05 * wp.sqrt(u)
            side = wp.normalize(wp.cross(s.key, wp.vec3(0.31, 0.17, 0.93)))
            key = wp.normalize(
                s.key
                + size * (wp.cos(turn) * side + wp.sin(turn) * wp.cross(s.key, side))
            )
            facing = wp.dot(n, key)
            lit = float(0.0)
            if facing > 0.0:
                lit = 1.0
                if wp.mesh_query_ray(pipe.mesh, p + 0.004 * n, key, 30.0).result:
                    lit = 0.0
            look = -wp.dot(n, d)
            glance = wp.pow(1.0 - look, 5.0)
            metal = 0.30
            light = s.key_colour * (1.55 * lit * wp.max(facing, 0.0)) + at.soft
            shown = wp.cw_mul(at.colour, light) * (1.0 - metal) + at.light
            out += wp.cw_mul(through, shown)
            mirror = (at.colour + (white - at.colour) * glance) * metal
            mirror += white * ((0.055 + 0.945 * glance) * (1.0 - metal))
            through = wp.cw_mul(through, mirror)
            if wp.max(through[0], wp.max(through[1], through[2])) < 0.012:
                break
            d = wp.normalize(d + 2.0 * look * n)
            if bounce == s.bounces:
                out += wp.cw_mul(through, at.soft) * 0.6
                break
            o = p + 0.004 * n
        total += wp.min(out, wp.vec3(5.0, 5.0, 5.0))
    image[y, x] = total / float(samples)


def hilbert(order):
    """The cells of the 3D Hilbert curve, in order (Skilling's transform)."""
    cells = []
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
        cells.append(x)
    return np.array(cells)


def middle_line(cells, per_unit=40, before=1.0):
    """
    The curve with every corner a quarter circle of radius 1/2, sampled evenly along its
    length and centred on 0, with a straight piece added at each end: (points, side vectors,
    other side vectors, length without the added pieces).
    """
    c = cells - (cells.max(0) + cells.min(0)) / 2
    parts = [c[:1]]
    fine = np.linspace(0, 1, 97)[1:, None]
    for k in range(1, len(c) - 1):
        a, b = (c[k - 1] + c[k]) / 2, (c[k] + c[k + 1]) / 2
        u, v = c[k] - c[k - 1], c[k + 1] - c[k]
        if u @ v > 0.5:
            parts.append(a + (b - a) * fine)
        else:  # a quarter turn about the point beside both halves
            centre = a + v / 2
            angle = fine * np.pi / 2
            parts.append(centre - v / 2 * np.cos(angle) + u / 2 * np.sin(angle))
        if k == 1:
            parts.insert(1, a[None])
    parts.append(c[-1:])
    line = np.concatenate(parts)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    total = length[-1]
    first, last = c[1] - c[0], c[-1] - c[-2]
    line = np.concatenate([[c[0] - before * first], line, [c[-1] + before * last]])
    length = np.r_[-before, length, total + before]
    s = np.arange(0, (total + 2 * before) * per_unit + 1) / per_unit - before
    points = np.stack([np.interp(s, length, x) for x in line.T], -1)
    tangent = np.gradient(points, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    side = np.zeros_like(points)
    side[0] = np.cross(tangent[0], (0.3, 0.5, 0.8))
    for k in range(len(points)):  # carried along without twisting
        side[k] = side[max(k - 1, 0)]
        side[k] -= side[k] @ tangent[k] * tangent[k]
        side[k] /= np.linalg.norm(side[k])
    return points, side, np.cross(tangent, side), float(total)


def tube_faces(rings, row, cap):
    """Triangles of the pipe and of its four caps, each a strip of rings."""

    def strip(first, count):
        g = np.arange(first * row, (first + count) * row).reshape(count, row)
        q = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], -1)
        return q.reshape(-1, 4)[:, [0, 1, 2, 0, 2, 3]].reshape(-1)

    starts = [(0, rings)] + [(rings + k * cap, cap) for k in range(4)]
    return np.concatenate([strip(*s) for s in starts]).astype(np.int32)


def ease(t, start, end):
    x = min(max((t - start) / (end - start), 0.0), 1.0)
    return x * x * (3 - 2 * x)


class Scene:
    def __init__(self):
        self.canvas = Canvas()
        where = self.canvas.device
        points, side, other, length = middle_line(hilbert(ORDER))
        vec = lambda f: wp.array(f.astype(np.float32), dtype=wp.vec3, device=where)
        path = Path()
        path.at, path.side, path.other = vec(points), vec(side), vec(other)
        path.per_unit, path.before, path.length = 40.0, 1.0, length
        path.scale, path.radius = CUBE / (2**ORDER - 1), RADIUS
        self.path_ = path
        self.length = length
        self.rings, self.row = int(length * RINGS), AROUND + 1
        count = (self.rings + 4 * CAP) * self.row
        self.points = wp.zeros(count, dtype=wp.vec3, device=where)
        faces = tube_faces(self.rings, self.row, CAP)
        self.faces = wp.array(faces, dtype=wp.int32, device=where)
        pipe = Pipe()
        pipe.normals = wp.zeros(count, dtype=wp.vec3, device=where)
        pipe.place = wp.zeros(count, dtype=wp.vec2, device=where)
        pipe.soft = wp.zeros(
            (int(length * SOFT_RINGS), SOFT_AROUND), dtype=wp.vec3, device=where
        )
        pipe.length = length
        self.pipe = pipe
        whole = self.moment(8.0)  # the tree of the mesh is built for the full pipe
        self.cover(whole)
        self.mesh = wp.Mesh(points=self.points, indices=self.faces)
        pipe.mesh = self.mesh.id
        curve = lambda keys: PchipInterpolator(*np.array(keys, float).T)
        self.head, self.tail = curve(HEAD), curve(TAIL)
        self.waves = [curve(w) for w in WAVES]
        keys = np.array([*CAMERA, (DURATION, *CAMERA[0][1:])], float)
        self.way = CubicSpline(keys[:, 0], keys[:, 1:], bc_type="periodic")
        self.light = studio(
            key=(-0.25, -0.75, 0.75),
            key_colour=(1.0, 0.93, 0.86),
            sky=(0.20, 0.21, 0.34),
            ground=(0.07, 0.05, 0.10),
            back=(0.016, 0.012, 0.034),
            rim=(0.8, 0.6, 0.3),
            rim_colour=(0.50, 0.55, 1.0),
            bounces=2,
        )

    def moment(self, t):
        """Where the pipe begins and ends, and its lights, at t seconds of the loop."""
        m = Moment()
        m.glow = GLOW
        m.head, m.head_size = self.length, 1.0
        m.tail, m.tail_size = self.length + 9.0, 0.0
        m.wave = wp.vec2(-99.0, -99.0)
        if not hasattr(self, "head"):
            return m
        start, full = HEAD[0][0], HEAD[-1][0]
        new = t
        if t > TAIL[0][0]:  # the old pipe runs out, and then the new one starts
            new = t - DURATION
            gone, end = float(self.tail(min(t, TAIL[-1][0]))), TAIL[-1][0]
            m.tail = gone * self.length
            m.tail_size = 1 - ease(t, end, end + 0.25)
            m.tail_light = 1.7 * ease(t, TAIL[0][0] - 0.01, 12.2) * m.tail_size
        m.head = float(self.head(min(max(new, start), full))) * self.length
        m.head_size = ease(new, start - 0.25, start + 0.1)
        m.head_light = 1.9 * m.head_size * (1 - ease(new, full, full + 0.7))
        place = [-99.0, -99.0]
        for k, (curve, keys) in enumerate(zip(self.waves, WAVES)):
            if keys[0][0] < t < keys[-1][0]:
                place[k] = float(curve(t)) * self.length
        m.wave = wp.vec2(*place)
        return m

    def cover(self, now):
        """Lay the skin of the pipe for this moment."""
        wp.launch(
            skin,
            dim=(self.rings + 4 * CAP, self.row),
            inputs=[
                self.points,
                self.pipe.normals,
                self.pipe.place,
                self.path_,
                now,
                self.rings,
                self.row,
                CAP,
            ],
            device=self.canvas.device,
        )

    def view(self, t):
        azimuth, height, distance, *aim, lens = self.way(t % DURATION)
        a, e = math.radians(azimuth), math.radians(height)
        out = np.array(
            [math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)]
        )
        return camera(np.array(aim) + distance * out, aim, lens)

    def render(self, t, seed=0):
        now = self.moment(t % DURATION)
        self.cover(now)
        self.mesh.refit()
        wp.launch(
            bake,
            dim=self.pipe.soft.shape,
            inputs=[self.pipe.soft, self.pipe, self.path_, now, self.light, SOFT_RAYS],
            device=self.canvas.device,
        )
        self.canvas.draw(shade, self.view(t), self.light, self.pipe, now, SAMPLES, seed)
        return self.canvas.finish(seed, bloom=0.26)


def soundtrack(sound, rng):
    """
    Ambient loop. The chords open as the cube fills; the choir shimmers while the two waves
    of light run through the pipe, and the drone is heaviest close among the tubes.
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
    The 3D Hilbert curve of order ORDER (8 x 8 x 8 cells, Skilling's transform) as a round
    tube of radius RADIUS cells whose corners are quarter circles. The mesh is laid once for
    the whole pipe. Every frame, rings outside the part that exists shrink to points, four
    rounded caps follow the ends, and the ray-tracing tree is only refitted.

    A Warp kernel traces SAMPLES rays per pixel with two mirror bounces and a soft key shadow.
    The soft light (open room, colour from neighbouring turns, and the light that runs inside
    the pipe) is computed on a grid over the whole surface each frame, so it has no noise.

    The new pipe starts while the old one runs out, and the camera's path is periodic, so the
    video loops.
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
