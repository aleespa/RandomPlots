"""
Every Seashell Is One Formula

A nautilus, an ammonite, a round sea snail, a tower shell. They look like four inventions, but here
one seashell turns into the next without a cut, because all four are the same shape with
different numbers.

Take a circle and swing it round an axis while it grows. Three numbers do the rest: how much it
grows in each turn, how far it sits from the axis, and how far it slides along it. The
palaeontologist David Raup drew shells like this with a computer in 1962, and set out the
geometry in full in 1966.

"Every" is a little generous. The formula fits most coiled shells, but not spines, flared lips
or the ones that change their plan halfway. The ribs, stripes and pearl here are our own
decoration on top of it.

Listen: a warm ambient chord for each shell, brightest beside the open mouth.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#seashell #logarithmicspiral #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import torch
import warp as wp
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import (
    Canvas,
    Studio,
    View,
    camera,
    noise3,
    primary,
    soft_step,
    studio,
)
from common.video import FPS, frame_count, render_frames

HOOK = "Every seashell\nis one formula"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 7.9
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 10  # rays per pixel

# --- The shells -----------------------------------------------------------------------
# Raup's three numbers and the finish of each shell:
#   grow   how many times bigger the circle is after one turn
#   wide   how far its centre sits from the axis, in radii
#   slide  how far it moves along the axis per turn: 0 flat, 1 just touching the turn before
# ribs, then three weights of the paint (flames across, bands along, white towards the
# mouth), how red the paint is, and the pose: spin about the axis, tilt and roll in degrees.
NUMBERS = "at grow wide slide ribs flames bands white red spin tilt roll".split()
SHELLS = (  # `at` is the middle of its rest, in seconds
    (0.0, 3.10, 0.94, 0.00, 0.00, 1.0, 0.00, 0.35, 0.90, 145, 62, 0),  # nautilus
    (3.5, 1.75, 1.90, 0.00, 1.00, 0.8, 0.25, 0.00, 0.15, 190, 60, 0),  # ammonite
    (
        7.2,
        2.00,
        1.02,
        0.66,
        0.00,
        0.6,
        0.80,
        0.00,
        1.00,
        228,
        12,
        10,
    ),  # round sea snail
    (11.0, 1.30, 1.02, 0.73, 0.15, 0.9, 0.30, 0.00, 0.55, 318, -5, -10),  # tower shell
)
REST = 1.0  # seconds each shell holds still
START = 0.45  # the loop begins this long after the middle of the first rest
TURNS = 12  # whorls in the mesh, more than any of them shows
RIBS = 26  # per turn
WALL = 0.085  # thickness of the shell, in radii of the tube
ROWS = (1400, 12, 150)  # along the outside, round the lip, and back down the inside
COLUMNS = 96

# (seconds, closeness, aim across, aim up): 1 fits the whole shell in the frame
CLOSE = (
    (0.0, 1.00, 0.0, 0.0),
    (3.6, 1.04, 0.0, 0.0),
    (6.7, 1.50, -0.20, -0.16),
    (9.6, 1.00, 0.0, 0.0),
    (12.5, 1.00, 0.0, 0.0),
)

# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {"sea": ("major", 48, "pad", "choir")}
SOUND = "sea"
CHORDS = (  # (start, length in seconds, scale degrees): one for each shell
    (13.0, 4.0, (0, 4, 7, 9)),
    (1.8, 4.2, (-2, 2, 5, 8)),
    (5.2, 4.4, (-4, 0, 4, 9)),
    (9.2, 4.2, (-3, 1, 4, 7)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_BRIGHT = ((0.6, 0.35), (3.0, 0.65), (6.8, 1), (10.4, 0.7), (13.6, 0.35))
SOUND_SHIMMER = ((1, 0.15), (6.6, 0.7), (10.4, 1), (13.4, 0.2))
SOUND_WEIGHT = ((1, 0.4), (6.8, 1), (10.4, 0.15), (14, 0.4))


@wp.struct
class Paint:
    flames: float
    bands: float
    white: float
    red: float


@wp.func
def painted(t: float, u: float, paint: Paint, state: wp.uint32):
    """The colour laid down at growth angle t and position u round the tube."""
    ring = wp.vec3(wp.cos(u), wp.sin(u), 0.0)
    wander = noise3(wp.vec3(1.3 * ring[0], 1.3 * ring[1], 1.1 * t), state)
    fine = noise3(wp.vec3(5.0 * ring[0], 5.0 * ring[1], 7.0 * t), state)
    flame = wp.sin(7.0 * t + 1.9 * wp.sin(u) + 0.5 * wp.sin(3.0 * u) + 1.1 * wander)
    band = wp.cos(4.0 * u + 0.7 * wander + 0.6)
    spots = band * (0.75 + 0.45 * wp.sin(14.0 * t + 1.6 * wander))
    value = paint.flames * flame + paint.bands * spots + 0.28 * fine + 0.12 * wander
    value -= 0.16 + 1.5 * paint.white * wp.smoothstep(-3.2, -0.5, t)
    value -= 0.5 * paint.flames * wp.smoothstep(0.0, 1.0, -ring[0] * 1.2)
    cover = wp.smoothstep(-0.10, 0.16, value)
    deep = wp.smoothstep(0.05, 0.75, value + 0.40 * fine)
    cream = (
        wp.vec3(0.68, 0.545, 0.39) * (1.0 + 0.10 * wander)
        + wp.vec3(0.05, 0.0, -0.02) * fine
    )
    rust = wp.vec3(0.43, 0.115, 0.030) * paint.red + wp.vec3(0.26, 0.120, 0.055) * (
        1.0 - paint.red
    )
    dark = wp.vec3(0.19, 0.030, 0.012) * paint.red + wp.vec3(0.085, 0.036, 0.020) * (
        1.0 - paint.red
    )
    pigment = rust * (1.0 - deep) + dark * deep
    return cream * (1.0 - cover) + pigment * cover


@wp.func
def nacre(x: float):
    """Mother-of-pearl: pale pink, green and blue, x = 1 the same as x = 0."""
    return wp.vec3(
        0.80 + 0.22 * wp.cos(6.2831853 * x),
        0.80 + 0.17 * wp.cos(6.2831853 * (x - 0.36)),
        0.82 + 0.22 * wp.cos(6.2831853 * (x - 0.64)),
    )


@wp.func
def room(d: wp.vec3, s: Studio):
    """What the gloss mirrors: a large window, a cool strip and a dim sky."""
    lift = 0.5 + 0.5 * d[2]
    out = s.ground * (1.0 - lift) * 0.6 + s.sky * lift * lift * 0.9
    out += s.key_colour * 6.5 * soft_step(wp.dot(d, s.key), 0.93, 70.0)
    flat = wp.normalize(wp.vec3(s.rim[0], s.rim[1], 0.0))
    side = wp.dot(wp.normalize(wp.vec3(d[0], d[1], 1e-5)), flat)
    tall = soft_step(d[2], -0.35, 14.0) * (1.0 - soft_step(d[2], 0.80, 14.0))
    out += s.rim_colour * 2.6 * soft_step(side, 0.94, 60.0) * tall
    # a broad dim panel beside the camera, for the pearl
    front = wp.dot(d, wp.normalize(wp.vec3(0.25, -0.9, 0.25)))
    return out + wp.vec3(0.95, 0.97, 1.0) * 1.1 * soft_step(front, 0.80, 16.0)


@wp.kernel(module="unique")
def shade(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    s: Studio,
    mesh: wp.uint64,
    normals: wp.array(dtype=wp.vec3),
    marks: wp.array(dtype=wp.vec4),
    paint: Paint,
    samples: int,
    seed: int,
):
    """
    The shell in the studio. marks holds, per corner: growth angle, place round the tube,
    0 outside to 1 inside, and the thickness of the wall.
    """
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    state = wp.rand_init(5)
    rng = wp.rand_init(seed, y * image.shape[1] + x)
    shift = wp.randf(rng)
    shift2 = wp.randf(rng)
    m = wp.mesh_get(mesh)
    pixel = view.lens / (0.5 * height)
    white = wp.vec3(1.0, 1.0, 1.0)
    total = wp.vec3(0.0, 0.0, 0.0)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        o, d = primary(view, float(x) + u, float(y) + v, width, height)
        out = wp.vec3(0.0, 0.0, 0.0)
        hit = wp.mesh_query_ray(mesh, o, d, 60.0)
        if not hit.result:
            px = (float(x) + u - 0.5 * width) / (0.5 * height)
            py = (0.5 * height - float(y) - v) / (0.5 * height)
            out += s.back * (0.22 + 1.35 * wp.exp(-3.4 * (px * px * 1.3 + py * py)))
        else:
            i0 = m.indices[3 * hit.face]
            i1 = m.indices[3 * hit.face + 1]
            i2 = m.indices[3 * hit.face + 2]
            w = 1.0 - hit.u - hit.v
            n = wp.normalize(
                hit.u * normals[i0] + hit.v * normals[i1] + w * normals[i2]
            )
            mark = hit.u * marks[i0] + hit.v * marks[i1] + w * marks[i2]
            p = o + hit.t * d
            # fine growth lines: a slope along the direction of growth
            a = m.points[i0]
            e1 = m.points[i1] - a
            e2 = m.points[i2] - a
            face = wp.cross(e1, e2)
            along = wp.cross(face, e1) * (marks[i2][0] - marks[i0][0]) + wp.cross(
                e2, face
            ) * (marks[i1][0] - marks[i0][0])
            rate = wp.length(along) / wp.max(wp.dot(face, face), 1e-20)  # dt per unit
            along = along / wp.max(wp.length(along), 1e-20)
            foot = pixel * hit.t * rate
            inner = mark[2]
            ring = wp.vec3(wp.cos(mark[1]), wp.sin(mark[1]), 0.0)
            wander = noise3(wp.vec3(2.0 * ring[0], 2.0 * ring[1], 2.5 * mark[0]), state)
            slope = float(0.0)
            for j in range(3):
                often = 34.0 * wp.pow(2.1, float(j))
                fade = 1.0 - wp.smoothstep(0.5, 1.6, often * foot)
                slope += (
                    0.065 * fade * wp.cos(often * mark[0] + (3.0 + float(j)) * wander)
                )
            n = wp.normalize(n - along * slope * (1.0 - 0.85 * inner))
            if wp.dot(n, d) > 0.0:
                n = n - 2.0 * wp.dot(n, d) * d
            look = wp.clamp(-wp.dot(n, d), 0.0, 1.0)
            skin = wp.vec3(0.0, 0.0, 0.0)
            if inner < 0.999:
                skin = painted(mark[0], mark[1], paint, state)
            film = nacre(
                1.25 * look + 0.10 * wander + 0.16 * wp.sin(mark[1] + 0.9 * mark[0])
            )
            pearl = wp.cw_mul(wp.vec3(0.88, 0.81, 0.80), film)
            pearl = pearl * (0.25 + 0.75 * wp.exp(0.8 * mark[0]))  # darker further in
            colour = skin * (1.0 - inner) + pearl * inner
            turn = 2.3999632 * float(k) + 6.2831853 * shift
            size = 0.13 * wp.sqrt(u)
            side = wp.normalize(wp.cross(s.key, wp.vec3(0.31, 0.17, 0.93)))
            key = wp.normalize(
                s.key
                + size * (wp.cos(turn) * side + wp.sin(turn) * wp.cross(s.key, side))
            )
            facing = wp.dot(n, key)
            light = wp.vec3(0.0, 0.0, 0.0)
            if facing > 0.0:
                if not wp.mesh_query_ray(mesh, p + 0.004 * n, key, 30.0).result:
                    light += s.key_colour * 2.15 * facing
            else:  # light soaking through a thin wall lit from the other side
                thick = mark[3]
                soak = wp.exp(-thick / 0.045)
                if soak > 0.02:
                    start = p - (thick * 1.5 + 0.006) * n
                    if not wp.mesh_query_ray(mesh, start, key, 30.0).result:
                        light += (
                            wp.cw_mul(s.key_colour, wp.vec3(1.0, 0.50, 0.24))
                            * 2.6
                            * soak
                            * (0.25 - facing)
                        )
            # one ray over the half-sphere: open sky, or warm light from the shell itself
            z = (float(k) + shift2) / float(samples)
            swing = 2.3999632 * float(k) * 1.0 + 6.2831853 * shift
            e3 = wp.normalize(wp.cross(n, wp.vec3(0.43, 0.71, 0.55)))
            e4 = wp.cross(n, e3)
            sky = wp.normalize(
                wp.sqrt(1.0 - z) * n
                + wp.sqrt(z) * (wp.cos(swing) * e3 + wp.sin(swing) * e4)
            )
            lift = 0.5 + 0.5 * sky[2]
            around = s.sky * lift + s.ground * (1.0 - lift)
            around += s.rim_colour * 1.5 * wp.max(wp.dot(sky, s.rim) - 0.45, 0.0)
            near = wp.mesh_query_ray(mesh, p + 0.004 * n, sky, 2.5)
            open_ = float(1.0)
            if near.result:
                open_ = 0.0
                warm = wp.vec3(0.14, 0.095, 0.068)
                pale = wp.vec3(0.78, 0.72, 0.70)  # pearl lights pearl
                around = (warm * (1.0 - inner) + pale * inner) * (
                    0.25 + 0.75 * wp.min(near.t, 1.0)
                )
            light += around
            out += wp.cw_mul(colour, light)
            glance = wp.pow(1.0 - look, 5.0)
            gloss = 0.05 + 0.09 * inner
            mirror = white * (gloss + (1.0 - gloss) * 0.7 * glance)
            mirror = wp.cw_mul(mirror, white * (1.0 - 0.8 * inner) + film * 0.8 * inner)
            d = wp.normalize(d + 2.0 * look * n)
            e3 = wp.normalize(wp.cross(d, wp.vec3(0.43, 0.71, 0.55)))
            rough = 0.11 * wp.sqrt(u)
            d = wp.normalize(
                d + rough * (wp.cos(turn) * e3 + wp.sin(turn) * wp.cross(d, e3))
            )
            seen = room(d, s)
            if wp.mesh_query_ray(mesh, p + 0.004 * n, d, 4.0).result:
                seen = wp.vec3(0.16, 0.12, 0.09) * (1.0 + 1.5 * inner)
            out += wp.cw_mul(mirror, seen)
        total += wp.min(out, wp.vec3(4.0, 4.0, 4.0))
    image[y, x] = total / float(samples)


class Morph:
    """The numbers of the shell at any moment: each holds for REST, then eases to the next."""

    def __init__(self):
        self.keys = [dict(zip(NUMBERS, s)) for s in SHELLS]
        self.names = [n for n in NUMBERS if n not in ("at", "spin")]
        times = [s["at"] for s in self.keys] + [DURATION]
        pace = 360 / DURATION  # one whole turn in the loop, never stopping
        extra = [s["spin"] - pace * s["at"] for s in self.keys]
        self.spin = CubicSpline(times, [*extra, extra[0]], bc_type="periodic")

    def __call__(self, t):
        t = (t + START) % DURATION
        times = [s["at"] for s in self.keys] + [DURATION]
        i = min(int(np.searchsorted(times, t, side="right")) - 1, len(SHELLS) - 1)
        a, b = self.keys[i], self.keys[(i + 1) % len(SHELLS)]
        x = (t - times[i] - REST / 2) / (times[i + 1] - times[i] - REST)
        # a rest is nearly still, never quite
        y = (t - times[i]) / (times[i + 1] - times[i])
        x = min(max(x, 0.0), 1.0)
        ease = 0.94 * x * x * x * (x * (6 * x - 15) + 10) + 0.06 * y
        out = {"spin": float(self.spin(t)) + 360 / DURATION * t}
        for n in self.names:
            p, q = a[n], b[n]
            if n == "grow":
                out[n] = math.exp((1 - ease) * math.log(p) + ease * math.log(q))
            else:
                out[n] = (1 - ease) * p + ease * q
        return out


class Scene:
    def __init__(self, width=None, height=None):
        self.canvas = Canvas(width, height) if width else Canvas()
        where = self.device = torch.device(self.canvas.device)
        outside, lip, inside = ROWS
        self.rows = sum(ROWS)
        # growth angle of each row, and how far through the wall it is: 0 outside, 1 inside
        s = torch.linspace(1, 0, outside, device=where, dtype=torch.float64)
        t = torch.cat(
            [
                -(s**1.6) * 2 * math.pi * TURNS,
                torch.zeros(lip, device=where, dtype=torch.float64),
                -torch.linspace(0, 1, inside + 1, device=where, dtype=torch.float64)[1:]
                ** 1.3
                * 2
                * math.pi
                * 1.3,
            ]
        )
        half = torch.linspace(0, math.pi, lip + 2, device=where, dtype=torch.float64)[
            1:-1
        ]
        deep = torch.cat(
            [
                torch.zeros(outside, device=where, dtype=torch.float64),
                0.5 - 0.5 * torch.cos(half),
                torch.ones(inside, device=where, dtype=torch.float64),
            ]
        )
        out = torch.zeros_like(t)
        out[outside : outside + lip] = torch.sin(half)  # the lip is rounded
        self.t, self.deep, self.out = t[:, None], deep[:, None], out[:, None]
        self.u = torch.linspace(
            0, 2 * math.pi, COLUMNS + 1, device=where, dtype=torch.float64
        )[None]
        g = torch.arange(self.rows * (COLUMNS + 1), device=where, dtype=torch.int32)
        g = g.reshape(self.rows, -1)
        quad = torch.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], -1)
        faces = quad.reshape(-1, 4)[:, [0, 1, 2, 0, 2, 3]].reshape(-1).contiguous()
        self.faces = faces
        self.indices = wp.from_torch(faces, dtype=wp.int32)
        self.morph = Morph()
        self.fit()

    def shape(self, now):
        """Points, normals and wall thickness of the shell, before its pose: Raup's model."""
        t, u = self.t, self.u
        grow, slide = now["grow"], now["slide"]
        size = grow ** (t / (2 * math.pi))
        rise = slide * (1 + 1 / grow) / (1 - 1 / grow)
        rib = torch.cos(RIBS * t).clamp_min(0) ** 2 * 0.11 * now["ribs"]
        rib = rib * (0.25 + 0.75 * (0.5 + 0.5 * torch.cos(u)))
        begin = ((t + 2 * math.pi * TURNS) / 1.5).clamp(0, 1)  # a round first chamber
        tube = (1 + rib * (1 - 0.6 * self.deep)) * torch.sqrt(1 - (1 - begin) ** 2)
        wall = WALL * (0.62 + 0.38 * (-t / 2.5).clamp(0, 1))  # thinner at the lip
        tube = tube - wall * self.deep
        r = size * (now["wide"] + tube * torch.cos(u))
        z = size * (-rise + tube * torch.sin(u))
        a = t + 0.5 * wall * self.out  # the rounded edge goes a little further round
        points = torch.stack(
            torch.broadcast_tensors(r * torch.cos(a), r * torch.sin(a), z), -1
        )
        return points, (size * wall).expand(-1, COLUMNS + 1)

    def pose(self, now):
        a, b, c = (math.radians(now[n]) for n in ("spin", "tilt", "roll"))
        spin = np.array(
            [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
        )
        tilt = np.array(
            [[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]]
        )
        roll = np.array(
            [[math.cos(c), 0, math.sin(c)], [0, 1, 0], [-math.sin(c), 0, math.cos(c)]]
        )
        return roll @ tilt @ spin

    def fit(self, count=300):
        """Centre and size of the shell as seen, all round the loop, smoothed."""
        found = []
        for i in range(count):
            now = self.morph(i * DURATION / count)
            p = self.shape(now)[0][::4, ::6].reshape(-1, 3)
            p = p @ torch.tensor(self.pose(now).T, device=self.device)
            low, high = p.amin(0), p.amax(0)
            found.append([*((low + high) / 2).tolist(), *(high - low).tolist()])
        found = np.array(found)
        # the shell fills the same width, unless it is a tall one
        size = np.maximum(found[:, 3] / 2.0, found[:, 5] / 2.9)
        found = np.column_stack([found[:, :3], np.log(size)])
        self.frame = gaussian_filter1d(
            found, count / DURATION * 0.22, axis=0, mode="wrap"
        )
        keys = np.array(CLOSE)
        keys = np.concatenate([keys + [lap * DURATION, 0, 0, 0] for lap in (-1, 0, 1)])
        self.close = PchipInterpolator(keys[:, 0], keys[:, 1:])

    def framing(self, t):
        n = len(self.frame)
        x = (t / DURATION * n) % n
        i = int(x)
        f = (1 - x + i) * self.frame[i] + (x - i) * self.frame[(i + 1) % n]
        return f[:3], math.exp(f[3])

    def render(self, t, seed=0, samples=SAMPLES):
        now = self.morph(t)
        points, wall = self.shape(now)
        centre, size = self.framing(t)
        turn = torch.tensor(self.pose(now).T, device=self.device)
        points = (points @ turn - torch.tensor(centre, device=self.device)) / size
        down = torch.gradient(points, dim=0)[0]
        ring = torch.cat([points[:, -2:-1], points, points[:, 1:2]], 1)
        across = ring[:, 2:] - ring[:, :-2]
        normals = torch.linalg.cross(down, across)
        normals = normals / normals.norm(dim=-1, keepdim=True).clamp_min(1e-20)
        marks = torch.stack(
            torch.broadcast_tensors(self.t, self.u, self.deep, wall / size), -1
        )
        vec = lambda f, kind: wp.from_torch(
            f.reshape(-1, f.shape[-1]).float().contiguous(), dtype=kind
        )
        mesh = wp.Mesh(vec(points, wp.vec3), self.indices, bvh_constructor="cubql")
        paint = Paint()
        for name in ("flames", "bands", "white", "red"):
            setattr(paint, name, float(now[name]))
        light = studio(
            key=(-0.62, -0.50, 0.68),
            rim=(0.85, 0.42, 0.20),
            key_colour=(1.0, 0.93, 0.84),
            rim_colour=(0.45, 0.70, 1.0),
            sky=(0.26, 0.33, 0.42),
            ground=(0.10, 0.09, 0.09),
            back=(0.010, 0.032, 0.040),
        )
        close, side, up = map(float, self.close(t))
        self.canvas.draw(
            shade,
            camera((side, -8.0 / close, up), (side, 0, up), 0.262),
            light,
            mesh.id,
            vec(normals, wp.vec3),
            vec(marks, wp.vec4),
            paint,
            samples,
            seed,
        )
        return self.canvas.finish(seed, bloom=0.08)


def soundtrack(sound, rng):
    """
    Ambient loop. One chord for each shell; they open and the drone swells at the close-up of
    the mouth, and the high voices climb with the tower.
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
    Raup's model of a coiled shell: a circle of radius grow^(t / 2 pi) at angle t round an
    axis, its centre `wide` radii away from it and sliding along it in proportion. Growth is
    interpolated by its logarithm and the slide by how much neighbouring turns overlap, so
    every shape in between is a closed, tightly coiled shell too.

    Each frame builds a mesh with the same topology: the outside, a rounded lip and the
    inside of the last turn, so the wall has a real thickness. Size and centre come from the
    bounds seen by the camera all round the loop, smoothed. A Warp kernel traces SAMPLES rays
    per pixel with soft sun, one sky ray, one mirror ray, and light soaking through the thin
    lip. Stripes and growth lines are functions of the growth angle and the place round the
    tube, so they ride on the shell as it changes; lines finer than a pixel fade out. The
    shell turns once on its axis, and after the last shell comes the first, so it loops.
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
