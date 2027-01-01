"""
Two Mazes That Never Meet

One smooth wall divides all of space into two mazes of tunnels. This surface is called the
gyroid. The gold maze and the blue maze are mirror images of each other, both go on for ever,
and no tunnel of one ever opens into the other.

Alan Schoen described it at NASA in 1970. It contains no straight lines at all, yet it
repeats perfectly in three directions. Nature uses it too: gyroids have been found in the
scales of butterfly wings, where they help make the colour.

We fly into the gold maze and follow its turns, with blue light soaking through the wall
from next door. However far you go, you never reach it. So we cheat: we open a hole in the
wall, slip through, and leave by the blue maze.

Listen: warm ambient chords in the gold maze, cooler ones in the blue, and a shimmer at the
crossing.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#gyroid #minimalsurface #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import torch
import warp as wp
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import (
    Canvas,
    Studio,
    View,
    backdrop,
    camera,
    primary,
    spectrum,
    studio,
    studio_light,
    unit,
)
from common.video import FPS, frame_count, render_frames, smoothstep

HOOK = "Two mazes\nthat never meet"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 0.1
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 6  # rays per pixel

WAVE = 3.5  # the gyroid's spatial frequency; it repeats every 2 pi / WAVE
WALL = 0.018  # half the wall's thickness
BALL = 2.0  # radius of the piece of gyroid seen from outside

# --- The flight --------------------------------------------------------------------
# Junctions of each maze, in units of pi / (4 WAVE): a walk from one opening of the ball to
# the middle through the gold maze, and out again through the blue one. Each step goes to a
# neighbouring junction. Between (1, 1, 1) and (-1, -1, -1) the camera crosses the wall.
GOLD = (
    (11, -9, 1), (9, -7, 1), (7, -5, 1), (5, -5, -1), (5, -3, -3),
    (3, -1, -3), (3, 1, -1), (1, 1, 1),
)  # fmt: skip
BLUE = (
    (-1, -1, -1), (1, -3, -1), (3, -3, 1), (3, -5, 3), (1, -5, 5),
    (-1, -7, 5), (-1, -9, 7), (-1, -11, 9),
)  # fmt: skip
# Outside: (direction from the ball's centre, distance), from the blue opening to the gold.
ORBIT = (
    ((-0.02, -0.80, 0.62), 4.4),
    ((0.15, -0.83, 0.56), 6.7),
    ((0.42, -0.82, 0.42), 7.7),
    ((0.64, -0.75, 0.24), 6.5),
    ((0.74, -0.67, 0.12), 4.2),
)
# (seconds, place on the path): places count the points above, ORBIT, then GOLD, then BLUE.
PACE = (
    (-2.0, 0.0), (-1.0, 1.0), (0.0, 2.0), (1.0, 3.0), (1.8, 4.0), (2.4, 5.0),
    (2.8, 6.0), (3.3, 7.0), (4.05, 8.0), (4.8, 9.0), (5.5, 10.0), (6.2, 11.0),
    (6.85, 12.0), (7.4, 12.5), (7.85, 13.0), (8.75, 14.0), (9.85, 15.0), (10.75, 16.0),
    (11.3, 17.0), (11.8, 18.0), (12.2, 19.0), (12.55, 20.0),
)  # fmt: skip
AHEAD = 0.42  # the camera looks at the point of the path this far on
TURN = (8.9, 11.2)  # seconds: it turns round at a junction and leaves backwards
FACE_BALL = (
    (11.0, 12.8),
    (1.6, 2.9),
)  # seconds: looking at the whole ball between these
FACE_HOLE = ((5.4, 6.8), (7.15, 8.7))  # seconds: looking straight through the opening
AIM = (0.0, 0.0, 0.08)
LENS_OUT, LENS_IN = 0.55, 0.85  # tan(half the vertical field of view)
ENTER, LEAVE = (1.4, 3.6), (10.6, 12.8)  # seconds: from the one lens to the other
# Beyond the ball the mazes go on, unseen from outside. Once the camera is in, light spreads
# outwards through them, and it draws back before the camera leaves.
ENDLESS = ((3.35, 4.7), (10.2, 11.6))
LAMP = 0.75  # seconds: how far a light flies ahead of the camera through the tunnels
HOLE = 0.18  # radius of the opening in the wall
HOLE_TIMES = ((6.2, 7.2), (7.9, 8.8))  # seconds: it opens, and closes behind the camera


# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {
    "pearl": ("lydian", 52, "choir", "pad"),
    "tunnel": ("dorian", 48, "pad", "choir"),
}
SOUND = "pearl"
CHORDS = (  # (start, length in seconds, scale degrees)
    (12.8, 3.8, (0, 4, 8, 9)),
    (2.6, 3.8, (1, 4, 6, 8)),
    (6.6, 3.6, (-2, 2, 5, 9)),
    (10.0, 2.6, (-3, 2, 4, 6)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_BRIGHT = ((0.3, 0.5), (3.4, 0.8), (5.8, 0.6), (7, 1), (9.5, 0.45), (12.5, 0.7))
SOUND_SHIMMER = ((0.5, 0.45), (4, 0.2), (6.9, 1), (9, 0.3), (12.8, 0.5))
SOUND_WEIGHT = ((0.5, 0.1), (3.8, 0.8), (6.9, 0.4), (9, 1), (12.4, 0.1))


@wp.struct
class Maze:
    hole: float  # radius of the opening at the origin, below 0 when shut
    ring: float  # glow of its edge
    front: float  # how far from the middle the light has spread; 0 when the ball is all
    inner: float  # 1 deep in the mazes, where their own colours take over
    inside: int  # 1 when the camera is within the ball
    glow: float
    lamp: wp.vec3  # a light that flies through the tunnels ahead of the camera


@wp.func
def gyroid(p: wp.vec3):
    x = p[0] * 3.5
    y = p[1] * 3.5
    z = p[2] * 3.5
    return wp.sin(x) * wp.cos(y) + wp.sin(y) * wp.cos(z) + wp.sin(z) * wp.cos(x)


@wp.func
def wall(p: wp.vec3, m: Maze):
    """Distance to the wall, with its round opening; the lip of the opening is rounded."""
    d = wp.abs(gyroid(p)) / (3.5 * 1.55) - 0.018
    if m.hole > 0.0:
        k = 0.03
        cut = m.hole - wp.length(p)
        h = wp.max(k - wp.abs(d - cut), 0.0) / k
        d = wp.max(d, cut) + h * h * k * 0.25
    return d


@wp.func
def wall_normal(p: wp.vec3, e: float, m: Maze):
    a = wp.vec3(1.0, -1.0, -1.0)
    b = wp.vec3(-1.0, -1.0, 1.0)
    c = wp.vec3(-1.0, 1.0, -1.0)
    d = wp.vec3(1.0, 1.0, 1.0)
    return wp.normalize(
        a * wall(p + e * a, m)
        + b * wall(p + e * b, m)
        + c * wall(p + e * c, m)
        + d * wall(p + e * d, m)
        + wp.vec3(1e-9, 0.0, 0.0)
    )


@wp.func
def ball_span(o: wp.vec3, d: wp.vec3):
    """Where a ray enters and leaves the ball; (1, -1) if it misses."""
    b = wp.dot(o, d)
    q = b * b - wp.dot(o, o) + 4.0
    if q <= 0.0:
        return wp.vec2(1.0, -1.0)
    return wp.vec2(-b - wp.sqrt(q), -b + wp.sqrt(q))


@wp.func
def lit_part(p: wp.vec3, m: Maze):
    """How much of a place beyond the ball the spreading light has reached."""
    w = wp.clamp((m.front - wp.length(p)) / (0.45 * m.front), 0.0, 1.0)
    return w * w * (3.0 - 2.0 * w)


@wp.func
def pearl(
    p: wp.vec3, n: wp.vec3, d: wp.vec3, e: float, direct: int, s: Studio, m: Maze
):
    """
    Light leaving the wall at p: a soap-film colour under the studio's lights, each side lit
    in its own maze's colour, with the other maze's light soaking through the wall.
    """
    look = wp.abs(wp.dot(n, d))
    film = spectrum(0.55 + 0.55 * look + 0.10 * wp.sin(1.3 * p[2] + p[0]))
    side = gyroid(p + 0.05 * n)
    gold = wp.vec3(1.0, 0.45, 0.09)
    blue = wp.vec3(0.08, 0.34, 1.0)
    lamp = blue
    other = gold
    if side > 0.0:
        lamp = gold
        other = blue
    colour = wp.vec3(0.36, 0.35, 0.40) * 0.55 + film * (0.30 - 0.14 * m.inner)
    tint = wp.vec3(0.16, 0.50, 1.50)
    if side > 0.0:
        tint = wp.vec3(2.10, 1.03, 0.15)
    white = wp.vec3(1.0, 1.0, 1.0)
    colour = wp.cw_mul(
        colour, white + (tint - white) * (m.inner * (0.25 + 0.65 * look))
    )
    # the other maze's light is brightest where one of its junctions lies behind the wall
    near = wp.clamp((wp.abs(gyroid(p - 0.24 * n)) - 1.095) / 0.14, 0.0, 1.0)
    near = near * near * (3.0 - 2.0 * near) * m.inner
    bare = (1.0 - near) * (1.0 - near)
    rest = 0.22 * (1.0 - look) * (1.0 - 0.6 * m.inner)
    glow = lamp * (0.95 * m.glow) * bare + other * (m.glow * rest)
    colour = colour * (0.12 + 0.88 * bare)
    soak = (other + wp.vec3(0.10, 0.10, 0.10) * near) * (1.25 * near)
    open_ = float(1.0)
    reach = float(0.02)
    for _ in range(5):
        open_ -= 0.17 * wp.max(reach - wall(p + reach * n, m), 0.0) / reach
        reach = reach * 2.1
    open_ = wp.max(open_, 0.04)
    facing = wp.max(wp.dot(n, s.key), 0.0)
    lit = float(1.0)
    if facing > 0.0 and s.shadow > 0.0:
        o = p + (2.0 * e) * n
        end = ball_span(o, s.key)[1]
        q = float(0.01)
        for _ in range(110):
            if end < 0.02:  # on the cut face the light arrives unhindered
                break
            h = wall(o + q * s.key, m)
            lit = wp.min(lit, s.softness * h / q)
            if lit < 0.003 or q >= end:
                break
            q = wp.min(q + wp.clamp(h * 0.5, 0.005, 0.05), end)
        lit = 1.0 - s.shadow * (1.0 - wp.clamp(lit, 0.0, 1.0))
    back = wp.max(wp.dot(n, s.rim), 0.0)
    lift = 0.5 + 0.5 * n[2]
    light = s.key_colour * 2.4 * facing * lit
    light += (s.sky * lift + s.ground * (1.0 - lift)) * open_
    light += s.rim_colour * 0.8 * back * open_
    to_lamp = m.lamp - p
    gap2 = wp.dot(to_lamp, to_lamp)
    shine = wp.max(0.15 + 0.85 * wp.dot(n, to_lamp) / wp.sqrt(gap2 + 1e-6), 0.0)
    light += wp.vec3(1.0, 0.92, 0.84) * m.inner * 0.20 * shine / (gap2 + 0.07)
    deep = 1.0 - 0.75 * m.inner * (1.0 - open_)  # tunnels darken where they close in
    out = wp.cw_mul(colour, light + glow * deep) + soak * deep
    if m.ring > 0.0 and direct == 1:  # the opening burns where it cuts the wall
        gap = (wp.length(p) - m.hole) / 0.014
        out += wp.vec3(1.0, 0.72, 0.50) * m.ring * 1.7 * wp.exp(-gap * gap)
        gap = (wp.length(p) - m.hole) / 0.16
        out += wp.vec3(1.0, 0.50, 0.32) * m.ring * 0.30 * wp.exp(-gap * gap)
    return wp.vec4(out[0], out[1], out[2], open_)


@wp.kernel(module="unique")
def shade(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    s: Studio,
    m: Maze,
    samples: int,
    seed: int,
):
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    rng = wp.rand_init(seed, y * image.shape[1] + x)
    shift = wp.randf(rng)
    pixel = view.lens / (0.5 * height)
    total = wp.vec3(0.0, 0.0, 0.0)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        sx = float(x) + u
        sy = float(y) + v
        o, d = primary(view, sx, sy, width, height)
        room = backdrop(sx, sy, width, height, s)
        span = ball_span(o, d)
        if span[1] < 0.0:
            total += room
            continue
        t = float(0.0)
        end = span[1]
        cut_face = int(0)
        if m.inside == 0:
            t = wp.max(span[0], 0.0)
            if wall(o + t * d, m) < 0.0:
                cut_face = 1
        elif m.front > 0.0:
            end = 26.0
        hit = int(1)  # a ray that runs out of steps is grazing the wall
        if cut_face == 0:
            for _ in range(240):
                h = wall(o + t * d, m)
                if h < 0.0003 + 0.35 * pixel * t:
                    break
                t += h * 0.85
                if t > end:
                    hit = 0
                    break
        if hit == 0:
            total += room
            continue
        p = o + t * d
        e = wp.max(0.0006, 0.5 * pixel * t)
        n = wall_normal(p, e, m)
        if cut_face == 1:
            n = p / 2.0
        here = pearl(p, n, d, e, 1, s, m)
        out = wp.vec3(here[0], here[1], here[2])
        look = wp.max(-wp.dot(n, d), 0.0)
        glance = wp.pow(1.0 - look, 5.0)
        sheen = (0.10 + 0.05 * m.inner + 0.85 * glance) * (0.35 + 0.65 * here[3])
        # one mirror bounce, scattered a little
        turn = 2.3999632 * float(k) + 6.2831853 * shift
        size = 0.035 * wp.sqrt(u)
        across = wp.normalize(wp.cross(n, wp.vec3(0.31, 0.17, 0.93)))
        r = d + 2.0 * look * n
        r = wp.normalize(
            r + size * (wp.cos(turn) * across + wp.sin(turn) * wp.cross(n, across))
        )
        q = p + (3.0 * e) * n
        mirrored = studio_light(r, s)
        rim_out = ball_span(q, r)[1]
        last = rim_out
        if m.front > 0.0:
            last = 7.0
        b = float(0.0)
        found = int(0)
        for _ in range(110):
            if b > last:
                break
            h = wall(q + b * r, m)
            if h < 0.0008 + 0.6 * pixel * (t + b):
                found = 1
                break
            b += h * 0.85
        if found == 1 and b <= last:
            at = q + b * r
            e2 = wp.max(0.001, pixel * (t + b))
            n2 = wall_normal(at, e2, m)
            seen = pearl(at, n2, r, e2, 0, s, m)
            w = 1.0
            if b > rim_out:
                w = lit_part(at, m)
            there = wp.vec3(seen[0], seen[1], seen[2])
            there += studio_light(r + 2.0 * wp.max(-wp.dot(n2, r), 0.0) * n2, s) * 0.06
            mirrored = mirrored * (1.0 - w) + there * w
        out += mirrored * sheen
        fade = wp.exp(-s.fog * t)
        out = out * fade + s.back * 1.1 * (1.0 - fade)
        if t > span[1]:  # beyond the ball
            w = lit_part(p, m)
            out = room * (1.0 - w) + out * w
        total += wp.min(out, wp.vec3(5.0, 5.0, 5.0))
    image[y, x] = total / float(samples)


def value(p):
    """The gyroid function: 0 on the wall, above 0 in the gold maze, below in the blue."""
    x, y, z = np.moveaxis(np.asarray(p) * WAVE, -1, 0)
    return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)


def slope(p):
    """Gradient of `value`, per WAVE."""
    x, y, z = np.moveaxis(np.asarray(p) * WAVE, -1, 0)
    sx, sy, sz, cx, cy, cz = (f(a) for f in (np.sin, np.cos) for a in (x, y, z))
    return np.stack([cx * cy - sz * sx, cy * cz - sx * sy, cz * cx - sy * sz], -1)


def ease(t, span):
    """0 before the span of seconds, 1 after it."""
    return float(smoothstep((t - span[0]) / (span[1] - span[0])))


def between(t, rise, fall):
    """1 between the two spans of seconds, 0 outside them, within one lap."""
    return ease(t, rise) - ease(t, fall)


def slerp(a, b, w):
    """Rows of unit vectors turned from a to b by the fractions w."""
    angle = np.arccos(np.clip((a * b).sum(1, keepdims=True), -1, 1)) + 1e-6
    out = np.sin((1 - w) * angle) * a + np.sin(w * angle) * b
    return out / np.linalg.norm(out, axis=1, keepdims=True)


class Scene:
    STEPS = 30  # points of the path per junction

    def __init__(self):
        self.canvas = Canvas()
        unit_ = math.pi / 4 / WAVE
        corners = [distance * unit(way) for way, distance in ORBIT]
        corners += [unit_ * np.array(c, float) for c in GOLD + BLUE]
        self.build(np.array(corners))

    def build(self, corners):
        """
        The path: a closed line through the corners, relaxed until it is smooth while the
        mazes' walls push it to the middle of the tunnels; then the camera's place and
        directions for every moment.
        """
        loop = np.vstack([corners, corners[:1]])
        u = np.arange(len(corners) * self.STEPS) / self.STEPS
        line = np.stack([np.interp(u, np.arange(len(loop)), c) for c in loop.T], 1)
        middle = u - (len(ORBIT) + len(GOLD) - 0.5)
        side = np.where(middle < 0, 1.0, -1.0)
        # no push outside the ball, nor at the crossing, where the line must meet the wall
        push = side * (np.linalg.norm(line, axis=1) < 2.4)
        push = push * np.clip((np.abs(middle) - 0.15) / 0.25, 0, 1)
        start = line.copy()
        for _ in range(4000):
            bend = np.roll(line, 1, 0) + np.roll(line, -1, 0) - 2 * line
            need = push * np.clip(1.3 - side * value(line), 0, 1)
            line = line + 0.45 * bend + 0.0015 * (start - line)
            line = line + 0.004 * need[:, None] * slope(line)
            line[np.abs(middle) < 1e-9] = 0.0  # straight through the opening's centre
        self.line = line

        # a timetable, smoothed so that the speed changes gently
        rate = 240
        clock = np.arange(int(DURATION * rate)) / rate
        seconds, places = zip(*PACE)
        pace = PchipInterpolator(
            np.r_[seconds, seconds[0] + DURATION], np.r_[places, len(corners)]
        )
        place = pace((clock - seconds[0]) % DURATION + seconds[0]) % len(corners)
        around = np.vstack([line, line[:1]])
        grid = np.arange(len(around)) / self.STEPS
        at = lambda q: np.stack(
            [np.interp(q % len(corners), grid, c) for c in around.T], 1
        )
        eyes = gaussian_filter1d(at(place), 0.13 * rate, axis=0, mode="wrap")

        # where to look: along the path, back along it after the turn, or at the ball
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(around, axis=0), axis=1))]
        arc = np.interp(place, grid, length)
        reach = lambda q: np.stack(
            [np.interp(q % length[-1], length, c) for c in around.T], 1
        )
        norm = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
        ahead = norm(reach(arc + AHEAD) - eyes)
        behind = norm(reach(arc - AHEAD) - eyes)
        ball = norm(np.array(AIM) - eyes)
        # the turn goes by way of the junction's third tunnel
        third = unit(np.array([1.0, 1.0, 0.0]))
        w = np.array([ease(t, TURN) for t in clock])[:, None]
        third = np.broadcast_to(third, ahead.shape)
        turned = slerp(slerp(ahead, third, w), slerp(third, behind, w), w)
        h = np.array([between(t, *FACE_HOLE) for t in clock])[:, None]
        beyond = np.array([ease(t, (6.6, 7.3)) for t in clock])[:, None]
        turned = slerp(turned, norm(beyond * np.full(3, -0.45) - eyes), h)
        later = np.where(clock < FACE_BALL[1][1] + 1, clock + DURATION, clock)
        fall = [x + DURATION for x in FACE_BALL[1]]
        f = np.array([between(t, FACE_BALL[0], fall) for t in later])[:, None]
        views = slerp(turned, ball, f)
        views = norm(gaussian_filter1d(views, 0.16 * rate, axis=0, mode="wrap"))

        # "up" is carried along, so the picture never flips, and drifts upright outside
        up, ups = np.array([0.0, 0.0, 1.0]), []
        for lap in range(3):
            for i, v in enumerate(views):
                level = np.array([0.0, 0.0, 1.0]) - v[2] * v
                up = up + 0.012 * f[i, 0] * level
                up = unit(up - up @ v * v)
                if lap == 2:
                    ups.append(up)
        wrap = lambda a: np.vstack([a, a[:1]])
        self.clock = np.append(clock, DURATION)
        self.eyes, self.views, self.ups = wrap(eyes), wrap(views), wrap(np.array(ups))

    def at(self, table, t):
        return np.array([np.interp(t % DURATION, self.clock, c) for c in table.T])

    def clearance(self, t):
        """About how far the camera is from the wall, in scene units."""
        return abs(value(self.at(self.eyes, t))) / (WAVE * 1.55) - WALL

    def shot(self, t):
        t = t % DURATION
        eye = self.at(self.eyes, t)
        lens = LENS_OUT * (LENS_IN / LENS_OUT) ** between(t, ENTER, LEAVE)
        view = camera(eye, eye + self.at(self.views, t), lens, up=self.at(self.ups, t))
        m = Maze()
        m.inside = int(np.linalg.norm(eye) < BALL)
        spread = between(t, *ENDLESS) * m.inside
        m.front = 2.0 * 16.0**spread if spread > 0 else 0.0
        opened = between(t, *HOLE_TIMES)
        m.hole = HOLE * opened if opened > 0 else -1.0
        m.ring = float(smoothstep(opened / 0.15))
        within = between(t, ENTER, LEAVE)
        m.glow = 1.0 + 0.1 * within
        m.lamp = wp.vec3(*self.at(self.eyes, t + LAMP * (1 - 2 * ease(t, TURN))))
        m.inner = 0.3 + 0.7 * within
        dim = lambda colour, by: np.array(colour) * (1 - by * within)
        light = studio(
            sky=dim((0.20, 0.22, 0.34), 0.75),
            back=(0.016, 0.014, 0.040),
            key_colour=dim((1.0, 0.93, 0.84), 0.6),
            rim_colour=dim((0.8, 0.4, 0.9), 0.65),
            fog=0.20 * spread,
            shadow=1.0 - spread,
        )
        return view, light, m

    def render(self, t, seed=0):
        self.canvas.draw(shade, *self.shot(t), SAMPLES, seed)
        return self.canvas.finish(seed)


def soundtrack(sound, rng):
    """
    Ambient loop. Warm chords in the gold maze, cooler ones in the blue, a shimmer at the crossing.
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
    The gyroid sin x cos y + sin y cos z + sin z cos x = 0, thickened into a wall and cut to
    a ball, ray marched in a Warp kernel: SAMPLES rays per pixel, each with a soft shadow,
    ambient occlusion and one mirror bounce. The function is above 0 in one maze and below 0
    in the other, which picks the colour of the light; where a junction of the other maze
    lies just behind the wall, that maze's light shows through.

    The camera's path joins neighbouring junctions of each maze (the gyroid function's peaks,
    which form a network with three tunnels at each), relaxed into a smooth curve that stays
    near the middle of the tunnels. It crosses the wall once, through a round opening cut for
    it at the origin. The mazes only look endless from inside: once the camera is in the
    ball, light spreads outwards through the tunnels beyond it, and draws back before the
    camera leaves. The path is closed, so the video loops.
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
