"""
A Magnet Makes This Liquid Grow Spikes

This is ferrofluid, a liquid full of magnetic particles far too small to see. Left alone,
it lies flat in its dish like black ink.

Bring a strong magnet close, and nothing happens at first. Then the field passes a critical
strength, and the whole surface stands up at once, in a hexagonal crown of spikes.

Each spike is a truce. Magnetism pulls the liquid up, while gravity and surface tension pull
it back down. Make the field stronger and the spikes grow taller, make it weaker and they
sink. Take the magnet away, and the ferrofluid is a still black pool again.

This is called the Rosensweig instability, described in 1967. Here it is sculpted in code,
not filmed.

Listen: dark ambient chords that rise with the spikes and breathe with the magnet.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#ferrofluid #magnetism #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import torch
import warp as wp
from scipy.interpolate import CubicSpline, PchipInterpolator

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import Canvas, View, camera, primary, soft_step
from common.video import FPS, HEIGHT, WIDTH, frame_count, render_frames, smoothstep

HOOK = "A magnet makes\nthis liquid grow"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 7.5
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 10  # rays per pixel where the picture is busy
FEWEST = 4  # and where it is smooth

# --- The liquid (the dish has radius 2) ------------------------------------------------
SPACING = 0.50  # between neighbouring spikes
CROWN = 1.60  # no spikes beyond this radius
REACH = 5  # spikes are looked up in a (2 REACH + 1)^2 table of hexagonal cells
TALL, SHORT = 1.05, 0.42  # height of the spikes in the middle and at the edge
LEAN = 0.20  # how much the outer spikes lean outwards, per unit of radius
BLEND = 0.050  # width of the smooth foot where a tall spike meets the pool
SWELL = 0.20  # height of the mound under the crown
HIDDEN = 0.15  # depth of a sleeping spike's tip under the surface

# --- The magnet: (seconds, field strength); spikes need more than CRITICAL ---------------
FIELD = (
    (0.0, 0.0),
    (0.7, 0.0),
    (3.3, 1.0),
    (5.2, 1.0),
    (6.2, 0.80),
    (7.4, 1.14),
    (8.7, 0.80),
    (9.9, 1.12),
    (10.8, 0.94),
    (13.0, 0.0),
    (15.0, 0.0),
)
CRITICAL = 0.12
SPRING, DAMPING = 6.2, 0.50  # of a spike's height: heavy, one small overshoot
SWAY_SPRING, SWAY_DAMPING = 4.4, 0.35
SWAY = 0.10  # how far the magnet's wandering tilts the spikes

# --- The camera: (seconds, position, point it looks at) ----------------------------------
PATH = (
    (0.0, (0.25, -6.05, 5.30), (0.0, 0.0, 0.02)),
    (2.2, (0.95, -5.40, 4.10), (0.0, 0.0, 0.10)),
    (4.2, (1.55, -4.05, 2.55), (0.0, 0.0, 0.28)),
    (6.2, (1.10, -2.75, 1.25), (0.05, 0.0, 0.36)),
    (8.2, (-0.10, -2.50, 0.98), (-0.05, 0.1, 0.38)),
    (10.2, (-1.25, -3.05, 1.60), (-0.05, 0.0, 0.32)),
    (12.4, (-1.15, -4.75, 3.60), (0.0, 0.0, 0.12)),
    (15.0, (0.25, -6.05, 5.30), (0.0, 0.0, 0.02)),
)
LENS = 0.50

# --- Strip lights: centre, half length, half width (vectors), colour -----------------------
WARM, TEAL = np.array([1.0, 0.56, 0.26]), np.array([0.08, 0.72, 0.95])
LIGHTS = (
    # above, running away from the camera: two bars across the flat pool
    ((-1.75, 3.0, 3.6), (0.10, 4.5, 0.5), (0.20, 0.0, 0.0), 3.2 * WARM),
    ((1.75, 3.0, 3.6), (-0.10, 4.5, 0.5), (0.20, 0.0, 0.0), 2.8 * TEAL),
    # upright, at both sides: a broad and a narrow line of light down every spike
    ((-4.6, -0.9, 2.4), (0.3, 0.0, 2.9), (0.16, 0.85, 0.0), 4.0 * WARM),
    ((-4.2, 1.6, 2.4), (0.3, 0.0, 2.9), (0.10, 0.16, 0.0), 4.0 * WARM),
    ((-3.0, 4.6, 2.2), (0.2, 0.0, 2.6), (0.50, 0.30, 0.0), 2.6 * WARM),
    ((4.6, -0.5, 2.4), (-0.3, 0.0, 2.9), (0.16, -0.85, 0.0), 3.4 * TEAL),
    ((4.2, 1.9, 2.4), (-0.3, 0.0, 2.9), (0.10, -0.16, 0.0), 3.6 * TEAL),
    ((3.0, 4.6, 2.2), (-0.2, 0.0, 2.6), (0.50, -0.30, 0.0), 2.8 * TEAL),
    # behind the camera: two more lines down the front of every spike
    ((-2.9, -5.4, 4.4), (0.0, 0.3, 4.4), (0.42, -0.21, 0.0), 3.0 * WARM),
    ((2.5, -5.8, 4.4), (0.0, 0.3, 4.4), (0.36, 0.18, 0.0), 2.6 * TEAL),
)
BACK = (0.010, 0.030, 0.040)


# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {
    "iron": ("dorian", 45, "strings", "pad"),
    "tide": ("minor", 47, "pad", "choir"),
}
SOUND = "iron"
CHORDS = (  # (start, length in seconds, scale degrees)
    (12.6, 4.0, (0, 4, 7)),
    (1.2, 3.6, (-2, 2, 4, 7)),
    (5.0, 3.4, (0, 3, 6, 8)),
    (9.0, 3.2, (-3, 1, 4, 6)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_BRIGHT = (
    (1.3, 0.1),
    (3.5, 1),
    (5.6, 0.7),
    (7.4, 1),
    (8.7, 0.7),
    (10.1, 0.95),
    (12.8, 0.1),
)
SOUND_SHIMMER = (
    (1.3, 0.05),
    (3.4, 0.9),
    (5.5, 0.3),
    (7.4, 0.8),
    (8.7, 0.35),
    (10.1, 0.7),
    (12.5, 0.05),
)
SOUND_WEIGHT = (
    (1, 0.2),
    (3.6, 1),
    (5.6, 0.5),
    (7.4, 1),
    (8.7, 0.5),
    (10.1, 0.9),
    (12.8, 0.2),
)


@wp.struct
class Lamp:
    centre: wp.vec3
    length: wp.vec3
    width: wp.vec3
    colour: wp.vec3


@wp.struct
class Spike:
    foot: wp.vec3
    lean: wp.vec2  # sideways shift per unit of height
    height: float  # of the tip over the foot; negative when asleep
    weight: float  # 0 for empty cells
    awake: float  # 0 deep under the surface, 1 once the tip comes near it


@wp.struct
class Pool:
    spacing: float
    lean: float
    sway: wp.vec2
    blend: float
    swell: float
    level: float
    ring: float  # round ripples: amplitude now
    hexes: float  # six-sided ripples: amplitude now
    reach: int
    back: wp.vec3


@wp.func
def bed(x: float, y: float, s: Pool):
    """Slopes and height of the pool without spikes: a mound, ripples, a rim that clings."""
    r2 = x * x + y * y + 1e-9
    r = wp.sqrt(r2)
    mound = s.swell * wp.exp(-0.75 * r2)
    edge = 0.05 * wp.exp(-(1.97 - r) * 14.0)
    thin = 1.0 / wp.sqrt(1.0 + 4.0 * r)
    h = s.level + mound + edge + s.ring * wp.cos(9.5 * r) * thin
    slope = -1.5 * mound + 14.0 * edge / r
    slope -= s.ring * 9.5 * wp.sin(9.5 * r) * thin / r
    # ripples in the spikes' own six-sided pattern
    k = 7.2551975 / s.spacing  # 4 pi / sqrt(3)
    a = k * x
    b = k * (0.5 * x + 0.8660254 * y)
    c = k * (0.5 * x - 0.8660254 * y)
    size = s.hexes * wp.exp(-0.6 * r2)
    v = size * (wp.cos(a) + wp.cos(b) + wp.cos(c))
    gx = slope * x - size * k * (wp.sin(a) + 0.5 * (wp.sin(b) + wp.sin(c)))
    gy = slope * y - size * k * 0.8660254 * (wp.sin(b) - wp.sin(c))
    return wp.vec3(gx - 1.2 * x * v, gy - 1.2 * y * v, h + v)


@wp.func
def liquid(p: wp.vec3, spikes: wp.array2d(dtype=Spike), s: Pool):
    near = float(0.0)
    clear = p[2] - s.level - s.swell - 14.0 * s.blend
    if clear < 0.0:  # higher up the pool has no say
        b = bed(p[0], p[1], s)
        pool = (p[2] - b[2]) / wp.sqrt(1.0 + b[0] * b[0] + b[1] * b[1])
        near = wp.exp(-wp.clamp(pool / s.blend, -20.0, 40.0))
    # the hexagonal cell under this point, with the lean taken out
    rise = wp.max(p[2] - s.level, 0.0)
    x = (p[0] - s.sway[0] * rise) / (1.0 + s.lean * rise)
    y = (p[1] - s.sway[1] * rise) / (1.0 + s.lean * rise)
    v = float(y / (0.8660254 * s.spacing))
    u = float(x / s.spacing - 0.5 * v)
    col = wp.floor(u)
    row = wp.floor(v)
    u -= col
    v -= row
    turn = int(1)
    if u + v > 1.0:  # the far triangle of the cell: count from its corner
        col += 1.0
        row += 1.0
        u = 1.0 - u
        v = 1.0 - v
        turn = -1
    # the nearest spike, then that one and its six neighbours
    if u > v and u > 1.0 - u - v:
        col += float(turn)
    elif v > 1.0 - u - v:
        row += float(turn)
    for j in range(-1, 2):
        for i in range(-1, 2):
            if i == j and i != 0:
                continue
            a = int(col) + i + s.reach
            c = int(row) + j + s.reach
            if a < 0 or c < 0 or a > 2 * s.reach or c > 2 * s.reach:
                continue
            one = spikes[c, a]
            if one.weight * one.awake <= 0.0:
                continue
            z = p[2] - one.foot[2]
            ux = p[0] - one.foot[0] - one.lean[0] * z
            uy = p[1] - one.foot[1] - one.lean[1] * z
            far2 = (ux * ux + uy * uy) / (1.33 * s.spacing * s.spacing)
            if far2 >= 1.0:
                continue
            # a cone with a slightly rounded tip: a hyperboloid, smooth everywhere
            tall = wp.sqrt(wp.max(one.height, 0.0) * wp.max(one.height, 0.0) + 0.05)
            wide = 0.60 * s.spacing * one.weight
            size = wp.sqrt(tall * tall + wide * wide)
            up = tall / size
            out = wide / size
            tip = 0.003 + 0.10 * wp.exp(-5.0 * wp.max(one.height, 0.0))
            cone = wp.sqrt((ux * ux + uy * uy) * up * up + tip * tip) - tip
            cone += (z - one.height) * out
            if cone < 16.0 * s.blend:  # fading out before the next cells come in
                fade = (1.0 - far2 * far2) * (1.0 - far2 * far2) * one.awake
                near += fade * wp.exp(-wp.max(cone / s.blend, -20.0))
    return -s.blend * wp.log(near + 1e-17)


@wp.func
def dish(p: wp.vec3):
    """A shallow bowl's wall: a rounded ring."""
    r = wp.sqrt(p[0] * p[0] + p[1] * p[1])
    qx = wp.abs(r - 2.04) - 0.030
    qz = wp.abs(p[2] + 0.13) - 0.19
    out = wp.sqrt(wp.max(qx, 0.0) * wp.max(qx, 0.0) + wp.max(qz, 0.0) * wp.max(qz, 0.0))
    return out + wp.min(wp.max(qx, qz), 0.0) - 0.035


@wp.func
def scene(p: wp.vec3, spikes: wp.array2d(dtype=Spike), s: Pool):
    r = wp.sqrt(p[0] * p[0] + p[1] * p[1])
    wet = liquid(p, spikes, s)
    wet = wp.max(wet, r - 2.03)
    return wp.min(wet, dish(p))


@wp.func
def lamps_seen(o: wp.vec3, d: wp.vec3, lamps: wp.array(dtype=Lamp), s: Pool):
    """What the liquid mirrors: dark room, strip lights with crisp edges."""
    lift = 0.5 + 0.5 * d[2]
    out = s.back * (0.15 + 0.55 * lift * lift)
    for i in range(lamps.shape[0]):
        one = lamps[i]
        n = wp.cross(one.length, one.width)
        down = wp.dot(d, n)
        if wp.abs(down) < 1e-6:
            continue
        t = wp.dot(one.centre - o, n) / down
        if t <= 0.0:
            continue
        q = o + t * d - one.centre
        a = wp.abs(wp.dot(q, one.length)) / wp.dot(one.length, one.length)
        b = wp.abs(wp.dot(q, one.width)) / wp.dot(one.width, one.width)
        edge = 1.0 - wp.smoothstep(0.80, 1.05, b)
        end = 1.0 - wp.smoothstep(0.55, 1.05, a)
        out += one.colour * edge * end
        # a faint glow around each tube
        out += one.colour * 0.03 * wp.exp(-0.5 * b * b) * end
    return out


@wp.kernel(module="unique")
def shade(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    spikes: wp.array2d(dtype=Spike),
    lamps: wp.array(dtype=Lamp),
    s: Pool,
    top: float,
    samples: int,
):
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    pixel = view.lens / (0.5 * height)
    total = wp.vec3(0.0, 0.0, 0.0)
    lowest = float(1e9)
    highest = float(0.0)
    count = float(0.0)
    for k in range(samples):
        if k == FEWEST and highest - lowest < 0.02 + 0.06 * highest:
            break  # a smooth part of the picture: no need for more
        u = 0.7548777 * float(k) + 0.5
        u = u - wp.floor(u)
        v = 0.5698403 * float(k) + 0.5
        v = v - wp.floor(v)
        o, d = primary(view, float(x) + u, float(y) + v, width, height)
        px = (float(x) + u - 0.5 * width) / (0.5 * height)
        py = (0.5 * height - float(y) - v) / (0.5 * height)
        room = s.back * (0.30 + 1.25 * wp.exp(-3.0 * (px * px * 1.6 + py * py)))
        through = float(1.0)
        out = wp.vec3(0.0, 0.0, 0.0)
        travelled = float(0.0)
        edge = float(1.0)
        for bounce in range(4):
            # only the slab and cylinder around the dish can be hit
            t = float(0.0)
            end = float(30.0)
            if o[2] > top:
                if d[2] >= 0.0:
                    end = -1.0
                else:
                    t = (top - o[2]) / d[2]
            elif d[2] > 0.0:
                end = (top - o[2]) / d[2]
            table = float(1e9)
            if d[2] < 0.0:
                table = (-0.355 - o[2]) / d[2]
                end = wp.min(end, table)
            aa = d[0] * d[0] + d[1] * d[1]
            bb = o[0] * d[0] + o[1] * d[1]
            cc = o[0] * o[0] + o[1] * o[1] - 2.115 * 2.115
            disc = bb * bb - aa * cc
            if disc <= 0.0:
                end = -1.0
            else:
                root = wp.sqrt(disc)
                t = wp.max(t, (-bb - root) / aa)
                end = wp.min(end, (-bb + root) / aa)
            hit = int(0)
            close = 0.3 if bounce == 0 else 1.0
            if t < end:
                for _ in range(160 if bounce == 0 else 70):
                    h = scene(o + t * d, spikes, s)
                    if h < 0.0002 + close * pixel * (travelled + t):
                        hit = 1
                        break
                    t += wp.min(h * 0.95, 0.40 * s.spacing)
                    if t > end:
                        break
            if hit == 0:
                if table < 1e8 and bounce == 0:
                    # the dark table the dish stands on
                    p = o + table * d
                    r = wp.sqrt(p[0] * p[0] + p[1] * p[1])
                    near = wp.clamp((r - 2.07) / 0.9, 0.0, 1.0)
                    dark = 0.25 + 0.75 * near * near * (3.0 - 2.0 * near)
                    out += room * dark
                elif bounce == 0:
                    out += room
                else:
                    out += through * lamps_seen(o, d, lamps, s)
                break
            p = o + t * d
            travelled += t
            if bounce == 1:  # near a spike's edge its neighbours are squeezed to grain
                through = through * wp.smoothstep(0.08, 0.50, edge)
            e = wp.max(0.0006, 0.5 * pixel * travelled)
            n = wp.normalize(
                wp.vec3(1.0, -1.0, -1.0)
                * scene(p + e * wp.vec3(1.0, -1.0, -1.0), spikes, s)
                + wp.vec3(-1.0, -1.0, 1.0)
                * scene(p + e * wp.vec3(-1.0, -1.0, 1.0), spikes, s)
                + wp.vec3(-1.0, 1.0, -1.0)
                * scene(p + e * wp.vec3(-1.0, 1.0, -1.0), spikes, s)
                + wp.vec3(1.0, 1.0, 1.0)
                * scene(p + e * wp.vec3(1.0, 1.0, 1.0), spikes, s)
            )
            look = wp.clamp(-wp.dot(n, d), 0.0, 1.0)
            glance = (1.0 - look) * (1.0 - look)
            glance = glance * glance * (1.0 - look)
            mirror = 0.16 + 0.84 * glance
            through = through * mirror
            if bounce == 0:
                # the very edge of a spike would mirror everything at once: let it go dark
                edge = look
                through = through * 2.2 * wp.smoothstep(0.04, 0.30, look)
            d = d + 2.0 * look * n
            o = p + (3.0 * e) * n
            if bounce == 3 or through < 0.03:
                out += through * lamps_seen(o, d, lamps, s)
                break
        out = wp.min(out, wp.vec3(2.5, 2.5, 2.5))
        total += out
        count += 1.0
        bright = wp.min(wp.max(out[0], wp.max(out[1], out[2])), 1.2)
        lowest = wp.min(lowest, bright)
        highest = wp.max(highest, bright)
    image[y, x] = total / count


def spring(force, pull, damping, step):
    """A damped spring chasing `force` (rows are times), settled into its periodic motion."""
    where, speed = np.zeros(force.shape[1]), np.zeros(force.shape[1])
    for _ in range(3):
        out = np.empty_like(force)
        for i, goal in enumerate(force):
            speed += step * (pull * pull * (goal - where) - 2 * damping * pull * speed)
            where = where + step * speed
            out[i] = where
    return out


class Scene:
    def __init__(self):
        self.canvas = Canvas(WIDTH, HEIGHT)
        self.device = self.canvas.device
        j, i = np.mgrid[-REACH : REACH + 1, -REACH : REACH + 1]
        x, y = SPACING * (i + 0.5 * j), SPACING * math.sqrt(0.75) * j
        r = np.hypot(x, y)
        self.x, self.y, self.r = x, y, r
        self.inside = r < CROWN
        u = np.clip(r / CROWN, 0, 1)
        self.tall = SHORT + (TALL - SHORT) * (1 - u**2) ** 1.1
        self.wide = np.where(self.inside, 1.0 - 0.12 * u**4, 0.0)
        # the field, and what the liquid makes of it: heavy spikes that lag and overshoot,
        # the outer ones a moment later
        self.clock = np.linspace(0, DURATION, 3601)[:-1]
        step = self.clock[1]
        times, strengths = zip(*FIELD)
        field = PchipInterpolator(times, strengths)
        late = (self.clock[:, None] - 0.16 * r.ravel()[None]) % DURATION
        pull = (np.clip(field(late) - CRITICAL, 0, None) / (1 - CRITICAL)) ** 0.75
        goal = pull * self.tall.ravel() - (1 - np.minimum(1, 4 * pull)) * HIDDEN
        self.heights = spring(goal, SPRING, DAMPING, step)
        now = field(self.clock)
        mound = np.stack([now, field((self.clock + 0.25) % DURATION)], 1)
        self.mound = spring(mound, 5.0, 0.6, step)
        w = 2 * math.pi / DURATION * self.clock
        wander = np.stack(
            [np.sin(6 * w) + 0.5 * np.sin(4 * w + 1), 0.8 * np.cos(5 * w)], 1
        )
        self.sway = spring(
            SWAY * wander * now[:, None], SWAY_SPRING, SWAY_DAMPING, step
        )
        times, eyes, aims = zip(*PATH)
        self.eye = CubicSpline(times, eyes, bc_type="periodic")
        self.aim = CubicSpline(times, aims, bc_type="periodic")
        lamps = []
        for centre, length, width, colour in LIGHTS:
            lamp = Lamp()
            lamp.centre, lamp.length = wp.vec3(*centre), wp.vec3(*length)
            lamp.width, lamp.colour = wp.vec3(*width), wp.vec3(*map(float, colour))
            lamps.append(lamp)
        self.lamps = wp.array(lamps, dtype=Lamp, device=self.device)

    def at(self, table, t):
        """A periodic table of motion read at time t."""
        u = (t % DURATION) / self.clock[1]
        i = int(u)
        f = u - i
        return (1 - f) * table[i % len(table)] + f * table[(i + 1) % len(table)]

    def state(self, t):
        mound = self.at(self.mound, t)
        sway = self.at(self.sway, t)
        height = self.at(self.heights, t).reshape(self.r.shape)
        pool = Pool()
        pool.spacing, pool.lean = SPACING, LEAN
        # young spikes are soft mounds, tall ones stand on narrow feet
        pool.blend = BLEND + 0.07 * math.exp(-5 * max(0.0, float(height.max())))
        pool.sway = wp.vec2(*map(float, sway))
        pool.swell = float(SWELL * mound[0])
        pool.level = float(-0.05 * mound[0])
        quiet = 1 - 0.75 * np.clip(mound[0], 0, 1)
        w = 2 * math.pi / DURATION * t
        pool.ring = float(0.0042 * quiet * (math.cos(24 * w) + 0.4 * math.sin(37 * w)))
        pool.hexes = float(0.0016 * quiet * math.cos(31 * w + 1))
        pool.reach = REACH
        pool.back = wp.vec3(*BACK)
        table = np.zeros(self.r.shape, dtype=Spike.numpy_dtype())
        foot = pool.level + pool.swell * np.exp(-0.75 * self.r**2)
        table["foot"] = np.stack([self.x, self.y, foot], -1)
        lean = np.stack([LEAN * self.x + sway[0], LEAN * self.y + sway[1]], -1)
        table["lean"] = lean
        table["height"] = height
        table["weight"] = self.wide
        table["awake"] = smoothstep(height / HIDDEN + 1)
        top = 0.12 + max(0.0, float((foot + height)[self.inside].max()))
        return pool, wp.array(table, dtype=Spike, device=self.device), top

    def render(self, t, seed=0, samples=SAMPLES):
        pool, spikes, top = self.state(t)
        view = camera(self.eye(t), self.aim(t), LENS)
        self.canvas.draw(shade, view, spikes, self.lamps, pool, top, samples)
        return self.canvas.finish(seed, bloom=0.16)


def soundtrack(sound, rng):
    """
    Ambient loop. The chords rise with the spikes, and swell and sink with the magnet's pulses.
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
    Ferrofluid in a dish under a changing vertical field. The liquid's surface is the zero
    set of a distance field: a pool (a gentle mound plus ripples) and 37 cones with
    hyperbolic tips on a hexagonal lattice, joined by an exponential smooth minimum, which
    gives every spike a flared foot and has no creases. Only the cells around a ray's point
    are evaluated.

    The field strength is a closed curve in time. Above a critical value each spike's
    height follows a power of the excess through a damped spring, the outer spikes a
    moment later, so the crown overshoots, settles and lags like heavy liquid; a second
    spring tilts all spikes as the field wanders. Both are solved once to their periodic
    motion and tabulated, so every frame is a function of time alone and the video loops.

    A Warp kernel marches SAMPLES rays per pixel with up to four mirror bounces; the liquid
    has no colour of its own and shows only strip lights, warm on the left and teal on the
    right, mostly at glancing angles. The shape is a sculpted model of the Rosensweig
    instability, not a solution of the magnetic fluid equations.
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
