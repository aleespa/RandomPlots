"""
The Equation That Draws a Heart

Drops of liquid metal drift together, and the shape they settle into is a single equation:

(x² + 9/4·y² + z² − 1)³ = x²z³ + 9/80·y²z³

Every point in space that makes both sides equal lies on the surface of this heart. No
sculpting, just one line of algebra, here poured in liquid metal and given a heartbeat.

Gabriel Taubin found the equation in the early 1990s, as a researcher at IBM, while trying to
build surfaces with unusual sharp points. This heart has two of them: the dip at the top and
the tip at the bottom.

Happy Valentine's Day to everyone who would rather say it with an equation.

Listen: a warm choir that gathers with the drops and swells gently with each heartbeat.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#heartequation #valentinesday #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import warp as wp
from scipy.interpolate import CubicSpline

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import Canvas, View, camera, primary
from common.video import FPS, HEIGHT, WIDTH, frame_count, render_frames, smoothstep

HOOK = "One equation\ndraws this heart"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 5.3
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 12  # rays per pixel where the picture is busy
FEWEST = 4  # and where it is smooth

# --- The liquid; the finished heart is Taubin's at its own size ------------------------------
# A core and twelve drops: (radius, seconds it touches the core, seconds it leaves it again)
DROPS = (
    (0.44, 1.15, 12.75),
    (0.30, 2.55, 11.60),
    (0.22, 1.75, 13.10),
    (0.38, 2.10, 12.20),
    (0.17, 2.95, 11.95),
    (0.27, 1.45, 11.15),
    (0.41, 2.80, 11.35),
    (0.19, 3.35, 12.60),
    (0.33, 3.15, 11.75),
    (0.24, 3.55, 12.95),
    (0.29, 3.80, 11.50),
    (0.16, 2.35, 12.40),
)
FORM = (1.5, 4.7)  # the round core turns into a heart
MELT = (11.0, 13.4)  # and back
FALL, FLEE = 0.85, 1.00  # seconds: how suddenly drops fall in, and how fast they leave
NECK = 0.16  # how far liquids reach for each other
THREAD = 0.62  # extra, for the thread behind a leaving drop
SNAP = 0.34  # seconds after leaving until that thread breaks
BEATS = (5.7, 7.5, 9.3)  # seconds: each is a double pulse
SWELL = 0.050
MODES = 8  # ripples are sums of the natural vibrations of a drop, numbers 2 to 9
WAVES = 16  # at most this many sets of ripples at once

# --- The camera: (seconds, degrees round the heart, distance, height) -------------------------
PATH = (
    (0.0, -104.0, 7.8, 0.9),
    (3.3, -46.0, 7.2, 0.7),
    (5.2, -19.0, 6.5, 0.45),
    (6.7, 14.0, 6.4, 0.35),
    (8.2, 90.0, 6.4, 0.55),
    (9.7, 166.0, 6.4, 0.45),
    (11.2, 198.0, 7.5, 0.65),
    (13.2, 228.0, 8.0, 0.9),
)
LENS = 0.40
AIM = 0.10  # the height it looks at

# --- The studio, seen from the camera: (right, up, towards the camera) --------------------------
# centre, half length, half width, colour, gradient along the length, along the width
WARM, ROSE = np.array([1.0, 0.90, 0.80]), np.array([1.0, 0.36, 0.50])
LIGHTS = (
    ((-3.3, 3.5, 3.6), (2.3, 1.2, 0.8), (-0.9, 1.5, -0.3), 2.9 * WARM, -1.1, 1.3),
    ((0.9, 5.6, -0.6), (2.6, 0.0, 0.3), (0.0, 0.25, 1.0), 1.7 * WARM, 0.8, -0.7),
    ((4.3, 0.9, 1.1), (0.1, 2.9, 0.0), (0.34, 0.0, -0.45), 2.9 * ROSE, 0.7, 0.3),
    ((5.0, 0.4, -2.2), (0.0, 3.4, 0.0), (0.30, 0.0, -0.30), 3.6 * WARM, 0.6, 0.0),
    ((-4.8, -0.2, -1.6), (0.0, 3.0, 0.0), (0.26, 0.0, 0.40), 3.0 * ROSE, 0.5, 0.0),
    ((-2.4, -3.8, 3.0), (2.0, -0.3, 0.3), (0.0, 0.6, 1.1), 0.75 * ROSE, -0.6, -0.8),
    ((2.6, -4.4, 1.4), (1.7, 0.5, 0.0), (0.0, 0.3, 1.2), 0.85 * ROSE, 0.7, 0.8),
)
TINT = (0.90, 0.045, 0.075)  # what the metal does to the light it mirrors
COAT = 0.085  # clear gloss on top, which mirrors white as white
BACK = (0.046, 0.0085, 0.024)

# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {"valentine": ("major", 50, "choir", "pad")}
SOUND = "valentine"
CHORDS = (  # (start, length in seconds, scale degrees)
    (12.8, 4.2, (0, 4, 7, 9)),
    (1.6, 3.6, (-2, 2, 5, 7)),
    (4.9, 3.8, (0, 4, 8, 9)),
    (8.8, 3.8, (-4, 1, 4, 7)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_BRIGHT = ((0.2, 0.3), (2.6, 0.6), (5.0, 1), (9.8, 0.85), (12.6, 0.35))
SOUND_SHIMMER = (
    (0.4, 0.15),
    (3.2, 0.5),
    (5.2, 0.9),
    (8.2, 0.55),
    (10.2, 0.75),
    (13.0, 0.2),
)
SOUND_WEIGHT = (
    (0.5, 0.2),
    (4.4, 0.5),
    (5.9, 1),
    (6.9, 0.45),
    (7.7, 1),
    (8.7, 0.45),
    (9.5, 1),
    (10.9, 0.4),
    (13.0, 0.2),
)


@wp.struct
class Lamp:
    centre: wp.vec3
    length: wp.vec3
    width: wp.vec3
    colour: wp.vec3
    along: float
    across: float


@wp.struct
class Drop:
    at: wp.vec3
    axis: wp.vec3
    size: float
    stretch: float  # along the axis; below 0 flattened
    neck: float


@wp.struct
class Wave:
    axis: wp.vec3
    low: wp.vec4  # vibrations 2 to 5
    high: wp.vec4  # and 6 to 9


@wp.struct
class Liquid:
    form: float  # 0 a ball, 1 the heart
    scale: float  # of the heart
    ball: float  # radius of the ball
    drops: int
    waves: int
    right: wp.vec3
    up: wp.vec3
    back: wp.vec3  # towards the camera
    room: wp.vec3


@wp.func
def heart(p: wp.vec3):
    """
    About the distance to Taubin's heart a^3 = c z^3, written as a = z c^(1/3): the same
    surface, but with a slope that never vanishes on it.
    """
    c = p[0] * p[0] + 0.1125 * p[1] * p[1] + 0.00025
    root = wp.pow(c, 1.0 / 3.0)
    f = p[0] * p[0] + 2.25 * p[1] * p[1] + p[2] * p[2] - 1.0 - p[2] * root
    g = p[2] * root / (1.5 * c)
    slope = wp.vec3(p[0] * (2.0 - g), p[1] * (4.5 - 0.1125 * g), 2.0 * p[2] - root)
    return f / (wp.length(slope) + 0.05)


@wp.func
def melt(a: float, b: float, k: float):
    """The smaller of two distances, blended so smoothly that no reflection shows the joint."""
    h = wp.max(k - wp.abs(a - b), 0.0) / k
    return wp.min(a, b) - h * h * h * k / 6.0


@wp.func
def shaken(n: wp.vec3, waves: wp.array(dtype=Wave), count: int):
    """Height of all ripples in direction n: Legendre polynomials round each wave's axis."""
    total = float(0.0)
    for i in range(count):
        w = waves[i]
        x = wp.dot(n, w.axis)
        before = float(1.0)
        now = float(x)
        for l in range(2, 6):
            new = (float(2 * l - 1) * x * now - float(l - 1) * before) / float(l)
            before = now
            now = new
            total += w.low[l - 2] * now
        for l in range(6, 10):
            new = (float(2 * l - 1) * x * now - float(l - 1) * before) / float(l)
            before = now
            now = new
            total += w.high[l - 6] * now
    return total


@wp.func
def liquid(
    p: wp.vec3, drops: wp.array(dtype=Drop), waves: wp.array(dtype=Wave), s: Liquid
):
    r = wp.length(p) + 1e-6
    d = float(r - s.ball)
    if s.form > 0.0:
        d = d + (heart(p / s.scale) * s.scale - d) * s.form
    if s.waves > 0 and d < 0.6:
        d -= shaken(p / r, waves, s.waves)
    for i in range(s.drops):
        one = drops[i]
        q = p - one.at
        far = wp.length(q) + 1e-6
        x = wp.dot(q, one.axis) / far
        size = one.size * (1.0 + one.stretch * (1.5 * x * x - 0.5))
        d = melt(d, far - size, one.neck)
    return d


@wp.func
def studio_seen(o: wp.vec3, d: wp.vec3, lamps: wp.array(dtype=Lamp), s: Liquid):
    """What the metal mirrors: a dark rose room and soft boxes, each brighter to one side."""
    rise = wp.dot(d, s.up)
    side = wp.dot(d, s.right)
    front = wp.dot(d, s.back)
    # walls glowing towards the horizon, a dark ceiling, a darker floor with a sheen on it
    wall = wp.exp(-5.0 * (rise - 0.10) * (rise - 0.10)) * (
        0.55 + 0.45 * side - 0.25 * front
    )
    sky = wp.max(rise, 0.0) * (0.35 + 0.30 * front)
    above = 1.0 / (1.0 + wp.exp(-(rise + 0.06) * 26.0))
    sheen = wp.exp(-14.0 * (rise + 0.72) * (rise + 0.72)) * (0.5 - 0.4 * side)
    out = s.room * (
        0.05 + (1.15 * wall + 0.55 * sky) * (0.16 + 0.84 * above) + 0.45 * sheen
    )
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
        a = wp.dot(q, one.length) / wp.dot(one.length, one.length)
        b = wp.dot(q, one.width) / wp.dot(one.width, one.width)
        # rounded corners: a superellipse
        a2 = a * a
        b2 = b * b
        out_ = wp.pow(a2 * a2 * a2 + b2 * b2 * b2, 1.0 / 6.0)
        panel = 1.0 - wp.smoothstep(0.93, 1.03, out_)
        tone = wp.exp(
            0.9 * one.along * wp.clamp(a, -1.0, 1.0)
            + 0.9 * one.across * wp.clamp(b, -1.0, 1.0)
        )
        core = 0.50 + 0.50 * wp.exp(-1.2 * (a2 + b2))
        out += one.colour * panel * tone * core * 0.62
        out += one.colour * 0.045 * wp.exp(-0.7 * (a2 + b2))  # its glow in the room
    return out


@wp.func
def backdrop(d: wp.vec3, s: Liquid, back: wp.vec3):
    x = wp.dot(d, s.right)
    y = wp.dot(d, s.up)
    pool = wp.exp(-13.0 * (1.5 * x * x + (y + 0.02) * (y + 0.02)))
    low = wp.exp(-30.0 * (y + 0.42) * (y + 0.42))
    return back * (0.10 + 1.25 * pool + 0.16 * low)


@wp.kernel(module="unique")
def metal_kernel(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    drops: wp.array(dtype=Drop),
    waves: wp.array(dtype=Wave),
    lamps: wp.array(dtype=Lamp),
    s: Liquid,
    tint: wp.vec3,
    coat: float,
    back: wp.vec3,
    reach: float,
    samples: int,
):
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    pixel = view.lens / (0.5 * height)
    white = wp.vec3(1.0, 1.0, 1.0)
    total = wp.vec3(0.0, 0.0, 0.0)
    lowest = float(1e9)
    highest = float(0.0)
    count = float(0.0)
    touched = int(0)
    for k in range(samples):
        if k == FEWEST and highest - lowest < 0.02 + 0.05 * highest:
            break  # a smooth part of the picture: no need for more
        u = 0.7548777 * float(k) + 0.5
        u = u - wp.floor(u)
        v = 0.5698403 * float(k) + 0.5
        v = v - wp.floor(v)
        o, d = primary(view, float(x) + u, float(y) + v, width, height)
        through = white
        out = wp.vec3(0.0, 0.0, 0.0)
        travelled = float(0.0)
        for bounce in range(4):
            # only the sphere that holds all the liquid can be hit
            b = wp.dot(o, d)
            disc = b * b - wp.dot(o, o) + reach * reach
            t = float(0.0)
            end = float(-1.0)
            if disc > 0.0:
                root = wp.sqrt(disc)
                t = wp.max(-b - root, 0.0)
                end = -b + root
            hit = int(0)
            if t < end:
                for _ in range(150 if bounce == 0 else 70):
                    h = liquid(o + t * d, drops, waves, s)
                    if h < 0.0003 + 0.25 * pixel * (travelled + t):
                        hit = 1
                        break
                    t += h * 0.82
                    if t > end:
                        break
            if hit == 0:
                if bounce == 0:
                    out += backdrop(d, s, back)
                else:
                    out += wp.cw_mul(through, studio_seen(o, d, lamps, s))
                break
            touched = 1
            p = o + t * d
            travelled += t
            e = wp.max(0.0008, 0.5 * pixel * travelled)
            n = wp.normalize(
                wp.vec3(1.0, -1.0, -1.0)
                * liquid(p + e * wp.vec3(1.0, -1.0, -1.0), drops, waves, s)
                + wp.vec3(-1.0, -1.0, 1.0)
                * liquid(p + e * wp.vec3(-1.0, -1.0, 1.0), drops, waves, s)
                + wp.vec3(-1.0, 1.0, -1.0)
                * liquid(p + e * wp.vec3(-1.0, 1.0, -1.0), drops, waves, s)
                + wp.vec3(1.0, 1.0, 1.0)
                * liquid(p + e * wp.vec3(1.0, 1.0, 1.0), drops, waves, s)
            )
            look = wp.clamp(-wp.dot(n, d), 0.0, 1.0)
            glance = (1.0 - look) * (1.0 - look)
            glance = glance * glance * (1.0 - look)
            mirror = tint + (wp.vec3(1.0, 0.55, 0.62) - tint) * glance * 0.8
            mirror += white * coat * (1.0 - glance)
            through = wp.cw_mul(through, mirror)
            d = wp.normalize(d + 2.0 * look * n)
            o = p + (3.0 * e) * n
            if bounce == 3 or wp.max(through[0], wp.max(through[1], through[2])) < 0.02:
                out += wp.cw_mul(through, studio_seen(o, d, lamps, s))
                break
        out = wp.min(out, wp.vec3(3.5, 3.5, 3.5))
        total += out
        count += 1.0
        bright = wp.min(wp.max(out[0], wp.max(out[1], out[2])), 1.2)
        lowest = wp.min(lowest, bright)
        highest = wp.max(highest, bright)
    image[y, x] = total / count


def turn_z(v, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def heart_size():
    """Radius of the ball that holds as much as the heart."""
    g = np.linspace(-1.4, 1.4, 141)
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    a = x * x + 2.25 * y * y + z * z - 1
    inside = a < z * np.cbrt(x * x + 0.1125 * y * y)
    return (inside.sum() * (g[1] - g[0]) ** 3 * 0.75 / math.pi) ** (1 / 3)


def pulse(t, peak):
    """A soft push: 0 before t = 0, 1 at `peak`, then dying away."""
    u = max(t, 0.0) / peak
    return u * u * math.exp(2 * (1 - u))


class Scene:
    def __init__(self, width=WIDTH, height=HEIGHT):
        self.canvas = Canvas(width, height)
        self.device = self.canvas.device
        self.full = heart_size()
        sizes = np.array([d[0] for d in DROPS])
        self.core = (self.full**3 - (sizes**3).sum()) ** (1 / 3)
        keys = np.array(PATH + ((DURATION, PATH[0][1] + 360, *PATH[0][2:]),))
        turns = 360 * keys[:, 0] / DURATION  # the steady part, so the rest is periodic
        self.turn = CubicSpline(keys[:, 0], keys[:, 1] - turns, bc_type="periodic")
        self.path = CubicSpline(keys[:, 0], keys[:, 2:], bc_type="periodic")
        # where the drops float while apart: an egg-shaped cloud round the core
        n = len(DROPS)
        self.homes = []
        for i in range(n):
            lift = 1 - 2 * (i + 0.5) / n
            ring = math.sqrt(1 - lift * lift)
            angle = 2.3999632 * i + 1.9
            wide = 1.50 + 0.12 * math.sin(2.1 * i) - 0.45 * DROPS[i][0]
            self.homes.append(
                np.array(
                    [
                        wide * ring * math.cos(angle),
                        wide * ring * math.sin(angle),
                        1.72 * lift - 0.16,
                    ]
                )
            )
        # strengths and frequencies of the vibrations 2 .. 9 that a small impact sets off
        l = np.arange(2, 2 + MODES)
        self.rate = 2 * math.pi * 1.0 * np.sqrt(l * (l - 1) * (l + 2) / 8)
        self.fade = 1.15 + 0.040 * (l - 1) * (2 * l + 1)
        share = (2 * l + 1) * np.exp(-0.5 * (0.20 * l) ** 2) / self.rate
        self.share = share / share.sum()

    def ripples(self, axis, since, height):
        """A wave `since` seconds after something struck the liquid in direction `axis`."""
        level = (
            height * self.share * np.sin(self.rate * since) * np.exp(-self.fade * since)
        )
        level = level * max(1 - since / 3, 0) ** 2 * smoothstep(min(since / 0.16, 1.0))
        wave = Wave()
        wave.axis = wp.vec3(*map(float, axis))
        wave.low, wave.high = wp.vec4(*map(float, level[:4])), wp.vec4(
            *map(float, level[4:])
        )
        return wave

    def surface(self, axis, form, scale, ball):
        """Distance from the centre to the core's surface along `axis`."""
        low, high = 0.0, 2.0
        for _ in range(26):
            r = 0.5 * (low + high)
            x, y, z = r * axis / scale
            c = x * x + 0.1125 * y * y + 0.00025
            root = c ** (1 / 3)
            f = x * x + 2.25 * y * y + z * z - 1 - z * root
            g = z * root / (1.5 * c)
            slope = math.hypot(x * (2 - g), y * (4.5 - 0.1125 * g), 2 * z - root)
            d = (1 - form) * (r - ball) + form * scale * f / (slope + 0.05)
            low, high = (r, high) if d < 0 else (low, r)
        return r

    def state(self, t):
        """All drops, ripples and the core at time t."""
        t = t % DURATION
        w = 2 * math.pi * t / DURATION
        form = float(smoothstep(np.clip((t - FORM[0]) / (FORM[1] - FORM[0]), 0, 1)))
        form *= 1 - float(
            smoothstep(np.clip((t - MELT[0]) / (MELT[1] - MELT[0]), 0, 1))
        )
        inside, held = [], self.core**3
        for size, touch, leave in DROPS:
            if touch <= t <= leave:
                part = min((t - touch) / 0.75, (leave - t) / 0.95, 1.0)
                part = float(smoothstep(part))
            else:
                part = 0.0
            inside.append(part)
            held += part * size**3
        ball = held ** (1 / 3)
        scale = ball / self.full
        for beat in BEATS:
            scale *= 1 + SWELL * (
                pulse(t - beat, 0.15) + 0.62 * pulse(t - beat - 0.33, 0.15)
            )
        drops, waves = [], []
        for i, (size, touch, leave) in enumerate(DROPS):
            home = self.homes[i] + 0.07 * np.array(
                [math.sin(2 * w + i), math.sin(w + 2.1 * i), math.sin(2 * w + 1.3 * i)]
            )
            away = np.linalg.norm(home)
            axis = home / away
            since, until = (t - leave) % DURATION, (touch - t) % DURATION
            left = math.exp(-((since / FLEE) ** 1.4))  # 1 as it leaves, 0 once at home
            near = math.exp(-until / FALL)  # 1 as it arrives
            neck = NECK + 0.35 * size
            stretch = 0.035 * math.sin((4 + i % 4) * w + 1.7 * i)
            hidden = touch < t < leave
            if hidden:
                left = near = 0.0
                axis = turn_z(axis, 0.45 if t < 7.5 else -0.45)
            else:
                axis = turn_z(axis, 0.45 * near - 0.45 * left)
            ground = self.surface(axis, form, ball / self.full, ball)
            if hidden:
                sunk = 1 - math.exp(-min((t - touch) / 0.42, (leave - t) / 0.50))
                place = ground + size * (1 - 2.2 * sunk) - 0.5 * sunk
                now = size * max(1 - inside[i], 0.0) ** (1 / 3)
            else:
                place = ground + size + (away - ground - size) * (1 - near) * (1 - left)
                now = size
            # the thread behind a leaving drop, until it snaps
            pull = float(smoothstep(np.clip((t - leave + 0.7) / 0.8, 0, 1)))
            pull *= 1 - float(smoothstep(np.clip((t - leave - SNAP) / 0.13, 0, 1)))
            neck += THREAD * pull * (0.55 + size)
            stretch += (
                0.16 * (near if not hidden else math.exp(-(t - touch) / 0.12))
                + 0.26 * pull
            )
            loose = (t - leave - SNAP) % DURATION
            if not hidden:  # then it wobbles, small drops faster
                beat = 2 * math.pi * 1.5 * (0.3 / size) ** 1.2
                free = float(smoothstep(min(loose / 0.13, 1.0)))
                free *= math.exp(-1.1 * loose)  # 0 until the thread has snapped
                stretch += 0.26 * free * math.cos(beat * loose)
            if now > 1e-3 and not (hidden and min(t - touch, leave - t) > 1.3):
                drop = Drop()
                drop.at = wp.vec3(*map(float, place * axis))
                drop.axis = wp.vec3(*map(float, axis))
                drop.size, drop.stretch, drop.neck = (
                    float(now),
                    float(stretch),
                    float(neck),
                )
                drops.append(drop)
            struck = t - touch - 0.10
            if 0 < struck < 3.0:
                where = turn_z(home / away, 0.45)
                waves.append(self.ripples(where, struck, -0.55 * size**1.5))
            if 0 < loose < 3.0:
                where = turn_z(home / away, -0.45)
                waves.append(self.ripples(where, loose, -0.30 * size**1.5))
        for beat in BEATS:
            for late, height in ((0.10, 0.030), (0.43, 0.020)):
                if 0 < t - beat - late < 2.4:
                    waves.append(self.ripples((0, 0, -1), t - beat - late, height))
        # the ball is never quite still
        idle = Wave()
        idle.axis = wp.vec3(0.48, 0.36, 0.80)
        calm = (1 - form) ** 2
        idle.low = wp.vec4(
            0.030 * calm * math.sin(10 * w),
            0.022 * calm * math.sin(17 * w + 1),
            0.0,
            0.0,
        )
        waves.append(idle)
        loud = lambda wave: sum(abs(v) for v in (*wave.low, *wave.high))
        waves = sorted((a for a in waves if loud(a) > 1.5e-4), key=loud)[-WAVES:]
        s = Liquid()
        s.form, s.scale, s.ball = form, scale, ball
        s.drops, s.waves = len(drops), len(waves)
        reach = (
            max([1.42 * scale] + [1.3 * d.size + wp.length(d.at) for d in drops]) + 0.12
        )
        return s, drops or [Drop()], waves, reach

    def render(self, t, seed=0, samples=SAMPLES):
        t = t % DURATION
        s, drops, waves, reach = self.state(t)
        turn = math.radians(float(self.turn(t)) + 360 * t / DURATION - 90)
        away, high = self.path(t)
        eye = (away * math.cos(turn), away * math.sin(turn), high)
        view = camera(eye, (0, 0, AIM), LENS)
        # the lights travel with the camera, swaying a little so that highlights slide
        sway = 0.16 * math.sin(4 * math.pi * t / DURATION + 0.4)
        right, up = np.array(view.right), np.array([0.0, 0.0, 1.0])
        back = np.cross(right, up)
        right, back = (
            math.cos(sway) * right + math.sin(sway) * back,
            math.cos(sway) * back - math.sin(sway) * right,
        )
        s.right, s.up, s.back = view.right, view.up, -view.forward
        s.room = wp.vec3(0.34, 0.15, 0.19)
        frame = np.stack([right, up, back])
        lamps = []
        for centre, length, width, colour, along, across in LIGHTS:
            lamp = Lamp()
            lamp.centre = wp.vec3(*map(float, np.array(centre) @ frame))
            lamp.length = wp.vec3(*map(float, np.array(length) @ frame))
            lamp.width = wp.vec3(*map(float, np.array(width) @ frame))
            lamp.colour = wp.vec3(*map(float, colour))
            lamp.along, lamp.across = along, across
            lamps.append(lamp)
        put = lambda items, kind: wp.array(items, dtype=kind, device=self.device)
        self.canvas.draw(
            metal_kernel,
            view,
            put(drops, Drop),
            put(waves, Wave),
            put(lamps, Lamp),
            s,
            wp.vec3(*TINT),
            COAT,
            wp.vec3(*BACK),
            float(reach),
            samples,
        )
        return self.canvas.finish(seed, bloom=0.14)


def soundtrack(sound, rng):
    """
    Ambient loop. The choir opens as the drops gather, and the drone swells with each heartbeat.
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
    Liquid metal as the zero set of a distance field. The core is a blend from a ball to
    Taubin's heart; twelve drops join it through a smooth minimum with two continuous
    derivatives, so the mirror never shows a joint. The volume of core and drops together is
    constant: what a drop loses, the core gains.

    Everything is a function of time alone. Each drop floats, falls in ever faster, sinks and
    is gone well before the heart is finished; later it bulges out again, draws a thread that
    snaps, and wobbles. Impacts set off ripples built from the natural vibrations of a liquid
    drop (Legendre polynomials 2 to 9, Rayleigh's frequencies, the short ones dying first).
    The heartbeat is a double pulse of SWELL with a faint ripple running up from the tip.

    A Warp kernel marches FEWEST to SAMPLES rays per pixel with up to four mirror bounces. The
    metal shows only soft boxes, each with a gradient, which travel with the camera as it
    makes one full turn per loop, slowly past the front and back of the heart.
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
