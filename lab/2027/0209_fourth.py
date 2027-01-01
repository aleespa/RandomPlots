"""
This Glass Turns in the Fourth Dimension

Nothing here melts, bends or flows. This is one rigid fractal, and all it does is turn. But it
turns in four dimensions, and our eyes only get three.

Think of a hospital scanner: it shows one flat slice of a solid body, and the slice changes as
the body turns. Here the body has four dimensions, so its slice is a solid object, and that
slice is the glass you see. Turn the body half way round and every shape has come back.

The body is a Julia set, the kind of fractal you get by repeating one small formula, built with
quaternions, which are numbers with four parts. The glass and its colours are our choice. The
shapes are computed from the 4D rotation.

Listen: a choir that opens as we move in close to the light inside the glass.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#fourthdimension #juliaset #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import warp as wp
from scipy.interpolate import CubicSpline

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import Canvas, View, camera, primary, soft_step, unit
from common.video import FPS, frame_count, render_frames

HOOK = "This glass isn't melting.\nIt's turning."
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 11.6
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 8  # rays per pixel

# --- The solid ----------------------------------------------------------------------
# The quaternion Julia set of q^2 + c. Turning the three imaginary axes together changes
# nothing, so c can lie in the plane of the first two of the four axes.
C = (-0.24, 0.76)
ROUNDS = 10  # of the iteration; more would only add detail finer than a pixel

DIM = wp.constant(
    wp.vec3(3.4, 2.1, 1.7)
)  # how fast the glass swallows red, green, blue

FILM = wp.constant(  # gold, teal, blue, violet, sky blue
    wp.types.matrix(shape=(5, 3), dtype=wp.float32)(
        *(1.00, 0.56, 0.13, 0.04, 0.66, 0.72, 0.06, 0.26, 0.95),
        *(0.44, 0.17, 1.00, 0.05, 0.50, 0.90),
    )
)

# --- The turn in 4D -----------------------------------------------------------------
# A rigid rotation in two planes at once: axes 1 and 2 one way, axes 0 and 3 the other.
# The set is the same seen from -q as from q, so half a turn brings every shape back.
HALF_TURNS = 1
LEAN = math.radians(50)  # direction across the slice: cos on axis 1, sin on axis 0
OFFSET = math.radians(60)  # head start of the second plane over the first
START = 0.0  # where the first plane starts, in half turns

# (seconds, azimuth in degrees, height, distance, lens, aim)
CAMERA = (
    (0.0, -70, 1.25, 4.70, 0.46, (0.0, 0.0, 0.0)),
    (2.5, -66, 1.05, 4.60, 0.46, (0.0, 0.0, 0.0)),
    (5.0, -56, 0.95, 4.00, 0.46, (0.0, 0.0, 0.0)),
    (7.6, -44, 1.15, 2.90, 0.46, (0.0, 0.0, 0.05)),
    (9.4, -40, 1.45, 2.75, 0.46, (0.0, 0.0, 0.06)),
    (11.6, -50, 1.70, 3.90, 0.46, (0.0, 0.0, 0.0)),
    (13.4, -63, 1.50, 4.65, 0.46, (0.0, 0.0, 0.0)),
)

# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {"glass": ("lydian", 52, "choir", "choir")}
SOUND = "glass"
CHORDS = (  # (start, length in seconds, scale degrees)
    (13.2, 4.2, (0, 4, 7, 8)),
    (2.8, 4.0, (-3, 1, 4, 9)),
    (6.4, 4.4, (-2, 3, 4, 8)),
    (10.2, 3.6, (-4, 2, 5, 7)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_BRIGHT = ((0.5, 0.35), (4.4, 0.7), (8.6, 1), (12.4, 0.4))
SOUND_SHIMMER = ((1, 0.15), (4.2, 0.6), (8.8, 1), (12.6, 0.2))
SOUND_WEIGHT = ((2, 0.3), (6, 0.5), (8.8, 1), (12.5, 0.3))


@wp.struct
class Slice:
    """The three directions of 4D that the picture's x, y and z stand for."""

    x: wp.vec4
    y: wp.vec4
    z: wp.vec4
    c0: float
    c1: float


@wp.func
def solid(p: wp.vec3, s: Slice, skin: float):
    """
    (distance to the glass, and two smooth quantities that colour it inside: how near the
    first steps of this point's orbit come to 0, and to the plane of axes 2 and 3).
    """
    q = s.x * p[0] + s.y * p[1] + s.z * p[2]
    r2 = wp.dot(q, q)
    slope = float(1.0)
    near = wp.exp(-11.0 * r2)
    flat = float(0.0)
    share = float(1.0)
    for _ in range(ROUNDS):
        slope = 4.0 * r2 * slope
        q = wp.vec4(
            q[0] * q[0] - q[1] * q[1] - q[2] * q[2] - q[3] * q[3] + s.c0,
            2.0 * q[0] * q[1] + s.c1,
            2.0 * q[0] * q[2],
            2.0 * q[0] * q[3],
        )
        r2 = wp.dot(q, q)
        if r2 > 16.0:
            break
        near += share * wp.exp(-16.0 * r2)
        flat += share * wp.exp(-14.0 * (q[0] * q[0] + q[1] * q[1]))
        share = share * 0.55
    far = 0.25 * wp.sqrt(r2 / slope) * wp.log(wp.max(r2, 1.0001))
    return wp.vec3(wp.max(far, 0.0) - skin, near, flat)


@wp.func
def strip(d: wp.vec3, middle: wp.vec3, along: wp.vec3, long: float, wide: float):
    """A soft-edged rectangular lamp far away in direction `middle`."""
    f = wp.dot(d, middle)
    if f <= 0.0:
        return 0.0
    across = wp.cross(middle, along)
    u = wp.abs(wp.dot(d, along)) / f
    v = wp.abs(wp.dot(d, across)) / f
    return soft_step(-u, -long, 30.0) * soft_step(-v, -wide, 60.0)


@wp.func
def lamps(d: wp.vec3):
    """The dark studio the glass mirrors: one big soft light and three tall strips."""
    out = wp.vec3(0.010, 0.022, 0.040) * (1.0 + d[2])
    up = wp.vec3(0.0, 0.0, 1.0)
    a = wp.normalize(wp.vec3(-0.75, -0.55, 0.60))
    out += (
        wp.vec3(1.0, 0.95, 0.90)
        * 3.4
        * strip(d, a, wp.normalize(up - a * a[2]), 0.75, 0.16)
    )
    b = wp.normalize(wp.vec3(0.95, -0.25, 0.15))
    out += (
        wp.vec3(0.20, 0.85, 1.0)
        * 2.6
        * strip(d, b, wp.normalize(up - b * b[2]), 1.1, 0.10)
    )
    c = wp.normalize(wp.vec3(0.15, 0.55, 0.85))
    out += (
        wp.vec3(0.62, 0.45, 1.0)
        * 2.4
        * strip(d, c, wp.vec3(1.0, 0.0, 0.0) - c * c[0], 0.9, 0.20)
    )
    e = wp.normalize(wp.vec3(0.35, -0.70, -0.62))
    out += (
        wp.vec3(1.0, 0.66, 0.26)
        * 1.5
        * strip(d, e, wp.normalize(up - e * e[2]), 0.3, 0.35)
    )
    return out


@wp.func
def film(x: float):
    """Interference colours kept to gold, teal, blue and violet; x = 1 is x = 0 again."""
    u = 5.0 * (x - wp.floor(x))
    i = wp.int32(u)
    a = u - float(i)
    a = a * a * (3.0 - 2.0 * a)
    stops = FILM
    k = (i + 1) % 5
    first = wp.vec3(stops[i, 0], stops[i, 1], stops[i, 2])
    second = wp.vec3(stops[k, 0], stops[k, 1], stops[k, 2])
    return first * (1.0 - a) + second * a


@wp.func
def inner_light(core: float, vein: float):
    """The glow of the glass itself, per unit of length."""
    out = wp.vec3(0.00, 0.40, 0.62) * 1.5 * vein * vein
    out += wp.vec3(1.0, 0.33, 0.02) * 4.6 * core * core * core
    return out + wp.vec3(0.07, 0.02, 0.26)


@wp.func
def normal_at(p: wp.vec3, s: Slice, e: float):
    a = wp.vec3(1.0, -1.0, -1.0)
    b = wp.vec3(-1.0, -1.0, 1.0)
    c = wp.vec3(-1.0, 1.0, -1.0)
    d = wp.vec3(1.0, 1.0, 1.0)
    return wp.normalize(
        a * solid(p + e * a, s, 0.0)[0]
        + b * solid(p + e * b, s, 0.0)[0]
        + c * solid(p + e * c, s, 0.0)[0]
        + d * solid(p + e * d, s, 0.0)[0]
        + wp.vec3(1e-9, 0.0, 0.0)
    )


@wp.func
def room(x: float, y: float, width: float, height: float):
    px = (x - 0.5 * width) / (0.5 * height)
    py = (0.54 * height - y) / (0.5 * height)
    glow = wp.exp(-3.0 * (px * px * 1.3 + py * py))
    return wp.vec3(0.0035, 0.0055, 0.015) + wp.vec3(0.010, 0.015, 0.042) * glow


@wp.kernel(module="unique")
def shade(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    s: Slice,
    samples: int,
    seed: int,
):
    """
    Dark glass lit from within. Each ray mirrors the lamps where it meets the surface, bends
    into the glass, gathers the light that glows inside it while the glass dims what lies
    behind, and goes on through the gaps to the layers further back.
    """
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    pixel = view.lens / (0.5 * height)
    total = wp.vec3(0.0, 0.0, 0.0)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        o, d = primary(view, float(x) + u, float(y) + v, width, height)
        behind = room(float(x) + u, float(y) + v, width, height)
        out = wp.vec3(0.0, 0.0, 0.0)
        through = wp.vec3(1.0, 1.0, 1.0)
        # only the ball of radius 1.5 holds glass
        b = wp.dot(o, d)
        disc = b * b - wp.dot(o, o) + 2.25
        if disc > 0.0:
            t = wp.max(-b - wp.sqrt(disc), 0.0)
            end = -b + wp.sqrt(disc)
            p = o + t * d
            left = end - t
            travelled = t
            for layer in range(5):
                skin = 0.0025 + 0.9 * pixel * travelled
                # through the air to the next surface
                hit = int(0)
                last = float(-1.0)
                for _ in range(160):
                    h = solid(p, s, skin)[0]
                    if h < 0.25 * pixel * travelled and (h < last or layer == 0):
                        hit = 1
                        break
                    last = h
                    step = wp.max(h * 0.85, 0.0006)
                    p = p + step * d
                    left -= step
                    travelled += step
                    if left < 0.0:
                        break
                if hit == 0:
                    break
                e = wp.max(0.0012, 0.9 * pixel * travelled) * (1.0 + 1.5 * float(layer))
                n = normal_at(p, s, e)
                look = wp.clamp(-wp.dot(n, d), 0.02, 1.0)
                here = solid(p, s, 0.0)
                open_ = float(1.0)
                reach = float(0.03)
                for _ in range(4):
                    gap = solid(p + reach * n, s, 0.0)[0]
                    open_ -= 0.20 * wp.max(reach - gap, 0.0) / reach
                    reach = reach * 2.2
                open_ = wp.clamp(open_, 0.05, 1.0)
                glance = wp.pow(1.0 - look, 4.0)
                tint = film(0.95 * look + 0.55 * here[2] + 0.10 * p[2])
                mirror = d + 2.0 * look * n
                shine = lamps(mirror) * (0.15 + 0.85 * open_)
                fresnel = 0.07 + 0.93 * glance
                out += wp.cw_mul(
                    through,
                    wp.cw_mul(
                        shine,
                        tint * (0.30 + 0.9 * fresnel) + wp.vec3(1.0, 1.0, 1.0) * 0.16,
                    ),
                )
                rim = (1.0 - look) * (1.0 - look)
                out += wp.cw_mul(through, tint) * (0.05 + 0.50 * rim) * open_
                through = through * (1.0 - 0.75 * fresnel)
                # into the glass
                if layer == 0:
                    ratio = 1.0 / 1.32
                    root = 1.0 - ratio * ratio * (1.0 - look * look)
                    d = wp.normalize(ratio * d + (ratio * look - wp.sqrt(root)) * n)
                    left = -wp.dot(p, d) + wp.sqrt(
                        wp.max(wp.dot(p, d) * wp.dot(p, d) - wp.dot(p, p) + 2.25, 0.0)
                    )
                step = 0.015
                p = p + (2.0 * skin + u * step) * d  # spread, so thin gaps blur
                light = wp.vec3(0.0, 0.0, 0.0)
                for i in range(130):
                    here = solid(p, s, skin)
                    part = wp.clamp(
                        1.0 - here[0] / step, 0.0, 1.0
                    )  # of this step in glass
                    if here[0] <= 0.0:
                        light = inner_light(here[1], here[2])
                        part = 1.0
                    out += wp.cw_mul(through, light) * (step * part)
                    through = wp.cw_mul(
                        through,
                        wp.vec3(
                            1.0 - DIM[0] * step * part,
                            1.0 - DIM[1] * step * part,
                            1.0 - DIM[2] * step * part,
                        ),
                    )
                    if (
                        here[0] > 0.0 and i > 0
                    ):  # out again: the far side catches light too
                        near = p - step * d
                        q = p
                        for _ in range(4):
                            middle = 0.5 * (near + q)
                            if solid(middle, s, skin)[0] > 0.0:
                                q = middle
                            else:
                                near = middle
                        n = normal_at(q, s, 2.0 * e)
                        look = wp.clamp(wp.dot(n, d), 0.0, 1.0)
                        rim = (1.0 - look) * (1.0 - look)
                        tint = film(0.95 * look + 0.55 * here[2] + 0.3)
                        shine = lamps(d - 2.0 * wp.dot(n, d) * n)
                        out += wp.cw_mul(
                            through, wp.cw_mul(tint, shine * 0.22 + 0.30 * rim * tint)
                        )
                        through = through * (1.0 - 0.45 * rim)
                        break
                    p = p + step * d
                    left -= step
                    travelled += step
                if wp.max(through[0], wp.max(through[1], through[2])) < 0.02:
                    break
                if left < 0.0:
                    break
        out += wp.cw_mul(through, behind)
        total += wp.min(out, wp.vec3(4.0, 4.0, 4.0))
    image[y, x] = total / float(samples)


def turned(angle_a, angle_b):
    """The 4D rotation by angle_a in the plane of axes 1, 2 and angle_b in that of 0, 3."""
    out = np.eye(4)
    for (i, j), a in (((1, 2), angle_a), ((0, 3), angle_b)):
        out[i, i] = out[j, j] = math.cos(a)
        out[j, i], out[i, j] = math.sin(a), -math.sin(a)
    return out


class Scene:
    def __init__(self, width=None, height=None):
        self.canvas = Canvas(width, height) if width else Canvas()
        keys = np.array(
            [
                (t, math.radians(a), z, far, lens, *aim)
                for t, a, z, far, lens, aim in CAMERA
            ]
        )
        keys = np.vstack([keys, [DURATION, *keys[0, 1:]]])
        self.path = CubicSpline(keys[:, 0], keys[:, 1:], bc_type="periodic")
        # the picture's x, y and z before the turn; the fourth direction is across the slice
        c, s = math.cos(LEAN), math.sin(LEAN)
        self.axes = np.array([[c, -s, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

    def slice(self, t):
        a = math.pi * HALF_TURNS * (t / DURATION + START)
        axes = self.axes @ turned(a, OFFSET - a).T
        out = Slice()
        out.x, out.y, out.z = (wp.vec4(*map(float, v)) for v in axes)
        out.c0, out.c1 = C
        return out

    def view(self, t):
        a, z, far, lens, *aim = self.path(t % DURATION)
        return camera((far * math.cos(a), far * math.sin(a), z), aim, lens)

    def render(self, t, seed=0, samples=SAMPLES):
        self.canvas.draw(shade, self.view(t), self.slice(t), samples, seed)
        return self.canvas.finish(seed, bloom=0.16)


def soundtrack(sound, rng):
    """
    Ambient loop. The choir opens and the drone swells as the camera comes close to the core.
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
    The quaternion Julia set of q^2 + c, c = C, cut by a 3D space through its centre, while a
    rotation matrix of 4D turns the set: one plane of axes by +a, the plane at right angles to
    it by -a. Every frame is the cut of the same rigid set. Because (-q)^2 = q^2, the set is
    symmetric through its centre, so the turn a = pi, which sends q to -q, closes the loop.
    LEAN and OFFSET were picked from a map of all the cuts, to stay clear of the directions
    whose cut is a plain ball.

    A Warp kernel marches SAMPLES rays per pixel through the distance estimate of the set,
    thickened by about a pixel so that no ridge is finer than the picture can hold. At the
    surface a ray mirrors four soft lamps, tinted by a thin film (gold, teal, blue, violet),
    then bends into the glass (index 1.32), which swallows light and glows by itself, gold
    near the centre, and goes on through up to five layers.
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
