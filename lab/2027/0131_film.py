"""
A Soap Film Tied in a Knot

Dip a ring of wire in soapy water and you get a flat film. Tie the wire into a trefoil knot
first, and one smooth film can still fill it, with that knot as its only edge.

Mathematicians call this a Seifert surface of the trefoil. There isn't just one. A whole
family of them opens like the pages of a book, with the knot as the spine. Here we turn the
pages back and forth: the film sweeps through the knot while its edge never moves.

To be honest about it: the shape comes from a formula, dressed in the colours of a real soap
film. Real soap would pull itself into a slightly different surface, one that keeps its area
as small as it can.

Listen: slow ambient chords that shimmer as the film swells.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#knottheory #soapfilm #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import torch
import warp as wp
from scipy.interpolate import CubicSpline

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import Canvas, View, camera, primary
from common.video import FPS, HEIGHT, WIDTH, frame_count, render_frames

HOOK = "One film.\nOne knotted edge."
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 7.0
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 8  # rays per pixel where the picture is busy
FEWEST = 4  # and where it is smooth

# --- The film --------------------------------------------------------------------------
# Its angle swings about MIDDLE by SWING degrees, once per loop. At 180 it would pass
# through infinity.
MIDDLE, SWING, START = 0.0, 76.0, -0.62  # START: radians into the swing at frame 0
WIRE = 0.050  # radius of the wire
# A third of a turn leaves the knot looking exactly as it began.
TURN = -2 * math.pi / 3
LIFT = 2.22  # height of the knot's centre over the water, z = 0
THIN, THICK = 190.0, 640.0  # nanometres of soap at the top and at the bottom
CURL = 85.0  # nanometres the swirls add and take away
FLOW = 3  # times the swirls drain away and are renewed per loop

# --- The camera: (seconds, distance, height angle, sideways angle, height aimed at) --------
PATH = (
    (0.0, 9.6, 21.0, 0.0, 1.72),
    (2.5, 9.0, 23.0, 5.0, 1.76),
    (5.0, 7.5, 24.0, 12.0, 1.95),
    (7.2, 6.0, 21.0, 10.0, 2.12),
    (9.4, 6.2, 20.0, -2.0, 2.10),
    (12.0, 8.4, 20.0, -8.0, 1.88),
    (15.0, 9.6, 21.0, 0.0, 1.72),
)
LENS = 0.44

# --- Soft boxes: centre, half width, half height (vectors), colour ---------------------------
LIGHTS = (
    ((-5.0, -4.0, 6.5), (1.5, -1.9, 0.0), (0.9, 0.7, 1.3), (2.9, 2.6, 2.3)),
    ((6.5, -2.0, 4.0), (0.5, 1.6, 0.0), (0.0, 0.0, 2.6), (1.5, 1.9, 2.6)),
    ((-6.0, 4.5, 4.0), (0.9, 1.2, 0.0), (0.0, 0.0, 3.0), (1.3, 1.5, 2.1)),
    ((3.0, 6.5, 6.5), (2.6, -0.8, 0.0), (0.0, -0.8, 1.2), (1.9, 1.8, 1.9)),
)
BACK = (0.007, 0.021, 0.030)


# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {
    "iris": ("lydian", 53, "pad", "choir"),
    "prism": ("major", 50, "strings", "pad"),
}
SOUND = "iris"
CHORDS = (  # (start, length in seconds, scale degrees)
    (13.0, 3.8, (0, 4, 8, 9)),
    (2.8, 3.8, (-3, 2, 4, 8)),
    (6.6, 3.6, (-2, 1, 5, 7)),
    (10.2, 2.8, (-3, 2, 5, 9)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_BRIGHT = ((0.5, 0.4), (4, 0.7), (7.5, 1), (11.5, 0.65))
SOUND_SHIMMER = ((1.5, 0.15), (5, 0.8), (8, 0.5), (11.5, 1), (14, 0.25))
SOUND_WEIGHT = ((1, 0.2), (5, 0.7), (10, 0.3))


@wp.struct
class Lamp:
    centre: wp.vec3
    width: wp.vec3
    height: wp.vec3
    colour: wp.vec3


@wp.struct
class Film:
    page: wp.vec2  # cosine and sine of the film's angle
    turn: wp.vec2  # of the knot's turn about the vertical
    radius: float  # of a ball holding everything
    wire: float
    thin: float
    thick: float
    curl: float
    flow: float
    lift: float
    back: wp.vec3
    clock: float  # 0..1 around the loop


@wp.func
def knot_value(p: wp.vec3):
    """
    z^3 + w^2 on the 3-sphere, seen in ordinary space by stereographic projection. It is
    zero on a trefoil knot, and each value of its angle is a smooth surface spanning it.
    """
    r2 = wp.dot(p, p)
    k = 1.0 / (1.0 + r2)
    a = 2.0 * p[0] * k
    b = 2.0 * p[1] * k
    c = 2.0 * p[2] * k
    e = (1.0 - r2) * k
    re = a * a * a - 3.0 * a * b * b + c * c - e * e
    im = 3.0 * a * a * b - b * b * b + 2.0 * c * e
    return wp.vec2(re, im)


@wp.func
def page(p: wp.vec3, turn: wp.vec2):
    """Re, Im of the knot's function turned so that the film is Im = 0, Re > 0."""
    f = knot_value(p)
    return wp.vec2(f[0] * turn[0] + f[1] * turn[1], f[1] * turn[0] - f[0] * turn[1])


@wp.func
def page_normal(p: wp.vec3, turn: wp.vec2):
    e = 0.004
    return wp.normalize(
        wp.vec3(
            page(p + wp.vec3(e, 0.0, 0.0), turn)[1]
            - page(p - wp.vec3(e, 0.0, 0.0), turn)[1],
            page(p + wp.vec3(0.0, e, 0.0), turn)[1]
            - page(p - wp.vec3(0.0, e, 0.0), turn)[1],
            page(p + wp.vec3(0.0, 0.0, e), turn)[1]
            - page(p - wp.vec3(0.0, 0.0, e), turn)[1],
        )
    )


@wp.func
def knot_point(u: float):
    """The knot itself: |z| and |w| are fixed by |z|^3 = |w|^2, |z|^2 + |w|^2 = 1."""
    k = 1.0 / (1.0 + 0.6558656 * wp.cos(3.0 * u))
    return wp.vec3(
        0.7548777 * wp.cos(2.0 * u) * k,
        0.7548777 * wp.sin(2.0 * u) * k,
        -0.6558656 * wp.sin(3.0 * u) * k,
    )


@wp.func
def nearest_on_knot(p: wp.vec3):
    """
    The closest point of the knot. On it the phases of z and w are 2u and 3u + pi/2, so
    their difference gives u; two Newton steps finish the job.
    """
    r2 = wp.dot(p, p)
    u = wp.atan2(1.0 - r2, 2.0 * p[2]) - 1.5707963 - wp.atan2(p[1], p[0])
    h = 0.02
    for _ in range(3):
        a = knot_point(u - h)
        b = knot_point(u)
        c = knot_point(u + h)
        v = (c - a) / (2.0 * h)
        w = (a + c - 2.0 * b) / (h * h)
        bend = wp.dot(v, v) + wp.dot(b - p, w)
        bend = wp.max(bend, 0.3 * wp.dot(v, v))
        u -= wp.clamp(wp.dot(b - p, v) / bend, -0.3, 0.3)
    return knot_point(u)


@wp.func
def lamps_seen(o: wp.vec3, d: wp.vec3, lamps: wp.array(dtype=Lamp), s: Film):
    """What a mirror sees: a dark room with soft boxes."""
    lift = 0.5 + 0.5 * d[2]
    out = s.back * (0.5 + 2.2 * lift * lift)
    for i in range(lamps.shape[0]):
        one = lamps[i]
        n = wp.cross(one.width, one.height)
        down = wp.dot(d, n)
        if wp.abs(down) < 1e-6:
            continue
        t = wp.dot(one.centre - o, n) / down
        if t <= 0.0:
            continue
        q = o + t * d - one.centre
        a = wp.abs(wp.dot(q, one.width)) / wp.dot(one.width, one.width)
        b = wp.abs(wp.dot(q, one.height)) / wp.dot(one.height, one.height)
        out += one.colour * (
            (1.0 - wp.smoothstep(0.55, 1.15, a)) * (1.0 - wp.smoothstep(0.55, 1.15, b))
        )
    return out


@wp.func
def swirl(p: wp.vec3, state: wp.uint32):
    """Smooth noise with the knot's threefold symmetry, so a third of a turn hides itself."""
    c = -0.5
    s = 0.8660254
    total = wp.noise(state, p)
    total += wp.noise(state, wp.vec3(c * p[0] - s * p[1], s * p[0] + c * p[1], p[2]))
    total += wp.noise(state, wp.vec3(c * p[0] + s * p[1], c * p[1] - s * p[0], p[2]))
    return total


@wp.func
def thickness(p: wp.vec3, s: Film):
    """
    Nanometres of soap at p: thin at the top, thick below, with swirls that sink. Two
    copies of the swirls take turns, each renewed while the other one shows.
    """
    state = wp.uint32(7)
    depth = wp.clamp(0.5 - 0.27 * p[2], 0.0, 1.0)
    bend = wp.vec3(0.0, 0.0, 0.0)
    total = float(0.0)
    weight = float(0.0)
    for i in range(2):
        u = s.clock * s.flow + 0.5 * float(i)
        u = u - wp.floor(u)
        w = wp.sin(3.1415927 * u)
        w = w * w
        q = wp.vec3(0.70 * p[0], 0.70 * p[1], 1.5 * p[2] + 1.3 * u + 3.7 * float(i))
        q = q + 0.35 * wp.vec3(wp.sin(1.7 * q[2]), wp.cos(1.9 * q[2]), 0.0) * (u - 0.5)
        total += w * swirl(q, state)
        weight += w * w
    return s.thin + (s.thick - s.thin) * depth + s.curl * total / wp.sqrt(weight)


@wp.func
def film_colour(path: float, table: wp.array(dtype=wp.vec3)):
    """Interference colour for an optical path of `path` nanometres, from the table."""
    u = wp.clamp(path * 0.5, 0.0, float(table.shape[0]) - 2.0)
    i = int(u)
    f = u - float(i)
    return table[i] * (1.0 - f) + table[i + 1] * f


@wp.func
def film_ray(
    o: wp.vec3,
    d: wp.vec3,
    s: Film,
    lamps: wp.array(dtype=Lamp),
    table: wp.array(dtype=wp.vec3),
    grain: float,
):
    """Light along a ray through the film and its wire, and what share of it gets past."""
    # turn the ray into the knot's own frame; lights and film thickness stay in the room
    c = s.turn[0]
    k = s.turn[1]
    o = o - wp.vec3(0.0, 0.0, s.lift)
    oo = wp.vec3(c * o[0] + k * o[1], c * o[1] - k * o[0], o[2])
    dd = wp.vec3(c * d[0] + k * d[1], c * d[1] - k * d[0], d[2])
    out = wp.vec3(0.0, 0.0, 0.0)
    through = float(1.0)
    b = wp.dot(oo, dd)
    q = b * b - wp.dot(oo, oo) + s.radius * s.radius
    if q <= 0.0:
        return wp.vec4(0.0, 0.0, 0.0, 1.0)
    t = wp.max(-b - wp.sqrt(q), 0.0)
    end = -b + wp.sqrt(q)
    before = page(oo + t * dd, s.page)
    for _ in range(300):
        p = oo + t * dd
        # roughly how far the knot is; worked out properly only when it is close
        gap = wp.length(before) * (1.0 + wp.dot(p, p)) * 0.23
        near = p
        if gap < 0.35:
            near = nearest_on_knot(p)
            gap = wp.length(p - near) - s.wire
        if gap < grain * t:
            for _ in range(3):  # settle exactly on the wire, so highlights stay smooth
                t += gap
                p = oo + t * dd
                near = nearest_on_knot(p)
                gap = wp.length(p - near) - s.wire
            n = wp.normalize(p - near)
            world = wp.vec3(c * n[0] - k * n[1], k * n[0] + c * n[1], n[2])
            r = d - 2.0 * wp.dot(d, world) * world
            glance = wp.pow(1.0 - wp.abs(wp.dot(d, world)), 5.0)
            tone = (
                wp.vec3(1.0, 0.70, 0.38) * (1.0 - glance)
                + wp.vec3(1.0, 1.0, 1.0) * glance
            )
            metal = wp.cw_mul(tone, lamps_seen(o + t * d, r, lamps, s))
            lift = 0.5 + 0.5 * world[2]
            out += through * (
                metal + wp.vec3(0.24, 0.125, 0.045) * (0.18 + lift * lift * lift)
            )
            through = 0.0
            break
        step = wp.clamp(0.8 * gap, 0.008, 0.07)
        now = page(oo + (t + step) * dd, s.page)
        if before[1] * now[1] < 0.0 and before[0] + now[0] > 0.0:
            lo = float(t)
            hi = float(t + step)
            flo = float(before[1])
            fhi = float(now[1])
            u = float(0.0)
            for _ in range(3):
                u = lo + (hi - lo) * flo / (flo - fhi)
                fu = page(oo + u * dd, s.page)[1]
                if fu * flo > 0.0:
                    lo = u
                    flo = fu
                else:
                    hi = u
                    fhi = fu
            h = oo + u * dd
            inside = wp.length(h - nearest_on_knot(h)) < s.wire
            n = page_normal(h, s.page)
            world = wp.vec3(c * n[0] - k * n[1], k * n[0] + c * n[1], n[2])
            place = o + u * d
            if wp.dot(world, d) > 0.0:
                world = -world
            look = -wp.dot(world, d)
            glance = wp.pow(1.0 - look, 3.0)
            # the path through the film: 2 n h cos(angle inside), n = 1.33
            bent = wp.sqrt(1.0 - (1.0 - look * look) / 1.7689)
            colour = film_colour(2.66 * thickness(place, s) * bent, table)
            r = d + 2.0 * look * world
            cover = 0.22 + 0.62 * glance
            if inside:  # the film ends at the wire's surface
                cover = 0.0
            light = lamps_seen(place, r, lamps, s) * 1.6 + wp.vec3(0.58, 0.47, 0.64)
            out += through * cover * wp.cw_mul(colour, light)
            through = through * (1.0 - 0.80 * cover)
            if through < 0.03:
                break
        before = now
        t += step
        if t > end:
            break
    return wp.vec4(out[0], out[1], out[2], through)


@wp.kernel(module="unique")
def shade(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    s: Film,
    lamps: wp.array(dtype=Lamp),
    table: wp.array(dtype=wp.vec3),
    samples: int,
):
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    grain = 0.5 * view.lens / (0.5 * height)
    total = wp.vec3(0.0, 0.0, 0.0)
    lowest = float(1e9)
    highest = float(0.0)
    count = float(0.0)
    for k in range(samples):
        if k == FEWEST and highest - lowest < 0.015 + 0.05 * highest:
            break  # a smooth part of the picture: no need for more
        u = 0.7548777 * float(k) + 0.5
        u = u - wp.floor(u)
        v = 0.5698403 * float(k) + 0.5
        v = v - wp.floor(v)
        o, d = primary(view, float(x) + u, float(y) + v, width, height)
        px = (float(x) + u - 0.5 * width) / (0.5 * height)
        py = (0.5 * height - float(y) - v) / (0.5 * height)
        room = s.back * (
            0.35 + 1.3 * wp.exp(-2.6 * (px * px * 1.4 + (py - 0.1) * (py - 0.1)))
        )
        seen = film_ray(o, d, s, lamps, table, grain)
        behind = room
        if d[2] < -1e-3 and seen[3] > 0.02:
            # still, dark water: a clean mirror image, barely moving
            far = -o[2] / d[2]
            p = o + far * d
            w = 6.2831853 * s.clock
            tilt = 0.0045
            n = wp.normalize(
                wp.vec3(
                    tilt * wp.sin(2.1 * p[0] + 1.1 * p[1] + 3.0 * w),
                    tilt
                    * 1.6
                    * wp.sin(5.2 * p[1] + 0.8 * wp.sin(0.9 * p[0] + w) - 5.0 * w),
                    1.0,
                )
            )
            r = d - 2.0 * wp.dot(d, n) * n
            twin = film_ray(p, r, s, lamps, table, 2.0 * grain)
            shine = 0.30 * wp.exp(-0.012 * far * far * 0.2)
            behind = room * (1.0 - 0.4 * (1.0 - twin[3])) + shine * wp.vec3(
                twin[0], twin[1], twin[2]
            )
        out = wp.vec3(seen[0], seen[1], seen[2]) + seen[3] * behind
        out = wp.min(out, wp.vec3(3.0, 3.0, 3.0))
        total += out
        count += 1.0
        bright = wp.min(wp.max(out[0], wp.max(out[1], out[2])), 1.2)
        lowest = wp.min(lowest, bright)
        highest = wp.max(highest, bright)
    image[y, x] = total / count


def soap_colours(longest=3000, step=2):
    """
    Linear RGB reflected by a thin film for optical paths 0, step, ... nanometres: two-beam
    interference summed over the spectrum with the CIE 1931 colour matching functions
    (Wyman, Sloan & Shirley's fit), scaled so that white light stays white.
    """
    path = np.arange(0, longest, step)[:, None]
    nm = np.arange(390.0, 721.0, 5.0)[None]

    def bump(centre, left, right):
        return np.exp(-0.5 * ((nm - centre) * np.where(nm < centre, left, right)) ** 2)

    xyz = np.stack(
        [
            0.362 * bump(442.0, 0.0624, 0.0374)
            + 1.056 * bump(599.8, 0.0264, 0.0323)
            - 0.065 * bump(501.1, 0.0490, 0.0382),
            0.821 * bump(568.8, 0.0213, 0.0247) + 0.286 * bump(530.9, 0.0613, 0.0322),
            1.217 * bump(437.0, 0.0845, 0.0278) + 0.681 * bump(459.0, 0.0385, 0.0725),
        ]
    )[:, 0]
    back = np.sin(math.pi * path / nm) ** 2  # the half-wave flip makes zero path black
    to_rgb = np.array(
        [
            [3.2406, -1.5372, -0.4986],
            [-0.9689, 1.8758, 0.0415],
            [0.0557, -0.2040, 1.0570],
        ]
    )
    rgb = back @ xyz.T @ to_rgb.T
    return np.clip(rgb / (xyz.sum(1) @ to_rgb.T), 0, None).astype(np.float32)


class Scene:
    def __init__(self):
        self.canvas = Canvas(WIDTH, HEIGHT)
        device = self.canvas.device
        self.table = wp.array(soap_colours(), dtype=wp.vec3, device=device)
        lamps = []
        for values in LIGHTS:
            lamp = Lamp()
            lamp.centre, lamp.width, lamp.height, lamp.colour = map(
                lambda v: wp.vec3(*map(float, v)), values
            )
            lamps.append(lamp)
        self.lamps = wp.array(lamps, dtype=Lamp, device=device)
        rows = np.array(PATH)
        self.path = CubicSpline(rows[:, 0], rows[:, 1:], bc_type="periodic")

    def angle(self, t):
        """The film's angle in degrees."""
        return MIDDLE + SWING * math.sin(2 * math.pi * t / DURATION + START)

    def film(self, t):
        s = Film()
        a = math.radians(self.angle(t))
        s.page = wp.vec2(math.cos(a), math.sin(a))
        a = TURN * t / DURATION
        s.turn = wp.vec2(math.cos(a), math.sin(a))
        s.radius, s.wire, s.lift = 2.9, WIRE, LIFT
        s.thin, s.thick, s.curl, s.flow = THIN, THICK, CURL, float(FLOW)
        s.back = wp.vec3(*BACK)
        s.clock = t / DURATION % 1.0
        return s

    def view(self, t):
        distance, height, side, aim = self.path(t)
        h, a = math.radians(height), math.radians(side - 90)
        eye = distance * np.array(
            [math.cos(h) * math.cos(a), math.cos(h) * math.sin(a), math.sin(h)]
        )
        return camera(eye + [0, 0, aim], (0, 0, aim), LENS)

    def render(self, t, seed=0, samples=SAMPLES):
        self.canvas.draw(
            shade, self.view(t), self.film(t), self.lamps, self.table, samples
        )
        return self.canvas.finish(seed, bloom=0.16)


def soundtrack(sound, rng):
    """
    Ambient loop. The chords open as the camera nears the film; the shimmer swells when it bulges furthest, down and up.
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
    The pages of the trefoil's Milnor fibration. On the 3-sphere |z|^2 + |w|^2 = 1, the
    function f = z^3 + w^2 vanishes on a trefoil knot and each level of its angle,
    arg f = theta, is a smooth once-punctured torus with the knot as its boundary.
    Stereographic projection brings them into ordinary space; the page theta = 180 degrees
    passes through infinity, so theta swings between -76 and 76 degrees.

    A Warp kernel marches SAMPLES rays per pixel, finds every crossing of
    Im(f e^(-i theta)) = 0 with Re > 0 and composites them front to back, until it meets the
    wire: a tube around the knot's exact curve, whose nearest point comes from the phases
    of z and w and a few Newton steps. Film colours are two-beam interference for a
    thickness that grows downwards and carries sinking swirls, integrated over the spectrum
    with the CIE matching functions. The water is a mirror at z = 0, ruffled very slightly.

    The knot makes a third of a turn, which maps it to itself, and the swirls share that
    symmetry; the film's angle, the camera and the water are periodic, so the video loops.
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
