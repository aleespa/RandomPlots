"""
Nothing Here Moves Sideways

Ten thousand brass pins stand in a square, and waves roll across them from two places at
once. It looks like a golden sea, and the waves really do travel. The pins don't. Each one
only slides up and down where it stands.

Keep your eye on a blue pin as we come down close. A crest arrives, lifts it, and moves on
without it. Real waves work much the same way: in a rope or a pond, the wave carries energy
along while the material mostly stays where it is.

Where the two waves cross, their heights simply add up. Two crests make a taller hill, and a
crest and a trough cancel out. That is wave interference, drawn one pin at a time.

Listen: ambient strings that brighten and darken once for every wave.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#waveinterference #waves #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import warp as wp
from scipy.interpolate import CubicSpline

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import Canvas, Studio, View, camera, primary, soft_step, studio
from common.video import FPS, HEIGHT, WIDTH, frame_count, render_frames

HOOK = "Nothing here\nmoves sideways"
HOOK_Y = 236
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 6.0
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 20  # rays per pixel

# --- The pins: 100 x 100, one unit between every ten ------------------------------
SIDE = 100
PITCH = 0.1
RADIUS = 0.0435
REST = 0.66  # height of a pin in still water
SWELL = 0.30  # height of each source's waves near it
RIPPLES = 3.0  # radians per unit: a wave is 2.1 units long
FADE = 0.15  # waves weaken with distance from their source
WAVES = 5  # periods in the video: one every 3 s
# The two sources sit opposite each other and beat together, so the scene looks the same
# after half a turn. The camera makes that half turn, and the video loops.
SOURCE = (2.3, -1.5)

# --- The camera -------------------------------------------------------------------
# (seconds, distance from the middle, height, target height, lens)
PATH = (
    (0.0, 7.4, 9.6, 0.45, 0.50),
    (2.2, 6.6, 7.4, 0.35, 0.50),
    (4.2, 4.5, 3.5, 0.15, 0.49),
    (6.0, 3.1, 1.80, 0.30, 0.48),
    (7.6, 2.75, 1.62, 0.34, 0.48),
    (9.2, 2.9, 1.75, 0.30, 0.48),
    (11.0, 4.2, 3.4, 0.15, 0.49),
    (12.9, 6.4, 7.2, 0.15, 0.50),
)
# Two pins carry a head of blue enamel, one opposite the other, so the eye can hold on to a
# single pin and see that it only goes up and down. MARK = (99, 99) turns them off.
MARK = (0.95, 0.35)
START = math.radians(-60)  # compass direction of the camera at the start


# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {
    "brass": ("mixolydian", 50, "strings", "choir"),
    "swell": ("major", 48, "pad", "choir"),
}
SOUND = "brass"
CHORDS = (  # (start, length in seconds, scale degrees)
    (12.8, 3.8, (0, 4, 7, 9)),
    (3.0, 3.6, (-3, 2, 4, 7)),
    (6.8, 3.2, (-2, 1, 5, 8)),
    (10.0, 2.8, (-4, 0, 3, 7)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_SHIMMER = ((0.5, 0.3), (4, 0.25), (7.5, 0.9), (11, 0.3))
SOUND_WEIGHT = ((0.5, 0.1), (4, 0.4), (7.8, 1), (11.5, 0.3))


@wp.struct
class Board:
    phase: float
    source: wp.vec2
    mark: wp.vec2
    top: float  # no pin is ever higher


@wp.func
def water(x: float, y: float, b: Board):
    """Height of the pin standing at (x, y): the sum of two round waves."""
    r1 = wp.length(wp.vec2(x, y) - b.source)
    r2 = wp.length(wp.vec2(x, y) + b.source)
    first = wp.sin(RIPPLES * r1 - b.phase) * wp.exp(-FADE * r1)
    second = wp.sin(RIPPLES * r2 - b.phase) * wp.exp(-FADE * r2)
    return REST + SWELL * (first + second)


@wp.func
def strike(o: wp.vec3, d: wp.vec3, far: float, b: Board, skip: wp.vec2):
    """
    First pin a ray meets: walk from cell to cell of the grid and intersect the one pin in
    each exactly. Returns (distance, pin x, pin y, pin height), distance < 0 for none.
    """
    half = 0.5 * float(SIDE) * PITCH
    none = wp.vec4(-1.0, 0.0, 0.0, 0.0)
    # clip to the box that holds the pins
    near = float(0.0)
    end = float(far)
    for axis in range(3):
        low = -half
        high = half
        if axis == 2:
            low = 0.0
            high = b.top
        speed = d[axis]
        if wp.abs(speed) < 1e-7:
            speed = 1e-7
        t1 = (low - o[axis]) / speed
        t2 = (high - o[axis]) / speed
        near = wp.max(near, wp.min(t1, t2))
        end = wp.min(end, wp.max(t1, t2))
    if near >= end:
        return none
    p = o + (near + 1e-5) * d
    i = wp.clamp(wp.int32(wp.floor((p[0] + half) / PITCH)), 0, SIDE - 1)
    j = wp.clamp(wp.int32(wp.floor((p[1] + half) / PITCH)), 0, SIDE - 1)
    dx = wp.where(wp.abs(d[0]) < 1e-7, 1e-7, d[0])
    dy = wp.where(wp.abs(d[1]) < 1e-7, 1e-7, d[1])
    si = wp.where(dx > 0.0, 1, -1)
    sj = wp.where(dy > 0.0, 1, -1)
    ei = wp.where(dx > 0.0, 1, 0)
    ej = wp.where(dy > 0.0, 1, 0)
    flat = dx * dx + dy * dy
    for _ in range(2 * SIDE):
        tx = (float(i + ei) * PITCH - half - o[0]) / dx
        ty = (float(j + ej) * PITCH - half - o[1]) / dy
        leave = wp.min(wp.min(tx, ty), end)
        x = (float(i) + 0.5) * PITCH - half
        y = (float(j) + 0.5) * PITCH - half
        if wp.abs(x - skip[0]) + wp.abs(y - skip[1]) > 0.01:
            # the height matters only if the ray passes within reach of the pin
            cx = o[0] - x
            cy = o[1] - y
            m = cx * dx + cy * dy
            c = cx * cx + cy * cy - RADIUS * RADIUS
            q = m * m - flat * c
            if q > 0.0:
                h = water(x, y, b)
                enter = (-m - wp.sqrt(q)) / flat
                z = o[2] + enter * d[2]
                if enter > 0.0 and enter < far and z < h - RADIUS and z > 0.0:
                    return wp.vec4(enter, x, y, h)
                # the round head
                cz = o[2] - (h - RADIUS)
                m3 = m + cz * d[2]
                c3 = c + cz * cz
                q3 = m3 * m3 - c3
                if q3 > 0.0:
                    enter = -m3 - wp.sqrt(q3)
                    if (
                        enter > 0.0
                        and enter < far
                        and o[2] + enter * d[2] >= h - RADIUS
                    ):
                        return wp.vec4(enter, x, y, h)
        if leave >= end:
            return none
        if tx < ty:
            i += si
        else:
            j += sj
        if i < 0 or j < 0 or i >= SIDE or j >= SIDE:
            return none
    return none


@wp.func
def room(d: wp.vec3, s: Studio):
    """What polished brass reflects: a wide warm lamp, a cool strip behind, a dim room."""
    lift = 0.5 + 0.5 * d[2]
    out = s.ground * (1.0 - lift) + s.sky * lift * lift
    k = wp.dot(d, s.key)
    out += s.key_colour * (
        3.4 * soft_step(k, 0.90, 42.0) + 0.38 * soft_step(k, 0.5, 7.0)
    )
    r = wp.dot(d, s.rim)
    out += s.rim_colour * (
        1.9 * soft_step(r, 0.88, 26.0) + 0.25 * soft_step(r, 0.45, 7.0)
    )
    return out


@wp.func
def brass(height: float):
    """Copper in the troughs, gold on the crests."""
    k = wp.clamp((height - 0.15) / 0.95, 0.0, 1.0)
    return wp.vec3(0.60, 0.27, 0.14) * (1.0 - k) + wp.vec3(1.0, 0.74, 0.40) * k


@wp.func
def buried(z: float, height: float):
    """How much of the sky a spot on a pin still sees, `height - z` below its head."""
    return wp.clamp(wp.exp(-(height - z - 0.03) * 9.0), 0.02, 1.0)


@wp.kernel(module="unique")
def pins_kernel(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    s: Studio,
    b: Board,
    samples: int,
    seed: int,
):
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    total = wp.vec3(0.0, 0.0, 0.0)
    nowhere = wp.vec2(99.0, 99.0)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        o, d = primary(view, float(x) + u, float(y) + v, width, height)
        px = (float(x) + u - 0.5 * width) / (0.5 * height)
        py = (0.5 * height - float(y) - v) / (0.5 * height)
        back = s.back * (0.5 + 1.3 * wp.exp(-2.6 * (px * px * 1.4 + py * py)))
        hit = strike(o, d, s.far, b, nowhere)
        if hit[0] < 0.0:
            total += back
            continue
        t = hit[0]
        p = o + t * d
        h = hit[3]
        here = wp.vec2(hit[1], hit[2])
        head = wp.vec3(hit[1], hit[2], wp.min(p[2], h - RADIUS))
        n = (p - head) / RADIUS
        colour = brass(h)
        mark = wp.abs(here[0] * b.mark[1] - here[1] * b.mark[0]) < 1e-3
        blue = mark and wp.abs(wp.length(here) - wp.length(b.mark)) < 1e-3
        open_ = buried(p[2], h)
        # a lamp of some size: each of the pixel's rays looks at another part of it
        turn = 2.3999632 * float(k)
        size = 0.7548777 * float(k) + 0.21
        size = wp.sqrt(size - wp.floor(size))
        side = wp.normalize(wp.cross(s.key, wp.vec3(0.0, 0.0, 1.0)))
        lamp = wp.normalize(
            s.key
            + 0.075
            * size
            * (wp.cos(turn) * side + wp.sin(turn) * wp.cross(s.key, side))
        )
        facing = wp.max(wp.dot(n, lamp), 0.0)
        lit = float(0.0)
        if facing > 0.0:
            block = strike(p + 0.0005 * n, lamp, 12.0, b, here)
            if block[0] < 0.0:
                lit = 1.0
        lift = 0.5 + 0.5 * n[2]
        light = s.key_colour * 2.5 * facing * lit * (0.25 + 0.75 * open_)
        light += (s.sky * lift + s.ground * (1.0 - lift)) * open_ * 1.3
        light += s.rim_colour * 0.9 * wp.max(wp.dot(n, s.rim), 0.0) * open_
        # the polish: one mirrored ray, blurred a little
        cosine = wp.max(-wp.dot(n, d), 0.0)
        m = d + 2.0 * cosine * n
        across = wp.normalize(wp.cross(m, wp.vec3(0.31, 0.17, 0.93)))
        m = wp.normalize(
            m
            + 0.035
            * size
            * (wp.cos(turn) * across + wp.sin(turn) * wp.cross(m, across))
        )
        glance = wp.pow(1.0 - cosine, 5.0)
        mirror = colour + (wp.vec3(1.0, 1.0, 1.0) - colour) * glance
        seen = strike(p + 0.0005 * n, m, 3.0, b, here)
        if seen[0] < 0.0:
            shine = room(m, s)
            if wp.dot(m, s.key) > 0.75:
                shine = shine * (0.25 + 0.75 * lit)
        else:
            q = p + seen[0] * m
            dark = buried(q[2], seen[3])
            other = wp.vec3(seen[1], seen[2], wp.min(q[2], seen[3] - RADIUS))
            normal = (q - other) / RADIUS
            face = wp.max(wp.dot(normal, s.key), 0.0)
            if face > 0.0:
                block = strike(
                    q + 0.0005 * normal, lamp, 12.0, b, wp.vec2(seen[1], seen[2])
                )
                if block[0] >= 0.0:
                    face = 0.0
            shine = wp.cw_mul(
                brass(seen[3]),
                s.sky * dark + s.key_colour * 1.15 * face * (0.3 + 0.7 * dark),
            )
        c = wp.cw_mul(colour, light) * 0.20
        c += wp.cw_mul(mirror, shine) * (0.15 + 0.85 * open_) * 0.80
        if blue:
            sheen = 0.05 + 0.95 * glance
            c = wp.cw_mul(wp.vec3(0.015, 0.11, 0.62), light) * 0.75 + shine * sheen
        fade = wp.exp(-s.fog * t)
        total += wp.min(c * fade + back * (1.0 - fade), wp.vec3(3.0, 3.0, 3.0))
    image[y, x] = total / float(samples)


class Scene:
    def __init__(self, width=WIDTH, height=HEIGHT):
        self.canvas = Canvas(width, height)
        keys = np.array(PATH + ((DURATION, *PATH[0][1:]),))
        self.path = CubicSpline(keys[:, 0], keys[:, 1:], bc_type="periodic")

    def compass(self, t):
        """Direction of the camera: half a turn in all, a little slower when it is low."""
        turn = 2 * math.pi * t / DURATION
        return START + 0.5 * turn + 0.08 * math.sin(turn)

    def view(self, t):
        away, height, target, lens = self.path(t % DURATION)
        a = self.compass(t)
        eye = (away * math.cos(a), away * math.sin(a), height)
        return camera(eye, (0.0, 0.0, target), lens), a

    def render(self, t, seed=0):
        view, a = self.view(t)
        # the lamps go round with the camera, so the end matches the start
        place = lambda turn, up: (math.cos(a + turn), math.sin(a + turn), up)
        light = studio(
            key=place(-2.25, 0.42),
            rim=place(2.2, 0.40),
            key_colour=(2.15, 1.68, 1.20),
            rim_colour=(0.30, 0.50, 1.15),
            sky=(0.20, 0.205, 0.28),
            ground=(0.10, 0.05, 0.05),
            back=(0.016, 0.012, 0.030),
            fog=0.012,
        )
        board = Board()
        board.phase = 2 * math.pi * WAVES * t / DURATION
        board.source = wp.vec2(*SOURCE)
        pin = lambda v: (math.floor(v / PITCH) + 0.5) * PITCH
        board.mark = wp.vec2(pin(MARK[0]), pin(MARK[1]))
        board.top = REST + 2 * SWELL
        self.canvas.draw(pins_kernel, view, light, board, SAMPLES, seed)
        return self.canvas.finish(seed, bloom=0.10)


def soundtrack(sound, rng):
    """
    Ambient loop. The chords brighten and darken once per wave, and the drone is deepest down among the pins.
    """
    mode, root, bed, air = sound
    return ambient_loop(
        DURATION,
        Scale(root, mode),
        CHORDS,
        rng,
        bright=lambda t: 0.55 - 0.35 * np.cos(2 * np.pi * WAVES * t / DURATION),
        shimmer=envelope(SOUND_SHIMMER, DURATION),
        bed=bed,
        air=air,
        weight=envelope(SOUND_WEIGHT, DURATION),
    )


def generate(settings: ImageProcessingSettings = None):
    """
    Two circular waves, sin(k r - phase) exp(-fade r) from two sources, added to give the
    height of each of 100 x 100 round-headed pins. Every ray walks the grid cell by cell and
    meets each pin exactly (a cylinder under a sphere), so nothing is approximated at any
    distance: one ray to the eye, one to the lamp, one mirrored ray and its own shadow,
    SAMPLES times a pixel, the same way in every pixel, so there is no grain to crawl.

    The waves make WAVES whole periods. The sources are opposite each other and in step, so
    the scene is the same after half a turn: the camera, and the lamps with it, goes half way
    round the board on a closed curve of distance and height, down to skim the pins and up
    again, and the last frame flows into the first.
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
