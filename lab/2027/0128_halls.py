"""
You Can Fly Inside This Equation

These stone islands were never built or modelled. They are a fractal: one short equation,
applied to every point in space. Fold space into a small box, turn the box inside out through
a sphere, and repeat eight times. Wherever the last step lands on zero, there is stone.

Folding makes everything repeat for ever. Turning space inside out squeezes endless copies
into ever smaller gaps, so the columns are stacks of spheres, with smaller spheres packed
between them.

We cut out a few floating islands so you can see the fractal from outside. Then the rest of
it grows back as the camera flies in between the columns, into a hall with no end, and out
again in front of an exact copy of the same islands. The recipe follows a 2013 example by
Inigo Quilez.

Listen: a far-off choir that grows deep inside the hall and opens as we fly out.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#apolloniangasket #fractal #mathart #generativeart #randomplots
"""

import gc

import numpy as np
import warp as wp
from scipy.interpolate import CubicSpline, PchipInterpolator

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import Canvas, unit
from common.video import FPS, HEIGHT, WIDTH, frame_count, render_frames, smoothstep

HOOK = "You can fly inside\nthis equation"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 0.5
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 5  # rays per pixel

GROW = 1.18  # squared radius of the sphere that space is turned inside out in
FOLDS = 8
BALL = 2.25  # radius of the ball that cuts the islands out of the endless maze

# --- The flight ---------------------------------------------------------------------------
# The maze repeats every 2 units, so the view AWAY further on is the same view: the camera
# only ever flies forward, and the last frame still flows into the first.
AWAY = 14.0
START = (3.0, -6.2, 2.5)
# (seconds, position): the hall runs along y at x = 1, z = 1
FLIGHT = (
    (0.0, START),
    (2.0, (2.25, -4.10, 1.75)),
    (4.0, (1.12, -1.95, 1.04)),
    (6.0, (0.96, 0.30, 0.97)),
    (8.0, (1.05, 2.45, 1.05)),
    (10.0, (1.00, 4.50, 1.00)),
    (12.4, (1.75, 6.55, 1.50)),
)
# (seconds, direction of view) in the hall; outside, the camera looks at the islands
VIEWS = (
    (3.0, (-0.45, 1.0, -0.25)),
    (4.4, (0.10, 1.0, -0.04)),
    (6.2, (0.13, 1.0, 0.03)),
    (8.2, (-0.15, 1.0, 0.0)),
    (10.2, (-0.10, 1.0, -0.06)),
    (12.0, (-0.15, 1.0, -0.15)),
)
LOOKING = (1.2, 4.8, 9.4, 12.2)  # seconds: from the islands to the hall, and back
LENS_OUT, LENS_IN = 0.42, 0.80  # tan(half the vertical field of view)
# seconds: lens and light change as it enters, and as it leaves
INDOORS = (2.4, 4.4, 9.0, 12.0)
# seconds: daylight fills the far end of the hall, and haze with it; then both clear
GLOW = (2.8, 4.6, 7.3, 9.8)
GROWS = (1.3, 4.1)  # seconds: the far side of the islands runs off into the haze
ENDS = (5.6, 7.7)  # seconds: and comes back as the far mouth of the hall
EXIT = 6.2  # where that is
FAR = 42.0  # how far the hall goes in between: well beyond what the haze lets through


# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {
    "nave": ("minor", 48, "choir", "choir"),
    "ember": ("lydian", 45, "strings", "pad"),
}
SOUND = "nave"
CHORDS = (  # (start, length in seconds, scale degrees)
    (11.6, 4.2, (0, 4, 7, 9)),
    (2.0, 3.8, (-2, 2, 5, 7)),
    (5.6, 3.0, (-4, 1, 3, 7)),
    (8.6, 3.0, (-3, 1, 4, 8)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_BRIGHT = ((0.5, 0.5), (3.2, 0.9), (5.8, 0.55), (8.2, 1), (11.5, 0.6))
SOUND_SHIMMER = ((0.8, 0.1), (3.4, 0.9), (5.6, 0.3), (7.8, 1), (11.5, 0.15))
SOUND_WEIGHT = ((0.8, 0.1), (4.4, 1), (7, 0.9), (11.5, 0.1))


@wp.struct
class Shot:
    eye: wp.vec3
    forward: wp.vec3
    right: wp.vec3
    up: wp.vec3
    lens: float
    here: wp.vec3  # middle of the ball that cuts out the maze around the camera
    here_size: float
    ahead: wp.vec3  # the next islands
    ahead_size: float
    indoors: float
    glow: float  # daylight at the end of the hall
    sun: float
    haze: float  # how far one sees in the haze, scene units


@wp.func
def halls(p: wp.vec3, footprint: float):
    """
    Distance to the maze, and how close the point came to a centre of inversion on the way.
    Detail smaller than a few pixels (`footprint` is one pixel's width there) fades out.
    """
    q = p
    scale = float(1.0)
    trap = float(10.0)
    for _ in range(FOLDS):
        q = wp.vec3(
            q[0] - 2.0 * wp.floor(0.5 * q[0] + 0.5),
            q[1] - 2.0 * wp.floor(0.5 * q[1] + 0.5),
            q[2] - 2.0 * wp.floor(0.5 * q[2] + 0.5),
        )
        r2 = wp.dot(q, q)
        k = GROW / wp.max(r2, 1e-9)
        q = q * k
        scale = scale * k
        trap = wp.min(trap, r2)
    return wp.vec2(0.25 * wp.abs(q[2]) / scale, trap)


@wp.func
def stone(p: wp.vec3, footprint: float, shot: Shot):
    near = wp.length(p - shot.here) - shot.here_size
    next = wp.length(p - shot.ahead) - shot.ahead_size
    return wp.max(halls(p, footprint)[0], wp.min(near, next))


@wp.func
def sun(p: wp.vec3, to: wp.vec3, footprint: float, shot: Shot):
    """1 if the sun reaches the point, 0 if stone is in the way."""
    q = float(0.004)
    for _ in range(160):
        h = stone(p + q * to, footprint, shot)
        # the limit widens on the way, so that hair-thin gaps don't let hair-thin light in
        if h < 0.15 * footprint + 0.0001 + 0.003 * q:
            return 0.0
        q += h
        if q > 5.0:
            break
    return 1.0


@wp.func
def sky(d: wp.vec3, px: float, py: float, indoors: float, shine: float):
    """Outside, a dark room; inside, deep blue with cool daylight at the end of the hall."""
    outside = wp.vec3(0.014, 0.030, 0.043) * (
        0.35 + 1.15 * wp.exp(-3.2 * (px * px * 1.4 + py * py))
    )
    glow = wp.exp(-20.0 * (1.0 - wp.max(d[1], 0.0)))
    wide = wp.exp(-2.6 * (1.0 - d[1]))
    inside = (
        wp.vec3(0.006, 0.022, 0.040)
        + wp.vec3(0.022, 0.100, 0.155) * wide
        + wp.vec3(0.46, 0.68, 0.74) * (glow * shine)
    )
    return outside + indoors * (inside - outside)


@wp.kernel(module="unique")
def shade(image: wp.array2d(dtype=wp.vec3), shot: Shot, samples: int):
    row, column = wp.tid()
    half = 0.5 * float(image.shape[0])
    key = wp.normalize(wp.vec3(-0.66, -0.55, 0.56))
    key_side = wp.normalize(wp.cross(key, wp.vec3(0.0, 0.0, 1.0)))
    key_rise = wp.cross(key_side, key)
    total = wp.vec3(0.0, 0.0, 0.0)
    for i in range(samples):
        u = (float(i) + 0.5) / float(samples)
        v = 0.6180340 * float(i) + 0.37
        v = v - wp.floor(v)
        px = (float(column) + u - 0.5 * float(image.shape[1])) / half
        py = (half - float(row) - v) / half
        d = wp.normalize(shot.forward + shot.lens * (px * shot.right + py * shot.up))
        pixel = shot.lens / half
        air = sky(d, px, py, shot.indoors, shot.glow)
        t = float(0.004)
        hit = int(0)
        for _ in range(300):
            h = stone(shot.eye + t * d, pixel * t, shot)
            if h < 0.35 * pixel * t + 0.00003:
                hit = 1
                break
            t += h
            if t > 26.0:
                break
        if hit == 0:
            total += air
            continue
        foot = pixel * t
        p = shot.eye + t * d
        e = wp.max(0.7 * foot, 0.0002)
        a0 = wp.vec3(1.0, -1.0, -1.0)
        a1 = wp.vec3(-1.0, -1.0, 1.0)
        a2 = wp.vec3(-1.0, 1.0, -1.0)
        a3 = wp.vec3(1.0, 1.0, 1.0)
        n = wp.normalize(
            a0 * stone(p + e * a0, foot, shot)
            + a1 * stone(p + e * a1, foot, shot)
            + a2 * stone(p + e * a2, foot, shot)
            + a3 * stone(p + e * a3, foot, shot)
            + wp.vec3(1e-9, 0.0, 0.0)
        )
        if wp.dot(n, d) > 0.0:
            n = -1.0 * n
        trap = wp.clamp(wp.sqrt(halls(p, foot)[1]), 0.0, 1.0)
        open_ = float(1.0)
        reach = float(0.012)
        for _ in range(6):
            gap = 2.2 * stone(p + reach * n, foot, shot)
            open_ = open_ * (1.0 - 0.36 * wp.max(reach - gap, 0.0) / reach)
            reach = reach * 2.0
        facing = wp.max(wp.dot(n, key), 0.0)
        lit = float(0.0)
        if facing > 0.0:
            # a sun with a width: each ray of the pixel aims at another part of it
            turn = 2.3999632 * float(i)
            wide = 0.007 * wp.sqrt(u)
            to = wp.normalize(
                key + wide * (wp.cos(turn) * key_side + wp.sin(turn) * key_rise)
            )
            lit = sun(p + 2.0 * e * n, to, foot, shot)
            # the sun sets on the first islands while the hall closes over the camera
            if p[1] < 0.5 * AWAY:
                lit = lit * shot.sun
        ember = wp.exp(-9.0 * trap)
        near_ember = wp.exp(-4.6 * trap)
        rock = wp.vec3(0.37, 0.325, 0.285) * (0.25 + 0.85 * trap)
        lift = 0.5 + 0.5 * n[2]
        light = wp.vec3(1.0, 0.84, 0.66) * (2.7 * facing * lit)
        light += (
            wp.vec3(0.10, 0.19, 0.27) * lift + wp.vec3(0.07, 0.045, 0.03) * (1.0 - lift)
        ) * (open_ * (1.0 - 0.75 * shot.indoors))
        # inside: cool daylight from the far end of the hall
        ahead = wp.max(0.18 + 0.82 * n[1], 0.0)
        behind = wp.max(-n[1], 0.0)
        light += wp.vec3(0.24, 0.55, 0.78) * (
            shot.indoors * open_ * open_ * (1.5 * ahead * ahead + 0.16 * behind)
        )
        # and a little of it from behind the camera, to round the spheres
        over = wp.max(wp.dot(n, wp.normalize(wp.vec3(-0.55, -0.62, 0.56))), 0.0)
        light += wp.vec3(0.42, 0.58, 0.80) * (
            0.62 * shot.indoors * over * open_ * open_
        )
        light += wp.vec3(1.0, 0.40, 0.10) * (
            (1.3 + 1.1 * shot.indoors) * near_ember * (0.15 + 0.85 * open_)
        )
        c = wp.cw_mul(rock, light)
        c += wp.vec3(1.0, 0.33, 0.05) * (1.7 * ember * (1.0 + 0.9 * shot.indoors))
        # worn smooth: at a low angle the stone mirrors the light at the end of the hall
        look = wp.max(-wp.dot(n, d), 0.0)
        glance = wp.pow(1.0 - look, 4.0) * wp.min(12.0 * look, 1.0)
        r = d + 2.0 * look * n
        c += sky(r, 1.0, 0.0, shot.indoors, shot.glow) * (
            (0.05 + 0.75 * glance) * open_ * open_ * shot.indoors
        )
        clear = wp.exp(-wp.pow(t / shot.haze, 2.0))
        c = c * clear + air * (1.0 - clear)
        total += wp.min(c, wp.vec3(4.0, 4.0, 4.0))
    image[row, column] = total / float(samples)


def ease(t, start, end):
    return float(smoothstep((t - start) / (end - start)))


def closed(points, step=(0, 0, 0)):
    """A smooth path through (seconds, vector) that gains `step` every loop."""
    times = np.array([p[0] for p in points] + [DURATION])
    values = np.array([p[1] for p in points] + [np.add(points[0][1], step)], float)
    drift = np.outer(times / DURATION, step)
    spline = CubicSpline(times, values - drift, bc_type="periodic")
    return lambda t: spline(t) + np.multiply(t / DURATION, step)


class Scene:
    def __init__(self):
        self.canvas = Canvas(WIDTH, HEIGHT)
        self.eye = closed(FLIGHT, (0, AWAY, 0))
        times, views = zip(*VIEWS)
        self.inner_view = PchipInterpolator(times, [unit(v) for v in views])

    def view(self, t):
        eye = self.eye(t)
        w = ease(t, *LOOKING[:2]) - ease(t, *LOOKING[2:])
        # aim above their middle, and higher on the way in: the sky stays behind the hook
        aim = 0.62 + 0.75 * ease(t, 0, 2.4) * (t < 7)
        islands = np.array([0.0, 0.0 if t < 7 else AWAY, aim])
        inner = self.inner_view(np.clip(t, VIEWS[0][0], VIEWS[-1][0]))
        return unit((1 - w) * unit(islands - eye) + w * unit(inner))

    def shot(self, t):
        forward = self.view(t)
        right = unit(np.cross(forward, (0, 0, 1)))
        indoors = ease(t, *INDOORS[:2]) - ease(t, *INDOORS[2:])
        # The ball around the camera: its near side stays where it is while its far side
        # runs off into the haze, and comes back to let the camera out.
        far = BALL * (FAR / BALL) ** ease(t, *GROWS)
        if t > 5:
            far = EXIT + (FAR - EXIT) * (1 - ease(t, *ENDS)) ** 2
        size = 0.5 * (far + BALL)
        if t > 5:
            size = BALL + 19 * (1 - ease(t, 12.0, 14.5))
        glow = ease(t, *GLOW[:2]) - ease(t, *GLOW[2:])
        shot = Shot()
        shot.eye = wp.vec3(*self.eye(t))
        shot.forward = wp.vec3(*forward)
        shot.right = wp.vec3(*right)
        shot.up = wp.vec3(*np.cross(right, forward))
        shot.lens = LENS_OUT * (LENS_IN / LENS_OUT) ** indoors
        shot.here = wp.vec3(0.0, far - size, 0.0)
        shot.here_size = size
        shot.ahead = wp.vec3(0.0, AWAY, 0.0)
        shot.ahead_size = BALL if t > 5 else -1.0
        shot.glow = glow
        shot.sun = 1 - ease(t, 2.6, 4.0)
        shot.indoors = indoors
        shot.haze = 60.0 * (10.0 / 60.0) ** ease(glow, 0, 0.7)
        return shot

    def render(self, t, seed=0):
        self.canvas.draw(shade, self.shot(t), SAMPLES)
        return self.canvas.finish(seed, bloom=0.14)


def soundtrack(sound, rng):
    """
    Ambient loop. The drone grows heavy indoors, and the sound opens at the mouth of the hall.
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
    The solid is the zero set of a map repeated FOLDS times: fold each coordinate into
    [-1, 1] by periodicity, then invert in a sphere of squared radius GROW. The height of the
    final point over its scale, |z| / scale, bounds the distance to the surface, so rays can
    march through it. This Apollonian-type distance field, and colouring it by the closest
    approach to a centre, are techniques widely known from Inigo Quilez's Shadertoy example
    "Apollonian" (2013). The packing of spheres it draws resembles an Apollonian gasket.

    The endless maze is cut by a ball into islands. Because the maze repeats every 2 units,
    the camera never turns back: it flies in, the far side of the ball runs off into the haze
    so that the hall has no end, and it comes out AWAY units further on, before an identical
    ball of islands, seen exactly as in frame 0. Detail finer than a few pixels is blended out
    of the distance field, so small spheres don't flicker.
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
