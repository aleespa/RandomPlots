"""
There Are Stars Inside This Cube

Take a cube and drill square holes through it. Drill smaller holes in what is left, then
smaller ones, and never stop. This is the Menger sponge, a fractal made only of squares and
right angles. There isn't a slanted line anywhere in it.

Now slice it in half on a slant, straight across its longest diagonal. The cut face is
covered in six-pointed stars, each one ringed by smaller stars, all the way down.

They were there all along. Where square tunnels cross, a slanting cut comes out as a star.
Then we fly in through the biggest one, and the cube closes up behind us.

Listen: a low ambient chord that opens when the stars appear and deepens inside the cube.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#mengersponge #fractal #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import torch
import warp as wp
from scipy.interpolate import CubicSpline, PchipInterpolator

from common.gpu import blur, develop, gaussian_kernel, wide_blur
from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop
from common.video import FPS, HEIGHT, WIDTH, frame_count, render_frames, smoothstep

HOOK = "There are stars\ninside this cube"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 3.2
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 5  # rays per pixel

# --- The cut ----------------------------------------------------------------------
# The cube is [-1, 1]^3; what lies beyond the plane (x + y + z) / sqrt(3) = cut is gone.
CUT_START = 1.02  # a small triangle near the corner
# Seconds: the plane sweeps down to the middle. The loop's seam falls inside this.
CUT_OPEN = (-0.5, 3.0)
CUT_CLOSE = (6.7, 9.2)  # seconds: back up over the camera, sealing the cube

# --- The flight -------------------------------------------------------------------
# (seconds, position): in through the central star, down a shaft, out of the bottom.
FLIGHT = (
    (0.0, (4.95, 2.75, 4.35)),
    (2.2, (4.30, 3.15, 4.15)),
    (4.0, (3.00, 2.85, 3.05)),
    (5.6, (1.05, 1.02, 1.10)),
    (6.7, (0.08, 0.08, 0.22)),
    (7.7, (0.0, 0.0, -0.20)),
    (8.7, (0.0, 0.0, -0.95)),
    (9.9, (0.35, 0.45, -2.60)),
    (11.3, (2.90, 2.30, -2.90)),
    (12.9, (5.00, 2.90, 0.80)),
    (15.0, (4.95, 2.75, 4.35)),
)
# (seconds, direction of view) inside the cube; outside, the camera looks at its middle.
VIEWS = (
    (4.0, (-1.0, -1.0, -1.05)),
    (5.6, (-1.0, -0.9, -0.95)),
    (6.7, (-1.0, 0.0, -0.25)),
    (7.7, (-0.55, 0.55, 0.45)),
    (8.7, (0.06, 0.28, 1.0)),
    (10.0, (-0.10, -0.10, 1.0)),
)
VIEW_TIMES = (4.0, 5.6, 8.6, 10.0)  # seconds: to the directions above, and back
LENS_OUT, LENS_IN = (
    0.40,
    0.80,
)  # tan(half the vertical field of view) outside and inside
LENS_TIMES = (4.2, 6.4, 8.8, 11.2)


# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {
    "vault": ("minor", 45, "choir", "choir"),
    "gold": ("lydian", 48, "strings", "pad"),
    "stone": ("dorian", 43, "pad", "choir"),
}
SOUND = "vault"
# (start, length in seconds, scale degrees): the cube, its stars, inside, coming round
CHORDS = (
    (13.4, 2.8, (0, 4, 7, 9)),
    (1.8, 3.6, (2, 5, 9, 11)),
    (6.2, 3.0, (-2, 3, 5, 8)),
    (9.8, 2.8, (-3, 1, 6, 8)),
)


@wp.struct
class Look:
    eye: wp.vec3
    forward: wp.vec3
    right: wp.vec3
    up: wp.vec3
    lens: float
    cut: float
    glow: float  # brightness of the cut face
    pulse: float  # radius of the ring of light running over it
    key: wp.vec3
    lamp: float  # light carried by the camera inside the cube


@wp.func
def sponge(p: wp.vec3, footprint: float):
    """
    Distance to the Menger sponge. Holes narrower than a few pixels (`footprint` is a
    pixel's width there) close smoothly instead of flickering.
    """
    q = wp.vec3(wp.abs(p[0]) - 1.0, wp.abs(p[1]) - 1.0, wp.abs(p[2]) - 1.0)
    d = wp.max(q[0], wp.max(q[1], q[2]))
    s = float(1.0)
    for _ in range(8):
        hole = 2.0 / (3.0 * s)
        w = wp.clamp((hole / footprint - 2.0) / 3.0, 0.0, 1.0)
        if w <= 0.0:
            break
        ax = 1.0 - 3.0 * wp.abs(p[0] * s - 2.0 * wp.floor(p[0] * s * 0.5) - 1.0)
        ay = 1.0 - 3.0 * wp.abs(p[1] * s - 2.0 * wp.floor(p[1] * s * 0.5) - 1.0)
        az = 1.0 - 3.0 * wp.abs(p[2] * s - 2.0 * wp.floor(p[2] * s * 0.5) - 1.0)
        ax = wp.abs(ax)
        ay = wp.abs(ay)
        az = wp.abs(az)
        s = s * 3.0
        c = wp.min(wp.max(ax, ay), wp.min(wp.max(ay, az), wp.max(az, ax)))
        d = wp.max(d, (c - 1.0 - (1.0 - w)) / s)
    return d


@wp.func
def solid(p: wp.vec3, footprint: float, cut: float):
    return wp.max(sponge(p, footprint), (p[0] + p[1] + p[2]) * 0.57735027 - cut)


@wp.func
def march(
    o: wp.vec3, d: wp.vec3, start: float, end: float, footprint: float, cut: float
):
    """Soft visibility along a shadow ray."""
    t = start
    res = float(1.0)
    for _ in range(70):
        h = solid(o + t * d, footprint, cut)
        if h < 0.0004:
            return 0.0
        res = wp.min(res, 26.0 * h / t)
        t += wp.max(h, 0.003)
        if t > end:
            break
    return res


@wp.kernel
def shade(image: wp.array2d(dtype=wp.vec3), look: Look, samples: int):
    y, x = wp.tid()
    half = 0.5 * float(image.shape[0])
    total = wp.vec3(0.0, 0.0, 0.0)
    normal_to_cut = wp.vec3(0.57735027, 0.57735027, 0.57735027)
    for s in range(samples):
        u = (float(s) + 0.5) / float(samples)
        v = u * 1.6180340 * float(samples) + 0.37
        v = v - wp.floor(v)
        px = (float(x) + u - 0.5 * float(image.shape[1])) / half * look.lens
        py = (half - float(y) - v) / half * look.lens
        d = wp.normalize(look.forward + px * look.right + py * look.up)
        pixel = look.lens / half
        r2 = px * px * 1.6 + py * py
        room = wp.vec3(0.009, 0.014, 0.036) * (0.3 + wp.exp(-5.0 * r2))
        # skip the empty space before the ball around the cube
        b = wp.dot(look.eye, d)
        q = b * b - wp.dot(look.eye, look.eye) + 3.05
        if q < 0.0:
            total += room
            continue
        t = wp.max(-b - wp.sqrt(q), 0.002)
        far = -b + wp.sqrt(q)
        hit = int(0)
        for _ in range(190):
            h = solid(look.eye + t * d, pixel * t, look.cut)
            if h < 0.35 * pixel * t + 0.00002:
                hit = 1
                break
            t += h
            if t > far:
                break
        if hit == 0:
            total += room
            continue
        p = look.eye + t * d
        foot = pixel * t
        e = wp.max(0.5 * foot, 0.0002)
        n = wp.normalize(
            wp.vec3(
                solid(p + wp.vec3(e, 0.0, 0.0), foot, look.cut)
                - solid(p - wp.vec3(e, 0.0, 0.0), foot, look.cut),
                solid(p + wp.vec3(0.0, e, 0.0), foot, look.cut)
                - solid(p - wp.vec3(0.0, e, 0.0), foot, look.cut),
                solid(p + wp.vec3(0.0, 0.0, e), foot, look.cut)
                - solid(p - wp.vec3(0.0, 0.0, e), foot, look.cut),
            )
            + wp.vec3(1e-9, 0.0, 0.0)
        )
        depth = look.cut - wp.dot(p, normal_to_cut)  # below the cut face
        open_ = float(1.0)
        reach = float(0.012)
        for _ in range(5):
            open_ -= (
                0.19 * wp.max(reach - solid(p + reach * n, foot, look.cut), 0.0) / reach
            )
            reach = reach * 2.3
        open_ = wp.max(open_, 0.03)
        if depth < 1.2 * e + 0.0004:
            # the cut: molten gold, hotter in the middle, with a ring of light running out
            r = wp.length(p - look.cut * normal_to_cut)
            ring = wp.exp(-90.0 * (r - look.pulse) * (r - look.pulse))
            heat = 1.45 - 0.40 * r + 0.9 * ring
            gold = wp.vec3(1.0, 0.46 + 0.10 * ring, 0.09 + 0.10 * ring)
            total += gold * heat * look.glow * (0.45 + 0.55 * open_)
            continue
        facing = wp.max(wp.dot(n, look.key), 0.0)
        lit = float(0.0)
        if facing > 0.0:
            lit = march(p + 2.0 * e * n, look.key, 0.006, 3.5, foot, look.cut)
        fill = 0.5 + 0.5 * n[2]
        # gold light spilling from the cut into the holes below it
        spill = (
            look.glow
            * wp.exp(-3.2 * depth)
            * (0.35 + 0.65 * wp.max(wp.dot(n, normal_to_cut), 0.0))
        )
        stone = wp.vec3(0.20, 0.25, 0.36)
        light = wp.vec3(1.0, 0.95, 0.88) * 2.0 * facing * lit
        light += wp.vec3(0.30, 0.48, 1.0) * open_ * (0.22 + 0.30 * fill)
        light += wp.vec3(1.0, 0.40, 0.08) * 2.6 * spill * open_
        # a violet light from below, for the faces the lamp above never reaches
        below = wp.max(-0.45 * n[0] - 0.25 * n[1] - 0.86 * n[2], 0.0)
        light += wp.vec3(0.55, 0.38, 1.0) * 1.0 * below * open_
        light += (
            wp.vec3(1.0, 0.62, 0.30)
            * look.lamp
            * wp.max(-wp.dot(n, d), 0.0)
            * open_
            / (0.25 + 3.0 * t * t)
        )
        c = wp.cw_mul(stone, light)
        glance = 1.0 - wp.max(-wp.dot(n, d), 0.0)
        c += wp.vec3(0.10, 0.18, 0.42) * 0.22 * glance * glance * glance * open_
        haze = (1.0 - wp.exp(-0.35 * t)) * look.lamp
        c = c * (1.0 - 0.5 * haze) + wp.vec3(0.030, 0.045, 0.085) * haze
        total += wp.min(c, wp.vec3(4.0, 4.0, 4.0))
    image[y, x] = total / float(samples)


def unit(v):
    return np.asarray(v) / np.linalg.norm(v)


def ease(t, span):
    return float(smoothstep((t - span[0]) / (span[1] - span[0])))


class Scene:
    def __init__(self):
        wp.init()
        self.device = "cuda" if wp.is_cuda_available() else "cpu"
        self.eye = CubicSpline(*zip(*FLIGHT), bc_type="periodic")
        times, views = zip(*VIEWS)
        self.inner_view = PchipInterpolator(times, np.array([unit(v) for v in views]))
        # "Up" is carried along the path, so the picture never flips as the camera turns
        # over, and drifts back to upright outside the cube. Three laps settle it, so the
        # tilt at the end is the tilt at the start.
        self.clock = np.linspace(0, DURATION, 3601)
        ups, up = [], np.array([0.0, 0.0, 1.0])
        for t in np.tile(self.clock, 3):
            f = self.view(t)
            level = np.array([0.0, 0.0, 1.0]) - f[2] * f
            pull = 0.010 * (1 - self.looking(t)) * np.linalg.norm(level)
            up = up + pull * (unit(level) - up)
            up = unit(up - up @ f * f)
            ups.append(up)
        self.ups = np.array(ups)[-len(self.clock) :]
        where = torch.device(self.device)
        self.image = torch.zeros(HEIGHT, WIDTH, 3, device=where)
        self.warp_image = wp.from_torch(self.image, dtype=wp.vec3)
        self.tight = gaussian_kernel(5.0, where)

    def inside(self, t):
        """1 inside the cube (wide lens, a lamp on the camera), 0 outside."""
        return ease(t, LENS_TIMES[:2]) - ease(t, LENS_TIMES[2:])

    def looking(self, t):
        return ease(t, VIEW_TIMES[:2]) - ease(t, VIEW_TIMES[2:])

    def view(self, t):
        inner = self.inner_view(np.clip(t, VIEWS[0][0], VIEWS[-1][0]))
        w = self.looking(t)
        return unit((1 - w) * unit(-self.eye(t)) + w * unit(inner))

    def cut(self, t):
        later = t + DURATION if t < 0 else t
        opened = ease(t, CUT_OPEN) if t < CUT_CLOSE[0] else 1 - ease(later, CUT_CLOSE)
        if t > DURATION + CUT_OPEN[0]:  # the next opening has begun before the seam
            opened = ease(t - DURATION, CUT_OPEN)
        return CUT_START * (1 - opened)

    def look(self, t):
        eye = self.eye(t)
        forward = self.view(t)
        up = [np.interp(t, self.clock, self.ups[:, c]) for c in range(3)]
        right = unit(np.cross(forward, up))
        inside = self.inside(t)
        look = Look()
        look.eye = wp.vec3(*eye)
        look.forward = wp.vec3(*forward)
        look.right = wp.vec3(*right)
        look.up = wp.vec3(*np.cross(right, forward))
        look.lens = LENS_OUT * (LENS_IN / LENS_OUT) ** inside
        look.cut = self.cut(t)
        look.glow = 1.0
        look.pulse = (t / 2.5 % 1.0) * 2.4 - 0.4
        swing = 0.35 * math.sin(2 * math.pi * t / DURATION)
        look.key = wp.vec3(*unit([0.25 + swing, 1.0, 1.15]))
        look.lamp = inside
        return look

    def render(self, t, seed=0):
        wp.launch(
            shade,
            dim=(HEIGHT, WIDTH),
            inputs=[self.warp_image, self.look(t), SAMPLES],
            device=self.device,
        )
        wp.synchronize()
        hot = (self.image - 0.8).clamp(0, 3)
        image = self.image + 0.12 * blur(hot, self.tight) + 0.10 * wide_blur(hot, 48, 8)
        return develop(image, seed)


def soundtrack(scene, sound, rng):
    """
    Ambient loop: the chords open with the cut, the shimmer comes in as the stars appear,
    and the drone grows heavy while the camera is inside the cube.
    """
    mode, root, bed, air = sound
    opened = lambda t: 1 - scene.cut(t) / CUT_START
    return ambient_loop(
        DURATION,
        Scale(root, mode),
        CHORDS,
        rng,
        bright=lambda t: 0.25 + 0.75 * opened(t),
        shimmer=lambda t: opened(t) ** 2,
        bed=bed,
        air=air,
        weight=scene.inside,
    )


def generate(settings: ImageProcessingSettings = None):
    """
    A Menger sponge cut by the plane x + y + z = c. Its distance field is the cube minus
    three crossed square prisms, repeated at every power of three down to the size of a
    pixel; holes narrower than a few pixels close smoothly, so fine detail never flickers.

    Each pixel marches SAMPLES rays through the field in a Warp kernel, with a soft shadow,
    ambient occlusion, and gold light from the glowing cut spilling into the holes below.
    The plane sweeps to the middle, where the section is a hexagon of stars; the camera
    then follows a closed spline in through the central star, down a shaft while the plane
    sweeps back up and seals the cube, out of the bottom face and round to the start, so the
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
    track = soundtrack(scene, sound, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


if __name__ == "__main__":
    generate()
