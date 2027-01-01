"""
This Solid Block Can Breathe

This looks like a solid block of coloured glass. It is 125 separate cubes, packed tight.
Now every cube starts to turn about its own diagonal, each one the opposite way to the cubes
beside it, and the whole block opens up.

Neighbouring cubes push each other apart as they turn, but they never lose touch. After
60° the block is about 1.5 times as wide, as deep and as tall, so its cubes are spread through
more than three times the space. Straight tunnels run all the way through it, wide enough
to fly a camera into. Keep the same rule, turn the cubes back, and it clicks shut.

Engineers call structures that open like this auxetic: pull them one way and they get wider
in the other directions, instead of thinner.

Listen: a choir that breathes in and out with the block.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#auxetic #geometry #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import warp as wp
from scipy.interpolate import Akima1DInterpolator, CubicSpline

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import Canvas, View, backdrop, camera, primary, soft_step, unit
from common.render3d import Studio, studio
from common.video import FPS, HEIGHT, WIDTH, frame_count, render_frames, smoothstep

HOOK = "This solid block\ncan breathe"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 3.2
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 5  # rays per pixel
EVENTS = 20  # surfaces a ray may cross

# --- The block --------------------------------------------------------------------
HALF = 0.25  # half the side of a cube
SIDE = 5  # cubes along an edge of the block
OPEN = math.radians(60)  # the lattice is widest here: 1.5 times the closed width
GLASS = 1.47  # refractive index
# What a cube lets through, from the lowest corner of the block to the highest.
TINTS = (
    (0.02, 0.42, 0.62),
    (0.06, 0.55, 0.60),
    (1.00, 0.56, 0.11),
    (1.00, 0.24, 0.04),
    (0.86, 0.02, 0.07),
)

# --- The story (seconds) ----------------------------------------------------------
# (starts to open, open, starts to close, closed), twice. The seam is in the first opening.
BREATHS = ((-0.25, 4.1, 8.5, 10.3), (10.55, 12.55, 12.8, 14.7))
# The middle of a gap where three straight tunnels through the open lattice cross.
CHAMBER = (0.375, -0.375, -0.375)
# (seconds, degrees round, degrees up, distance, lens, 0 looking at the middle .. 1 at the
# chamber). In along one tunnel, a quarter turn inside, and backwards out of another.
PATH = (
    (0.0, -52.0, 27.0, 14.2, 0.30, 0.0),
    (2.2, -34.0, 20.0, 16.0, 0.30, 0.0),
    (4.1, -5.0, 2.5, 17.6, 0.30, 0.4),
    (4.9, 0.0, 0.0, 9.5, 0.36, 1.0),
    (5.8, 0.0, 0.0, 3.4, 0.55, 1.0),
    (6.5, -3.0, 0.0, 1.1, 0.80, 1.0),
    (7.0, -25.0, 0.0, 0.25, 0.85, 1.0),
    (7.5, -65.0, 0.0, 0.25, 0.85, 1.0),
    (8.0, -87.0, 0.0, 1.1, 0.80, 1.0),
    (8.7, -90.0, 0.0, 4.2, 0.55, 1.0),
    (9.5, -83.0, 10.0, 11.5, 0.33, 0.5),
    (10.5, -71.0, 23.0, 14.4, 0.30, 0.0),
    (12.6, -61.0, 29.0, 17.0, 0.30, 0.0),
    (15.0, -52.0, 27.0, 14.2, 0.30, 0.0),
)


# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {
    "lung": ("major", 50, "choir", "pad"),
    "jewel": ("lydian", 47, "pad", "choir"),
}
SOUND = "lung"
CHORDS = (  # (start, length in seconds, scale degrees)
    (13.8, 3.2, (0, 4, 7)),
    (2.0, 4.4, (0, 4, 8, 9)),
    (6.6, 2.8, (-3, 2, 4, 8)),
    (9.6, 1.6, (0, 4, 7)),
    (11.4, 1.6, (-2, 2, 5, 9)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_BRIGHT = (
    (0, 0.12),
    (4.1, 1),
    (8.3, 0.9),
    (10.3, 0.08),
    (12.6, 0.9),
    (14.7, 0.08),
)
SOUND_SHIMMER = (
    (0, 0.05),
    (4.2, 0.9),
    (8, 0.5),
    (10.2, 0.05),
    (12.6, 0.8),
    (14.6, 0.05),
)
SOUND_WEIGHT = ((0, 0.5), (4, 0.2), (7, 0.8), (10.3, 0.6), (12.6, 0.2), (14.7, 0.5))


@wp.struct
class Block:
    left: wp.mat33  # turns world directions into a cube's own axes, for even cubes
    right: wp.mat33  # and for odd ones
    step: float  # distance between neighbouring cubes
    half: float
    index: float
    density: float
    tight: int  # 1 while the gaps are small enough for cubes to count as touching
    heart: float  # light from the middle of the block
    wave: float  # radius of a shell of light running outwards
    panel: wp.vec3  # direction of the big light behind the block
    top: wp.vec3
    side: wp.vec3


@wp.func
def slab(o: wp.vec3, d: wp.vec3, h: float):
    """Where a ray enters and leaves the cube [-h, h]^3 (enter > leave: it misses)."""
    near = float(-1e9)
    far = float(1e9)
    for i in range(3):
        v = d[i]
        if wp.abs(v) < 1e-9:
            v = 1e-9
        a = (-h - o[i]) / v
        b = (h - o[i]) / v
        near = wp.max(near, wp.min(a, b))
        far = wp.min(far, wp.max(a, b))
    return wp.vec2(near, far)


@wp.func
def cube_axes(cube: wp.vec3i, b: Block):
    if (cube[0] + cube[1] + cube[2]) % 2 == 0:
        return b.left
    return b.right


@wp.func
def cube_centre(cube: wp.vec3i, b: Block):
    return b.step * wp.vec3(
        float(cube[0]) - 2.0, float(cube[1]) - 2.0, float(cube[2]) - 2.0
    )


@wp.func
def next_cube(o: wp.vec3, d: wp.vec3, skip: wp.vec3i, limit: float, b: Block):
    """
    The first cube a ray in the air meets: (i, j, k) and its distance. Steps through the
    boxes between eight neighbouring centres; no cube reaches beyond its eight boxes.
    """
    turned_left = b.left * d
    turned_right = b.right * d
    # start at the box round the whole lattice
    hull = slab(o, d, 2.0 * b.step + 2.0 * b.half)
    t = wp.max(hull[0], 0.0)
    best = float(1e9)
    found = wp.vec3i(-1, -1, -1)
    if hull[0] > hull[1] or hull[1] < 0.0 or t > limit:
        return found, best
    for _ in range(20):
        q = (o + (t + 1e-4) * d) / b.step + wp.vec3(2.0, 2.0, 2.0)
        cell = wp.vec3i(int(wp.floor(q[0])), int(wp.floor(q[1])), int(wp.floor(q[2])))
        # where the ray leaves this box
        leave = float(1e9)
        for i in range(3):
            if d[i] > 1e-9:
                leave = wp.min(leave, (float(cell[i]) + 1.0 - q[i]) * b.step / d[i])
            elif d[i] < -1e-9:
                leave = wp.min(leave, (float(cell[i]) - q[i]) * b.step / d[i])
        leave = t + 1e-4 + wp.max(leave, 0.0)
        for c in range(8):
            i = cell[0] + (c & 1)
            j = cell[1] + ((c >> 1) & 1)
            k = cell[2] + ((c >> 2) & 1)
            if i < 0 or j < 0 or k < 0 or i > 4 or j > 4 or k > 4:
                continue
            if i == skip[0] and j == skip[1] and k == skip[2]:
                continue
            cube = wp.vec3i(i, j, k)
            own = turned_right
            if (i + j + k) % 2 == 0:
                own = turned_left
            hit = slab(cube_axes(cube, b) * (o - cube_centre(cube, b)), own, b.half)
            if hit[0] < hit[1] and hit[1] > 1e-5 and hit[0] > -0.01 and hit[0] < best:
                best = hit[0]
                found = cube
        if best <= leave:
            return found, wp.max(best, 0.0)
        t = leave
        if t > hull[1] or t > limit:
            break
    return wp.vec3i(-1, -1, -1), 1e9


@wp.func
def face_normal(q: wp.vec3, h: float):
    """Outward normal of a cube at a surface point, rounded off towards the edges."""
    a = wp.vec3(wp.abs(q[0]), wp.abs(q[1]), wp.abs(q[2]))
    n = wp.vec3(0.0, 0.0, 0.0)
    for i in range(3):
        w = wp.clamp((a[i] - h + 0.022) / 0.022, 0.0, 1.0)
        n[i] = w * w * wp.sign(q[i])
    if a[0] >= a[1] and a[0] >= a[2]:
        n[0] = wp.sign(q[0]) * 1.0
    elif a[1] >= a[2]:
        n[1] = wp.sign(q[1]) * 1.0
    else:
        n[2] = wp.sign(q[2]) * 1.0
    return wp.normalize(n)


@wp.func
def room_light(d: wp.vec3, panel: float, b: Block):
    """What the glass sees: a wide warm panel behind, a soft box above, a cool strip."""
    out = wp.vec3(0.006, 0.010, 0.022) * (1.0 + d[2])
    a = wp.dot(d, b.panel)
    warm = 2.1 * soft_step(a, 0.945, 24.0) + 0.60 * soft_step(a, 0.75, 9.0)
    out += wp.vec3(1.0, 0.84, 0.62) * warm * panel
    out += wp.vec3(0.95, 0.97, 1.0) * 1.5 * soft_step(wp.dot(d, b.top), 0.90, 40.0)
    out += wp.vec3(0.35, 0.62, 1.0) * 1.3 * soft_step(wp.dot(d, b.side), 0.93, 60.0)
    return out


@wp.func
def fresnel(c: float, eta: float):
    """Reflected share at cosine c, going into index ratio eta; 1 past the critical angle."""
    s2 = (1.0 - c * c) / (eta * eta)
    if s2 >= 1.0:
        return 1.0
    ct = wp.sqrt(1.0 - s2)
    rs = (c - eta * ct) / (c + eta * ct)
    rp = (eta * c - ct) / (eta * c + ct)
    return 0.5 * (rs * rs + rp * rp)


@wp.kernel(module="unique")
def glass_kernel(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    s: Studio,
    b: Block,
    tints: wp.array(dtype=wp.vec3),
    samples: int,
    events: int,
):
    """Follow each ray through the coloured cubes: refraction, absorption, inner mirrors."""
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    total = wp.vec3(0.0, 0.0, 0.0)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        o, d = primary(view, float(x) + u, float(y) + v, width, height)
        none = wp.vec3i(-1, -1, -1)
        cube, t = next_cube(o, d, none, 1e6, b)
        if cube[0] < 0:
            total += backdrop(float(x) + u, float(y) + v, width, height, s)
            continue
        out = wp.vec3(0.0, 0.0, 0.0)
        through = wp.vec3(1.0, 1.0, 1.0)
        inside = int(0)
        p = o + t * d
        for e in range(events):
            axes = cube_axes(cube, b)
            centre = cube_centre(cube, b)
            q = axes * (p - centre)
            n = wp.transpose(axes) * face_normal(q, b.half)
            if inside == 0:
                # into the glass; what bounces off sees the room
                c = -wp.dot(d, n)
                if c < 0.02:
                    n = wp.normalize(n - (c - 0.05) * -1.0 * d)
                    c = wp.max(-wp.dot(d, n), 0.02)
                f = fresnel(c, b.index)
                out += wp.cw_mul(through, room_light(d + 2.0 * c * n, 0.18, b)) * f
                through = through * (1.0 - f)
                eta = 1.0 / b.index
                d = wp.normalize(
                    eta * d + (eta * c - wp.sqrt(1.0 - eta * eta * (1.0 - c * c))) * n
                )
                inside = 1
            # across the cube
            own = axes * d
            far = slab(axes * (p - centre), own, b.half)[1]
            far = wp.max(far, 0.0)
            level = (
                0.5
                + 0.145 * (float(cube[2]) - 2.0)
                + 0.085 * (float(cube[0]) - float(cube[1]))
            )
            level = wp.clamp(level, 0.0, 0.9999) * 4.0
            low = int(wp.floor(level))
            tint = wp.lerp(tints[low], tints[low + 1], level - float(low))
            keep = wp.vec3(
                wp.pow(tint[0], b.density * far),
                wp.pow(tint[1], b.density * far),
                wp.pow(tint[2], b.density * far),
            )
            # the glass itself glows a little, most near the middle of the block
            r = wp.length(centre) / b.step
            shell = (r - b.wave) * 1.6
            lit = b.heart * (wp.exp(-0.55 * r) + 0.35 * wp.exp(-shell * shell))
            glow = wp.cw_mul(tint, tint) * lit * (1.0 - wp.exp(-2.2 * far))
            out += wp.cw_mul(through, glow)
            through = wp.cw_mul(through, keep)
            p = p + far * d
            if wp.max(through[0], wp.max(through[1], through[2])) < 0.02:
                break
            # out of it, straight on where the next cube touches, or back inside
            if b.tight == 1:
                after, gap = next_cube(p, d, cube, 0.02, b)
                if after[0] >= 0 and gap < 0.006:
                    cube = after
                    p = p + gap * d
                    continue
            n = wp.transpose(axes) * face_normal(axes * (p - centre), b.half)
            c = wp.dot(d, n)
            if c < 0.02:
                c = 0.02
            f = fresnel(c, 1.0 / b.index)
            if f > 0.999:
                d = wp.normalize(d - 2.0 * wp.dot(d, n) * n)
                # a rounded edge must not throw the ray out of the cube
                flat = axes * d
                spot = axes * (p - centre)
                for i in range(3):
                    if wp.abs(spot[i]) > b.half - 1e-4 and flat[i] * spot[i] > 0.0:
                        flat[i] = -flat[i]
                d = wp.transpose(axes) * flat
                p = p - 1e-5 * n
                continue
            through = through * (1.0 - f)
            d = wp.normalize(
                b.index * d
                - (
                    b.index * c
                    - wp.sqrt(wp.max(1.0 - b.index * b.index * (1.0 - c * c), 0.0))
                )
                * n
            )
            after, gap = next_cube(p, d, cube, 1e6, b)
            if after[0] < 0:
                out += wp.cw_mul(through, room_light(d, 1.0, b))
                break
            cube = after
            p = p + gap * d
            inside = 0
        total += wp.min(out, wp.vec3(4.0, 4.0, 4.0))
    image[y, x] = total / float(samples)


def turn(angle):
    """Rotation about the diagonal (1, 1, 1)."""
    c, k = math.cos(angle), math.sin(angle) / math.sqrt(3)
    m = (1 - c) / 3
    return np.array(
        [[c + m, m - k, m + k], [m + k, c + m, m - k], [m - k, m + k, c + m]]
    )


def contact(a, b, way):
    """
    How far apart along `way` two unit cubes with axes a and b (columns) must be to touch.
    Two convex bodies are apart when one of these 15 directions separates them.
    """
    best = math.inf
    for l in [*a.T, *b.T, *(np.cross(p, q) for p in a.T for q in b.T)]:
        size = np.linalg.norm(l)
        if size > 1e-9 and abs(l @ way) > 1e-12 * size:
            best = min(best, (abs(l @ a).sum() + abs(l @ b).sum()) / 2 / abs(l @ way))
    return best


def spacing(angle):
    """Distance between neighbouring centres, in cube sides: turned left against right."""
    return contact(turn(angle), turn(-angle), np.array([1.0, 0.0, 0.0]))


def ease(t, span):
    return float(smoothstep((t - span[0]) / (span[1] - span[0])))


def periodic_path(times, values):
    """Smooth periodic path through keyframes; the last row repeats the first."""
    span = times[-1] - times[0]
    t = np.concatenate([times[-4:-1] - span, times, times[1:4] + span])
    v = np.concatenate([values[-4:-1], values, values[1:4]])
    return Akima1DInterpolator(t, v, method="makima")


class Scene:
    def __init__(self):
        self.canvas = Canvas()
        self.tints = wp.array(
            np.array(TINTS, np.float32), dtype=wp.vec3, device=self.canvas.device
        )
        path = np.array(PATH)
        path[:, 1:3] = np.radians(path[:, 1:3])
        path[:, 3:5] = np.log(path[:, 3:5])
        self.path = periodic_path(path[:, 0], path[:, 1:])
        self.width = CubicSpline(a := np.linspace(0, OPEN, 61), [spacing(x) for x in a])

    def openness(self, t):
        """0 closed .. 1 open."""
        if t > DURATION + BREATHS[0][0]:  # the next breath has begun before the seam
            t -= DURATION
        return sum(ease(t, b[:2]) - ease(t, b[2:]) for b in BREATHS)

    def eye(self, t):
        """Where the camera is, what it looks at and its lens: round, in and out again."""
        azimuth, height, distance, lens, inward = self.path(t)
        aim = inward * np.array(CHAMBER)
        way = np.array(
            [
                math.cos(azimuth) * math.cos(height),
                math.sin(azimuth) * math.cos(height),
                math.sin(height),
            ]
        )
        return aim + math.exp(distance) * way, aim, way, math.exp(lens)

    def inside(self, t):
        """1 while the camera is among the cubes, 0 outside."""
        return ease(t, (4.9, 6.4)) - ease(t, (8.1, 9.4))

    def block(self, t, view):
        opened = self.openness(t)
        angle = OPEN * opened
        b = Block()
        b.left = wp.mat33(*turn(angle).T.ravel())
        b.right = wp.mat33(*turn(-angle).T.ravel())
        b.half = HALF
        b.step = 2 * HALF * float(self.width(angle)) + 0.0006
        b.index, b.density = GLASS, 3.1
        b.tight = int(angle < math.radians(25))
        b.heart = (0.42 + 0.12 * opened) * (1 - 0.75 * self.inside(t))
        # the click: the glass lights up for a moment as the block shuts
        for breath in BREATHS:
            since = (t - breath[3] + 0.12) % DURATION
            b.heart += 0.55 * min(since / 0.12, 1.0) * math.exp(-since / 0.28)
        # a shell of light runs out from the middle with every breath
        b.wave = -3.0 + sum(
            9.0 * ease(t, (x[0] + 0.6, x[1] + 0.5)) for x in BREATHS[:1]
        )
        if t > BREATHS[1][0]:
            b.wave = -3.0 + 9.0 * ease(t, (BREATHS[1][0] + 0.3, BREATHS[1][1] + 0.5))
        f, r, u = (np.array([*v]) for v in (view.forward, view.right, view.up))
        b.panel = wp.vec3(*unit(f + 0.12 * r - 0.20 * u))
        b.top = wp.vec3(*unit(0.9 * u - 0.35 * r - 0.25 * f))
        b.side = wp.vec3(*unit(0.9 * r + 0.15 * u + 0.2 * f))
        return b

    def render(self, t, seed=0):
        eye, _, way, lens = self.eye(t)
        view = camera(eye, eye - way, lens)
        room = studio(back=(0.030, 0.016, 0.050))
        self.canvas.draw(
            glass_kernel, view, room, self.block(t, view), self.tints, SAMPLES, EVENTS
        )
        return self.canvas.finish(seed, bloom=0.14)


def soundtrack(sound, rng):
    """
    Ambient loop. The sound breathes with the block: bright when it is open, dark when it is shut.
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
    A 5x5x5 block of cubes. Cube (i, j, k) turns about its diagonal (1, 1, 1) by +angle when
    i + j + k is even and by -angle when it is odd. `spacing` finds the distance at which a
    left-turned and a right-turned neighbour just touch, by the separating axis test: 1
    cube side at 0 degrees, 1.5 at 60. No other pair of cubes ever comes closer than that
    allows, so nothing overlaps at any angle.

    Each pixel follows SAMPLES rays through the glass in a Warp kernel: exact ray-box hits
    (stepping through the boxes between eight neighbouring centres), refraction, total
    internal reflection, and absorption by the colour of each cube. Where two cubes touch,
    the ray goes straight on, as it would in glass pressed together, so the shut block is
    clear and every opening crack shows up as a mirror. The light is a warm panel behind
    the block, a soft box above and a cool strip, all turning with the camera, plus a faint
    glow in the glass itself.

    The camera goes round, flies in along one of the straight tunnels of the open lattice,
    makes a quarter turn where three tunnels cross and backs out along another.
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
