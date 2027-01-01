"""
One Room, Mirrored Forever

Twelve walls, one glowing lamp, nothing else. Then the walls turn into mirrors, and a single
room becomes an endless honeycomb of rooms. You float straight through the glass into the
reflection, and it is the same room again.

The room is a dodecahedron, a solid with twelve five-sided faces. In ordinary space its
walls meet at about 116.6°, so copies of it can never be packed together without leaving gaps.

This one lives in hyperbolic space, a curved space where big shapes have sharper corners.
Make the dodecahedron just large enough and its walls meet at exactly 90°. Now four rooms
fit round every edge and eight round every corner, for ever, and the mirrors line up
perfectly. The picture follows light along the straight lines of that space.

Listen: an ambient chord that opens out as the walls turn into mirrors.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#hyperbolicgeometry #dodecahedron #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import warp as wp
from scipy.interpolate import CubicSpline, PchipInterpolator

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import Canvas, unit
from common.video import FPS, HEIGHT, WIDTH, frame_count, render_frames, smoothstep

HOOK = "One room,\nmirrored forever"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 5.6
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 5  # rays per pixel
BOUNCES = 18

# --- The room ---------------------------------------------------------------------
PHI = (1 + math.sqrt(5)) / 2
SCALE = 1 / math.sqrt(1 - 1 / math.sqrt(5))
TIME = SCALE / 5**0.25
INRADIUS = math.asinh(TIME)  # from the middle of the room to a wall: 0.81
TUBE = 0.017  # radius of a neon edge
BALL = 0.12  # radius of the lamp in the middle
# Linear RGB. The 30 edges fall into five sets of six; every wall has one edge of each.
NEON = (
    (1.00, 0.30, 0.05),
    (0.08, 0.50, 1.00),
    (1.00, 0.16, 0.10),
    (0.05, 0.72, 0.95),
    (0.22, 0.26, 1.00),
)

# --- The story (seconds) ----------------------------------------------------------
MIRRORS_ON = (1.1, 4.0)
MIRRORS_OFF = (10.6, 13.9)
DARK, BRIGHT = 0.05, 0.90  # reflectance of the walls before and after
LENS = 0.95  # tan(half the vertical field of view)
# (seconds, distance along the axis in units of INRADIUS, sideways x, sideways y).
# Walls are crossed at 1 and 3, lamps passed at 0, 2 and 4; 4 is the start again.
FLIGHT = (
    (0.0, -0.44, 0.16, 0.30),
    (2.5, -0.02, 0.34, 0.20),
    (5.2, 1.00, 0.10, -0.06),
    (7.7, 2.00, -0.30, -0.24),
    (10.2, 2.96, -0.06, 0.08),
    (12.6, 3.36, 0.06, 0.24),
    (15.0, 3.56, 0.16, 0.30),
)
# (seconds, turn right, turn up, roll), degrees away from the axis of the flight
AIM = (
    (0.0, -14.0, -20.0, -44.0),
    (2.5, -12.0, -10.0, -36.0),
    (5.2, -14.0, -8.0, -26.0),
    (7.7, 6.0, 8.0, -22.0),
    (10.2, 8.0, 2.0, -34.0),
    (12.6, -4.0, -12.0, -44.0),
    (15.0, -14.0, -20.0, -44.0),
)


walls12 = wp.types.vector(length=12, dtype=wp.float32)


# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {
    "neon": ("minor", 50, "pad", "choir"),
    "endless": ("dorian", 45, "choir", "choir"),
}
SOUND = "neon"
CHORDS = (  # (start, length in seconds, scale degrees)
    (12.8, 3.6, (0, 4, 7)),
    (1.2, 4.2, (-2, 2, 4, 8)),
    (5.6, 3.6, (-3, 1, 5, 9)),
    (9.4, 3.2, (-4, 0, 4, 8)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_BRIGHT = ((0.3, 0.1), (4, 1), (6, 0.7), (8.5, 0.95), (10.6, 0.8), (13.6, 0.1))
SOUND_SHIMMER = ((0.6, 0.05), (4, 0.8), (5.2, 1), (7.5, 0.4), (10.3, 0.9), (13.4, 0.05))
SOUND_WEIGHT = ((0.5, 0.3), (5.2, 0.9), (8, 0.4), (10.4, 0.9), (13.5, 0.3))


@wp.struct
class Room:
    lens: float
    mirror: float  # reflectance of the ten side walls
    ahead: float  # and of the two the camera flies through: exactly 1 when it does
    front: int  # indices of those two
    back: int
    tube: float
    ball: float
    fog: float  # how fast the neon fades with distance
    lamp_fog: float  # and the lamps, which carry further
    glow: float


@wp.func
def lorentz(a: wp.vec4, b: wp.vec4):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] - a[3] * b[3]


@wp.func
def arcosh(x: float):
    return wp.log(x + wp.sqrt(wp.max(x * x - 1.0, 0.0)))


@wp.func
def neon(r: float, w: float, pixel: float):
    """
    (solid part, halo, white-hot middle) of a glowing tube of radius w seen at distance r from its axis.
    Thinner than a pixel, it keeps a pixel's width and dims instead.
    """
    wide = wp.sqrt(w * w + pixel * pixel)
    x = r / wide
    core = wp.exp(-x * x * x * x * 0.6) * w / wide
    halo = wp.exp(-r * 8.0) * 0.050 + wp.exp(-r * 26.0) * 0.16
    white = wp.exp(-x * x * 5.0)
    return wp.vec3(core, halo, white)


@wp.kernel(module="unique")
def room_kernel(
    image: wp.array2d(dtype=wp.vec3),
    frame: wp.array(dtype=wp.vec4),
    walls: wp.array(dtype=wp.vec4),
    edges: wp.array(dtype=wp.vec2i),
    colours: wp.array(dtype=wp.vec3),
    room: Room,
    samples: int,
    bounces: int,
):
    """Straight lines of hyperbolic space bouncing between twelve mirrors."""
    y, x = wp.tid()
    half = 0.5 * float(image.shape[0])
    total = wp.vec3(0.0, 0.0, 0.0)
    haze = wp.vec3(0.006, 0.013, 0.040)
    lamp = wp.vec3(1.0, 0.62, 0.26)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        px = (float(x) + u - 0.5 * float(image.shape[1])) / half * room.lens
        py = (half - float(y) - v) / half * room.lens
        size = 1.0 / wp.sqrt(1.0 + px * px + py * py)
        o = frame[0]
        d = (frame[1] + px * frame[2] + py * frame[3]) * size
        pixel = room.lens / half * size
        through = float(1.0)
        gone = float(0.0)
        out = wp.vec3(0.0, 0.0, 0.0)
        last = int(-1)
        for _ in range(bounces):
            # the wall ahead
            best = float(1e9)
            wall = int(-1)
            for i in range(12):
                toward = lorentz(d, walls[i])
                if i != last and toward > 1e-6:
                    t = -lorentz(o, walls[i]) / toward
                    if t > -1e-4 and t < best:
                        best = t
                        wall = i
            if wall < 0 or best >= 0.99999:
                break
            best = wp.max(best, 0.0)
            length = 0.5 * wp.log((1.0 + best) / (1.0 - best))
            c = 1.0 / wp.sqrt(1.0 - best * best)
            s = best * c
            n = walls[wall]

            # the lamp in the middle: a ball of glass round a flame. Near, rays hit it and
            # bounce off its skin; far away it is softened over a pixel instead.
            lit = float(0.0)
            stop = float(1e9)
            bounce_off = float(0.0)
            near_ball = -d[3] / o[3]
            low = wp.sqrt(wp.max(o[3] * o[3] - d[3] * d[3], 1.0))
            miss = arcosh(low)
            if near_ball > 0.0 and near_ball < best:
                at = 0.5 * wp.log((1.0 + near_ball) / (1.0 - near_ball))
                foot = wp.sinh(wp.min(gone + at, 9.0)) * pixel
                clear = wp.clamp(room.ball / (10.0 * foot) - 1.0, 0.0, 1.0)
                small = wp.min(1.0, room.ball / foot)
                lit = (
                    wp.clamp(0.5 + (room.ball - miss) / (1.2 * foot), 0.0, 1.0)
                    * small
                    * small
                )
                if clear > 0.0:
                    lit = 0.0
                    if miss < room.ball:
                        lit = 1.0
                stop = at
                depth = wp.exp(-room.lamp_fog * (gone + at))
                rim = wp.min(miss / room.ball, 1.0)
                face = wp.sqrt(1.0 - rim * rim)
                heart = wp.exp(-rim * rim * 5.0)
                skin = wp.vec3(0.80, 0.17, 0.025) * (0.12 + 0.88 * face * face)
                skin += wp.vec3(1.6, 0.95, 0.42) * heart * heart * 1.5
                out += through * depth * lit * skin * room.glow
                if lit > 0.5 and clear > 0.0:
                    bounce_off = (0.04 + 0.7 * wp.pow(1.0 - face, 3.0)) * clear
                    stop = wp.max(
                        at - arcosh(wp.max(wp.cosh(room.ball) / low, 1.0)), 0.0
                    )

            # its glow in the air, added up along this stretch of the ray
            turn = 0.5 * wp.log((1.0 + near_ball) / (1.0 - near_ball))
            air = wp.pow(low, -24.0) * 0.5
            air = air * (wp.tanh(4.2 * (length - turn)) + wp.tanh(4.2 * turn))
            depth = wp.exp(-room.lamp_fog * (gone + wp.clamp(turn, 0.0, length)))
            out += through * depth * lamp * 0.09 * air * (1.0 - lit) * room.glow

            # the thirty neon edges: closest approach of the ray, in closed form
            f = float(1.0)
            rho = room.mirror
            if wall == room.front or wall == room.back:
                rho = room.ahead
            facing = wp.clamp(lorentz(c * d + s * o, n), 0.0, 1.0)
            glance = wp.pow(1.0 - facing, 5.0)
            rho = rho + (1.0 - rho) * glance * 0.8
            solid = float(0.0)
            shine = wp.vec3(0.0, 0.0, 0.0)
            pa = walls12()
            pb = walls12()
            for i in range(12):
                pa[i] = lorentz(o, walls[i])
                pb[i] = lorentz(d, walls[i])
            count = edges.shape[0]
            reach = float(0.55)  # beyond this the halo of a tube is too faint to see
            if gone > 2.5:
                reach = 0.12
            if gone > 6.0:
                count = 0
            for e in range(count):
                i = edges[e][0]
                j = edges[e][1]
                a1 = pa[i]
                a2 = pa[j]
                b1 = pb[i]
                b2 = pb[j]
                a = a1 * a1 + a2 * a2
                b = a1 * b1 + a2 * b2
                g = b1 * b1 + b2 * b2
                mid = 0.5 * (a + g)
                root = wp.sqrt(wp.max(mid * mid - b * b, 0.0))
                # tanh(2t) = -b / mid  ->  tanh(t)
                tt = -b / (mid + root)
                if tt <= 0.0:
                    continue
                r2 = 0.5 * (a - g) + root
                share = float(1.0)
                at = length
                if tt < best:
                    at = 0.5 * wp.log((1.0 + tt) / (1.0 - tt))
                else:
                    # half sunk in a wall that doesn't mirror, it still shows
                    share = 1.0 - rho
                    h1 = c * a1 + s * b1
                    h2 = c * a2 + s * b2
                    r2 = h1 * h1 + h2 * h2
                if r2 > reach or share < 0.001:
                    continue
                if at > stop:
                    share = share * (1.0 - lit)
                r = wp.sqrt(wp.max(r2, 0.0))
                foot = 0.75 * wp.sinh(wp.min(gone + at, 9.0)) * pixel
                part = neon(r, room.tube, foot)
                depth = wp.exp(-room.fog * (gone + at))
                tint = colours[e] + wp.vec3(0.75, 0.62, 0.60) * part[2] * part[2]
                shine += share * depth * (tint * 2.7 * part[0] + colours[e] * part[1])
                solid = wp.max(solid, part[0] * share)
            out += through * shine

            if bounce_off > 0.0:  # off the ball and on
                p = wp.cosh(stop) * o + wp.sinh(stop) * d
                d = wp.sinh(stop) * o + wp.cosh(stop) * d
                o = p
                n = (wp.cosh(room.ball) * p - wp.vec4(0.0, 0.0, 0.0, 1.0)) / wp.sinh(
                    room.ball
                )
                d = d - 2.0 * lorentz(d, n) * n
                gone += stop
                through = through * bounce_off * (1.0 - 0.95 * solid)
                last = -1
                continue

            # the wall itself: dark glass, faintly lit by the lamp and its edges
            p = c * o + s * d
            d = s * o + c * d
            o = p
            gone += length
            through = through * (1.0 - lit) * (1.0 - 0.95 * solid)
            f = wp.exp(-room.fog * gone)
            away = arcosh(wp.max(o[3], 1.0))
            slant = 0.899 / wp.sinh(wp.max(away, 0.3))
            glass = wp.vec3(0.006, 0.012, 0.032) * (0.5 + 0.5 * facing)
            glass += lamp * 0.022 * slant * slant * slant * room.glow
            out += through * f * (1.0 - rho) * glass
            through = through * rho
            if through * wp.exp(-room.lamp_fog * gone) < 0.012:
                break
            d = d - 2.0 * lorentz(d, n) * n
            # float error must not push the ray off the hyperboloid
            o = o / wp.sqrt(wp.max(-lorentz(o, o), 1e-6))
            d = d + lorentz(d, o) * o
            d = d / wp.sqrt(wp.max(lorentz(d, d), 1e-6))
            last = wall
        out += haze * (1.0 - wp.exp(-0.35 * wp.min(gone, 6.0)))
        total += wp.min(out, wp.vec3(3.0, 3.0, 3.0))
    image[y, x] = total / float(samples)


def dodecahedron():
    """
    The twelve walls of the right-angled dodecahedron of hyperbolic space, as spacelike
    unit vectors (x, y, z | time). Two walls meet exactly when their product is 0.
    """
    u = []
    for a in (-1, 1):
        for b in (-PHI, PHI):
            u += [(0, a, b), (a, b, 0), (b, 0, a)]
    u = np.array([unit(v) for v in u])
    return np.concatenate([SCALE * u, np.full((12, 1), TIME)], 1)


METRIC = np.array([1.0, 1.0, 1.0, -1.0])


def edge_list(walls):
    """Pairs of walls that meet, and the colour of each edge: one of five orthogonal sets."""
    gram = (walls * METRIC) @ walls.T
    pairs = [(i, j) for i in range(12) for j in range(i) if abs(gram[i, j]) < 1e-9]
    assert len(pairs) == 30
    middle = np.array([unit(walls[i, :3] + walls[j, :3]) for i, j in pairs])
    near = np.abs(middle @ middle.T)
    sets = -np.ones(30, int)
    for e in range(30):
        if sets[e] < 0:
            sets[(near[e] < 1e-9) | (near[e] > 1 - 1e-9)] = sets.max() + 1
    assert sorted(np.bincount(sets)) == [6] * 5
    return np.array(pairs), sets


def boost(way, distance):
    """The translation of hyperbolic space by `distance` along the unit vector `way`."""
    m = np.eye(4)
    m[:3, :3] += (math.cosh(distance) - 1) * np.outer(way, way)
    m[:3, 3] = m[3, :3] = math.sinh(distance) * way
    m[3, 3] = math.cosh(distance)
    return m


def ease(t, span):
    return float(smoothstep((t - span[0]) / (span[1] - span[0])))


class Scene:
    def __init__(self):
        self.canvas = Canvas()
        self.walls = dodecahedron()
        pairs, sets = edge_list(self.walls)
        where = self.canvas.device
        as_array = lambda a, kind: wp.array(a, dtype=kind, device=where)
        self.warp_walls = as_array(self.walls.astype(np.float32), wp.vec4)
        self.warp_edges = as_array(pairs.astype(np.int32), wp.vec2i)
        self.warp_colours = as_array(np.array(NEON, np.float32)[sets], wp.vec3)
        # the flight runs along the line through the middles of two opposite walls
        self.axis = unit(self.walls[0, :3])
        ahead = self.walls[:, :3] @ self.axis
        self.front, self.back = int(ahead.argmax()), int(ahead.argmin())
        self.across = unit(np.cross(self.axis, (0.1, 0.0, 1.0)))
        self.above = np.cross(self.across, self.axis)
        flight = np.array(FLIGHT)
        # progress along the axis is periodic once the steady part is taken out
        steady = 4 / DURATION
        along = flight[:, 1] - steady * flight[:, 0]
        along[-1] = along[0]
        spline = CubicSpline(flight[:, 0], along, bc_type="periodic")
        self.along = lambda t: INRADIUS * (spline(t) + steady * t)
        self.side = CubicSpline(flight[:, 0], flight[:, 2:], bc_type="periodic")
        aim = np.array(AIM)
        self.aim = CubicSpline(aim[:, 0], np.radians(aim[:, 1:]), bc_type="periodic")

    def frame(self, t):
        """
        The camera (place, forward, right, up), carried back into the one real room by
        reflections. Every room is a mirror image of it, so the picture doesn't change.
        """
        side = self.side(t)
        turn, rise, roll = self.aim(t)
        f = (
            math.cos(rise) * (math.cos(turn) * self.axis + math.sin(turn) * self.across)
            + math.sin(rise) * self.above
        )
        right = math.cos(turn) * self.across - math.sin(turn) * self.axis
        up = np.cross(right, f)
        right, up = (
            math.cos(roll) * right + math.sin(roll) * up,
            math.cos(roll) * up - math.sin(roll) * right,
        )
        rows = np.array([(0, 0, 0, 1), (*f, 0), (*right, 0), (*up, 0)], float)
        off = side[0] * self.across + side[1] * self.above
        far = np.linalg.norm(off)
        move = boost(self.axis, self.along(t)) @ boost(off / far, far)
        rows = rows @ move.T
        for _ in range(12):
            out = (rows[0] * METRIC) @ self.walls.T
            if out.max() <= 0:
                break
            n = self.walls[out.argmax()]
            rows = rows - 2 * np.outer((rows * METRIC) @ n, n)
        return rows

    def mirror(self, t):
        return ease(t, MIRRORS_ON) * (1 - ease(t, MIRRORS_OFF))

    def room(self, t):
        on = self.mirror(t)
        room = Room()
        room.lens = LENS
        room.mirror = DARK + (BRIGHT - DARK) * on
        room.ahead = DARK + (1 - DARK) * min(1.0, on)
        room.front, room.back = self.front, self.back
        room.tube, room.ball = TUBE, BALL
        room.fog = 0.80
        room.lamp_fog = 0.50
        room.glow = 1.0
        return room

    def render(self, t, seed=0):
        self.canvas.draw(
            room_kernel,
            wp.array(
                self.frame(t).astype(np.float32),
                dtype=wp.vec4,
                device=self.canvas.device,
            ),
            self.warp_walls,
            self.warp_edges,
            self.warp_colours,
            self.room(t),
            SAMPLES,
            BOUNCES,
        )
        return self.canvas.finish(seed, bloom=0.22)


def soundtrack(sound, rng):
    """
    Ambient loop. The sound opens as the walls turn to mirrors and closes as they fade.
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
    The regular dodecahedron of hyperbolic space with dihedral angles of 90 degrees, in the
    hyperboloid model: points and directions are 4-vectors with the product
    xx' + yy' + zz' - tt', walls are spacelike unit vectors, and two walls meet when their
    product is 0. Its mirror images tile the space as the order-4 dodecahedral honeycomb.

    Each pixel follows SAMPLES geodesics that bounce between the walls. The closest approach
    of a geodesic to each of the 30 edges, and to the ball in the middle, has a closed form,
    so the neon tubes are exact at any depth. A tube or lamp thinner than a pixel keeps the
    width of a pixel and dims in proportion, and light fades with distance, so the far rooms
    melt into haze instead of flickering.

    The camera drifts along the line through the middles of two opposite walls and crosses
    two of them. Reflections carry it back into the real room after each crossing; those two
    walls reflect everything while it happens, so nothing jumps. Two mirror images on is a
    plain translation of the honeycomb, so the picture at DURATION is the picture at 0.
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
