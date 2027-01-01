"""
This Triangle Can't Exist. Here It Is.

Follow the bars of this impossible triangle with your eyes. Each one meets the next at a
right angle, and three right angles can't close a triangle. Yet there it is, in solid brass.

Keep watching as it turns. It was never a triangle: it's three straight bars, joined end to
end, with a wide gap between the first and the last. From exactly one direction the two loose
ends line up, and your brain closes the gap for you, every time.

The Swedish artist Oscar Reutersvärd drew an impossible triangle in 1934. Lionel and Roger
Penrose, father and son, made it famous in 1958, and it is now called the Penrose triangle.
In 1968 the psychologist Richard Gregory published photographs of a real wooden one.

Listen: an ambient chord that feels at home only while the triangle looks whole.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#penrosetriangle #opticalillusion #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import warp as wp

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import Canvas, unit
from common.video import FPS, HEIGHT, WIDTH, frame_count, render_frames

HOOK = "This triangle\ncan't exist"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 0.4
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 16  # rays per pixel

# --- The object: bars along x, y and z, end to end, seen along (1, 1, 1) ----------------
SIZE = 2.0  # length of a side, between the middles of the corners
THICK = 0.21  # half the thickness of a bar
BEVEL = 0.014  # width of the polished edges

# --- The turn -----------------------------------------------------------------------------
TURN = (0.9, 14.45)  # seconds: it holds still, as a triangle, outside this span
RAMPS = (2.6, 3.0)  # seconds: to reach full speed, and to settle
MARGIN = 0.80  # the widest the object gets, as a fraction of the frame's width
CENTRE_Y = 885  # px, the middle of the object
LIGHT_TURNS = (
    4 / 3
)  # of the three travelling lights per loop; thirds of a turn close it


# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {
    "gold": ("major", 53, "pad", "choir"),
    "riddle": ("lydian", 48, "strings", "choir"),
}
SOUND = "gold"
CHORDS = (  # (start, length in seconds, scale degrees)
    (13.4, 3.4, (0, 4, 7, 9)),
    (1.8, 4.0, (1, 4, 6, 10)),
    (6.2, 3.4, (-2, 2, 5, 8)),
    (10.0, 3.0, (-3, 1, 4, 8)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_BRIGHT = ((0.2, 0.9), (2.6, 0.3), (7.5, 0.65), (11.5, 0.35), (14.5, 1))
SOUND_SHIMMER = ((0.3, 0.9), (2.2, 0.1), (7.5, 0.35), (12, 0.1), (14.6, 1))
SOUND_WEIGHT = ((0.3, 0.2), (4, 0.7), (9, 0.7), (14.4, 0.2))


@wp.struct
class Shot:
    eye: wp.vec3
    forward: wp.vec3
    right: wp.vec3
    up: wp.vec3
    scale: float  # scene units per pixel
    middle: float  # px, the row that looks at the middle of the object
    sweep: float  # angle of the travelling light around the line of sight
    closed: float  # 1 while the trick holds, 0 once the object has turned away


@wp.func
def bar_middle(k: int):
    half = 0.5 * SIZE
    if k == 0:
        return wp.vec3(half, 0.0, 0.0)
    if k == 1:
        return wp.vec3(SIZE, half, 0.0)
    return wp.vec3(SIZE, SIZE, half)


@wp.func
def bar_half(k: int):
    long = 0.5 * SIZE + THICK
    if k == 0:
        return wp.vec3(long, THICK, THICK)
    if k == 1:
        return wp.vec3(THICK, long, THICK)
    return wp.vec3(THICK, THICK, long)


@wp.func
def beyond_cut(p: wp.vec3):
    """
    Height above the slanted cut that ends the third bar. The cut contains the line of
    sight (1, 1, 1) and the x axis, so from the one right place it is seen edge on and
    lies exactly along the lower edge of the first bar, far behind it.
    """
    return ((p[2] - SIZE) - (p[1] - SIZE) + 2.0 * THICK) * 0.70710678


@wp.func
def inside(p: wp.vec3, skip: int):
    """Is the point inside a bar other than `skip`?"""
    for k in range(3):
        if k == skip:
            continue
        q = p - bar_middle(k)
        h = bar_half(k)
        if wp.abs(q[0]) < h[0] and wp.abs(q[1]) < h[1] and wp.abs(q[2]) < h[2]:
            if k < 2 or beyond_cut(p) < 0.0:
                return True
    return False


@wp.func
def solid(p: wp.vec3, closed: float):
    """
    Distance to the object, used only for the darkening in corners. While the triangle looks
    closed, the corner where the loose ends seem to meet darkens like the two real ones.
    """
    d = float(1e3)
    for k in range(4):
        q = p - bar_middle(k % 3)
        h = bar_half(k % 3)
        if k == 3:
            q = q - wp.vec3(SIZE, SIZE, SIZE)
        a = wp.vec3(wp.abs(q[0]) - h[0], wp.abs(q[1]) - h[1], wp.abs(q[2]) - h[2])
        b = wp.length(wp.vec3(wp.max(a[0], 0.0), wp.max(a[1], 0.0), wp.max(a[2], 0.0)))
        b += wp.min(wp.max(a[0], wp.max(a[1], a[2])), 0.0)
        if k == 2:
            b = wp.max(b, beyond_cut(p))
        if k == 3:
            b += 2.0 * (1.0 - closed)
        d = wp.min(d, b)
    return d


@wp.func
def strike(o: wp.vec3, d: wp.vec3):
    """
    Exact first hit of a ray with the three bars: (distance, bar, face). Faces 0 1 2 are
    square to x y z, face 3 is the slanted cut. Distance -1 means a miss.
    """
    best = float(1e6)
    which = float(-1.0)
    face = float(0.0)
    for k in range(3):
        q = o - bar_middle(k)
        h = bar_half(k)
        near = float(-1e6)
        far = float(1e6)
        side = float(0.0)
        for a in range(3):
            g = d[a]
            if wp.abs(g) < 1e-9:
                g = 1e-9
            t0 = (-wp.sign(g) * h[a] - q[a]) / g
            t1 = (wp.sign(g) * h[a] - q[a]) / g
            if t0 > near:
                near = t0
                side = float(a)
            far = wp.min(far, t1)
        if k == 2:
            above = beyond_cut(o)
            rate = (d[2] - d[1]) * 0.70710678
            if wp.abs(rate) < 1e-6:
                if above > 0.0:
                    far = -1e6
            elif rate < 0.0:
                t0 = -above / rate
                if t0 > near:
                    near = t0
                    side = 3.0
            else:
                far = wp.min(far, -above / rate)
        if near < far and near > 0.0 and near < best:
            best = near
            which = float(k)
            face = side
    if which < 0.0:
        return wp.vec3(-1.0, 0.0, 0.0)
    return wp.vec3(best, which, face)


@wp.func
def axis(a: int):
    if a == 0:
        return wp.vec3(1.0, 0.0, 0.0)
    if a == 1:
        return wp.vec3(0.0, 1.0, 0.0)
    return wp.vec3(0.0, 0.0, 1.0)


@wp.func
def polished(p: wp.vec3, n: wp.vec3, k: int, face: int, closed: float):
    """The normal, rounded over along the real edges and nowhere else."""
    out = n
    if face == 3:
        return n
    q = p - bar_middle(k)
    h = bar_half(k)
    for a in range(3):
        if a == face:
            continue
        s = wp.sign(q[a])
        m = h[a] - s * q[a]
        if m < BEVEL and not inside(p + (m + 0.02) * s * axis(a) - 0.02 * n, k):
            r = 1.0 - m / BEVEL
            # in the closed triangle this stretch of edge would be inside the corner
            if k == 0 and a == 2 and s < 0.0 and p[0] < THICK:
                r = r * (1.0 - closed)
            out += s * r * (0.35 + 0.65 * r) * axis(a)
    if k == 2:
        m = -beyond_cut(p)
        if m < BEVEL:
            r = (1.0 - m / BEVEL) * (1.0 - closed)
            out += 0.7 * r * wp.vec3(0.0, -0.7071, 0.7071)
    # hand polishing: a very slight waviness that repeats every SIZE, so that it also
    # matches where the loose ends line up
    w = 3.14159265 * 2.0 / SIZE
    out += 0.010 * wp.vec3(
        wp.sin(w * (p[1] + 2.0 * p[2])),
        wp.sin(w * (p[2] - p[0]) + 1.0),
        wp.sin(w * (2.0 * p[0] + p[1]) + 2.0),
    )
    return wp.normalize(out)


@wp.func
def lamp(angle: float, centre: float, half: float, soft: float):
    """A soft-edged card, `half` radians either side of `centre` around the line of sight."""
    x = angle - centre
    x = x - 6.2831853 * wp.floor(x / 6.2831853 + 0.5)
    x = wp.abs(x)
    return 1.0 - wp.smoothstep(half - soft, half + soft, x)


@wp.func
def room(r: wp.vec3, sweep: float, blur: float):
    """
    What the brass reflects, in the camera's frame (x right, y up, z to the viewer): a big
    card up on the left, a lower one on the right, dark gaps between them, and three tall
    lights that walk round the line of sight, one for each face of the triangle.
    """
    angle = wp.atan2(r[1], r[0])
    flat = wp.sqrt(r[0] * r[0] + r[1] * r[1])
    ring = wp.smoothstep(0.10, 0.75, flat)
    out = wp.vec3(0.075, 0.066, 0.055) * (1.0 + 0.8 * r[1])
    out += wp.vec3(1.0, 0.95, 0.84) * 0.62 * lamp(angle, 2.50, 0.50, 0.55 + blur) * ring
    out += wp.vec3(1.0, 0.86, 0.64) * 0.42 * lamp(angle, 0.50, 0.42, 0.50 + blur) * ring
    out += wp.vec3(1.0, 0.74, 0.50) * 0.15 * lamp(angle, 4.70, 0.50, 0.55 + blur) * ring
    for i in range(3):
        at = sweep + 2.0943951 * float(i)
        walk = lamp(angle, at, 0.13, 0.05 + blur)
        walk += 0.55 * lamp(angle, at + 0.27, 0.022, 0.025 + 0.6 * blur)
        # strongest high up, where the lamps of a studio would be
        out += (
            wp.vec3(1.0, 0.95, 0.86) * (0.62 + 0.42 * r[1] - 0.10 * r[0]) * walk * ring
        )
    # facing the camera: a wide dim card, so that no face goes black
    front = wp.smoothstep(0.35, 1.0, r[2])
    out += wp.vec3(0.90, 0.80, 0.66) * 0.66 * front * (0.55 + 0.9 * r[1] + 0.35 * r[0])
    return wp.vec3(wp.max(out[0], 0.0), wp.max(out[1], 0.0), wp.max(out[2], 0.0))


@wp.func
def to_camera(v: wp.vec3, shot: Shot):
    return wp.vec3(wp.dot(v, shot.right), wp.dot(v, shot.up), -wp.dot(v, shot.forward))


@wp.kernel(module="unique")
def shade(image: wp.array2d(dtype=wp.vec3), shot: Shot, samples: int):
    row, column = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    total = wp.vec3(0.0, 0.0, 0.0)
    brass = wp.vec3(1.0, 0.70, 0.27)
    white = wp.vec3(1.0, 1.0, 1.0)
    for i in range(samples):
        u = (float(i) + 0.5) / float(samples)
        v = 0.6180340 * float(i) + 0.37
        v = v - wp.floor(v)
        sx = (float(column) + u - 0.5 * width) * shot.scale
        sy = (shot.middle - float(row) - v) * shot.scale
        o = shot.eye + sx * shot.right + sy * shot.up
        d = shot.forward
        gx = (float(column) + u) / width - 0.5
        gy = (shot.middle - float(row) - v) / height
        away = wp.exp(-5.5 * (gx * gx * 0.55 + gy * gy))
        back = wp.vec3(0.0075, 0.021, 0.034) * (0.30 + 1.15 * away)
        through = white
        out = wp.vec3(0.0, 0.0, 0.0)
        for bounce in range(4):
            hit = strike(o, d)
            if hit[0] < 0.0:
                if bounce == 0:
                    out = back
                break
            p = o + hit[0] * d
            k = int(hit[1])
            face = int(hit[2])
            n = wp.vec3(0.0, -0.70710678, 0.70710678)
            if face < 3:
                n = -wp.sign(d[face]) * axis(face)
            flat = n
            n = polished(p, n, k, face, shot.closed)
            look = wp.max(-wp.dot(n, d), 0.12)
            open_ = float(1.0)
            reach = float(0.035)
            for _ in range(5):
                gap = solid(p + reach * flat, shot.closed)
                open_ -= 0.15 * wp.max(reach - gap, 0.0) / reach
                reach = reach * 1.9
            open_ = wp.max(open_, 0.08)
            glance = wp.pow(1.0 - look, 5.0)
            tint = brass + (white - brass) * glance
            r = wp.normalize(d + 2.0 * look * n)
            # parallel rays would make every flat face one flat colour; bend them by the
            # place on screen (and only that), as lamps a few metres away would
            c = to_camera(r, shot)
            q = p - shot.eye
            c = wp.normalize(
                c + 0.48 * wp.vec3(wp.dot(q, shot.right), wp.dot(q, shot.up), 0.0)
            )
            through = wp.cw_mul(through, tint)
            soft = room(c, shot.sweep, 0.45)
            out += wp.cw_mul(through, soft) * 0.30 * open_
            start = p + 1e-4 * flat
            if wp.dot(r, flat) < 0.02:
                r = wp.normalize(r + (0.02 - wp.dot(r, flat)) * flat)
            next = strike(start, r)
            through = through * (0.85 * (0.35 + 0.65 * open_))
            if next[0] < 0.0 or bounce == 3:
                out += wp.cw_mul(through, room(c, shot.sweep, 0.0))
                break
            o = start
            d = r
        total += wp.min(out, wp.vec3(4.0, 4.0, 4.0))
    image[row, column] = total / float(samples)


def turned(t):
    """Angle in degrees, 0..360: still, a smooth start, steady, a long settling, still."""
    start, end = TURN
    up, down = RAMPS
    x = np.clip(t, start, end)

    def ramp(s):  # integral of a smoothstep that lasts one unit
        s = np.clip(s, 0, None)
        return np.where(s < 1, s**3 - 0.5 * s**4, s - 0.5)

    length = (end - start) - 0.5 * (up + down)
    gone = up * ramp((x - start) / up)
    left = down * ramp((end - x) / down)
    # both halves describe the same steady stretch; join them in its middle
    joint = 0.5 * (start + up + end - down)
    return 360 * np.where(x < joint, gone, length - left) / length


class Scene:
    def __init__(self):
        self.canvas = Canvas(WIDTH, HEIGHT)
        corners = []
        for lo, hi in (
            ((0, 0, 0), (SIZE, 0, 0)),
            ((SIZE, 0, 0), (SIZE, SIZE, 0)),
            ((SIZE, SIZE, 0), (SIZE, SIZE, SIZE - 2 * THICK)),
        ):
            for i in range(8):
                corners.append(
                    [(hi[a] + THICK if i >> a & 1 else lo[a] - THICK) for a in range(3)]
                )
        self.corners = np.array(corners)
        # Framing, as smooth functions of the angle: when the angle rests, so do they.
        angles = np.arange(0, 360, 1.0)
        boxes = []
        for angle in angles:
            _, right, up = self.axes(angle)
            x, y = self.corners @ right, self.corners @ up
            boxes.append((x.min(), x.max(), y.min(), y.max()))
        boxes = np.array(boxes)
        x0, x1, y0, y1 = boxes.T
        size = np.maximum((x1 - x0) / (MARGIN * WIDTH), (y1 - y0) / (0.47 * HEIGHT))
        self.scales = self.smooth(size)
        self.middles = [self.smooth(0.5 * (x0 + x1)), self.smooth(0.5 * (y0 + y1))]

    @staticmethod
    def smooth(values, keep=5):
        """Keep the slowest few waves of a function of the angle."""
        waves = np.fft.rfft(values)
        k = np.arange(len(waves))
        return (waves * np.exp(-((k / keep) ** 2)), len(values))

    @staticmethod
    def at(smooth, angle):
        waves, count = smooth
        k = np.arange(len(waves))
        weight = np.where((k == 0) | (k == count // 2), 1, 2) / count
        return float((weight * waves * np.exp(1j * k * np.radians(angle))).real.sum())

    @staticmethod
    def axes(angle):
        """Forward, right and up after turning by `angle` degrees about the upright axis."""
        a = math.radians(angle)
        away = 0.5 - 0.5 * math.cos(a)  # 0 where the triangle closes, 1 half way round
        azimuth = math.radians(45) + a
        height = math.asin(1 / math.sqrt(3)) - math.radians(17) * away
        forward = -np.array(
            [
                math.cos(height) * math.cos(azimuth),
                math.cos(height) * math.sin(azimuth),
                math.sin(height),
            ]
        )
        if angle % 360 == 0:
            forward = -np.ones(3) / math.sqrt(3)
        right = unit(np.cross(forward, (0, 0, 1)))
        above = np.cross(right, forward)
        roll = -math.radians(30) * (1 - away) ** 2
        c, s = math.cos(roll), math.sin(roll)
        return forward, c * right + s * above, c * above - s * right

    def shot(self, t):
        angle = float(turned(t)) % 360
        if angle > 359.9999:
            angle = 0.0
        forward, right, up = self.axes(angle)
        x, y = (self.at(m, angle) for m in self.middles)
        middle = x * right + y * up
        shot = Shot()
        centre = middle + forward * float(self.corners.mean(0) @ forward)
        shot.eye = wp.vec3(*(centre - 12 * forward))
        shot.forward = wp.vec3(*forward)
        shot.right, shot.up = wp.vec3(*right), wp.vec3(*up)
        shot.scale = self.at(self.scales, angle)
        shot.middle = float(CENTRE_Y)
        shot.sweep = -2 * math.pi * LIGHT_TURNS * t / DURATION + 2.42
        off = min(angle, 360 - angle)
        shot.closed = float(
            1 - np.clip(off / 14, 0, 1) ** 2 * (3 - 2 * np.clip(off / 14, 0, 1))
        )
        return shot

    def render(self, t, seed=0):
        self.canvas.draw(shade, self.shot(t), SAMPLES)
        return self.canvas.finish(seed, bloom=0.04)


def soundtrack(sound, rng):
    """
    Ambient loop. Home chord while the triangle looks whole, unsettled ones while it is open.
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
    Three square bars along x, y and z, joined end to end. Seen along (1, 1, 1) with parallel
    rays, the points (0, 0, 0) and (2, 2, 2) fall on the same pixel, so the loose ends look
    joined. The third bar ends in a slanted cut whose plane contains the line of sight: from
    that direction it is edge on, and it follows the lower edge of the first bar exactly.

    Everything is exact: rays meet the flat faces in closed form (no marching, so no halo or
    seam where near and far surfaces touch on screen), and shading depends only on a face's
    direction and its place on screen, never on its depth. Polished edges are rounded
    normals, left out along the join. Up to three mirror bounces between the bars.

    The object holds still for the first and last moments while a light walks round it, and
    turns once about the upright axis in between. The framing is a smooth function of the
    angle, so it rests whenever the object does. The light makes whole turns: it loops.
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
