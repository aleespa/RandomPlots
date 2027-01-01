"""
One Pull Folds the Whole Sheet

Origami that folds itself: this sheet of paper has 504 panels, and it opens and closes in one
single motion. Pull one corner and every crease moves together. You cannot fold only a part
of it.

It is called the Miura fold, after the Japanese astrophysicist Koryo Miura. The creases form
a grid of slanted parallelograms. Each panel stays perfectly flat and keeps its size. Only
the creases bend, so stiff material can fold this way too, and the sheet shrinks in both
directions at once.

That is useful in space, where a big surface has to travel in a small box. The Space Flyer
Unit, a Japanese satellite launched in 1995, carried an experimental array folded like this
and opened it in orbit.

Listen: an ambient chord that closes as the paper folds and opens when the paper opens.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#miurafold #origami #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import warp as wp
from scipy.interpolate import CubicSpline, PchipInterpolator

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import Canvas, View, backdrop, camera, noise3, primary, studio
from common.render3d import Studio, unit
from common.video import FPS, frame_count, render_frames

HOOK = "One pull folds\nthe whole sheet"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 1.3
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 16  # rays per pixel
GRID, SOFT = 16, 96  # soft light: points along each panel's side, and rays from each

COLUMNS, ROWS = 28, 18  # panels along x, which zigzags, and along y
LEAN = math.radians(66)  # the sharp angle of every parallelogram
PANEL = 0.2  # length of its sides, in scene units
THICK = 0.018  # of the paper, in panel sides
SWELL = 0.055  # most that the thickness may add to the height of a closed fold

# --- The story --------------------------------------------------------------------
# (seconds, fold in degrees): 0 is a flat sheet, 90 a closed block
FOLD = (
    (0.0, 17),
    (0.8, 40),
    (1.8, 62),
    (2.8, 76),
    (3.8, 84.5),
    (4.7, 88),
    (5.3, 88),
    (6.0, 84.5),
    (6.8, 76),
    (7.6, 66),
    (8.7, 55),
    (10.2, 16),
    (10.9, 12),
    (11.8, 58),
    (12.5, 82),
    (13.1, 86),
    (13.6, 78),
    (14.4, 15),
)
# (seconds, azimuth, elevation, distance, target x, y, z, roll, lens); angles in degrees
CAMERA = (
    (0.0, -14, 55, 10.2, 0.0, 0.1, 0.0, 0, 0.50),
    (2.2, -24, 51, 9.3, 0.0, 0.0, 0.0, 0, 0.50),
    (4.2, -38, 43, 7.4, 0.0, 0.0, 0.0, 0, 0.50),
    (6.0, -51, 34, 4.1, 0.0, 0.0, 0.0, 0, 0.50),
    (7.5, -60, 29, 2.5, 0.3, 0.2, 0.0, 6, 0.55),
    (8.6, -54, 15, 3.1, 0.4, 0.0, 0.0, 28, 0.54),
    (10.5, -30, -46, 11.6, 0.0, 0.1, 0.0, 12, 0.50),
    (12.0, -18, -40, 8.2, 0.0, 0.1, 0.0, 0, 0.50),
    (13.4, -12, 22, 7.4, 0.0, 0.1, 0.0, 0, 0.50),
)
# (seconds, azimuth, elevation) of the main light; its azimuth makes one turn per loop
SUN = (
    (0.0, 72, 28),
    (2.8, 62, 30),
    (5.0, 8, 46),
    (7.0, -50, 27),
    (8.6, -165, 19),
    (10.2, -318, -15),
    (12.0, -300, -13),
    (13.6, -292, 26),
)

# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {"sheet": ("mixolydian", 50, "pad", "pad")}
SOUND = "sheet"
CHORDS = (  # (start, length in seconds, scale degrees)
    (13.2, 4.2, (0, 4, 7, 9)),
    (3.0, 4.0, (-3, 1, 4, 8)),
    (6.6, 3.4, (-1, 3, 4, 8)),
    (9.2, 4.4, (-4, 0, 4, 9)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_BRIGHT = ((0.2, 1), (4.9, 0.1), (8.6, 0.5), (10.5, 1), (12.8, 0.3))
SOUND_SHIMMER = ((0.2, 0.7), (4.8, 0.05), (7.8, 0.8), (10.5, 1), (12.8, 0.2))
SOUND_WEIGHT = ((0.3, 0.2), (4.9, 1), (8.2, 0.4), (10.5, 0.15), (12.8, 0.8))


@wp.struct
class Paper:
    mesh: wp.uint64
    panels: int
    columns: int
    rows: int
    thick: float  # in scene units
    side: float
    low: wp.vec3  # colour of the outside at one corner
    high: wp.vec3  # and at the other
    inside: wp.vec3
    soak: wp.vec3  # the light that gets through one sheet
    dye: wp.vec3  # its tint in the shadow behind it


@wp.struct
class Spot:
    """A point of the paper: what a ray needs to know to light it."""

    n: wp.vec3  # towards the viewer, eased over the creases
    flat: wp.vec3  # the panel's own normal
    colour: wp.vec3
    x: float  # place within the panel
    y: float
    panel: (
        int  # its number, plus the number of panels on the inside; -1 on the cut edge
    )


@wp.func
def spot(paper: Paper, face: int, u: float, v: float, d: wp.vec3, foot: float):
    """Colour and normal where a ray going along d meets the paper."""
    m = wp.mesh_get(paper.mesh)
    a = m.points[m.indices[3 * face]]
    b = m.points[m.indices[3 * face + 1]]
    c = m.points[m.indices[3 * face + 2]]
    n = wp.normalize(wp.cross(b - a, c - a))
    w = 1.0 - u - v
    s = Spot()
    if wp.dot(n, d) > 0.0:
        n = -n
    s.flat = n
    s.n = n
    s.panel = -1
    count = 2 * paper.panels
    if face >= 2 * count:  # the cut edge of the sheet
        s.colour = wp.vec3(0.86, 0.66, 0.44)
        return s
    k = (face % count) // 2
    x = v + w
    y = w
    if face % 2 == 1:
        x = v
        y = v + w
    s.x = x
    s.y = y
    s.panel = face // 2
    i = k // paper.rows
    j = k % paper.rows
    # creases: the normal turns smoothly to the next panel's, and the worn fibres are lighter
    near_x = wp.min(x, 1.0 - x)
    near_y = wp.min(y, 1.0 - y)
    bend = 0.030
    bx = wp.clamp(near_x / bend, 0.0, 1.0)
    by = wp.clamp(near_y / bend, 0.0, 1.0)
    bx = bx * (2.0 - bx)
    by = by * (2.0 - by)
    s.n = wp.normalize(wp.vec3(n[0] * bx * by, n[1] * by, n[2]))
    px = (float(i) + x) / float(paper.columns)
    py = (float(j) + y) / float(paper.rows)
    if face < count:
        mix = wp.clamp(0.62 * px + 0.38 * py, 0.0, 1.0)
        s.colour = paper.low * (1.0 - mix) + paper.high * mix
    else:
        s.colour = paper.inside * (0.90 + 0.18 * px)
    worn = wp.exp(-near_x * near_x / 0.0009) + wp.exp(-near_y * near_y / 0.0009)
    s.colour = s.colour + wp.vec3(0.11, 0.075, 0.05) * wp.min(worn, 1.0)
    # the grain of the paper, gone before it gets finer than a pixel
    state = wp.rand_init(11)
    q = wp.vec3((float(i) + x) * 7.0, (float(j) + y) * 7.0, 0.5)
    fine = 1.0 - wp.clamp(foot / (0.05 * paper.side), 0.0, 1.0)
    cloud = wp.noise(state, q * 0.35)
    s.colour = s.colour * (1.0 + 0.10 * cloud)
    if fine > 0.0:
        grain = noise3(q * 2.3, state)
        fibre = wp.noise(state, wp.vec3(q[0] * 9.0, q[1] * 2.1, 3.0))
        s.colour = s.colour * (1.0 + fine * (0.11 * grain + 0.07 * fibre))
        tilt = wp.vec3(
            wp.noise(state, q * 5.1 + wp.vec3(0.0, 0.0, 9.0)),
            wp.noise(state, q * 5.1 + wp.vec3(0.0, 0.0, 19.0)),
            wp.noise(state, q * 5.1 + wp.vec3(0.0, 0.0, 29.0)),
        )
        s.n = wp.normalize(s.n + 0.09 * fine * tilt)
    return s


@wp.func
def sunlight(paper: Paper, p: wp.vec3, key: wp.vec3):
    """How much of the main light arrives at p: 1, or what soaks through one sheet."""
    got = wp.vec3(1.0, 1.0, 1.0)
    o = p
    for layer in range(3):
        hit = wp.mesh_query_ray(paper.mesh, o, key, 20.0)
        if not hit.result:
            return got
        if layer == 2:
            break
        across = wp.max(wp.abs(wp.dot(wp.normalize(hit.normal), key)), 0.12)
        got = wp.cw_mul(got, paper.dye) * wp.min(across * 1.6, 1.0)
        o = o + (hit.t + paper.thick / across + 0.002) * key
    return wp.vec3(0.0, 0.0, 0.0)


@wp.func
def direct(paper: Paper, s: Studio, at: Spot, p: wp.vec3, key: wp.vec3):
    """The main light on a spot, from the front or glowing through from behind."""
    facing = wp.dot(at.n, key)
    plane = wp.dot(at.flat, key)
    if plane > 0.0:
        if facing <= 0.0:
            return wp.vec3(0.0, 0.0, 0.0)
        got = sunlight(paper, p + 0.0015 * at.flat, key)
        return wp.cw_mul(wp.cw_mul(at.colour, s.key_colour), got) * (1.8 * facing)
    across = wp.max(-plane, 0.02)
    start = p + (paper.thick / across + 0.002) * key
    got = sunlight(paper, start, key)
    return wp.cw_mul(wp.cw_mul(paper.soak, s.key_colour), got) * (1.8 * across)


@wp.func
def open_sky(d: wp.vec3, s: Studio):
    up = 0.5 + 0.5 * d[2]
    side = wp.pow(wp.max(wp.dot(d, s.rim), 0.0), 3.0)
    return s.sky * up + s.ground * (1.0 - up) + s.rim_colour * 1.1 * side


@wp.kernel(module="unique")
def bake(glow: wp.array(dtype=wp.vec3), s: Studio, paper: Paper, grid: int, count: int):
    """
    Soft light on a grid of points of every panel, both sides: open sky, or light that comes
    off another panel. The rays of a point never change, so nothing flickers.
    """
    index = wp.tid()
    cell = index % (grid * grid)
    k = index // (grid * grid)
    x = (float(cell // grid) + 0.5) / float(grid)
    y = (float(cell % grid) + 0.5) / float(grid)
    m = wp.mesh_get(paper.mesh)
    a = m.points[m.indices[6 * k]]
    b = m.points[m.indices[6 * k + 1]]
    c = m.points[m.indices[6 * k + 5]]
    n = wp.normalize(wp.cross(b - a, c - a))
    if k >= paper.panels:
        n = -n
    start = a + x * (b - a) + y * (c - a) + 0.002 * n
    e1 = wp.normalize(b - a)
    e2 = wp.cross(n, e1)
    rng = wp.rand_init(5, cell)
    lift = wp.randf(rng)
    shift = wp.randf(rng)
    total = wp.vec3(0.0, 0.0, 0.0)
    for i in range(count):
        r = (float(i) + lift) / float(count)
        spin = 6.2831853 * (0.6180340 * float(i) + shift)
        sky = wp.normalize(
            wp.sqrt(1.0 - r) * n + wp.sqrt(r) * (wp.cos(spin) * e1 + wp.sin(spin) * e2)
        )
        far = wp.mesh_query_ray(paper.mesh, start, sky, 30.0)
        if far.result:
            other = spot(paper, far.face, far.u, far.v, sky, 1.0)
            total += direct(paper, s, other, start + far.t * sky, s.key)
            total += wp.cw_mul(other.colour, s.sky + s.ground) * 0.18
        else:
            total += open_sky(sky, s)
    glow[index] = total / float(count)


@wp.func
def soft_light(glow: wp.array(dtype=wp.vec3), k: int, x: float, y: float, grid: int):
    """The baked light at (x, y) of side-and-panel k."""
    fx = wp.clamp(x * float(grid) - 0.5, 0.0, float(grid) - 1.001)
    fy = wp.clamp(y * float(grid) - 0.5, 0.0, float(grid) - 1.001)
    i = wp.int32(fx)
    j = wp.int32(fy)
    ax = fx - float(i)
    ay = fy - float(j)
    at = k * grid * grid + i * grid + j
    return (glow[at] * (1.0 - ay) + glow[at + 1] * ay) * (1.0 - ax) + (
        glow[at + grid] * (1.0 - ay) + glow[at + grid + 1] * ay
    ) * ax


@wp.kernel(module="unique")
def shade(
    image: wp.array2d(dtype=wp.vec3),
    view: View,
    s: Studio,
    paper: Paper,
    glow: wp.array(dtype=wp.vec3),
    grid: int,
    samples: int,
    seed: int,
):
    """
    Thin paper in soft raking light: direct light with soft shadows, light soaking through the
    sheet, and one bounce between the panels, which is what warms the folds.
    """
    y, x = wp.tid()
    width = float(image.shape[1])
    height = float(image.shape[0])
    rng = wp.rand_init(seed, y * image.shape[1] + x)
    shift = wp.randf(rng)
    pixel = view.lens / (0.5 * height)
    total = wp.vec3(0.0, 0.0, 0.0)
    for k in range(samples):
        u = (float(k) + 0.5) / float(samples)
        v = 0.6180340 * float(k) + 0.37
        v = v - wp.floor(v)
        o, d = primary(view, float(x) + u, float(y) + v, width, height)
        hit = wp.mesh_query_ray(paper.mesh, o, d, 60.0)
        if not hit.result:
            total += backdrop(float(x) + u, float(y) + v, width, height, s)
            continue
        slant = wp.max(wp.abs(wp.dot(wp.normalize(hit.normal), d)), 0.1)
        at = spot(paper, hit.face, hit.u, hit.v, d, pixel * hit.t / slant)
        p = o + hit.t * d
        turn = 2.3999632 * float(k) + 6.2831853 * shift
        size = 0.075 * wp.sqrt(u)
        side = wp.normalize(wp.cross(s.key, wp.vec3(0.31, 0.17, 0.93)))
        key = wp.normalize(
            s.key + size * (wp.cos(turn) * side + wp.sin(turn) * wp.cross(s.key, side))
        )
        out = direct(paper, s, at, p, key)
        arrives = open_sky(at.n, s)
        if at.panel >= 0:
            arrives = soft_light(glow, at.panel, at.x, at.y, grid)
        out += wp.cw_mul(at.colour, arrives)
        out += wp.cw_mul(paper.soak, s.sky) * 0.25
        # a faint silky sheen at a glancing angle
        half = wp.normalize(key - d)
        shine = wp.pow(wp.max(wp.dot(at.n, half), 0.0), 26.0)
        out += s.key_colour * 0.045 * shine * wp.max(wp.dot(at.flat, key), 0.0)
        total += wp.min(out, wp.vec3(4.0, 4.0, 4.0))
    image[y, x] = total / float(samples)


def miura(angle, columns=COLUMNS, rows=ROWS, lean=LEAN):
    """
    Corners (columns + 1, rows + 1, 3) of the Miura fold at `angle` radians, in panel sides,
    and the height of the panels' unit normals. 0 is flat, pi / 2 closed.
    """
    k = math.sqrt(1 + (math.cos(angle) * math.tan(lean)) ** 2)
    high = math.sin(angle) * math.sin(lean)
    wide = math.cos(angle) * math.tan(lean) / k
    long = math.sqrt(1 - high**2)
    i, j = np.meshgrid(np.arange(columns + 1), np.arange(rows + 1), indexing="ij")
    p = np.stack([wide * i, long * j + (i % 2) / k, high * (j % 2)], -1).astype(float)
    p -= (p.reshape(-1, 3).min(0) + p.reshape(-1, 3).max(0)) / 2
    return p, wide * long / math.sin(lean)


def sheet_faces(columns=COLUMNS, rows=ROWS):
    """Triangles of both skins (two per panel, in order) and of the cut edge."""
    g = np.arange((columns + 1) * (rows + 1)).reshape(columns + 1, rows + 1)
    quad = np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], -1).reshape(-1, 4)
    split = lambda q: q[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    rim = np.concatenate([g[:, 0], g[-1, 1:], g[-2::-1, -1], g[0, -2::-1]])
    wall = np.stack([rim[:-1], rim[1:], rim[1:] + g.size, rim[:-1] + g.size], -1)
    return np.concatenate([split(quad), split(quad + g.size), split(wall)])


def periodic(keys, kind, turn=0.0):
    """
    A curve through (seconds, values...) keys that repeats every DURATION, its first value
    `turn` larger each time round; `kind` picks the interpolation.
    """
    keys = np.array(keys, float)
    lap = np.zeros(keys.shape[1])
    lap[0], lap[1] = DURATION, turn
    laps = np.concatenate([keys - lap, keys, keys + lap])
    curve = kind(laps[:, 0], laps[:, 1:])
    return lambda t: curve(t % DURATION)


class Scene:
    def __init__(self):
        self.canvas = Canvas()
        self.fold = periodic(FOLD, PchipInterpolator)
        self.path = periodic(CAMERA, CubicSpline)
        self.sun = periodic(SUN, PchipInterpolator, turn=-360)
        self.faces = wp.array(
            sheet_faces().astype(np.int32).ravel(),
            dtype=wp.int32,
            device=self.canvas.device,
        )
        self.glow = wp.zeros(
            2 * COLUMNS * ROWS * GRID * GRID, dtype=wp.vec3, device=self.canvas.device
        )

    def sheet(self, t):
        """Both skins of the sheet at t seconds, (2 * corners, 3), and its thickness."""
        p, steep = miura(math.radians(float(self.fold(t)[0])))
        # moved straight up or down by this, every panel is exactly THICK thick (pressed
        # thinner in the closed block, where there is no room for it)
        rise = np.array([0, 0, min(THICK / 2 / steep, SWELL / 2)])
        skins = np.concatenate([(p + rise).reshape(-1, 3), (p - rise).reshape(-1, 3)])
        return skins * PANEL, 2 * rise[2] * steep * PANEL

    def view(self, t):
        azimuth, height, distance, *aim, roll, lens = self.path(t)
        a, e = math.radians(azimuth), math.radians(height)
        way = np.array(
            [math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)]
        )
        return camera(
            np.array(aim) + distance * way, aim, lens, roll=math.radians(roll)
        )

    def light(self, t):
        azimuth, height = np.radians(self.sun(t))
        key = (
            math.cos(height) * math.cos(azimuth),
            math.cos(height) * math.sin(azimuth),
            math.sin(height),
        )
        return studio(
            key=key,
            rim=(0.2, 0.9, -0.25),
            key_colour=(1.0, 0.90, 0.76),
            rim_colour=(0.25, 0.34, 0.75),
            sky=(0.17, 0.21, 0.36),
            ground=(0.07, 0.06, 0.10),
            back=(0.020, 0.026, 0.050),
        )

    def render(self, t, seed=0):
        skins, thick = self.sheet(t)
        points = wp.array(
            skins.astype(np.float32), dtype=wp.vec3, device=self.canvas.device
        )
        mesh = wp.Mesh(points=points, indices=self.faces)
        paper = Paper()
        paper.mesh = mesh.id
        paper.columns, paper.rows = COLUMNS, ROWS
        paper.panels = COLUMNS * ROWS
        paper.side, paper.thick = PANEL, thick
        paper.low = wp.vec3(0.64, 0.215, 0.030)
        paper.high = wp.vec3(0.42, 0.016, 0.020)
        paper.inside = wp.vec3(0.70, 0.49, 0.20)
        paper.soak = wp.vec3(0.66, 0.145, 0.022)
        paper.dye = wp.vec3(0.30, 0.085, 0.020)
        light = self.light(t)
        wp.launch(
            bake,
            dim=len(self.glow),
            inputs=[self.glow, light, paper, GRID, SOFT],
            device=self.canvas.device,
        )
        self.canvas.draw(
            shade, self.view(t), light, paper, self.glow, GRID, SAMPLES, seed
        )
        return self.canvas.finish(seed, bloom=0.08)


def soundtrack(sound, rng):
    """
    Ambient loop. The chords are open while the sheet is open and close with it, when the
    drone takes over; the high voices come in with the light racing over the ridges.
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
    The Miura fold in closed form: COLUMNS x ROWS congruent rhombi with a sharp angle LEAN,
    moved by one number, the fold angle. Every edge and diagonal keeps its length at every
    angle, so the panels are rigid. Seen from above the sheet is always a flat tiling
    (each panel's normal points upwards), so panels can never pass through each other, and
    moving the sheet straight up and down gives the paper a true, constant thickness.

    A Warp kernel traces SAMPLES rays per pixel against the sheet's triangles: a soft raking
    light, its glow through one or two layers of paper, and one diffuse bounce between panels.
    Creases turn the normal smoothly into the next panel's; the grain of the paper fades out
    before it is finer than a pixel. Fold, camera and light are periodic curves, so the video
    loops.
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
