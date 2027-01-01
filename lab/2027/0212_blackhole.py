"""
What a Black Hole Does to Light

This is a black hole with a disc of glowing gas around it. The disc is flat. The arch over
the top is the far side of that same disc, behind the black hole: its light climbs over and
bends down to us.

The dark circle is a shadow, 2.6 times wider than the black hole itself. Light aimed any
closer is swallowed. The thin ring on its edge is light that swung round the back before it
escaped. One side is brighter because the gas there is racing towards us.

Jean-Pierre Luminet computed the first picture like this in 1979 and drew it by hand, dot by
dot. In 2019 the Event Horizon Telescope showed us a real one, in the galaxy M87: a dark
shadow in a ring of light.

Listen: a deep ambient chord that grows heaviest as we skim over the glowing gas.

Made with Python, NVIDIA Warp & PyTorch. Sound synthesized in NumPy.
#blackhole #generalrelativity #mathart #generativeart #randomplots
"""

import gc
import math

import numpy as np
import torch
import warp as wp
from scipy.interpolate import CubicSpline

from common.image_processing import ImageProcessingSettings
from common.music import Scale, ambient_loop, envelope
from common.render3d import Canvas, View, camera
from common.video import FPS, HEIGHT, WIDTH, frame_count, render_frames

HOOK = "This is what gravity\ndoes to light"
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a loop
COVER_SECONDS = 4.6
FRAME_COUNT = frame_count(DURATION)
SAMPLES = 48  # rays per pixel on the photon ring; elsewhere 2 to 4

# --- The camera; lengths in radii of the black hole -----------------------------------------
# (seconds, distance from the axis, height over the disc, degrees round it, tan of half the
# vertical field of view, roll, how far above the centre it looks)
PATH = (
    (0.0, 27.5, 3.20, -90.0, 0.46, 0.10, 0.0),
    (2.4, 19.0, 3.00, -82.0, 0.49, 0.15, 0.0),
    (4.3, 12.4, 1.90, -70.0, 0.54, 0.22, 0.1),
    (6.0, 9.0, 0.88, -56.0, 0.60, 0.28, 0.3),
    (7.4, 7.9, 1.60, -46.0, 0.64, 0.33, 0.3),
    (8.9, 7.0, 5.20, -44.0, 0.69, 0.38, 0.0),
    (10.4, 6.0, 9.60, -52.0, 0.68, 0.36, 0.0),
    (12.2, 14.0, 10.0, -70.0, 0.55, 0.24, 0.0),
    (13.8, 25.0, 5.20, -87.0, 0.47, 0.13, 0.0),
)

# --- The disc of gas -------------------------------------------------------------------------
INNER, OUTER = (
    3.0,
    11.8,
)  # the innermost stable orbit, and where the gas has thinned out
THICK = 0.085  # height of the thin veils of gas above and below the main sheet
DEPTH = 1.1  # how opaque the gas is, looking straight down
SPIN = 1.10  # radians per second at the inner edge; slower further out, as r^-1.5
LIFE = (
    5.0  # seconds a pattern of gas lives; two overlap. Whole number of lives per loop
)
TILT = 5.5  # how far the pattern is wound up in the middle of its life
TURNS, RINGS = 4096, 4096  # texels round the disc and across it
LEVELS = 9  # halvings of the picture, in each direction separately

# --- Sound: ambient, nothing struck. tag: (scale, root MIDI, chords on, high voices on) ---
SOUNDS = {"gravity": ("minor", 45, "pad", "choir")}
SOUND = "gravity"
CHORDS = (  # (start, length in seconds, scale degrees)
    (13.0, 4.0, (0, 4, 7, 9)),
    (1.8, 3.6, (-2, 2, 5, 7)),
    (5.0, 3.8, (-3, 0, 4, 6)),
    (8.8, 3.8, (-4, 2, 4, 8)),
)
# (seconds, level): how open the chords are, the high shimmer, the weight of the drone
SOUND_BRIGHT = ((0, 0.3), (4.0, 0.65), (6.2, 1), (8.2, 0.6), (10.4, 0.9), (13.4, 0.3))
SOUND_SHIMMER = ((0.5, 0.2), (4.5, 0.3), (7.0, 0.45), (10.3, 1), (13.5, 0.2))
SOUND_WEIGHT = ((0.5, 0.15), (3.5, 0.45), (6.1, 1), (8.5, 0.5), (10.5, 0.25), (13, 0.1))


@wp.struct
class Disc:
    picture: wp.array(dtype=wp.vec3h)  # all its halvings, one after another
    start: wp.array2d(dtype=wp.int32)  # where each begins
    turns: int
    rings: int
    low: float  # log of the inner radius of the picture
    span: float  # log of outer over inner
    thick: float
    depth: float
    star_gain: float
    pixel: float  # angle a pixel spans in the middle of the picture
    lift: float  # exposure


# --- The gas, painted again for every frame ---------------------------------------------------


@wp.func
def ripples(state: wp.uint32, x: float, y: float, px: int, py: int, octaves: int):
    """Periodic noise, about -1..1: px by py waves in the unit square."""
    total = float(0.0)
    size = float(0.62)
    a = int(px)
    b = int(py)
    for _ in range(octaves):
        total += size * wp.pnoise(state, wp.vec2(x * float(a), y * float(b)), a, b)
        a = a * 2
        b = b * 2
        size = size * 0.60
    return total * 1.7


@wp.kernel(module="unique")
def paint_gas(image: wp.array2d(dtype=wp.vec3)):
    """A square of gas drawn out along x: clouds, filaments, and how high they stand."""
    j, i = wp.tid()
    x = (float(i) + 0.5) / float(image.shape[1])
    y = (float(j) + 0.5) / float(image.shape[0])
    a = wp.rand_init(11)
    b = wp.rand_init(12)
    c = wp.rand_init(13)
    sway = 0.018 * ripples(a, x, y, 5, 6, 3)
    clouds = ripples(b, x, y + sway, 5, 15, 7)
    thread = ripples(c, x, y + 1.4 * sway, 6, 34, 6)
    thread = 1.0 - 2.6 * wp.abs(thread)  # bright where the noise crosses zero
    high = ripples(a, x, y + sway, 7, 11, 3)
    image[j, i] = wp.vec3(clouds, wp.clamp(thread, -1.0, 1.0), high)


@wp.func
def wrapped(image: wp.array2d(dtype=wp.vec3), x: float, y: float):
    """The square of gas at (x, y), repeated in both directions."""
    w = image.shape[1]
    h = image.shape[0]
    u = (x - wp.floor(x)) * float(w) - 0.5
    v = (y - wp.floor(y)) * float(h) - 0.5
    i = wp.int32(wp.floor(u))
    j = wp.int32(wp.floor(v))
    fx = u - float(i)
    fy = v - float(j)
    i0 = (i + w) % w
    i1 = (i + 1) % w
    j0 = (j + h) % h
    j1 = (j + 1) % h
    top = image[j0, i0] * (1.0 - fx) + image[j0, i1] * fx
    bottom = image[j1, i0] * (1.0 - fx) + image[j1, i1] * fx
    return top * (1.0 - fy) + bottom * fy


@wp.kernel(module="unique")
def turn_gas(
    image: wp.array2d(dtype=wp.vec3),
    gas: wp.array2d(dtype=wp.vec3),
    ages: wp.vec2,
    shifts: wp.vec2,
    low: float,
    span: float,
    spin: float,
    tilt: float,
    inner: float,
    outer: float,
):
    """
    The disc now, over angle and log radius: (opacity, light, height). Every radius turns at
    its own speed. Two patterns overlap, each replaced while it is invisible, so neither
    winds up; they are mixed so that the contrast never changes.
    """
    j, i = wp.tid()
    angle = (float(i) + 0.5) / float(image.shape[1])
    place = (float(j) + 0.5) / float(image.shape[0])
    lr = low + place * span
    r = wp.exp(lr)
    speed = spin * wp.pow(r / 3.0, -1.5)
    total = wp.vec3(0.0, 0.0, 0.0)
    for k in range(2):
        age = ages[k]
        weight = wp.cos(1.5707963 * 2.0 * age / LIFE)  # the two squares add up to 1
        x = angle + (tilt * lr - speed * age) / 6.2831853 + shifts[k]
        broad = wrapped(gas, x, 1.0 * place + 0.37 * shifts[k])
        fine = wrapped(gas, 3.0 * x + 0.31, 3.3 * place + 0.71 * shifts[k])
        lace = wrapped(gas, 7.0 * x + 0.77, 9.7 * place + 0.13 * shifts[k])
        total += weight * wp.vec3(
            broad[0] + 0.30 * fine[0] + 0.16 * lace[0],
            0.50 * broad[1] + 0.45 * fine[1] + 0.38 * lace[1],
            broad[2],
        )
    body = wp.max(0.60 + 0.66 * total[0] + 0.30 * total[1], 0.0)
    body = wp.min(0.03 + body * wp.sqrt(body), 2.2)
    bright = 0.16 + 0.68 * body + 0.46 * total[1]
    inside = wp.smoothstep(inner - 0.10, inner + 0.55, r)
    outside = wp.clamp((outer - r) / 6.0, 0.0, 1.0)
    outside = outside * (2.0 - outside)
    # the rim of the disc is torn
    outside = wp.clamp(
        outside + 0.35 * total[0] * (1.0 - outside) * outside * 4.0, 0.0, 1.0
    )
    cover = inside * outside * outside
    image[j, i] = wp.vec3(
        body * cover,
        body * wp.max(bright, 0.0) * cover,
        wp.clamp(total[2] * 1.6 - 0.1, -0.9, 1.5),
    )


@wp.func
def one_level(disc: Disc, a: int, b: int, x: float, y: float):
    w = disc.turns >> a
    h = disc.rings >> b
    u = (x - wp.floor(x)) * float(w) - 0.5
    v = wp.clamp(y, 0.0, 1.0) * float(h) - 0.5
    i = wp.int32(wp.floor(u))
    j = wp.int32(wp.floor(v))
    fx = u - float(i)
    fy = v - float(j)
    i0 = (i + w) % w
    i1 = (i + 1) % w
    j0 = wp.clamp(j, 0, h - 1)
    j1 = wp.clamp(j + 1, 0, h - 1)
    s = disc.start[a, b]
    top = wp.vec3(disc.picture[s + j0 * w + i0]) * (1.0 - fx)
    top += wp.vec3(disc.picture[s + j0 * w + i1]) * fx
    bottom = wp.vec3(disc.picture[s + j1 * w + i0]) * (1.0 - fx)
    bottom += wp.vec3(disc.picture[s + j1 * w + i1]) * fx
    return top * (1.0 - fy) + bottom * fy


@wp.func
def gas_at(disc: Disc, x: float, y: float, wide_x: float, wide_y: float):
    """The disc's picture averaged over a spot wide_x by wide_y."""
    top = float(LEVELS) - 1.001
    a = wp.clamp(wp.log2(wp.max(wide_x * float(disc.turns), 1.0)), 0.0, top)
    b = wp.clamp(wp.log2(wp.max(wide_y * float(disc.rings), 1.0)), 0.0, top)
    i = wp.int32(a)
    j = wp.int32(b)
    fa = a - float(i)
    fb = b - float(j)
    low = one_level(disc, i, j, x, y) * (1.0 - fa)
    low += one_level(disc, i + 1, j, x, y) * fa
    high = one_level(disc, i, j + 1, x, y) * (1.0 - fa)
    high += one_level(disc, i + 1, j + 1, x, y) * fa
    return low * (1.0 - fb) + high * fb


# --- Colour -------------------------------------------------------------------------------------


@wp.func
def heat_colour(h: float):
    """Glowing gas from deep red through amber to blue-white, all of similar brightness."""
    c = wp.vec3(0.80, 0.085, 0.020)
    c = wp.lerp(c, wp.vec3(1.0, 0.27, 0.030), wp.smoothstep(0.20, 0.45, h))
    c = wp.lerp(c, wp.vec3(1.0, 0.46, 0.085), wp.smoothstep(0.42, 0.75, h))
    c = wp.lerp(c, wp.vec3(1.0, 0.72, 0.38), wp.smoothstep(0.75, 1.08, h))
    return wp.lerp(c, wp.vec3(0.80, 0.90, 1.16), wp.smoothstep(1.02, 1.42, h))


@wp.func
def blob(x: float, y: float, cover: wp.vec3):
    """A star through the pixel: a Gaussian of covariance (xx, xy, yy), a fixed light in it."""
    det = wp.max(cover[0] * cover[2] - cover[1] * cover[1], 1e-20)
    q = (cover[2] * x * x - 2.0 * cover[1] * x * y + cover[0] * y * y) / det
    if q > 16.0:
        return 0.0
    return wp.exp(-0.5 * q) / wp.sqrt(det)


@wp.func
def stars(
    d: wp.vec3,
    e1: wp.vec3,
    e2: wp.vec3,
    cover: wp.vec3,
    reach: float,
    cells: float,
    power: float,
    seed: int,
):
    """One star or none per cell of a grid `cells` fine, where it meets the sky sphere."""
    fine = wp.clamp(2.2 - reach * cells * 11.0, 0.0, 1.0)
    total = wp.vec3(0.0, 0.0, 0.0)
    if fine <= 0.0:
        return total
    q = d * cells
    bx = wp.int32(wp.floor(q[0] + 0.5))
    by = wp.int32(wp.floor(q[1] + 0.5))
    bz = wp.int32(wp.floor(q[2] + 0.5))
    for a in range(2):
        for b in range(2):
            for c in range(2):
                i = bx - a
                j = by - b
                k = bz - c
                r = wp.rand_init(seed, i * 7919 + j * 104729 + k * 1299709)
                at = wp.vec3(
                    float(i) + wp.randf(r),
                    float(j) + wp.randf(r),
                    float(k) + wp.randf(r),
                )
                if wp.abs(wp.length(at) - cells) > 0.25:
                    continue
                gap = wp.normalize(at) - d
                g = blob(wp.dot(gap, e1), wp.dot(gap, e2), cover)
                if g > 0.0:
                    light = wp.pow(wp.randf(r), power)
                    tint = wp.randf(r)
                    total += (
                        g
                        * light
                        * wp.lerp(
                            wp.vec3(1.0, 0.80, 0.62), wp.vec3(0.72, 0.86, 1.15), tint
                        )
                    )
    return total * fine


@wp.func
def haze(d: wp.vec3, wide: float):
    """The Milky Way: a faint violet band, finer waves dropped where a pixel is wide."""
    state = wp.rand_init(3)
    clear = 1.0 - wp.clamp(5.0 * wide - 0.3, 0.0, 1.0)
    n = float(0.0)
    size = float(0.6)
    q = wp.vec3(d[0], d[1], d[2]) * 2.5
    spot = float(2.5 * wide)
    for _ in range(5):
        n += size * wp.noise(state, q) * wp.clamp(1.6 - 2.6 * spot, 0.0, 1.0)
        q = q * 2.03 + wp.vec3(3.1, 1.7, 5.3)
        spot = spot * 2.03
        size = size * 0.56
    band = wp.dot(d, wp.vec3(0.42, 0.36, 0.83)) + 0.22 * n
    glow = 0.25 + (wp.exp(-9.0 * band * band) - 0.25) * clear
    out = wp.vec3(0.0040, 0.0060, 0.0170)
    return out + wp.vec3(0.034, 0.034, 0.082) * glow * wp.max(0.60 + 1.1 * n, 0.05)


@wp.func
def sky(disc: Disc, d: wp.vec3, dx: wp.vec3, dy: wp.vec3):
    """Light from far away along d; dx and dy lead to the next pixels' directions."""
    helper = wp.vec3(0.0, 0.0, 1.0)
    if wp.abs(d[2]) > 0.8:
        helper = wp.vec3(1.0, 0.0, 0.0)
    e1 = wp.normalize(wp.cross(d, helper))
    e2 = wp.cross(d, e1)
    wide = wp.sqrt(wp.length_sq(dx) + wp.length_sq(dy))
    out = haze(d, wide)
    if wide > 0.5:
        return out
    w = 0.72
    ax = wp.dot(dx, e1) * w
    ay = wp.dot(dx, e2) * w
    bx = wp.dot(dy, e1) * w
    by = wp.dot(dy, e2) * w
    own = 1.6e-4 * 1.6e-4  # a star's own size
    cover = wp.vec3(ax * ax + bx * bx + own, ax * ay + bx * by, ay * ay + by * by + own)
    reach = wp.sqrt(cover[0] + cover[2])
    # where the sky is squeezed together its stars would fade away: keep some of their light
    area = wp.length(wp.cross(dx, dy)) / (disc.pixel * disc.pixel)
    lift = wp.pow(wp.clamp(area, 1.0, 60.0), 0.40)
    glow = stars(d, e1, e2, cover, reach, 11.0, 6.0, 101) * 12.0
    glow += stars(d, e1, e2, cover, reach, 26.0, 6.0, 102) * 4.6
    glow += stars(d, e1, e2, cover, reach, 64.0, 4.0, 103) * 1.1
    glow += stars(d, e1, e2, cover, reach, 140.0, 3.0, 104) * 0.30
    return out + glow * disc.star_gain * lift


# --- Light round the black hole --------------------------------------------------------------------


@wp.func
def seen_from(eye: wp.vec3, d: wp.vec3):
    """
    The path's direction in these coordinates for a ray that a camera hovering at `eye` sees
    along d: near the hole radial lengths are stretched by 1 / sqrt(1 - 1/r).
    """
    r = wp.length(eye)
    out = eye / r
    along = wp.dot(d, out)
    return wp.normalize(d + (wp.sqrt(1.0 - 1.0 / r) - 1.0) * along * out)


@wp.func
def pull(p: wp.vec3, h2: float):
    r2 = wp.dot(p, p)
    return p * (-1.5 * h2 / (r2 * r2 * wp.sqrt(r2)))


@wp.func
def tent(u: float):
    """An even 0..1 turned into -1..1, crowded towards 0."""
    if u < 0.5:
        return wp.sqrt(2.0 * u) - 1.0
    return 1.0 - wp.sqrt(2.0 - 2.0 * u)


@wp.func
def curve(a: float, slope_a: float, b: float, slope_b: float, step: float, f: float):
    """One coordinate at fraction f of a step, from its values and slopes at both ends."""
    g = 1.0 - f
    return (
        g * g * (1.0 + 2.0 * f) * a
        + f * f * (3.0 - 2.0 * f) * b
        + f * g * step * (g * slope_a - f * slope_b)
    )


@wp.kernel(module="unique")
def hole_kernel(image: wp.array2d(dtype=wp.vec3), view: View, disc: Disc, most: int):
    """
    Every ray is followed backwards from the camera, together with the rays of the next pixels
    over and down: they tell how much gas or sky the pixel holds.
    """
    y, x = wp.tid()
    half = 0.5 * float(image.shape[0])
    middle = 0.5 * float(image.shape[1])
    far = wp.length(view.eye)
    total = wp.vec3(0.0, 0.0, 0.0)
    count = int(2)
    done = int(0)
    while done < count:
        u = 0.7548777 * float(done) + 0.25
        v = 0.5698403 * float(done) + 0.25
        u = u - wp.floor(u)
        v = v - wp.floor(v)
        if count == most:  # the finest ring is thinner than a pixel: spread it a little
            u = 0.5 + tent(u)
            v = 0.5 + tent(v)
        px = (float(x) + u - middle) / half * view.lens
        py = (half - float(y) - v) / half * view.lens
        gap = view.lens / half
        line = view.forward + px * view.right + py * view.up
        p = view.eye
        pa = view.eye
        pb = view.eye
        d = seen_from(view.eye, wp.normalize(line))
        da = seen_from(view.eye, wp.normalize(line + gap * view.right))
        db = seen_from(view.eye, wp.normalize(line - gap * view.up))
        spin = wp.cross(p, d)
        h2 = wp.dot(spin, spin)
        ha = wp.length_sq(wp.cross(pa, da))
        hb = wp.length_sq(wp.cross(pb, db))
        energy = wp.sqrt(1.0 - h2 / (far * far * far))
        miss = (
            wp.sqrt(h2) / energy
        )  # the ray's distance from the hole if nothing bent it
        if done == 0:
            near = wp.abs(miss - 2.5980762)
            ring = gap * far * 1.5
            if near < 0.010 + ring:
                count = most
            elif near < 0.16 + 2.0 * ring:
                count = 4
        share = 1.0 / wp.sqrt(float(count)) + 0.15
        through = float(1.0)
        out = wp.vec3(0.0, 0.0, 0.0)
        lost = int(0)
        for _ in range(400):
            r = wp.length(p)
            inward = wp.dot(p, d)
            if r < 1.49 and inward < 0.0:
                lost = 1  # inside the sphere where light can circle, nothing turns back
                break
            if r > 34.0 and inward > 0.0:
                break
            step = wp.clamp(0.060 * r, 0.02, 2.0) / wp.length(d)
            # leapfrog: half a push, a step, half a push
            d1 = d + 0.5 * step * pull(p, h2)
            q = p + step * d1
            e = d1 + 0.5 * step * pull(q, h2)
            qa = pa
            qb = pb
            if wp.dot(pa, pa) > 1.2 and wp.dot(pb, pb) > 1.2:
                a1 = da + 0.5 * step * pull(pa, ha)
                qa = pa + step * a1
                da = a1 + 0.5 * step * pull(qa, ha)
                b1 = db + 0.5 * step * pull(pb, hb)
                qb = pb + step * b1
                db = b1 + 0.5 * step * pull(qb, hb)
            if (
                r < 14.0
                and wp.min(p[2], q[2]) < disc.thick
                and wp.max(p[2], q[2]) > -disc.thick
            ):
                order = wp.where(d1[2] > 0.0, 1.0, -1.0)
                for k in range(3):  # a main sheet of gas between two thin veils
                    level = order * (float(k) - 1.0) * disc.thick
                    if (p[2] - level) * (q[2] - level) >= 0.0:
                        continue
                    f = (level - p[2]) / (q[2] - p[2])
                    for _ in range(2):  # the path is curved, not a chord
                        f -= (curve(p[2], d[2], q[2], e[2], step, f) - level) / (
                            q[2] - p[2]
                        )
                        f = wp.clamp(f, 0.0, 1.0)
                    c = wp.vec3(
                        curve(p[0], d[0], q[0], e[0], step, f),
                        curve(p[1], d[1], q[1], e[1], step, f),
                        level,
                    )
                    rc = wp.sqrt(c[0] * c[0] + c[1] * c[1])
                    if rc < 2.87 or rc > 11.88:
                        continue
                    flow = wp.normalize(d + f * (e - d))
                    out_ = wp.vec3(c[0] / rc, c[1] / rc, 0.0)
                    round_ = wp.vec3(-c[1] / rc, c[0] / rc, 0.0)
                    # where the next pixels' rays meet the same sheet
                    sink = wp.where(wp.abs(flow[2]) < 0.004, 0.004 * order, flow[2])
                    straight = p + f * (q - p)
                    ea = pa + f * (qa - pa) - straight
                    eb = pb + f * (qb - pb) - straight
                    ea = (ea - flow * (ea[2] / sink)) * share
                    eb = (eb - flow * (eb[2] / sink)) * share
                    wide_r = wp.sqrt(
                        wp.pow(wp.dot(ea, out_), 2.0) + wp.pow(wp.dot(eb, out_), 2.0)
                    )
                    wide_t = wp.sqrt(
                        wp.pow(wp.dot(ea, round_), 2.0)
                        + wp.pow(wp.dot(eb, round_), 2.0)
                    )
                    g = gas_at(
                        disc,
                        wp.atan2(c[1], c[0]) / 6.2831853 + 0.37 * level / disc.thick,
                        (wp.log(rc) - disc.low) / disc.span,
                        wide_t / (6.2831853 * rc),
                        wide_r / (rc * disc.span),
                    )
                    thick = g[0] * disc.depth / wp.max(wp.abs(flow[2]), 0.16)
                    if k != 1:
                        thick = thick * 0.28 * wp.max(g[2], 0.0)
                    if thick < 1e-5:
                        continue
                    # gas coming towards us is brighter and bluer, going away dimmer and redder
                    omega = 0.7071068 / (rc * wp.sqrt(rc))
                    shift = wp.sqrt(1.0 - 1.5 / rc) / (1.0 + omega * spin[2] / energy)
                    hot = wp.pow(3.3 / rc, 0.55)
                    power = disc.lift * wp.pow(shift, 2.8) * wp.pow(hot, 1.35)
                    power = power / (1.0 + 0.16 * power)
                    stop = wp.exp(-thick)
                    bright = g[1] / wp.max(g[0], 1e-4)
                    # denser threads are hotter, thin gas between them glows a deeper red
                    warm = (
                        hot * wp.pow(shift, 1.25) * (0.68 + 0.34 * wp.min(bright, 1.6))
                    )
                    out += through * bright * (1.0 - stop) * power * heat_colour(warm)
                    through = through * stop
            p = q
            d = e
            pa = qa
            pb = qb
            if through < 0.004:
                lost = 1
                break
        if lost == 0:
            away = wp.normalize(d)
            out += (
                through
                * through
                * sky(
                    disc,
                    away,
                    (wp.normalize(da) - away) * share,
                    (wp.normalize(db) - away) * share,
                )
            )
        total += wp.min(out, wp.vec3(6.0, 6.0, 6.0))
        done += 1
    image[y, x] = total / float(count)


class Scene:
    def __init__(self, width=WIDTH, height=HEIGHT):
        self.canvas = Canvas(width, height)
        self.device = self.canvas.device
        keys = np.array(PATH + ((DURATION, *PATH[0][1:]),))
        keys[:, 1] = np.log(keys[:, 1])  # so that it slows down as it comes close
        keys[:, 2] = np.arcsinh(keys[:, 2])
        self.path = CubicSpline(keys[:, 0], keys[:, 1:], bc_type="periodic")
        where = torch.device(self.device)
        self.gas = torch.zeros(2048, 2048, 3, device=where)
        self.gas_wp = wp.from_torch(self.gas, dtype=wp.vec3)
        wp.launch(paint_gas, dim=(2048, 2048), inputs=[self.gas_wp], device=self.device)
        wp.synchronize()
        for c in range(2):  # both even out at 0 with the same spread
            one = self.gas[..., c]
            self.gas[..., c] = (one - one.mean()) / one.std() * 0.42
        self.now = torch.zeros(RINGS, TURNS, 3, device=where)
        self.now_wp = wp.from_torch(self.now, dtype=wp.vec3)
        sizes = [
            [(RINGS >> b) * (TURNS >> a) for b in range(LEVELS)] for a in range(LEVELS)
        ]
        ends = np.cumsum(np.ravel(sizes))
        self.start = (ends - np.ravel(sizes)).reshape(LEVELS, LEVELS)
        self.store = torch.zeros(int(ends[-1]), 3, dtype=torch.half, device=where)
        disc = Disc()
        disc.picture = wp.from_torch(self.store, dtype=wp.vec3h)
        disc.start = wp.array(self.start, dtype=wp.int32, device=self.device)
        disc.turns, disc.rings = TURNS, RINGS
        disc.low = math.log(INNER - 0.15)
        disc.span = math.log(OUTER + 0.1) - disc.low
        disc.thick, disc.depth = THICK, DEPTH
        disc.lift = 2.5
        self.disc = disc

    def lives(self, t):
        """Ages (-LIFE/2 .. LIFE/2) of the two patterns, and each one's place in the noise."""
        ages, shifts = [], []
        each = round(DURATION / LIFE)
        for k in range(2):
            u = t / LIFE + 0.5 * k
            ages.append((u % 1 - 0.5) * LIFE)
            shifts.append(0.618034 * (int(u // 1) % each) * 1.0 + 0.27 * k + 0.1)
        return wp.vec2(*ages), wp.vec2(*shifts)

    def paint(self, t):
        ages, shifts = self.lives(t % DURATION)
        wp.launch(
            turn_gas,
            dim=(RINGS, TURNS),
            inputs=[
                self.now_wp,
                self.gas_wp,
                ages,
                shifts,
                self.disc.low,
                self.disc.span,
                SPIN,
                TILT,
                INNER,
                OUTER,
            ],
            device=self.device,
        )
        wp.synchronize()
        # halve it again and again, round the disc and across it separately
        side = self.now
        for a in range(LEVELS):
            down = side
            for b in range(LEVELS):
                s = int(self.start[a, b])
                self.store[s : s + down.shape[0] * down.shape[1]] = down.reshape(-1, 3)
                down = 0.5 * (down[0::2] + down[1::2])
            side = 0.5 * (side[:, 0::2] + side[:, 1::2])

    def view(self, t):
        out, high, turn, lens, roll, aim = self.path(t % DURATION)
        out, high, turn = math.exp(out), math.sinh(high), math.radians(turn)
        eye = (out * math.cos(turn), out * math.sin(turn), high)
        return camera(eye, (0, 0, aim), lens, roll=roll), lens

    def render(self, t, seed=0, samples=SAMPLES):
        self.paint(t)
        view, lens = self.view(t)
        pixel = 0.46 / (0.5 * HEIGHT)  # stars are as bright as in the opening view
        self.disc.star_gain = pixel * pixel * 2.4
        self.disc.pixel = lens / (0.5 * self.canvas.size[0])
        self.canvas.draw(hole_kernel, view, self.disc, samples)
        return self.canvas.finish(seed, bloom=0.22)


def soundtrack(sound, rng):
    """
    Ambient loop. The drone is heaviest as the camera skims the gas; the high voices open when
    it rises and looks down into the ring.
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
    A Schwarzschild black hole of radius 1. A ray's path in space has exactly the shape of an
    orbit under the pull -1.5 h^2 x / r^5 (h: its angular momentum), integrated by leapfrog.
    The camera hovers: its directions are corrected for the stretched radial lengths, and its
    own speed (aberration) is ignored. The shadow's edge lies at sqrt(27)/2 = 2.598.

    The disc runs from the innermost stable orbit at 3 to about 12 and is a main sheet of
    gas between two thin veils, crossed by the curved rays. Its opacity, light and height are painted for every frame
    over angle and log radius: each radius turns at its own speed (Kepler's r^-1.5, slowed down
    for the eye), in two overlapping patterns that live LIFE seconds each, so nothing winds up
    and the loop closes. The shift g = sqrt(1 - 1.5/r) / (1 - Omega b) is the exact one for
    gas on circular orbits seen from far away; it sets both colour and brightness, with the
    contrast of the brightness softened to fit a screen.

    The rays of the neighbouring pixels are followed too. They give the patch of gas or sky a
    pixel covers: the gas is read from a picture halved separately in both directions, and
    stars are drawn with just that shape, so nothing flickers where the sky is squeezed. The
    photon ring gets SAMPLES rays per pixel. The camera runs on a closed smooth curve.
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
