"""
A 4D Cube Passing Through Our World

What would you see if a four-dimensional cube (a tesseract) drifted through
our three-dimensional world, corner first? Not the cube itself, only the slice
of it that is here right now: a point, then a growing tetrahedron, its corners
cut off, a perfect octahedron at the halfway mark, and back down to a point.

The top panel is the same trick one dimension down. A flat world, a glowing
sheet, rises through a cube standing on its corner, and its flat inhabitants
see only a triangle, a hexagon, a triangle. Leave the shutter open and the
slice's corners trace the cube's edges. Below, the corners of the 3D slices
trace the shadow of the 4D cube. Turn that shadow in the fourth dimension and
it becomes the famous cube inside a cube, turning itself inside out.

The corners arrive in layers of 1, 4, 6, 4 and 1, a row of Pascal's triangle:
16 = 2⁴ corners, as the cube's 1, 3, 3, 1 make 8 = 2³.

Strings and a choir swell as the slice grows and settle as it shrinks, and a
bell rings every corner as it crosses into our world.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#tesseract #fourthdimension #topology #mathart #randomplots
"""

import gc

import cv2
import numpy as np
from scipy.linalg import expm, logm

from common import audio
from common.image_processing import ImageProcessingSettings
from common.music import STYLES, Scale
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    blit_mask,
    frame_count,
    hex_to_bgr,
    latex_mask,
    render_frames,
    smoothstep,
)

# No opening hook: the two panel headers introduce the idea from frame 0.

# Every time below is in "story" seconds, on a 15 s timeline; PACE stretches the
# whole film (motion, flashes, sparks, text fades and soundtrack) to real time.
STORY = 15.0
PACE = 1.15
DURATION = STORY * PACE  # real seconds
FRAME_COUNT = frame_count(DURATION)

# Timeline (story s). The pass runs from 0 to PASS_END, slowing round the octahedron
# and easing into the last corner; the long exposures brighten; then the
# tesseract's shadow turns in 4D to face us (MORPH) and makes a quarter turn in
# the x-w plane (TURN), inside out, and rests.
PASS_END = 10.4
MID_SLOW, MID_WIDTH = 0.72, 1.1  # how much, and over how many s, the middle slows
END_EASE = 1.4  # s of easing into the last corner
START_BOOST = 0.6  # extra speed over the first second, so the slices grow at once
REVEAL = 0.8  # s for the finished drawings to brighten
MORPH = (10.9, 12.5)
TURN = (12.1, 14.4)
PERSPECTIVE_4D = 0.5  # 1 / (distance of the 4D eye), once facing us
DOLLY_OUT = 0.1  # the bottom camera pulls back this much for the 4D turn
FADE = 0.35  # s fade to black at the end

# Layout (output px).
SS = 2  # supersampling of the line layers
SHIFT = 4  # cv2 sub-pixel bits
TOP_BAND = (280, 830)  # rows the flat-world scene may draw in
TOP_CENTRE, TOP_SCALE = (560.0, 548.0), 184.0
TOP_TILT, TOP_CAMERA = 0.36, 5.5
BOT_BAND = (900, 1760)
BOT_CENTRE, BOT_SCALE = (560.0, 1318.0), 312.0
BOT_TILT, BOT_CAMERA = 0.5, 6.0
SPIN = 0.42  # turns of both views over the clip, slowing to rest
SHEET_RADIUS = 1.16
TOP_TEXT = (194, 256)  # header line, shape name (top of the text)
BOT_TEXT = (830, 892)
GAUGE_X = 100  # the Pascal gauges, on the left (clear of Instagram's buttons)
BOT_GAUGE = (1560, 1060)  # y of s = 0 and s = 4

BACKGROUND = "#03050c"
# One colour per axis of the cube / tesseract: a face is cut from the facet
# x_i = 0 (deeper) or x_i = 1 (lighter) of that axis.
AXES = ["#2fd8c0", "#3d8bff", "#a46bff", "#ff6fa8"]
TRAIL = "#ffc874"  # the long exposure: the path of every corner
GHOST = "#7d8fc8"  # the part of the cube not yet in the flat world
SHEET = "#8fb4ff"  # the flat world
EDGE = "#f4f8ff"
DIM = "#a7b0cc"
INK = "#f4f8ff"
HAZE = ("#0f4a5a", "#3a1f6e")  # background glow behind the top / bottom scenes

# The soundtrack: "swell" (strings, choir, bells); a tag naming one of
# common.music.STYLES swaps the struck voice for that style's.
STYLE = "swell"
ROOTS = range(50, 56)  # home key, MIDI
PROGRESSION = (0, 5, 3, 4, 0)  # a chord per corner layer of the tesseract: I vi IV V I
ROOM = (3.2, 0.34, 4200.0)  # reverb rt60, wet, tone


# --- Geometry --------------------------------------------------------------------


def hypercube(dim):
    """Vertices of [0, 1]^dim, and its edges as (vertex, axis) with vertex[axis] = 0."""
    verts = np.array(
        [[(v >> k) & 1 for k in range(dim)] for v in range(2**dim)], np.float64
    )
    edges = [(v, k) for v in range(2**dim) for k in range(dim) if not (v >> k) & 1]
    return verts, edges


def plane_basis(dim):
    """Orthonormal rows spanning the hyperplane perpendicular to (1, ..., 1)."""
    rows = []
    for k in range(1, dim):
        row = np.zeros(dim)
        row[:k] = 1.0
        row[k] = -k
        rows.append(row / np.linalg.norm(row))
    return np.array(rows)


def section(verts, edges, s):
    """
    Where the hyperplane x_1 + ... + x_n = s cuts each edge of [0, 1]^n: the
    slice's corners, each tagged with its edge. Only edges that it crosses.
    """
    points, tags = [], []
    for v, k in edges:
        level = verts[v].sum()
        if level - 1e-9 <= s <= level + 1 + 1e-9:
            p = verts[v].copy()
            p[k] = np.clip(s - level, 0.0, 1.0)
            points.append(p)
            tags.append((v, k))
    return np.array(points).reshape(-1, verts.shape[1]), tags


def unique_rows(points, tol=1e-7):
    keep = []
    for p in points:
        if all(np.abs(p - q).max() > tol for q in keep):
            keep.append(p)
    return np.array(keep).reshape(-1, points.shape[1])


def slice_faces(s, verts, edges, basis):
    """
    The 3D slice of the tesseract at level s, as polygons in hyperplane
    coordinates: one per facet x_i = b it crosses (outward normal, axis, b).
    """
    points, _ = section(verts, edges, s)
    faces = []
    if len(points) < 4:
        return faces
    centre = np.full(4, 0.5)
    for i in range(4):
        for b in (0.0, 1.0):
            on = unique_rows(points[np.abs(points[:, i] - b) < 1e-9])
            if len(on) < 3:
                continue
            p3 = (on - centre) @ basis.T
            normal = basis[:, i] * (1.0 if b else -1.0)
            normal /= np.linalg.norm(normal)
            c = p3.mean(0)
            a1 = p3[0] - c
            a1 -= normal * (a1 @ normal)
            if np.linalg.norm(a1) < 1e-9:
                continue
            a1 /= np.linalg.norm(a1)
            a2 = np.cross(normal, a1)
            order = np.argsort(np.arctan2((p3 - c) @ a2, (p3 - c) @ a1))
            faces.append((p3[order], normal, i, int(b)))
    return faces


def slice_polygon(s, verts, edges, basis):
    """The 2D slice of the cube at level s: polygon corners in plane coords, and the
    axis of the cube face each polygon side lies on."""
    points, _ = section(verts, edges, s)
    points = unique_rows(points)
    if len(points) < 3:
        return None, None
    p2 = (points - 0.5) @ basis.T
    c = p2.mean(0)
    order = np.argsort(np.arctan2(p2[:, 1] - c[1], p2[:, 0] - c[0]))
    points, p2 = points[order], p2[order]
    axes = []
    for j in range(len(points)):
        a, b = points[j], points[(j + 1) % len(points)]
        shared = [i for i in range(3) if abs(a[i] - b[i]) < 1e-9 and a[i] in (0, 1)]
        axes.append(shared[0] if shared else 0)
    return p2, axes


def facing_frame(basis):
    """
    The 4D view: rows 0-2 span what we see, row 3 is the hidden direction. It
    starts as the hyperplane basis plus its normal (the shadow along (1,1,1,1)),
    and the geodesic in SO(4) to the nearest frame whose hidden direction is the
    w axis (the cube-inside-a-cube view). Returns frame(alpha), alpha in [0, 1].
    """
    normal = np.full(4, 0.5)
    start = np.vstack([basis, normal])
    u, _, vt = np.linalg.svd(start[:3, :3])
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    target = np.zeros((4, 4))
    target[:3, :3] = u @ vt
    target[3, 3] = np.sign(np.linalg.det(start))
    generator = np.real(logm(target @ start.T))
    return lambda alpha: expm(alpha * generator) @ start


def turn_xw(angle):
    """A rotation of the tesseract in its x1-x4 plane (pi/2 maps it to itself)."""
    r = np.eye(4)
    r[0, 0] = r[3, 3] = np.cos(angle)
    r[0, 3], r[3, 0] = -np.sin(angle), np.sin(angle)
    return r


# --- Time --------------------------------------------------------------------------


def pass_curve():
    """
    u(seconds): how far through the pass (0 = first corner, 1 = last). Full speed
    from the first frame, slower round the middle (the octahedron), easing into
    the end. Returned as a fine table, for interpolation both ways.
    """
    ts = np.linspace(0.0, PASS_END, 6001)
    mid = 0.5 * PASS_END
    for _ in range(6):  # centre the slow stretch on the octahedron (u = 1/2)
        speed = 1.0 - MID_SLOW * np.exp(-(((ts - mid) / MID_WIDTH) ** 2))
        speed *= 1.0 + START_BOOST * np.exp(-((ts / 1.4) ** 2))
        speed *= 0.04 + 0.96 * smoothstep((PASS_END - ts) / END_EASE)
        steps = 0.5 * (speed[1:] + speed[:-1]) * np.diff(ts)
        u = np.concatenate([[0.0], np.cumsum(steps)])
        u /= u[-1]
        mid = float(np.interp(0.5, u, ts))
    return ts, u


def u_at(seconds, ts, us):
    return float(np.interp(seconds, ts, us))


def when_u(u, ts, us):
    return float(np.interp(u, us, ts))


def ramp(seconds, span):
    return float(smoothstep((seconds - span[0]) / (span[1] - span[0])))


def window(seconds, start, end, ramp_s=0.16):
    return float(
        np.clip((seconds - start) / ramp_s, 0, 1)
        * np.clip((end - seconds) / ramp_s, 0, 1)
    )


def spin_angle(seconds, phase):
    """The views turn about the vertical from the first frame and slow to rest."""
    x = seconds / STORY
    return phase + 2 * np.pi * SPIN * x * (2 - x)


def view(tilt, angle):
    """A spin about the vertical, seen from slightly above."""
    c, s = np.cos(angle), np.sin(angle)
    spin = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    c, s = np.cos(tilt), np.sin(tilt)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ spin


def project(points, rot, centre, scale, camera):
    q = np.atleast_2d(points) @ rot.T
    f = camera / (camera - q[:, 2])
    return (
        np.c_[centre[0] + scale * q[:, 0] * f, centre[1] - scale * q[:, 1] * f],
        q[:, 2],
    )


# --- Drawing -------------------------------------------------------------------------


class Layer:
    """
    Light drawn in a band of rows: antialiased cv2 lines and dots on a uint8
    canvas at `scale` x the output, added onto the float frame when done.
    """

    def __init__(self, band, scale=SS):
        self.y0, self.y1 = band
        self.scale = scale
        h, w = int((self.y1 - self.y0) * scale), int(WIDTH * scale)
        self.img = np.zeros((h, w, 3), np.uint8)

    def fixed(self, xy):
        xy = np.asarray(xy, np.float64) - (0.0, self.y0)
        return np.round(xy * self.scale * (1 << SHIFT)).astype(np.int32)

    def line(self, a, b, colour, width):
        cv2.line(
            self.img,
            tuple(self.fixed(a).tolist()),
            tuple(self.fixed(b).tolist()),
            np.minimum(colour, 255).tolist(),
            max(1, int(round(width * self.scale))),
            cv2.LINE_AA,
            SHIFT,
        )

    def polyline(self, xy, colour, width, closed=True):
        cv2.polylines(
            self.img,
            [self.fixed(xy)],
            closed,
            np.minimum(colour, 255).tolist(),
            max(1, int(round(width * self.scale))),
            cv2.LINE_AA,
            SHIFT,
        )

    def dot(self, a, radius, colour):
        cv2.circle(
            self.img,
            tuple(self.fixed(a).tolist()),
            max(1, int(round(radius * self.scale * (1 << SHIFT)))),
            np.minimum(colour, 255).tolist(),
            -1,
            cv2.LINE_AA,
            SHIFT,
        )

    def glowing(self, a, b, colour, width, glow, glow_width, core=None):
        """A line, its bloom in the glow layer, and optionally a whitish core."""
        self.line(a, b, colour, width)
        if core is not None:
            self.line(a, b, core, max(0.8, 0.38 * width))
        if glow is not None:
            glow.line(a, b, colour * 0.6, glow_width)

    def add_to(self, out):
        h = self.y1 - self.y0
        small = cv2.resize(self.img, (WIDTH, h), interpolation=cv2.INTER_AREA)
        out[self.y0 : self.y1] += small


def fill(out, xy, colour, alpha, lit=None, light_dir=(-0.55, -0.83)):
    """
    Alpha-blend a polygon (output px) onto the float frame. With `lit`, the
    colour runs linearly from `colour` to `lit` towards the light, across the
    polygon's own extent.
    """
    xy = np.asarray(xy, np.float64)
    poly = np.round(xy * (1 << SHIFT)).astype(np.int32)
    x0, y0 = np.maximum((poly.min(0) >> SHIFT) - 2, 0)
    x1, y1 = (poly.max(0) >> SHIFT) + 3
    x1, y1 = min(x1, out.shape[1]), min(y1, out.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(mask, [poly - (np.array([x0, y0]) << SHIFT)], 255, cv2.LINE_AA, SHIFT)
    a = mask.astype(np.float32)[..., None] * np.float32(alpha / 255.0)
    region = out[y0:y1, x0:x1]
    if lit is None:
        col = np.asarray(colour, np.float32)
    else:
        d = np.asarray(light_dir, np.float64)
        along = xy @ d
        lo, hi = along.min(), max(along.max(), along.min() + 1e-6)
        gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        r = np.clip((gx * d[0] + gy * d[1] - lo) / (hi - lo), 0, 1)[..., None]
        col = colour + r * (np.asarray(lit, np.float32) - colour)
    region *= 1.0 - a
    region += a * col


def background(rng):
    """Deep navy, a vignette, a coloured haze behind each scene, faint stars."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    base = np.array(hex_to_bgr(BACKGROUND), np.float32)
    r2 = ((xx - WIDTH / 2) / 760) ** 2 + ((yy - HEIGHT / 2) / 1150) ** 2
    out = base * np.clip(1.25 - 0.5 * r2, 0.4, 1.3)[..., None]
    for colour, (cx, cy), sigma, gain in (
        (HAZE[0], TOP_CENTRE, 330, 0.55),
        (HAZE[1], BOT_CENTRE, 470, 0.6),
    ):
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
        out += gain * blob[..., None] * np.array(hex_to_bgr(colour), np.float32)
    stars = np.zeros((HEIGHT, WIDTH), np.float32)
    n = 420
    xs, ys = rng.integers(0, WIDTH, n), rng.integers(0, HEIGHT, n)
    stars[ys, xs] = rng.uniform(25, 110, n) * rng.uniform(0, 1, n) ** 2
    stars = cv2.GaussianBlur(stars, (0, 0), 0.7) * 3.0
    out += stars[..., None] * np.array([1.0, 0.95, 0.9], np.float32)
    return out.astype(np.float32)


# --- Soundtrack ----------------------------------------------------------------------


def soundtrack(layers3, layers4, style_name, rng):
    """
    Cinematic swell, a one-shot. `layers4` is (time, corners, pan) for each of
    the five corner layers of the tesseract crossing our world (1, 4, 6, 4, 1
    corners at u = 0, 1/4, 1/2, 3/4, 1); `layers3` the same for the cube's
    four layers (1, 3, 3, 1 at u = 0, 1/3, 2/3, 1).

    Each tesseract layer starts a chord of the progression I vi IV V I, held to
    the next layer, on strings, louder and brighter as the slice grows towards
    the octahedron (the middle layer) and softer as it shrinks; a sung "a" joins
    in the middle half. Each layer's corners ring as a quick roll of bells, one
    bell per corner, the roll as long as the layer is wide (1, 4, 6, 4, 1),
    panned by where the corners are. The cube's layers sound an octave higher,
    softer, three bells at most. A riser leads into the octahedron, where a
    deep bell and a low kick land. The final corner lands the home chord on
    strings and choir, which rings through the rest; the 4D turn is marked by a
    soft rising arpeggio of the home chord and a high bell as it comes to rest.
    """
    struck = audio.bell if style_name not in STYLES else STYLES[style_name].voice
    root = int(rng.choice(ROOTS))
    scale = Scale(root, "major")
    hz = lambda midi: float(audio.midi_to_hz(midi))
    track = audio.silence(DURATION)
    kw = dict(circular=False)
    times = [when for when, _, _ in layers4]

    # Strings: one chord per layer, swelling with the slice.
    for k, degree in enumerate(PROGRESSION[:-1]):
        start, end = times[k], times[k + 1]
        size = 1.0 - abs(k + 0.5 - 2.0) / 2.0  # 0.25, 0.75, 0.75, 0.25
        velocity = 0.14 + 0.16 * size
        brightness = 0.2 + 0.5 * size
        attack = 0.5 if k == 0 else 0.35
        for note in scale.chord(degree, 3, -1):
            sound = audio.strings(
                hz(note), end - start, velocity, attack, 1.1, brightness
            )
            audio.add(track, sound, start, **kw)
        bass = audio.strings(
            hz(scale.note(degree, -1)), end - start, 0.2, attack, 1.1, 0.2
        )
        audio.add(track, bass, start, **kw)
        if k in (1, 2):
            for note in scale.chord(degree, 3, 0):
                voice = audio.choir(
                    hz(note), end - start, 0.11 + 0.05 * size, 0.6, 1.2, "a"
                )
                audio.add(track, voice, start, **kw)

    # A riser into the octahedron.
    rise_start = times[1] + 0.35 * (times[2] - times[1])
    rise = audio.riser(times[2] - rise_start, rng, 160.0, 900.0, 0.16)
    audio.add(track, audio.pan(rise, 0.0), rise_start, **kw)
    audio.add(track, audio.kick(0.45, 46.0), times[2], **kw)
    audio.add(track, audio.bell(hz(scale.note(0, -1)), 0.7, 5.0), times[2], **kw)

    # Bells: a roll per corner layer, one bell per corner.
    def roll(when, count, pans, degree0, octave, velocity, gap):
        for j in range(count):
            note = scale.hz(degree0 + 2 * j, octave)
            sound = audio.pan(struck(note, velocity), 0.7 * pans[j % len(pans)])
            audio.add(track, sound, when + j * gap, **kw)

    for k, (when, count, pans) in enumerate(layers4):
        degree = PROGRESSION[k]
        roll(when, count, pans, degree, 0, 0.42 + 0.06 * min(k, 4 - k), 0.075)
    for when, count, pans in layers3:
        roll(when + 0.02, count, pans, 4, 1, 0.22, 0.06)

    # Home: the last corner leaves, the home chord rings out.
    home = times[-1]
    hold = DURATION - home - 0.3
    for note in scale.chord(0, 3, -1) + [scale.note(0, -1)]:
        audio.add(
            track, audio.strings(hz(note), hold, 0.26, 0.4, 1.4, 0.45), home, **kw
        )
    for note in scale.chord(0, 3, 0):
        audio.add(track, audio.choir(hz(note), hold, 0.16, 0.6, 1.4, "o"), home, **kw)
    audio.add(track, audio.bell(hz(scale.note(0, 1)), 0.5, 4.0), home + 0.3, **kw)

    # The 4D turn: a slow arpeggio up the home chord across it, a bell at rest.
    steps = 6
    for j in range(steps):
        when = PACE * (TURN[0] + j * (TURN[1] - TURN[0]) / steps)
        note = scale.hz(2 * j, 1)
        sound = audio.pan(struck(note, 0.16 + 0.02 * j), 0.5 * np.sin(1.3 * j))
        audio.add(track, sound, when, **kw)
    audio.add(track, audio.bell(hz(scale.note(0, 2)), 0.32, 3.0), PACE * TURN[1], **kw)
    track = audio.reverb(track, rng, ROOM[0], ROOM[1], tone=ROOM[2], circular=False)
    return audio.master(track, loop=False)


# --- The video ---------------------------------------------------------------------------


def generate(settings: ImageProcessingSettings = None):
    r"""
    A tesseract [0, 1]^4 crossing the hyperplane x1 + x2 + x3 + x4 = s, with s
    sweeping 0 -> 4 (corner first), against a cube [0, 1]^3 crossing the plane
    x1 + x2 + x3 = s' (s' = 3s/4) in the panel above. A one-shot.

    Slices: the hyperplane meets each of the 32 edges (a vertex at level k plus
    an axis) at most once, at vertex + (s - k) e_axis; those points are the
    slice's corners. Its faces are the cuts of the 8 cubic facets x_i = b: the
    corners on that facet, sorted by angle round their centroid. Everything is
    drawn in an orthonormal basis of the hyperplane (so the slice keeps its true
    shape): a tetrahedron (0 < s < 1), a truncated tetrahedron (1 < s < 3), the
    octahedron at s = 2. The cube gives triangle, hexagon, triangle.

    Top: the cube in 3D, (1,1,1) vertical, the plane drawn as a translucent
    disc at height (s' - 3/2)/sqrt 3 rising through it; edge parts below it are
    gold (passed), above it a faint ghost; the slice polygon lies on the disc,
    with the gold edges' vertical shadow (the cube drawing) and a ripple ring
    where each corner touched. Bottom: the slice as glass, faces painted back to
    front with a linear light ramp, diffuse + Blinn specular, white-cored edges.
    The long exposure: each edge drawn from its lower vertex to where the
    hyperplane is now, so the corners trace the orthogonal projection of the
    whole tesseract along (1, ..., 1), a rhombic dodecahedron with eight spokes.
    Sparks leave each corner as it crosses (directions drawn up front). The left
    gauges mark the levels with their corner counts, rows of Pascal's triangle.

    Finale: the 4D view frame (hyperplane basis + normal) follows the SO(4)
    geodesic expm(a log(T F^T)) F to the nearest frame T whose hidden direction
    is the w axis, with a 4D perspective 1/(1 - k w), k -> 0.5: the classic
    cube-in-cube. Then the tesseract turns a quarter in its x1-x4 plane, a
    symmetry, so it rests where it began, inside out; edges take their axis
    colours.

    Timing: everything is laid out on a 15 s story timeline and stretched by
    PACE = 1.15 to 17.25 s of video (and the soundtrack with it). No hook line.

    Every frame is a pure function of t: line layers at 2x per band, faces
    alpha-blended at 1x, a half-res glow buffer bloomed at two scales, LaTeX
    text via latex_mask; cv2 on the thread pool. The seed sets the
    views' starting angles, the sparks and the stars. The soundtrack is computed
    from the same layer times; the posted one used --seed 0.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    phase = 0.55 + rng.uniform(-0.25, 0.25)
    phase_top = 0.3 + rng.uniform(-0.25, 0.25)

    v3, e3 = hypercube(3)
    v4, e4 = hypercube(4)
    b3, b4 = plane_basis(3), plane_basis(4)
    lv3, lv4 = v3.sum(1), v4.sum(1)
    n3 = np.full(3, 1 / np.sqrt(3))
    c3 = v3 - 0.5
    W3 = np.c_[c3 @ b3[0], c3 @ n3, c3 @ b3[1]]  # cube corners, (1,1,1) vertical
    c4 = v4 - 0.5
    frame_at = facing_frame(b4)
    ts, us = pass_curve()
    layer_t3 = [when_u(k / 3, ts, us) for k in range(4)]
    layer_t4 = [when_u(k / 4, ts, us) for k in range(5)]

    bg = background(rng)
    bg_flat = np.array(hex_to_bgr(BACKGROUND), np.float32)
    col = lambda h: np.array(hex_to_bgr(h), np.float32)
    axis_c = [col(c) for c in AXES]
    trail_c, ghost_c, sheet_c = col(TRAIL), col(GHOST), col(SHEET)
    edge_c, dim_c, ink_c = col(EDGE), col(DIM), col(INK)
    light = np.array([-0.45, 0.6, 0.66])
    light /= np.linalg.norm(light)
    half = light + np.array([0, 0, 1.0])
    half /= np.linalg.norm(half)

    # Sparks: each tesseract corner throws a few as it enters our world.
    n_sparks = 12
    spark_dir = rng.normal(size=(16, n_sparks, 3))
    spark_dir /= np.linalg.norm(spark_dir, axis=2, keepdims=True)
    spark_speed = rng.uniform(0.35, 1.0, (16, n_sparks))
    spark_size = rng.uniform(1.2, 2.6, (16, n_sparks))
    sheet_ring = np.linspace(0, 2 * np.pi, 97)[:-1]
    ripple_ring = np.linspace(0, 2 * np.pi, 49)[:-1]
    grid = np.arange(-1.2, 1.21, 0.3)

    # Text, typeset once.
    T = lambda tex, size: latex_mask(tex, size)
    words = lambda w: r"$\mathrm{" + w.replace(" ", r"\ ") + "}$"
    head_top = (T(words("a cube crossing a flat world"), 44), T(r"$x+y+z=s$", 48))
    head_bot = (T(words("a 4D cube crossing our world"), 44), T(r"$x+y+z+w=s$", 48))
    end_top = T(words("its corners drew a cube"), 48)
    end_bot = T(words("its corners drew a tesseract"), 48)
    sum_top = T(r"$1+3+3+1=2^3$", 58)
    sum_bot = T(r"$1+4+6+4+1=2^4$", 60)
    names3 = [
        ((0, 1.12), "triangle"),
        ((1.12, 1.88), "hexagon"),
        ((1.88, 3), "triangle"),
    ]
    names4 = [
        ((0, 1.1), "tetrahedron"),
        ((1.1, 1.86), "truncated tetrahedron"),
        ((1.86, 2.14), "octahedron"),
        ((2.14, 2.9), "truncated tetrahedron"),
        ((2.9, 4), "tetrahedron"),
    ]
    name_masks = {n: T(words(n), 58) for _, n in names3 + names4}
    seg3 = [(when_u(a / 3, ts, us), when_u(b / 3, ts, us), n) for (a, b), n in names3]
    seg4 = [(when_u(a / 4, ts, us), when_u(b / 4, ts, us), n) for (a, b), n in names4]
    digit = {d: T(f"${d}$", 42) for d in "1346"}
    s_label = T(r"$s$", 42)

    def say(out, mask, y, colour, alpha):
        """Centred text, top at y."""
        if alpha > 0.004:
            blit_mask(out, mask, WIDTH // 2, y, colour, alpha, "centre")

    def say_pair(out, masks, y, colours, alpha):
        """Two masks side by side (words, formula), centred as a pair."""
        if alpha <= 0.004:
            return
        a, b = masks
        gap = 30
        width = a.shape[1] + gap + b.shape[1]
        x0 = WIDTH // 2 - width // 2
        ya = y + max(0, (b.shape[0] - a.shape[0]) // 2)
        yb = y + max(0, (a.shape[0] - b.shape[0]) // 2)
        blit_mask(out, a, x0, ya, colours[0], alpha)
        blit_mask(out, b, x0 + a.shape[1] + gap, yb, colours[1], alpha)

    # Gauge geometry: the top gauge's ticks sit level with the cube's corner
    # layers (the vertical axis is unmoved by the spin); the bottom's is abstract.
    top_rot0 = view(TOP_TILT, 0.0)
    top_tick = [
        float(
            project(
                np.array([0, (k - 1.5) / np.sqrt(3), 0]),
                top_rot0,
                TOP_CENTRE,
                TOP_SCALE,
                TOP_CAMERA,
            )[0][0, 1]
        )
        for k in range(4)
    ]
    bot_tick = [BOT_GAUGE[0] + (BOT_GAUGE[1] - BOT_GAUGE[0]) * k / 4 for k in range(5)]

    def gauge(layer, glow, ticks, level, colour, sec, times):
        """A vertical scale: ticks per corner layer, filled up to the current level."""
        x = GAUGE_X
        layer.line((x, ticks[0]), (x, ticks[-1]), dim_c * 0.35, 1.6)
        y_now = float(np.interp(level, np.arange(len(ticks)), ticks))
        layer.glowing((x, ticks[0]), (x, y_now), colour * 0.9, 3.0, glow, 7.0)
        for k, y in enumerate(ticks):
            passed = sec >= times[k]
            flash = np.exp(-(sec - times[k]) / 0.3) if passed else 0.0
            c = trail_c * (0.85 + 0.6 * flash) if passed else dim_c * 0.5
            layer.line((x - 9, y), (x + 9, y), c, 2.0)
            if flash > 0.02:
                glow.dot((x, y), 8 + 24 * flash, edge_c * flash)
        layer.dot((x, y_now), 5.5, edge_c)
        glow.dot((x, y_now), 12, colour * 0.8)
        return y_now

    def gauge_text(out, ticks, counts, sec, times, y_now, alpha):
        if alpha <= 0.004:
            return
        for k, (y, n) in enumerate(zip(ticks, counts)):
            passed = sec >= times[k]
            c = trail_c if passed else dim_c * 0.9
            m = digit[str(n)]
            blit_mask(out, m, GAUGE_X - 44, int(y - m.shape[0] / 2), c, alpha, "centre")
        blit_mask(
            out,
            s_label,
            GAUGE_X + 34,
            int(y_now - s_label.shape[0] / 2),
            ink_c,
            0.85 * alpha,
            "centre",
        )

    # --- The flat world: a cube standing on its corner, a sheet rising -------------

    def top_scene(out, glow, sec, s3, rest, settle):
        rot = view(TOP_TILT, spin_angle(sec, phase_top))
        proj = lambda P: project(P, rot, TOP_CENTRE, TOP_SCALE, TOP_CAMERA)
        h = (s3 - 1.5) / np.sqrt(3)
        below, above = Layer(TOP_BAND), Layer(TOP_BAND)
        gold = trail_c * (0.75 + 0.35 * rest)

        shadow = []
        for v, k in e3:
            a, b = W3[v], W3[v | (1 << k)]
            lit = float(np.clip(s3 - lv3[v], 0.0, 1.0))
            m = a + lit * (b - a)
            (xa, xm, xb), _ = proj(np.array([a, m, b]))
            if lit > 0:
                below.glowing(xa, xm, gold, 2.4, glow, 6.0)
                shadow.append((a, m))
            if lit < 1:
                above.line(xm, xb, ghost_c * 0.55, 1.5)
        below.add_to(out)

        # The sheet: translucent, rimmed, gridded.
        sheet_a = 1.0 - 0.45 * settle
        ring = np.c_[
            SHEET_RADIUS * np.cos(sheet_ring),
            np.full(len(sheet_ring), h),
            SHEET_RADIUS * np.sin(sheet_ring),
        ]
        ring_xy, _ = proj(ring)
        fill(out, ring_xy, sheet_c * 0.35, 0.2 * sheet_a, lit=sheet_c * 0.6)
        above.polyline(ring_xy, sheet_c * 0.75 * sheet_a, 2.0)
        glow.polyline(ring_xy, sheet_c * 0.35 * sheet_a, 6.0)
        for g in grid:
            half_chord = np.sqrt(max(SHEET_RADIUS**2 - g * g, 0.0))
            for p, q in (
                ((g, h, -half_chord), (g, h, half_chord)),
                ((-half_chord, h, g), (half_chord, h, g)),
            ):
                (xp, xq), _ = proj(np.array([p, q]))
                above.line(xp, xq, sheet_c * 0.16 * sheet_a, 1.2)

        # The long exposure the flatlanders see: the gold edges' shadow.
        for a, m in shadow:
            pa, pm = a.copy(), m.copy()
            pa[1] = pm[1] = h
            (xa, xm), _ = proj(np.array([pa, pm]))
            above.line(xa, xm, gold * (0.35 + 0.3 * rest), 1.4)

        # Ripples where each corner touched the sheet.
        for v in range(8):
            age = sec - layer_t3[int(lv3[v])]
            if not 0 <= age < 1.8:
                continue
            r = 0.05 + 0.75 * (1 - np.exp(-age / 0.45))
            fade_r = np.exp(-age / 0.5)
            pts = np.c_[
                W3[v, 0] + r * np.cos(ripple_ring),
                np.full(len(ripple_ring), h),
                W3[v, 2] + r * np.sin(ripple_ring),
            ]
            xy, _ = proj(pts)
            above.polyline(xy, edge_c * 0.7 * fade_r, 1.6)
            glow.polyline(xy, sheet_c * 0.8 * fade_r, 5.0)
            x0, _ = proj(W3[v][None])
            glow.dot(x0[0], 10 + 28 * fade_r, edge_c * fade_r)

        # The slice itself, on the sheet.
        poly, axes = slice_polygon(s3, v3, e3, b3) if 0 < s3 < 3 else (None, None)
        if poly is not None:
            P = np.c_[poly[:, 0], np.full(len(poly), h), poly[:, 1]]
            xy, _ = proj(P)
            fill(out, xy, edge_c * 0.12, 0.55, lit=edge_c * 0.3)
            for j in range(len(xy)):
                c = axis_c[axes[j]]
                above.glowing(
                    xy[j], xy[(j + 1) % len(xy)], c, 3.6, glow, 9.0, 0.5 * c + 120
                )
            for p in xy:
                above.dot(p, 4.5, edge_c)
                glow.dot(p, 9.0, edge_c * 0.6)
        for v in range(8):  # the corners, once passed
            if s3 >= lv3[v]:
                xv, _ = proj(W3[v][None])
                above.dot(xv[0], 3.5 + 2.0 * rest, gold)
        y_now = gauge(above, glow, top_tick, s3, sheet_c, sec, layer_t3)
        x_left = ring_xy[:, 0].min()
        if x_left > GAUGE_X + 40:  # a dotted lead from the gauge to the sheet
            for x in np.arange(GAUGE_X + 16, x_left - 6, 14):
                above.line((x, y_now), (x + 6, y_now), sheet_c * 0.35, 1.2)
        above.add_to(out)
        return y_now

    # --- Our world: the slice of the tesseract ------------------------------------

    def bottom_scene(out, glow, sec, s4, rest, morph, turn):
        rot = view(BOT_TILT, spin_angle(sec, phase))
        zoom = BOT_SCALE * (1.0 - DOLLY_OUT * morph)  # pull back as it unfolds
        proj = lambda P: project(P, rot, BOT_CENTRE, zoom, BOT_CAMERA)
        F = frame_at(morph)
        X = c4 @ turn_xw(0.5 * np.pi * turn).T @ F.T
        k4 = PERSPECTIVE_4D * smoothstep(morph * 1.25 - 0.25)
        P3 = X[:, :3] / (1.0 - k4 * X[:, 3:4])
        xy_v, z_v = proj(P3)
        behind, middle, front = Layer(BOT_BAND), Layer(BOT_BAND), Layer(BOT_BAND)

        # The long exposure, depth-shaded; it takes the axis colours in the finale.
        tint = smoothstep((sec - MORPH[0]) / 1.2)
        for v, k in e4:
            lit = float(np.clip(s4 - lv4[v], 0.0, 1.0))
            if lit <= 0:
                continue
            w = v | (1 << k)
            a, b = P3[v], P3[v] + lit * (P3[w] - P3[v])
            (xa, xb), (za, zb) = proj(np.array([a, b]))
            depth = float(np.clip(0.5 + 0.45 * (za + zb), 0, 1))
            base = trail_c * (1 - 0.7 * tint) + axis_c[k] * 0.7 * tint
            c = base * (0.45 + 0.55 * depth) * (0.8 + 0.3 * rest)
            width = 1.8 + 1.6 * depth + 0.8 * rest
            target = front if za + zb > 0 else behind
            core = edge_c * 0.55 * depth * rest if rest > 0 else None
            target.glowing(xa, xb, c, width, glow, 5.0 + 3 * depth, core)
        behind.add_to(out)

        # The slice, as glass.
        faces = slice_faces(s4, v4, e4, b4) if 0 < s4 < 4 else []
        drawn = []
        for poly, normal, i, side in faces:
            xy, _ = proj(poly)
            n = rot @ normal
            tone = axis_c[i] * (0.6 + 0.4 * side)
            drawn.append((n[2] > 0, xy, tone, n))
        for is_front, xy, tone, n in drawn:
            if is_front:
                continue
            fill(out, xy, tone * 0.1, 0.6, lit=tone * 0.3)
            for j in range(len(xy)):
                middle.line(xy[j], xy[(j + 1) % len(xy)], tone * 0.5, 1.8)
        middle.add_to(out)
        for is_front, xy, tone, n in drawn:
            if not is_front:
                continue
            diffuse = max(0.0, float(n @ light))
            spec = max(0.0, float(n @ half)) ** 28
            dark = tone * (0.12 + 0.25 * diffuse)
            bright = tone * (0.3 + 0.55 * diffuse) + edge_c * 0.45 * spec
            fill(out, xy, dark, 0.5 + 0.15 * diffuse, lit=bright)
        for is_front, xy, tone, n in drawn:
            if not is_front:
                continue
            rim = 1.0 - abs(float(n[2]))  # grazing faces get brighter edges
            c = tone * (0.85 + 0.4 * rim)
            for j in range(len(xy)):
                a, b = xy[j], xy[(j + 1) % len(xy)]
                front.glowing(a, b, c, 3.4, glow, 10.0, 0.45 * edge_c + 0.4 * tone)

        # Corners of the slice (where it cuts the edges).
        for v, k in e4:
            lit = s4 - lv4[v]
            if 0 < lit < 1:
                p = P3[v] + lit * (P3[v | (1 << k)] - P3[v])
                xp, _ = proj(p[None])
                front.dot(xp[0], 5.0, edge_c)
                glow.dot(xp[0], 10.0, edge_c * 0.6)

        # The tesseract's corners: a flash and sparks as each enters our world.
        for v in range(16):
            age = sec - layer_t4[int(lv4[v])]
            if age < 0:
                continue
            front.dot(xy_v[v], 3.6 + 2.6 * rest, trail_c * (0.9 + 0.3 * rest))
            flash = np.exp(-age / 0.32)
            if flash > 0.02:
                glow.dot(xy_v[v], 9 + 18 * flash, edge_c * 0.8 * flash)
            if age < 1.8:
                tau = 0.45
                reach = spark_speed[v] * tau * (1 - np.exp(-age / tau))
                pts = P3[v] + spark_dir[v] * reach[:, None] * 0.9
                xs, _ = proj(pts)
                bright = np.exp(-age / 0.55)
                for j in range(n_sparks):
                    front.dot(xs[j], spark_size[v, j] * (0.5 + bright), edge_c * bright)
                    glow.dot(xs[j], 6.0, trail_c * 0.7 * bright)
        y_now = gauge(front, glow, bot_tick, s4, axis_c[3], sec, layer_t4)
        front.add_to(out)
        return y_now

    def render(frame):
        sec = frame / (FRAME_COUNT - 1) * STORY  # story time
        u = u_at(sec, ts, us)
        s3, s4 = 3 * u, 4 * u
        rest = float(smoothstep((sec - PASS_END) / REVEAL))
        morph, turn = ramp(sec, MORPH), ramp(sec, TURN)
        fade = float(smoothstep((STORY - sec) / FADE))
        out = bg.copy()
        glow = Layer((0, HEIGHT), 0.5)

        y_top = top_scene(out, glow, sec, s3, rest, morph)
        y_bot = bottom_scene(out, glow, sec, s4, rest, morph, turn)

        g = glow.img.astype(np.float32)
        bloom = 0.95 * cv2.GaussianBlur(g, (0, 0), 3.0)
        bloom += 0.75 * cv2.GaussianBlur(g, (0, 0), 12.0)
        bloom = cv2.resize(bloom, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        out += (1.0 + 0.35 * rest) * bloom

        # Text.
        top_in = 1.0
        ending = float(smoothstep((sec - (PASS_END + 0.35)) / 0.5))
        say_pair(out, head_top, TOP_TEXT[0], (dim_c, sheet_c), top_in * (1 - ending))
        say(out, end_top, TOP_TEXT[0], ink_c, ending)
        say_pair(out, head_bot, BOT_TEXT[0], (dim_c, axis_c[3]), 1 - ending)
        say(out, end_bot, BOT_TEXT[0], ink_c, ending)
        for start, end, name in seg3:
            alpha = window(sec, start if start > 0 else -1, min(end, PASS_END + 0.2))
            say(out, name_masks[name], TOP_TEXT[1], ink_c, alpha * top_in)
        for start, end, name in seg4:
            alpha = window(sec, start if start > 0 else -1, min(end, PASS_END + 0.2))
            say(out, name_masks[name], BOT_TEXT[1], ink_c, alpha)
        sums = window(sec, PASS_END + 0.45, 99, 0.5)
        say(out, sum_top, TOP_TEXT[1], trail_c, sums)
        say(out, sum_bot, BOT_TEXT[1], trail_c, sums)
        gauge_text(out, top_tick, (1, 3, 3, 1), sec, layer_t3, y_top, 1.0)
        gauge_text(out, bot_tick, (1, 4, 6, 4, 1), sec, layer_t4, y_bot, 1.0)
        return np.clip(bg_flat + (out - bg_flat) * fade, 0, 255).astype(np.uint8)

    render_frames(settings, render, FRAME_COUNT)

    def layer_pans(dim, k, when):
        if dim == 3:
            chosen = np.nonzero(lv3 == k)[0]
            x = (W3[chosen] @ view(TOP_TILT, spin_angle(when, phase_top)).T)[:, 0]
        else:
            chosen = np.nonzero(lv4 == k)[0]
            P = c4[chosen] @ b4.T
            x = (P @ view(BOT_TILT, spin_angle(when, phase)).T)[:, 0]
        return [float(np.clip(v, -1, 1)) for v in x]

    layers3 = [  # the soundtrack runs in real seconds
        (PACE * layer_t3[k], (1, 3, 3, 1)[k], layer_pans(3, k, layer_t3[k]))
        for k in range(4)
    ]
    layers4 = [
        (PACE * layer_t4[k], (1, 4, 6, 4, 1)[k], layer_pans(4, k, layer_t4[k]))
        for k in range(5)
    ]
    style = settings.audio_tag if settings.audio_tag in STYLES else STYLE
    track = soundtrack(layers3, layers4, style, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


if __name__ == "__main__":
    generate()
