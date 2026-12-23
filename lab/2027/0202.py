"""
1729 Is Not a Dull Number

1729 is the smallest number that is a sum of two cubes in two different ways:
1³ + 12³ = 9³ + 10³. Here are 1729 glass cubes, stacked as a 12 × 12 × 12 block plus
one gold cube, then rebuilt as a 10 × 10 × 10 block and a 9 × 9 × 9 block.

G. H. Hardy once went to visit Ramanujan, who was ill, in taxi number 1729, and
remarked that it seemed a rather dull number. No, Ramanujan replied, it is very
interesting, for exactly this reason. Such numbers are now called taxicab numbers.

Read it the other way and 1729 is a near miss: 9³ + 10³ = 12³ + 1. Two cubes never
add up to a cube (the cube case of Fermat's Last Theorem), and these miss by one.

Listen: a soft piano note as each layer of cubes is laid, a choir holding the cube
sides as a chord, and a flute for the gold cube.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#taxicabnumber #ramanujan #numbertheory #mathart #randomplots
"""

import gc

import cv2
import numpy as np
from loguru import logger

from common import audio
from common.image_processing import ImageProcessingSettings
from common.music import Scale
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

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "Hardy rode in taxi 1729.\nHe called it dull."
HOOK_Y = 250
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0
COVER_SECONDS = 5.36  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)
WORKERS = 6  # other renders share the machine

# --- Timeline (s) ------------------------------------------------------------------
FLIGHT = 1.5  # s each cube takes to fly
OUT = (0.30, 1.95)  # cubes leave the 12-block between these times (top layers first)
BACK = (8.40, 1.95)  # ... and leave the 10 + 9 blocks to rebuild it
GOLD_OUT, GOLD_BACK = 1.05, 10.45  # the gold cube's own departures
SWEEP_B = (3.55, 5.15)  # a wave of light runs up the finished tower
SWEEP_A = (12.0, 13.6)  # ... and up the rebuilt block
END_FADE = 0.4

# --- World (unit cubes, y up) -------------------------------------------------------
GAP = 1.6  # between the 10-block and the 9-block above it
LONE_Y = 14.2  # centre height of the floating gold cube in the 12 + 1 picture
BULGE = 2.6  # how far a flying cube swings out from the axis

# --- Camera: a slow orbit, framing eased between the two arrangements --------------
FOCAL = 2350.0
CENTRE = (488.0, 950.0)  # screen point of the look-at target (left of the buttons)
ELEVATION = 24.0  # degrees
YAW0, YAW_RATE = 32.0, 15.0  # degrees, degrees per second
FRAME_A = (6.8, 51.5)  # target height, distance: 12-block + gold cube
FRAME_B = (10.4, 63.0)  # 10-block + 9-block tower
LIGHT = np.array([-0.45, 0.80, 0.40])  # key light direction (world, towards the light)


def _softbox(azimuth, height):
    a = np.radians(azimuth)
    v = np.array([np.cos(a), height, np.sin(a)])
    return v / np.linalg.norm(v)


# Broad lights the glass reflects: (direction, BGR colour, gain).
SOFTBOXES = [
    (_softbox(20.0, 2.6), np.array([1.0, 0.95, 0.9]), 0.30),  # overhead, for the tops
    (_softbox(70.0, -0.42), np.array([0.95, 0.92, 0.85]), 0.32),  # low, for the sides
    (_softbox(200.0, -0.42), np.array([1.0, 0.8, 0.85]), 0.26),
    (_softbox(310.0, -0.42), np.array([0.85, 0.95, 1.0]), 0.26),
]

# --- Look --------------------------------------------------------------------------
TEAL = "#38e0d2"  # the 1000 cubes of 10³
VIOLET = "#b67bff"  # the 729 cubes of 9³
GOLD = "#ffbf45"  # the single cube, 1³
WHITE = np.array([1.0, 1.0, 1.0], np.float32)
BG_CENTRE, BG_EDGE = "#0d1430", "#020308"
DUST = 170

# Unit-cube corners (bit 0: x, bit 1: y, bit 2: z) and faces as corner cycles.
CORNERS = (
    np.array([[(i >> 0) & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], float)
    - 0.5
)
FACES = np.array(
    [[1, 3, 7, 5], [0, 4, 6, 2], [2, 6, 7, 3], [0, 1, 5, 4], [4, 5, 7, 6], [0, 2, 3, 1]]
)
NORMALS = np.array(
    [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float
)


def block(side, base_y):
    """Centres of a side^3 block of unit cubes, centred on the y axis, from base_y up."""
    r = np.arange(side) - (side - 1) / 2
    x, y, z = np.meshgrid(r, np.arange(side) + 0.5 + base_y, r, indexing="ij")
    return np.stack([x.ravel(), y.ravel(), z.ravel()], 1)


def ease(u):
    """Smootherstep: zero velocity and acceleration at both ends."""
    u = np.clip(u, 0.0, 1.0)
    return u * u * u * (u * (6 * u - 15) + 10)


def camera(s):
    """Camera position, right, up, forward at time s (the framing follows the blocks)."""
    m = float(smoothstep((s - 0.9) / 3.0) - smoothstep((s - 8.9) / 3.0))
    target_y = FRAME_A[0] + (FRAME_B[0] - FRAME_A[0]) * m
    dist = FRAME_A[1] + (FRAME_B[1] - FRAME_A[1]) * m
    elev = np.radians(ELEVATION + 3.0 * np.sin(2 * np.pi * s / DURATION))
    yaw = np.radians(YAW0 + YAW_RATE * s)
    target = np.array([0.0, target_y, 0.0])
    position = target + dist * np.array(
        [np.cos(elev) * np.sin(yaw), np.sin(elev), np.cos(elev) * np.cos(yaw)]
    )
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return position, right, up, forward


def project(cam, points):
    """World points (..., 3) -> screen x, y (px) and depth."""
    position, right, up, forward = cam
    d = points - position
    depth = d @ forward
    sx = CENTRE[0] + FOCAL * (d @ right) / depth
    sy = CENTRE[1] - FOCAL * (d @ up) / depth
    return sx, sy, depth


def rotations(axis, angle):
    """Rotation matrices (N, 3, 3) about principal axes (0, 1, 2) by angles (N,)."""
    c, s = np.cos(angle), np.sin(angle)
    n = len(angle)
    R = np.zeros((n, 3, 3))
    for a in range(3):
        i, j = (a + 1) % 3, (a + 2) % 3
        sel = axis == a
        R[sel, a, a] = 1
        R[sel, i, i] = c[sel]
        R[sel, j, j] = c[sel]
        R[sel, i, j] = -s[sel]
        R[sel, j, i] = s[sel]
    return R


def plan(rng):
    """
    Every cube's two homes and its flight schedule.

    Sources: the 12-block (cells sorted top layer first) and the gold cube floating
    above it. Targets: the 9-block on top takes the top 729 cells of the 12-block, the
    10-block below takes the other 999 plus the gold cube, which lands in a front
    corner. Within each group, cells are matched in (y, x, z) order, so layers restack.
    """
    big = block(12, 0.0)
    ten = block(10, 0.0)
    nine = block(9, 10.0 + GAP)
    # 12-block cells, highest first; ties by distance from the axis (centre first).
    order = np.lexsort((np.hypot(big[:, 0], big[:, 2]), -big[:, 1]))
    big = big[order]
    top, bottom = big[:729], big[729:]

    def match(src, dst):
        i = np.lexsort((src[:, 2], src[:, 0], src[:, 1]))
        j = np.lexsort((dst[:, 2], dst[:, 0], dst[:, 1]))
        return src[i], dst[j]

    # The gold cube's cell: a corner column of the 10-block, upper half, facing the
    # camera when the tower is finished.
    cam = camera(6.0)
    facing = ten @ np.array([cam[0][0], 0.0, cam[0][2]])
    corner = np.flatnonzero(
        (np.abs(ten[:, 0]) == 4.5) & (np.abs(ten[:, 2]) == 4.5) & (ten[:, 1] == 7.5)
    )
    gold_cell = corner[np.argmax(facing[corner])]
    rest = np.delete(ten, gold_cell, 0)

    src_v, dst_v = match(top, nine)
    src_t, dst_t = match(bottom, rest)
    src = np.concatenate([src_v, src_t, [[0.0, LONE_Y, 0.0]]])
    dst = np.concatenate([dst_v, dst_t, [ten[gold_cell]]])
    group = np.r_[np.zeros(729, int), np.ones(999, int), [2]]  # violet, teal, gold
    n = len(src)

    # Departures: from the 12-block, highest first; from the tower, highest first.
    jitter = rng.uniform(-0.04, 0.04, n)
    rank_out = np.argsort(np.argsort(-src[:, 1] + 0.3 * rng.random(n))) / (n - 1)
    rank_back = np.argsort(np.argsort(-dst[:, 1] + 0.3 * rng.random(n))) / (n - 1)
    leave = OUT[0] + OUT[1] * rank_out + jitter
    back = BACK[0] + BACK[1] * rank_back + jitter
    leave[-1], back[-1] = GOLD_OUT, GOLD_BACK

    # Flight shape: swing out from the axis, a small hop, a tumble of quarter turns.
    mid = 0.5 * (src + dst)
    radial = mid * np.array([1.0, 0.0, 1.0])
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-6)
    swing = BULGE * (0.6 + 0.8 * rng.random(n))
    hop = 0.6 + 1.2 * rng.random(n)
    axis = rng.integers(0, 3, n)
    turns = rng.choice([-2, -1, 1, 2], n)
    logger.info(
        f"{n} cubes: {len(src_v)} violet (9^3), {len(src_t) + 1} teal (10^3, gold incl.)"
    )
    return dict(
        src=src, dst=dst, group=group, leave=leave, back=back, radial=radial,
        swing=swing, hop=hop, axis=axis, turns=turns,
    )  # fmt: skip


def progress(p, s):
    """Each cube's position along its path at time s: 0 at home A, 1 at home B."""
    go = ease((s - p["leave"]) / FLIGHT)
    ret = ease((s - p["back"]) / FLIGHT)
    return go - ret, (go > 0) & (go < 1) | (ret > 0) & (ret < 1)


def generate(settings: ImageProcessingSettings = None):
    """
    1729 = 1³ + 12³ = 9³ + 10³, as 1729 unit glass cubes that restack. One-shot.

    Arrangement A: a 12-block (cells centred on the y axis, y in [0, 12]) and one gold
    cube floating above it. Arrangement B: a 10-block on the floor and a 9-block
    floating GAP above it. `plan` matches the top 729 cells of the 12-block to the
    9-block and the other 999 plus the gold cube to the 10-block (the gold cube takes a
    front corner of the upper half), cells in (y, x, z) order so the layers restack.
    Cube c flies A -> B over FLIGHT s from leave_c (top layers first, OUT window) and
    back B -> A from back_c (BACK window): e = ease(go) - ease(return), smootherstep.
    Its path is lerp(src, dst, e) + sin(pi e) (swing * radial + hop * y), it tumbles by
    whole quarter turns about a principal axis (so it lands aligned) and shrinks by up
    to 18% mid-flight. So the frame is a pure function of t; settings.rng only draws
    the swings, hops, tumbles and departure jitter, up front.

    Timeline: 0.3-3.8 s the block opens into the tower; 3.3 s the identity; light
    sweeps up the tower (SWEEP_B); 8.4-11.9 s the tower collapses back into the 12-block,
    the gold cube last and left over: 9³ + 10³ = 12³ + 1, a near miss of the cube case
    of Fermat's Last Theorem; a second sweep (SWEEP_A), fade over the last END_FADE s.
    The camera orbits at YAW_RATE deg/s, its framing eased between the arrangements.

    Rendering (cv2 on the render_frames thread pool, WORKERS threads): per frame the
    cubes are transformed and projected in NumPy; faces are back-face culled, and faces
    of resting cubes against a resting neighbour (lattice keys round(2 x)) are dropped.
    Cubes are painted far to near: each visible face is a dark tinted glass fill (key
    light + Fresnel + a specular glint) with a darker inset, then the cube's lit edges;
    all anti-aliased, fixed point. A floor glow pool, parallax dust, a three-scale
    bloom of the bright parts, and LaTeX text (latex_mask) on dark halos complete it.
    The opening hook is drawn by render_frames.

    Sound (`soundtrack`): a choir and pad bed whose chord is the picture's cube sides
    as harmonics of a low root f0 (12 and 1 -> 9 and 10 -> 8:10:12, a major triad), a
    felt piano note at each laid layer, and a flute for the gold cube; one-shot.
    The posted video is `--seed 0` with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    p = plan(rng)
    n = len(p["src"])

    hues = np.array([hex_to_bgr(c) for c in (VIOLET, TEAL, GOLD)], np.float32) / 255
    hue = hues[p["group"]]  # (N, 3) BGR
    light = LIGHT / np.linalg.norm(LIGHT)

    # Background: indigo glow fading to black.
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    r = np.hypot((cols - CENTRE[0]) / (0.95 * WIDTH), (rows - 820) / (0.6 * HEIGHT))
    t = smoothstep(np.clip(r, 0, 1))[..., None]
    c0, c1 = (np.array(hex_to_bgr(c), np.float32) / 255 for c in (BG_CENTRE, BG_EDGE))
    background = (c0 * (1 - t) + c1 * t).astype(np.float32)
    background_u8 = np.clip(background * 255 + 0.5, 0, 255).astype(np.uint8)

    # Dust: points in a cylinder round the blocks, drifting up and round.
    d_rad = rng.uniform(9.0, 26.0, DUST)
    d_ang = rng.uniform(0, 2 * np.pi, DUST)
    d_y = rng.uniform(-4.0, 26.0, DUST)
    d_rise = rng.uniform(0.15, 0.45, DUST)
    d_spin = rng.uniform(-0.05, 0.05, DUST)
    d_twinkle = rng.uniform(0, 2 * np.pi, DUST)
    d_hue = hues[rng.choice([0, 1, 1, 2], DUST)]

    # Text, typeset once.
    def tex(s, size):
        return latex_mask(s, size)

    eq1 = r"$1729\ =\ 1^3 + 12^3\ =\ 9^3 + 10^3$"
    eq1_mask = tex(eq1, 60)
    eq1_cuts = [
        tex(r"$1729\ =\ $", 60).shape[1],
        tex(r"$1729\ =\ 1^3$", 60).shape[1],
        tex(r"$1729\ =\ 1^3 +\ $", 60).shape[1],
        tex(r"$1729\ =\ 1^3 + 12^3$", 60).shape[1],
        tex(r"$1729\ =\ 1^3 + 12^3\ =\ $", 60).shape[1],
        tex(r"$1729\ =\ 1^3 + 12^3\ =\ 9^3$", 60).shape[1],
        tex(r"$1729\ =\ 1^3 + 12^3\ =\ 9^3 +\ $", 60).shape[1],
    ]
    cream = np.array(hex_to_bgr("#f4f0e7"), np.float32) / 255
    gold, teal, violet = hues[2], hues[1], hues[0]

    def column_colours(width, cuts, colours):
        out = np.empty((width, 3), np.float32)
        edges = [0] + list(cuts) + [width]
        for k, colour in enumerate(colours):
            out[edges[k] : edges[k + 1]] = colour
        return out

    eq1_colour = column_colours(
        eq1_mask.shape[1], eq1_cuts,
        [cream, gold, cream, cream, cream, violet, cream, teal],
    )  # fmt: skip
    eq2 = r"$9^3 + 10^3\ =\ 12^3 + 1$"
    eq2_mask = tex(eq2, 66)
    eq2_cuts = [
        tex(r"$9^3$", 66).shape[1],
        tex(r"$9^3 +\ $", 66).shape[1],
        tex(r"$9^3 + 10^3$", 66).shape[1],
        tex(r"$9^3 + 10^3\ =\ 12^3 +\ $", 66).shape[1],
    ]
    eq2_colour = column_colours(
        eq2_mask.shape[1], eq2_cuts, [violet, cream, teal, cream, gold]
    )
    lines = {
        "small1": tex(r"$\mathrm{the\ smallest\ number\ that\ is\ two}$", 46),
        "small2": tex(r"$\mathrm{cubes\ added\ in\ two\ different\ ways}$", 46),
        "near1": tex(r"$\mathrm{two\ cubes\ never\ add\ up\ to\ a\ cube}$", 46),
        "near2": tex(r"$\mathrm{these\ two\ miss\ by\ exactly\ one}$", 46),
    }
    label_a = tex(r"$12^3 + 1^3$", 64)
    label_a_cut = tex(r"$12^3 +\ $", 64).shape[1]
    label_a_colour = column_colours(label_a.shape[1], [label_a_cut], [cream, gold])
    label_b = tex(r"$10^3 + 9^3$", 64)
    label_b_cut = tex(r"$10^3 +\ $", 64).shape[1]
    label_b_colour = column_colours(label_b.shape[1], [label_b_cut], [teal, violet])

    def halo_of(mask):
        h = cv2.GaussianBlur(np.pad(mask, 16), (0, 0), 8)
        return np.clip(h * 2.4, 0, 1)

    halos = {}

    def blit_text(frame, mask, y, colours, alpha):
        """
        Centred text with a dark halo on a uint8 frame; `colours` (0..1) is one colour
        or one per column. Only the rows the text covers are converted to float.
        """
        if alpha <= 0.003:
            return
        y0, y1 = y - 16, y + mask.shape[0] + 16
        image = frame[y0:y1].astype(np.float32) * (1 / 255)
        _blit_text(image, mask, 16, colours, alpha)
        frame[y0:y1] = np.clip(image * 255 + 0.5, 0, 255).astype(np.uint8)

    def _blit_text(image, mask, y, colours, alpha):
        key = id(mask)
        if key not in halos:
            halos[key] = halo_of(mask)
        x = int(CENTRE[0])
        blit_mask(image, halos[key], x, y - 16, (0.0, 0.0, 0.0), 0.72 * alpha, "centre")
        h, w = mask.shape
        x0 = x - w // 2
        if np.ndim(colours) == 1:
            blit_mask(image, mask, x0, y, colours, alpha)
            return
        a = alpha * mask[..., None]
        region = image[y : y + h, x0 : x0 + w]
        region *= 1 - a
        region += a * colours[None]

    def fade(s, a, b, c=None, d=None):
        v = float(smoothstep((s - a) / (b - a)))
        if c is not None:
            v *= 1 - float(smoothstep((s - c) / (d - c)))
        return v

    # Every resting cell on one lattice: keys round(2 x), offset into an array.
    OFF = np.array([14, 2, 14])
    SHAPE = (29, 52, 29)

    def keys(centres):
        return np.round(2 * centres).astype(int) + OFF

    src_keys, dst_keys = keys(p["src"]), keys(p["dst"])
    shift = 16.0  # cv2 fixed point: 4 fractional bits

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)  # one-shot: both ends included
        cam = camera(s)
        position = cam[0]
        e, flying = progress(p, s)

        # Where each cube is, how it is turned, how big.
        bump = np.sin(np.pi * e)
        centre = p["src"] + (p["dst"] - p["src"]) * e[:, None]
        centre += bump[:, None] * (
            p["swing"][:, None] * p["radial"] + p["hop"][:, None] * [0.0, 1.0, 0.0]
        )
        angle = p["turns"] * (np.pi / 2) * e
        gold_free = 1.0 - e[-1]  # the gold cube spins gently while it floats
        angle[-1] += gold_free * (0.9 * s + 0.25 * np.sin(1.7 * s))
        centre[-1, 1] += gold_free * 0.18 * np.sin(2 * np.pi * s / 2.6)
        R = rotations(p["axis"], angle)
        size = 1.0 - 0.18 * bump

        # Resting occupancy, for hiding faces between neighbours.
        resting = ~flying
        if s < GOLD_OUT or s > GOLD_BACK + FLIGHT:  # the floating gold cube is alone
            resting[-1] = False
        at_a, at_b = resting & (e < 0.5), resting & (e >= 0.5)

        # The resting blocks breathe open sideways, once each: glass seen through.
        spread_b = 0.3 * float(
            smoothstep((s - 5.0) / 0.9) - smoothstep((s - 6.9) / 0.9)
        )
        spread_a = 0.2 * float(
            smoothstep((s - 12.6) / 0.7) - smoothstep((s - 13.6) / 0.7)
        )
        centre[at_b, 0] *= 1 + spread_b
        centre[at_b, 2] *= 1 + spread_b
        centre[at_a, 0] *= 1 + spread_a
        centre[at_a, 2] *= 1 + spread_a
        # While a block is open, only its two outer shells show through the slits.
        opened = (at_a & (spread_a > 1e-3)) | (at_b & (spread_b > 1e-3))
        occ = np.zeros(SHAPE, bool)
        k_rest = np.where(at_a[:, None], src_keys, dst_keys)
        occ[tuple(k_rest[resting].T)] = True

        normals = np.einsum("nij,fj->nfi", R, NORMALS)  # (N, 6, 3)
        face_c = centre[:, None] + 0.5 * size[:, None, None] * normals
        view = position - face_c
        dist = np.linalg.norm(view, axis=2, keepdims=True)
        view /= dist
        ndv = np.einsum("nfi,nfi->nf", normals, view)
        visible = ndv > 0.02
        # A resting cube's face against a resting neighbour is never seen.
        step = np.rint(normals).astype(int)
        nb1 = np.clip(k_rest[:, None, :] + 2 * step, 0, np.array(SHAPE) - 1)
        nb2 = np.clip(k_rest[:, None, :] + 4 * step, 0, np.array(SHAPE) - 1)
        covered = occ[nb1[..., 0], nb1[..., 1], nb1[..., 2]]
        deep = covered & occ[nb2[..., 0], nb2[..., 1], nb2[..., 2]]
        sideways = step[..., 1] == 0
        covered = np.where(opened[:, None] & sideways, deep, covered)
        visible &= ~(covered & (at_a | at_b)[:, None])
        draw = np.flatnonzero(visible.any(1))

        # Shading per face: dark glass, key light, Fresnel rim, a specular glint.
        ndl = np.clip(normals @ light, 0, None)
        fres = (1 - np.clip(ndv, 0, 1)) ** 3
        refl = 2 * (normals @ light)[..., None] * normals - light
        spec = np.clip(np.einsum("nfi,nfi->nf", refl, view), 0, None) ** 48
        glow = np.zeros(n)
        for (a, b), top in ((SWEEP_B, 10.0 + GAP + 9.0), (SWEEP_A, 12.0)):
            if a - 0.3 < s < b + 0.6:
                level = -1.5 + (top + 3.0) * (s - a) / (b - a)
                glow += 0.9 * np.exp(-(((centre[:, 1] - level) / 1.3) ** 2))
        landed = np.clip(1 - np.abs(s - p["leave"] - FLIGHT) / 0.35, 0, 1)
        landed += np.clip(1 - np.abs(s - p["back"] - FLIGHT) / 0.35, 0, 1)
        glow += 0.5 * landed
        pulse = 0.5 + 0.5 * np.sin(2 * np.pi * (s - 11.9) / 1.6)
        gold_glow = 0.35 + 0.45 * fade(s, 11.6, 12.3) * pulse
        glow[-1] += gold_glow
        tone = hue[:, None] * (
            0.11 + 0.34 * ndl[..., None] + 0.10 * glow[:, None, None]
        )
        tone += (0.45 * fres + 1.1 * spec)[..., None] * (0.45 * hue[:, None] + 0.55)
        # Softboxes reflected in the glass: the mirrored view ray against a few broad
        # lights, so a flat wall of cubes shows a band that slides as the camera turns.
        mirror = 2 * ndv[..., None] * normals - view
        for direction, colour, gain in SOFTBOXES:
            g = np.exp((mirror @ direction - 1) / 0.05)
            tone += (gain * g)[..., None] * colour
        tone[-1] += hue[-1] * (0.25 + 0.5 * gold_glow)
        inner = tone * 0.62
        edge_gain = 0.72 + 0.35 * glow + 0.25 * bump
        edge = hue * edge_gain[:, None] + 0.25 * glow[:, None]
        edge[-1] = hue[-1] * (1.0 + 0.6 * gold_glow) + 0.2

        # Project every corner, painter's order (far to near).
        corners = centre[:, None] + size[:, None, None] * np.einsum(
            "nij,kj->nki", R, CORNERS
        )
        sx, sy, depth = project(cam, corners)
        pts = np.stack([sx, sy], -1)  # (N, 8, 2)
        quads = pts[:, FACES]  # (N, 6, 4, 2)
        qc = quads.mean(2, keepdims=True)
        insets = qc + 0.74 * (quads - qc)
        quads_i = np.ascontiguousarray(np.round(quads * shift), np.int32)
        insets_i = np.ascontiguousarray(np.round(insets * shift), np.int32)
        order = draw[np.argsort(-dist[draw].mean((1, 2)))]

        canvas = background_u8.copy()

        # Dust: drifting motes with parallax.
        ang = d_ang + d_spin * s
        dy = (d_y + d_rise * s + 4.0) % 30.0 - 4.0
        dust = np.stack([d_rad * np.cos(ang), dy, d_rad * np.sin(ang)], 1)
        dx_, dy_, dd = project(cam, dust)
        tw = 0.5 + 0.5 * np.sin(d_twinkle + 1.3 * s)
        for i in np.flatnonzero(dd > 1):
            rad = 1.2 + 70.0 / dd[i]
            col = d_hue[i] * (0.35 + 0.5 * tw[i]) * min(1.0, 40.0 / dd[i]) * 255
            cv2.circle(
                canvas, (int(dx_[i] * shift), int(dy_[i] * shift)), int(rad * shift),
                col.tolist(), -1, cv2.LINE_AA, 4,
            )  # fmt: skip

        # The cubes.
        tone_l = np.clip(tone * 255, 0, 255).tolist()
        inner_l = np.clip(inner * 255, 0, 255).tolist()
        edge_l = np.clip(edge * 255, 0, 255).tolist()
        vis_l = visible.tolist()
        scale = FOCAL / depth.mean(1)  # px per unit at each cube
        for c in order:
            vc = vis_l[c]
            outline = []
            for f in range(6):
                if not vc[f]:
                    continue
                cv2.fillConvexPoly(canvas, quads_i[c, f], tone_l[c][f], cv2.LINE_AA, 4)
                cv2.fillConvexPoly(
                    canvas, insets_i[c, f], inner_l[c][f], cv2.LINE_AA, 4
                )
                outline.append(quads_i[c, f])
            width = 2 if scale[c] > 70 else 1
            cv2.polylines(canvas, outline, True, edge_l[c], width, cv2.LINE_AA, 4)

        # Bloom from the bright parts, and the floor's glow pool, at quarter size.
        q = cv2.resize(canvas, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA)
        q = np.clip(q.astype(np.float32) * (1 / 255) - 0.36, 0, None)
        bloom = cv2.GaussianBlur(q, (0, 0), 2.0) * 0.9
        bloom += cv2.GaussianBlur(q, (0, 0), 7.0) * 0.8
        tiny = cv2.resize(q, (WIDTH // 16, HEIGHT // 16), interpolation=cv2.INTER_AREA)
        bloom += 0.7 * cv2.resize(
            cv2.GaussianBlur(tiny, (0, 0), 3.0), (WIDTH // 4, HEIGHT // 4),
            interpolation=cv2.INTER_LINEAR,
        )  # fmt: skip
        ring = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        pool = np.stack([11.0 * np.cos(ring), 0 * ring, 11.0 * np.sin(ring)], 1)
        fx, fy, _ = project(cam, pool)
        floor = np.zeros((HEIGHT // 4, WIDTH // 4), np.float32)
        poly = np.round(np.stack([fx, fy], 1) / 4 * shift).astype(np.int32)
        cv2.fillPoly(floor, [poly], 1.0, cv2.LINE_AA, 4)
        bloom += cv2.GaussianBlur(floor, (0, 0), 9)[..., None] * (0.10 * teal + 0.03)
        bloom = np.clip(bloom * 255, 0, 255).astype(np.uint8)
        image = cv2.add(
            canvas,
            cv2.resize(bloom, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR),
        )

        # Text.
        top = 262
        blit_text(image, eq1_mask, top, eq1_colour, fade(s, 3.25, 3.75, 8.25, 8.65))
        a = fade(s, 3.75, 4.25, 8.2, 8.6)
        blit_text(image, lines["small1"], top + 96, cream, a)
        blit_text(image, lines["small2"], top + 156, cream, a)
        blit_text(image, eq2_mask, top - 4, eq2_colour, fade(s, 8.95, 9.45))
        blit_text(image, lines["near1"], top + 100, cream, fade(s, 9.6, 10.1))
        blit_text(
            image, lines["near2"], top + 160, gold * 0.6 + 0.4, fade(s, 10.5, 11.0)
        )
        low = 1485
        blit_text(image, label_a, low, label_a_colour, fade(s, -1, 0, 3.0, 3.4))
        blit_text(image, label_a, low, label_a_colour, fade(s, 12.0, 12.5))
        blit_text(image, label_b, low, label_b_colour, fade(s, 3.8, 4.3, 8.3, 8.7))

        dim = 1 - float(smoothstep((s - (DURATION - END_FADE)) / END_FADE))
        if dim < 1:
            image = cv2.convertScaleAbs(image, alpha=dim)
        return image

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        workers=WORKERS,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    track = soundtrack(p, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def layer_times(p, which):
    """When each layer is complete: the last landing among the cubes that rest in it."""
    if which == "out":
        land, home = p["leave"] + FLIGHT, p["dst"]
    else:
        land, home = p["back"] + FLIGHT, p["src"]
    times = []
    for y in np.unique(home[:-1, 1]):
        times.append((float(land[:-1][home[:-1, 1] == y].max()), float(y)))
    return sorted(times)


def soundtrack(p, rng):
    """
    The cube sides as a chord, the layers as a rising piano line, the gold cube a flute.

    Root f0 (an A0..C1 picked by `rng`). Bed: a soft pad on 4 f0 throughout and a choir
    holding the harmonics of the picture's sides: 12 f0 (with 6 f0) while the 12-block
    and gold cube stand, 9 f0 and 10 f0 once the tower stands, then 8:10:12 f0 (a major
    triad) from the near miss to the end. Accents: a felt piano note as each layer of
    the tower (every other one) and of the rebuilt block is complete, climbing the
    major pentatonic; a piano octave at the start (with 12 f0) and at each arrival, soft 18, 20 and 24 f0 as the blocks open; a flute on the gold cube's
    landing and its return. One-shot: circular=False throughout.
    """
    root = int(rng.choice([21, 22, 23, 24]))
    f0 = float(audio.midi_to_hz(root))
    scale = Scale(root + 48, "major_pentatonic")
    track = audio.silence(DURATION)

    def put(sound, when, gain=1.0, where=0.0):
        if sound.ndim == 1:
            sound = audio.pan(sound, where)
        audio.add(track, gain * sound, when, circular=False)

    put(audio.pad(4 * f0, DURATION - 2.0, 0.5, attack=1.2, release=2.0,
                  brightness=0.3), 0.0, 0.55)  # fmt: skip
    for when, hold, ks in (
        (0.0, 3.6, (6, 12)),
        (3.4, 5.4, (9, 10)),
        (8.9, 5.3, (8, 10, 12)),
    ):
        for k in ks:
            put(audio.choir(k * f0, hold, 0.5, attack=1.0, release=1.8, vowel="o"),
                when, 0.32)  # fmt: skip
    # Piano: the tower's layers climbing, then the block's layers coming back down.
    out = layer_times(p, "out")
    for i, (when, y) in enumerate(out[::2]):
        note = scale.hz(i)
        put(audio.piano(float(note), 0.45 + 0.03 * i), when, 0.5, 0.5 * (-1) ** i)
    back = layer_times(p, "back")
    for i, (when, y) in enumerate(back[::2]):
        note = scale.hz(5 - i)
        put(audio.piano(float(note), 0.5), when, 0.5, 0.5 * (-1) ** i)
    for when in (out[-1][0] + 0.05, back[-1][0] + 0.05):
        put(audio.piano(4 * f0, 0.55, 5.0), when, 0.5)
        put(audio.piano(8 * f0, 0.45, 5.0), when, 0.4)
    # The blocks breathing open: the sides an octave up, softly.
    put(audio.piano(18 * f0, 0.35, 3.5), 5.6, 0.3, -0.35)
    put(audio.piano(20 * f0, 0.35, 3.5), 5.95, 0.3, 0.35)
    put(audio.piano(24 * f0, 0.35, 3.5), 13.0, 0.28, 0.3)
    # The opening picture, 12 and 1: a soft piano octave and fifth at once.
    put(audio.piano(4 * f0, 0.4, 4.0), 0.03, 0.4)
    put(audio.piano(12 * f0, 0.4, 4.0), 0.03, 0.35, 0.2)
    # The gold cube: a flute on 16 f0 when it lands, and held at the end.
    put(audio.flute(16 * f0, 0.5, 1.6), GOLD_OUT + FLIGHT - 0.05, 0.35, -0.3)
    put(audio.flute(16 * f0, 0.55, 2.6), GOLD_BACK + FLIGHT - 0.05, 0.38, -0.3)
    put(audio.flute(20 * f0, 0.45, 1.6), GOLD_BACK + FLIGHT + 1.7, 0.28, -0.3)

    track = audio.lowpass(track, 5000.0, circular=False)
    room = audio.reverb(track, rng, 3.2, 0.32, tone=4500.0, circular=False)
    return audio.master(audio.fade(room, 0.0, 0.45), loop=False)


if __name__ == "__main__":
    generate()
