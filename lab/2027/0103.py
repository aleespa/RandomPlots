"""
A Drunk Man Always Finds His Way Home

Thousands of random walkers leave home at the same moment. Every step is a coin toss:
north, south, east or west on a flat grid (top), and also up or down in open space
(bottom). A walker lights up white the first time its random walk stumbles back home.

On the flat grid the white keeps spreading, and in 1921 George Pólya proved that every
walker gets home eventually: a random walk in two dimensions returns with probability 1.
In three dimensions only about 34% ever come back; the rest drift away forever. In
Shizuo Kakutani's words, a drunk man will find his way home, but a drunk bird may get
lost forever. Happy New Year, and safe travels home.

Listen: a soft pad breathes under a handpan, struck whenever one of the bright walkers
finds home. The bird's notes stop early; the man's keep coming.

Made with Python, NumPy, Numba & OpenCV. Sound synthesized in NumPy.
#randomwalk #probability #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
from loguru import logger
from numba import njit, prange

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

DURATION = 15.0
COVER_SECONDS = 8.57  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

HOOK = "A drunk man always gets home\nA drunk bird might not"
HOOK_Y = 236
HOOK_COLOUR = "#eef6ff"

# --- The walks ---------------------------------------------------------------------
STEPS = 65536  # every walker takes this many steps
WALKERS = 4096  # per world
CHUNK = 512  # walkers generated at a time
TRAILS = 8  # walkers drawn with a trail, a stratified sample of the first CHUNK
TRAIL_WINDOW = 0.2  # a trail shows the last 20% of the steps taken (at least 24)
TRAIL_POINTS = 520

# --- Clock (s): log(1 + n) grows steadily, then eases to a stop at LAND --------------
EASE = (10.2, 13.0)
LAND = EASE[1]
TITLES_OUT = (4.0, 4.6)  # the two names fade out ...
END_IN = (4.7, 5.3)  # ... and the limits fade in under the counters, to stay
FADE_OUT = 0.4  # the last seconds fade to black

ROOTS = (50, 52, 53)  # D3, E3, F3: the soundtrack's key

# --- Look --------------------------------------------------------------------------
BG_TOP, BG_BOTTOM = "#070d1f", "#010207"
ICE = np.array(hex_to_bgr("#2a5cff"), np.float32) / 255  # not home yet
SILVER = np.array(hex_to_bgr("#eaf3ff"), np.float32) / 255  # has been home
GLASS = np.array(hex_to_bgr("#9fc8ff"), np.float32) / 255
TEXT = np.array(hex_to_bgr("#e6f0ff"), np.float32) / 255 * 1.05
EXPOSURE = 1.25
SPECK_GAIN = (2.4, 2.6)  # walkers not yet home, walkers that have been home
SPECK_BLUR = 0.75  # px
SPECK_KNEE = 0.5
LINE_GAIN = 1.4
SPREAD = 2.35  # one world unit is SPREAD standard deviations of the walk

# Two worlds, one above the other: the ground (2D) and the sky (3D), small enough that
# the text under the second one stays above Instagram's caption (y < 1450).
GROUND = dict(
    dim=2,
    cx=540.0,
    cy=610.0,
    scale=215.0,
    depth=6.0,
    tilt=np.radians(47),
    yaw=(0.35, 0.9),
)
SKY = dict(
    dim=3,
    cx=540.0,
    cy=1130.0,
    scale=116.0,
    depth=6.0,
    tilt=np.radians(19),
    yaw=(0.5, 2.1),
)
PLATE = 1.28  # world radius of the glass ground
CUBE = 1.0  # half-size of the glass sky box


@njit(nogil=True, parallel=True, cache=True)
def walk(steps, need):
    """
    Lattice random walks from the origin: step code s moves axis s // 2 by +1 (s even)
    or -1 (s odd). Returns the positions after each step count in `need` (sorted) and
    the first-return time T (steps; -1 if the walk never comes home within its steps).
    """
    count, length = steps.shape
    out = np.zeros((count, len(need), 3), np.int32)
    first = np.full(count, -1, np.int64)
    for w in prange(count):
        p = np.zeros(3, np.int64)
        j = 0
        while j < len(need) and need[j] == 0:
            j += 1
        for i in range(length):
            s = steps[w, i]
            p[s >> 1] += 1 - 2 * (s & 1)
            if first[w] < 0 and p[0] == 0 and p[1] == 0 and p[2] == 0:
                first[w] = i + 1
            while j < len(need) and need[j] == i + 1:
                out[w, j, 0] = p[0]
                out[w, j, 1] = p[1]
                out[w, j, 2] = p[2]
                j += 1
    return out, first


def clock():
    """Tabulated n(s): log(1 + n) rises at a constant rate, eases to rest over EASE and
    reaches STEPS exactly at LAND. Returns (s grid, log(1 + n) on it)."""
    s = np.linspace(0.0, DURATION, 30001)
    rate = 1.0 - smoothstep((s - EASE[0]) / (EASE[1] - EASE[0]))
    h = np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(s))])
    h *= np.log1p(STEPS) / np.interp(LAND, s, h)
    return s, np.minimum(h, np.log1p(STEPS))


def steps_at(s, grid):
    return np.minimum(np.expm1(np.interp(s, *grid)), STEPS)


def time_of(n, grid):
    """When the clock reaches step n (inverse of steps_at)."""
    s, h = grid
    upto = s <= LAND
    n = np.asarray(n, float)
    when = np.interp(np.log1p(np.minimum(n, STEPS)), h[upto], s[upto])
    return np.where(n <= STEPS, when, np.inf)  # never home: never


def simulate(rng, dim, need):
    """WALKERS walks in `dim` dimensions: positions at `need`, first returns, and the
    full paths of TRAILS walkers picked evenly by first-return rank from the first CHUNK.
    """
    positions, first, pool = [], [], None
    for c in range(WALKERS // CHUNK):
        steps = rng.integers(0, 2 * dim, (CHUNK, STEPS), dtype=np.uint8)
        p, t = walk(steps, need)
        positions.append(p[..., :dim])
        first.append(t)
        if c == 0:
            pool = steps
    first = np.concatenate(first)
    key = np.where(first[:CHUNK] > 0, first[:CHUNK], STEPS + 1)
    order = np.argsort(key, kind="stable")
    pick = order[((np.arange(TRAILS) + 0.5) / TRAILS * CHUNK).astype(int)]
    moves = np.zeros((TRAILS, STEPS, dim), np.int32)
    codes = pool[pick].astype(np.int64)
    for axis in range(dim):
        moves[..., axis] = np.where(codes // 2 == axis, 1 - 2 * (codes % 2), 0)
    paths = np.concatenate(
        [np.zeros((TRAILS, 1, dim), np.int32), np.cumsum(moves, axis=1)], axis=1
    )
    return np.concatenate(positions), first, pick, paths


def camera(world, s):
    """Rotation for a world at time s: yaw about the vertical (z) axis, then the tilt."""
    yaw0, yaw1 = world["yaw"]
    yaw = yaw0 + (yaw1 - yaw0) * s / DURATION
    tilt = world["tilt"]
    cy, sy, ct, st = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
    # world (x, y, z) -> screen x, screen up, depth (positive = away from us)
    return np.array(
        [
            [cy, -sy, 0.0],
            [sy * st, cy * st, ct],
            [sy * ct, cy * ct, -st],
        ]
    )


def project(world, rotation, points):
    """(N, 3) world points -> screen x, y (px) and depth (world units)."""
    c = points @ rotation.T
    f = world["depth"] / (world["depth"] + c[:, 2])
    x = world["cx"] + world["scale"] * c[:, 0] * f
    y = world["cy"] - world["scale"] * c[:, 1] * f
    return x, y, c[:, 2]


def lift(points, dim):
    """Lattice points (N, dim) -> (N, 3) floats."""
    points = np.asarray(points, np.float64)
    if dim == 3:
        return points
    return np.concatenate([points, np.zeros((len(points), 1))], axis=1)


def spread(n, dim):
    """Lattice units per world unit after n steps: SPREAD standard deviations."""
    return SPREAD * np.sqrt((n + 1.2) / dim)


def splat(maps, x, y, weight):
    """Bilinear point splat into flat (HEIGHT * WIDTH) maps (in place)."""
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    x0, y0 = x0.astype(np.int64), y0.astype(np.int64)
    idx, wts = [], []
    for ox, oy, w in (
        (0, 0, (1 - fx) * (1 - fy)),
        (1, 0, fx * (1 - fy)),
        (0, 1, (1 - fx) * fy),
        (1, 1, fx * fy),
    ):
        ix, iy = x0 + ox, y0 + oy
        ok = (ix >= 0) & (ix < WIDTH) & (iy >= 0) & (iy < HEIGHT)
        idx.append((iy * WIDTH + ix)[ok])
        wts.append((w * weight)[ok])
    maps += np.bincount(
        np.concatenate(idx), np.concatenate(wts), minlength=HEIGHT * WIDTH
    ).astype(np.float32)


def sprite(sigma):
    r = int(3 * sigma) + 1
    t = np.arange(-r, r + 1, dtype=np.float32)
    g = np.exp(-0.5 * (t / sigma) ** 2)
    return np.outer(g, g)


def add_sprite(image, spr, x, y, colour, gain):
    r = spr.shape[0] // 2
    xi, yi = int(round(x)), int(round(y))
    x0, y0 = max(xi - r, 0), max(yi - r, 0)
    x1, y1 = min(xi + r + 1, WIDTH), min(yi + r + 1, HEIGHT)
    if x0 >= x1 or y0 >= y1:
        return
    patch = spr[y0 - yi + r : y1 - yi + r, x0 - xi + r : x1 - xi + r]
    image[y0:y1, x0:x1] += gain * patch[..., None] * colour


def polyline(layer, x, y, colour, thickness=1):
    pts = np.stack([x, y], 1) * 16
    pts = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
    c = tuple(float(np.clip(v, 0, 255)) for v in colour)
    cv2.polylines(layer, [pts], False, c, thickness, cv2.LINE_AA, 4)


def bloom(emission):
    """Two-scale glow from quarter- and eighth-size copies."""
    small = cv2.resize(
        emission, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA
    )
    near = cv2.GaussianBlur(small, (0, 0), 2.5)
    tiny = cv2.resize(small, (WIDTH // 16, HEIGHT // 16), interpolation=cv2.INTER_AREA)
    far = cv2.GaussianBlur(tiny, (0, 0), 2.5)
    near = cv2.resize(near, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    far = cv2.resize(far, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    return 0.55 * near + 0.5 * far


def digit_masks(size):
    """Masks of 0..9 in Computer Modern, equal-width cells on one baseline."""
    row = latex_mask(r"$0\,1\,2\,3\,4\,5\,6\,7\,8\,9$", size)
    ink = row.max(0) > 0.02
    edges = np.flatnonzero(np.diff(ink.astype(int)))
    starts, ends = edges[0::2] + 1, edges[1::2] + 1
    cell = int(0.5 * size) + 2
    digits = []
    for a, b in zip(starts, ends):
        glyph = row[:, a:b]
        box = np.zeros((row.shape[0], cell), np.float32)
        x = (cell - glyph.shape[1]) // 2
        box[:, x : x + glyph.shape[1]] = glyph
        digits.append(box)
    assert len(digits) == 10, len(digits)
    return digits


def number_mask(value, digits, prefix, suffix, size, descent=0):
    """prefix + value with thin thousands gaps + suffix on one baseline; `descent` is
    how far the suffix's ink reaches below the baseline (px)."""
    text = str(int(value))
    middle = []
    for i, d in enumerate(text):
        if i and (len(text) - i) % 3 == 0:
            middle.append(np.zeros((digits[0].shape[0], size // 5), np.float32))
        middle.append(digits[int(d)])
    middle = np.hstack(middle)
    parts = [(prefix, 0), (middle, 0), (suffix, descent)]
    above = max(m.shape[0] - d for m, d in parts)
    gap = np.zeros((above + descent, size // 3), np.float32)
    out = []
    for m, d in parts:
        out += [np.pad(m, ((above - (m.shape[0] - d), descent - d), (0, 0))), gap]
    return np.hstack(out[:-1])


def generate(settings: ImageProcessingSettings = None):
    """
    Pólya's recurrence theorem, watched: 4096 simple random walks on Z^2 (a tilted glass
    ground) and 4096 on Z^3 (a rotating glass sky box), all leaving the origin at once.
    A walker turns from ice blue to silver the first time it is back at the origin; the
    counters give the fraction that has been home. Pólya (1921): the return probability
    is 1 in one and two dimensions and 1 - 1/u_3 = 0.3405... on Z^3 (u_3 the expected
    number of visits, a Watson integral). On Z^2 the convergence is slow,
    P(no return by n) ~ pi / ln n, so after 65536 steps ~77% have been home (and the
    count keeps creeping up), while on Z^3 the count is frozen at ~34% after a few
    hundred steps.

    Simulation (up front, the only use of settings.rng): per world, WALKERS walks of
    STEPS steps from uint8 step codes drawn by settings.rng in chunks, run by a Numba
    kernel that records each walker's first-return time and its position at exactly
    the step counts the frames need. TRAILS walkers per world, a stratified sample by
    first-return rank of the first chunk, keep their full paths for trails.

    Time: one-shot. A clock n(s) with log(1 + n) rising at a constant rate (about one
    e-fold a second) that eases to rest at LAND = 13 s on n = 65536; positions between
    whole steps are smoothstep-interpolated, so the first hops read as hops. The view
    zooms out as sqrt(n) (one world unit = SPREAD standard deviations), so the cloud
    keeps its size: Brownian self-similarity. The ground carries grid lines at spacings
    10^k that fade in and out with their on-screen spacing (a map scale); the sky shows
    lattice nodes in the first second. Both worlds turn slowly. Each trail walker's
    first return sends a ripple out of the home light; the home light pulses with the
    population's rate of first returns. Limits fade in at END_IN; the last 0.4 s fades.

    Render: NumPy + cv2 per frame on the render_frames thread pool: walkers bilinearly
    splatted, trails and glass edges as anti-aliased cv2 polylines, sprites for the
    home lights and trail heads, a two-scale bloom from downsampled copies, tone
    mapping 1 - exp(-EXPOSURE x). Text: Computer Modern masks (latex_mask) built once.

    Sound: `soundtrack`. The posted soundtrack is `--seed 0` with the default audio
    seed.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    grid = clock()

    # Every step count any frame needs (floor and next step), at this FPS.
    times = DURATION * np.arange(FRAME_COUNT) / (FRAME_COUNT - 1)
    n_frames = steps_at(times, grid)
    base = np.floor(n_frames).astype(np.int64)
    need = np.unique(np.concatenate([base, np.minimum(base + 1, STEPS)]))
    worlds = []
    for world in (GROUND, SKY):
        dim = world["dim"]
        positions, first, pick, paths = simulate(rng, dim, need)
        home = np.where(first > 0, first, np.inf)
        worlds.append(
            dict(
                world,
                positions=positions,
                home=home,
                trail_home=home[pick],
                paths=paths,
                trail_times=time_of(home[pick], grid),
            )
        )
        logger.info(
            f"{dim}D: {np.mean(first > 0):.1%} home within {STEPS} steps, trail walkers "
            f"home at steps {sorted(int(t) for t in first[pick] if t > 0)}"
        )

    def fraction(world, n):
        return float(np.mean(world["home"] <= n))

    def return_rate(world, s):
        """Population first returns per second (fraction), centred difference."""
        a, b = steps_at(max(s - 0.08, 0), grid), steps_at(s + 0.08, grid)
        return (fraction(world, b) - fraction(world, a)) / 0.16

    # Background: vertical gradient, vignette, a faint glow behind each world.
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    top, bottom = (
        np.array(hex_to_bgr(c), np.float32) / 255 for c in (BG_TOP, BG_BOTTOM)
    )
    v = (rows / (HEIGHT - 1))[..., None]
    background = top * (1 - v) + bottom * v
    vignette = 1 - 0.5 * (((cols - 540) / WIDTH) ** 2 + ((rows - 960) / HEIGHT) ** 2)
    background *= vignette[..., None]
    for world in worlds:
        r2 = ((cols - world["cx"]) / 520) ** 2 + ((rows - world["cy"]) / 420) ** 2
        background += 0.035 * np.exp(-r2 * 2.5)[..., None] * GLASS
    background = background.astype(np.float32)

    # The glass ground: its outline doesn't change under yaw, so it is drawn once.
    ground = worlds[0]
    rim_angle = np.linspace(0, 2 * np.pi, 400)
    rim_pts = np.stack(
        [PLATE * np.cos(rim_angle), PLATE * np.sin(rim_angle), 0 * rim_angle], 1
    )
    rx, ry, rz = project(ground, camera(ground, 0.0), rim_pts)
    plate = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    fill = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.fillPoly(fill, [np.stack([rx, ry], 1).astype(np.int32)], 255)
    fill = cv2.GaussianBlur(fill.astype(np.float32) / 255, (0, 0), 3)
    plate += 0.05 * fill[..., None] * GLASS
    rim_layer = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    light = np.array([-0.6, -0.8])
    for i in range(0, len(rim_angle) - 1, 8):
        seg = slice(i, i + 9)
        dx, dy = rx[seg].mean() - ground["cx"], ry[seg].mean() - ground["cy"]
        facing = (dx * light[0] + dy * light[1]) / np.hypot(dx, dy)
        gain = 0.22 + 0.6 * max(facing, 0) ** 3 + 0.1 * (rz[seg].mean() < 0)
        polyline(rim_layer, rx[seg], ry[seg], 255 * gain * GLASS, 2)
    rim = 0.9 * rim_layer.astype(np.float32) / 255
    static = (background + plate + rim + bloom(rim)).astype(np.float32)
    speck_colours = np.stack([ICE * SPECK_GAIN[0], SILVER * SPECK_GAIN[1]], 1)

    # Sprites and text, built once.
    core, halo, head = sprite(2.2), sprite(11.0), sprite(2.0)
    digits = digit_masks(52)
    small_digits = digit_masks(40)
    home_word = latex_mask(r"$\mathrm{have\ been\ home}$", 46)
    percent = latex_mask(r"$\%$", 52)
    after = latex_mask(r"$\mathrm{after}$", 40)
    moves = latex_mask(r"$\mathrm{steps}$", 40)
    descent = moves.shape[0] - latex_mask(r"$\mathrm{stes}$", 40).shape[0]
    titles = [
        latex_mask(r"$\mathrm{a\ drunk\ man\ on\ a\ grid}$", 40),
        latex_mask(r"$\mathrm{a\ drunk\ bird\ in\ the\ sky}$", 40),
    ]
    limits = [
        latex_mask(r"$\mathrm{the\ man{,}\ eventually\text{:}}\ 100\%$", 46),
        latex_mask(r"$\mathrm{the\ bird{,}\ eventually\text{:}}\ 34\%$", 46),
    ]
    percent_cache = {}

    def percent_mask(value):
        if value not in percent_cache:
            parts = [digits[int(d)] for d in str(value)]
            parts.append(np.pad(percent, ((0, 0), (6, 0))))
            h = max(m.shape[0] for m in parts)
            parts = [np.pad(m, ((h - m.shape[0], 0), (0, 0))) for m in parts]
            percent_cache[value] = np.hstack(parts)
        return percent_cache[value]

    for value in range(101):  # threads only read the cache
        percent_mask(value)
    # Text positions (px): title above-left, counter below each world.
    title_xy = [(70, 392), (70, 935)]
    counter_y = [846, 1333]
    limit_y = [908, 1397]

    def counter(value):
        num = percent_mask(value)
        word = home_word
        h = max(num.shape[0], word.shape[0])
        word = np.pad(word, ((h - word.shape[0], 0), (0, 0)))
        num = np.pad(num, ((h - num.shape[0], 0), (0, 0)))
        gap = np.zeros((h, 22), np.float32)
        return np.hstack([num, gap, word])

    def draw_world(world, s, n, lines, maps, emission):
        dim = world["dim"]
        rotation = camera(world, s)
        unit = spread(n, dim)
        i0 = min(int(np.floor(n)), STEPS)
        i1 = min(i0 + 1, STEPS)
        frac = float(smoothstep(n - np.floor(n)))
        j0, j1 = np.searchsorted(need, i0), np.searchsorted(need, i1)
        pos = world["positions"]
        p = (1 - frac) * pos[:, j0] + frac * pos[:, j1]
        x, y, z = project(world, rotation, lift(p, dim) / unit)
        front = np.clip(0.5 - 0.5 * z / 1.3, 0, 1) if dim == 3 else 0.6 + 0 * z
        weight = 0.55 + 0.55 * front
        is_home = world["home"] <= n
        splat(maps[0], x[~is_home], y[~is_home], weight[~is_home])
        splat(maps[1], x[is_home], y[is_home], weight[is_home])

        # Glass and lattice.
        if dim == 2:
            for k in range(0, 6):
                g = 10.0**k
                px = world["scale"] * g / unit
                alpha = float(
                    smoothstep((px - 9) / 45) * (1 - smoothstep((px - 260) / 240))
                )
                if alpha <= 0.01:
                    continue
                m = int(PLATE * unit / g)
                for i in range(-m, m + 1):
                    a = i * g / unit
                    b = np.sqrt(max(PLATE**2 - a * a, 0))
                    for seg in (([a, -b, 0], [a, b, 0]), ([-b, a, 0], [b, a, 0])):
                        sx, sy, _ = project(world, rotation, np.array(seg))
                        gain = 0.16 if i else 0.3
                        polyline(lines, sx, sy, 255 * alpha * gain * GLASS)
        else:
            corners = np.array(
                [[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float
            )
            cx_, cy_, cz_ = project(world, rotation, CUBE * corners)
            for a in range(8):
                for b in range(a + 1, 8):
                    if np.sum(corners[a] != corners[b]) == 1:
                        depth = 0.5 * (cz_[a] + cz_[b])
                        gain = 0.12 + 0.3 * float(
                            np.clip(0.5 - 0.5 * depth / CUBE, 0, 1)
                        )
                        polyline(
                            lines,
                            cx_[[a, b]],
                            cy_[[a, b]],
                            255 * gain * GLASS,
                            2 if depth < 0 else 1,
                        )
            node_px = world["scale"] / unit
            alpha = float(smoothstep((node_px - 30) / 50))
            if alpha > 0.01:
                m = int(CUBE * unit)
                r = np.arange(-m, m + 1)
                nodes = np.stack(np.meshgrid(r, r, r), -1).reshape(-1, 3)
                nx, ny, nz = project(world, rotation, nodes / unit)
                fr = np.clip(0.5 - 0.5 * nz / 1.3, 0, 1)
                for xx, yy, ff in zip(nx, ny, fr):
                    add_sprite(
                        emission, head, xx, yy, GLASS, alpha * (0.15 + 0.35 * ff)
                    )

        # Trails: the recent part of each highlighted walker's path, brighter at the head.
        for t in range(TRAILS):
            path = world["paths"][t]
            lo = int(max(0, i0 - max(24, TRAIL_WINDOW * n)))
            count = min(TRAIL_POINTS, i0 - lo + 1)
            idx = np.unique(np.linspace(lo, i0, max(count, 1)).astype(np.int64))
            head_p = (1 - frac) * path[i0] + frac * path[i1]
            pts = np.concatenate([path[idx].astype(np.float64), head_p[None]], 0)
            tx, ty, tz = project(world, rotation, lift(pts, dim) / unit)
            home_now = world["trail_home"][t] <= n
            colour = SILVER if home_now else ICE
            chunks = 6
            bounds = np.linspace(0, len(tx) - 1, chunks + 1).astype(int)
            for c in range(chunks):
                a, b = bounds[c], bounds[c + 1] + 1
                if b - a < 2:
                    continue
                fr = 1.0
                if dim == 3:
                    fr = 0.45 + 0.55 * float(
                        np.clip(0.5 - 0.5 * tz[a:b].mean() / 1.3, 0, 1)
                    )
                gain = (0.08 + 0.92 * ((c + 1) / chunks) ** 2) * fr * 0.55
                polyline(lines, tx[a:b], ty[a:b], 255 * gain * colour)
            fr = (
                1.0
                if dim == 2
                else 0.5 + 0.5 * float(np.clip(0.5 - 0.5 * tz[-1] / 1.3, 0, 1))
            )
            add_sprite(emission, head, tx[-1], ty[-1], colour, 2.2 * fr)

            # A ripple out of the home light when this walker first gets back.
            age = s - world["trail_times"][t]
            if 0 <= age < 1.6:
                u = age / 1.6
                radius = 0.06 + 0.75 * (1 - (1 - u) ** 2)
                ring = 255 * 0.9 * (1 - u) ** 2 * SILVER
                if dim == 2:
                    ang = np.linspace(0, 2 * np.pi, 120)
                    circ = np.stack(
                        [radius * np.cos(ang), radius * np.sin(ang), 0 * ang], 1
                    )
                    qx, qy, _ = project(world, rotation, circ)
                    polyline(lines, qx, qy, ring, 2)
                else:
                    cv2.circle(
                        lines,
                        (int(world["cx"] * 16), int(world["cy"] * 16)),
                        int(radius * world["scale"] * 16),
                        tuple(float(c) for c in ring),
                        2,
                        cv2.LINE_AA,
                        4,
                    )

        # The home light, pulsing with the rate of first returns.
        pulse = np.sqrt(max(return_rate(world, s), 0) / 0.25)
        glow = 0.55 + 1.6 * min(pulse, 2.5)
        add_sprite(emission, core, world["cx"], world["cy"], SILVER, 2.6 + glow)
        add_sprite(emission, halo, world["cx"], world["cy"], SILVER, 0.12 * glow)

    def render(frame):
        s = times[frame]
        n = float(n_frames[frame])
        lines = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        emission = np.zeros((HEIGHT, WIDTH, 3), np.float32)
        maps = [np.zeros(HEIGHT * WIDTH, np.float32) for _ in range(2)]
        for world in worlds:
            draw_world(world, s, n, lines, maps, emission)
        specks = np.dstack([m.reshape(HEIGHT, WIDTH) for m in maps])
        specks = cv2.GaussianBlur(specks, (0, 0), SPECK_BLUR)
        specks = specks / (1 + SPECK_KNEE * specks)  # piles compress, not explode
        emission += cv2.transform(specks, speck_colours)
        cv2.scaleAdd(lines.astype(np.float32), LINE_GAIN / 255, emission, emission)

        # Text, emissive (it glows with the rest).
        end = float(smoothstep((s - END_IN[0]) / (END_IN[1] - END_IN[0])))
        title_alpha = 1 - float(
            smoothstep((s - TITLES_OUT[0]) / (TITLES_OUT[1] - TITLES_OUT[0]))
        )
        for title, (tx, ty), cy, ly, limit, world in zip(
            titles, title_xy, counter_y, limit_y, limits, worlds
        ):
            blit_mask(emission, title, tx, ty, TEXT, 0.8 * title_alpha)
            value = int(np.floor(100 * fraction(world, n)))
            blit_mask(emission, counter(value), 540, cy, TEXT, 0.95, "centre")
            if end > 0:
                blit_mask(emission, limit, 540, ly, TEXT, end, "centre")
        clock_alpha = float(smoothstep((s - 2.9) / 0.5))
        if clock_alpha > 0:
            steps_mask = number_mask(
                int(np.floor(n)), small_digits, after, moves, 40, descent
            )
            blit_mask(emission, steps_mask, 540, 290, TEXT, 0.8 * clock_alpha, "centre")
        image = cv2.add(cv2.add(static, emission), bloom(emission))
        image = cv2.exp(cv2.multiply(image, (-EXPOSURE,) * 4))
        fade = 1 - float(smoothstep((s - (DURATION - FADE_OUT)) / FADE_OUT))
        return cv2.convertScaleAbs(image, alpha=-255.0 * fade, beta=255.0 * fade)

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    track = soundtrack(worlds, grid, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(worlds, grid, rng):
    """
    Drone & pad with a handpan, on the picture's own clock. One-shot: circular=False
    everywhere and master(loop=False).

    Bed: a soft pad in natural minor (root from ROOTS) whose chord moves each time the
    step counter passes a power of ten (i, VI, III, VII, v), landing on the home chord
    with an added ninth when the walk stops (LAND). Its low-pass opens with log(1 + n),
    i.e. with the zoom-out.
    Handpan (the lead): one note whenever a highlighted (trail) walker first gets home,
    at the same moment as its ripple; the longer its way home, the lower the note
    (degree falls by one per factor of four in steps). Ground walkers sit left, sky
    walkers right and an octave apart. A low handpan tonic marks each power of ten, a
    rolled home chord the landing. Then a ping-pong delay and a long dark room.
    """
    root = int(rng.choice(ROOTS))
    bed_scale = Scale(root, "minor")
    lead = Scale(root + 12, "minor")
    track = audio.silence(DURATION)
    s = np.arange(len(track)) / audio.SAMPLE_RATE

    decades = [float(time_of(10.0**k, grid)) for k in range(1, 5)]
    starts = [0.0] + decades + [LAND]
    degrees = [0, 5, 2, 6, 4, 0]
    bed = audio.silence(DURATION)
    for i, degree in enumerate(degrees):
        start = starts[i]
        stop = starts[i + 1] if i + 1 < len(starts) else DURATION
        notes = bed_scale.chord(degree, 3)
        if i == len(degrees) - 1:
            notes.append(bed_scale.note(degree + 8))
        notes.append(notes[0] - 12)
        length = max(stop - start, 0.3) + 0.5
        for j, midi in enumerate(notes):
            held = audio.pad(
                float(audio.midi_to_hz(midi)),
                length,
                0.3 if j < 3 else 0.24,
                0.35 if start == 0 else 1.0,
                2.4,
                0.4,
            )
            held = held[:, 0] + held[:, 1]
            position = 0.0 if j == len(notes) - 1 else 0.35 * (j - 1)
            audio.add(bed, audio.pan(0.5 * held, position), max(start - 0.3, 0), False)
    opening = np.interp(s, *grid) / np.log1p(STEPS)
    dark = audio.lowpass(bed, 450.0, circular=False)
    bright = audio.lowpass(bed, 2400.0, circular=False)
    track += dark * (1 - opening)[:, None] + bright * opening[:, None]

    def strike(degree, when, velocity, position, octave=0):
        note = audio.handpan(lead.hz(degree, octave), velocity)
        audio.add(track, audio.pan(note, position), when, circular=False)

    strike(0, 0.04, 0.42, 0.0)
    for w, (world, side) in enumerate(zip(worlds, (-0.45, 0.45))):
        used = {}
        for t, (when, steps) in enumerate(
            zip(world["trail_times"], world["trail_home"])
        ):
            if not np.isfinite(steps):
                continue
            degree = 7 - int(round(np.log2(steps) / 2))
            key = round(float(when), 2)
            if used.get(key, 0) >= 2:  # several walkers home on one step: two notes
                continue
            offset = 0.11 * used.get(key, 0) + 0.06 * w
            used[key] = used.get(key, 0) + 1
            strike(
                degree + 2 * used[key] - 2,
                float(when) + offset,
                0.4 + 0.04 * np.log2(steps),
                side + 0.15 * (t / TRAILS - 0.5),
                octave=w,
            )
    for when in decades:
        strike(0, when, 0.45, 0.0, octave=-1)
    for j, degree in enumerate((0, 2, 4, 7)):
        strike(degree, LAND + 0.16 * j, 0.42, 0.25 * (j - 1.5))
    strike(0, LAND, 0.5, 0.0, octave=-1)

    track = audio.highpass(track, 55.0, circular=False)
    track = audio.delay(track, 0.45, feedback=0.35, wet=0.22, circular=False)
    track = audio.reverb(track, rng, rt60=5.0, wet=0.42, tone=3800.0, circular=False)
    audio.fade(track, 0.0, 1.0)
    logger.info(f"Soundtrack: root {root}, decades at {[round(t, 2) for t in decades]}")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
