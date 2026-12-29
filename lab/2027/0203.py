"""
A Sudoku Needs 17 Clues: 5,472,730,538 Grids Checked

Can a sudoku puzzle have only 16 clues? The amber digits are a real 17-clue sudoku,
and they fix exactly one answer. Take away a single clue and 518,474 different
grids fit the 16 that are left.

Gary McGuire, Bastian Tugemann and Gilles Civario settled it. There are
5,472,730,538 essentially different sudoku grids, and their program searched every
one for a 16-clue puzzle: about 7.1 million core-hours on a supercomputer in Dublin
through 2011. It found none, so 17 is the minimum.

Listen: piano notes as the solver fills in digits, an uneasy chord while the clue is
missing, strings as the grids are checked.

Made with Python, NumPy, Numba & OpenCV. Sound synthesized in NumPy.
#sudoku #computerproof #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
from loguru import logger
from numba import njit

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
HOOK = "Can a sudoku have\nonly 16 clues?"
HOOK_Y = 236
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 12.86  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)
WORKERS = 8  # render threads (other renders share the machine)

# --- The maths ----------------------------------------------------------------------
# A 17-clue sudoku with a unique solution (checked in `generate` with `count_solutions`).
PUZZLE = (
    "000000010400000000020000000000050407008000300001090000300400200050100000000806000"
)
REMOVED = (5, 2)  # the clue taken away (a 1)
# Solutions of the 16 remaining clues: 518,474, counted with two independent exhaustive
# solvers (MRV bitmask DFS and plain row-major backtracking). Removing any other clue of
# PUZZLE leaves between 329 and 507,806 solutions.
ANSWERS_16 = 518_474
# Essentially different sudoku grids (Russell & Jarvis 2006), every one of which
# McGuire, Tugemann & Civario searched for a 16-clue puzzle (arXiv:1201.0749, Jan-Dec
# 2011, about 7.1 million core hours on Stokes at ICHEC). None exists.
GRIDS = 5_472_730_538
SAMPLES_16 = 40  # solutions of the 16-clue puzzle shown while it cycles

# --- Timeline (s) ----------------------------------------------------------------------
FILL = (0.1, 2.0)  # the solver fills the 64 empty cells, wave by wave
SOLVED = 2.15  # the grid flashes: one answer
CRACK = (3.0, 3.5)  # the clue at REMOVED breaks away
CYCLE = (3.5, 5.7)  # the grid runs through solutions of the 16 clues
COUNT_16 = (3.6, 5.0)  # the counter rolls up to ANSWERS_16
RESTORE = (5.7, 6.2)  # the clue comes back, the grid locks
PULL = (5.8, 12.0)  # the camera pulls back over a field of grids
CHECK = (6.1, 11.6)  # the field is checked, board by board
COUNT_GRIDS = (6.2, 11.0)  # the counter rolls up to GRIDS
BEACON = 7.0  # an amber outline finds the first board again
NONE, MINIMUM, HOURS = 11.0, 12.0, 12.6  # the closing lines
END_FADE = 0.4

# --- Text rows (top of each line, px) --------------------------------------------------
Y_TOP = 250  # "remove one clue"
Y_GRIDS, Y_CHECKED = 236, 340  # the grid counter and its label
# the bottom rows end above Instagram's caption (y < 1450)
Y_17, Y_ONE = 1268, 1352
Y_COUNT, Y_FIT = 1255, 1358
Y_NONE, Y_MIN, Y_CPU = 1225, 1300, 1385

# --- Board geometry (world units: one cell pitch) -------------------------------------
MARGIN = 0.3  # around the 9 x 9 tiles, inside the board's glass plate
TILE_HALF = 0.45  # half the side of a tile
TILE_RADIUS = 0.13  # corner radius of a tile
BOX_GAP = 0.16  # extra gap between 3 x 3 boxes
BOARD = 2 * MARGIN + 8 + 2 * BOX_GAP + 2 * TILE_HALF  # side of one board
PITCH = BOARD + 0.9  # board spacing in the field
MAIN_PPU = 100  # texture px per unit, the main board
FIELD_PPU = 28  # texture px per unit, the field of other grids
FIELD_COLS = (-4, 4)  # field boards, columns (x) ...
FIELD_ROWS = (-3, 8)  # ... and rows (z, away from the viewer)

# --- Camera -----------------------------------------------------------------------------
FOCAL = 1400.0
CENTRE_X = 482.0  # a little left of centre: Instagram's buttons sit on the right
CENTRE_Y = (795.0, 940.0)  # screen y of the board's centre, start -> end
RADIUS = (17.0, 16.3, 45.0)  # start, just before the pull back, end
ELEVATION = (65.0, 41.0)  # degrees, before / after the pull back
YAW = (-7.0, 5.0)  # degrees, drifting over the whole video
FOG = (34.0, 30.0)  # fog starts at depth FOG[0], e-folds every FOG[1] units

# --- Look -------------------------------------------------------------------------------
BG_CENTRE, BG_EDGE = "#0b0d22", "#010104"
GLASS = "#0d1328"  # tile body
PLATE = "#070a16"  # board plate
RIM = "#8fb4ff"  # rim light
CLUE = "#ffad42"  # the 17 clues: amber
FILLED = "#9fe4ff"  # filled by the solver: ice
AMBIGUOUS = "#c77dff"  # cells that change between solutions of the 16 clues: violet
BROKEN = "#ff3b52"  # the removed clue
CHECKED = "#3fe6c6"  # a checked grid in the field: teal
UNCHECKED = "#6670a0"  # a grid not checked yet
TEXT = "#f4f0e7"
EXPOSURE = 1.3

# --- Sound ------------------------------------------------------------------------------
ROOTS = (50, 52, 53)  # D, E, F (MIDI): the key, picked by settings.audio_rng


# ======================================================================================
# Sudoku
# ======================================================================================


def parse(puzzle: str) -> np.ndarray:
    return np.array([int(c) for c in puzzle], np.int64).reshape(9, 9)


def candidates(grid, r, c):
    """Digits allowed at (r, c) by its row, column and box."""
    used = set(grid[r]) | set(grid[:, c])
    used |= set(grid[r // 3 * 3 : r // 3 * 3 + 3, c // 3 * 3 : c // 3 * 3 + 3].ravel())
    return [d for d in range(1, 10) if d not in used]


def search(grid, limit, found, order=None):
    """
    Depth-first search, fewest candidates first. Appends up to `limit` solutions to
    `found`; `order(cands)` may shuffle the candidates. Returns how many it found.
    """
    best = None
    for r in range(9):
        for c in range(9):
            if grid[r, c] == 0:
                cands = candidates(grid, r, c)
                if best is None or len(cands) < len(best[2]):
                    best = (r, c, cands)
                    if len(cands) <= 1:
                        break
        if best is not None and len(best[2]) <= 1:
            break
    if best is None:
        found.append(grid.copy())
        return 1
    r, c, cands = best
    if order is not None:
        cands = order(cands)
    n = 0
    for d in cands:
        grid[r, c] = d
        n += search(grid, limit - n, found, order)
        grid[r, c] = 0
        if n >= limit:
            break
    return n


def count_solutions(grid, limit=2):
    return search(grid.copy(), limit, [])


def fill_waves(puzzle, solution):
    """
    The order a human-style solver fills the grid: every cell that is a naked or hidden
    single is filled at once (one wave); when there is none, the cell with the fewest
    candidates is filled from the solution (a guess). Returns {cell: wave index}.
    """
    grid = puzzle.copy()
    waves = {}
    wave = 0
    while (grid == 0).any():
        picks = {}
        for r in range(9):
            for c in range(9):
                if grid[r, c] == 0:
                    cands = candidates(grid, r, c)
                    if len(cands) == 1:
                        picks[(r, c)] = cands[0]
        units = [[(r, c) for c in range(9)] for r in range(9)]
        units += [[(r, c) for r in range(9)] for c in range(9)]
        units += [
            [(br + i, bc + j) for i in range(3) for j in range(3)]
            for br in (0, 3, 6)
            for bc in (0, 3, 6)
        ]
        for unit in units:
            for d in range(1, 10):
                if any(grid[p] == d for p in unit):
                    continue
                spots = [p for p in unit if grid[p] == 0 and d in candidates(grid, *p)]
                if len(spots) == 1:
                    picks[spots[0]] = d
        if not picks:
            empty = [(r, c) for r in range(9) for c in range(9) if grid[r, c] == 0]
            p = min(empty, key=lambda q: len(candidates(grid, *q)))
            picks = {p: solution[p]}
        for p in picks:
            grid[p] = solution[p]
            waves[p] = wave
        wave += 1
    return waves


def random_grid(solution, rng):
    """A different valid grid: relabel digits, shuffle rows/columns within bands/stacks,
    shuffle the bands and stacks, maybe transpose (all sudoku symmetries)."""
    digits = np.r_[0, rng.permutation(9) + 1]
    rows = np.concatenate([3 * b + rng.permutation(3) for b in rng.permutation(3)])
    cols = np.concatenate([3 * b + rng.permutation(3) for b in rng.permutation(3)])
    grid = digits[solution][rows][:, cols]
    return grid.T if rng.random() < 0.5 else grid


# ======================================================================================
# Geometry
# ======================================================================================


def cell_centres():
    """Centre of tile i (0..8) along one axis of a board, in units from its edge."""
    i = np.arange(9)
    return MARGIN + TILE_HALF + i + BOX_GAP * (i // 3)


def axis_map(n_px, ppu, origin):
    """
    For texture px 0..n_px-1 along one axis whose px 0 is at `origin` units in a field of
    boards spaced PITCH apart, board k spanning [k PITCH - BOARD/2, k PITCH + BOARD/2]:
    the board index k, the tile index 0..8 and the coordinate relative to that tile's centre.
    """
    x = origin + (np.arange(n_px) + 0.5) / ppu
    k = np.floor(x / PITCH + 0.5).astype(int)
    r = x - k * PITCH + BOARD / 2  # 0..BOARD inside the board
    centres = cell_centres()
    i = np.clip(np.searchsorted((centres[1:] + centres[:-1]) / 2, r), 0, 8)
    return k, i, r - centres[i], r


def rounded_box(lx, ly, half, radius, ppu):
    """Anti-aliased coverage of a rounded square (signed distance, 1 px ramp)."""
    qx = np.abs(lx) - half + radius
    qy = np.abs(ly) - half + radius
    d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(
        np.maximum(qx, qy), 0
    )
    d -= radius
    return np.clip(0.5 - d * ppu, 0, 1).astype(np.float32)


def rim_light(mask, ppu):
    """Edge light from the top left on a coverage mask: strong on the lit edges."""
    soft = cv2.GaussianBlur(mask, (0, 0), max(0.6, 0.035 * ppu))
    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3) / 8
    # Outward normal is -grad; light comes from the top left, direction (-1, -1)/sqrt 2.
    lit = np.clip((gx + gy) / np.sqrt(2), 0, None)
    edge = np.hypot(gx, gy)
    scale = 1 / max(edge.max(), 1e-6)
    return (lit * scale).astype(np.float32), (edge * scale).astype(np.float32)


def bgr(colour):
    return np.array(hex_to_bgr(colour), np.float32) / 255


def camera(s):
    """Camera position, right, up, forward and the screen centre at time s (world: x
    right, y up, z away from the viewer; the boards lie in y = 0)."""
    pull = float(smoothstep((s - PULL[0]) / (PULL[1] - PULL[0])))
    early = float(smoothstep(s / PULL[0]))
    radius = RADIUS[0] + (RADIUS[1] - RADIUS[0]) * early
    radius += (RADIUS[2] - RADIUS[1]) * pull
    elev = ELEVATION[0] + 1.5 * np.sin(2 * np.pi * s / 9.0) * (1 - pull)
    elev += (ELEVATION[1] - ELEVATION[0]) * pull
    yaw = YAW[0] + (YAW[1] - YAW[0]) * float(smoothstep(s / DURATION))
    elev, yaw = np.radians(elev), np.radians(yaw)
    target = np.array([0.0, 0.0, 0.0])
    offset = np.array(
        [np.cos(elev) * np.sin(yaw), np.sin(elev), -np.cos(elev) * np.cos(yaw)]
    )
    position = target + radius * offset
    forward = -offset
    right = np.cross([0.0, 1.0, 0.0], forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    centre = (CENTRE_X, CENTRE_Y[0] + (CENTRE_Y[1] - CENTRE_Y[0]) * pull)
    return position, right, up, forward, centre


def project(cam, x, z):
    """Ground points (x, 0, z) -> screen x, y and depth."""
    position, right, up, forward, centre = cam
    d = np.stack(np.broadcast_arrays(x, 0.0 * np.asarray(x), z), -1) - position
    depth = d @ forward
    sx = centre[0] + FOCAL * (d @ right) / depth
    sy = centre[1] - FOCAL * (d @ up) / depth
    return sx, sy, depth


def ground_hit(cam, sx, sy):
    """Where the rays through screen points meet the ground (x, z); NaN if they don't."""
    position, right, up, forward, centre = cam
    ray = (
        forward[None]
        + ((np.asarray(sx) - centre[0]) / FOCAL)[:, None] * right[None]
        - ((np.asarray(sy) - centre[1]) / FOCAL)[:, None] * up[None]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        k = -position[1] / ray[:, 1]
    k = np.where(k > 0, k, np.nan)
    return position[0] + k * ray[:, 0], position[2] + k * ray[:, 2]


def texture_warp(cam, texture_size, ppu, x0, z0, crop=None):
    """
    Homography texture px -> screen px for a texture whose px (0, 0) corner is world
    (x0, z0) (x grows with columns, z falls with rows), at ppu px per unit. `crop` =
    (row0, row1) restricts it to those texture rows. Returns (H, row0, row1, scale)
    with scale = screen px per texture px at the board's centre.
    """
    w, h = texture_size
    row0, row1 = crop if crop else (0, h)
    cols = np.array([0, w, w, 0], float)
    rows = np.array([row0, row0, row1, row1], float)
    sx, sy, depth = project(cam, x0 + cols / ppu, z0 - rows / ppu)
    src = np.stack([cols, rows - row0], 1).astype(np.float32)
    dst = np.stack([sx, sy], 1).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    return H, row0, row1, depth


# ======================================================================================
# Per-pixel compositing (fused loops, numba, released GIL)
# ======================================================================================


@njit(nogil=True, cache=True, fastmath=True)
def add_field(image, light, fog, tiles, digits, per_board, emit_board, checked):
    """
    Add the field of grids: glass tiles (uint8, 0.6 = 255) brightened by a board's check
    flash, digits (uint8 mask) in the board's colour; all scaled by fog.
    """
    h, w = fog.shape
    for y in range(h):
        for x in range(w):
            f = fog[y, x]
            if f <= 1e-4:
                continue
            d = digits[y, x] * (1.0 / 255.0)
            flash = per_board[y, x, 3]
            for c in range(3):
                t = tiles[y, x, c] * (0.6 / 255.0)
                g = t * flash * checked[c]
                image[y, x, c] += f * (t + 1.5 * g + d * per_board[y, x, c])
                light[y, x, c] += f * (d * emit_board[y, x, c] + 0.8 * g)


@njit(nogil=True, cache=True, fastmath=True)
def over_board(image, light, base, emit, cover):
    """The main board's glass over what is behind it (in place, its screen box)."""
    h, w = cover.shape
    for y in range(h):
        for x in range(w):
            a = cover[y, x]
            if a <= 0.0 and base[y, x, 0] == 0.0 and base[y, x, 1] == 0.0:
                continue
            for c in range(3):
                image[y, x, c] = image[y, x, c] * (1.0 - a) + base[y, x, c]
                light[y, x, c] = light[y, x, c] * (1.0 - a) + emit[y, x, c]


@njit(nogil=True, cache=True, fastmath=True)
def tone_map(image, bloom, exposure):
    """image <- 1 - exp(-exposure (image + bloom)), in place."""
    h, w, _ = image.shape
    for y in range(h):
        for x in range(w):
            for c in range(3):
                image[y, x, c] = 1.0 - np.exp(
                    -exposure * (image[y, x, c] + bloom[y, x, c])
                )


# ======================================================================================
# Text
# ======================================================================================


def tex_words(text):
    """Plain words as a Computer Modern \\mathrm line (spaces, commas, hyphens kept)."""
    escaped = text.replace(" ", r"\ ").replace(",", "{,}").replace("-", r"\text{-}")
    return rf"$\mathrm{{{escaped}}}$"


class Counter:
    """A number typeset from per-glyph Computer Modern masks, so it can roll per frame."""

    def __init__(self, size):
        self.glyphs = {str(d): latex_mask(rf"${d}$", size) for d in range(10)}
        height = self.glyphs["0"].shape[0]
        width = max(g.shape[1] for g in self.glyphs.values())
        zero_comma = latex_mask(r"$0{,}$", size)
        ink = zero_comma.max(0) > 0.02
        starts = np.flatnonzero(ink[1:] & ~ink[:-1]) + 1  # where each ink run begins
        comma = zero_comma[:, starts[-1] :]  # the last run is the comma
        self.comma = np.pad(comma, ((0, 0), (2, 0)))
        self.height = max(height, self.comma.shape[0])
        self.slot = width

    def mask(self, value):
        text = f"{int(value):,}"
        parts = []
        for ch in text:
            canvas = np.zeros(
                (self.height, self.slot if ch != "," else self.comma.shape[1]),
                np.float32,
            )
            g = self.comma if ch == "," else self.glyphs[ch]
            x = (canvas.shape[1] - g.shape[1]) // 2
            canvas[: g.shape[0], x : x + g.shape[1]] = g
            parts.append(canvas)
        return np.concatenate(parts, 1)


def prepare(mask):
    """A text mask with its soft dark halo and its glow (both padded by 16 px)."""
    padded = np.pad(mask, 16)
    halo = np.clip(cv2.GaussianBlur(padded, (0, 0), 8) * 2.4, 0, 1)
    glow = cv2.GaussianBlur(padded, (0, 0), 4)
    return mask, halo, glow


def put_text(image, text, y, colour, alpha, x=None):
    """Text in display space (0..1): a dark halo, a faint glow, then the letters."""
    if alpha <= 0.004:
        return
    mask, halo, glow = text
    cx = int(CENTRE_X) if x is None else x
    colour = np.asarray(colour, np.float32)
    blit_mask(image, halo, cx, y - 16, (0.0, 0.0, 0.0), 0.75 * alpha, "centre")
    blit_mask(image, glow, cx, y - 16, colour * 0.6, 0.25 * alpha, "centre")
    blit_mask(image, mask, cx, y, colour, alpha, "centre")


def window(s, start, end, fade=0.3):
    """1 inside [start, end], smooth fades of `fade` s on both sides (fade-in ends at
    start, fade-out starts at end)."""
    a = smoothstep((s - start + fade) / fade) if start > 0 else 1.0
    b = 1 - smoothstep((s - end) / fade)
    return float(a * b)


# ======================================================================================
# Figure
# ======================================================================================


def generate(settings: ImageProcessingSettings = None):
    """
    A 17-clue sudoku solved, broken and checked, as a one-shot in a dark glass scene.

    Maths: PUZZLE is a 17-clue sudoku; `count_solutions` confirms it has exactly one
    solution. `fill_waves` replays a singles solver (naked and hidden singles, a guess
    from the solution when stuck): each wave of cells appears at once, waves spread over
    FILL. At CRACK the clue at REMOVED (a 1) breaks away; the 16 clues left have
    ANSWERS_16 = 518,474 solutions (exhaustive count, see the constant). The grid then
    runs through SAMPLES_16 of them (random-order DFS with settings.rng, the true
    solution last) on an eased schedule over CYCLE, cells that change shown in violet,
    while a counter rolls up to 518,474. At RESTORE the clue returns and the grid locks.
    From PULL the camera pulls back over a plane of other complete grids (each the
    solution under random sudoku symmetries: digit relabelling, row/column shuffles
    within bands and stacks, band/stack shuffles, transpose), checked one by one in
    order of distance (teal flash), while the counter rolls (log scale) up to
    GRIDS = 5,472,730,538, the number of essentially different grids that McGuire,
    Tugemann & Civario searched (arXiv:1201.0749).

    Rendering: the boards are textures in their own plane: rounded-square glass tiles
    (signed distance, rim light from the top left via Sobel normals, a diagonal glint
    sweeping across, a dark glass plate), digits as Computer Modern masks (latex_mask)
    tinted by state. Main board 120 px/unit, field 28 px/unit (tiles, a digit mask and a
    board-index map). Each frame warps them to the screen with a perspective homography
    from a pinhole camera that orbits slowly from frame 0, then pulls back and tilts at
    PULL; the field is cropped to the rows in front of the camera, fogged by depth (1/depth
    is affine in screen space for a plane) and pre-shrunk (mip) when far. Emission gets a
    three-scale Gaussian bloom, then 1 - exp(-EXPOSURE x); text goes on last with dark
    halos. A pure function of the frame index on the render_frames thread pool.

    Sound (`soundtrack`): ambient. A dark pad and a "u" choir on the home chord, an
    uneasy suspended chord while the clue is missing, strings swelling from the pull back
    to a home chord that rings out; soft piano accents for the solver's waves (digit ->
    scale degree), the crack, and the nearest grids being checked.

    The posted Reel is `--seed 0` (the seed picks the sampled 16-clue solutions and the
    field grids), with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    # --- The maths, once ---------------------------------------------------------------
    puzzle = parse(PUZZLE)
    assert (puzzle > 0).sum() == 17
    found = []
    assert search(puzzle.copy(), 2, found) == 1, "the puzzle must have one solution"
    solution = found[0]
    waves = fill_waves(puzzle, solution)
    n_waves = max(waves.values()) + 1
    wave_rng = rng.uniform(-0.05, 0.05, (9, 9))
    appear = np.full((9, 9), -1.0)
    for (r, c), w in waves.items():
        u = (w + 0.5) / n_waves
        appear[r, c] = FILL[0] + (FILL[1] - FILL[0]) * u + wave_rng[r, c]
    sixteen = puzzle.copy()
    sixteen[REMOVED] = 0
    samples = [solution]  # the cycle starts and lands on the true solution
    seen = {solution.tobytes()}
    while len(samples) < SAMPLES_16 - 1:
        out = []
        search(sixteen.copy(), 1, out, order=lambda c: list(rng.permutation(c)))
        if out[0].tobytes() not in seen:
            seen.add(out[0].tobytes())
            samples.append(out[0])
    samples.append(solution)
    samples = np.array(samples)
    changes = (samples != solution[None]).any(0)  # cells that ever differ
    logger.info(
        f"Puzzle: {n_waves} solver waves; {changes.sum()} cells vary across "
        f"{SAMPLES_16} sampled solutions of the 16 clues"
    )

    # --- Text masks -------------------------------------------------------------------
    text_colour = bgr(TEXT)
    texts = {
        key: prepare(latex_mask(tex_words(words), size))
        for key, words, size in [
            ("17", "17 clues", 66),
            ("one", "exactly one answer", 56),
            ("remove", "remove one clue", 62),
            ("fit", "answers fit the 16 left", 54),
            ("checked", "grids checked", 56),
            ("none", "none has a 16-clue sudoku", 56),
            ("min", "17 is the minimum", 64),
            ("cpu", "7.1 million core-hours, 2011", 48),
        ]
    }
    big = Counter(84)
    digit_masks = [None] + [latex_mask(rf"${d}$", 0.8 * MAIN_PPU) for d in range(1, 10)]

    # --- Main board texture -----------------------------------------------------------
    n_main = int(round(BOARD * MAIN_PPU))
    k_u, i_u, l_u, r_u = axis_map(n_main, MAIN_PPU, -BOARD / 2)
    tiles = rounded_box(l_u[None, :], l_u[:, None], TILE_HALF, TILE_RADIUS, MAIN_PPU)
    plate = rounded_box(
        (r_u - BOARD / 2)[None, :],
        (r_u - BOARD / 2)[:, None],
        BOARD / 2,
        0.35,
        MAIN_PPU,
    )
    lit, edge = rim_light(tiles, MAIN_PPU)
    plit, pedge = rim_light(plate, MAIN_PPU)
    shade = (0.75 - 0.55 * l_u[:, None] / TILE_HALF).astype(np.float32)  # top lighter
    glass, rim, plate_c = bgr(GLASS), bgr(RIM), bgr(PLATE)
    main_base = (
        plate[..., None] * plate_c
        + (tiles * shade)[..., None] * glass * 0.55
        + (0.32 * lit + 0.06 * edge)[..., None] * rim
        + (0.25 * plit + 0.04 * pedge)[..., None] * rim
    ).astype(np.float32)
    main_emit = ((0.16 * lit + 0.03 * edge + 0.1 * plit)[..., None] * rim).astype(
        np.float32
    )
    cover = np.maximum(0.82 * plate, tiles).astype(np.float32)
    # An amber outline that finds the main board once it is one grid among many.
    beacon = ((0.6 * plit + 0.4 * pedge)[..., None] * bgr(CLUE)).astype(np.float32)
    top_surface = cv2.erode(tiles, np.ones((9, 9), np.uint8))
    diag = ((np.arange(n_main)[None, :] + np.arange(n_main)[:, None]) // 2).astype(
        np.int32
    )
    centres_px = (cell_centres() * MAIN_PPU).round().astype(int)
    half_px = int(np.ceil(TILE_HALF * MAIN_PPU)) + 1

    # --- Field texture ------------------------------------------------------------------
    cols_n = FIELD_COLS[1] - FIELD_COLS[0] + 1
    rows_n = FIELD_ROWS[1] - FIELD_ROWS[0] + 1
    fw, fh = int(round(cols_n * PITCH * FIELD_PPU)), int(
        round(rows_n * PITCH * FIELD_PPU)
    )
    fx0 = (FIELD_COLS[0] - 0.5) * PITCH  # world x of texture column 0
    fz0 = (FIELD_ROWS[1] + 0.5) * PITCH  # world z of texture row 0
    kx, ix, lx, _ = axis_map(fw, FIELD_PPU, fx0)
    kz_down, iz, lz, _ = axis_map(fh, FIELD_PPU, -fz0)  # rows run towards -z
    kz = -kz_down  # board row index (z) of each texture row
    ftiles = rounded_box(lx[None, :], lz[:, None], TILE_HALF, TILE_RADIUS, FIELD_PPU)
    flit, fedge = rim_light(ftiles, FIELD_PPU)
    fshade = (0.75 - 0.55 * lz[:, None] / TILE_HALF).astype(np.float32)
    field_tiles = (ftiles * fshade)[..., None] * glass * 0.6 + (
        0.3 * flit + 0.07 * fedge
    )[..., None] * rim
    boards = [
        (bx, bz)
        for bz in range(FIELD_ROWS[0], FIELD_ROWS[1] + 1)
        for bx in range(FIELD_COLS[0], FIELD_COLS[1] + 1)
        if (bx, bz) != (0, 0)
    ]
    main_hole = (kz == 0)[:, None] & (kx == 0)[None, :]
    field_tiles[main_hole] = 0
    field_digits = np.zeros((fh, fw), np.float32)
    small = {}
    for d in range(1, 10):
        m = digit_masks[d]
        scale = 0.56 * FIELD_PPU / m.shape[0]
        small[d] = cv2.resize(m, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    fcentres = cell_centres() - BOARD / 2  # tile centres relative to a board's centre
    for bx, bz in boards:
        grid = random_grid(solution, rng)
        for r in range(9):
            for c in range(9):
                m = small[int(grid[r, c])]
                cx = (bx * PITCH + fcentres[c] - fx0) * FIELD_PPU
                cy = (fz0 - (bz * PITCH - fcentres[r])) * FIELD_PPU
                y0 = int(round(cy - m.shape[0] / 2))
                x0 = int(round(cx - m.shape[1] / 2))
                region = field_digits[y0 : y0 + m.shape[0], x0 : x0 + m.shape[1]]
                np.maximum(region, m[: region.shape[0], : region.shape[1]], out=region)
    field_tiles = np.clip(field_tiles * 255 / 0.6, 0, 255).astype(
        np.uint8
    )  # 0.6 = full
    field_digits = (field_digits * 255).astype(np.uint8)
    # Check order: nearest boards first, a little shuffled.
    dist = np.array([np.hypot(bx, bz * 0.8) for bx, bz in boards])
    dist += rng.uniform(0, 0.9, len(boards))
    rank = np.argsort(np.argsort(dist))
    check_at = CHECK[0] + (CHECK[1] - CHECK[0]) * (rank / (len(boards) - 1)) ** 0.85
    # Per-board check times as a tiny image, one px per board (row 0 = farthest row),
    # warped with nearest-neighbour sampling to colour the field per board each frame.
    check_grid = np.full((rows_n, cols_n), 1e9, np.float32)
    for (bx, bz), when in zip(boards, check_at):
        check_grid[FIELD_ROWS[1] - bz, bx - FIELD_COLS[0]] = when
    board_px = PITCH * FIELD_PPU  # field texture px per board
    # Mip levels of the field, so a far-away field is never sampled with gaps.
    field_mips = [(1.0, field_tiles, field_digits)]
    for f in (0.5, 0.25):
        size = (int(round(fw * f)), int(round(fh * f)))
        field_mips.append((f, cv2.resize(field_tiles, size, interpolation=cv2.INTER_AREA),
                           cv2.resize(field_digits, size, interpolation=cv2.INTER_AREA)))  # fmt: skip
    logger.info(f"Field: {len(boards)} grids, texture {fw}x{fh}")

    # --- Background ---------------------------------------------------------------------
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    rr = np.hypot((cols - CENTRE_X) / (0.95 * WIDTH), (rows - 900) / (0.6 * HEIGHT))
    tb = smoothstep(np.clip(rr, 0, 1))[..., None]
    background = (bgr(BG_CENTRE) * (1 - tb) + bgr(BG_EDGE) * tb).astype(np.float32)
    background *= 0.55
    q_x = (np.arange(WIDTH // 4, dtype=np.float32)[None, :] + 0.5) * 4 - 0.5
    q_y = (np.arange(HEIGHT // 4, dtype=np.float32)[:, None] + 0.5) * 4 - 0.5
    # The field dims under the bottom text rows, so the lines stay legible.
    text_floor = 1 - 0.62 * smoothstep(np.clip((q_y - 1080) / 170, 0, 1))

    colours = {k: bgr(v) for k, v in [("clue", CLUE), ("filled", FILLED),
               ("amb", AMBIGUOUS), ("broken", BROKEN), ("checked", CHECKED),
               ("unchecked", UNCHECKED)]}  # fmt: skip
    white = np.ones(3, np.float32)

    def cycle_phase(s):
        """Continuous index into `samples` during CYCLE (eased, fastest in the middle)."""
        u = np.clip((s - CYCLE[0]) / (CYCLE[1] - CYCLE[0]), 0, 1)
        return (SAMPLES_16 - 1) * float(smoothstep(smoothstep(u)))

    def board_state(s):
        """Per cell: list of (digit, colour, alpha, flash) layers to draw."""
        layers = []
        restore = float(smoothstep((s - RESTORE[0]) / (RESTORE[1] - RESTORE[0])))
        crack = float(smoothstep((s - CRACK[0]) / (CRACK[1] - CRACK[0])))
        cycling = CYCLE[0] <= s < RESTORE[1]
        phase = cycle_phase(s)
        k = int(np.floor(phase))
        frac = phase - k
        k1 = min(k + 1, SAMPLES_16 - 1)
        amb_on = float(smoothstep((s - CYCLE[0]) / 0.35)) * (1 - restore)
        solved_flash = np.exp(-max(s - SOLVED, 0) / 0.5) if s >= SOLVED else 0.0
        for r in range(9):
            for c in range(9):
                cell = []
                if (r, c) == REMOVED:
                    if s < CRACK[1]:  # the clue, then breaking
                        red = float(smoothstep((s - CRACK[0]) / 0.15))
                        col = colours["clue"] * (1 - red) + colours["broken"] * red
                        cell.append(
                            (puzzle[r, c], col, 1 - crack, 1.4 * red * (1 - crack))
                        )
                    elif s >= RESTORE[0]:
                        cell.append(
                            (
                                puzzle[r, c],
                                colours["clue"],
                                restore,
                                1.2 * restore * (1 - restore) * 4,
                            )
                        )
                    if CRACK[1] - 0.2 <= s < RESTORE[1]:
                        a = float(smoothstep((s - CRACK[1] + 0.2) / 0.4)) * (
                            1 - restore
                        )
                        d0, d1 = samples[k, r, c], samples[k1, r, c]
                        if d0 == d1:
                            cell.append((d0, colours["amb"], a, 0.0))
                        else:
                            cell.append((d0, colours["amb"], a * (1 - frac), 0.0))
                            cell.append((d1, colours["amb"], a * frac, 0.0))
                elif puzzle[r, c]:
                    pulse = 0.12 * np.sin(2 * np.pi * (s / 2.2 + 0.13 * (r + c)))
                    cell.append(
                        (
                            puzzle[r, c],
                            colours["clue"],
                            1.0,
                            0.25 + pulse + 0.6 * solved_flash,
                        )
                    )
                else:
                    t0 = appear[r, c]
                    if s < t0:
                        layers.append(cell)
                        continue
                    a = float(smoothstep((s - t0) / 0.22))
                    pop = np.exp(-(s - t0) / 0.3)
                    flash = 0.9 * pop + 0.7 * solved_flash
                    if cycling and changes[r, c]:
                        d0, d1 = samples[k, r, c], samples[k1, r, c]
                        col = colours["filled"] * (1 - amb_on) + colours["amb"] * amb_on
                        if d0 == d1:
                            cell.append((d0, col, a, flash))
                        else:
                            cell.append((d0, col, a * (1 - frac), flash))
                            cell.append((d1, col, a * frac, flash))
                    else:
                        cell.append((solution[r, c], colours["filled"], a, flash))
                layers.append(cell)
        return layers

    def main_textures(s):
        base = main_base.copy()
        emit = main_emit.copy()
        # A glint sweeping diagonally across the tiles every 3.2 s.
        p = ((s / 3.2) % 1.0) * 1.6 - 0.3  # band centre along the diagonal, 0..1 board
        u = np.arange(n_main, dtype=np.float32) / n_main
        band = np.exp(-(((u - p) / 0.06) ** 2)).astype(np.float32)
        glint = band[diag] * top_surface
        base += (0.10 * glint)[..., None] * rim
        emit += (0.04 * glint)[..., None] * rim
        find = float(smoothstep((s - BEACON) / 1.6))
        if find > 0:
            base += 0.5 * find * beacon
            emit += 0.7 * find * beacon
        for idx, cell in enumerate(board_state(s)):
            if not cell:
                continue
            r, c = divmod(idx, 9)
            cy, cx = centres_px[r], centres_px[c]
            ys = slice(cy - half_px, cy + half_px)
            xs = slice(cx - half_px, cx + half_px)
            total = sum(a for _, _, a, _ in cell)
            tint_col = sum(col * a for _, col, a, _ in cell) / max(total, 1e-6)
            flash = max(f for _, _, _, f in cell)
            t_m = tiles[ys, xs, None]
            base[ys, xs] += t_m * tint_col * (0.035 * min(total, 1) + 0.08 * flash)
            emit[ys, xs] += t_m * tint_col * 0.05 * flash
            for d, col, a, f in cell:
                if a <= 0.004:
                    continue
                m = digit_masks[int(d)]
                y = cy - m.shape[0] // 2
                blit_mask(base, m, cx, y, col * (0.85 + 0.3 * f), a, "centre")
                blit_mask(emit, m, cx, y, col * (0.55 + 0.6 * f), a, "centre")
        return base, emit

    def warp(texture, H, scale, size=(WIDTH, HEIGHT), interp=cv2.INTER_LINEAR):
        """Warp to the screen, shrinking the texture first when it is minified (mip)."""
        if scale < 0.7:
            f = min(1.0, scale * 1.4)
            h, w = texture.shape[:2]
            nw, nh = max(2, int(round(w * f))), max(2, int(round(h * f)))
            texture = cv2.resize(texture, (nw, nh), interpolation=cv2.INTER_AREA)
            S = np.diag([w / nw, h / nh, 1.0])
            H = H @ S
        return cv2.warpPerspective(
            texture, H, size, flags=interp, borderMode=cv2.BORDER_CONSTANT
        )

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)  # one-shot: both ends included
        cam = camera(s)
        image = background.copy()
        light = np.zeros_like(image)

        # --- The field of other grids, fogged by depth ---
        bx_, bz_ = ground_hit(cam, np.array([0.0, WIDTH, 0.0, WIDTH]),
                              np.array([HEIGHT, HEIGHT, 0.0, 0.0]))  # fmt: skip
        z_low = np.nanmin(bz_[:2]) - 2.0
        position, _, _, forward, _ = cam
        # Keep every texture corner well in front of the camera.
        z_low = max(
            z_low, position[2] - 0.6 * position[1] * -forward[1] / max(forward[2], 1e-3)
        )
        z_high = np.nanmax(bz_[2:]) + 2.0 if np.isfinite(bz_[2:]).all() else fz0
        row0 = int(np.clip(np.floor((fz0 - z_high) * FIELD_PPU), 0, fh - 2))
        row1 = int(np.clip(np.ceil((fz0 - z_low) * FIELD_PPU), row0 + 2, fh))
        H, row0, row1, depth = texture_warp(
            cam, (fw, fh), FIELD_PPU, fx0, fz0, (row0, row1)
        )
        # Inverse depth is affine in screen space for a plane: fit it on three points,
        # evaluate the fog at quarter resolution (it is smooth) and scale it up.
        pts_x = np.array([0.0, fw, 0.0])
        pts_z = np.array([row0, row0, row1], float)
        sx, sy, dd = project(cam, fx0 + pts_x / FIELD_PPU, fz0 - pts_z / FIELD_PPU)
        A = np.stack([sx, sy, np.ones(3)], 1)
        a, b, c0 = np.linalg.solve(A, 1 / dd)
        inv = (a * q_x + b * q_y + c0).astype(np.float32)
        dmap = 1 / np.maximum(inv, 1e-6)
        fog = np.where(inv > 1e-6, np.exp(-np.maximum(dmap - FOG[0], 0) / FOG[1]), 0)
        # Field brightness: a dim bokeh at first, full once the camera pulls back.
        presence = 0.25 + 0.75 * float(smoothstep((s - PULL[0] + 0.3) / 2.2))
        fog = cv2.resize((presence * fog * text_floor).astype(np.float32), (WIDTH, HEIGHT),
                         interpolation=cv2.INTER_LINEAR)  # fmt: skip
        # The finest mip level that is not minified much.
        scale = FOCAL / FIELD_PPU / max(float(np.min(depth)), 1e-3)
        f, tiles_l, digits_l = field_mips[0]
        for level in field_mips[1:]:
            if level[0] >= 1.3 * scale:
                f, tiles_l, digits_l = level
        r0, r1 = int(np.floor(row0 * f)), int(np.ceil(row1 * f))
        H_l = H @ np.array([[1 / f, 0, 0], [0, 1 / f, r0 / f - row0], [0, 0, 1]])

        def to_screen(texture, interp=cv2.INTER_LINEAR, h=H_l):
            return cv2.warpPerspective(texture, h, (WIDTH, HEIGHT), flags=interp,
                                       borderMode=cv2.BORDER_CONSTANT)  # fmt: skip

        f_tiles = to_screen(tiles_l[r0:r1])
        f_digits = to_screen(digits_l[r0:r1])
        # Per-board colours: a tiny image (one px per board) warped nearest-neighbour.
        dt = s - check_grid
        done = smoothstep(np.clip(dt / 0.12, 0, 1)).astype(np.float32)[..., None]
        flash = np.where(dt >= 0, np.exp(-np.maximum(dt, 0) / 0.4), 0)
        flash = flash.astype(np.float32)[..., None]
        hue = colours["unchecked"] * (1 - done) + colours["checked"] * done
        per_board = np.concatenate(
            [hue * (0.45 + 0.35 * done + 0.8 * flash), 0.7 * flash], -1
        ).astype(np.float32)
        emit_board = (hue * (0.22 + 0.2 * done + 0.7 * flash)).astype(np.float32)
        H_b = H @ np.array(
            [
                [board_px, 0, 0.5 * board_px],
                [0, board_px, 0.5 * board_px - row0],
                [0, 0, 1],
            ]
        )
        pb = to_screen(per_board, cv2.INTER_NEAREST, H_b)
        eb = to_screen(emit_board, cv2.INTER_NEAREST, H_b)
        add_field(image, light, fog, f_tiles, f_digits, pb, eb, colours["checked"])

        # --- The main board ---
        base, emit = main_textures(s)
        half = BOARD / 2
        H, _, _, depth = texture_warp(cam, (n_main, n_main), MAIN_PPU, -half, half)
        scale = FOCAL / MAIN_PPU / float(np.mean(depth))
        # Only the board's screen box is warped and composited.
        cx_, cy_, _ = project(cam, np.array([-half, half, half, -half]),
                              np.array([half, half, -half, -half]))  # fmt: skip
        x0 = int(np.clip(np.floor(cx_.min()) - 2, 0, WIDTH - 1))
        x1 = int(np.clip(np.ceil(cx_.max()) + 2, x0 + 1, WIDTH))
        y0 = int(np.clip(np.floor(cy_.min()) - 2, 0, HEIGHT - 1))
        y1 = int(np.clip(np.ceil(cy_.max()) + 2, y0 + 1, HEIGHT))
        box = (x1 - x0, y1 - y0)
        H = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ H
        m_base = warp(base, H, scale, box)
        m_emit = warp(emit, H, scale, box)
        m_cover = warp(cover, H, scale, box)
        over_board(image[y0:y1, x0:x1], light[y0:y1, x0:x1], m_base, m_emit, m_cover)

        # --- Bloom, tone map ---
        bloom = 0.5 * cv2.GaussianBlur(light, (0, 0), 3.0)
        small_l = cv2.resize(
            light, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA
        )
        bloom += 0.6 * cv2.resize(cv2.GaussianBlur(small_l, (0, 0), 5.0), (WIDTH, HEIGHT),
                                  interpolation=cv2.INTER_LINEAR)  # fmt: skip
        tiny = cv2.resize(
            small_l, (WIDTH // 16, HEIGHT // 16), interpolation=cv2.INTER_AREA
        )
        bloom += 0.45 * cv2.resize(cv2.GaussianBlur(tiny, (0, 0), 3.0), (WIDTH, HEIGHT),
                                   interpolation=cv2.INTER_LINEAR)  # fmt: skip
        tone_map(image, bloom, EXPOSURE)

        # --- Text (display space) ---
        put_text(image, texts["17"], Y_17, text_colour, window(s, 0.0, CRACK[0] - 0.25))
        put_text(image, texts["one"], Y_ONE, colours["filled"] * 0.6 + 0.4,
                 window(s, SOLVED, CRACK[0] - 0.25))  # fmt: skip
        put_text(image, texts["remove"], Y_TOP, text_colour,
                 window(s, CRACK[0] + 0.3, RESTORE[0] - 0.15))  # fmt: skip
        a_count = window(s, COUNT_16[0], RESTORE[0] - 0.15)
        if a_count > 0:
            u = np.clip((s - COUNT_16[0]) / (COUNT_16[1] - COUNT_16[0]), 0, 1)
            value = round(2 * (ANSWERS_16 / 2) ** float(smoothstep(u)))
            put_text(image, prepare(big.mask(value)), Y_COUNT,
                     colours["amb"] * 0.55 + 0.45, a_count)  # fmt: skip
            put_text(image, texts["fit"], Y_FIT, text_colour, a_count)
        a_grids = window(s, COUNT_GRIDS[0], 99)
        if a_grids > 0:
            u = np.clip((s - COUNT_GRIDS[0]) / (COUNT_GRIDS[1] - COUNT_GRIDS[0]), 0, 1)
            value = round(GRIDS ** float(smoothstep(u))) if u < 1 else GRIDS
            put_text(image, prepare(big.mask(max(value, 2))), Y_GRIDS,
                     colours["checked"] * 0.5 + 0.5, a_grids)  # fmt: skip
            put_text(image, texts["checked"], Y_CHECKED, text_colour, a_grids)
        put_text(image, texts["none"], Y_NONE, text_colour, window(s, NONE, 99, 0.4))
        put_text(image, texts["min"], Y_MIN, colours["clue"] * 0.6 + 0.4,
                 window(s, MINIMUM, 99, 0.4))  # fmt: skip
        put_text(
            image, texts["cpu"], Y_CPU, text_colour * 0.8, window(s, HOURS, 99, 0.4)
        )

        image *= 1 - float(smoothstep((s - (DURATION - END_FADE)) / END_FADE))
        return 255 * image

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        workers=WORKERS,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    wave_digits = [
        int(np.bincount([solution[p] for p, w in waves.items() if w == i]).argmax())
        for i in range(n_waves)
    ]
    events = {
        "waves": [
            (FILL[0] + (FILL[1] - FILL[0]) * (i + 0.5) / n_waves, d)
            for i, d in enumerate(wave_digits)
        ],
        "changes": [
            (CYCLE[0] + (CYCLE[1] - CYCLE[0]) * u, int(samples[k][REMOVED]))
            for k in range(1, SAMPLES_16)
            for u in [inverse_ease((k) / (SAMPLES_16 - 1))]
        ],
        "checks": sorted(zip(check_at, boards)),
    }
    track = soundtrack(events, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def inverse_ease(v):
    """u in [0, 1] with smoothstep(smoothstep(u)) = v (bisection; for the sound)."""
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if float(smoothstep(smoothstep(mid))) < v:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def soundtrack(events, rng):
    """
    Ambient, a one-shot (circular=False, master(loop=False)), in D, E or F dorian.

    - Bed: a dark pad and a soft "u" choir on the home chord while the 17 clues hold
      (0 .. CRACK); an uneasy chord (the iv chord over a tritone pad) while the clue is
      missing (CRACK .. RESTORE); then strings and choir on the home chord, swelling
      through the pull back and ringing out.
    - Accents, soft piano: one note per solver wave (its most common digit d -> scale
      degree d - 1), a chord when the grid is solved, a low note at the crack; a few
      quiet high notes as the 16-clue grid flips between solutions (every third flip,
      pitch from the digit in the removed cell); then the twelve nearest grids being
      checked (pan by their column), and a last chord on the "17 is the minimum" line.
    Long reverb, a light ping-pong delay.
    """
    scale = Scale(int(rng.choice(ROOTS)), "dorian")
    track = audio.silence(DURATION)
    kw = dict(circular=False)

    def hold(voice, midis, start, end, velocity, **extra):
        for m in midis:
            hz = float(audio.midi_to_hz(m))
            audio.add(track, voice(hz, end - start, velocity, **extra), start, **kw)

    def piano(degree, when, velocity, octave=0, position=0.0, length=3.5):
        note = audio.piano(scale.hz(degree, octave), velocity, length)
        audio.add(track, audio.pan(note, position), when, **kw)

    home = scale.chord(0, 3, octave=-1)
    hold(
        audio.pad,
        home,
        0.0,
        CRACK[0] + 0.4,
        0.22,
        attack=0.4,
        release=1.6,
        brightness=0.15,
    )
    hold(audio.choir, [home[0] + 12, home[2] + 12], 0.0, CRACK[0] + 0.3, 0.1,
         attack=0.8, release=1.5, vowel="u")  # fmt: skip
    uneasy = scale.chord(3, 3, octave=-1) + [scale.note(0, -1) + 6]
    hold(audio.pad, uneasy, CRACK[0], RESTORE[0] + 0.3, 0.2, attack=0.6, release=1.2,
         brightness=0.2, detune=12.0)  # fmt: skip
    hold(audio.strings, home + [home[0] + 12], RESTORE[0], DURATION - 0.3, 0.2,
         attack=3.0, release=2.0, brightness=0.3)  # fmt: skip
    hold(audio.choir, [home[0] + 12, home[1] + 12, home[2] + 12], RESTORE[0] + 0.5,
         DURATION - 0.3, 0.1, attack=2.5, release=2.0, vowel="u")  # fmt: skip

    for i, (when, digit) in enumerate(events["waves"]):
        piano(
            digit - 1,
            when,
            0.28 + 0.2 * i / len(events["waves"]),
            position=0.4 * np.sin(1.7 * i),
        )
    for j, degree in enumerate((0, 2, 4, 7)):
        piano(degree, SOLVED + 0.03 * j, 0.42, octave=0 if degree < 7 else 0)
    piano(0, CRACK[0], 0.55, octave=-2, length=4.0)
    piano(4, CRACK[0] + 0.02, 0.25, octave=-1, length=4.0)
    for i, (when, digit) in enumerate(events["changes"]):
        if i % 3 == 0 and when < RESTORE[0] - 0.1:
            piano(digit + 3, when, 0.16, octave=1, position=0.5 * (-1) ** i, length=2.0)
    piano(0, RESTORE[0], 0.4, octave=0)
    piano(4, RESTORE[0] + 0.04, 0.32, octave=0)
    nearest = events["checks"][:12]
    for i, (when, (bx, bz)) in enumerate(nearest):
        degree = (0, 2, 4, 6, 7, 9, 4, 2, 7, 11, 9, 14)[i]
        piano(
            degree,
            when,
            0.34 - 0.015 * i,
            octave=0,
            position=float(np.clip(bx / 3, -0.8, 0.8)),
        )
    for j, degree in enumerate((0, 4, 7, 9)):
        piano(degree, MINIMUM + 0.05 * j, 0.36, octave=-1 if j == 0 else 0, length=4.5)

    track = audio.highpass(audio.lowpass(track, 6000.0, **kw), 65.0, **kw)
    track = audio.delay(track, 0.42, feedback=0.3, wet=0.18, **kw)
    room = audio.reverb(track, rng, rt60=4.0, wet=1.0, tone=3500.0, **kw)
    track = 0.75 * track + 0.45 * room
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
