"""
An AI Found 512 Cards With No SET

In the card game SET, each card has 4 features with 3 options, 81 cards in all, and
three cards make a SET when every feature is all the same or all different. At most 20
cards can avoid a SET.

With 8 features there are 6,561 cards. A hand with no SET is called a cap set, and the
biggest anyone had built had 496 cards. In 2023 FunSearch, an AI from Google DeepMind
that writes code, wrote a short scoring rule that picks 512. Each of their 130,816
pairs rules out a third card (red), and not one of those is in the hand. The true
maximum is still unknown.

Listen: strings and a soft choir in D minor; a handpan answers each checked pair.

Made with Python, NumPy, PyTorch & OpenCV. Sound synthesized in NumPy.
#capset #combinatorics #mathart #generativeart #randomplots
"""

import gc
import itertools

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from common import audio
from common.gpu import select_device, wide_blur
from common.image_processing import ImageProcessingSettings
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    blit_mask,
    frame_count,
    latex_mask,
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "No three of these cards\nmake a SET"
HOOK_Y = 236
HOOK_COLOUR = "#f2f6ff"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 6.43  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The cap set ------------------------------------------------------------------
N_DIM = 8
# Screen layout of Z_3^8: rows from coordinates 0-3, columns from 6, 7, 4, 5 (most
# significant first); each coordinate's values sit in the order 1, 0, 2, so 0 is in the
# middle and the picture shows the set's symmetry v -> -v as a 180 degree turn.
AXES = (0, 1, 2, 3, 6, 7, 4, 5)
VALUE_POSITION = np.array([1, 0, 2])
GAP_TRIPLE = 0.16  # units (cell pitches) between groups of three cells
GAP_BLOCK = 0.7  # units between 9x9 blocks

# --- Timeline (s) -----------------------------------------------------------------
DECK_PROBES = (0.25, 2.3)  # pairs of cards checked in the 81-card deck
ZOOM_OUT = (2.25, 4.7)  # the deck shrinks into one block of the 6,561
BUILD = (2.55, 5.3)  # the other 492 cards join, in the program's order
GRID_PROBES = (5.5, 9.7)  # pairs checked anywhere in the 6,561
TOUR = (9.6, 13.3)  # the camera goes in close and back out
FADE_OUT = 0.4
TEXT = {  # (in, out) of each caption block at the bottom
    "deck": (0.35, 2.45),
    "eight": (2.75, 5.35),
    "record": (5.35, 9.65),
    "program": (9.75, 13.0),
    "unknown": (13.15, 15.0),
}

# --- Look -------------------------------------------------------------------------
GRID_Y = 925.0  # screen y of the layout's centre
FULL_WIDTH = 1050.0  # px the whole 81 x 81 layout spans
DECK_SCALE = 109.0  # px per cell in the deck view
TOUR_ZOOM = 3.4
BG = np.array([0.006, 0.008, 0.016])
SET_COLOURS = np.array(  # the three card colours, linear RGB
    [[1.0, 0.16, 0.32], [0.16, 0.95, 0.52], [0.55, 0.32, 1.0]]
)
FAMILY_COLOURS = np.array(  # the four families of 128 in the 512, linear RGB
    [[0.25, 0.8, 1.0], [1.0, 0.62, 0.2], [0.7, 0.42, 1.0], [1.0, 0.3, 0.55]]
)
EMBER = np.array([0.3, 0.045, 0.035])  # a ruled-out card
EMPTY = np.array([0.08, 0.1, 0.16])  # a card not yet decided
PROBE_RED = np.array([1.6, 0.18, 0.1])
TEXT_RGB = np.array([1.9, 1.85, 1.75])
ACCENT_RGB = np.array([0.5, 1.5, 2.2])
SHADOW = 0.92
GPU_WORKERS = 4
ATLAS_CELL = 128  # px per card in the glyph atlas

# --- Sound ------------------------------------------------------------------------
ROOT = 50  # D3
CHORDS = (  # (start s, MIDI notes) of the bed: Dm | Bb | F (record) | Gm | Dm(add9)
    (0.0, (50, 57, 62, 65)),
    (2.5, (46, 53, 62, 65)),
    (5.25, (53, 60, 65, 69, 72)),
    (9.6, (43, 55, 62, 70)),
    (12.9, (50, 57, 64, 65, 69)),
)
PENTATONIC = (0, 3, 5, 7, 10)  # D minor pentatonic for the handpan


def priority(el: tuple[int, ...], n: int) -> float:
    """
    The priority function FunSearch discovered for n = 8 (Romera-Paredes et al.,
    Nature 2023; google-deepmind/funsearch, cap_set.ipynb), verbatim apart from layout.
    """
    score = n
    in_el = 0
    el_count = el.count(0)
    if el_count == 0:
        score += n**2
        if el[1] == el[-1]:
            score *= 1.5
        if el[2] == el[-2]:
            score *= 1.5
        if el[3] == el[-3]:
            score *= 1.5
    else:
        if el[1] == el[-1]:
            score *= 0.5
        if el[2] == el[-2]:
            score *= 0.5
    for e in el:
        if e == 0:
            if in_el == 0:
                score *= n * 0.5
            elif in_el == el_count - 1:
                score *= 0.5
            else:
                score *= n * 0.5**in_el
            in_el += 1
        else:
            score += 1
    if el[1] == el[-1]:
        score *= 1.5
    if el[2] == el[-2]:
        score *= 1.5
    return score


def funsearch_cap(n: int = N_DIM):
    """All vectors of Z_3^n, and the indices FunSearch's greedy program picks, in order
    (its `solve`: add the highest-priority vector not yet ruled out, rule out every
    vector completing a line with it)."""
    vectors = np.array(list(itertools.product((0, 1, 2), repeat=n)), np.int64)
    powers = 3 ** np.arange(n - 1, -1, -1)
    p = np.array([priority(tuple(int(x) for x in v), n) for v in vectors])
    order = []
    while np.any(p != -np.inf):
        i = int(np.argmax(p))
        if order:
            blocking = ((-vectors[order] - vectors[i]) % 3) @ powers
            p[blocking] = -np.inf
        p[i] = -np.inf
        order.append(i)
    return vectors, np.array(order), powers


def family(v) -> int:
    """Which of the four families of 128 in the explicit 512 construction (the
    notebook's build_512_cap): weight 8; weight 4 on one of 8 supports; weight 4 on
    one of 16 supports with one reflection; weight 5."""
    support = tuple(i for i in range(len(v)) if v[i])
    if len(support) == 8:
        return 0
    if len(support) == 5:
        return 3
    sixteen = {
        (0, 1, 2, 3),
        (0, 1, 2, 5),
        (0, 3, 6, 7),
        (0, 5, 6, 7),
        (1, 3, 4, 6),
        (1, 4, 5, 6),
        (2, 3, 4, 7),
        (2, 4, 5, 7),
    }
    return 1 if support in sixteen else 2


def grid_position(vectors):
    """(row, column) in 0..80 of each vector in the screen layout."""
    pos = VALUE_POSITION[vectors[:, list(AXES)]]
    weights = 3 ** np.arange(3, -1, -1)
    return pos[:, :4] @ weights, pos[:, 4:] @ weights


TRIPLE = 3 + GAP_TRIPLE
BLOCK = 3 * TRIPLE - GAP_TRIPLE + GAP_BLOCK
EXTENT = 9 * BLOCK - GAP_BLOCK


def cell_centre(index):
    """World coordinate (cell units) of the centre of row/column `index`."""
    index = np.asarray(index)
    return (index // 9) * BLOCK + ((index % 9) // 3) * TRIPLE + index % 3 + 0.5


def card_atlas():
    """
    The 81 cards of the deck view, as a (9 * ATLAS_CELL)^2 alpha atlas: the card at
    in-block row r, column c has number r // 3 + 1, colour r % 3, shape c // 3 (oval,
    diamond, triangle) and shading c % 3 (solid, striped, open). Drawn at 4x.
    """
    s = 4 * ATLAS_CELL
    atlas = np.zeros((9 * ATLAS_CELL, 9 * ATLAS_CELL), np.float32)
    for r in range(9):
        for c in range(9):
            count, shape, shading = r // 3 + 1, c // 3, c % 3
            fill = np.zeros((s, s), np.uint8)
            edge = np.zeros((s, s), np.uint8)
            w, h = 0.17 * s, 0.46 * s
            for k in range(count):
                x = s / 2 + (k - (count - 1) / 2) * 0.235 * s
                y = s / 2
                if shape == 0:
                    pts = cv2.ellipse2Poly(
                        (int(x), int(y)), (int(w / 2), int(h / 2)), 0, 0, 360, 4
                    )
                elif shape == 1:
                    pts = np.array(
                        [[x, y - h / 2], [x + w / 2, y], [x, y + h / 2], [x - w / 2, y]]
                    )
                else:
                    pts = np.array(
                        [
                            [x, y - h / 2],
                            [x + w / 2 + 6, y + h / 2],
                            [x - w / 2 - 6, y + h / 2],
                        ]
                    )
                pts = np.round(pts).astype(np.int32)
                cv2.fillPoly(fill, [pts], 255)
                cv2.polylines(edge, [pts], True, 255, 14, cv2.LINE_AA)
            if shading == 0:
                ink = fill
            elif shading == 1:
                stripes = np.zeros((s, s), np.uint8)
                stripes[(np.arange(s) // 14) % 2 == 0] = 255
                ink = np.maximum(edge, (fill.astype(np.uint16) * stripes // 400))
            else:
                ink = edge
            small = cv2.resize(
                ink.astype(np.float32) / 255,
                (ATLAS_CELL, ATLAS_CELL),
                interpolation=cv2.INTER_AREA,
            )
            atlas[
                r * ATLAS_CELL : (r + 1) * ATLAS_CELL,
                c * ATLAS_CELL : (c + 1) * ATLAS_CELL,
            ] = small
    return atlas


def digit_masks(size):
    """Masks of 0..9 in Computer Modern, each in an equal-width cell on one baseline."""
    row = latex_mask(r"$0\,1\,2\,3\,4\,5\,6\,7\,8\,9$", size)
    ink = row.max(0) > 0.02
    edges = np.flatnonzero(np.diff(ink.astype(int)))
    starts, ends = edges[0::2] + 1, edges[1::2] + 1
    cell = int(0.5 * size) + 4
    digits = []
    for a, b in zip(starts, ends):
        glyph = row[:, a:b]
        box = np.zeros((row.shape[0], cell), np.float32)
        x = (cell - glyph.shape[1]) // 2
        box[:, x : x + glyph.shape[1]] = glyph
        digits.append(box)
    assert len(digits) == 10, len(digits)
    return digits


def ease_window(s, window, rise=0.4, fall=0.4):
    """0 -> 1 -> 0 over (in, out) with smoothstep edges of `rise` and `fall` s."""
    a, b = window
    return float(smoothstep((s - a) / rise)) * (
        1 - float(smoothstep((s - (b - fall)) / fall))
    )


def generate(settings: ImageProcessingSettings = None):
    """
    A cap set in Z_3^8 of size 512, the one FunSearch (Romera-Paredes et al., Nature
    625, 2023) discovered, shown as SET cards and then as 6,561 glass beads; a one-shot.

    The maths: three points of Z_3^n are on a line iff a + b + c = 0 (mod 3), which for
    SET cards (n = 4) is "each feature all the same or all different". `funsearch_cap`
    runs the FunSearch skeleton's greedy `solve` with the discovered `priority`: it
    adds the highest-priority vector still allowed and rules out -(a + b) for every
    pair, until nothing is left, giving 512 vectors (asserted: no pair's completion is
    in the set, and every other vector is ruled out, so the cap is maximal). Colour is
    the family of the explicit construction (4 x 128, asserted).

    Layout: a vector's row and column (0..80) come from coordinates AXES[:4] and
    AXES[4:] in base 3 with value order 1, 0, 2; cells are grouped in threes and 9x9
    blocks (GAP_TRIPLE, GAP_BLOCK). The deck is the 9x9 block holding 20 cap points
    (the leftmost such block); its in-block row/column digits are the card features
    (`card_atlas`). Those 20 are on from frame 0; the other 492 light up over BUILD in
    the greedy program's order, the counter passing the old record 496 near 5.0 s and
    landing on 512 at BUILD[1]. Each lit point rules out the completions with all
    earlier ones (ember). Probes: random pairs (settings.rng, the only randomness)
    flash white with lines to their completion, which flashes red; deck probes use
    pairs in the deck (their completion is in the deck too).

    Camera: deck scale DECK_SCALE px/cell, zoom out (log-scale smoothstep, the deck's
    centre sliding from mid-screen to its place) to the whole layout FULL_WIDTH px wide,
    a TOUR in to x TOUR_ZOOM on the other 20-point block and back. Render: per pixel on
    the GPU, invert the layout to (cell, local coords), and shade either a glass card
    (rounded-rect SDF, rim light, sweeping specular, glyphs from the atlas via
    grid_sample) or a glass bead (sphere normal, Fresnel rim, inner glow, two
    speculars), blended by on-screen cell size; probe lines as segment distance fields;
    bloom with wide_blur, tone map 1 - exp(-x). Text is LaTeX masks over a feathered
    dark halo. render_frames on GPU_WORKERS threads.

    Sound: `soundtrack`, a string + choir bed in D minor with handpan accents on every
    probe (pitch from the completion's coordinates). The posted video is --seed 0
    (frames and soundtrack) with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    # --- The cap set, checked ---------------------------------------------------------
    vectors, order, powers = funsearch_cap()
    cap = vectors[order]
    assert len(order) == 512
    pair_a, pair_b = np.triu_indices(512, 1)
    completion = ((-cap[pair_a] - cap[pair_b]) % 3) @ powers
    assert not np.isin(completion, order).any(), "not a cap set"
    families = np.array([family(v) for v in cap])
    assert np.all(np.bincount(families) == 128)
    rows, cols = grid_position(vectors)
    logger.info(f"Cap set: 512 vectors, {len(pair_a):,} pairs checked, no line")

    lit_grid = np.zeros((81, 81), bool)
    lit_grid[rows[order], cols[order]] = True
    counts = np.zeros((9, 9), int)
    np.add.at(counts, (rows[order] // 9, cols[order] // 9), 1)
    twenties = np.argwhere(counts == 20)
    deck_block = twenties[np.argmin(twenties[:, 1])]
    tour_block = twenties[np.argmax(twenties[:, 1])]
    in_deck = (rows[order] // 9 == deck_block[0]) & (cols[order] // 9 == deck_block[1])
    logger.info(f"Deck block {deck_block}, tour block {tour_block}")

    # Lighting order: the deck's 20 first (on at frame 0), then the rest as picked.
    sequence = np.concatenate([order[in_deck], order[~in_deck]])
    seq_family = np.concatenate([families[in_deck], families[~in_deck]])
    grid_s = np.linspace(BUILD[0], BUILD[1], 20001)
    build_n = 20 + 492 * smoothstep((grid_s - BUILD[0]) / (BUILD[1] - BUILD[0]))
    light_time = np.full(512, -10.0)
    light_time[20:] = np.interp(np.arange(21, 513), build_n, grid_s)
    # When each vector is ruled out: the light time of the point that completes a line.
    ruled = np.full(len(vectors), np.inf)
    for k in range(1, 512):
        blocked = ((-vectors[sequence[:k]] - vectors[sequence[k]]) % 3) @ powers
        ruled[blocked] = np.minimum(ruled[blocked], light_time[k])
    ruled[sequence] = np.inf
    assert np.isfinite(ruled).sum() == len(vectors) - 512, "cap not maximal"

    # Per-cell tables (81 x 81) for the shader.
    cell_light = np.full((81, 81), np.inf)
    cell_light[rows[sequence], cols[sequence]] = light_time
    cell_ruled = np.full((81, 81), np.inf)
    cell_ruled[rows, cols] = ruled
    cell_colour = np.zeros((81, 81, 3))
    cell_colour[rows[sequence], cols[sequence]] = FAMILY_COLOURS[seq_family]

    def counter_at(s):
        return int(np.clip(np.floor(np.interp(s, grid_s, build_n) + 1e-6), 20, 512))

    # --- Probes: (start, a, b, c) as (row, col) cells -----------------------------------
    deck_cap = cap[in_deck]
    probes = []
    deck_times = np.linspace(DECK_PROBES[0], DECK_PROBES[1] - 0.55, 4)
    for t0 in deck_times:
        i, j = rng.choice(20, 2, replace=False)
        c = ((-deck_cap[i] - deck_cap[j]) % 3) @ powers
        a, b = deck_cap[i] @ powers, deck_cap[j] @ powers
        probes.append((float(t0), 0.55, a, b, int(c)))
    grid_times = np.arange(GRID_PROBES[0], GRID_PROBES[1] - 0.8, 0.34)
    for t0 in grid_times:
        i, j = rng.choice(512, 2, replace=False)
        c = ((-cap[i] - cap[j]) % 3) @ powers
        probes.append((float(t0), 0.95, cap[i] @ powers, cap[j] @ powers, int(c)))
    probes = [
        (t0, length, (rows[a], cols[a]), (rows[b], cols[b]), (rows[c], cols[c]))
        for t0, length, a, b, c in probes
    ]

    # --- Camera -----------------------------------------------------------------------
    full_scale = FULL_WIDTH / EXTENT
    centre_world = np.array([EXTENT / 2, EXTENT / 2])  # (x, y)
    deck_centre = np.array(
        [
            deck_block[1] * BLOCK + (3 * TRIPLE - GAP_TRIPLE) / 2,
            deck_block[0] * BLOCK + (3 * TRIPLE - GAP_TRIPLE) / 2,
        ]
    )
    tour_centre = np.array(
        [
            tour_block[1] * BLOCK + (3 * TRIPLE - GAP_TRIPLE) / 2,
            tour_block[0] * BLOCK + (3 * TRIPLE - GAP_TRIPLE) / 2,
        ]
    )
    screen_centre = np.array([WIDTH / 2, GRID_Y])

    def zoom_between(u, scale0, scale1, anchor_world, anchor_screen0, anchor_screen1):
        """Camera (scale, world centre) with the anchor gliding between screen points."""
        scale = scale0 * (scale1 / scale0) ** u
        anchor_screen = anchor_screen0 + (anchor_screen1 - anchor_screen0) * u
        return scale, anchor_world - (anchor_screen - screen_centre) / scale

    deck_full_screen = screen_centre + (deck_centre - centre_world) * full_scale
    tour_full_screen = screen_centre + (tour_centre - centre_world) * full_scale

    def camera(s):
        if s < ZOOM_OUT[0]:
            push = 1 + 0.035 * s / ZOOM_OUT[0]
            return DECK_SCALE * push, deck_centre
        if s < ZOOM_OUT[1]:
            u = float(smoothstep((s - ZOOM_OUT[0]) / (ZOOM_OUT[1] - ZOOM_OUT[0])))
            return zoom_between(
                u,
                DECK_SCALE * 1.035,
                full_scale,
                deck_centre,
                screen_centre,
                deck_full_screen,
            )
        breathe = 1 + 0.025 * float(smoothstep((s - ZOOM_OUT[1]) / 4.0))
        tour_len = TOUR[1] - TOUR[0]
        u = (s - TOUR[0]) / tour_len
        if 0 < u < 1:
            # in over 40%, hold, out over 40%
            k = float(smoothstep(u / 0.4)) * (1 - float(smoothstep((u - 0.6) / 0.4)))
            return zoom_between(
                k,
                full_scale * breathe,
                full_scale * TOUR_ZOOM,
                tour_centre,
                tour_full_screen,
                screen_centre,
            )
        return full_scale * breathe, centre_world

    # --- Text, built once ---------------------------------------------------------------
    def tex(words, size):
        return latex_mask(words, size)

    captions = {
        "deck": [
            tex(
                r"$81\ \mathrm{cards}\text{:}\ \mathrm{4\ features{,}\ 3\ options\ each}$",
                52,
            ),
            tex(r"$\mathrm{the\ most\ with\ no\ SET\ is}\ 20$", 52),
        ],
        "eight": [
            tex(r"$8\ \mathrm{features}\text{:}\ 3^8 = 6{,}561\ \mathrm{cards}$", 56),
            tex(r"$\mathrm{best\ ever\ found\ by\ people}\text{:}\ 496$", 52),
        ],
        "record": [
            tex(r"$\mathrm{FunSearch\ (an\ AI){,}\ 2023}\text{:}\ 512$", 60),
            tex(r"$130{,}816\ \mathrm{pairs{,}\ not\ one\ SET}$", 52),
        ],
        "program": [
            tex(r"$\mathrm{the\ AI\ wrote\ the\ scoring\ rule}$", 54),
            tex(r"$\mathrm{that\ picks\ these\ cards}$", 54),
        ],
        "unknown": [
            tex(r"$\mathrm{with\ 8\ features{,}\ the\ true\ maximum}$", 52),
            tex(r"$\mathrm{is\ still\ unknown}$", 52),
        ],
    }
    accent_lines = {("record", 0)}
    digits = digit_masks(150)
    suffix = latex_mask(r"$\mathrm{cards{,}\ no\ SET}$", 150)
    rows_d = digits[0].shape[0]
    suffix = cv2.resize(
        suffix,
        (int(suffix.shape[1] * rows_d / suffix.shape[0] * 0.8), int(rows_d * 0.8)),
    )
    suffix = np.pad(suffix, ((rows_d - suffix.shape[0], 0), (40, 0)))
    COUNTER_H = 62
    counter_cache = {}

    def counter_mask(n):
        if n not in counter_cache:
            mask = np.hstack([digits[int(d)] for d in str(n)] + [suffix])
            size = (int(mask.shape[1] * COUNTER_H / mask.shape[0]), COUNTER_H)
            counter_cache[n] = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
        return counter_cache[n]

    for n in range(20, 513):
        counter_mask(n)

    # --- GPU state ----------------------------------------------------------------------
    device = select_device()

    def tt(a, dtype=torch.float32):
        return torch.tensor(np.asarray(a), dtype=dtype, device=device)

    ys, xs = torch.meshgrid(
        torch.arange(HEIGHT, device=device, dtype=torch.float32) + 0.5,
        torch.arange(WIDTH, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    atlas = tt(card_atlas())[None, None]  # (1, 1, H, W)
    t_light = tt(np.where(np.isinf(cell_light), 1e9, cell_light))
    t_ruled = tt(np.where(np.isinf(cell_ruled), 1e9, cell_ruled))
    t_colour = tt(cell_colour)
    set_colour_cell = np.zeros((81, 81, 3))
    for r in range(81):
        set_colour_cell[r, :] = SET_COLOURS[(r % 9) % 3]
    t_set_colour = tt(set_colour_cell)
    t_bg = tt(BG)
    t_ember, t_empty, t_red = tt(EMBER), tt(EMPTY), tt(PROBE_RED)
    light_dir = np.array([-0.45, -0.6, 0.66])
    light_dir /= np.linalg.norm(light_dir)
    t_text_rgb, t_accent_rgb = tt(TEXT_RGB), tt(ACCENT_RGB)
    vignette = tt(
        1.0
        - 0.35
        * (
            ((np.arange(HEIGHT)[:, None] - GRID_Y) / 1100.0) ** 2
            + ((np.arange(WIDTH)[None, :] - WIDTH / 2) / 900.0) ** 2
        )
    ).clamp(0.5, 1)[..., None]

    def invert(w):
        """World coordinate -> (cell index 0..80, local 0..1, valid)."""
        b = torch.floor(w / BLOCK)
        r1 = w - b * BLOCK
        t = torch.clamp(torch.floor(r1 / TRIPLE), max=2)
        r2 = r1 - t * TRIPLE
        c = torch.floor(r2)
        valid = (b >= 0) & (b < 9) & (r2 < 3) & (r1 < 3 * TRIPLE - GAP_TRIPLE)
        index = (b * 9 + t * 3 + c).clamp(0, 80)
        return index.long(), r2 - c, valid

    def probe_state(s):
        """Per-probe (alpha, a, b, c) active at s."""
        out = []
        for t0, length, a, b, c in probes:
            u = (s - t0) / length
            if 0 <= u <= 1:
                alpha = float(smoothstep(u / 0.2)) * (
                    1 - float(smoothstep((u - 0.7) / 0.3))
                )
                out.append((alpha, a, b, c, u))
        return out

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)
        scale, centre = camera(s)
        scale = float(scale)
        card_w = float(smoothstep((scale - 52.0) / 40.0))
        active = probe_state(s)

        with torch.no_grad():
            wx = float(centre[0]) + (xs - WIDTH / 2) / scale
            wy = float(centre[1]) + (ys - GRID_Y) / scale
            ci, fx, vx = invert(wx)
            ri, fy, vy = invert(wy)
            valid = (vx & vy).float()
            # the other blocks stay dim until the deck opens out
            others = 0.3 + 0.7 * float(smoothstep((s - ZOOM_OUT[0]) / 1.2))
            if others < 1:
                deck_cell = (
                    (ri // 9 == int(deck_block[0])) & (ci // 9 == int(deck_block[1]))
                ).float()
                valid = valid * (deck_cell + (1 - deck_cell) * others)
            lit_t = t_light[ri, ci]
            ruled_t = t_ruled[ri, ci]
            lit = ((s - lit_t) / 0.25).clamp(0, 1)
            flash = torch.exp(-((s - lit_t).clamp(min=0) / 0.18)) * (s >= lit_t)
            ember = ((s - ruled_t) / 0.35).clamp(0, 1)
            colour = t_colour[ri, ci]

            # probe highlights per cell
            pair_hi = torch.zeros_like(fx)
            third_hi = torch.zeros_like(fx)
            for alpha, a, b, c, _ in active:
                for cell, target in ((a, pair_hi), (b, pair_hi), (c, third_hi)):
                    hit = ((ri == int(cell[0])) & (ci == int(cell[1]))).float()
                    target += alpha * hit

            dx = fx - 0.5
            dy = fy - 0.5
            image = t_bg.expand(HEIGHT, WIDTH, 3).clone()

            # --- beads -------------------------------------------------------------------
            if card_w < 1:
                radius = 0.36
                d = torch.sqrt(dx * dx + dy * dy)
                cover = ((radius - d) * scale + 0.5).clamp(0, 1) * valid
                nx, ny = dx / radius, dy / radius
                nz = torch.sqrt((1 - nx * nx - ny * ny).clamp(min=0))
                lambert = (
                    nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2]
                ).clamp(min=0)
                # reflection of the view ray (0, 0, -1) ... use half-vector speculars
                hx, hy, hz = light_dir[0], light_dir[1], light_dir[2] + 1
                hn = np.sqrt(hx * hx + hy * hy + hz * hz)
                spec = ((nx * hx + ny * hy + nz * hz) / hn).clamp(min=0) ** 60
                spec2 = (
                    (-nx * 0.5 - ny * 0.62 * -1 + nz * 0.6).clamp(min=0) / 0.95
                ) ** 18
                rim = (1 - nz) ** 2.2
                body = (
                    colour * (0.18 + 0.55 * lambert[..., None] + 1.1 * rim[..., None])
                    + colour * (0.9 * nz**3)[..., None]
                )
                bead = (
                    body
                    + 2.2 * spec[..., None]
                    + 0.35 * spec2[..., None] * colour
                    + flash[..., None] * (1.5 + 2.0 * colour)
                )
                bead = bead * (1 + 1.2 * pair_hi[..., None]) + pair_hi[..., None] * 0.6
                bead_a = cover * lit
                # undecided / ruled-out dots
                small = 0.085 + 0.015 * ember
                dot_cover = ((small - d) * scale + 0.6).clamp(0, 1) * valid
                dot = t_empty * (1 - ember[..., None]) + t_ember * ember[..., None]
                # the red ring of a probe's completion
                ring = torch.exp(-(((d - 0.4) * scale / 1.6) ** 2)) * valid
                beads = (
                    dot * (dot_cover * (1 - lit))[..., None]
                    + bead * bead_a[..., None]
                    + t_red * (ring * third_hi)[..., None]
                    + t_red * 0.6 * (dot_cover * third_hi)[..., None]
                )
                image = image + (1 - card_w) * beads

            # --- cards -------------------------------------------------------------------
            if card_w > 0:
                half, corner = 0.44, 0.07
                qx = dx.abs() - (half - corner)
                qy = dy.abs() - (half - corner)
                outside = torch.sqrt(qx.clamp(min=0) ** 2 + qy.clamp(min=0) ** 2)
                sdf = (
                    outside
                    + torch.minimum(torch.maximum(qx, qy), torch.zeros_like(qx))
                    - corner
                )
                inside = ((-sdf) * scale + 0.5).clamp(0, 1) * valid
                edge = torch.exp(-((sdf * scale / 1.4) ** 2)) * valid
                # glyphs from the atlas
                u = ((ci % 9).float() + fx) / 9 * 2 - 1
                v = ((ri % 9).float() + fy) / 9 * 2 - 1
                grid = torch.stack([u, v], -1)[None]
                ink = F.grid_sample(atlas, grid, mode="bilinear", align_corners=False)[
                    0, 0
                ]
                lit_card = lit
                glyph_col = t_set_colour[ri, ci]
                sweep_pos = -0.4 + 1.9 * ((s * 0.42) % 1.6)
                sweep = torch.exp(-((((fx + fy) * 0.7 - sweep_pos) / 0.09) ** 2))
                glass = torch.tensor([0.02, 0.026, 0.045], device=device) + (
                    0.05 * (1 - fy)
                )[..., None] * torch.tensor([0.4, 0.5, 0.9], device=device)
                level = 0.13 + 0.87 * lit_card
                card = (
                    glass * inside[..., None]
                    + (ink * inside)[..., None]
                    * glyph_col
                    * (0.12 + 1.6 * lit_card)[..., None]
                    + edge[..., None]
                    * torch.tensor([0.55, 0.65, 0.9], device=device)
                    * (0.25 + 1.1 * level)[..., None]
                    + (sweep * inside * (0.05 + 0.12 * lit_card))[..., None]
                )
                card = (
                    card
                    + (edge * pair_hi)[..., None] * 2.5
                    + (inside * pair_hi * 0.08)[..., None]
                )
                card = (
                    card + t_red * ((edge * 2.2 + inside * 0.25) * third_hi)[..., None]
                )
                image = image + card_w * card

            # --- probe lines ---------------------------------------------------------------
            if active:
                lines = torch.zeros_like(fx)
                reds = torch.zeros_like(fx)
                for alpha, a, b, c, u in active:
                    pc = np.array([cell_centre(c[1]), cell_centre(c[0])])
                    sc = (pc - centre) * scale + np.array([WIDTH / 2, GRID_Y])
                    for p in (a, b):
                        pp = np.array([cell_centre(p[1]), cell_centre(p[0])])
                        sp = (pp - centre) * scale + np.array([WIDTH / 2, GRID_Y])
                        # the line grows from the pair to the completion
                        grow = float(smoothstep(u / 0.35))
                        end = sp + (sc - sp) * grow
                        seg = end - sp
                        length2 = float(seg @ seg) + 1e-6
                        h = (
                            ((xs - sp[0]) * seg[0] + (ys - sp[1]) * seg[1]) / length2
                        ).clamp(0, 1)
                        dist = torch.sqrt(
                            (xs - sp[0] - h * seg[0]) ** 2
                            + (ys - sp[1] - h * seg[1]) ** 2
                        )
                        glow = torch.exp(-((dist / 2.0) ** 2))
                        lines += alpha * glow * (1 - h)
                        reds += alpha * glow * h
                image = image + lines[..., None] * 1.3 + reds[..., None] * t_red * 1.0

            # --- bloom, text, tone map ----------------------------------------------------
            bloom = (
                0.5 * wide_blur(image, 4.0, 2)
                + 0.45 * wide_blur(image, 18.0, 4)
                + 0.35 * wide_blur(image, 60.0, 8)
            )
            image = (image + bloom) * vignette

            text = np.zeros((HEIGHT, WIDTH, 2), np.float32)

            def put(mask, y, alpha, channel=0):
                if alpha > 0.002:
                    blit_mask(
                        text[..., channel : channel + 1],
                        mask,
                        WIDTH // 2,
                        int(y),
                        (1.0,),
                        alpha,
                        "centre",
                    )

            y_text = 1465
            for key, window in TEXT.items():
                fall = 0.4 if window[1] < DURATION else 0.01
                alpha = ease_window(s, window, 0.4, fall)
                if alpha <= 0:
                    continue
                y = y_text
                for i, mask in enumerate(captions[key]):
                    put(mask, y, alpha, 1 if (key, i) in accent_lines else 0)
                    y += int(mask.shape[0] + 18)
            hud = float(smoothstep((s - 2.95) / 0.4))
            if hud > 0:
                put(
                    counter_mask(counter_at(s)),
                    250,
                    hud,
                    1 if counter_at(s) > 496 else 0,
                )
            text_t = torch.tensor(text, device=device)
            cover_all = text_t.sum(-1, keepdim=True).clamp(0, 1)
            shadow = (
                3.2 * wide_blur(cover_all, 14.0, 2)
                + 2.2 * wide_blur(cover_all, 46.0, 8)
            ).clamp(0, 1)
            glyphs = text_t[..., :1] * t_text_rgb + text_t[..., 1:] * t_accent_rgb
            image = image * (1 - SHADOW * shadow) + glyphs * (
                1 + 0.3 * wide_blur(cover_all, 4.0, 2)
            )
            image = 1.0 - torch.exp(-1.15 * image)
            fade = 1 - float(smoothstep((s - (DURATION - FADE_OUT)) / FADE_OUT))
            return 255.0 * image * fade

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        rgb=True,
        workers=GPU_WORKERS,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    events = [(t0, length, c) for t0, length, _, _, c in probes]
    track = soundtrack(events, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(events, rng):
    """
    Ambient: a soft pad (low notes), strings (upper notes) and one "u" choir voice hold the bed chords (CHORDS:
    Dm | Bb as the deck opens into 8 features | F major exactly when the hand reaches
    512 | Gm | Dm add9 for the open question), swelling through the build. A handpan
    answers every probe as its line reaches the ruled-out card: pitch from that card's
    row (D minor pentatonic, higher on screen = higher), pan from its column. A low
    handpan and a choir octave mark 512. settings.audio_rng humanises timing/velocity
    and seeds the reverb. One-shot: circular=False, master(loop=False).
    """
    track = audio.silence(DURATION)
    bounds = [c[0] for c in CHORDS] + [DURATION]
    for k, (start, notes) in enumerate(CHORDS):
        length = bounds[k + 1] - start + (0.6 if k < len(CHORDS) - 1 else 0)
        build = k in (1, 2)
        for i, midi in enumerate(notes):
            hz = float(audio.midi_to_hz(midi))
            velocity = (0.2 if i == 0 else 0.14) * (1.25 if build else 1.0)
            if i < 2:  # the low notes: a soft pad
                voice = audio.pad(
                    hz,
                    length,
                    velocity,
                    attack=1.2 if k else 0.1,
                    release=2.0,
                    brightness=0.35,
                )
            else:  # the upper notes: bowed strings
                voice = audio.strings(
                    hz,
                    length,
                    velocity,
                    attack=1.0 if k else 0.15,
                    release=1.8,
                    brightness=0.45 if build else 0.3,
                )
            audio.add(track, voice, start, circular=False)
            if i == len(notes) - 2:  # one choir voice inside the chord
                c = audio.choir(
                    hz, length, 0.12, attack=1.2 if k else 0.2, release=2.0, vowel="u"
                )
                audio.add(track, c, start, circular=False)

    def handpan(midi, when, velocity, position):
        when = max(0.0, when + float(rng.normal(0, 0.006)))
        velocity = float(np.clip(velocity + rng.normal(0, 0.03), 0.1, 0.9))
        note = audio.handpan(float(audio.midi_to_hz(midi)), round(velocity, 2), 4.5)
        audio.add(track, audio.pan(note, position), when, circular=False)

    for t0, length, (row, col) in events:
        degree = int(80 - row) * 7 // 80  # 0..7 over the layout's height
        midi = ROOT + 12 + PENTATONIC[degree % 5] + 12 * (degree // 5)
        handpan(midi, t0 + 0.35 * length, 0.42, 0.8 * (col - 40) / 40)
    # the build: a rising handpan line through the 492, then the record
    for i, when in enumerate(np.linspace(BUILD[0] + 0.1, BUILD[1] - 0.45, 6)):
        handpan(
            ROOT + 12 + PENTATONIC[i % 5] + 12 * (i // 5), when, 0.3 + 0.04 * i, 0.0
        )
    handpan(ROOT - 12 + 7 + 12, BUILD[1], 0.6, 0.0)  # F under 512
    handpan(ROOT + 24 + 3, BUILD[1] + 0.02, 0.4, 0.2)
    handpan(ROOT + 12, DURATION - 2.0, 0.4, -0.1)

    track = audio.highpass(track, 45.0, circular=False)
    track = audio.lowpass(track, 6500.0, circular=False)
    track = audio.reverb(track, rng, rt60=4.5, wet=0.4, tone=3800.0, circular=False)
    logger.info(f"Soundtrack: pad, strings + choir bed, {len(events)} handpan probes")
    audio.fade(track, fade_out=1.2)  # the bed dies away with the picture
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
