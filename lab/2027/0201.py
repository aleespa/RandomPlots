"""
This Fern Is Four Lines of Maths

Start with one dot. Pick one of four rules at random, move the dot, repeat. After three
million jumps the dots have drawn a fern: the Barnsley fern, a fractal published by
Michael Barnsley in 1988.

Each rule shrinks, turns and shifts the whole fern: one flattens it into the stem, one
makes the rest of the fern a little smaller, two make the lowest pair of leaves. So every
leaf is a copy of the whole fern. The video dives 16 leaves deep, zooming over 70 million
times, and lands on the same fern.

Listen: a choir and pad hold the chord, each jump strikes a note for its rule, and a
flute plays one note per leaf of the dive.

Made with Python, NumPy, PyTorch & OpenCV. Sound synthesized in NumPy.
#barnsleyfern #fractal #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
import torch
from loguru import logger
from numba import njit

from common import audio
from common.gpu import blur, gaussian_kernel, select_device, splat, wide_blur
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
HOOK = "These four rules draw a fern"
HOOK_Y = 236
HOOK_COLOUR = "#f2fff4"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 4.29  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The fern: Barnsley's four affine maps f(p) = A p + b and their odds ------------
MAPS_A = np.array(
    [
        [[0.0, 0.0], [0.0, 0.16]],  # f1: the stem
        [[0.85, 0.04], [-0.04, 0.85]],  # f2: the rest of the fern, a little smaller
        [[0.20, -0.26], [0.23, 0.22]],  # f3: the lowest left leaf
        [[-0.15, 0.28], [0.26, 0.24]],  # f4: the lowest right leaf (mirrored)
    ]
)
MAPS_B = np.array([[0.0, 0.0], [0.0, 1.6], [0.0, 1.6], [0.0, 0.44]])
ODDS = np.array([0.01, 0.85, 0.07, 0.07])
FERN_BOX = np.array([[-2.19, 0.0], [2.66, 0.0], [-2.19, 10.0], [2.66, 10.0]])
FERN_SIZE = 10.3  # its diameter, fern units
N_POINTS = 3_000_000  # the chaos game's jumps, all shown by BUILD[1]

# --- Timeline (s) ------------------------------------------------------------------
JUMPS = 14  # jumps shown one by one
JUMP_FIRST, JUMP_RATIO = 0.25, 0.86  # first jump's duration, then each one shorter
JUMP_START = -0.08  # the first jump is already under way at frame 0
BUILD_END = 3.4  # 3 million points by now
SWITCH = (3.65, 4.05)  # the chaos game's points hand over to the dive's
RULES_OUT = (3.6, 4.0)
ZOOM = (3.85, 13.5)  # the dive
RAMP_IN, RAMP_OUT = 1.3, 2.0
TEXT1 = (4.55, 8.25)  # every leaf is a copy
TEXT2 = (8.65, 12.85)  # the self-similarity equation
END_IN = (13.25, 13.85)  # closing line and the landed fern's highlight
FADE_OUT = 0.35

# --- The dive ------------------------------------------------------------------------
DEPTH = 16  # leaves deep (each step f3 or f4)
MAX_COND = 1.5  # every copy on the way is at most this squashed
END_COND = 1.12  # and the last one nearly not at all
LEAF_PX = 115.0  # a copy smaller than this on screen is drawn as points, not split
POINT_DENSITY = 0.5  # points per px^2 of a drawn copy's size squared
SLICE_MAX = 160_000

# --- Layout (px) ---------------------------------------------------------------------
SCALE = 94.0  # px per fern unit
X_MID = 0.235  # fern x at the screen's centre line
CX, BASE_Y = (
    478.0,
    1296.0,
)  # the stem's foot is at y = BASE_Y; centred left of the buttons
CENTRE = np.array([X_MID, 5.0])  # fern point at the frame's centre of attention
COUNTER_Y = 1326
RULES_Y, RULES_STEP = 1408, 62
RULES_X = 66
BOTTOM_Y = 1395  # dive text
HUD_Y, HUD_HEIGHT = 236, 46

# --- Look: dark glass ----------------------------------------------------------------
# Tint of each rule's part (f1 stem, f2 body, f3 left leaf, f4 right leaf), linear RGB.
TINTS = np.array(
    [
        [1.00, 0.80, 0.45],  # stem: amber
        [0.20, 1.00, 0.55],  # body: emerald
        [0.25, 0.78, 1.00],  # left leaf: aqua
        [0.95, 0.55, 1.00],  # right leaf: orchid
    ]
)
TEXT_TINTS = ["#ffd9a0", "#9dffc8", "#a6e4ff", "#f3c2ff"]
BG_TOP, BG_BOTTOM = np.array([0.006, 0.014, 0.022]), np.array([0.002, 0.004, 0.008])
HAZE = np.array([0.010, 0.030, 0.024])
DENSITY_GAIN = 1.25  # coverage = 1 - exp(-gain * density)
BUMP = 14.0  # height-field slope for the glass normals
LIGHT = np.array([-0.45, -0.62, 0.64])
TEXT_RGB = np.array([1.9, 1.85, 1.7])
SHADOW = 0.94
DIM = 0.72  # the landed fern's surroundings dim by this much
EXPOSURE = 1.15
GPU_WORKERS = 4

# --- Sound ---------------------------------------------------------------------------
RULE_NOTES = (45, 64, 69, 71)  # MIDI per rule: A2, E4, A4, B4
FLUTE_STEPS = (
    81,
    79,
    76,
    74,
    72,
    71,
    69,
    67,
    64,
    62,
    64,
    67,
    69,
    71,
    72,
    76,
)  # A minor
CHORDS = (  # (time s, MIDI notes): Am, F, C, G, Am
    (0.0, (45, 57, 60, 64)),
    (4.1, (41, 57, 60, 65)),
    (7.2, (48, 55, 60, 64)),
    (10.3, (43, 55, 59, 62)),
    (13.5, (45, 57, 60, 64, 69)),
)


@njit(cache=True)
def chaos_game(choices, a, b):
    """The orbit p_{k+1} = f_{choice_k}(p_k) from p_0 = (0, 0), a point of the fern."""
    n = len(choices)
    out = np.zeros((n + 1, 2), np.float64)
    x, y = 0.0, 0.0
    for k in range(n):
        i = choices[k]
        x, y = (
            a[i, 0, 0] * x + a[i, 0, 1] * y + b[i, 0],
            a[i, 1, 0] * x + a[i, 1, 1] * y + b[i, 1],
        )
        out[k + 1, 0] = x
        out[k + 1, 1] = y
    return out


def draw_choices(rng):
    """The rule picked at each jump, by Barnsley's odds. The first JUMPS (shown one by
    one) are redrawn until all four rules appear among them."""
    while True:
        first = rng.choice(4, JUMPS, p=ODDS)
        if len(set(first.tolist())) == 4:
            break
    rest = rng.choice(4, N_POINTS + 64 - JUMPS, p=ODDS)
    return np.concatenate([first, rest]).astype(np.int64)


def pick_address(rng):
    """A path of DEPTH leaves (f3 or f4), with an even number of mirrors (so the last
    copy is not reflected), every copy on the way at most MAX_COND squashed, the last
    at most END_COND."""
    for _ in range(200_000):
        word = rng.integers(2, 4, DEPTH)
        if (word == 3).sum() % 2:
            continue
        m, ok = np.eye(2), True
        for d in word:
            m = m @ MAPS_A[d]
            s = np.linalg.svd(m, compute_uv=False)
            if s[0] / s[1] > MAX_COND:
                ok = False
                break
        if ok and s[0] / s[1] <= END_COND:
            return word
    raise RuntimeError("no address found")


def compose(word):
    """Prefix maps M_{w[:k]} = f_{w0} o ... o f_{w(k-1)} as (A, b), k = 0..len(word)."""
    a, b = np.eye(2), np.zeros(2)
    out = [(a, b)]
    for d in word:
        a, b = a @ MAPS_A[d], a @ MAPS_B[d] + b
        out.append((a, b))
    return out


def rotation(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s], [s, c]])


def dive_profile():
    """q(s): fraction of the dive's log-zoom done at time s (trapezoidal speed with
    smoothstep ramps), tabulated on a fixed grid so it is the same at any FPS."""
    s = np.linspace(ZOOM[0], ZOOM[1], 40001)
    speed = smoothstep((s - ZOOM[0]) / RAMP_IN) * (
        1 - smoothstep((s - (ZOOM[1] - RAMP_OUT)) / RAMP_OUT)
    )
    q = np.concatenate([[0], np.cumsum(0.5 * (speed[1:] + speed[:-1]))])
    return s, q / q[-1]


def jump_times():
    d = JUMP_FIRST * JUMP_RATIO ** np.arange(JUMPS)
    return JUMP_START + np.concatenate([[0], np.cumsum(d)])  # JUMPS + 1 edges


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


def hex_rgb(colour):
    return np.array([int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)])


def build(settings):
    """Everything t-independent. Returns render(frame) and the facts the sound needs."""
    rng = settings.rng
    choices = draw_choices(rng)
    word = pick_address(rng)
    orbit = chaos_game(choices, MAPS_A, MAPS_B)
    prefixes = compose(word)
    a_w, b_w = prefixes[-1]
    u, sv, vt = np.linalg.svd(a_w)
    r_w = u @ vt  # the rotation part of the last copy (det > 0)
    phi_end = float(np.arctan2(r_w[1, 0], r_w[0, 0]))
    target = a_w @ CENTRE + b_w
    zoom_end = 1.0 / np.sqrt(np.linalg.det(a_w))
    # copy k fills the frame at log-zoom lam[k]; it holds mass[k] of the fern's points
    lam = np.array([-0.5 * np.log(abs(np.linalg.det(a))) for a, _ in prefixes])
    mass = np.concatenate([[1.0], np.cumprod(ODDS[word])])
    grid_s, grid_q = dive_profile()
    edges = jump_times()
    logger.info(
        f"Address {''.join(str(d + 1) for d in word)}: zoom x{zoom_end:,.0f}, "
        f"turn {np.degrees(phi_end):.0f} deg, squash {sv[0] / sv[1]:.3f}; "
        f"first rules {''.join(str(c + 1) for c in choices[:JUMPS])}"
    )

    def view(s):
        """(zoom, rotation, centre, level) at time s; level k = copy k fills the frame."""
        q = float(np.interp(s, grid_s, grid_q))
        z = zoom_end**q
        centre = target + (CENTRE - target) * (1 - q) / z
        level = float(np.interp(np.log(z), lam, np.arange(DEPTH + 1)))
        return z, phi_end * q, centre, level

    g = np.diag([SCALE, -SCALE])
    g0 = np.array([CX - SCALE * X_MID, BASE_Y])

    def camera(z, phi, centre):
        """screen = cam_a p + cam_b for a point p of the fern's plane."""
        turn = z * rotation(-phi)
        return g @ turn, g @ (CENTRE - turn @ centre) + g0

    margin = 40.0
    n_base = len(orbit) - SLICE_MAX - 64

    def copies(cam_a, cam_b, level, end):
        """
        The copies M_w(fern) drawn as points this frame. A copy bigger than 2 LEAF_PX on
        screen is split into its four parts, one under LEAF_PX is drawn as points, and in
        between both, crossfaded; copies off screen are dropped. Returns one array per
        field over all drawn copies.
        """
        la = int(np.floor(level))
        A, B = cam_a[None], cam_b[None]
        massv, frac = np.ones(1), np.ones(1)
        ids = np.zeros(1, np.uint64)
        dig0, dig1 = np.full(1, -1), np.full(1, -1)
        on_path = np.ones(1, bool)
        depth = 0
        out = []
        while len(A):
            corners = np.einsum("nij,kj->nki", A, FERN_BOX) + B[:, None, :]
            lo, hi = corners.min(1), corners.max(1)
            keep = (
                (hi[:, 0] > -margin)
                & (lo[:, 0] < WIDTH + margin)
                & (hi[:, 1] > -margin)
                & (lo[:, 1] < HEIGHT + margin)
            )
            A, B, massv, frac, ids = (
                A[keep],
                B[keep],
                massv[keep],
                frac[keep],
                ids[keep],
            )
            dig0, dig1, on_path = dig0[keep], dig1[keep], on_path[keep]
            if not len(A):
                break
            p = (A**2).sum((1, 2))
            det = np.abs(A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] * A[:, 1, 0])
            smax = np.sqrt(0.5 * (p + np.sqrt(np.maximum(p * p - 4 * det * det, 0))))
            smin = det / np.maximum(smax, 1e-12)
            size = smax * FERN_SIZE
            leaf = 1 - smoothstep(np.log2(np.maximum(size, 1e-9) / LEAF_PX))
            draw = frac * leaf
            sel = draw > 1e-4
            if sel.any():
                width = np.clip(smin[sel] * FERN_SIZE, 3.0, size[sel])
                n = np.clip(POINT_DENSITY * size[sel] * width, 24, SLICE_MAX)
                out.append(
                    dict(
                        a=A[sel],
                        b=B[sel],
                        weight=massv[sel] * draw[sel],
                        n=n.astype(np.int64),
                        start=64
                        + (ids[sel] * np.uint64(2654435761) % np.uint64(n_base)).astype(
                            np.int64
                        ),
                        dig0=dig0[sel],
                        dig1=dig1[sel],
                        depth=np.full(sel.sum(), depth),
                        gain=np.where(on_path[sel], 1.0, 1.0 - DIM * end),
                    )
                )
            split = frac * (1 - leaf) > 1e-4
            if not split.any():
                break
            k = int(split.sum())
            A, B = A[split], B[split]
            massv = (massv[split, None] * ODDS[None]).reshape(-1)
            frac = np.repeat(frac[split] * (1 - leaf[split]), 4)
            ids = (
                ids[split, None] * np.uint64(5) + np.arange(1, 5, dtype=np.uint64)
            ).reshape(-1)
            child = np.tile(np.arange(4), k)
            dig0 = np.where(depth == la, child, np.repeat(dig0[split], 4))
            dig1 = np.where(depth == la + 1, child, np.repeat(dig1[split], 4))
            if depth < DEPTH:
                on_path = np.repeat(on_path[split], 4) & (child == word[depth])
            else:
                on_path = np.repeat(on_path[split], 4)
            B = (np.einsum("nij,mj->nmi", A, MAPS_B) + B[:, None, :]).reshape(-1, 2)
            A = np.einsum("nij,mjk->nmik", A, MAPS_A).reshape(-1, 2, 2)
            depth += 1
        if not out:
            return None
        return {key: np.concatenate([o[key] for o in out]) for key in out[0]}

    # --- text, built once ---------------------------------------------------------
    digits = digit_masks(150)
    thin = np.zeros((digits[0].shape[0], 150 // 5), np.float32)

    def prefix(tex):
        p = latex_mask(tex, 150)
        rows = digits[0].shape[0]
        if p.shape[0] < rows:
            p = np.pad(p, ((rows - p.shape[0], 0), (0, 30)))
        else:
            p = cv2.resize(p, (int(p.shape[1] * rows / p.shape[0]), rows))
            p = np.pad(p, ((0, 0), (0, 30)))
        return p

    def number_mask(n, pre, height):
        parts = [pre]
        for i, d in enumerate(str(n)):
            if i and (len(str(n)) - i) % 3 == 0:
                parts.append(thin)
            parts.append(digits[int(d)])
        mask = np.hstack(parts)
        scale = height / mask.shape[0]
        return cv2.resize(
            mask, (int(mask.shape[1] * scale), height), interpolation=cv2.INTER_AREA
        )

    zoom_prefix = prefix(r"$\mathrm{zoom}\ \times$")
    points_prefix = prefix(r"$\mathrm{points}$")
    rule_tex = (
        r"$\to\ (0,\ 0.16y)$",
        r"$\to\ (0.85x + 0.04y,\ -0.04x + 0.85y + 1.6)$",
        r"$\to\ (0.2x - 0.26y,\ 0.23x + 0.22y + 1.6)$",
        r"$\to\ (-0.15x + 0.28y,\ 0.26x + 0.24y + 0.44)$",
    )
    rule_masks = [latex_mask(t, 42) for t in rule_tex]
    odds_masks = [latex_mask(rf"${round(100 * p)}\%$", 42) for p in ODDS]
    text_tints = [hex_rgb(c) for c in TEXT_TINTS]
    line1 = latex_mask(r"$\mathrm{every\ leaf\ is\ a\ copy\ of\ the\ whole\ fern}$", 56)
    eq = latex_mask(r"$F = f_1(F)\,\cup\,f_2(F)\,\cup\,f_3(F)\,\cup\,f_4(F)$", 58)
    eq_words = latex_mask(r"$\mathrm{three\ smaller\ ferns\ and\ a\ stem}$", 54)
    closing = latex_mask(
        rf"$\mathrm{{{DEPTH}\ leaves\ deep{{,}}\ still\ the\ same\ fern}}$", 56
    )
    white = (1.0, 1.0, 1.0)

    def text_layer(s, zoom, n_points, active):
        """RGBA (premultiplied) text for time s, on the CPU."""
        layer = np.zeros((HEIGHT, WIDTH, 4), np.float32)

        def put(mask, x, y, alpha, colour=white, anchor="centre"):
            if alpha > 0.002:
                blit_mask(layer, mask, int(x), int(y), (*colour, 1.0), alpha, anchor)

        rules = 1 - float(
            smoothstep((s - RULES_OUT[0]) / (RULES_OUT[1] - RULES_OUT[0]))
        )
        for i in range(4):
            lit = 1.0 if active == i else (0.62 if active >= 0 else 0.85)
            y = RULES_Y + i * RULES_STEP
            right = RULES_X + 92
            om = odds_masks[i]
            put(om, right - om.shape[1], y, rules * lit, text_tints[i], "left")
            put(rule_masks[i], RULES_X + 112, y, rules * lit, text_tints[i], "left")
        put(number_mask(n_points, points_prefix, 40), WIDTH / 2 - 40, COUNTER_Y, rules)
        hud = float(smoothstep((s - (ZOOM[0] + 0.1)) / 0.5))
        put(
            number_mask(int(round(zoom)), zoom_prefix, HUD_HEIGHT),
            WIDTH / 2 - 40,
            HUD_Y,
            hud,
        )

        def window(a, b, ramp=0.45):
            return float(smoothstep((s - a) / ramp)) * (
                1 - float(smoothstep((s - b) / ramp))
            )

        put(line1, WIDTH / 2 - 40, BOTTOM_Y, window(*TEXT1))
        w2 = window(*TEXT2)
        put(eq, WIDTH / 2 - 40, BOTTOM_Y - 10, w2)
        put(eq_words, WIDTH / 2 - 40, BOTTOM_Y + 74, w2)
        end = float(smoothstep((s - END_IN[0]) / (END_IN[1] - END_IN[0])))
        put(closing, WIDTH / 2 - 40, BOTTOM_Y, end)
        return layer

    # --- GPU state ------------------------------------------------------------------
    device = select_device()
    pts = torch.tensor(orbit, dtype=torch.float32, device=device)
    rule_of = torch.tensor(
        np.concatenate([[1], choices]), dtype=torch.long, device=device
    )  # rule_of[k] made point k (point 0 is the start)
    tints = torch.tensor(TINTS, dtype=torch.float32, device=device)
    k_core = gaussian_kernel(0.8, device)
    k_height = gaussian_kernel(2.6, device)
    k_bead = gaussian_kernel(3.2, device)
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    v = rows / (HEIGHT - 1)
    bg = BG_TOP * (1 - v[..., None]) + BG_BOTTOM * v[..., None]
    haze = np.exp(-(((cols - CX) / 560) ** 2) - ((rows - 830) / 820) ** 2)
    bg = bg + haze[..., None] * HAZE
    bg_t = torch.tensor(bg, dtype=torch.float32, device=device)
    light = torch.tensor(
        LIGHT / np.linalg.norm(LIGHT), dtype=torch.float32, device=device
    )
    half = LIGHT / np.linalg.norm(LIGHT) + np.array([0, 0, 1.0])
    half_t = torch.tensor(
        half / np.linalg.norm(half), dtype=torch.float32, device=device
    )
    text_rgb = torch.tensor(TEXT_RGB, dtype=torch.float32, device=device)
    fern_px = 0.22 * (FERN_SIZE * SCALE) ** 2  # rough area of the fern on screen, px

    def points_from(cam_a, cam_b, k, weight, colour_rgb):
        """Splat-ready (px, py, (N, 4)) for fern points k (a long tensor) under one camera."""
        p = pts[k]
        a = torch.tensor(cam_a, dtype=torch.float32, device=device)
        b = torch.tensor(cam_b, dtype=torch.float32, device=device)
        sx = a[0, 0] * p[:, 0] + a[0, 1] * p[:, 1] + b[0]
        sy = a[1, 0] * p[:, 0] + a[1, 1] * p[:, 1] + b[1]
        return sx, sy, torch.cat([colour_rgb * weight[:, None], weight[:, None]], 1)

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)
        zoom, phi, centre, level = view(s)
        cam_a, cam_b = camera(zoom, phi, centre)
        la = int(np.floor(level))
        mix = float(smoothstep((level - la - 0.25) / 0.5))
        end = float(smoothstep((s - END_IN[0]) / (END_IN[1] - END_IN[0])))
        hand = float(smoothstep((s - SWITCH[0]) / (SWITCH[1] - SWITCH[0])))

        # how many of the chaos game's points are down
        landed = int(np.searchsorted(edges, s, side="right"))  # points 0..landed-1
        landed = max(1, min(landed, JUMPS + 1))
        if s <= edges[-1]:
            n_points = landed - 1
        else:
            u = min((s - edges[-1]) / (BUILD_END - edges[-1]), 1.0)
            n_points = int(round(JUMPS * (N_POINTS / JUMPS) ** (u**0.85)))
        active = -1
        if 0 <= s < edges[-1]:
            j = min(int(np.searchsorted(edges, s, side="right")) - 1, JUMPS - 1)
            active = int(choices[j])

        with torch.no_grad():
            canvas = torch.zeros((HEIGHT, WIDTH, 4), device=device)
            if hand < 1 and n_points > 0:
                k = torch.arange(1, n_points + 1, device=device)
                boost = (N_POINTS / n_points) ** 0.62
                w = torch.full((n_points,), fern_px * boost / N_POINTS, device=device)
                w = w * (1 - hand)
                px, py, col = points_from(cam_a, cam_b, k, w, tints[rule_of[k]])
                splat(canvas, px, py, col)
            if hand > 0:
                c = copies(cam_a, cam_b, level, end)
                if c is not None:
                    n = torch.tensor(c["n"], device=device)
                    total = int(c["n"].sum())
                    leaf = torch.repeat_interleave(
                        torch.arange(len(n), device=device), n
                    )
                    first = torch.cumsum(n, 0) - n
                    within = torch.arange(total, device=device) - first[leaf]
                    k = torch.tensor(c["start"], device=device)[leaf] + within
                    p = pts[k]
                    a = torch.tensor(
                        c["a"].reshape(-1, 4), dtype=torch.float32, device=device
                    )[leaf]
                    b = torch.tensor(c["b"], dtype=torch.float32, device=device)[leaf]
                    px = a[:, 0] * p[:, 0] + a[:, 1] * p[:, 1] + b[:, 0]
                    py = a[:, 2] * p[:, 0] + a[:, 3] * p[:, 1] + b[:, 1]
                    depth = torch.tensor(c["depth"], device=device)[leaf]

                    def digit(known, lev):
                        known = torch.tensor(known, device=device)[leaf]
                        back = (lev - depth).clamp(0, 62)
                        return torch.where(known >= 0, known, rule_of[k - back])

                    col = tints[digit(c["dig0"], la)] * (1 - mix)
                    if mix > 0:
                        col = col + tints[digit(c["dig1"], la + 1)] * mix
                    norm = float(
                        np.exp(-np.interp(level, np.arange(DEPTH + 1), np.log(mass)))
                    )
                    wt = c["weight"] / c["n"] * fern_px * norm * hand
                    w = torch.tensor(wt, dtype=torch.float32, device=device)[leaf]
                    gain = torch.tensor(c["gain"], dtype=torch.float32, device=device)[
                        leaf
                    ]
                    col = col * gain[:, None]
                    splat(canvas, px, py, torch.cat([col * w[:, None], w[:, None]], 1))

            dense = blur(canvas, k_core)
            dens = dense[..., 3:4]
            tint = dense[..., :3] / (dens + 1e-6)
            cover = 1 - torch.exp(-DENSITY_GAIN * dens)
            h = blur(cover, k_height)[..., 0]
            gx = torch.zeros_like(h)
            gy = torch.zeros_like(h)
            gx[:, 1:-1] = 0.5 * (h[:, 2:] - h[:, :-2])
            gy[1:-1] = 0.5 * (h[2:] - h[:-2])
            nx, ny = -BUMP * gx, -BUMP * gy
            inv = torch.rsqrt(nx * nx + ny * ny + 1)
            nx, ny, nz = nx * inv, ny * inv, inv
            diffuse = (nx * light[0] + ny * light[1] + nz * light[2]).clamp_min(0)
            spec = (nx * half_t[0] + ny * half_t[1] + nz * half_t[2]).clamp_min(0) ** 60
            fresnel = (1 - nz) ** 1.5
            c1 = cover[..., 0]
            emission = (
                tint
                * ((0.10 + 0.32 * diffuse) * c1 + 2.4 * fresnel * c1.sqrt())[..., None]
            )
            emission = emission + (0.9 * spec * c1)[..., None]

            # the first jumps: glass beads and the jump in flight
            bead_alpha = 1 - float(smoothstep((s - edges[-1]) / 0.9))
            if bead_alpha > 0:
                beads = torch.zeros((HEIGHT, WIDTH, 3), device=device)
                land = min(landed, JUMPS + 1)
                idx = list(range(land))
                bp = orbit[idx] @ cam_a.T + cam_b
                bc = [
                    TINTS[1] * 0.4 + 0.6 if i == 0 else TINTS[choices[i - 1]]
                    for i in idx
                ]
                bw = [1.0] * len(idx)
                # the path so far: faint lines joining the landed points in order
                for i in range(1, land):
                    seg = np.linspace(0, 1, 40)[:, None]
                    line = (
                        orbit[i - 1] + (orbit[i] - orbit[i - 1]) * seg
                    ) @ cam_a.T + cam_b
                    bp = np.vstack([bp, line])
                    bc += [TINTS[choices[i - 1]] * 0.3] * 40
                    bw += [0.06] * 40
                if s < edges[-1]:
                    j = land - 1
                    u = (s - edges[j]) / (edges[j + 1] - edges[j])
                    e = float(smoothstep(min(u / 0.75, 1.0)))
                    p0, p1 = orbit[j], orbit[j + 1]
                    trail = np.linspace(0, e, 48)
                    seg = (
                        p0[None] + (p1 - p0)[None] * trail[:, None]
                    ) @ cam_a.T + cam_b
                    bp = np.vstack([bp, seg[-1:], seg])
                    bc += [TINTS[choices[j]] * 0.5 + 0.5] + [
                        TINTS[choices[j]] * 0.25
                    ] * 48
                    bw += [2.0] + [0.2] * 48
                bp_t = torch.tensor(bp, dtype=torch.float32, device=device)
                col = torch.tensor(
                    np.array(bc) * np.array(bw)[:, None],
                    dtype=torch.float32,
                    device=device,
                )
                splat(beads, bp_t[:, 0], bp_t[:, 1], col * 160.0)
                beads = blur(beads, k_bead)
                emission = emission + bead_alpha * (
                    beads + 1.5 * wide_blur(beads, 10.0, 2)
                )

            bloom = (
                0.42 * wide_blur(emission, 5.0, 2)
                + 0.30 * wide_blur(emission, 22.0, 4)
                + 0.26 * wide_blur(emission, 80.0, 8)
            )
            layer = torch.tensor(text_layer(s, zoom, n_points, active), device=device)
            alpha = layer[..., 3:4]
            shadow = (
                3.5 * wide_blur(alpha, 16.0, 4) + 2.4 * wide_blur(alpha, 52.0, 8)
            ).clamp(0, 1)
            image = (bg_t + emission + bloom) * (1 - SHADOW * shadow)
            image = image * (1 - alpha) + layer[..., :3] * text_rgb * (
                1 + 0.25 * wide_blur(alpha, 4.0, 2)
            )
            image = 1.0 - torch.exp(-EXPOSURE * image)
            fade = 1 - float(smoothstep((s - (DURATION - FADE_OUT)) / FADE_OUT))
            return 255.0 * image * fade

    landing = (
        orbit[1 : JUMPS + 1] @ camera(1.0, 0.0, CENTRE)[0].T
        + camera(1.0, 0.0, CENTRE)[1]
    )
    facts = dict(
        choices=choices[:JUMPS],
        edges=edges,
        word=word,
        view=view,
        landing_x=(landing[:, 0] - WIDTH / 2) / (WIDTH / 2),
    )
    return render, facts


def generate(settings: ImageProcessingSettings = None):
    """
    The Barnsley fern: the chaos game draws it, then a dive DEPTH leaves deep.

    The fern F is the attractor of four affine maps f_i(p) = A_i p + b_i (MAPS_A, MAPS_B,
    Barnsley 1988) with odds 1/85/7/7 %: F = f1(F) u f2(F) u f3(F) u f4(F).

    Chaos game (0 .. BUILD_END): one orbit p_{k+1} = f_{c_k}(p_k) from p_0 = (0, 0) (on F,
    the fixed point of f1), c_k drawn with ODDS from settings.rng (the first JUMPS
    redrawn until all four rules occur), computed once with numba (N_POINTS jumps). The
    first JUMPS jumps play one by one as glass beads (durations shrinking by JUMP_RATIO)
    with the rule lit in the on-screen list; then the first n(t) points appear, n
    growing exponentially to N_POINTS. Each point is tinted by the rule that made it.

    The dive (ZOOM): a word w of DEPTH leaf maps (f3/f4, even number of f4 so no mirror,
    every prefix copy at most MAX_COND squashed, the last END_COND; random from
    settings.rng). The camera is a similarity: zoom Z = (1/sqrt det A_w)^q, rotation
    phi_end q (phi_end the polar rotation of A_w) and centre T + (c0 - T)(1 - q)/Z with
    T = M_w(c0), q a trapezoidal-speed profile, so it lands on the copy M_w(F) framed
    exactly as F was. Points per frame: copies M_w(F) are refined while bigger than
    2 LEAF_PX on screen and drawn as a slice of the orbit (a natural-measure sample)
    mapped by the copy's affine map once under LEAF_PX, crossfaded in between and culled
    to the frame (NumPy, float64 composition; GPU transform in float32 at screen scale).
    Weights are the natural measure, renormalised by the mass of the copy that fills
    the frame. Colour: the rule at the address digit one below the copy that fills the
    frame (for orbit points the digits are the orbit's own choices), crossfaded between
    levels, so every landed copy shows the same four parts as the whole fern.

    Look: points splatted (common.gpu.splat) as tint * weight and weight, blurred; the
    coverage 1 - exp(-g density) is a height field whose normals give diffuse, a
    specular highlight and a Fresnel rim (dark glass), plus a three-scale bloom; text
    is LaTeX masks over a wide soft dark halo; tone map 1 - exp(-x).

    The posted video is `--seed 0` (frames and soundtrack) with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)
    render, facts = build(settings)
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
    track = soundtrack(facts, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(facts, rng):
    """
    Ambient, from the same maths, one-shot (circular=False, master(loop=False)).

    Bed: a soft pad and a choir ("u") hold CHORDS (Am, F, C, G, Am), the last on the
    landing (ZOOM[1]), ringing out. The chaos game: each of the first JUMPS jumps strikes
    a soft marimba note as its dot lands (edges), pitch by the rule picked (RULE_NOTES:
    stem low, body, left leaf, right leaf), panned by where the dot lands. The build to
    3 million points is a choir swell. The dive: a flute note each time the next copy
    fills the frame (level crosses k), walking the A minor scale from A5, one step down
    for a left leaf (f3), two up for a right leaf (f4), panned to that side; the last
    one lands on the home chord. settings.audio_rng humanises touch and seeds the reverb.
    """
    track = audio.silence(DURATION)
    hz = audio.midi_to_hz

    def put(sound, when, position=0.0):
        if sound.ndim == 1:
            sound = audio.pan(sound, position)
        audio.add(track, sound, max(when, 0.0), circular=False)

    # bed
    times = [c[0] for c in CHORDS] + [DURATION]
    for (start, notes), stop in zip(CHORDS, times[1:]):
        last = stop >= DURATION
        hold = (DURATION - start) if last else (stop - start) + 0.6
        for i, midi in enumerate(notes):
            f = float(hz(midi))
            put(
                audio.pad(
                    f, hold, 0.22 if i else 0.3, attack=1.2, release=2.0, brightness=0.3
                ),
                start - 0.3,
            )
            if i:
                put(
                    audio.choir(f, hold, 0.16, attack=1.4, release=2.2, vowel="u"),
                    start - 0.2,
                )

    # the jumps
    edges, choices = facts["edges"], facts["choices"]
    durations = np.diff(edges)
    land = edges[:-1] + 0.75 * durations
    xs = facts["landing_x"]
    for j, (when, rule) in enumerate(zip(land, choices)):
        vel = float(np.clip(0.5 - 0.012 * j + rng.normal(0, 0.03), 0.2, 0.7))
        note = audio.marimba(
            float(hz(RULE_NOTES[rule] + 12 * (rule == 0))), round(vel, 2)
        )
        put(note, when + float(rng.normal(0, 0.004)), float(np.clip(xs[j], -0.7, 0.7)))

    # the swell as the points pour in (edges[-1] .. BUILD_END)
    for midi in (57, 64, 69, 72):
        put(
            audio.choir(
                float(hz(midi)),
                BUILD_END - edges[-1] + 0.4,
                0.2,
                attack=1.6,
                release=1.4,
                vowel="a",
            ),
            edges[-1],
        )

    # the dive: one flute note per copy
    view, word = facts["view"], facts["word"]
    grid = np.arange(ZOOM[0], ZOOM[1] + 0.002, 0.002)
    level = np.array([view(s)[3] for s in grid])
    scale = (0, 2, 3, 5, 7, 8, 10)  # A natural minor, semitones above A
    degree = 14  # A5 = A3 + 2 octaves
    whens = [grid[np.argmax(level >= k - 0.02)] for k in range(1, DEPTH + 1)]
    for k, when in enumerate(whens):
        degree += -1 if word[k] == 2 else 2
        last = k == DEPTH - 1
        if last:
            degree = 7  # A4: home
        midi = 57 + 12 * (degree // 7) + scale[degree % 7]
        gap = (whens[k + 1] - when) if not last else 1.5
        length = float(np.clip(gap + 0.35, 0.6, 1.6))
        note = audio.flute(float(hz(midi)), 0.5 if not last else 0.6, round(length, 2))
        put(note, when, -0.3 if word[k] == 2 else 0.3)

    track = audio.highpass(track, 50.0, circular=False)
    track = audio.lowpass(track, 6500.0, circular=False)
    track = audio.delay(track, 0.42, feedback=0.25, wet=0.1, circular=False)
    track = audio.reverb(track, rng, rt60=4.5, wet=0.4, tone=3800.0, circular=False)
    logger.info(f"Soundtrack: {len(whens)} flute notes from {whens[0]:.2f} s")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
