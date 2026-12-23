"""
Fold a Strip of Paper, Get a Dragon

Fold a strip of paper in half ten times, open it, and set every crease to a right
angle: it draws the dragon curve, a fractal that never crosses itself.

Each fold adds a crease in the middle of every piece, turning the opposite way from its
neighbour. So the dragon is two half-size dragons joined at a right angle, and each of
those is two more. After opening the strip, the video dives a billion times deeper into
the fractal while the creases keep coming, 70 folds in all, and lands on a whole dragon
again. A real sheet folded 70 times would be a stack 12 light years tall.

Listen: a slow piano piece in A minor, a low left hand rocking under a sparse melody.
The harmony walks down as the zoom goes deeper and comes home when the dive lands.

Made with Python, NumPy, PyTorch & OpenCV. Sound synthesized in NumPy.
#dragoncurve #fractal #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
import torch
from loguru import logger

from common import audio
from common.gpu import blur, gaussian_kernel, select_device, splat, wide_blur
from common.image_processing import ImageProcessingSettings
from common.music import Scale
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
HOOK = "Fold paper in half 10 times, then open it"
HOOK_Y = 250
HOOK_COLOUR = "#fff1dc"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 4.29  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The folds --------------------------------------------------------------------
FOLDS = 10  # folds opened on screen; the dive adds one crease per sqrt(2) of zoom
DEPTH = 60  # levels of the dive: it ends on a sub-dragon 2^(DEPTH/2) times smaller
SWING_START, SWING_END = -0.04, 4.3  # s: the ten creases open, one after another
SWING_OVERLAP = 0.25  # fraction of a swing that overlaps the next
SWING_GROWTH = 1.6  # the last swing lasts this many times the first
CORNER = 0.22  # fraction of each segment cut off at both ends (rounded corners)
BOUND = 0.9  # the dragon on a segment lies within BOUND * length of its midpoint

# --- The dive ---------------------------------------------------------------------
ZOOM = (5.0, 13.8)  # s: log-zoom with eased start and landing
RAMP_IN, RAMP_OUT = 1.4, 2.2  # s of acceleration and of landing
EXTRA_TURN = -1  # whole turns the camera adds during the dive

# --- Layout (px) ------------------------------------------------------------------
SCALE = 660.0  # px per unit of the strip's end-to-end length (the dragon is 1.47 wide)
CX, CY = WIDTH / 2, 880.0  # screen point of the view centre
HUD_Y = 236  # zoom counter
HUD_HEIGHT = 46
FOLDS_Y = 300  # fold counter under it
BOTTOM_Y = 1340  # layers counter, then the name, then the equations
END_IN = (13.75, 14.3)  # the closing line and the highlight
FADE_OUT = 0.35  # s to black at the very end

# --- Look: embers -----------------------------------------------------------------
# Along each tile (a whole sub-dragon) the colour heats from a dull red tail to a
# white-hot head; intensity is linear light, so the tone map turns bright red into
# orange, gold and white like a heated wire.
HEAT_HUES = np.array(
    [[1.0, 0.10, 0.03], [1.0, 0.24, 0.05], [1.0, 0.45, 0.12], [1.0, 0.66, 0.30]]
)
HEAT_LOW, HEAT_HIGH = 0.6, 8.0  # intensity at the tail and at the head
LINE_GAIN = 1.3
DIVE_GAIN = 0.7  # the dive's dense maze is dimmed to this, over the first 1.5 s  # emission per px of curve
STACK_LIMIT = 9.0  # stacked layers saturate here (white-hot) instead of blowing out
EXPOSURE = 1.0
HIGHLIGHT, DIM = 1.0, 0.82  # the target sub-dragon at the end, and the rest
BG = np.array([0.012, 0.004, 0.003])  # near-black, a hint of warmth
EMBER_GLOW = np.array([0.05, 0.012, 0.004])  # a faint warm haze behind the dragon
TEXT = np.array([1.9, 1.62, 1.3])  # RGB, linear: tone-mapped to a warm white
GPU_WORKERS = 5
SHADOW = 0.93  # how dark the halo behind the text gets
SHUTTER, SHUTTER_SAMPLES = 0.5, 8  # motion blur: fraction of a frame, instants

# --- Sound ------------------------------------------------------------------------
BAR = 2.3  # s per 6/8 bar: bar 2 starts as the dragon is complete, bar 6 as the dive lands
ZOOM_LAND = 6 * BAR  # 13.8 s
# Left hand per bar: (root MIDI, third above the octave, optional seventh), A minor:
# Am | F | Dm | G | C | E7 | Am
LEFT_HAND = (
    (45, 3, None),
    (41, 4, None),
    (38, 3, None),
    (43, 4, None),
    (36, 4, None),
    (40, 4, 10),
    (45, 3, None),
)
# The melody: (time s, MIDI, velocity), sparse and mid-register.
MELODY = (
    (1.15, 72, 0.36),
    (1.92, 71, 0.3),
    (2.3, 69, 0.38),
    (3.45, 72, 0.34),
    (4.03, 76, 0.36),
    (4.6, 74, 0.44),
    (5.75, 72, 0.34),
    (6.33, 69, 0.32),
    (6.9, 71, 0.38),
    (8.05, 74, 0.36),
    (8.63, 72, 0.32),
    (9.2, 76, 0.44),
    (10.35, 74, 0.36),
    (10.93, 72, 0.33),
    (11.5, 71, 0.4),
    (12.65, 68, 0.36),
    (13.23, 71, 0.34),
    (13.8, 69, 0.42),
)


def swing_windows():
    """(start, end) in s of each of the FOLDS swings, slightly longer each time."""
    weights = SWING_GROWTH ** (np.arange(FOLDS) / (FOLDS - 1))
    total = SWING_END - SWING_START
    # windows overlap by SWING_OVERLAP of a swing: total = sum(d) - overlap * sum(d[:-1])
    scale = total / (weights.sum() - SWING_OVERLAP * weights[:-1].sum())
    d = weights * scale
    starts = SWING_START + np.concatenate(
        [[0], np.cumsum(d[:-1] * (1 - SWING_OVERLAP))]
    )
    return np.stack([starts, starts + d], 1)


def angles(s, windows):
    """Opening angle of each crease level at time s: 0 (folded flat) .. pi/2."""
    u = (s - windows[:, 0]) / (windows[:, 1] - windows[:, 0])
    return 0.5 * np.pi * smoothstep(u)


def unfold(thetas):
    """
    Vertices of the strip, folded FOLDS times, with crease level L opened by thetas[L].
    Opening level L swings the second half (the copy of everything before it, reversed)
    about the current end; with every angle pi/2 this is the order-FOLDS dragon.
    """
    p = np.array([0.0, 1.0], complex)
    for theta in thetas:
        end = p[-1]
        p = np.concatenate([p, end + np.exp(1j * theta) * (p[-2::-1] - end)])
    return p


LOG_END = np.log(1 - 1j)  # each opened crease multiplies the end-to-end vector by 1 - i


def unfold_keys():
    """Bounding-box centre of the completed order-L curve, in units where it runs 0 -> 1."""
    keys = []
    for level in range(FOLDS + 1):
        p = unfold([np.pi / 2] * level + [0.0] * (FOLDS - level))
        w = p * np.exp(-level * LOG_END)
        keys.append(
            complex(
                0.5 * (w.real.min() + w.real.max()), 0.5 * (w.imag.min() + w.imag.max())
            )
        )
    return np.array(keys)


def heat(u):
    """(N, 3) linear RGB along a tile, u in [0, 1): dull red tail -> white-hot head."""
    u = np.asarray(u, float)
    x = u * (len(HEAT_HUES) - 1)
    i = np.clip(x.astype(int), 0, len(HEAT_HUES) - 2)
    w = (x - i)[:, None]
    hue = HEAT_HUES[i] * (1 - w) + HEAT_HUES[i + 1] * w
    return hue * (HEAT_LOW * (HEAT_HIGH / HEAT_LOW) ** u**1.3)[:, None]


def dive_profile():
    """q(s): the fraction of the dive's log-zoom done at time s, from a trapezoidal
    speed (smoothstep ramps), tabulated on a fixed grid so it is the same at any FPS."""
    s = np.linspace(ZOOM[0], ZOOM[1], 40001)
    speed = smoothstep((s - ZOOM[0]) / RAMP_IN) * (
        1 - smoothstep((s - (ZOOM[1] - RAMP_OUT)) / RAMP_OUT)
    )
    q = np.concatenate([[0], np.cumsum(0.5 * (speed[1:] + speed[:-1]))])
    return s, q / q[-1]


def deep_address(rng):
    """Child choices (0 = first half, 1 = second) for DEPTH levels; the last is a first
    half, so the final sub-dragon runs the same way as the whole one."""
    bits = rng.integers(0, 2, DEPTH)
    bits[-1] = 0
    return bits


def segment_at(bits):
    """Endpoints (a, b) of the sub-segment at the address, in strip units (0 -> 1)."""
    a, b, sign = 0j, 1 + 0j, 1
    for bit in bits:
        apex = a + (b - a) * (1 + 1j * sign) / 2
        a, b = (a, apex) if bit == 0 else (apex, b)
        sign = 1 if bit == 0 else -1
    return a, b


def chamfer(a, b, colour, cut=CORNER):
    """
    The curve with its corners cut, so touching corners stay apart and the single path
    reads: each segment (a, b) (in order along the curve) shortened by `cut` of its
    length at both ends, plus a short diagonal joining consecutive segments that meet. Returns the
    pieces' endpoints and colours.
    """
    d = b - a
    starts, ends = a + cut * d, b - cut * d
    if len(a) < 2:
        return starts, ends, colour
    length = np.abs(d)
    meets = np.abs(b[:-1] - a[1:]) < 1e-3 * np.maximum(length[:-1], 1e-9)
    j = np.flatnonzero(meets)
    joint0, joint1 = ends[j], starts[j + 1]
    joint_colour = 0.5 * (colour[j] + colour[j + 1])
    return (
        np.concatenate([starts, joint0]),
        np.concatenate([ends, joint1]),
        np.concatenate([colour, joint_colour]),
    )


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


def generate(settings: ImageProcessingSettings = None):
    """
    The Heighway dragon, folded and unfolded as a strip of paper, then a 2^30 ~ 1.07e9
    times deep dive into it with the creases still forming, as a one-shot.

    Unfolding (SWING_START..SWING_END): a strip folded FOLDS times is the polyline of
    2^FOLDS unit segments, all stacked. Opening crease level L rigidly swings the second
    half (a reversed copy of everything before it) about the current end by theta_L in
    [0, pi/2] (`unfold`); levels open one after another (smoothstep each, overlapping).
    The view divides by (1 - i)^lambda, lambda = sum(theta) / (pi/2), so the end-to-end
    vector stays 0 -> 1 and the camera turns 45 degrees and shrinks sqrt(2) per crease;
    its centre follows the bounding-box centres of the completed curves (smoothstepped).
    Stacked layers add up, so the folded strip glows white-hot and cools as it opens.

    The dive (ZOOM): the same curve by subdivision, each segment (a, b) replaced by
    (a, m), (m, b) with m = a + (b - a)(1 + i s)/2, s = +1 for a first half (and the
    root), -1 for a second half (checked against the unfolding). That is the IFS
    f1(z) = (1 + i)z/2, f2(z) = 1 - (1 - i)z/2. The zoom Z = 2^(DEPTH q / 2) with q a
    trapezoidal-speed profile; the view centre is T + (c - T)(1 - q)/Z, so the target T
    slides to the middle; the camera turns to land square on the target, a first-half
    sub-segment DEPTH levels down (a random address, the only use of settings.rng), whose
    dragon then fills the frame exactly as the whole dragon did. Drawn level
    nu = FOLDS + 2 log2 Z: the curve is subdivided to floor(nu) in screen coordinates
    (float64; culled with the bound |p - mid| <= BOUND |b - a|), and the next crease is
    opened by frac(nu), so creases form continuously as the camera arrives. Colour: a
    heat gradient along each tile, a sub-dragon FOLDS levels above the drawn one (the
    whole dragon at the start, the target at the end), crossfaded between levels.

    Render: per frame, NumPy builds the segments at SHUTTER_SAMPLES instants spread over
    SHUTTER of a frame (motion blur: the dive moves ~30 px a frame, more than the maze's
    spacing, so unblurred it would strobe), the GPU samples them every 0.7 px (1.4 px per blurred instant) and
    splats them (common.gpu.splat), compresses stacked light at STACK_LIMIT, adds a core
    blur and a three-scale bloom and tone-maps with 1 - exp(-x). Text is LaTeX masks,
    emissive (it blooms too) over a feathered shadow. render_frames on GPU_WORKERS
    threads.

    Sound: `soundtrack`, a composed solo piano piece in 6/8 whose bar lines fall on the
    finished dragon and on the landing (BAR, ZOOM_LAND). The posted video is `--seed 0`
    (frames and soundtrack) with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    windows = swing_windows()
    keys = unfold_keys()
    centre_dragon = keys[-1]
    bits = deep_address(rng)
    a_t, b_t = segment_at(bits)
    target = a_t + (b_t - a_t) * centre_dragon
    zoom_end = 2.0 ** (DEPTH / 2)
    turn = -np.angle(b_t - a_t)
    turn = (turn + np.pi) % (2 * np.pi) - np.pi + 2 * np.pi * EXTRA_TURN
    grid_s, grid_q = dive_profile()
    logger.info(
        f"Dive: zoom x{zoom_end:,.0f}, target {target.real:.15f}{target.imag:+.15f}i, "
        f"camera turn {np.degrees(turn):.0f} deg, address {''.join(map(str, bits))}"
    )

    def view(s):
        """(zoom, centre, rotation) of the dive at time s."""
        q = float(np.interp(s, grid_s, grid_q))
        z = zoom_end**q
        return z, target + (centre_dragon - target) * (1 - q) / z, turn * q, q

    # Unfolding stage: vertex colours by position along the strip.
    n_seg = 2**FOLDS
    strip_colour = heat((np.arange(n_seg) + 0.5) / n_seg)

    half_w, top, bottom = CX, CY, HEIGHT - CY  # view box around (CX, CY), y up

    def unfold_segments(s):
        thetas = angles(s, windows)
        lam = thetas.sum() / (0.5 * np.pi)
        level = min(int(lam), FOLDS - 1)
        frac = float(smoothstep(lam - level))
        centre = keys[level] + (keys[level + 1] - keys[level]) * frac
        w = unfold(thetas) * np.exp(-lam * LOG_END)
        p = SCALE * (w - centre)
        return p[:-1], p[1:], strip_colour, np.ones(n_seg), lam

    def dive_segments(s, end):
        zoom, centre, phi, q = view(s)
        nu = FOLDS + 2 * np.log2(zoom)
        n = int(np.floor(nu + 1e-9))
        f = min(max(nu - n, 0.0), 1.0)
        m = SCALE * zoom * np.exp(1j * phi)
        a = np.array([m * (0 - centre)])
        b = np.array([m * (1 - centre)])
        first = np.array([True])  # first half or root: apex to the left
        index = np.array([0], np.int64)  # index along the curve, mod 2^(FOLDS + 1)
        on_path = np.array([True])  # inside the target's ancestor at this level
        mask = 2 ** (FOLDS + 1) - 1
        for level in range(n + 1):
            mid = 0.5 * (a + b)
            r = BOUND * np.abs(b - a) + 3
            keep = (
                (mid.real + r > -half_w)
                & (mid.real - r < half_w)
                & (mid.imag + r > -bottom)
                & (mid.imag - r < top)
            )
            a, b, first, index, on_path = (
                a[keep],
                b[keep],
                first[keep],
                index[keep],
                on_path[keep],
            )
            sign = np.where(first, 1.0, -1.0)
            crease = 1.0 if level < n else f
            apex = a + (b - a) * (1 + 1j * sign * crease) / 2
            # children interleaved, so the list stays in order along the curve
            a = np.stack([a, apex], 1).reshape(-1)
            b = np.stack([apex, b], 1).reshape(-1)
            k = len(first)
            first = np.tile([True, False], k)
            index = np.stack([2 * index, 2 * index + 1], 1).reshape(-1) & mask
            if level < DEPTH:
                on_path = np.stack(
                    [on_path & (bits[level] == 0), on_path & (bits[level] == 1)], 1
                ).reshape(-1)
            else:
                on_path = np.repeat(on_path, 2)
        # colour: the tile is FOLDS levels above level n (u_a), crossfading to FOLDS
        # levels above n + 1 (u_b) as the crease opens
        u_a = ((index & mask) + 0.5) / 2 ** (FOLDS + 1)
        u_b = ((index & (mask >> 1)) + 0.5) / 2**FOLDS
        colour = heat(u_a) * (1 - f) + heat(u_b) * f
        gain = np.ones(len(a))
        if end > 0:
            gain = np.where(on_path, 1 + HIGHLIGHT * end, 1 - DIM * end)
        # corner cut continuous across levels: CORNER of the level-n segment at f = 0,
        # CORNER of the drawn half at f = 1
        cut = 2 * CORNER * 2 ** (-f / 2) / np.sqrt(1 + f * f)
        return a, b, colour, gain, nu, zoom, cut

    # --- Text, built once ---------------------------------------------------------
    digits = digit_masks(150)
    thin = np.zeros((digits[0].shape[0], 150 // 5), np.float32)

    def number_mask(n, prefix, height):
        parts = [prefix]
        for i, d in enumerate(str(n)):
            if i and (len(str(n)) - i) % 3 == 0:
                parts.append(thin)
            parts.append(digits[int(d)])
        mask = np.hstack(parts)
        scale = height / mask.shape[0]
        size = (int(mask.shape[1] * scale), height)
        return cv2.resize(mask, size, interpolation=cv2.INTER_AREA)

    def prefix(tex):
        p = latex_mask(tex, 150)
        rows = digits[0].shape[0]
        if p.shape[0] < rows:
            p = np.pad(p, ((rows - p.shape[0], 0), (0, 30)))
        else:
            p = cv2.resize(p, (int(p.shape[1] * rows / p.shape[0]), rows))
            p = np.pad(p, ((0, 0), (0, 30)))
        return p

    zoom_prefix = prefix(r"$\mathrm{zoom}\ \times$")
    fold_prefix = prefix(r"$\mathrm{folds}$")
    layer_masks = {
        k: latex_mask(
            rf"$2^{{{k}}} = {2**k:,}\ \mathrm{{layer{'s' if k else ''}}}$".replace(
                ",", "{,}"
            ),
            50,
        )
        for k in range(FOLDS + 1)
    }
    name_mask = latex_mask(r"$\mathrm{the\ dragon\ curve}$", 70)
    equation = [
        latex_mask(r"$D = f_1(D)\ \cup\ f_2(D)$", 56),
        latex_mask(
            r"$f_1(z) = \frac{1+i}{2}\,z \qquad f_2(z) = 1 - \frac{1-i}{2}\,z$", 52
        ),
    ]
    closing = [
        latex_mask(
            rf"$\mathrm{{{FOLDS + DEPTH}\ folds\ deep{{,}}\ still\ a\ dragon}}$", 54
        ),
        latex_mask(r"$\mathrm{the\ same\ right\ angle{,}\ all\ the\ way\ down}$", 42),
    ]

    # --- GPU state ------------------------------------------------------------------
    device = select_device()
    core_kernel = gaussian_kernel(0.9, device)
    rows_, cols_ = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    haze = np.exp(-(((cols_ - CX) / 620) ** 2) - ((rows_ - CY) / 760) ** 2)
    background = BG[None, None, :] + haze[..., None] * EMBER_GLOW[None, None, :]
    background_t = torch.tensor(background, dtype=torch.float32, device=device)
    text_rgb = torch.tensor(TEXT, dtype=torch.float32, device=device)

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)
        end = float(smoothstep((s - END_IN[0]) / (END_IN[1] - END_IN[0])))
        unfolding = s < ZOOM[0]
        line_gain = 1 - (1 - DIVE_GAIN) * float(smoothstep((s - ZOOM[0]) / 1.5))
        if unfolding:
            lam = unfold_segments(s)[4]
            zoom, nu = 1.0, float(FOLDS)
        else:
            nu, zoom = dive_segments(s, end)[4:6]

        def pieces(t):
            """The corner-cut curve at time t: piece endpoints and colours."""
            if t < ZOOM[0]:
                a, b, colour, gain, _ = unfold_segments(t)
                cut = CORNER
            else:
                a, b, colour, gain, _, _, cut = dive_segments(t, end)
            return chamfer(a, b, colour * gain[:, None], cut)

        # motion blur: the curve at SHUTTER_SAMPLES instants across SHUTTER of a frame
        # (one instant while nothing moves)
        still = SWING_END + 0.05 < s < ZOOM[0] - 0.02 or s > ZOOM[1]
        count = 1 if still else SHUTTER_SAMPLES
        offsets = ((np.arange(count) + 0.5) / count - 0.5) * SHUTTER / FPS
        parts = [pieces(s + dt) for dt in offsets]
        p0 = np.concatenate([q[0] for q in parts])
        p1 = np.concatenate([q[1] for q in parts])
        col_np = np.concatenate([q[2] for q in parts]) / count

        # --- text layer (alpha), on the CPU; its shadow is blurred on the GPU ----------
        text = np.zeros((HEIGHT, WIDTH), np.float32)

        def put(mask, y, alpha):
            if alpha > 0.002:
                blit_mask(
                    text[..., None], mask, int(CX), int(y), (1.0,), alpha, "centre"
                )

        if s < 4.6:
            layers = FOLDS - min(int(lam + 0.5), FOLDS)
            alpha = float(smoothstep((s - 0.15) / 0.4)) * (
                1 - float(smoothstep((s - 3.95) / 0.3))
            )
            put(layer_masks[layers], BOTTOM_Y + 10, alpha)
        name_alpha = float(smoothstep((s - 4.3) / 0.45)) * (
            1 - float(smoothstep((s - 6.0) / 0.5))
        )
        put(name_mask, BOTTOM_Y - 10, name_alpha)
        eq_alpha = float(smoothstep((s - 6.2) / 0.6)) * (
            1 - float(smoothstep((s - (END_IN[0] - 0.45)) / 0.4))
        )
        put(equation[0], BOTTOM_Y - 20, eq_alpha)
        put(equation[1], BOTTOM_Y + 78, eq_alpha)
        put(closing[0], BOTTOM_Y - 20, end)
        put(closing[1], BOTTOM_Y + 62, end)
        hud = float(smoothstep((s - (ZOOM[0] - 0.2)) / 0.5))
        if hud > 0:
            put(number_mask(int(round(zoom)), zoom_prefix, HUD_HEIGHT), HUD_Y, hud)
            put(
                number_mask(int(np.floor(nu + 1e-9)), fold_prefix, 34), FOLDS_Y + 6, hud
            )

        with torch.no_grad():
            canvas = torch.zeros((HEIGHT, WIDTH, 3), device=device)
            lengths = np.abs(p1 - p0)
            if len(p0) and lengths.max() > 0:
                spacing = 0.7 if count == 1 else 1.4  # blurred instants overlap
                samples = max(1, int(np.ceil(lengths.max() / spacing)))
                ta = torch.tensor(
                    np.stack([p0.real, p0.imag], 1), dtype=torch.float64, device=device
                )
                tb = torch.tensor(
                    np.stack([p1.real, p1.imag], 1), dtype=torch.float64, device=device
                )
                w = (
                    torch.arange(samples, device=device, dtype=torch.float64) + 0.5
                ) / samples
                pts = ta[:, None, :] + (tb - ta)[:, None, :] * w[None, :, None]
                px = (CX + pts[..., 0]).float().reshape(-1)
                py = (CY - pts[..., 1]).float().reshape(-1)
                col = torch.tensor(
                    col_np * (LINE_GAIN * line_gain * lengths / samples)[:, None],
                    dtype=torch.float32,
                    device=device,
                )
                col = col[:, None, :].expand(-1, samples, -1).reshape(-1, 3)
                splat(canvas, px, py, col)
            light = blur(canvas, core_kernel)
            lum = light.max(-1, keepdim=True).values
            light = light * (STACK_LIMIT / (STACK_LIMIT + lum)) * (1 + lum / 60)
            text_t = torch.tensor(text, device=device)[..., None]
            # a soft, wide dark halo behind every line of text: the dive's maze fills
            # the frame, so the counters and equations need it to read on a phone
            shadow_t = (
                3.5 * wide_blur(text_t, 16.0, 4) + 2.4 * wide_blur(text_t, 52.0, 8)
            ).clamp(0, 1)
            bloom = (
                0.45 * wide_blur(light, 5.0, 2)
                + 0.35 * wide_blur(light, 22.0, 4)
                + 0.3 * wide_blur(light, 80.0, 8)
            )
            glyphs = text_t * text_rgb
            image = (background_t + light + bloom) * (
                1 - SHADOW * shadow_t
            ) + glyphs * (1 + 0.25 * wide_blur(text_t, 4.0, 2))
            image = 1.0 - torch.exp(-EXPOSURE * image)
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
    track = soundtrack(settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(rng):
    """
    A short composed piece for solo piano in A minor, slow 6/8 (a bar every BAR s), after
    Rachmaninoff's Etude-tableau Op. 39 No. 2: a low left hand rocking through each
    chord in broken triplets (root, fifth, octave, tenth, octave, fifth) under a sparse
    mid-register melody. The bar lines are the picture's: bar 3 starts as the dragon is
    complete, and the harmony walks down Am | F | Dm | G | C | E7 while the dive goes
    deeper, to land on A minor exactly as the zoom lands (ZOOM[1]), ringing over the
    rest. settings.audio_rng only humanises timing and touch and seeds the reverb.
    One-shot: circular=False everywhere, master(loop=False).
    """
    track = audio.silence(DURATION)

    def play(midi, when, velocity, position, length):
        when += float(rng.normal(0, 0.008))
        velocity = float(np.clip(velocity + rng.normal(0, 0.02), 0.05, 0.9))
        note = audio.piano(float(audio.midi_to_hz(midi)), round(velocity, 2), length)
        audio.add(track, audio.pan(note, position), max(when, 0.0), circular=False)

    eighth = BAR / 6
    for bar, (root, third, extra) in enumerate(LEFT_HAND):
        start = bar * BAR
        last = bar == len(LEFT_HAND) - 1
        figure = [root, root + 7, root + 12, root + 12 + third, root + 12, root + 7]
        if extra is not None:  # a seventh in place of the second octave
            figure[4] = root + extra
        steps = figure[:4] if last else figure
        for i, midi in enumerate(steps):
            if start + i * eighth >= DURATION - 0.2:
                break
            accent = 0.42 if i == 0 else (0.3 if i == 3 else 0.24)
            play(midi, start + i * eighth, accent, -0.25 + 0.08 * i, 3.2)
        if bar in (2, len(LEFT_HAND) - 1):  # a deep octave under the reveal and the end
            deep = root - 12 if root - 12 >= 33 else root  # nothing under A1 (55 Hz)
            play(deep, start, 0.4, 0.0, 5.0)
    for when, midi, velocity in MELODY:
        play(midi, when, velocity, 0.2, 5.0)
    for i, midi in enumerate((57, 60, 64)):
        play(midi, ZOOM_LAND + 0.06 * i, 0.3, 0.1 * i, 5.0)  # rolled home chord

    track = audio.highpass(track, 45.0, circular=False)
    track = audio.lowpass(track, 5200.0, circular=False)
    track = audio.delay(track, 1.5 * eighth, feedback=0.3, wet=0.12, circular=False)
    track = audio.reverb(track, rng, rt60=4.8, wet=0.42, tone=3400.0, circular=False)
    logger.info(f"Soundtrack: piano in A minor, bar {BAR:.2f} s")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
