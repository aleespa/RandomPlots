"""
Every Even Number Is Two Primes (Probably)

The Goldbach conjecture says every even number bigger than 2 is the sum of two prime
numbers: 28 = 5 + 23 = 11 + 17. Here each even number gets a rainbow: every arc joins
two primes that add up to it, so the number of arcs is the number of ways to split it.

Count the ways for every even number up to 100,000 and plot them, and the dots form
Goldbach's comet. It never touches the floor, so every even number checked has at least
one split, and it splits into strands: multiples of 3 have almost exactly twice as many
ways as their neighbours (gold over blue), because no prime pair can clash with 3 there.

Computers have checked every even number up to 4 × 10¹⁸. Nobody has proved it, and the
problem has been open since Goldbach wrote to Euler in 1742.

Listen: a soft choir holds the chords while a vibraphone climbs each time an even number
sets a new record for ways; at the colour change the gold strand sounds an octave above
the blue one, twice the frequency for twice the ways.

Made with Python, NumPy, PyTorch & OpenCV. Sound synthesized in NumPy.
#goldbachconjecture #primenumbers #numbertheory #mathart #randomplots
"""

import gc

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from scipy.interpolate import PchipInterpolator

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
    palette_lut,
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "Is every even number two primes added?"
HOOK_Y = 250
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 8.57  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The count ----------------------------------------------------------------------
N_END = 100_000  # the last even number counted
# (time s, N): how far the count has got; log N is interpolated monotonically (PCHIP),
# slow enough at first to read each sum, then accelerating to N_END at 8 s.
SWEEP = ((0.0, 10.0), (3.0, 64.0), (5.0, 3_000.0), (8.0, N_END), (DURATION, N_END))
ARC_GROW = 0.14  # s for a new number's arcs to rise from the baseline

# --- Timeline (s) -------------------------------------------------------------------
TITLE = (3.3, 7.5)  # "Goldbach's comet"
REVEAL = (7.7, 8.5)  # the comet takes its colours, multiples of 3 in gold
CLAIM = (8.2, 11.6)  # "multiples of 3 have twice as many ways"
SWEEP_LIGHT = (8.6, 11.0)  # a light runs along the comet
END_TEXT = 11.9  # "checked up to 4 x 10^18, still unproven"
FADE_OUT = 0.35  # s to black at the very end

# --- Layout (px) --------------------------------------------------------------------
X0, X1 = 90.0, 990.0  # the rainbow's number line
BASE_Y = 880.0  # its baseline; the widest arc reaches up to BASE_Y - 450
EQ_Y = 908  # the sum under it
WAYS_Y = 982  # "810 ways"
PLOT_X0, PLOT_X1 = 112.0, 978.0  # the comet's axes
PLOT_TOP, PLOT_BOTTOM = 1090.0, 1600.0
TEXT_Y = 262  # the band under Instagram's top bar, after the hook
HEAD = 0.94  # the newest dot sits at this fraction of the plot's width

# --- Look: glass on a night sky -----------------------------------------------------
BG = np.array([0.006, 0.008, 0.018])
HAZE = np.array([0.020, 0.024, 0.055])
ARC_COLOURS = ["#5fe8ff", "#6f8bff", "#c36bff", "#ff6fa8", "#ffc46a"]  # inner -> outer
ICE = np.array([0.62, 0.86, 1.0])  # the comet before the reveal
GOLD = np.array([1.0, 0.70, 0.24])  # multiples of 3
BLUE = np.array([0.24, 0.52, 1.0])  # the rest
TEXT = np.array([1.9, 1.75, 1.55])  # linear RGB: tone-mapped to a warm white
TEXT_GOLD = np.array([2.2, 1.45, 0.45])
TEXT_BLUE = np.array([0.55, 1.05, 2.3])
SHADOW = 0.93
EXPOSURE = 1.1
GPU_WORKERS = 3  # the GPU is shared; a few threads keep it busy enough

# --- Sound --------------------------------------------------------------------------
ROOT = 50  # D3; D lydian
CHORDS = ((0.0, 0), (3.0, 3), (5.0, 5), (7.9, 0), (11.9, 4))  # (start s, degree)


def sieve(n):
    """Boolean primality of 0..n."""
    is_prime = np.ones(n + 1, bool)
    is_prime[:2] = False
    for i in range(2, int(n**0.5) + 1):
        if is_prime[i]:
            is_prime[i * i :: i] = False
    return is_prime


def goldbach_counts(is_prime):
    """
    g(n) = number of ways to write n = p + q with primes p <= q, for every n <= N:
    the self-convolution of the prime indicator (ordered pairs, by FFT), halved after
    adding the p = q case.
    """
    n = len(is_prime) - 1
    f = np.fft.rfft(is_prime.astype(float), 2 * n + 2)
    ordered = np.rint(np.fft.irfft(f * f)[: n + 1]).astype(np.int64)
    k = np.arange(n + 1)
    square = is_prime[k // 2] & (k % 2 == 0)
    return (ordered + square) // 2


def sweep_curve():
    """N(s) on a fine grid of times s, and its inverse (when each n appears)."""
    times = np.array([p[0] for p in SWEEP])
    logs = np.log([p[1] for p in SWEEP])
    spline = PchipInterpolator(times, logs)
    grid = np.linspace(0, DURATION, 30001)
    return grid, np.exp(spline(grid))


def glyph_row(items, size):
    """
    LaTeX masks of `items` (TeX strings), all cut from one rendering so they share a
    baseline: they are typeset with wide gaps and cut apart where the gaps are.
    """
    row = latex_mask("$" + r"\qquad ".join(items) + "$", size)
    ink = row.max(0) > 0.02
    cols = np.flatnonzero(ink)
    gaps = np.flatnonzero(np.diff(cols) > 0.6 * size)
    starts = np.concatenate([[cols[0]], cols[gaps + 1]])
    ends = np.concatenate([cols[gaps], [cols[-1]]]) + 1
    assert len(starts) == len(items), (len(starts), len(items))
    return {item: row[:, a:b] for item, a, b in zip(items, starts, ends)}


def compose(text, glyphs, size):
    """A mask of `text` (digits, ',', '+', '=', ' ' and whole words in `glyphs`)."""
    height = next(iter(glyphs.values())).shape[0]
    gap = np.zeros((height, max(2, int(0.07 * size))), np.float32)
    space = np.zeros((height, int(0.32 * size)), np.float32)
    parts = []
    for token in text.split("|"):
        if token in glyphs:
            parts += [glyphs[token], gap]
            continue
        for ch in token:
            if ch == " ":
                parts.append(space)
            else:
                parts += [glyphs[ch], gap]
    return np.hstack(parts[:-1] if parts else [space])


def bead_kernels(r, device):
    """
    A glass bead of radius r px as two 2-D kernels: the coloured body (a bright rim and
    a faint core, so it reads as a lit sphere of glass) and a white specular glint up
    and to the left. Tiny beads (r < 1.6) are a plain Gaussian dot.
    """
    if r < 1.6:
        k = gaussian_kernel(0.75 + 0.2 * r, device)
        return 1.6 * k[:, None] * k[None, :] * 9.0, None
    rad = int(np.ceil(r + 2))
    t = torch.arange(-rad, rad + 1, device=device, dtype=torch.float32)
    y, x = torch.meshgrid(t, t, indexing="ij")
    d = torch.sqrt(x * x + y * y)
    edge = torch.clamp(r + 0.5 - d, 0, 1)  # anti-aliased disc
    rim = torch.exp(-(((d - 0.8 * r) / (0.17 * r + 0.6)) ** 2))
    body = edge * (0.22 + 0.9 * rim)
    gx, gy = x + 0.36 * r, y + 0.4 * r
    glint = edge * torch.exp(-(gx * gx + gy * gy) / (0.17 * r + 0.5) ** 2)
    return body, 1.3 * glint


def conv_beads(density, kernels):
    """Stamp the bead kernels at every splatted point of an (H, W, 3) density."""
    body, glint = kernels
    planes = density.permute(2, 0, 1)[None]
    pad = body.shape[0] // 2
    weight = body[None, None].expand(3, 1, -1, -1)
    out = F.conv2d(F.pad(planes, (pad,) * 4), weight, groups=3)
    if glint is not None:
        lum = planes.mean(1, keepdim=True)
        out = out + F.conv2d(F.pad(lum, (pad,) * 4), glint[None, None])
    return out[0].permute(1, 2, 0)


def generate(settings: ImageProcessingSettings = None):
    """
    Goldbach's comet, built one even number at a time: a one-shot.

    Maths: g(n), the number of unordered prime pairs p <= q with p + q = n, for every even
    n <= N_END = 100,000, from the self-convolution of the prime indicator (FFT; checked
    against brute force). g(100,000) = 810, smallest split 11 + 99,989; g > 0 throughout.
    Over 50,000 <= n <= 100,000 the mean of g on multiples of 3 is 1.999 times the mean on
    the rest (Hardy-Littlewood predict exactly (p - 1)/(p - 2) = 2 for p = 3, and 4/3 for
    p = 5, measured 1.333).

    Time: N(s) interpolates log N monotonically through SWEEP (10 at 0 s, 64 at 3 s, 3,000
    at 5 s, 100,000 at 8 s, then rests); the even numbers n <= N(s) are on screen and each
    appears at the s where N(s) = n (inverse of the tabulated curve). Frames are pure
    functions of s = 15 * frame / 899.

    Top, the rainbow of the current n (largest even n <= N): a number line 0..N(s) (a
    continuous zoom) with every prime as a glass bead, and for each split n = p + q a
    semicircle from p to q centred on n/2, rising from the baseline over ARC_GROW s; the
    previous n's arcs fade under it. Arcs are sampled every 0.7 px and splatted
    (common.gpu.splat), coloured by radius, with a specular streak at a drifting angle
    and, after 8 s, a brightness wave running outward. Under it, the sum n = p + q
    (smallest p) and the count g(n), composed per frame from LaTeX glyph masks.

    Bottom, the comet: every (n, g(n)) for n <= N(s) as a glass bead (splat, then a 2-D
    convolution with a bead kernel: rim, core and a white glint, radius from the dot
    spacing), in axes whose x range follows N(s) (the newest dot at HEAD of the width) and
    whose y range follows a smoothed, look-ahead running maximum of g. New dots flash. At
    REVEAL the beads turn gold (3 | n) or blue, lightened a little for 5 | n and 7 | n,
    which split the strands further; then a light sweeps along the comet and the dots
    twinkle with phases from settings.rng (the only use of the seed).

    Render: torch on the GPU, render_frames on GPU_WORKERS threads; linear light with a
    core blur and three-scale bloom, text as emissive LaTeX masks over a soft wide dark
    halo, tone-mapped 1 - exp(-x); the hook is drawn by render_frames. The posted video is
    `--seed 0` with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    # --- The maths, once ---------------------------------------------------------------
    is_prime = sieve(N_END)
    g = goldbach_counts(is_prime)
    primes = np.flatnonzero(is_prime)
    evens = np.arange(4, N_END + 1, 2)
    ways = g[evens]
    assert ways.min() > 0
    grid_s, grid_n = sweep_curve()
    appear = np.interp(evens, grid_n, grid_s)  # when each even number arrives
    appear[0] = 0.0
    logger.info(
        f"g({N_END:,}) = {g[N_END]}, max g = {ways.max()} at {evens[ways.argmax()]:,}"
    )

    # y range of the comet: a running maximum, looked ahead and smoothed in log N
    log_grid = np.linspace(np.log(4), np.log(N_END), 2000)
    running = np.maximum.accumulate(ways)
    ahead = np.interp(np.exp(log_grid + 0.25), evens, running)
    kernel = np.exp(-0.5 * (np.arange(-60, 61) / 25) ** 2)
    padded = np.pad(ahead, 60, mode="edge")
    y_range = np.maximum.accumulate(np.convolve(padded, kernel / kernel.sum(), "valid"))
    y_range = 1.12 * np.maximum(y_range, 2.5)

    def n_at(s):
        return float(np.interp(s, grid_s, grid_n))

    # comet colours after the reveal
    classes = np.where(evens % 3 == 0, 1.0, 0.0)
    lighten = 0.14 * ((evens % 5 == 0) + (evens % 7 == 0))
    revealed = classes[:, None] * GOLD + (1 - classes[:, None]) * BLUE
    revealed = revealed * (1 - lighten[:, None]) + lighten[:, None] * 1.25
    twinkle_phase = rng.uniform(0, 2 * np.pi, len(evens))

    # where the strand labels go: above the gold strand, under the blue one
    win = (evens > 0.33 * N_END) & (evens < 0.4 * N_END)
    gold_top = np.percentile(ways[win & (classes == 1)], 99)
    win_b = (evens > 0.66 * N_END) & (evens < 0.74 * N_END)
    blue_bottom = np.percentile(ways[win_b & (classes == 0)], 1)

    # --- Text, built once ----------------------------------------------------------------
    symbols = list("0123456789+=") + [",", r"\mathrm{ways}", r"\mathrm{way}"]
    eq_glyphs = glyph_row(symbols, 58)
    small_glyphs = glyph_row(symbols, 40)

    def sum_text(n):
        p = int(primes[np.argmax(is_prime[n - primes])])
        return f"{n:,} = {p:,} + {n - p:,}"

    def ways_text(n):
        word = r"\mathrm{way}" if g[n] == 1 else r"\mathrm{ways}"
        return f"{g[n]:,} |{word}"

    title = latex_mask(r"$\mathrm{Goldbach\text{'}s\ comet}$", 70)
    title_sub = latex_mask(
        r"$\mathrm{every\ even\ number{,}\ and\ its\ count\ of\ ways}$", 40
    )
    claim = [
        latex_mask(r"$\mathrm{multiples\ of\ 3\ have}$", 56),
        latex_mask(r"$\mathrm{twice\ as\ many\ ways}$", 56),
    ]
    tag_gold = latex_mask(r"$\mathrm{divisible\ by\ 3}$", 38)
    tag_blue = latex_mask(r"$\mathrm{not\ divisible\ by\ 3}$", 38)
    ending = [
        latex_mask(r"$\mathrm{checked\ up\ to\ 4 \times 10^{18}}$", 58),
        latex_mask(r"$\mathrm{still\ unproven\ since\ 1742}$", 44),
    ]
    axis_ways = latex_mask(r"$\mathrm{ways\ to\ write}\ n = p + q$", 34)
    axis_n = latex_mask(r"$n$", 38)

    # --- GPU state -------------------------------------------------------------------------
    device = select_device()

    def gpu(a, dtype=torch.float32):
        return torch.tensor(np.asarray(a), dtype=dtype, device=device)

    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    haze = 0.8 * np.exp(
        -(((cols - 540) / 520) ** 2) - ((rows - 700) / 330) ** 2
    ) + np.exp(-(((cols - 560) / 560) ** 2) - ((rows - 1320) / 360) ** 2)
    background = gpu(BG[None, None] + haze[..., None] * HAZE[None, None])
    core_kernel = gaussian_kernel(0.8, device)
    arc_lut = gpu(palette_lut(ARC_COLOURS, 256))
    evens_t = gpu(evens, torch.float64)
    ways_t = gpu(ways, torch.float64)
    appear_t = gpu(appear)
    revealed_t = gpu(revealed)
    ice_t = gpu(ICE)
    phase_t = gpu(twinkle_phase)
    plot_w, plot_h = PLOT_X1 - PLOT_X0, PLOT_BOTTOM - PLOT_TOP
    band = (int(PLOT_TOP) - 40, int(PLOT_BOTTOM) + 30)  # rows of the comet's canvas
    bead_band = (int(BASE_Y) - 40, int(BASE_Y) + 40)  # rows of the baseline beads
    axis_colour = gpu([0.10, 0.12, 0.2])

    def arcs(n, scale, grow, weight, s):
        """Samples (x, y, colour) of the semicircles of n's splits, risen by `grow`."""
        half = primes[primes <= n // 2]
        p = gpu(half[is_prime[n - half]], torch.float64)
        radius = (n / 2 - p) * scale
        r_max = (n / 2 - 2) * scale
        centre = X0 + n / 2 * scale
        if len(p) == 0:
            return None
        sweep = np.pi * grow
        count = torch.clamp((radius * sweep / 0.7).ceil().long() + 1, min=1)
        arc_id = torch.repeat_interleave(torch.arange(len(p), device=device), count)
        start = torch.cumsum(count, 0) - count
        local = torch.arange(len(arc_id), device=device) - start[arc_id]
        frac = (local.double() + 0.5) / count[arc_id].double()
        theta = sweep * frac
        rad = radius[arc_id]
        x = (centre - rad * torch.cos(theta)).float()
        y = (BASE_Y - rad * torch.sin(theta)).float()
        u = (radius / max(r_max, 1e-9)).clamp(0, 1).float()
        colour = arc_lut[(u * 255).long()]
        # glass: a specular streak at a drifting angle; after 8 s a wave runs outward
        light = 0.95 + 0.25 * np.sin(2 * np.pi * s / 7.0)
        spec = 1 + 2.2 * torch.exp(-(((theta - light) / 0.13) ** 2)).float()
        if s > 8.0:
            w = ((s - 8.0) / 1.7) % 1.0
            spec = spec * (1 + 0.9 * torch.exp(-(((u - w) / 0.05) ** 2)))[arc_id]
        dense = 1.0 / np.sqrt(max(1.0, len(p) / 3.0))
        length = (rad * sweep / count[arc_id]).float()
        gain = (weight * dense * 1.4 * length * spec)[:, None]
        tint = 0.75 * colour[arc_id] + 0.25
        # few arcs are drawn as thick glass tubes: copies at radial offsets, with
        # bright edges (rim light) around a dimmer core
        width = float(np.clip(7.0 / np.sqrt(len(p)), 0.0, 3.5))
        if width < 0.75:
            return x, y, tint * gain
        offsets = np.linspace(-width, width, 2 * int(np.ceil(width)) + 3)
        profile = 0.45 + 0.8 * (np.abs(offsets) / width) ** 2
        profile = profile / profile.sum() * (1 + 0.6 * width)
        xs, ys, cs = [], [], []
        for k, w in zip(offsets, profile):
            xs.append((centre - (rad + k) * torch.cos(theta)).float())
            ys.append((BASE_Y - (rad + k) * torch.sin(theta)).float())
            cs.append(tint * gain * float(w))
        return torch.cat(xs), torch.cat(ys), torch.cat(cs)

    def render(frame):
        s = DURATION * frame / (FRAME_COUNT - 1)
        big_n = max(n_at(s), 4.0)
        n = max(4, int(big_n) // 2 * 2)
        idx = (n - 4) // 2
        reveal = float(smoothstep((s - REVEAL[0]) / (REVEAL[1] - REVEAL[0])))
        text = np.zeros((HEIGHT, WIDTH), np.float32)
        text_colour = np.zeros((HEIGHT, WIDTH, 3), np.float32)

        def put(mask, x, y, alpha, colour=TEXT, anchor="centre"):
            if alpha > 0.002:
                blit_mask(text[..., None], mask, int(x), int(y), (1.0,), alpha, anchor)
                blit_mask(text_colour, mask, int(x), int(y), colour, alpha, anchor)

        with torch.no_grad():
            canvas = torch.zeros((HEIGHT, WIDTH, 3), device=device)
            # --- the rainbow ------------------------------------------------------------
            scale = (X1 - X0) / big_n
            age = s - appear[idx]
            first = n == int(SWEEP[0][1])  # frame 0 opens on a finished rainbow
            grow = float(smoothstep(age / ARC_GROW)) if s < 7.9 and not first else 1.0
            parts = []
            current = arcs(n, scale, max(grow, 1e-3), 1.0, s)
            if current is not None:
                parts.append(current)
            if grow < 1 and n > 4:
                previous = arcs(n - 2, scale, 1.0, 0.6 * (1 - grow), s)
                if previous is not None:
                    parts.append(previous)
            if parts:
                px = torch.cat([q[0] for q in parts])
                py = torch.cat([q[1] for q in parts])
                pc = torch.cat([q[2] for q in parts])
                splat(canvas, px, py, pc)
            # the split p = q (a point) and the primes on the line, as beads
            spacing = scale  # px per unit
            r_line = float(np.clip(0.42 * spacing, 0.8, 11.0))
            line_np = primes[primes <= n]
            used = gpu(is_prime[n - line_np], torch.bool)
            bx = (X0 + gpu(line_np, torch.float64) * scale).float()
            by = torch.full_like(bx, BASE_Y)
            lum = torch.where(used, 1.0, 0.22) * float(
                np.clip(spacing / 0.9, 0.18, 1.0)
            )
            colour = torch.where(
                used[:, None], gpu([1.0, 0.93, 0.8]), gpu([0.45, 0.55, 0.9])
            )
            dots = torch.zeros((bead_band[1] - bead_band[0], WIDTH, 3), device=device)
            splat(dots, bx, by - bead_band[0], colour * lum[:, None])
            canvas[bead_band[0] : bead_band[1]] += conv_beads(
                dots, bead_kernels(r_line, device)
            )
            # the faint number line
            canvas[int(BASE_Y), int(X0) : int(X0 + n * scale)] += 0.06

            # --- the comet ----------------------------------------------------------------
            x_range = (big_n**4 + 22.0**4) ** 0.25 / HEAD
            y_rng = float(np.interp(np.log(big_n), log_grid, y_range))
            shown = idx + 1
            ex = evens_t[:shown]
            px = (PLOT_X0 + ex / x_range * plot_w).float()
            py = (PLOT_BOTTOM - ways_t[:shown] / y_rng * plot_h).float()
            dot_spacing = 2 * plot_w / x_range
            r_dot = float(np.clip(0.34 * dot_spacing, 0.7, 10.0))
            age_t = s - appear_t[:shown]
            flash = 1 + 2.5 * torch.exp(-age_t.clamp(min=0) / 0.18)
            gain = float(np.clip(dot_spacing / 1.6, 0.16, 1.0)) * flash
            if s > SWEEP_LIGHT[0]:
                u = (s - SWEEP_LIGHT[0]) / (SWEEP_LIGHT[1] - SWEEP_LIGHT[0])
                xn = (ex / N_END).float()
                gain = gain * (
                    1 + 1.6 * torch.exp(-(((xn - (1.2 * u - 0.1)) / 0.05) ** 2))
                )
                tw = float(smoothstep((s - SWEEP_LIGHT[0]) / 1.0))
                gain = gain * (
                    1 + 0.35 * tw * torch.sin(2 * np.pi * 0.7 * s + phase_t[:shown])
                )
            col = ice_t * (1 - reveal) + revealed_t[:shown] * reveal
            density = torch.zeros((band[1] - band[0], WIDTH, 3), device=device)
            splat(density, px, py - band[0], col * gain[:, None])
            comet = conv_beads(density, bead_kernels(r_dot, device))
            canvas[band[0] : band[1]] += comet
            # axes: hairlines
            canvas[int(PLOT_BOTTOM) + 12, int(PLOT_X0) : int(PLOT_X1)] += axis_colour
            canvas[
                int(PLOT_TOP) : int(PLOT_BOTTOM) + 12, int(PLOT_X0) - 12
            ] += axis_colour

            # --- text ---------------------------------------------------------------------
            eq_alpha = 1.0
            line = compose(sum_text(n), eq_glyphs, 58)
            put(line, WIDTH / 2, EQ_Y, eq_alpha)
            count_line = compose(ways_text(n), small_glyphs, 40)
            put(count_line, WIDTH / 2, WAYS_Y, 0.85 * eq_alpha, TEXT_GOLD * 0.8)
            put(axis_ways, PLOT_X0 - 6, PLOT_TOP - 52, 0.8, TEXT * 0.75, "left")
            put(axis_n, PLOT_X1 - 4, PLOT_BOTTOM + 20, 0.8, TEXT * 0.75)

            a_title = float(smoothstep((s - TITLE[0]) / 0.45)) * (
                1 - float(smoothstep((s - TITLE[1]) / 0.4))
            )
            put(title, WIDTH / 2, TEXT_Y, a_title)
            put(title_sub, WIDTH / 2, TEXT_Y + 98, a_title * 0.9)
            a_claim = float(smoothstep((s - CLAIM[0]) / 0.5)) * (
                1 - float(smoothstep((s - CLAIM[1]) / 0.4))
            )
            put(claim[0], WIDTH / 2, TEXT_Y, a_claim, TEXT_GOLD)
            put(claim[1], WIDTH / 2, TEXT_Y + 78, a_claim)
            a_tag = reveal * (1 - float(smoothstep((s - (DURATION - 1.2)) / 0.5)))
            gx = PLOT_X0 + 0.36 * N_END / x_range * plot_w
            gy = PLOT_BOTTOM - gold_top / y_rng * plot_h - 58
            put(tag_gold, gx, gy, a_tag, TEXT_GOLD)
            bx_ = PLOT_X0 + 0.70 * N_END / x_range * plot_w
            by_ = PLOT_BOTTOM - blue_bottom / y_rng * plot_h + 22
            put(tag_blue, bx_, by_, a_tag, TEXT_BLUE)
            a_end = float(smoothstep((s - END_TEXT) / 0.5))
            put(ending[0], WIDTH / 2, TEXT_Y, a_end)
            put(ending[1], WIDTH / 2, TEXT_Y + 84, a_end * 0.9)

            # --- light ----------------------------------------------------------------------
            light = blur(canvas, core_kernel)
            peak = light.max(-1, keepdim=True).values
            light = light * (6.0 / (6.0 + peak)) * (1 + peak / 40)
            bloom = (
                0.4 * wide_blur(light, 4.0, 2)
                + 0.35 * wide_blur(light, 18.0, 4)
                + 0.3 * wide_blur(light, 70.0, 8)
            )
            text_t = torch.tensor(text, device=device)[..., None]
            glyphs = torch.tensor(text_colour, device=device)
            shadow = (
                3.5 * wide_blur(text_t, 14.0, 4) + 2.2 * wide_blur(text_t, 46.0, 8)
            ).clamp(0, 1)
            image = (background + light + bloom) * (1 - SHADOW * shadow)
            image = image + glyphs * (1 + 0.25 * wide_blur(text_t, 4.0, 2))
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
    track = soundtrack(evens, ways, appear, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(evens, ways, appear, rng):
    """
    Ambient: a choir ("u") and a low pad hold D lydian chords that change with the
    picture (CHORDS: the count speeding up, the comet named, the reveal, the closing
    line). The lead is a vibraphone, struck from the same counts: in the first 3 s once
    per even number, pitched by its number of ways g(n) (so the melody climbs as the
    ways grow); after that only when an even number sets a new record for g, pitched by
    log g, thinned to at most one note per 0.22 s. At the reveal the two strands sound
    together, the gold one an octave (twice the frequency) above the blue, and the pair
    repeats softly while the light sweeps the comet. settings.audio_rng only humanises
    timing and touch and seeds the reverb. One-shot: circular=False, master(loop=False).
    """
    scale = Scale(ROOT, "lydian")
    track = audio.silence(DURATION)
    kw = dict(circular=False)

    def strike(degree, when, velocity, position, octave=1):
        hz = scale.hz(int(degree), octave)
        when = max(0.0, when + float(rng.normal(0, 0.006)))
        v = float(np.clip(velocity + rng.normal(0, 0.02), 0.05, 0.9))
        note = audio.vibraphone(hz, round(v, 2), 4.0, tremolo=4.0)
        audio.add(track, audio.pan(note, position), when, **kw)

    # bed: choir + pad on the chords
    ends = [c[0] for c in CHORDS[1:]] + [DURATION]
    for (start, degree), end in zip(CHORDS, ends):
        hold = end - start + 0.6
        for i, midi in enumerate(scale.chord(degree, 3)):
            hz = float(audio.midi_to_hz(midi))
            voice = audio.choir(
                hz, hold, 0.2, attack=0.5 if start else 0.05, release=2.0, vowel="u"
            )
            audio.add(track, voice, max(start - 0.3, 0.0), **kw)
        low = float(audio.midi_to_hz(scale.note(degree, -1)))
        audio.add(
            track,
            audio.pad(
                low,
                hold,
                0.28,
                attack=0.4 if start else 0.05,
                release=2.0,
                brightness=0.3,
            ),
            max(start - 0.3, 0.0),
            **kw,
        )

    # lead: one note per even number while they are slow enough to hear
    last = -1.0
    record = 0
    for n, w, t in zip(evens, ways, appear):
        if t > 7.9:
            break
        if t < 3.0:
            if t - last < 0.2:
                continue
            strike(w + 1, t, 0.34, -0.5 + 0.12 * (n % 9), 1)
            last = t
        elif w > record and t - last >= 0.22:
            degree = int(round(2.2 * np.log2(w)))
            strike(degree, t, 0.3 + 0.03 * np.log2(w), 0.6 * np.sin(n), 0)
            last = t
        record = max(record, w)

    # the reveal: blue and gold, an octave apart, then echoed while the light sweeps
    for i, when in enumerate((REVEAL[0] + 0.1, 9.0, 9.9, 10.8)):
        v = 0.5 if i == 0 else 0.3 - 0.04 * i
        strike(0, when, v, -0.35, 0)
        strike(0, when + 0.12, v, 0.35, 1)
    # the closing line: the home triad, rolled
    for i, degree in enumerate((0, 2, 4, 7)):
        strike(degree, END_TEXT + 0.08 * i, 0.36, -0.3 + 0.2 * i, 0)

    track = audio.lowpass(track, 6000.0, **kw)
    track = audio.reverb(track, rng, rt60=4.2, wet=0.4, tone=4200.0, **kw)
    logger.info("Soundtrack: choir and pad in D lydian, vibraphone lead")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
