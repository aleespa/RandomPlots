"""
Five Cells, 1,103 Generations of Chaos

Five cells in Conway's Game of Life, the R-pentomino. The rule: a dead cell with exactly
three live neighbours is born, a live cell with two or three survives, all others die.

From five cells it explodes, spits out gliders and churns for 1,103 generations before
it settles: 116 cells, 86 in small still shapes and blinkers, 30 in six gliders that fly
away forever. When Life appeared in 1970, nobody knew whether this tiny shape would ever
stop. Hot colours are cells that just changed; cool blue glass has gone still.

Listen: a soft pad breathes with the population, a glass bell rings as each escaping
glider breaks free, and the chord comes home at generation 1,103.

Made with Python, NumPy & PyTorch. Sound synthesized in NumPy.
#rpentomino #gameoflife #cellularautomata #mathart #randomplots
"""

import gc

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from scipy import ndimage
from scipy.signal import find_peaks

from common import audio
from common.gpu import select_device, wide_blur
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
HOOK = "5 cells, 1,103 generations"
HOOK_Y = 250
HOOK_COLOUR = "#fff1dc"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 8.57  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)
GPU_WORKERS = 4

# --- The automaton --------------------------------------------------------------------
R_PENTOMINO = ((-1, 0), (-1, 1), (0, -1), (0, 0), (1, 0))  # (row, col)
GRID = 820  # simulated square, cells: the gliders never reach its edge
GENS = 1300  # generations simulated (the video shows ~1,240)
STABLE_GEN, STABLE_POP, GLIDERS = 1103, 116, 6  # checked against the simulation
CORE = (7.0, 13.0)  # centre of the final debris (screen x, y in cells)

# --- Time -------------------------------------------------------------------------------
T_STOP = 11.0  # s: generation 1,103 lands here
POST_RATE = 40.0  # generations per second after it, while the camera pulls back
PULL = (11.5, 14.0)  # s: the pull-back to show the six gliders
RINGS = 12.3  # s: rings start to circle the gliders, one after another
RING_GAP = 0.16  # s between rings
FADE_OUT = 0.4  # s to black at the very end

# --- Layout (px) ------------------------------------------------------------------------
SUBJECT_X, SUBJECT_Y = WIDTH / 2, 1040.0  # screen point of the camera centre
AVAIL_W, AVAIL_H = 1000.0, 960.0  # the debris is framed into this box
S_START, S_END = 100.0, 1.5  # px per cell at frame 0 and after the pull-back
GEN_Y, CELLS_Y = 345, 440  # counters (top of the text)
LINE1_Y, LINE2_Y = 250, 345  # the closing lines
RING_RADIUS = 22.0

# --- Look: glass beads --------------------------------------------------------------------
# Colour by stability: the fraction of the last STABLE_WINDOW generations a cell was
# alive. 0 = it just flickered on (white-hot), 1 = still life (cool sapphire glass).
STABILITY_PALETTE = ["#fff4e2", "#ffb36b", "#ff5c8a", "#b45cff", "#5a7cff", "#4fb8ff"]
STABLE_WINDOW = 12
BG = np.array([0.006, 0.006, 0.016])  # linear RGB
HAZE = np.array([0.020, 0.012, 0.050])
TEXT = np.array([1.9, 1.7, 1.45])  # linear RGB, tone-mapped to a warm white
SHADOW = 0.92
EXPOSURE = 1.15


def simulate():
    """Every generation of the R-pentomino as (x, y) cell lists, transposed so the
    long axis of its final debris stands upright."""
    grid = np.zeros((GRID, GRID), np.uint8)
    c = GRID // 2
    for dr, dc in R_PENTOMINO:
        grid[c + dr, c + dc] = 1
    kernel = np.ones((3, 3), np.float32)
    kernel[1, 1] = 0
    cells, pops = [], []
    for _ in range(GENS + 1):
        rows, cols = np.nonzero(grid)
        cells.append(np.stack([rows - c, cols - c], 1).astype(np.int32))  # x=row, y=col
        pops.append(len(rows))
        n = cv2.filter2D(grid.astype(np.float32), -1, kernel, borderType=0)
        grid = ((n == 3) | ((grid == 1) & (n == 2))).astype(np.uint8)
        if grid[:2].any() or grid[-2:].any() or grid[:, :2].any() or grid[:, -2:].any():
            raise RuntimeError("the pattern reached the edge of the grid")
    pops = np.array(pops)
    assert pops[STABLE_GEN] == STABLE_POP and pops[STABLE_GEN - 1] != STABLE_POP
    assert (pops[STABLE_GEN:] == STABLE_POP).all()
    return cells, pops


def find_gliders(cells):
    """The six escaping gliders: centre at STABLE_GEN and diagonal velocity per gen."""

    def components(xy):
        lo = xy.min(0) - 2
        img = np.zeros(tuple(xy.max(0) - lo + 3), bool)
        img[tuple((xy - lo).T)] = True
        labels, n = ndimage.label(ndimage.binary_dilation(img, np.ones((3, 3))))
        out = []
        for i in range(1, n + 1):
            pts = np.argwhere((labels == i) & img) + lo
            out.append(pts)
        return out

    def far(xy):
        return [
            p
            for p in components(xy)
            if len(p) == 5 and np.abs(p.mean(0) - CORE).max() > 60
        ]

    now = far(cells[STABLE_GEN])
    later = far(cells[STABLE_GEN + 8])  # two glider periods: moved 2 cells diagonally
    assert len(now) == GLIDERS, len(now)
    gliders = []
    for p in now:
        centre = p.mean(0)
        nxt = min(later, key=lambda q: np.abs(q.mean(0) - centre).sum())
        velocity = (nxt.mean(0) - centre) / 8.0
        assert np.allclose(np.abs(velocity), 0.25), velocity
        gliders.append((centre, velocity))
    return gliders


def timeline():
    """Generation as a function of time on a fine grid: a slow start (cells visibly
    change from frame 0), ~140 gen/s through the chaos, a landing on STABLE_GEN at
    T_STOP, then POST_RATE while the camera pulls back."""
    tau = np.linspace(0.0, DURATION, int(DURATION * 1200) + 1)
    shape = (0.09 + 0.91 * smoothstep(np.clip(tau / 3.6, 0, 1))) * (
        1 - 0.88 * smoothstep(np.clip((tau - 9.4) / 1.6, 0, 1))
    )
    area = np.concatenate(
        [[0], np.cumsum(0.5 * (shape[1:] + shape[:-1]) * np.diff(tau))]
    )
    k = STABLE_GEN / np.interp(T_STOP, tau, area)
    gen = k * area
    end_rate = k * np.interp(T_STOP, tau, shape)
    after = tau > T_STOP
    ramp = smoothstep(np.clip((tau - T_STOP - 0.4) / 1.2, 0, 1))
    rate = end_rate + (POST_RATE - end_rate) * ramp
    post = np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(tau))])
    post -= np.interp(T_STOP, tau, post)
    gen[after] = STABLE_GEN + post[after]
    return tau, gen, k


def camera(tau, gen, cells):
    """Scale (px per cell) and centre (cells) on the fine time grid: frame the
    busy middle of the pattern while it churns, the whole debris from ~9 s, then
    pull back."""
    boxes, live = [], []
    lo = np.array([np.inf, np.inf])
    hi = -lo
    for xy in cells:
        near = xy[
            (np.abs(xy[:, 0] - CORE[0]) <= 45) & (np.abs(xy[:, 1] - CORE[1]) <= 75)
        ]
        if len(near):
            lo = np.minimum(lo, near.min(0))
            hi = np.maximum(hi, near.max(0))
            live.append(np.quantile(near, [0.15, 0.85], axis=0))
        else:
            live.append(live[-1])
        boxes.append((lo.copy(), hi.copy()))
    idx = np.minimum(gen.astype(int), len(cells) - 1)

    def fit(lo, hi, margin):
        size = hi - lo + 1 + margin
        scale = np.minimum(AVAIL_W / size[:, 0], AVAIL_H / size[:, 1])
        return np.log(np.minimum(scale, S_START)), 0.5 * (lo + hi)

    # while it churns: the busy middle of the pattern (outlying ash may leave the
    # frame); from ~9 s: the whole debris, so the settled state is seen entire
    log_live, centre_live = fit(
        np.array([live[i][0] for i in idx]), np.array([live[i][1] for i in idx]), 18
    )
    log_all, centre_all = fit(
        np.array([boxes[i][0] for i in idx]), np.array([boxes[i][1] for i in idx]), 4
    )
    dt = tau[1] - tau[0]
    sigma = 0.35 / dt
    log_live = ndimage.gaussian_filter1d(log_live, 0.6 / dt, mode="nearest")
    centre_live = ndimage.gaussian_filter1d(
        centre_live, 0.6 / dt, axis=0, mode="nearest"
    )
    w = smoothstep(np.clip((tau - 8.8) / 1.8, 0, 1))
    log_s = (1 - w) * np.maximum(log_live, log_all) + w * log_all
    centre = (1 - w[:, None]) * centre_live + w[:, None] * centre_all
    log_s = ndimage.gaussian_filter1d(log_s, sigma, mode="nearest")
    # the smoothing must not shift frame 0 off the pentomino
    start = smoothstep(np.clip(tau / 0.8, 0, 1))[:, None]
    centre = (1 - start) * np.array([0.0, 0.0]) + start * centre
    log_s = np.where(
        tau < 0.8, (1 - start[:, 0]) * np.log(S_START) + start[:, 0] * log_s, log_s
    )
    b = smoothstep(np.clip((tau - PULL[0]) / (PULL[1] - PULL[0]), 0, 1))
    log_s = (1 - b) * log_s + b * np.log(S_END)
    end_centre = 0.5 * (cells[-1].min(0) + cells[-1].max(0))
    centre = (1 - b[:, None]) * centre + b[:, None] * end_centre
    return np.exp(log_s), centre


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


class Counter:
    """A label followed by a live number, typeset once: the label is rendered with a
    trailing 0 whose ink gives the baseline, then cut off and replaced by digits."""

    def __init__(self, word, size):
        mask = latex_mask(rf"$\mathrm{{{word}}}\ \ 0$", size)
        ink = mask.max(0) > 0.02
        edges = np.flatnonzero(np.diff(ink.astype(int)))
        zero_start = edges[-2] + 1  # the last run of ink columns is the 0
        zero_rows = np.flatnonzero(mask[:, zero_start:].max(1) > 0.02)
        self.baseline = zero_rows[-1]
        self.label = mask[:, :zero_start]
        self.digits = digit_masks(size)
        self.digit_base = self.digits[0].shape[0] - 3
        if self.baseline < self.digit_base:  # digits reach higher than the label
            pad = self.digit_base - self.baseline
            self.label = np.pad(self.label, ((pad, 0), (0, 0)))
            self.baseline += pad
        self.thin = np.zeros((1, int(0.18 * size)), np.float32)

    def mask(self, n):
        parts = []
        text = str(n)
        for i, d in enumerate(text):
            if i and (len(text) - i) % 3 == 0:
                parts.append(np.zeros((self.digits[0].shape[0], self.thin.shape[1])))
            parts.append(self.digits[int(d)])
        number = np.hstack(parts).astype(np.float32)
        top = self.baseline - self.digit_base
        height = max(self.label.shape[0], top + number.shape[0])
        out = np.zeros((height, self.label.shape[1] + number.shape[1]), np.float32)
        out[: self.label.shape[0], : self.label.shape[1]] = self.label
        out[top : top + number.shape[0], self.label.shape[1] :] = np.maximum(
            out[top : top + number.shape[0], self.label.shape[1] :], number
        )
        return out


def generate(settings: ImageProcessingSettings = None):
    """
    The R-pentomino in Conway's Game of Life (B3/S23), a one-shot. Seed: the picture
    is deterministic (no random draws); the soundtrack's root note comes from
    settings.audio_rng. Final render: `--seed 0`.

    Simulation: the pattern runs once on an 820x820 grid (cv2.filter2D neighbour
    counts) for 1,300 generations; each generation is kept as a list of live cells.
    The script asserts the known facts it puts on screen: population 116 first
    reached at generation 1,103 and constant after it, and exactly six 5-cell gliders
    more than 60 cells from the debris, each moving one cell diagonally per 4 gens.
    The grid is transposed so the 51x109 debris stands upright.

    Time: generation g(t) is a precomputed curve: ~12 gen/s at frame 0, ~140 gen/s
    through the chaos, easing onto 1,103 at T_STOP = 11 s, then 40 gen/s. Frame f at
    t = 15 f / 899 s reads g(t) and the cell lists, so every frame is a pure function
    of t. Camera: px per cell from 100 down to frame the busy middle of the pattern
    (15-85% quantile box, smoothed over 0.6 s), blending from ~9 s to the whole debris
    (cumulative bounding box), then a pull-back to 1.5 px per cell
    (11.5-14 s) with rings around the six gliders.

    Rendering (torch, GPU, render_frames on 4 threads): the last ~64 generations are
    scattered into a cell grid with an exponential afterglow (time constant 0.05 s,
    0.35 s during the pull-back) and the newest generation fades in by the fractional
    part of g; a second grid holds each cell's stability (fraction of the last 12
    generations alive), mapped through a white-hot -> coral -> magenta -> violet ->
    sapphire palette. Every pixel finds its cell and shades a squircle glass bead:
    dim body, Fresnel rim, offset caustic, white specular; below ~4 px per cell this
    blends into a bilinear fill. Three-scale bloom, 1 - exp(-x) tone map. Counters
    and closing lines are LaTeX masks composed from digit masks, emissive over a
    wide dark halo.
    """
    settings = settings or ImageProcessingSettings(1)

    cells, pops = simulate()
    gliders = find_gliders(cells)
    tau_grid, gen_grid, peak_rate = timeline()
    scale_grid, centre_grid = camera(tau_grid, gen_grid, cells)
    logger.info(
        f"R-pentomino: stable at {STABLE_GEN} with {STABLE_POP} cells, "
        f"{len(gliders)} gliders; peak rate {peak_rate:.0f} gen/s"
    )
    gen_times = np.interp(np.arange(GENS + 2), gen_grid, tau_grid, right=np.inf)

    # --- Text, built once ---------------------------------------------------------
    gen_counter = Counter("generation", 76)
    cell_counter = Counter(r"cells\ alive", 66)
    line1 = latex_mask(r"$\mathrm{stable\ after\ 1\,103\ generations}$", 72)
    line2 = latex_mask(r"$\mathrm{6\ gliders\ fly\ away\ forever}$", 66)

    # --- GPU state ------------------------------------------------------------------
    device = select_device()
    counts = np.array([len(c) for c in cells])
    offsets = np.concatenate([[0], np.cumsum(counts)])
    all_xy = torch.tensor(np.concatenate(cells), device=device, dtype=torch.int64)
    offsets_t = offsets.tolist()
    lut = torch.tensor(palette_lut(STABILITY_PALETTE, 256), device=device)
    rows_, cols_ = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    haze = np.exp(
        -(((cols_ - SUBJECT_X) / 640) ** 2) - ((rows_ - SUBJECT_Y) / 820) ** 2
    )
    background_t = torch.tensor(
        BG[None, None, :] + haze[..., None] * HAZE[None, None, :],
        dtype=torch.float32,
        device=device,
    )
    px_t = torch.tensor(cols_ + 0.5 - SUBJECT_X, device=device)
    py_t = torch.tensor(rows_ + 0.5 - SUBJECT_Y, device=device)
    text_rgb = torch.tensor(TEXT, dtype=torch.float32, device=device)
    white = torch.tensor([1.0, 0.97, 0.92], device=device)
    ring_rgb = torch.tensor([1.6, 1.25, 0.8], device=device)

    def cells_of(k):
        return all_xy[offsets_t[k] : offsets_t[k + 1]]

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)
        g = float(np.interp(s, tau_grid, gen_grid))
        g0 = int(np.floor(g))
        frac = g - g0
        scale = float(np.interp(s, tau_grid, scale_grid))
        cx = float(np.interp(s, tau_grid, centre_grid[:, 0]))
        cy = float(np.interp(s, tau_grid, centre_grid[:, 1]))
        glow = 0.025 + 0.30 * float(smoothstep((s - 11.6) / 1.5))

        # --- the visible window of cells ---
        x_lo = int(np.floor(cx - SUBJECT_X / scale)) - 3
        y_lo = int(np.floor(cy - SUBJECT_Y / scale)) - 3
        gw = int(np.ceil(WIDTH / scale)) + 7
        gh = int(np.ceil(HEIGHT / scale)) + 7

        with torch.no_grad():
            light = torch.zeros(gh * gw, device=device)
            stable = torch.zeros(gh * gw, device=device)

            def put(k, weight, target, reduce):
                xy = cells_of(k)
                x = xy[:, 0] - x_lo
                y = xy[:, 1] - y_lo
                keep = (x >= 0) & (x < gw) & (y >= 0) & (y < gh)
                index = (y * gw + x)[keep]
                values = torch.full_like(index, 0, dtype=torch.float32) + weight
                target.scatter_reduce_(0, index, values, reduce)

            nxt = min(g0 + 1, GENS)
            put(nxt, float(smoothstep(frac)), light, "amax")
            for k in range(g0, max(-1, g0 - 64), -1):
                age = s - gen_times[k + 1]
                weight = 1.0 if age <= 0 else float(np.exp(-age / glow))
                if weight < 0.015:
                    break
                put(k, weight, light, "amax")
            for k in range(g0, max(-1, g0 - STABLE_WINDOW), -1):
                put(k, 1.0 / STABLE_WINDOW, stable, "sum")
            light = light.view(1, 1, gh, gw)
            stable = stable.view(1, 1, gh, gw)

            # --- every pixel finds its cell ---
            u = px_t / scale + (cx - x_lo)
            v = py_t / scale + (cy - y_lo)
            iu, iv = torch.round(u), torch.round(v)
            dx, dy = u - iu, v - iv
            index = (iv.clamp(0, gh - 1) * gw + iu.clamp(0, gw - 1)).long()
            lit = light.view(-1)[index]
            stab = stable.view(-1)[index]

            # squircle glass bead
            r = (dx.abs() ** 3 + dy.abs() ** 3) ** (1 / 3)
            radius = 0.43 * (0.72 + 0.28 * lit.sqrt())
            aa = 0.9 / scale
            cover = ((radius - r) / aa + 0.5).clamp(0, 1)
            edge = (r / radius).clamp(0, 1)
            detail = float(np.clip((scale - 3.0) / 4.0, 0, 1))
            rim = torch.exp(-(((radius - r) / 0.07) ** 2)) * detail
            caustic = torch.exp(-((dx - 0.13) ** 2 + (dy - 0.15) ** 2) / 0.02) * detail
            spec = torch.exp(-((dx + 0.16) ** 2 + (dy + 0.18) ** 2) / 0.006) * detail
            body = 0.32 + 0.5 * edge**2
            colour = lut[(stab.clamp(0, 1) * 255).long()]
            bead = cover * lit
            emission = colour * (bead * (body + 1.6 * rim + 0.7 * caustic))[..., None]
            emission = emission + white * (0.9 * spec * bead)[..., None]
            if scale < 5.0:  # small cells: an area-correct fill instead of beads
                grid = torch.stack(
                    [(u - 0.5) / gw * 2 - 1, (v - 0.5) / gh * 2 - 1], -1
                )[None]
                fill = F.grid_sample(light, grid, align_corners=False)[0, 0]
                fstab = F.grid_sample(stable, grid, align_corners=False)[0, 0]
                fcol = lut[(fstab.clamp(0, 1) * 255).long()]
                flat = fcol * (2.6 * fill)[..., None]
                mix = float(np.clip((5.0 - scale) / 2.5, 0, 1))
                emission = (1 - mix) * emission + mix * flat

            # faint cell grid while the cells are big
            grid_gain = float(np.clip((scale - 14.0) / 30.0, 0, 1))
            lines = torch.exp(
                -(((0.5 - torch.maximum(dx.abs(), dy.abs())) * scale / 1.1) ** 2)
            )
            base = background_t * (1 + 2.5 * grid_gain * lines[..., None])

            # rings around the six gliders
            if s > RINGS:
                ring = torch.zeros(HEIGHT, WIDTH, device=device)
                for i, (centre, velocity) in enumerate(gliders):
                    a = float(smoothstep((s - RINGS - i * RING_GAP) / 0.35))
                    if a <= 0:
                        continue
                    pos = centre + velocity * (g - STABLE_GEN)
                    gx = (pos[0] - cx) * scale
                    gy = (pos[1] - cy) * scale
                    d = torch.sqrt((px_t - gx) ** 2 + (py_t - gy) ** 2)
                    ring = ring + a * torch.exp(-(((d - RING_RADIUS) / 2.0) ** 2))
                emission = emission + 0.55 * ring[..., None] * ring_rgb

            # --- text ---
            text = np.zeros((HEIGHT, WIDTH), np.float32)

            def write(mask, y, alpha):
                if alpha > 0.002:
                    blit_mask(
                        text[..., None],
                        mask,
                        int(SUBJECT_X),
                        int(y),
                        (1.0,),
                        alpha,
                        "centre",
                    )

            counters = 1 - float(smoothstep((s - 11.3) / 0.4))
            if counters > 0:
                shown = min(g0, STABLE_GEN)
                write(gen_counter.mask(shown), GEN_Y, counters)
                write(cell_counter.mask(int(pops[shown])), CELLS_Y, counters)
            write(line1, LINE1_Y, float(smoothstep((s - 11.5) / 0.4)))
            write(line2, LINE2_Y, float(smoothstep((s - 12.4) / 0.4)))
            text_t = torch.tensor(text, device=device)[..., None]
            shadow = (
                3.5 * wide_blur(text_t, 14.0, 4) + 2.2 * wide_blur(text_t, 44.0, 8)
            ).clamp(0, 1)

            bloom = (
                0.45 * wide_blur(emission, 4.0, 2)
                + 0.35 * wide_blur(emission, 18.0, 4)
                + 0.30 * wide_blur(emission, 70.0, 8)
            )
            bloom = bloom * (1 + 1.5 * float(np.clip((5.0 - scale) / 2.5, 0, 1)))
            image = (base + emission + bloom) * (
                1 - SHADOW * shadow
            ) + text_t * text_rgb * (1 + 0.25 * wide_blur(text_t, 4.0, 2))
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
    track = soundtrack(tau_grid, gen_grid, pops, cells, gliders, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(tau, gen, pops, cells, gliders, rng):
    """
    Ambient, from the same timeline. A pad chord bed in lydian (root drawn from rng) whose loudness
    follows the population; a soft bell at each population peak (pitch by how many
    cells are alive, pan by where the mass sits) and when it first reaches 10, 20,
    40, 80, 160 cells; a bright high bell when each of the
    six gliders crosses 40 cells from the debris (pitch by its direction); the home
    chord on a choir at generation 1,103; six rising pings as the rings appear.
    """
    scale = Scale(int(rng.choice(range(60, 66))), "lydian")
    track = audio.silence(DURATION)
    kw = dict(circular=False)
    pop_t = np.interp(gen, np.arange(len(pops)), pops)
    span = pops[: STABLE_GEN + 1].max()

    # bed: four chords before the landing, loudness from the population
    for i, (start, degree) in enumerate(zip((0.0, 2.8, 5.6, 8.3), (0, 3, 5, 4))):
        stop = (2.8, 5.6, 8.3, T_STOP)[i]
        mean = np.interp((start + stop) / 2, tau, pop_t) / span
        for midi in scale.chord(degree, 3, octave=-1):
            held = audio.pad(
                float(audio.midi_to_hz(midi)),
                stop - start + 0.3,
                0.10 + 0.14 * mean,
                0.8 if i else 0.05,
                2.0,
                0.25 + 0.3 * mean,
            )
            audio.add(track, held, max(start - 0.3, 0.0) if i else 0.0, **kw)
    low = audio.pad(scale.hz(0, -2), T_STOP, 0.12, 0.05, 2.5, 0.15)
    audio.add(track, low, 0.0, **kw)

    # population peaks -> soft bells
    step = 0.01
    grid = np.arange(0, T_STOP, step)
    pop_s = ndimage.gaussian_filter1d(np.interp(grid, tau, pop_t), 0.12 / step)
    peaks, _ = find_peaks(pop_s, prominence=3, distance=int(0.45 / step))
    for p in peaks:
        when = grid[p]
        level = pop_s[p] / span
        g = int(np.interp(when, tau, gen))
        x = cells[g][:, 0].mean() - CORE[0]
        degree = int(round(2 + 7 * level))
        note = audio.bell(scale.hz(degree), round(0.22 + 0.25 * level, 2), 4.0)
        audio.add(track, audio.pan(note, float(np.clip(x / 30, -0.7, 0.7))), when, **kw)
    # the explosion: a bell each time the population first doubles (10, 20, 40, 80, 160)
    for i, level in enumerate((10, 20, 40, 80, 160)):
        when = float(np.interp(np.argmax(pops >= level), gen, tau))
        note = audio.bell(scale.hz(2 * i, 0), round(0.24 + 0.04 * i, 2), 4.0)
        audio.add(track, audio.pan(note, 0.3 * (-1) ** i), when, **kw)
    # the first second must already sound
    audio.add(track, audio.pan(audio.bell(scale.hz(0), 0.3, 4.0), 0.0), 0.05, **kw)

    # glider launches -> bright bells
    directions = {(1, 1): 4, (1, -1): 6, (-1, 1): 7, (-1, -1): 9}
    for centre, velocity in gliders:
        dist = np.abs(centre - CORE).max()
        g_launch = STABLE_GEN - (dist - 40) / 0.25
        when = float(np.interp(g_launch, gen, tau))
        sign = tuple(int(v) for v in np.sign(velocity))
        note = audio.bell(scale.hz(directions[sign], 1), 0.5, 5.0)
        audio.add(track, audio.pan(note, 0.6 * sign[0]), when, **kw)

    # landing: the home chord on a choir and a pad, held to the end
    for midi in scale.chord(0, 4):
        audio.add(
            track,
            audio.choir(
                float(audio.midi_to_hz(midi)),
                DURATION - T_STOP - 0.6,
                0.2,
                0.6,
                2.0,
                "u",
            ),
            T_STOP - 0.2,
            **kw,
        )
    audio.add(
        track,
        audio.pad(scale.hz(0, -2), DURATION - T_STOP, 0.16, 0.6, 2.0, 0.2),
        T_STOP - 0.2,
        **kw,
    )
    audio.add(track, audio.bell(scale.hz(0, 1), 0.55, 5.0), T_STOP, **kw)
    # six pings as the rings appear
    for i, degree in enumerate((0, 2, 4, 6, 7, 9)):
        note = audio.bell(scale.hz(degree, 1), 0.3, 4.0)
        audio.add(
            track,
            audio.pan(note, 0.5 * np.sign(gliders[i][1][0])),
            RINGS + i * RING_GAP + 0.1,
            **kw,
        )

    track = audio.delay(track, 0.375, 0.3, 0.2, circular=False)
    track = audio.reverb(track, rng, 3.2, 0.35, tone=5000.0, circular=False)
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
