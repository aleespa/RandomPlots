"""
A Rule That Copies Anything

Draw a heart on a grid of cells and apply one rule of a cellular automaton: at every step a
cell is lit if an odd number of the 9 cells in its 3×3 block were lit. For a few steps the
heart scrambles into noise. Then, at step 16, it snaps into nine perfect copies of itself.

It is not luck, and it works for any drawing. The rule only counts odd and even, and in
odd/even arithmetic (a + b)² = a² + b², because the middle term 2ab is always even. So 2, 4,
8, 16 steps of the rule act exactly like a single step that reaches 2, 4, 8, 16 cells away:
once that reach is wider than the drawing, nine clean copies land. Combine the powers of two
and the copies copy themselves: 81 hearts at step 80, 729 at step 336. This is Edward
Fredkin's replicator.

Listen: a dark pad under a Rhodes electric piano that climbs one note each time the step
count doubles, and lands a chord, spread left to right like the columns of copies, every time
they snap into place.

Made with Python, NumPy & PyTorch. Sound synthesized in NumPy.
#cellularautomata #fredkin #mathart #generativeart #randomplots
"""

import gc

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from common import audio
from common.gpu import blur, gaussian_kernel, select_device, wide_blur
from common.image_processing import ImageProcessingSettings
from common.music import Scale
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    frame_count,
    latex_mask,
    palette_lut,
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "Draw anything.\nThis rule copies it."
HOOK_Y = 236
HOOK_COLOUR = "#e8fff4"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 4.29  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The drawing and the rule ------------------------------------------------------
HEART = (
    "..XX.....XX..",
    ".XXXX...XXXX.",
    "XXXXXX.XXXXXX",
    "XXXXXXXXXXXXX",
    "XXXXXXXXXXXXX",
    "XXXXXXXXXXXXX",
    ".XXXXXXXXXXX.",
    "..XXXXXXXXX..",
    "...XXXXXXX...",
    "....XXXXX....",
    ".....XXX.....",
    "......X......",
)
# Runs of the automaton: (start s, end s, from step, to step); it rests in between.
# Every run ends on a clean set of copies: 16, 32, 64 = 2^k (9 copies), 80 = 16 + 64
# (81) and 336 = 16 + 64 + 256 (729).
RUNS = (
    (0.55, 3.35, 0, 16),
    (4.55, 6.30, 16, 32),
    (7.10, 8.70, 32, 64),
    (9.40, 10.30, 64, 80),
    (11.30, 13.20, 80, 336),
)
STEPS = RUNS[-1][3]

# --- Layout (px) -------------------------------------------------------------------
CX, CY = WIDTH / 2, 885.0  # the original drawing stays centred here
FIT = 940.0  # px across which the pattern's reach is fitted
FIT_FLOOR = 10.0  # cells: keeps the opening heart from filling the frame
CAMERA_LEAD = 0.18  # s: the zoom anticipates the growth
SS = 2  # supersampling
COUNTER_Y, NOTE_Y = 236, 318
RULE_Y = (1418, 1478)
COUNTER_IN = (2.75, 3.2)
RULE_IN, RULE_OUT = (0.25, 0.75), (12.6, 13.1)
WHY_IN = (13.2, 13.8)
FADE_OUT = 0.35  # s, at the very end
OPEN_TIME = 1.1  # s: the opening camera settle and light sweep
OPEN_ZOOM = 0.07  # the camera starts this much closer
OPEN_SWEEP = 120.0  # degrees the light swings through at the start

# --- Look: emerald glass on black --------------------------------------------------
PALETTE = ["#0a7a74", "#11ae98", "#1ed48e", "#57eeae"]  # outer teal .. centre jade
MINT = np.array([0.80, 1.00, 0.90])  # newborn cells and highlights
EMBER = np.array([0.03, 0.30, 0.28])  # afterglow of cells that just died
PLATE = np.array([0.10, 0.55, 0.48])  # the unlit glass grid
TEXT = np.array([1.25, 1.60, 1.42])  # RGB, linear, before tone mapping
BG_CENTRE, BG_EDGE = np.array([0.010, 0.045, 0.036]), np.array([0.0, 0.004, 0.004])
EXPOSURE = 1.25
DUST = 260  # faint specks in the dark

# --- Sound -------------------------------------------------------------------------
ROOTS = (50, 52, 53)  # D3, E3, F3: dorian, low-mid
PAD_DEGREES = (0, 6, 3, 2, 3, 0)  # one chord per section, the last is home


def heart() -> np.ndarray:
    return np.array([[c == "X" for c in row] for row in HEART], np.uint8)


def evolve(pattern: np.ndarray, steps: int) -> np.ndarray:
    """
    Every state 0..steps of Fredkin's rule (each cell becomes the parity of its 3x3
    block), on one grid wide enough never to wrap: (steps + 1, N, N) uint8.
    """
    h, w = pattern.shape
    pad = steps + 2
    n = max(h, w) + 2 * pad
    grid = np.zeros((n, n), np.uint8)
    grid[pad : pad + h, pad : pad + w] = pattern
    states = np.empty((steps + 1, n, n), np.uint8)
    states[0] = grid
    for i in range(1, steps + 1):
        row = grid ^ np.roll(grid, 1, 1) ^ np.roll(grid, -1, 1)
        grid = row ^ np.roll(row, 1, 0) ^ np.roll(row, -1, 0)
        states[i] = grid
    return states


def step_at(s):
    """The automaton's (fractional) step at time s: eased runs, rests in between."""
    s = np.asarray(s, float)
    g = np.zeros_like(s)
    for t0, t1, g0, g1 in RUNS:
        u = np.clip((s - t0) / (t1 - t0), 0, 1)
        ease = smoothstep(u) if g1 - g0 > 100 else 0.45 * u + 0.55 * smoothstep(u)
        g = np.where(s >= t0, g0 + (g1 - g0) * ease, g)
    return g


def step_starts():
    """On a 1 ms grid: the integer step, and the time that step began."""
    grid = np.arange(0.0, DURATION + 0.01, 0.001)
    steps = np.floor(step_at(grid) + 1e-6).astype(int)
    change = np.r_[True, steps[1:] != steps[:-1]]
    began = grid[np.maximum.accumulate(np.where(change, np.arange(len(grid)), 0))]
    return grid, steps, began


def crossing(g):
    """First time the automaton reaches step g."""
    grid, steps, _ = step_starts()
    return float(grid[np.argmax(steps >= g)])


def digit_masks(size):
    """Masks of 0..9 in Computer Modern, each in an equal-width cell on one baseline."""
    row = latex_mask(r"$0\,1\,2\,3\,4\,5\,6\,7\,8\,9$", size)
    ink = row.max(0) > 0.02
    edges = np.flatnonzero(np.diff(ink.astype(int)))
    starts, ends = edges[0::2] + 1, edges[1::2] + 1
    cell = int(0.52 * size) + 2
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
    Fredkin's replicator, a linear cellular automaton over GF(2), as emerald glass: a
    13x12 heart is copied 9, 81 and 729 times. One-shot.

    Rule: s'(x, y) = sum of s over the 3x3 block around (x, y), mod 2 (Life notation
    B1357/S02468). The rule is linear mod 2, so the state after t steps is the drawing
    convolved with K^t, K = (1 + X + 1/X)(1 + Y + 1/Y); by the Frobenius identity
    (a + b)^2 = a^2 + b^2 mod 2, K^(2^k) = (1 + X^(2^k) + X^(-2^k))(...), i.e. nine shifted
    copies, clean as soon as 2^k exceeds the drawing's width (13 < 16). Products of
    those (t = 16 + 64, 16 + 64 + 256) give 81 and 729 copies. The states are stepped
    once (`evolve`, 336 cheap XOR steps), kept as one uint8 stack on the GPU.

    Time: `step_at(s)` runs the automaton in eased runs (RUNS) that each end on a clean
    copy count and rest there; the camera's scale fits the reach 13 + 2g cells of step g
    (looked up CAMERA_LEAD s ahead) into FIT px, so the zoom follows the doubling. A new
    step's cells fade in over ~70 ms and flash mint; cells that die leave a teal ember.
    A snap (end of a run) pulses the glass and writes its arithmetic (16 = 2^4 -> 9 copies).

    Look: per pixel at 2x supersampling, cell coordinates are separable (axis-aligned
    camera), so each pixel knows its cell and its position inside it; lit cells are
    rounded glass tiles (thin rim, inner glow gathering away from a slowly swinging
    light, specular spot), unlit cells a faint glass grid lit by its neighbours' light
    (a Gaussian of the state at cell resolution). Colour from the jade/teal PALETTE by
    distance from the centre. Two-scale bloom, then 1 - exp(-EXPOSURE x). Text is LaTeX
    (latex_mask), emissive so it glows. settings.rng only places the dust.

    Render: torch on CUDA, frames in order (render_frames parallel=False).

    Sound: `soundtrack`. The posted soundtrack is `--seed 0` with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    drawing = heart()
    states_np = evolve(drawing, STEPS)
    n = states_np.shape[1]
    pad = STEPS + 2
    h, w = drawing.shape
    cx0, cy0 = pad + w / 2, pad + h / 2  # the drawing's centre, in cells
    live = states_np.reshape(STEPS + 1, -1).sum(1)
    logger.info(
        f"Replicator: {n}x{n} cells, live cells at 16/80/336: "
        f"{live[16]}, {live[80]}, {live[336]} ({drawing.sum()} in the drawing)"
    )
    grid_s, grid_steps, grid_began = step_starts()
    snaps = [run[1] for run in RUNS]

    device = select_device()

    def gpu(a, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)

    states = gpu(states_np, torch.uint8)
    del states_np
    near_kernel = gaussian_kernel(1.6, device)

    # Screen grids: supersampled pixel centres relative to the drawing's centre.
    gx = (torch.arange(WIDTH * SS, device=device) + 0.5) / SS - CX
    gy = (torch.arange(HEIGHT * SS, device=device) + 0.5) / SS - CY
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    radius = np.hypot(cols - CX, rows - CY)
    lut = palette_lut(PALETTE[::-1], 256)
    colour = lut[np.clip(radius / 620 * 255, 0, 255).astype(int)]
    colour_t = gpu(colour)
    falloff = np.clip(radius / np.hypot(CX, HEIGHT - CY), 0, 1)[..., None] ** 1.4
    background = BG_CENTRE * (1 - falloff) + BG_EDGE * falloff
    dust = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    dx = rng.integers(0, WIDTH, DUST)
    dy = rng.integers(0, HEIGHT, DUST)
    dust[dy, dx] = rng.uniform(0.04, 0.22, (DUST, 1)) * PLATE
    background_t = gpu(background) + blur(gpu(dust), gaussian_kernel(1.0, device))
    mint_t, ember_t, plate_t = gpu(MINT), gpu(EMBER), gpu(PLATE)
    text_rgb = gpu(TEXT)
    halo_kernel = gaussian_kernel(1.5, device)

    # Text, built once as GPU masks.
    def mask_t(tex, size):
        return gpu(latex_mask(tex, size))

    digits = [gpu(d) for d in digit_masks(60)]
    word = mask_t(r"$\mathrm{step}$", 60)
    space = torch.zeros((word.shape[0], 22), device=device)

    def counter(g):
        parts = [d for d in (digits[int(c)] for c in str(g))]
        height = max(p.shape[0] for p in parts + [word])
        stack = [word, space] + parts
        stack = [F.pad(p, (0, 0, height - p.shape[0], 0)) for p in stack]
        return torch.cat(stack, 1)

    notes = {
        16: mask_t(r"$16 = 2^4\quad\longrightarrow\quad 9\ \mathrm{copies}$", 48),
        32: mask_t(r"$32 = 2^5\quad\longrightarrow\quad 9\ \mathrm{copies}$", 48),
        64: mask_t(r"$64 = 2^6\quad\longrightarrow\quad 9\ \mathrm{copies}$", 48),
        80: mask_t(
            r"$80 = 2^4 + 2^6\quad\longrightarrow\quad 9 \times 9 = 81\ "
            r"\mathrm{copies}$",
            46,
        ),
        336: mask_t(
            r"$336 = 2^4 + 2^6 + 2^8\quad\longrightarrow\quad 9^3 = 729\ "
            r"\mathrm{copies}$",
            44,
        ),
    }
    rule = [
        mask_t(r"$\mathrm{Each\ step{,}\ a\ cell\ is\ lit\ if\ an\ odd\ number}$", 44),
        mask_t(
            r"$\mathrm{of\ the\ 9\ cells\ in\ its\ 3\times 3\ block\ were\ lit}$", 44
        ),
    ]
    why = [
        mask_t(
            r"$\mathrm{Counting\ odd\ and\ even}\text{:}\quad (a+b)^2 = a^2 + b^2$", 44
        ),
        mask_t(
            r"$\mathrm{so\ } 2^k \mathrm{\ steps\ act\ like\ one\ step\ } 2^k"
            r"\mathrm{\ cells\ wide}$",
            44,
        ),
    ]

    def put(canvas, mask, y, alpha):
        """Add a mask, centred horizontally with its top at y, into an (H, W) canvas."""
        mh, mw = mask.shape
        x = int(CX - mw / 2)
        y0, y1 = max(y, 0), min(y + mh, HEIGHT)
        x0, x1 = max(x, 0), min(x + mw, WIDTH)
        if alpha > 0 and y0 < y1 and x0 < x1:
            canvas[y0:y1, x0:x1] += alpha * mask[y0 - y : y1 - y, x0 - x : x1 - x]

    def glow(emission):
        return (
            0.3 * blur(emission, halo_kernel)
            + 0.42 * wide_blur(emission, 9.0, 3)
            + 0.48 * wide_blur(emission, 36.0, 8)
        )

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)
        i = min(int(round(s / 0.001)), len(grid_s) - 1)
        g = int(grid_steps[i])
        age = s - grid_began[i]
        g_cam = float(step_at(min(s + CAMERA_LEAD, DURATION)))
        px = FIT / np.hypot(w + 2 * g_cam, FIT_FLOOR)  # px per cell
        px *= 1 + OPEN_ZOOM * (1 - float(smoothstep(s / OPEN_TIME)))  # settle in
        ps = px * SS
        detail = float(smoothstep((px - 2.5) / 6.0))  # tile structure visible
        sweep = OPEN_SWEEP * (1 - float(smoothstep(s / OPEN_TIME)))  # a glint at first
        angle = np.deg2rad(-125 + 28 * np.sin(2 * np.pi * s / DURATION) + sweep)
        lx, ly = np.cos(angle), np.sin(angle)  # towards the light (screen, y down)

        with torch.no_grad():
            u = gx / px + cx0
            v = gy / px + cy0
            iu, iv = torch.floor(u), torch.floor(v)
            fu, fv = u - iu, v - iv
            iu = iu.long().clamp(0, n - 1)
            iv = iv.long().clamp(0, n - 1)

            def sample(state):
                return state[iv[:, None], iu[None, :]]

            now = states[g].float()
            before = states[max(g - 1, 0)].float()
            near = blur(now[..., None], near_kernel)[..., 0]
            a_now, a_before = sample(now), sample(before)
            near_px = sample(near)

            # Rounded-square tile: signed distance (in px) inside the tile.
            gap = 0.10 * detail
            corner = 0.16 * detail
            half = 0.5 - gap / 2
            qx = (fu - 0.5).abs() - (half - corner)
            qy = (fv - 0.5).abs() - (half - corner)
            outside = torch.sqrt(
                qx.clamp_min(0)[None, :] ** 2 + qy.clamp_min(0)[:, None] ** 2
            )
            inside = torch.maximum(qx[None, :], qy[:, None]).clamp_max(0)
            edge = -(outside + inside - corner) * ps
            cover = (edge + 0.5).clamp(0, 1)
            cover = detail * cover + (1 - detail)
            nx = (fu - 0.5)[None, :]
            ny = (fv - 0.5)[:, None]
            norm = torch.sqrt(nx * nx + ny * ny).clamp_min(1e-4)
            facing = (nx * lx + ny * ly) / norm
            lit_side = facing.clamp(0, 1)
            away = (-facing).clamp(0, 1)
            rim_w = float(np.clip(0.035 * ps, 1.0 * SS, 3.0 * SS))
            rim = torch.exp(-(((edge - 1.2 * rim_w) / rim_w) ** 2)) * cover
            inner = torch.exp(-edge.clamp_min(0) / (0.22 * ps + 1.0))
            sx = (fu - 0.5 - 0.2 * lx)[None, :]
            sy = (fv - 0.5 - 0.2 * ly)[:, None]
            d2 = sx * sx + sy * sy
            spec = 0.5 * torch.exp(-d2 / 0.004) + 0.14 * torch.exp(-d2 / 0.03)
            spec = spec * float(smoothstep((ps - 12.0) / 24.0))

            # A new step fades in over ~70 ms; births flash, deaths leave an ember.
            fade = float(smoothstep(age / 0.07)) if g > 0 else 1.0
            dying = a_before * (1 - a_now)
            born = a_now * (1 - a_before)
            lit = a_now * (fade + (1 - fade) * a_before) + dying * (1 - fade)
            flash = born * float(np.exp(-age / 0.28))
            ember = dying * fade * float(0.4 * np.exp(-age / 0.25))

            # Glass: a dim translucent core, light gathering at the rim away from the
            # light (a caustic), a bright edge and a sheen stripe facing it.
            toward = nx * lx + ny * ly  # -0.7 .. 0.7, positive towards the light
            sheen = torch.exp(-(((toward - 0.2) / 0.07) ** 2)) * (0.5 - norm).clamp(
                0, 1
            )
            body = 0.2 + 1.05 * inner * (0.3 + 0.7 * away * away) + 0.06 * lit_side
            body = lit * cover * body * (1 + 0.8 * flash)
            white = 0.5 * rim * (0.2 + lit_side * lit_side) + spec + 0.35 * sheen
            white = lit * cover * white
            white = white * detail
            plate = (1 - lit) * torch.exp(-(((edge - 0.6 * SS) / SS) ** 2))
            plate = plate * detail * (0.03 + 0.55 * near_px)

            maps = torch.stack([body, flash * lit * cover, white, ember * cover, plate])
            maps = F.avg_pool2d(maps[None], SS)[0]
            body, flash, white, ember, plate = maps

            pulse = sum(float(np.exp(-(s - t) / 0.55)) for t in snaps if 0 <= s - t < 4)
            emission = (
                colour_t * body[..., None]
                + mint_t * (0.7 * flash)[..., None]
                + white[..., None]
                + ember_t * ember[..., None]
                + plate_t * plate[..., None]
            ) * (1 + 0.5 * pulse)
            # Depth: the tiles' light falls on a plane behind the glass, offset away
            # from the light and softened with distance.
            shift = (int(round(-0.45 * px * ly)), int(round(-0.45 * px * lx)))
            back = wide_blur(colour_t * body[..., None], max(0.5 * px, 3.0), 4)
            emission = emission + 0.4 * torch.roll(back, shift, (0, 1))

            # Text, emissive.
            text = torch.zeros((HEIGHT, WIDTH), device=device)
            counter_a = float(
                smoothstep((s - COUNTER_IN[0]) / (COUNTER_IN[1] - COUNTER_IN[0]))
            )
            if counter_a > 0:
                put(text, counter(g), COUNTER_Y, counter_a)
            for (t0, t1, g0, g1), nxt in zip(RUNS, list(RUNS[1:]) + [None]):
                start = t1 - 0.05
                stop = nxt[0] - 0.1 if nxt else DURATION + 1
                a = float(smoothstep((s - start) / 0.35)) * float(
                    1 - smoothstep((s - stop) / 0.3)
                )
                put(text, notes[g1], NOTE_Y, a)
            a = float(smoothstep((s - RULE_IN[0]) / (RULE_IN[1] - RULE_IN[0])))
            a *= float(1 - smoothstep((s - RULE_OUT[0]) / (RULE_OUT[1] - RULE_OUT[0])))
            for mask, y in zip(rule, RULE_Y):
                put(text, mask, y, a)
            a = float(smoothstep((s - WHY_IN[0]) / (WHY_IN[1] - WHY_IN[0])))
            for mask, y in zip(why, RULE_Y):
                put(text, mask, y, a)
            emission = emission + text_rgb * text.clamp(0, 1)[..., None]

            image = background_t + emission + glow(emission)
            image = 1.0 - torch.exp(-EXPOSURE * image)
            end = 1 - float(smoothstep((s - (DURATION - FADE_OUT)) / FADE_OUT))
            return 255.0 * image * end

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
    track = soundtrack(settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(rng):
    """
    Lo-fi keys over a dark pad, on the timeline of the picture. One-shot: circular=False
    everywhere and master(loop=False).

    The Rhodes climbs one dorian scale step each time the step count doubles (steps 1, 2,
    4, 8 on the way to the first copies, then 128 and 256), so the melody's degree is
    log2 of the step. Each snap into clean copies strikes a chord on that degree, rolled
    left, centre, right like the three columns of copies; 81 copies get a seventh chord,
    729 the home chord over a low root. The pad changes chord at every snap
    (PAD_DEGREES), and its low-pass opens around each snap (the picture comes clear) and
    closes into murk while the cells scramble. Delay and a long dark reverb.
    """
    root = int(rng.choice(ROOTS))
    keys = Scale(root, "dorian")
    harmony = Scale(root, "dorian")
    sr = audio.SAMPLE_RATE
    track = audio.silence(DURATION)
    s = np.arange(len(track)) / sr
    snaps = [run[1] for run in RUNS]

    def rhodes(degree, when, velocity, position=0.0, octave=0):
        note = audio.rhodes(keys.hz(degree, octave), velocity, 4.0)
        audio.add(track, audio.pan(note, position), when, circular=False)

    # The pad: one chord per section, overlapping swells; clarity opens the filter.
    bed = audio.silence(DURATION)
    starts = [0.0] + snaps
    for i, degree in enumerate(PAD_DEGREES):
        start = starts[i]
        stop = starts[i + 1] if i + 1 < len(starts) else DURATION
        notes = harmony.chord(degree, 3)
        if i == len(PAD_DEGREES) - 1:
            notes.append(harmony.note(degree + 8))  # home, with an added ninth
        length = max(stop - start, 0.5) + 0.3
        attack = 0.3 if start == 0.0 else 0.8
        lead_in = 0.0 if start == 0.0 else 0.35
        for j, midi in enumerate(notes):
            held = audio.pad(
                float(audio.midi_to_hz(midi)), length, 0.34, attack, 2.4, 0.4, 9.0
            )
            audio.add(
                bed,
                held * [1 - 0.25 * (j % 2), 0.75 + 0.25 * (j % 2)],
                start - lead_in,
                circular=False,
            )
        low = audio.pad(
            float(audio.midi_to_hz(notes[0] - 12)), length, 0.3, attack, 2.4, 0.25
        )
        audio.add(bed, low, start - lead_in, circular=False)
    clarity = np.zeros_like(s)
    for t in snaps:
        clarity = np.maximum(
            clarity,
            smoothstep((s - t + 0.4) / 0.4) * np.exp(-np.clip(s - t, 0, None) / 1.6),
        )
    clarity = np.maximum(clarity, 0.35 * smoothstep(1 - s / 0.6))  # the opening heart
    dark = audio.lowpass(bed, 380.0, circular=False)
    bright = audio.lowpass(bed, 1700.0, circular=False)
    track += dark * (1 - clarity)[:, None] + bright * clarity[:, None]

    # Opening: the drawing, a soft root.
    rhodes(0, 0.04, 0.42, 0.0)
    rhodes(4, 0.04, 0.3, 0.1, octave=-1)
    # Doubling steps: one scale step up per doubling.
    for k, g in enumerate((1, 2, 4, 8)):
        rhodes(k, crossing(g), 0.3 + 0.03 * k, -0.4 + 0.25 * k)
    for k, g in ((7, 128), (8, 256)):
        rhodes(k, crossing(g), 0.36, 0.3 * (-1) ** k)
    # Snaps: a chord on degree log2(step), rolled across the three columns.
    for t, g in zip(snaps, (16, 32, 64, 80, 336)):
        if g in (16, 32, 64):
            k = int(np.log2(g))
            for j, (degree, position) in enumerate(
                zip((k, k + 2, k + 4), (-0.6, 0, 0.6))
            ):
                rhodes(degree, t + 0.07 * j, 0.5 - 0.06 * j, position)
            rhodes(k - 7, t, 0.38, 0.0)  # an octave below the chord's root
        elif g == 80:
            for j, degree in enumerate((4, 6, 8, 10)):
                rhodes(degree, t + 0.06 * j, 0.48 - 0.04 * j, -0.6 + 0.4 * j)
            rhodes(-3, t, 0.4, 0.0)
        else:
            for j, degree in enumerate((7, 9, 11, 14)):
                rhodes(degree, t + 0.09 * j, 0.5 - 0.04 * j, -0.6 + 0.4 * j)
            rhodes(0, t, 0.48, 0.0)
            rhodes(0, t, 0.42, 0.0, octave=-1)
            rhodes(11, t + 1.2, 0.26, 0.4)  # one last echo over the rest

    track = audio.highpass(track, 45.0, circular=False)
    track = audio.delay(track, 0.42, feedback=0.36, wet=0.22, circular=False)
    track = audio.reverb(track, rng, rt60=4.8, wet=0.42, tone=3200.0, circular=False)
    track = audio.lowpass(track, 6500.0, circular=False)
    logger.info(f"Soundtrack: root {root}, snaps at {snaps}")
    audio.fade(track, 0.0, 0.6)  # rings out under the closing fade
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
