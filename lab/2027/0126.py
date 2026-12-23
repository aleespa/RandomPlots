"""
Why a Snowflake's Six Arms Match

A snowflake grows as it falls. Its six arms are millimetres apart and can't signal
each other. So why do they match?

They share the same air. Falling, the crystal passes through layers of cloud with
different temperature and humidity: in some it grows flat plates, in others its tips
race ahead and branch. All six arms feel each change at the same moment, so they grow
the same shapes together. A snowflake is a diary of its fall, written six times.

Grown here with Reiter's snowflake model: water vapour diffusing on a hexagonal grid
and freezing onto the ice.

Listen: a bell for every side branch, a new chord whenever the air changes.

Made with Python, PyTorch & NumPy. Sound synthesized in NumPy.
#snowflake #patternformation #mathart #generativeart #randomplots
"""

import gc

import numpy as np
import torch
import torch.nn.functional as tf
from loguru import logger
from scipy.interpolate import PchipInterpolator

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
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "Each arm grows alone.\nSo why do they match?"
HOOK_Y = 236
HOOK_COLOUR = "#f2f7ff"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 8.57  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The crystal (Reiter 2005) -------------------------------------------------------
GRID = 641  # hexagonal cells per side of the (axial) grid
EDGE = 300.0  # cells: vapour is held at the background level beyond this radius
ALPHA = 1.0  # diffusion rate of the vapour
SEED = 32  # cells: the crystal starts as a hexagonal plate grown out to this radius
SEED_STEPS = 6  # steps per cell of the plate's (faceted, constant-speed) growth
DEPLETE = 400  # steps of diffusion into the plate before the air changes
# Then the air it falls through: (grow until the crystal's radius reaches, beta, gamma).
# beta is the background vapour level, gamma the vapour added where ice can grow.
# Low beta lets the tips run ahead and branch; high beta and gamma grow broad flat ice.
PHASES = (
    (130.0, 0.40, 0.0002),  # six arms from the corners, side branches
    (165.0, 0.80, 0.05),  # broad flat plates on every tip
    (288.0, 0.40, 0.001),  # branches again
)
FLAT = (True, False, True, False)  # which phases grow flat

# --- Timing (s) ----------------------------------------------------------------------
T_GROW = 11.0  # the crystal is fully grown at this time
# (time, crystal radius in cells): frame 0 shows a small plate already growing, the
# corners sprout arms at ~1.3 s, the tips go flat at ~3.4 s and branch again at ~4.6 s
GROWTH = ((0.0, 13.0), (1.3, 32.0), (3.4, 130.0), (4.6, 165.0), (9.6, 283.0))
SWEEP = (11.25, 14.25)  # the diary: a gold outline replays the growth
FADE_OUT = 0.4

# --- Camera and layout (px) ----------------------------------------------------------
CX, CY = WIDTH / 2, 812.0  # centre of the flake on screen
SCREEN_R0, SCREEN_R1 = 235.0, 492.0  # on-screen radius at frame 0 and when grown
TURN = (-0.16, 0.12)  # rad: the flake turns slowly over the whole video
BAR_X0, BAR_X1, BAR_Y = 150, 930, 1452  # the timeline of the air
BAR_H = 12
LABEL_Y = 1372  # "the air it falls through"
LEGEND_Y = 1484  # "flat" / "branching"
TOP_Y = 236  # the captions over the flake, after the hook

# --- Look: ice glass on a winter night -----------------------------------------------
FLAT_TINT = np.array([0.30, 0.78, 1.00])  # RGB, linear: icy cyan for flat growth
BRANCH_TINT = np.array([0.62, 0.52, 1.00])  # periwinkle for branching growth
GOLD = np.array([1.00, 0.70, 0.32])  # the diary's outline
BG_TOP = np.array([0.004, 0.008, 0.022])
BG_GLOW = np.array([0.020, 0.040, 0.095])  # a faint cold halo behind the flake
TEXT = np.array([1.9, 2.0, 2.3])  # linear: tone-mapped to a cool white
BEVEL = 7.0  # px: how far in from an edge the ice is thick
HEIGHT_GAIN = 9.0  # px of height per unit thickness, for the normals
RIDGE = 26.0  # px: the low pyramid of older ice (ridges along spines and corners)
FRONT_TIME = 0.35  # s: how long fresh ice glows
SHADOW = 0.92
EXPOSURE = 1.0
GPU_WORKERS = 4
BOKEH = 36  # out-of-focus flakes drifting behind

# --- Sound ---------------------------------------------------------------------------
ROOT = 62  # D, lydian: bright and floating
CHORDS = {
    True: (0, 2, 4, 6),
    False: (1, 3, 5, 7),
}  # flat: I maj7, branching: II (lydian)
BRANCH_ROW = 5  # axial row next to the spine where side branches are counted


def simulate(device):
    """
    Grow the crystal once and return (freeze, switches, log): the step at which every
    cell froze (inf if never), the steps at which the air changed, and (step, radius).
    """
    n, c = GRID, GRID // 2
    i, j = torch.meshgrid(
        torch.arange(n, device=device) - c,
        torch.arange(n, device=device) - c,
        indexing="ij",
    )
    x = i + 0.5 * j
    y = (3**0.5 / 2) * j
    radius = torch.sqrt(x * x + y * y)
    outside = radius > EDGE
    beta, gamma = PHASES[0][1], PHASES[0][2]
    hexdist = torch.maximum(torch.maximum(i.abs(), j.abs()), (i + j).abs()).float()
    seed = hexdist <= SEED
    s = torch.where(seed, 1.0, beta)
    freeze = torch.where(seed, hexdist * SEED_STEPS, float("inf"))
    shifts = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))

    def neighbours(a):
        return sum(torch.roll(a, sh, (0, 1)) for sh in shifts)

    # the slowly growing plate has drawn down the vapour around it: relax the field
    # with the plate absorbing before the air changes, so its corners, which reach
    # furthest into the vapour, are where the arms start
    frozen = (s >= 1).float()
    receptive = (frozen + neighbours(frozen)) > 0
    for _ in range(DEPLETE):
        u = torch.where(receptive, 0.0, s)
        u = u + ALPHA / 2 * (neighbours(u) / 6 - u)
        s = torch.where(receptive, s, torch.where(outside, beta, u))
    step = SEED * SEED_STEPS
    log = [(k * SEED_STEPS, float(k)) for k in range(SEED + 1)]
    phase, switches = 0, [step]
    while phase < len(PHASES):
        step += 1
        frozen = (s >= 1).float()
        receptive = ((frozen + neighbours(frozen)) > 0).float()
        u = s * (1 - receptive)
        v = (s + gamma) * receptive
        u = u + ALPHA / 2 * (neighbours(u) / 6 - u)
        s = torch.where(outside, torch.full_like(s, beta), u + v)
        freeze[(s >= 1) & torch.isinf(freeze)] = step
        if step % 10 == 0:
            extent = radius[torch.isfinite(freeze)].max().item()
            log.append((step, extent))
            if extent >= PHASES[phase][0]:
                phase += 1
                if phase < len(PHASES):
                    switches.append(step)
                    new_beta, gamma = PHASES[phase][1], PHASES[phase][2]
                    # the crystal drifts into new air: the vapour shifts everywhere
                    s = torch.where(s < 1, s + (new_beta - beta), s)
                    beta = new_beta
    return freeze, switches, np.array(log)


def radius_at(t, r1):
    """Crystal radius (cells) at video time t: a smooth monotone curve through GROWTH."""
    knots = np.array([*GROWTH, (T_GROW, r1)])
    curve = PchipInterpolator(knots[:, 0], knots[:, 1])
    return curve(np.clip(t, 0.0, T_GROW))


def soundtrack(events, switch_times, sweep_events, rng):
    """
    Ambient, from the growth itself. A choir ("u") and a soft pad hold a lydian chord
    that changes whenever the air changes: I maj7 while the ice grows flat, the bright
    II chord (lydian's raised fourth) while it branches. A glass bell strikes for every
    side branch, read from the freeze times along a row next to one arm's spine, pitch
    climbing the scale as the branches move out from the centre (all six arms sprout
    each one at once, so it is one note), and a rolled bell chord marks every change of
    air. During the diary sweep every other branch rings again, softer and faster, an
    octave up. One-shot: circular=False, master(loop=False).
    """
    scale = Scale(ROOT, "lydian")
    track = audio.silence(DURATION)
    bounds = [0.0, *switch_times, DURATION]
    flat = [*FLAT]
    for k in range(len(bounds) - 1):
        start, end = bounds[k], bounds[k + 1]
        if end - start < 0.2:
            continue
        length = end - start + 1.6
        for n, degree in enumerate(CHORDS[flat[k]]):
            midi = scale.note(degree, octave=-1)
            voice = audio.choir(
                float(audio.midi_to_hz(midi)), length, 0.2, 0.5, 1.6, vowel="u"
            )
            audio.add(track, voice, start, circular=False)
        bass = scale.note(CHORDS[flat[k]][0], octave=-2)
        pad = audio.pad(float(audio.midi_to_hz(bass)), length, 0.14, 0.6, 2.0, 0.3)
        audio.add(track, pad, start, circular=False)
        # the change of air itself: a rolled chord of bells as all six arms turn
        for n, degree in enumerate(CHORDS[flat[k]][:3]):
            note = audio.bell(scale.hz(degree, octave=1), 0.36 - 0.06 * n, 4.0)
            audio.add(
                track,
                audio.pan(note, -0.3 + 0.3 * n),
                start + 0.05 + 0.07 * n,
                circular=False,
            )
    for when, rank, size in events:
        degree = 3 + rank
        note = audio.bell(scale.hz(degree), round(0.16 + 0.2 * size, 2), 3.0)
        side = 0.45 if rank % 2 else -0.45
        audio.add(track, audio.pan(note, side), when, circular=False)
    for when, rank, size in sweep_events[::2]:
        note = audio.bell(scale.hz(3 + rank, octave=1), round(0.1 + 0.1 * size, 2))
        audio.add(track, audio.pan(note, 0.6 * np.sin(rank)), when, circular=False)
    home = audio.bell(scale.hz(0, octave=1), 0.4, 4.0)
    audio.add(track, home, SWEEP[1], circular=False)
    track = audio.lowpass(track, 6500.0, circular=False)
    track = audio.delay(track, 0.42, feedback=0.3, wet=0.14, circular=False)
    track = audio.reverb(track, rng, rt60=5.0, wet=0.45, tone=4200.0, circular=False)
    logger.info(
        f"Soundtrack: {len(events)} branch bells, {len(sweep_events)} in the sweep"
    )
    return audio.master(track, loop=False)


def generate(settings: ImageProcessingSettings = None):
    """
    A snow crystal grown with Reiter's hexagonal automaton (C. Reiter, "A local cellular
    model for snow crystal growth", 2005), shown as ice glass, with the air changing
    under it. Each cell of a hexagonal grid holds a vapour level s; cells with s >= 1 are
    ice, and ice and its neighbours are "receptive". Each step, receptive cells gain
    gamma, the rest diffuse (u += alpha/2 (mean of 6 neighbours - u)), and cells beyond
    EDGE are held at the background beta. PHASES switches (beta, gamma) whenever the
    crystal reaches a radius, shifting all vapour by the change in beta: flat plate ->
    branching -> plate tips -> branching. The whole run (~4,000 steps on a 641^2 grid)
    is precomputed once on the GPU (a few seconds); only the step at which every cell
    froze is kept.

    Every frame is then a pure function of t. The crystal at video time t is the set of
    cells with freeze <= S(t), where S maps time to steps so that the radius eases out
    through the GROWTH knots to the final size at T_GROW. The freeze map is sampled per pixel with
    grid_sample (axial hex coordinates are linear in screen coordinates, under a camera
    that zooms out as the flake grows and turns it slowly). (S - freeze) / |grad freeze|
    is the distance to the growing edge in pixels: it gives anti-aliased edges, a
    bevelled thickness for normals (specular + rim light), a glow on fresh ice, and the
    tint, cyan where the ice grew flat and periwinkle where it branched. In the last
    seconds a gold outline (freeze = S_h, the crystal's edge at an earlier moment) sweeps
    out from the centre while the timeline replays. Bloom, bokeh and tone mapping on the
    GPU; text is LaTeX masks with a dark halo. Deterministic: the seed only places the
    bokeh flakes; the frames were rendered with --seed 0.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    device = select_device()

    # --- Grow the crystal, once -------------------------------------------------------
    with torch.no_grad():
        freeze, switches, log = simulate(device)
    steps, extents = log[:, 0], np.maximum.accumulate(log[:, 1])
    r1 = float(extents[-1])
    end_step = float(steps[-1])
    logger.info(
        f"Crystal: {int(end_step)} steps, radius {r1:.0f} cells, air changes at {switches}"
    )
    grid_t = np.linspace(0.0, DURATION, 3001)
    grid_r = radius_at(grid_t, r1)
    grid_s = np.interp(grid_r, extents, steps)  # step reached at each time
    grid_s[grid_t >= T_GROW] = end_step

    def step_at(t):
        return float(np.interp(t, grid_t, grid_s))

    def time_of_step(step):
        return float(np.interp(step, grid_s, grid_t))

    switch_times = [time_of_step(s) for s in switches]
    logger.info("Air changes at " + ", ".join(f"{t:.2f} s" for t in switch_times))

    # Smooth the freeze map a little (three hexagonal averages) so its level sets, the
    # crystal's outline at each step, are smooth curves rather than lattice steps.
    never = end_step * 1.25
    f = torch.where(torch.isfinite(freeze), freeze, torch.full_like(freeze, never))
    shifts = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1))
    # pinholes (single cells the vapour never reached, walled in by ice) freeze with
    # their last neighbour, so plates read as solid glass
    for _ in range(4):
        rolled = torch.stack([torch.roll(f, sh, (0, 1)) for sh in shifts])
        walled = (rolled < never).sum(0) >= 4
        latest = torch.where(rolled < never, rolled, 0.0).amax(0)
        f = torch.where(walled & (f > latest), latest + 1.0, f)
    for _ in range(3):
        f = (2 * f + sum(torch.roll(f, sh, (0, 1)) for sh in shifts)) / 8
    freeze_map = f[None, None].contiguous()
    centre = GRID // 2

    # --- Side branches, for the sound: dips in the freeze time along a row next to
    # the spine of the arm on the +x axis. Each dip is a branch crossing the row.
    row = freeze[centre:, centre + BRANCH_ROW].cpu().numpy()
    events, sweep_events = [], []
    finite = np.isfinite(row)
    row_f = np.where(finite, row, np.inf)
    dips = [
        k
        for k in range(2, len(row_f) - 2)
        if np.isfinite(row_f[k])
        and row_f[k] < row_f[k - 1]
        and row_f[k] <= row_f[k + 1]
        and row_f[k] < min(row_f[k - 2], row_f[k + 2])
    ]
    branch_steps = sorted(row_f[k] for k in dips)
    for rank, step in enumerate(branch_steps):
        when = time_of_step(step)
        size = rank / max(1, len(branch_steps) - 1)
        if 0.05 < when < DURATION - 0.5:
            events.append((when, rank % 9, 1 - 0.5 * size))
        sweep_when = SWEEP[0] + (SWEEP[1] - SWEEP[0]) * min(when / T_GROW, 1.0)
        sweep_events.append((sweep_when, rank % 9, 1 - 0.5 * size))
    logger.info(f"{len(branch_steps)} side branches along one arm")

    # --- Static layers ----------------------------------------------------------------
    ys, xs = torch.meshgrid(
        torch.arange(HEIGHT, device=device, dtype=torch.float32),
        torch.arange(WIDTH, device=device, dtype=torch.float32),
        indexing="ij",
    )
    dx, dy = xs - CX, ys - CY
    halo = torch.exp(-((dx / 600) ** 2) - ((dy / 700) ** 2))
    vertical = (ys / HEIGHT)[..., None]
    t3 = lambda v: torch.tensor(v, dtype=torch.float32, device=device)  # noqa: E731
    background = t3(BG_TOP) * (1 - 0.4 * vertical) + halo[..., None] * t3(BG_GLOW)

    # bokeh: soft out-of-focus flakes drifting down behind the crystal
    bx = rng.uniform(0, WIDTH, BOKEH)
    by = rng.uniform(0, HEIGHT, BOKEH)
    bspeed = rng.uniform(18, 55, BOKEH)  # px/s
    bsize = rng.uniform(5, 16, BOKEH)
    bgain = rng.uniform(0.04, 0.12, BOKEH)
    bphase = rng.uniform(0, 2 * np.pi, BOKEH)
    small_y, small_x = torch.meshgrid(
        torch.arange(HEIGHT // 4, device=device, dtype=torch.float32) * 4,
        torch.arange(WIDTH // 4, device=device, dtype=torch.float32) * 4,
        indexing="ij",
    )

    # timeline bar: colour by phase along x, rounded ends
    bar_t = (xs - BAR_X0) / (BAR_X1 - BAR_X0) * T_GROW  # video time at each x
    bar_dist = torch.sqrt(
        (torch.clamp(torch.maximum(BAR_X0 - xs, xs - BAR_X1), min=0)) ** 2
        + (ys - BAR_Y) ** 2
    )
    bar_mask = torch.clamp(BAR_H / 2 + 0.5 - bar_dist, 0, 1)
    phase_idx = torch.zeros_like(xs, dtype=torch.long)
    for st in switch_times:
        phase_idx += (bar_t >= st).long()
    flat_t = t3(np.array(FLAT, np.float32))[phase_idx]
    tint_bar = flat_t[..., None] * t3(FLAT_TINT) + (1 - flat_t[..., None]) * t3(
        BRANCH_TINT
    )
    # gaps between phases
    for st in switch_times:
        gx = BAR_X0 + st / T_GROW * (BAR_X1 - BAR_X0)
        bar_mask = bar_mask * torch.clamp((torch.abs(xs - gx) - 1.5), 0, 1)

    # tint of the ice by the phase it grew in (a lookup over freeze steps)
    lut_steps = torch.linspace(0, never, 2048, device=device)
    flat_lut = torch.zeros(2048, device=device)
    edges = [0.0, *switches, never * 2]
    for k, is_flat in enumerate(FLAT):
        inside = (lut_steps >= edges[k]) & (lut_steps < edges[k + 1])
        flat_lut[inside] = float(is_flat)
    flat_lut = tf.conv1d(
        flat_lut[None, None], torch.ones(1, 1, 9, device=device) / 9, padding=4
    )[0, 0]

    # --- Text, built once ---------------------------------------------------------------
    def tex(words):
        return "$\\mathrm{" + words.replace(" ", "\\ ").replace(",", "{,}") + "}$"

    def lines(words, size):
        return [latex_mask(tex(w), size) for w in words]

    texts = {
        "change": (
            lines(["The air changes{,} and", "all six arms change at once"], 58),
            TOP_Y,
        ),
        "same": (lines(["Same air{,} same moment{,}", "same shape"], 58), TOP_Y),
        "diary": (lines(["Its whole fall is", "written in the ice"], 58), TOP_Y),
        "label": (lines(["the air it falls through"], 52), LABEL_Y),
    }
    text_alpha = {
        "change": lambda t: _window(t, 3.15, 7.7),
        "same": lambda t: _window(t, 7.95, 11.0),
        "diary": lambda t: _window(t, 11.3, DURATION - 0.3),
        "label": lambda t: _window(t, 0.25, DURATION - 0.3),
    }
    flat_word = latex_mask(tex("flat"), 52)
    branch_word = latex_mask(tex("branching"), 52)
    gap = 70
    total = flat_word.shape[1] + gap + branch_word.shape[1]
    legend_x0 = int(CX - total / 2)

    def text_layers(t):
        """(white text alpha, cyan word alpha, periwinkle word alpha) as numpy maps."""
        white = np.zeros((HEIGHT, WIDTH, 1), np.float32)
        for key, (masks, top) in texts.items():
            a = text_alpha[key](t)
            if a <= 0.002:
                continue
            y = top
            for m in masks:
                blit_mask(white, m, int(CX), int(y), (1.0,), a, "centre")
                y += int(m.shape[0] * 1.22) + 6
        words = np.zeros((HEIGHT, WIDTH, 2), np.float32)
        a = _window(t, 0.25, DURATION - 0.3)
        blit_mask(words[..., :1], flat_word, legend_x0, LEGEND_Y, (1.0,), a)
        blit_mask(
            words[..., 1:],
            branch_word,
            legend_x0 + flat_word.shape[1] + gap,
            LEGEND_Y,
            (1.0,),
            a,
        )
        return white, words

    text_rgb = t3(TEXT)
    flat_rgb, branch_rgb, gold_rgb = t3(FLAT_TINT), t3(BRANCH_TINT), t3(GOLD)
    scale_n = 2.0 / (GRID - 1)

    def camera(t):
        r = radius_at(t, r1)
        u = (r - GROWTH[0][1]) / (r1 - GROWTH[0][1])
        screen_r = SCREEN_R0 + (SCREEN_R1 - SCREEN_R0) * u**0.8
        theta = TURN[0] + (TURN[1] - TURN[0]) * float(smoothstep(t / DURATION))
        return screen_r / r, theta

    def render(frame: int):
        t = DURATION * frame / (FRAME_COUNT - 1)
        step = step_at(t)
        zoom, theta = camera(t)
        white_np, words_np = text_layers(t)
        with torch.no_grad():
            # screen -> world (cells) -> axial (i, j) -> grid_sample coordinates
            c, s_ = np.cos(theta), np.sin(theta)
            wx = (c * dx + s_ * dy) / zoom
            wy = (-s_ * dx + c * dy) / zoom
            aj = wy / (3**0.5 / 2)
            ai = wx - 0.5 * aj
            grid = torch.stack([aj * scale_n, ai * scale_n], -1)[None]
            fr = tf.grid_sample(
                freeze_map,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )[0, 0]
            fpad = tf.pad(fr[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            gx = 0.5 * (fpad[1:-1, 2:] - fpad[1:-1, :-2])
            gy = 0.5 * (fpad[2:, 1:-1] - fpad[:-2, 1:-1])
            gmag = torch.sqrt(gx * gx + gy * gy).clamp(min=1e-3)
            age_steps = step - fr
            d = age_steps / gmag  # px inside the growing edge
            cover = torch.clamp(d + 0.5, 0, 1)
            inside = torch.clamp(d, min=0)
            bevel = 1 - torch.exp(-inside / BEVEL)
            # older ice is thicker: a low pyramid, ridged where the growth directions
            # meet (the corners of the plate, the spines of the arms)
            age = torch.clamp(age_steps / (0.6 * step + 60.0), 0, 1)
            h = (HEIGHT_GAIN * bevel * (0.35 + 0.65 * age) + RIDGE * age) * cover
            hpad = tf.pad(h[None, None], (1, 1, 1, 1), mode="replicate")[0, 0]
            hx = 0.5 * (hpad[1:-1, 2:] - hpad[1:-1, :-2])
            hy = 0.5 * (hpad[2:, 1:-1] - hpad[:-2, 1:-1])
            norm = torch.rsqrt(hx * hx + hy * hy + 1)
            nx, ny, nz = -hx * norm, -hy * norm, norm
            phi = 2.4 + 0.22 * t + 1.6 * float(smoothstep((t - 9.5) / 5.5))
            lx, ly, lz = 0.62 * np.cos(phi), 0.62 * np.sin(phi), 0.48
            ndotl = torch.clamp(nx * lx + ny * ly + nz * lz, min=0)
            hlen = np.sqrt(lx**2 + ly**2 + (lz + 1) ** 2)
            ndoth = torch.clamp((nx * lx + ny * ly + nz * (lz + 1)) / hlen, min=0)
            spec = 2.2 * ndoth**90 + 0.25 * ndoth**10
            fresnel = (1 - nz) ** 1.2
            edge = torch.exp(-inside / 1.6) * cover

            idx = (fr / never * 2047).clamp(0, 2047).long()
            flatness = flat_lut[idx][..., None]
            tint = flatness * flat_rgb + (1 - flatness) * branch_rgb
            rate = (step_at(t + 0.05) - step_at(max(t - 0.05, 0))) / 0.1
            front_s = rate * FRONT_TIME
            # fresh ice glows: near the edge and grown in the last FRONT_TIME seconds
            front = (
                cover
                * torch.exp(-inside / 10.0)
                * torch.exp(-age_steps.clamp(min=0) / max(front_s, 1.0))
            )
            if t >= T_GROW + 0.4:
                front = front * 0.0
            ice = tint * (0.07 + 0.16 * age + 0.30 * ndotl * bevel)[..., None]
            ice = ice + tint * (1.6 * fresnel + 0.9 * edge)[..., None]
            ice = ice + spec[..., None] * 1.0
            ice = ice + front[..., None] * (0.55 * tint + 0.9)
            light = ice * cover[..., None]

            # the diary: the crystal's outline at an earlier moment, in gold
            sweep = float(np.clip((t - SWEEP[0]) / (SWEEP[1] - SWEEP[0]), 0, 1))
            replay = sweep * T_GROW  # the growth time the diary has replayed to
            sweep_on = _window(t, SWEEP[0] - 0.1, SWEEP[1] + 0.35, 0.3)
            if sweep_on > 0:
                s_h = step_at(replay)
                px = (fr - s_h) / gmag  # px from the crystal's edge at that moment
                ring = torch.exp(-((px / 3.2) ** 2)) * cover
                past = torch.sigmoid(-px / 2.0) * cover  # the ice grown before then
                light = light + sweep_on * (
                    2.6 * ring[..., None] * gold_rgb + 0.10 * past[..., None] * gold_rgb
                )

            # timeline: lit up to the present, a glowing head
            if t < SWEEP[0] - 0.1:
                head_t = min(t, T_GROW)
                head_rgb, head_gain = None, 1.0
            else:
                head_t = replay
                head_rgb, head_gain = gold_rgb, sweep_on
            bar_a = _window(t, 0.25, DURATION - 0.3)
            lit = torch.where(bar_t <= head_t, 1.0, 0.22)
            bar = bar_mask[..., None] * tint_bar * (lit * 0.9 * bar_a)[..., None]
            hx_px = BAR_X0 + head_t / T_GROW * (BAR_X1 - BAR_X0)
            dot = torch.exp(-(((xs - hx_px) ** 2 + (ys - BAR_Y) ** 2) / 60.0))
            if head_rgb is None:
                cur = flat_lut[min(2047, int(step_at(head_t) / never * 2047))]
                head_rgb = cur * flat_rgb + (1 - cur) * branch_rgb
                head_rgb = 0.6 * head_rgb + 0.6
            light = light + bar + (2.2 * bar_a * head_gain) * dot[..., None] * head_rgb

            # bokeh
            yy = (by + bspeed * t) % (HEIGHT + 80) - 40
            xx = bx + 14 * np.sin(0.4 * t + bphase)
            bok = torch.zeros_like(small_x)
            for k in range(BOKEH):
                bok += bgain[k] * torch.exp(
                    -((small_x - xx[k]) ** 2 + (small_y - yy[k]) ** 2) / bsize[k] ** 2
                )
            bok = tf.interpolate(
                bok[None, None],
                size=(HEIGHT, WIDTH),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            light = light + bok[..., None] * t3([0.45, 0.6, 1.0]) * (
                1 - cover[..., None]
            )

            bloom = (
                0.40 * wide_blur(light, 5.0, 2)
                + 0.30 * wide_blur(light, 22.0, 4)
                + 0.22 * wide_blur(light, 70.0, 8)
            )
            white = torch.from_numpy(white_np).to(device)
            words = torch.from_numpy(words_np).to(device)
            ink = white + words.sum(-1, keepdim=True)
            shadow = (
                3.2 * wide_blur(ink, 14.0, 2) + 2.2 * wide_blur(ink, 46.0, 8)
            ).clamp(0, 1)
            glyphs = (
                white * text_rgb
                + words[..., :1] * (1.4 * flat_rgb + 0.4)
                + words[..., 1:] * (1.4 * branch_rgb + 0.4)
            )
            image = (background + light + bloom) * (1 - SHADOW * shadow) + glyphs
            image = 1.0 - torch.exp(-EXPOSURE * image)
            fade = 1 - float(smoothstep((t - (DURATION - FADE_OUT)) / FADE_OUT))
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
    track = soundtrack(events, switch_times, sweep_events, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def _window(t, start, end, ramp=0.4):
    """0 -> 1 over `ramp` s from `start`, 1 -> 0 over `ramp` s before `end`."""
    return float(
        smoothstep((t - start) / ramp) * (1 - smoothstep((t - end + ramp) / ramp))
    )


if __name__ == "__main__":
    generate()
