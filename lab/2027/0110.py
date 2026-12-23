"""
It Stops After 47,176,870 Steps

A Turing machine with just 5 states reads and writes 0s and 1s on an endless tape. Run it
on a blank tape and it works for 47,176,870 steps, leaving 4,098 ones, and then it stops.
Each row of this picture is the tape at one moment, time running down, every cell a bead
of glass: the zoom out goes from the first step to the last.

Tibor Radó asked in 1962: of all machines with n states that stop, which runs longest? That
record is the Busy Beaver number BB(n). It is 1, 6, 21 and 107 steps for 1 to 4 states. This
machine, found by Heiner Marxen and Jürgen Buntrock in 1989, was the 5-state champion for 35
years, but nobody could rule out a longer one. In 2024 the bbchallenge collaboration settled
it: BB(5) = 47,176,870, a proof checked by computer in Coq. BB(6) is still unknown.

Listen: a vibraphone strikes each time the machine wipes out its block of ones and starts a
bigger round, over a drifting pad that finally settles when the machine halts.

Made with Python, NumPy, Numba & PyTorch. Sound synthesized in NumPy.
#busybeaver #turingmachine #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
import torch
from loguru import logger
from numba import njit

from common import audio
from common.gpu import gaussian_kernel, blur, select_device, wide_blur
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
HOOK = "A machine with 5 states.\nWill it ever stop?"
HOOK_Y = 236
HOOK_COLOUR = "#eaf6ff"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 5.36  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The machine: Marxen & Buntrock's 5-state champion, 1RB1LC_1RC1RB_1RD0LE_1LA1LD_1RZ0LA
# rows: states A..E; columns: symbol read. HALT_STATE ends the run.
WRITE = np.array([[1, 1], [1, 1], [1, 0], [1, 1], [1, 0]], np.int8)
MOVE = np.array([[1, -1], [1, 1], [1, -1], [-1, -1], [1, -1]], np.int8)
NEXT = np.array([[1, 2], [2, 1], [3, 4], [0, 3], [5, 0]], np.int8)
HALT_STATE = 5
STEPS = 47_176_870  # checked when the data is built
ONES = 4_098
TAPE = 16_384  # cells simulated; the run visits cells -12243 .. 45
ORIGIN = 14_000  # tape index of cell 0
SAMPLES = 2048  # snapshots per octave of time
OCTAVES = 27  # octave j holds times floor(2^j k / SAMPLES), k = 0..SAMPLES

# --- Timeline (s) ---------------------------------------------------------------------
S_START = 2.0  # steps already run at frame 0 (the head is moving at frame 0)
HALT_AT = 5.0  # the counter reaches STEPS here
V_START = 1.4  # d ln(steps)/ds at frame 0: ~3 steps a second
LAND = 0.9  # s over which the log-speed eases into the halt
TEXT_A = (5.45, 9.55)  # "no 5-state machine runs longer"
TEXT_B = (9.75, 14.35)  # the BB(n) ladder
TABLE = (5.9, 14.35)  # the whole program, in the empty corner
FADE_OUT = 0.4

# --- Layout (px) ------------------------------------------------------------------------
X0, X1 = 46, WIDTH - 46  # the diagram's box
Y0, Y1 = 560, 1700
MAX_CELL = 96.0  # px per cell (and per step) while the diagram is small
PUSH, PUSH_AT = 0.1, (5.8, 14.6)  # a slow push-in on the finished diagram
COUNTER_Y = 424
COUNTER_H = 64
BAND_Y = 246  # the two lines of text after the hook

# --- Look: dark glass -----------------------------------------------------------------
BG = np.array([0.004, 0.006, 0.016])
GLASS_ONE = np.array([0.10, 0.42, 0.70])  # a cell holding 1, emission (linear RGB)
GLASS_MIX = np.array([0.30, 0.10, 0.62])  # half ones (the 1010 stripes), violet
RIM = np.array([0.45, 0.95, 1.6])
SPEC = np.array([1.5, 1.6, 1.8])
GOLD = np.array([2.4, 1.3, 0.35])
TEXT = np.array([1.75, 1.85, 2.0])
TEXT_GOLD = np.array([2.3, 1.55, 0.6])
SHADOW = 0.94
GPU_WORKERS = 3  # the GPU is shared; keep this modest

# --- Sound --------------------------------------------------------------------------
ROOT = 50  # D3; D lydian
STYLE = "vibraphone over a pad"


@njit(cache=True)
def _run_to_halt(write, move, nxt, tape_len, origin, halt):
    """Steps, ones, lowest and highest cell of the run from a blank tape."""
    tape = np.zeros(tape_len, np.int8)
    p, state, n, lo, hi = origin, 0, 0, origin, origin
    while state != halt:
        v = tape[p]
        tape[p] = write[state, v]
        d = move[state, v]
        state = nxt[state, v]
        p += d
        n += 1
        lo = min(lo, p)
        hi = max(hi, p)
    return n, tape.sum(), lo - origin, hi - origin


@njit(cache=True)
def _snapshots(times, lo, hi, write, move, nxt, tape_len, origin, halt):
    """
    The tape cells lo..hi after times[k] steps (times sorted), with the head's cell, the
    state, and the lowest / highest cell visited so far.
    """
    tape = np.zeros(tape_len, np.int8)
    p, state, n = origin, 0, 0
    vmin, vmax = origin, origin
    out = np.zeros((len(times), hi - lo + 1), np.uint8)
    heads = np.zeros(len(times), np.int64)
    states = np.zeros(len(times), np.int64)
    lows = np.zeros(len(times), np.int64)
    highs = np.zeros(len(times), np.int64)
    for k in range(len(times)):
        while n < times[k] and state != halt:
            v = tape[p]
            tape[p] = write[state, v]
            d = move[state, v]
            state = nxt[state, v]
            p += d
            n += 1
            vmin = min(vmin, p)
            vmax = max(vmax, p)
        out[k] = tape[origin + lo : origin + hi + 1]
        heads[k] = p - origin
        states[k] = state
        lows[k] = vmin - origin
        highs[k] = vmax - origin
    return out, heads, states, lows, highs


@njit(cache=True)
def _rounds(write, move, nxt, tape_len, origin, halt):
    """
    The rounds: steps at which the block of ones collapses (the count drops by more than a
    quarter of its peak), and that peak.
    """
    tape = np.zeros(tape_len, np.int8)
    p, state, n, ones, peak, r = origin, 0, 0, 0, 0, 0
    when = np.zeros(64, np.int64)
    size = np.zeros(64, np.int64)
    armed = True
    while state != halt:
        v = tape[p]
        w = write[state, v]
        ones += w - v
        tape[p] = w
        d = move[state, v]
        state = nxt[state, v]
        p += d
        n += 1
        if ones > peak:
            peak = ones
            armed = True
        if armed and peak - ones >= 8 and peak - ones > 0.25 * peak:
            when[r] = n
            size[r] = peak
            r += 1
            armed = False
            peak = ones
        elif not armed and ones < peak:
            peak = ones
    return when[:r], size[:r]


def machine():
    """Run the champion once and check the facts shown on screen."""
    args = (WRITE, MOVE, NEXT, TAPE, ORIGIN, HALT_STATE)
    steps, ones, lo, hi = _run_to_halt(*args)
    assert steps == STEPS and ones == ONES, (steps, ones)
    logger.info(f"BB(5) champion: {steps:,} steps, {ones:,} ones, cells {lo}..{hi}")
    octaves = []
    for j in range(OCTAVES):
        span = 2**j
        times = np.minimum(
            (span * np.arange(SAMPLES + 1, dtype=np.int64)) // SAMPLES, STEPS
        )
        # the window: every cell visited before time min(span, STEPS)
        _, _, _, lows, highs = _snapshots(
            times[-1:], 0, 0, *args
        )  # cheap pass for the bounds
        a, b = int(lows[0]), int(highs[0])
        tape, heads, states, lows, highs = _snapshots(times, a, b, *args)
        octaves.append(
            dict(
                span=span,
                lo=a,
                tape=tape,
                heads=heads,
                states=states,
                lows=lows,
                highs=highs,
            )
        )
    rounds, sizes = _rounds(*args)
    return octaves, rounds, sizes, lo, hi


def step_profile():
    """
    ln(steps) as a function of video time on a fixed grid: log-speed V_START at frame 0,
    accelerating, then easing over LAND into the halt at HALT_AT.
    """
    s = np.linspace(0.0, HALT_AT, 20001)
    accel = smoothstep(s / 1.6)
    land = 1.0 - 0.85 * smoothstep((s - (HALT_AT - LAND)) / LAND)

    def integral(speed):
        return np.concatenate(
            [[0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(s))]
        )

    base = integral(V_START * land)
    extra = integral(accel * land)
    need = np.log(STEPS / S_START)
    gain = (need - base[-1]) / extra[-1]
    return s, np.log(S_START) + base + gain * extra


def digit_masks(size):
    """Masks of 0..9 in Computer Modern, each centred in an equal-width cell, then a
    comma in a narrow cell; all on one baseline."""
    row = latex_mask(r"$0\,1\,2\,3\,4\,5\,6\,7\,8\,9\,{,}$", size)
    ink = row.max(0) > 0.02
    edges = np.flatnonzero(np.diff(ink.astype(int)))
    starts, ends = edges[0::2] + 1, edges[1::2] + 1
    cell = int(0.52 * size) + 4
    digits = []
    for a, b in zip(starts, ends):
        glyph = row[:, a:b]
        width = cell if len(digits) < 10 else glyph.shape[1] + 8
        box = np.zeros((row.shape[0], width), np.float32)
        x = (width - glyph.shape[1]) // 2
        box[:, x : x + glyph.shape[1]] = glyph
        digits.append(box)
    assert len(digits) == 11, len(digits)
    return digits


def generate(settings: ImageProcessingSettings = None):
    """
    The 5-state Busy Beaver champion (Marxen & Buntrock 1989; BB(5) = 47,176,870 proved
    by bbchallenge in 2024, in Coq) as a space-time diagram of glass, one-shot.

    Data: the machine is simulated with numba (machine(), which asserts the halt at
    47,176,870 steps with 4,098 ones). For octave j = 0..26 it keeps SAMPLES + 1 tape
    snapshots at times floor(2^j k / SAMPLES) over the cells visited by then, plus the
    head cell, the state and the visited range (~70 MB of uint8 on the GPU). A frame at
    n steps reads the smallest octave with 2^j >= n, so every frame is a pure function
    of t (exact step rows while n <= 2048).

    Time: n(s) = exp(L(s)), L from step_profile: log-speed V_START at frame 0 (the head
    moves visibly from frame 0), accelerating, easing over LAND into the halt at
    HALT_AT = 5 s; then the finished diagram rests while text explains it. Camera: the
    diagram is rows 0..n (time down) by the visited cells, fitted to the box X0..X1,
    Y0..Y1 with at most MAX_CELL px per cell/step (so it starts as a few big glass beads
    and grows); the visited range is smoothed on a fixed grid (a running max over
    0.15 s of the future, then a Gaussian) so the zoom never jumps.

    Pixels (torch, GPU): each pixel row takes the nearest snapshot row; each column is the
    box average of the tape over the pixel's footprint, from cumulative sums (exact
    anti-aliasing at any zoom). The value field (1s = cyan glass, the 1010 stripes =
    violet) is lit as glass: a height field from two blurs (plus a bevel per cell when
    cells are big), its normals give a sweeping specular and a fresnel rim, then a
    three-scale bloom and 1 - exp(-x) tone map. The head's recent path is a gold trail
    (with the state letter in each big cell), the halt a gold flash. Text: LaTeX masks
    with a soft dark halo. render_frames on GPU_WORKERS threads.

    Sound: `soundtrack`, from the same run: a vibraphone note at each round (the block
    of ones collapsing, steps from _rounds, mapped through n(s)), climbing D lydian;
    a pad drifting through whole-tone chords that resolves to D major with a low choir
    at the halt. The posted video is `--seed 0` (nothing here is random but the
    soundtrack's humanising and reverb, from settings.audio_rng).
    """
    settings = settings or ImageProcessingSettings(1)

    octaves, rounds, sizes, cell_lo, cell_hi = machine()
    grid_s, grid_L = step_profile()

    def steps_at(s):
        if s >= HALT_AT:
            return float(STEPS)
        return float(np.exp(np.interp(s, grid_s, grid_L)))

    # --- the camera's cell window, on a fixed time grid -------------------------------
    def octave_for(n):
        j = int(np.clip(np.ceil(np.log2(max(n, 1.0))), 0, OCTAVES - 1))
        return j

    def window_raw(n):
        o = octaves[octave_for(n)]
        k = int(min(round(n * SAMPLES / o["span"]), SAMPLES))
        return float(o["lows"][k]), float(o["highs"][k]) + 1.0

    cam_s = np.linspace(0.0, DURATION, 3001)
    raw = np.array([window_raw(steps_at(s)) for s in cam_s])
    ahead = int(0.15 / (cam_s[1] - cam_s[0]))
    lo_c = np.array([raw[i : i + ahead + 1, 0].min() for i in range(len(cam_s))])
    hi_c = np.array([raw[i : i + ahead + 1, 1].max() for i in range(len(cam_s))])
    sig = 0.05 / (cam_s[1] - cam_s[0])
    lo_c = cv2.GaussianBlur(
        lo_c[:, None], (1, 0), sig, borderType=cv2.BORDER_REPLICATE
    )[:, 0]
    hi_c = cv2.GaussianBlur(
        hi_c[:, None], (1, 0), sig, borderType=cv2.BORDER_REPLICATE
    )[:, 0]

    # --- text, built once -----------------------------------------------------------
    digits = digit_masks(150)
    # "steps" set after a 0 so it sits on the digits' baseline; the 0 is cut away
    steps_word = latex_mask(r"$0\ \mathrm{steps}$", 150)
    ink = steps_word.max(0) > 0.02
    zero_end = np.flatnonzero(np.diff(ink.astype(int)))[1] + 1
    steps_word = steps_word[:, zero_end:]
    rows = max(steps_word.shape[0], digits[0].shape[0])  # descenders: p and comma
    steps_word = np.pad(steps_word, ((0, rows - steps_word.shape[0]), (0, 0)))
    digits = [np.pad(d, ((0, rows - d.shape[0]), (0, 0))) for d in digits]
    comma = digits.pop()

    def number_mask(n, height):
        parts = []
        text = f"{n}"
        for i, d in enumerate(text):
            if i and (len(text) - i) % 3 == 0:
                parts.append(comma)
            parts.append(digits[int(d)])
        parts.append(steps_word)
        mask = np.hstack(parts)
        scale = height / mask.shape[0]
        return cv2.resize(
            mask, (int(mask.shape[1] * scale), height), interpolation=cv2.INTER_AREA
        )

    lines_a = [
        latex_mask(
            r"$\mathrm{No\ 5\text{-}state\ machine\ that\ stops\ runs\ longer}$", 46
        ),
        latex_mask(r"$\mathrm{proved\ in\ 2024{,}\ checked\ by\ computer}$", 42),
    ]
    lines_b = [
        latex_mask(
            r"$\mathrm{BB}(n):\ \ 1{,}\ \ 6{,}\ \ 21{,}\ \ 107{,}\ \ 47{,}176{,}870{,}\ \ ?$",
            50,
        ),
        latex_mask(r"$\mathrm{BB}(6)\ \mathrm{is\ still\ unknown}$", 42),
    ]
    halt_mask = latex_mask(r"$\mathrm{HALT}$", 46)
    letters = [latex_mask(rf"$\mathrm{{{c}}}$", 34) for c in "ABCDE"]
    table_title = latex_mask(r"$\mathrm{the\ whole\ program:}$", 38)
    names = "ABCDE"

    def rule(state, symbol):
        if NEXT[state, symbol] == HALT_STATE:
            return r"\mathrm{halt}"
        move = "R" if MOVE[state, symbol] > 0 else "L"
        return rf"{WRITE[state, symbol]}\mathrm{{{move}{names[NEXT[state, symbol]]}}}"

    table_rows = [
        latex_mask(rf"$\mathrm{{{names[q]}}}:\quad {rule(q, 0)}\quad {rule(q, 1)}$", 38)
        for q in range(5)
    ]

    # --- GPU state --------------------------------------------------------------------
    device = select_device()
    for o in octaves:
        o["tape_t"] = torch.tensor(o["tape"], device=device)
        o["heads_t"] = torch.tensor(o["heads"], device=device, dtype=torch.float32)
    rows_, cols_ = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    haze = np.exp(-(((cols_ - WIDTH / 2) / 700) ** 2) - ((rows_ - 1150) / 900) ** 2)
    background_t = torch.tensor(
        BG[None, None, :] * (0.6 + 0.8 * haze[..., None]),
        dtype=torch.float32,
        device=device,
    )
    ys_t = torch.arange(HEIGHT, device=device, dtype=torch.float32) + 0.5
    xs_t = torch.arange(WIDTH, device=device, dtype=torch.float32) + 0.5
    k_fine = gaussian_kernel(1.6, device)
    c = lambda v: torch.tensor(v, dtype=torch.float32, device=device)  # noqa: E731
    glass_one, glass_mix, rim_c, spec_c, gold_c = map(
        c, (GLASS_ONE, GLASS_MIX, RIM, SPEC, GOLD)
    )
    text_c, text_gold_c = c(TEXT), c(TEXT_GOLD)

    def camera(s, n):
        lo = float(np.interp(s, cam_s, lo_c)) - 0.35
        hi = float(np.interp(s, cam_s, hi_c)) + 0.35
        push = 1.0 + PUSH * float(
            smoothstep((s - PUSH_AT[0]) / (PUSH_AT[1] - PUSH_AT[0]))
        )
        sx = min(MAX_CELL, (X1 - X0) / (hi - lo)) * push
        sy = min(MAX_CELL, (Y1 - Y0) / (n + 1.0)) * push
        return lo, hi, sx, sy

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)
        n = steps_at(s)
        lo, hi, sx, sy = camera(s, n)
        xc = 0.5 * (X0 + X1)
        cmid = 0.5 * (lo + hi)
        yc = 0.5 * (Y0 + Y1)
        tmid = 0.5 * (np.floor(n + 1e-9) + 1.0)  # the diagram is centred in its box
        j = octave_for(n)
        o = octaves[j]
        span = o["span"]
        n_int = int(np.floor(n + 1e-9))

        with torch.no_grad():
            # rows: time of each pixel row (row r covers Y0 + r sy .. Y0 + (r+1) sy)
            t_f = tmid + (ys_t - yc) / sy
            row_ok = (t_f >= 0) & (t_f < n_int + 1)
            t_i = torch.clamp(torch.floor(t_f), 0, n_int)
            k = torch.clamp(torch.round(t_i * SAMPLES / span), 0, SAMPLES).long()
            uk, inv = torch.unique(k, return_inverse=True)
            tape = o["tape_t"][uk].float()  # (R, w)
            w = tape.shape[1]
            cum = torch.zeros((tape.shape[0], w + 1), device=device)
            cum[:, 1:] = torch.cumsum(tape, 1)
            # columns: the pixel's footprint in cells, relative to the octave's window
            c_f = cmid + (xs_t - xc) / sx - o["lo"]
            half = 0.5 / sx

            def cdf(u):
                u = torch.clamp(u, 0, w - 1e-4)
                i = torch.floor(u).long().clamp(0, w - 1)
                return cum[:, i] + (u - i)[None, :] * tape[:, i]

            dens = (cdf(c_f + half) - cdf(c_f - half)) / (2 * half)  # (R, W)
            V = dens[inv] * row_ok[:, None]  # (H, W)
            col_ok = (c_f >= 0) & (c_f <= w)
            V = V * col_ok[None, :]

            # bevelled cells while the cells are big
            tile = float(smoothstep((min(sx, sy) - 5.0) / 14.0))
            fx = torch.frac(c_f + o["lo"])[None, :]
            fy = torch.frac(t_f)[:, None]
            edge = torch.minimum(
                torch.minimum(fx, 1 - fx) * sx, torch.minimum(fy, 1 - fy) * sy
            )
            bevel = torch.clamp(edge / 7.0, 0, 1)
            gap = torch.clamp((edge - 1.5) / 1.5, 0, 1)
            Vt = V * (1 - tile + tile * gap)
            H = (
                3.0 * blur(Vt[..., None], k_fine)[..., 0]
                + 14.0 * wide_blur(V[..., None], 16.0, 4)[..., 0]
                + tile * 5.0 * V * bevel
            )
            gx = torch.zeros_like(H)
            gy = torch.zeros_like(H)
            gx[:, 1:-1] = 0.5 * (H[:, 2:] - H[:, :-2])
            gy[1:-1, :] = 0.5 * (H[2:, :] - H[:-2, :])
            norm = torch.rsqrt(gx * gx + gy * gy + 1.0)
            nx, ny, nz = -gx * norm, -gy * norm, norm
            phi = 2.4 + 0.22 * s  # the light sweeps slowly across the glass
            lx, ly, lz = 0.55 * np.cos(phi), -0.55 * np.sin(phi), 0.83
            hx, hy, hz = lx, ly, lz + 1.0
            hn = 1.0 / np.sqrt(hx * hx + hy * hy + hz * hz)
            ndh = torch.clamp(nx * hx * hn + ny * hy * hn + nz * hz * hn, 0, 1)
            body = blur(V[..., None], k_fine)[..., 0]
            spec = ndh**60 * body
            fres = (1 - nz) ** 1.5 * body

            ones = torch.clamp(2 * V - 1, 0, 1)[..., None]
            mix = (1 - torch.abs(2 * V - 1))[..., None]
            light = (
                (ones * glass_one + mix * glass_mix) * (0.55 + 0.45 * tile)
                + fres[..., None] * rim_c * 2.2
                + spec[..., None] * spec_c * 1.1
            )
            # faint empty slots while cells are big
            if tile > 0:
                rows_in = (t_f >= 0) & (t_f < n_int + 1)
                slot = (1 - torch.clamp((edge - 0.8) / 1.2, 0, 1)) * rows_in[:, None]
                slot = slot * col_ok[None, :]
                light = light + (tile * 0.05 * slot)[..., None] * rim_c

            # the head's recent path, gold
            heads = o["heads_t"][k]  # (H,)
            hx_px = xc + (heads + 0.5 - cmid) * sx
            age = (n - t_i) / (0.012 * n + 2.5)
            fade_trail = 1 - float(smoothstep((s - HALT_AT) / 1.2))
            recent = torch.exp(-age) * row_ok * fade_trail
            sig_x = max(1.3, 0.32 * sx)
            trail = torch.exp(-(((xs_t[None, :] - hx_px[:, None]) / sig_x) ** 2))
            light = light + (trail * recent[:, None])[..., None] * gold_c * (
                0.6 + 0.4 * tile
            )
            # the head now: a spark at the bottom row; the halt flash
            o_head = float(o["heads"][min(round(n * SAMPLES / span), SAMPLES)])
            px = xc + (o_head + 0.5 - cmid) * sx
            py = yc + (n_int + 0.5 - tmid) * sy
            r2 = (xs_t[None, :] - px) ** 2 + (ys_t[:, None] - py) ** 2
            spark = torch.exp(-r2 / (2 * max(6.0, 0.3 * sx) ** 2)) * 1.6 * fade_trail
            since = s - HALT_AT
            if since > 0:
                flash = np.exp(-since / 0.3) * 1.3
                radius = 24 + 300 * (1 - np.exp(-since / 0.4))
                spark = spark + flash * torch.exp(-r2 / (2 * radius**2))
                ring = np.exp(-since / 0.6) * 0.8
                spark = spark + ring * torch.exp(
                    -((torch.sqrt(r2) - radius) ** 2) / (2 * 14.0**2)
                )
            light = light + spark[..., None] * gold_c

            # --- text layer ---------------------------------------------------------
            text = np.zeros((HEIGHT, WIDTH), np.float32)
            gold_text = np.zeros((HEIGHT, WIDTH), np.float32)

            def put(layer, mask, x, y, alpha, anchor="centre"):
                if alpha > 0.002:
                    blit_mask(
                        layer[..., None], mask, int(x), int(y), (1.0,), alpha, anchor
                    )

            fade = lambda a, b, ramp=0.4: float(  # noqa: E731
                smoothstep((s - a) / ramp) * (1 - smoothstep((s - b) / ramp))
            )
            halted = float(smoothstep((s - HALT_AT) / 0.25))
            count = number_mask(min(int(np.floor(n)), STEPS), COUNTER_H)
            put(text, count, WIDTH / 2, COUNTER_Y, 1 - halted)
            put(gold_text, count, WIDTH / 2, COUNTER_Y, halted)
            put(gold_text, halt_mask, px + 30, py - 70, fade(HALT_AT, 7.6), "left")
            put(text, lines_a[0], WIDTH / 2, BAND_Y, fade(*TEXT_A))
            put(text, lines_a[1], WIDTH / 2, BAND_Y + 70, fade(*TEXT_A))
            put(text, lines_b[0], WIDTH / 2, BAND_Y, fade(*TEXT_B))
            put(text, lines_b[1], WIDTH / 2, BAND_Y + 70, fade(*TEXT_B))
            ta = fade(*TABLE, 0.6)
            put(text, table_title, 80, 640, ta, "left")
            for q, m in enumerate(table_rows):
                put(text, m, 84, 712 + 54 * q, ta, "left")
            # state letters in the head's cells while cells are big
            if sx > 30 and sy > 30:
                la = float(smoothstep((min(sx, sy) - 30) / 10)) * fade_trail
                first = max(0, n_int - 40)
                for r in range(first, n_int + 1):
                    kk = min(round(r * SAMPLES / span), SAMPLES)
                    st = int(o["states"][kk])
                    if st >= 5:
                        continue
                    xh = xc + (o["heads"][kk] + 0.5 - cmid) * sx
                    yh = yc + (r + 0.5 - tmid) * sy
                    m = letters[st]
                    put(gold_text, m, xh, yh - m.shape[0] / 2, la)

            text_t = torch.tensor(text + gold_text, device=device)[..., None]
            shadow = (
                3.2 * wide_blur(text_t, 14.0, 2) + 2.2 * wide_blur(text_t, 46.0, 8)
            ).clamp(0, 1)
            bloom = (
                0.45 * wide_blur(light, 4.0, 2)
                + 0.35 * wide_blur(light, 20.0, 4)
                + 0.2 * wide_blur(light, 70.0, 8)
            )
            glyphs = (
                torch.tensor(text, device=device)[..., None] * text_c
                + torch.tensor(gold_text, device=device)[..., None] * text_gold_c
            )
            image = (background_t + light + bloom) * (1 - SHADOW * shadow) + glyphs
            image = 1.0 - torch.exp(-image)
            out = 1 - float(smoothstep((s - (DURATION - FADE_OUT)) / FADE_OUT))
            return 255.0 * image * out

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
    when = np.array([np.interp(np.log(r), grid_L, grid_s) for r in rounds], dtype=float)
    track = soundtrack(when, sizes, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(when, sizes, rng):
    """
    Ambient, one-shot, from the run itself. A pad bed drifts through whole-tone chords
    (no home) while the machine runs; each round (the block of ones collapsing, at video
    time `when`) strikes a vibraphone note, climbing D lydian, louder as the block was
    bigger. At the halt the pad resolves to D major with a low choir and a final
    vibraphone chord ringing over the rest. Sparse vibraphone echoes of the rounds'
    melody sound under the text. One-shot: circular=False, master(loop=False).
    """
    kw = dict(circular=False)
    track = audio.silence(DURATION)
    hz = lambda m: float(audio.midi_to_hz(m))  # noqa: E731
    lydian = Scale(ROOT, "lydian")

    # the bed: whole-tone drift, then home
    drift = ((0, 4, 8), (2, 6, 10), (4, 8, 12))
    bounds = (0.0, 1.7, 3.4, HALT_AT)
    for i, chord in enumerate(drift):
        start, length = bounds[i], bounds[i + 1] - bounds[i]
        for m in chord:
            audio.add(
                track,
                audio.pad(
                    hz(ROOT + m), length + 1.2, 0.16, 0.25 if i == 0 else 0.5, 1.2, 0.35
                ),
                start,
                **kw,
            )
    home = HALT_AT
    for i, m in enumerate((ROOT - 12, ROOT, ROOT + 7, ROOT + 16)):
        audio.add(
            track, audio.pad(hz(m), DURATION - home, 0.2, 0.8, 2.5, 0.3), home, **kw
        )
    for m in (ROOT, ROOT + 7):
        audio.add(
            track,
            audio.choir(hz(m), DURATION - home - 0.5, 0.22, 1.0, 2.0, "o"),
            home,
            **kw,
        )

    # the machine starts: one note on the tonic at frame 0
    audio.add(track, audio.vibraphone(lydian.hz(0, 0), 0.4, 4.0), 0.02, **kw)
    # the rounds: one vibraphone note each
    sizes = np.asarray(sizes, float)
    loud = 0.3 + 0.35 * np.log(sizes / sizes.min()) / np.log(sizes.max() / sizes.min())
    for i, (t, v) in enumerate(zip(when, loud)):
        if t >= HALT_AT - 0.02:
            continue
        degree = 2 + i
        note = audio.vibraphone(lydian.hz(degree, 0), float(np.round(v, 2)), 4.0)
        audio.add(
            track, audio.pan(note, -0.5 + 0.08 * i), t + rng.normal(0, 0.005), **kw
        )
    # the halt: a rolled D major chord
    for i, degree in enumerate((0, 2, 4, 7)):
        note = audio.vibraphone(lydian.hz(degree, 1), 0.55, 6.0)
        audio.add(track, audio.pan(note, -0.2 + 0.13 * i), home + 0.05 * i, **kw)
    # a sparse echo of the climb under the text
    for t, degree in ((7.2, 4), (8.4, 6), (10.0, 7), (11.3, 9), (12.6, 8)):
        note = audio.vibraphone(lydian.hz(degree, 0), 0.3, 4.0)
        audio.add(track, audio.pan(note, 0.3), t + rng.normal(0, 0.01), **kw)

    track = audio.highpass(track, 60.0, circular=False)
    track = audio.lowpass(track, 6000.0, circular=False)
    track = audio.delay(track, 0.42, feedback=0.3, wet=0.14, circular=False)
    track = audio.reverb(track, rng, rt60=4.5, wet=0.45, tone=3800.0, circular=False)
    logger.info(f"Soundtrack: {STYLE}, {len(when)} rounds")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
