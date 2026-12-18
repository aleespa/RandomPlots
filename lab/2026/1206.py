"""
The 9% That Never Goes Away

A square wave built from sine waves, one Fourier series term at a time. At the
top are the ingredients: sin x, then sin 3x a third as tall, sin 5x a fifth as
tall, and so on. In the middle is their sum, which straightens into a square
wave as more and more sine waves are added, up to 256 of them.

But look at the corners. Every sum overshoots the jump and rings, and the
bottom panel zooms in on the jump as the waves pile up. The ripples squeeze
closer to the corner, yet the first one never gets lower: it always overshoots
by about 9% of the jump. Add a million sine waves and it is still there. This
is the Gibbs phenomenon, and it is why sharp edges in compressed images and
audio come with a faint ring.

Listen: a pure tone grows into a square wave's hollow buzz as its overtones
join, each new one struck on a bell at its own pitch. Every time the number of
waves doubles, the loudest three ring again, and the overshoot is still there.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#gibbsphenomenon #fourierseries #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
from loguru import logger

from common import audio
from common.image_processing import ImageProcessingSettings
from common.music import STYLES
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    blit_mask,
    frame_count,
    hex_to_bgr,
    latex_mask,
    palette_lut,
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "Add infinitely many waves. This never goes away."
HOOK_Y = 520
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0
FRAME_COUNT = frame_count(DURATION)

# --- The series (a loop: build, rest, rewind) --------------------------------------
TERMS = 256  # odd harmonics k = 1, 3, ..., 511 at the peak
BUILD = 12.2  # s: terms arrive until here
REWIND = 13.9  # s: from here M falls back to 1, landing on frame 0 at DURATION
GROWTH = 2.5  # M(s) = (1 + s/τ)^GROWTH terms at time s, reaching TERMS at BUILD
TAU = BUILD / (TERMS ** (1 / GROWTH) - 1)
GIBBS = 2 / np.pi * 1.851937051982466  # (2/π) Si(π) = 1.17898: the overshoot peak

# --- Layout (px, 1x) ---------------------------------------------------------------
SS = 2  # supersampling
X_RANGE = (-0.6 * np.pi, 2.6 * np.pi)  # x shown by the fan and the sum
FORMULA_Y = 150  # top of the formula
FAN_Y, FAN_SCALE = 460, 140  # centre line and px per unit (fan spans ±178 px)
COUNTER_Y = 712
SUM_Y, SUM_SCALE = 1050, 145  # the overshoot reaches ±171 px
LENS_TOP, LENS_BOTTOM = (
    1400,
    1840,
)  # px rows of the magnified jump; it bleeds off the bottom
LENS_S = (0.3, 1.25)  # values of the sum shown in the lens
LENS_XI = (-2 * np.pi, 6 * np.pi)  # lens shows x = ξ / (2 M^ZOOM)
ZOOM = 0.6  # < 1: the zoom lags the ripples, so they squeeze towards the jump
LENS_X = (60, 1020)
MARGIN = 30  # px around the lens rows that the lens layer covers

# --- Look --------------------------------------------------------------------------
BACKGROUND = "#0a0710"
BACKDROP = ("#171026", "#06040a")  # radial: centre, corners
FAN_PALETTE = ["#4b2bb0", "#a23ac0", "#ff5e7e", "#ffb347", "#fff1b8"]
SUM_CORE, SUM_GLOW = "#fff6e6", "#ff9a5c"
GHOST = "#4a3d5c"  # the target square wave, the lens frame
OVERSHOOT = "#ff6f61"
TEXT, TEXT_DIM = "#f6efff", "#b9abcf"
GLOW_SIGMA, GLOW_GAIN = 6.0, 0.9
BLOOM_SIGMA, BLOOM_GAIN = 9.0, 0.45  # a wide second glow, blurred at 1/4 size
GRID = "#1d1629"  # faint verticals at ξ = nπ in the lens
ECHOES, ECHO_DT = 5, 0.045  # motion echoes of the sum and the lens: count, spacing (s)

# --- Sound -------------------------------------------------------------------------
ROOTS = (45, 47, 48, 50)  # MIDI fundamentals f0 to choose from (A2, B2, C3, D3)
STRUCK = 16  # the first STRUCK terms are struck on a bell as they arrive
DRONE_TOP = 7000.0  # Hz: overtones of the drone stop here
CHIME = (1, 3, 5)  # harmonics struck again whenever the term count doubles


def terms_at(s):
    """
    M(s): how many terms are in at time s (seconds), continuous, 1 .. TERMS. Grows as
    (1 + s/τ)^GROWTH until BUILD, rests at TERMS, then falls back to 1 between REWIND
    and DURATION (log M eased by a smoothstep), so M(DURATION) = M(0) and it loops.
    """
    s = np.asarray(s, float)
    build = np.minimum((1 + np.clip(s, 0.0, BUILD) / TAU) ** GROWTH, TERMS)
    back = TERMS ** (1 - smoothstep((s - REWIND) / (DURATION - REWIND)))
    return np.where(s < REWIND, build, back)


def time_of(m):
    """The inverse of `terms_at` on the build: when M first reaches m."""
    return TAU * (np.asarray(m, float) ** (1 / GROWTH) - 1)


def weights(m):
    """Weight of each term j = 0 .. TERMS-1 (k = 2j + 1) when M = m: 0 -> 1 as M passes j."""
    return smoothstep(m - np.arange(TERMS))


def soundtrack(voice, rng):
    """
    The Fourier series made audible, from the same M(s) as the picture.

    - Drone: additive synthesis of the very same partial sum, Σ w_j(s) sin(2π f0 k τ)/k
      for k = 2j + 1, with w_j(s) the weights the frames use, so the tone starts as a pure
      sine at f0, becomes a square wave's buzz, and sweeps back to the sine in the
      rewind. f0 is nudged so f0·DURATION is whole: every partial closes the loop.
      Overtones above DRONE_TOP are left out.
    - Strikes: the first STRUCK terms are struck on `voice` (a bell) at f0·k as they reach
      half weight, louder for larger amplitude 1/k, panned by k.
    - Chimes: each time M doubles from 16 to 256, harmonics CHIME (f0, 3f0, 5f0) are
      struck together; the last lands as the build finishes and rings over the rest.
    A loop: tails wrap (circular=True) and `master(loop=True)`.
    """
    f0 = float(audio.midi_to_hz(int(rng.choice(ROOTS))))
    f0 = round(f0 * DURATION) / DURATION
    sr = audio.SAMPLE_RATE
    track = audio.silence(DURATION)
    n = len(track)
    tau = np.arange(n) / sr
    m = terms_at(tau)
    drone = np.zeros(n)
    for j in range(TERMS):
        k = 2 * j + 1
        if k * f0 > DRONE_TOP:
            break
        w = smoothstep(m - j)
        drone += w * np.sin(2 * np.pi * f0 * k * tau) / k
    drone = audio.lowpass(0.4 * drone[:, None] * np.ones(2), 4500.0)
    track += drone

    for j in range(STRUCK):
        k = 2 * j + 1
        when = 0.0 if j == 0 else float(time_of(j + 0.5))
        note = voice(f0 * k, float(np.clip(0.75 / np.sqrt(k), 0.12, 0.75)))
        audio.add(track, audio.pan(note, 0.7 * np.tanh((k - 8) / 10)), when)
    doublings = [2**p for p in range(4, 9)]
    for count in doublings:
        when = float(time_of(count))
        last = count == TERMS
        for k in CHIME:
            velocity = (0.8 if last else 0.5) / np.sqrt(k)
            audio.add(track, voice(f0 * k, velocity), when)
    logger.info(
        f"Soundtrack: f0 {f0:.2f} Hz, drone up to k = {int(DRONE_TOP // f0)}, "
        f"{STRUCK} strikes, chimes at {[round(float(time_of(c)), 2) for c in doublings]} s"
    )
    track = audio.reverb(track, rng, rt60=2.6, wet=0.3, tone=5000.0)
    return audio.master(track, loop=True)


def tinted(mask, colours):
    """A text mask as a coloured float layer: `colours` is one BGR row per column."""
    return mask[..., None] * colours[None, :, :]


def blit_layer(image, layer, mask, x, y, alpha=1.0):
    """Composite a pre-coloured layer (premultiplied by `mask`) at top-left (x, y)."""
    h, w = mask.shape
    region = image[y : y + h, x : x + w]
    a = alpha * mask[..., None]
    region *= 1 - a
    region += alpha * layer


def generate(settings: ImageProcessingSettings = None):
    """
    The Gibbs phenomenon, as a loop. The Fourier series of the square wave
    sign(sin x) is (4/π) Σ sin(kx)/k over odd k. At time s the series holds
    M(s) terms (continuous; term j = 0, 1, ... has weight smoothstep(M − j), so
    each new sine grows in from flat): M = (1 + s/τ)^GROWTH from 1 at s = 0 to
    TERMS = 256 at s = BUILD, a rest, then a quick eased rewind (log M → 0)
    from REWIND to DURATION that lands exactly on frame 0. smoothstep has zero
    slope at both ends, so the seam is smooth too.

    Three panels share that one closed form. Top: every weighted term
    w_j (4/π) sin(kx)/k drawn over the same x, coloured by log k, the newest
    brighter; above it the formula, each term tinted in its curve's colour and lit
    as it joins. Middle: the partial sum, a glowing curve over the dim target
    square wave and faint red lines at ±(2/π)Si(π); a box at the jump x = 0
    marks the lens. Bottom (the lens): the sum near the jump, x = ξ / (2 M^ZOOM),
    values LENS_S. Near the jump S_M(x) → (2/π) Si(2Mx), so the ripples are 1/M
    wide; the lens zooms only as M^ZOOM (ZOOM = 0.6), so they visibly squeeze
    into the wall while the first peak stays at (2/π) Si(π) ≈ 1.179. A glowing
    dot rides that first peak (found by argmax, refined on a fine grid) with a
    live readout of its overshoot as a share of the jump of 2: 13.7% for one
    sine, settling to 8.9% and staying there. The red limit line pulses each
    time M doubles.

    Rendering: sin(kx) for every k is precomputed once on the 2x-supersampled
    column grid; each frame is a weighted sum, 256 cv2 polylines, a downsample,
    a Gaussian glow over a static radial backdrop, and text masks typeset once in
    Computer Modern (common.video.latex_mask), all a pure function of the frame
    index on the render_frames thread pool. Nothing is random: --seed does not
    change the picture. The soundtrack (`soundtrack`, Harmonic series) uses
    settings.audio_rng only to pick f0 and the reverb.
    An --audio-only tag naming a common.music style swaps the bell for its voice.
    """
    settings = settings or ImageProcessingSettings(1)
    W2, H2 = WIDTH * SS, HEIGHT * SS
    shift = 2  # cv2 fractional bits
    one = 1 << shift

    def px(v):
        return np.round(np.asarray(v) * SS * one).astype(np.int32)

    ks = 2 * np.arange(TERMS) + 1
    amps = 4 / (np.pi * ks)
    cols = (np.arange(W2) + 0.5) / SS
    xs = X_RANGE[0] + (X_RANGE[1] - X_RANGE[0]) * cols / WIDTH
    basis = np.sin(np.outer(ks, xs)).astype(np.float32)  # (TERMS, W2)
    lens_cols = np.linspace(LENS_X[0], LENS_X[1], (LENS_X[1] - LENS_X[0]) * SS)
    xi = LENS_XI[0] + (LENS_XI[1] - LENS_XI[0]) * (lens_cols - LENS_X[0]) / (
        LENS_X[1] - LENS_X[0]
    )
    dxi = xi[1] - xi[0]
    lens_scale = (LENS_BOTTOM - LENS_TOP) / (LENS_S[1] - LENS_S[0])

    def lens_y(s):
        return LENS_BOTTOM - (s - LENS_S[0]) * lens_scale

    def lens_x(v):
        return LENS_X[0] + (v - LENS_XI[0]) / (LENS_XI[1] - LENS_XI[0]) * (
            LENS_X[1] - LENS_X[0]
        )

    def screen_x(x):
        return (x - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]) * WIDTH

    lut = palette_lut(FAN_PALETTE, 1024)[:, ::-1] * 255  # BGR

    def k_colour(k):
        return lut[int(np.clip(np.log(k) / np.log(127), 0, 1) * 1023)]

    fan_colour = np.array([k_colour(k) for k in ks])
    bg = np.array(hex_to_bgr(BACKGROUND), np.float32)
    ghost = hex_to_bgr(GHOST)
    overshoot = np.array(hex_to_bgr(OVERSHOOT), np.float32)
    text, text_dim = hex_to_bgr(TEXT), hex_to_bgr(TEXT_DIM)
    core, halo = hex_to_bgr(SUM_CORE), hex_to_bgr(SUM_GLOW)

    # The backdrop at 1x: a soft radial glow behind the panels.
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    r = np.hypot(
        (xx - WIDTH / 2) / (0.75 * WIDTH), (yy - 0.47 * HEIGHT) / (0.6 * HEIGHT)
    )
    t = smoothstep(np.clip(r, 0, 1))[..., None]
    centre, corner = (np.array(hex_to_bgr(c), np.float32) for c in BACKDROP)
    backdrop = centre + (corner - centre) * t

    # The static layer at 2x: target square wave, fan axis, Gibbs lines, lens frame.
    static = np.full((H2, W2, 3), hex_to_bgr(BACKGROUND), np.uint8)
    square = np.sign(np.sin(xs + 1e-9))
    pts = np.stack([px(cols), px(SUM_Y - SUM_SCALE * square)], 1)
    cv2.polylines(static, [pts], False, ghost, 2 * SS, cv2.LINE_AA, shift)
    cv2.line(
        static, (0, px(FAN_Y)), (W2 * one, px(FAN_Y)), ghost, SS, cv2.LINE_AA, shift
    )
    dim_red = (overshoot * 0.45).tolist()
    for sign in (1, -1):  # dashed ±(2/π)Si(π) across the sum panel
        y = px(SUM_Y - sign * SUM_SCALE * GIBBS)
        for a in np.arange(0, WIDTH, 18):
            cv2.line(
                static, (px(a), y), (px(a + 9), y), dim_red, SS, cv2.LINE_AA, shift
            )
    lens_rows = slice(int(LENS_TOP - MARGIN) * SS, H2)  # down to the frame edge
    lens_offset = (LENS_TOP - MARGIN) * SS * one
    y = px(lens_y(1.0)) - lens_offset
    cv2.line(
        static[lens_rows],
        (px(LENS_X[0]), y),
        (px(LENS_X[1]), y),
        ghost,
        SS,
        cv2.LINE_AA,
        shift,
    )
    for n in range(-1, 6):  # the lens grid: ξ = nπ
        gx = px(LENS_X[0] + (n * np.pi - LENS_XI[0]) / (LENS_XI[1] - LENS_XI[0]) * 960)
        cv2.line(
            static[lens_rows], (gx, px(LENS_TOP - 10) - lens_offset),
            (gx, px(HEIGHT) - lens_offset), hex_to_bgr(GRID), SS,
            cv2.LINE_AA, shift,
        )  # fmt: skip
    lens_square = np.where(xi < 0, -1.0, 1.0)
    pts = np.stack([px(lens_cols), px(lens_y(lens_square)) - lens_offset], 1)
    cv2.polylines(static[lens_rows], [pts], False, ghost, 2 * SS, cv2.LINE_AA, shift)

    # Where the curves rise past the limit they turn red: a per-pixel colour multiplier
    # on the light, keyed to the value each row stands for (sum panel and lens).
    ratio = overshoot / np.array(core, np.float32)
    rows = np.arange(HEIGHT, dtype=np.float32) + 0.5
    v_sum = np.abs(SUM_Y - rows) / SUM_SCALE
    f_sum = smoothstep((v_sum - 1.03) / 0.1) * (np.abs(rows - SUM_Y) < SUM_SCALE * 1.4)
    v_lens = LENS_S[0] + (LENS_BOTTOM - rows) / lens_scale
    inside = (rows > LENS_TOP - MARGIN) & (rows < LENS_BOTTOM + MARGIN)
    f_lens = smoothstep((v_lens - 1.03) / 0.1) * inside
    tint = np.ones((HEIGHT, WIDTH, 3), np.float32)
    tint += f_sum[:, None, None] * (ratio - 1)
    lens_cols_1x = slice(LENS_X[0] - 10, LENS_X[1] + 10)
    tint[:, lens_cols_1x] += f_lens[:, None, None] * (ratio - 1)

    # Text, once. The formula: each term tinted like its curve, '+' signs dim.
    pieces = [r"\sin x", r"\frac{\sin 3x}{3}", r"\frac{\sin 5x}{5}"]
    pieces += [r"\frac{\sin 7x}{7}", r"\cdots"]
    formula = latex_mask("$" + r"\ +\ ".join(pieces) + "$", 58)
    plus = latex_mask(r"$+$", 58)
    hits = cv2.matchTemplate(formula, plus, cv2.TM_CCOEFF_NORMED)[:, :]
    score = hits.max(0)
    centres = []
    for c in np.argsort(-score):
        if len(centres) == len(pieces) - 1:
            break
        if all(abs(c - d) > plus.shape[1] for d in centres):
            centres.append(int(c))
    centres = sorted(c + plus.shape[1] // 2 for c in centres)
    edges = [0] + centres + [formula.shape[1]]
    zone = np.zeros(formula.shape[1], int)  # piece index per column, -1 for '+'
    for i in range(len(pieces)):
        zone[edges[i] : edges[i + 1]] = i
    for c in centres:
        zone[c - plus.shape[1] // 2 - 1 : c + plus.shape[1] // 2 + 2] = -1
    piece_colour = []
    for i in range(len(pieces)):
        base = k_colour(2 * i + 1) if i < 4 else k_colour(127)
        piece_colour.append(0.45 * base + 0.55 * 255)  # lifted towards white to read
    piece_colour = np.array(piece_colour, np.float32)
    formula_x = WIDTH // 2 - formula.shape[1] // 2

    numbers = [None] + [latex_mask(rf"${c}$", 62) for c in range(1, TERMS + 1)]
    words = {
        plural: latex_mask(
            rf"$\mathrm{{sine\ wave{'s' if plural else ''}{{,}}\ added\ up}}$", 62
        )
        for plural in (False, True)
    }
    ascent = latex_mask(r"$\mathrm{added}$", 62).shape[0]  # words' top to baseline
    gap = 20
    line = numbers[TERMS].shape[1] + gap + words[True].shape[1]
    number_right = (WIDTH - line) // 2 + numbers[TERMS].shape[1]  # fixed: no jitter
    percents = {
        tenths: latex_mask(rf"$+{tenths / 10:.1f}\%$", 50) for tenths in range(0, 200)
    }
    doubling_times = time_of(np.array([2**p for p in range(1, 9)]))
    fine = np.linspace(-1.5, 1.5, 61) * dxi
    logger.info(
        f"τ = {TAU:.3f} s; M doubles at {np.round(doubling_times, 2).tolist()} s; "
        f"rewind {REWIND} → {DURATION} s"
    )

    def render(frame: int) -> np.ndarray:
        s = frame / FRAME_COUNT * DURATION  # a loop: frame FRAME_COUNT is frame 0
        m = float(terms_at(s))
        zoom = m**ZOOM
        w = weights(m)
        live = int(np.count_nonzero(w))
        coeff = (w * amps).astype(np.float32)
        canvas = static.copy()
        xcol = px(cols)

        # Top: the ingredients, high k first so the big ones sit on top.
        ys = px(FAN_Y - FAN_SCALE * (coeff[:live, None] * basis[:live]))
        for j in range(live - 1, -1, -1):
            fresh = np.exp(-max(m - j, 0.0) / 1.5)
            colour = np.clip(fan_colour[j] * (0.55 + 0.45 * w[j] + 0.6 * fresh), 0, 255)
            thick = SS * (2 if j < 8 else 1)
            pts = np.stack([xcol, ys[j]], 1)
            cv2.polylines(
                canvas, [pts], False, colour.tolist(), thick, cv2.LINE_AA, shift
            )

        # Motion echoes: the sum and the lens a few moments ago, fading.
        for e in range(ECHOES, 0, -1):
            m_e = float(terms_at((s - e * ECHO_DT) % DURATION))
            if abs(np.log(m_e / m)) < 0.004:
                continue  # at rest: the echo sits under the curve
            c_e = (weights(m_e) * amps).astype(np.float32)
            n_e = int(np.count_nonzero(c_e))
            fade = (0.55 * (1 - e / (ECHOES + 1)) * np.array(halo, np.float32)).tolist()
            t_e = c_e[:n_e] @ basis[:n_e]
            pts = np.stack([xcol, px(SUM_Y - SUM_SCALE * t_e)], 1)
            cv2.polylines(canvas, [pts], False, fade, 2 * SS, cv2.LINE_AA, shift)
            k_e = np.outer(ks[:n_e], 1 / (2 * m_e**ZOOM))
            l_e = c_e[:n_e] @ np.sin(k_e * xi).astype(np.float32)
            pts = np.stack([px(lens_cols), px(lens_y(l_e)) - lens_offset], 1)
            cv2.polylines(
                canvas[lens_rows], [pts], False, fade, 2 * SS, cv2.LINE_AA, shift
            )

        # Middle: the sum, the lens box at the jump and its connectors.
        total = coeff[:live] @ basis[:live]
        pts = np.stack([xcol, px(SUM_Y - SUM_SCALE * total)], 1)
        cv2.polylines(canvas, [pts], False, halo, 5 * SS, cv2.LINE_AA, shift)
        cv2.polylines(canvas, [pts], False, core, 2 * SS, cv2.LINE_AA, shift)
        x0, x1 = (screen_x(v / (2 * zoom)) for v in LENS_XI)
        x0, x1 = max(x0, 2), min(x1, WIDTH - 2)
        y0 = SUM_Y - SUM_SCALE * LENS_S[1]
        y1 = SUM_Y - SUM_SCALE * LENS_S[0]
        cv2.rectangle(
            canvas, (px(x0), px(y0)), (px(x1), px(y1)), text_dim, SS, cv2.LINE_AA, shift
        )
        gap_top = SUM_Y + SUM_SCALE * 1.25  # below the sum panel, the lines brighten
        for a, b in ((x0, LENS_X[0]), (x1, LENS_X[1])):
            end = LENS_TOP - MARGIN - 40  # stop above the readout
            f = (gap_top - y1) / (end - y1)
            mid = a + (b - a) * f
            faint = (np.array(ghost, np.float32) * 0.55).tolist()
            cv2.line(
                canvas, (px(a), px(y1)), (px(mid), px(gap_top)), faint, SS,
                cv2.LINE_AA, shift,
            )  # fmt: skip
            cv2.line(
                canvas, (px(mid), px(gap_top)), (px(b), px(end)), ghost, SS,
                cv2.LINE_AA, shift,
            )  # fmt: skip

        # Bottom: the lens, S_M(ξ / 2 M^ZOOM) against ξ, and its first peak.
        lens_k = np.outer(ks[:live], 1 / (2 * zoom))
        lens = coeff[:live] @ np.sin(lens_k * xi).astype(np.float32)
        right = (xi > 0) & (xi < 1.6 * np.pi)  # the first peak: ξ = π M^(ZOOM-1) ≤ π
        i = int(np.flatnonzero(right)[np.argmax(lens[right])])
        around = xi[i] + fine
        refined = coeff[:live] @ np.sin(lens_k * around).astype(np.float32)
        peak_xi, peak = float(around[np.argmax(refined)]), float(refined.max())
        pulse = float(np.sum(np.exp(-(s - doubling_times[doubling_times <= s]) / 0.45)))
        pulse = min(pulse, 1.0) if s < REWIND else 0.0
        sub = canvas[lens_rows]
        y = px(lens_y(GIBBS)) - lens_offset
        line_colour = (overshoot * (0.6 + 0.4 * pulse)).tolist()
        cv2.line(
            sub,
            (px(LENS_X[0]), y),
            (px(LENS_X[1]), y),
            line_colour,
            SS * (2 if pulse > 0.5 else 1),
            cv2.LINE_AA,
            shift,
        )
        pts = np.stack([px(lens_cols), px(lens_y(lens)) - lens_offset], 1)
        cv2.polylines(sub, [pts], False, halo, 5 * SS, cv2.LINE_AA, shift)
        cv2.polylines(sub, [pts], False, core, 2 * SS, cv2.LINE_AA, shift)
        dot_x, dot_y = lens_x(peak_xi), lens_y(min(peak, LENS_S[1] + 0.03))
        passed = doubling_times[doubling_times <= s]
        since = s - passed[-1] if len(passed) and s < REWIND else 9.0
        if since < 0.9:  # a ring spreads from the peak each time M doubles
            cv2.circle(
                sub, (px(dot_x), px(dot_y) - lens_offset),
                int((10 + 90 * np.sqrt(since / 0.9)) * SS * one),
                (overshoot * np.exp(-since / 0.3)).tolist(), SS, cv2.LINE_AA, shift,
            )  # fmt: skip
        cv2.circle(
            sub,
            (px(dot_x), px(dot_y) - lens_offset),
            int(7 * SS * one),
            overshoot.tolist(),
            -1,
            cv2.LINE_AA,
            shift,
        )

        image = cv2.resize(canvas, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        image = image.astype(np.float32)
        light = np.clip(image - bg, 0, None) * tint
        glow = cv2.GaussianBlur(light, (0, 0), GLOW_SIGMA)
        small = cv2.resize(
            light, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA
        )
        bloom = cv2.GaussianBlur(small, (0, 0), BLOOM_SIGMA)
        bloom = cv2.resize(bloom, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        image = backdrop + light + GLOW_GAIN * glow + BLOOM_GAIN * bloom

        # Text.
        lit = np.array(
            [w[i] if i < 4 else smoothstep(m - 4) for i in range(len(pieces))]
        )
        brightness = np.where(zone >= 0, 0.4 + 0.6 * lit[np.maximum(zone, 0)], 0.55)
        colours = (
            np.where(
                (zone >= 0)[:, None],
                piece_colour[np.maximum(zone, 0)],
                np.array(text_dim, np.float32),
            )
            * brightness[:, None]
        )
        blit_layer(image, tinted(formula, colours), formula, formula_x, FORMULA_Y)

        count = int(np.clip(round(m), 1, TERMS))
        number = numbers[count]
        word = words[count > 1]
        top = COUNTER_Y + ascent - number.shape[0]  # digits sit on the baseline
        blit_mask(image, number, number_right - number.shape[1], top, text)
        blit_mask(image, word, number_right + gap, COUNTER_Y, text)

        share = int(np.clip(round((peak - 1) / 2 * 1000), 0, 199))
        readout = percents[share]
        blit_mask(
            image,
            readout,
            int(dot_x) + 22,
            int(dot_y) - readout.shape[0] - 14,
            overshoot.tolist(),
            alpha=0.85 + 0.15 * pulse,
        )
        return image

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    tag = settings.audio_tag
    voice = STYLES[tag].voice if tag in STYLES else audio.bell
    track = soundtrack(voice, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


if __name__ == "__main__":
    generate()
