"""
Random Numbers That Refuse to Touch

Each thread is one eigenvalue of a random matrix, a 90×90 grid of random numbers
that slowly changes. At first only its diagonal is switched on, so the eigenvalues
are just independent random numbers: they wander, collide and cross freely, and the
collision counter races. Then the other entries fade in, the eigenvalues start to
feel each other, and the counter stops dead. No two threads touch again. They swerve
apart at the last moment and keep an almost even spacing.

At the end every gap between neighbours drops into a histogram. The independent
numbers pile up at zero, the exponential law P(s) = e^(-s): touching is the most
common thing that can happen. The coupled ones leave zero empty, Wigner's surmise
P(s) ∝ s² e^(-4s²/π): touching never happens. This is level repulsion, the heart of
random matrix theory. Eugene Wigner found it in the energy levels of heavy nuclei,
and the same spacings turn up in the zeros of the Riemann zeta function and in bus
arrivals in Cuernavaca.

Every collision strikes a marimba bar, pitched by where it happens. The clatter
thins to the odd near miss as the threads learn to dodge, a soft chord settles in,
the falling gaps patter into place, and the last row of eigenvalues plays itself,
each note waiting out the gap to its neighbour.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#randommatrixtheory #eigenvalues #probability #mathart #randomplots
"""

import gc

import cv2
import numpy as np
from loguru import logger

from common import audio
from common.image_processing import ImageProcessingSettings
from common.music import STYLES, Scale
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    blit_mask,
    frame_count,
    hook_alpha,
    hook_masks,
    hex_to_bgr,
    latex_mask,
    palette_lut,
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "Watch random numbers learn to avoid each other"
HOOK_Y = 300
HOOK_COLOUR = "#f4f0e7"

DURATION = 21.0  # seconds, one-shot
FRAME_COUNT = frame_count(DURATION)

# --- The matrices -------------------------------------------------------------------
N = 90  # levels
SIGMA_D = 0.8  # spread of the independent (diagonal) levels
EPS = 0.45  # how far the free levels wander: M0 + EPS (M1 cos θ + M2 sin θ)
EPS_G = 1.2  # the same for the coupled matrix, whose levels move less
TURNS = 1.1  # turns of θ per unit of u
U_ON, U_FULL = 0.22, 0.78  # coupling starts / is full at these u
G_MIN = 0.01  # the first notch of the mixing angle, as a fraction of 90°
U_MIN = -1.25  # the drawing starts above the screen: frame 0 is already full

# --- World layout (u = 0 .. 1 maps to Y_TOP .. Y_BOTTOM in world pixels) ---------------
Y_TOP, Y_BOTTOM = 150, 1790
X_LEFT, X_RIGHT = 40, WIDTH - 40
LAMBDA_MAX = 2.25  # |λ| mapped to the margins
SS = 2  # supersampling of the static drawing
LINE_W_MIN, LINE_W_MAX = 0.9, 3.6  # px: thread widths, mostly near the minimum
CORE = 0.38  # width of a thread's bright core, as a fraction of its width
GLOW_NEAR, GLOW_FAR = 0.55, 0.45  # bloom: tight halo, wide haze

# --- Timeline (s) -----------------------------------------------------------------------
U0 = -0.65  # the pen's height at frame 0
T_PEN = 12.0  # the pen reaches the bottom
PEN_EASE = 2.0  # ease-out exponent of the pen
Z0 = 1.6  # opening zoom
PEN_FRAC = 0.74  # the pen's height on screen while the camera follows it
T_PULL0, T_PULL1 = 7.4, 12.0  # the camera pulls back to the whole picture
T_SQ0, T_SQ1 = 12.8, 13.8  # the picture compresses to the top of the screen
SQ_U0, SQ_TOP, SQ_BOTTOM = -0.15, 60, 870  # u = SQ_U0 .. 1 fills these screen rows
T_FLY0, T_FLY1 = 13.9, 16.2  # the gaps launch into the histograms
FLY = 0.7  # s per flight
T_CURVE0, T_CURVE1 = 16.6, 17.6  # the theory curves draw
T_LABEL = 17.0  # P(0) labels
FADE = 0.4  # s fade at the end

# --- Collisions ----------------------------------------------------------------------
TOUCH = 0.12  # a closest approach under this many local spacings is a touch
CLOSE = 0.45  # ... and under this, once coupled, a close call (sound only)
U_CLOSE = 0.6  # close calls are heard below this height
FLASH = 0.55  # s of afterglow for a touch

# --- Histograms ----------------------------------------------------------------------
BANDS = ((-0.12, 0.17), (0.8, 0.99))  # u ranges sampled: independent, coupled
BAND_ROWS = 12  # rows sampled per band
EDGE = 8  # outermost levels skipped (the spectrum's edges unfold badly)
UNFOLD = 15  # gaps averaged for the local mean spacing
S_MAX, BINS = 3.0, 15
PANELS = ((70, 510), (570, 1010))  # x ranges
BASE = 1630  # histogram baseline
DENSITY_PX = 460  # px per unit of probability density

# --- Look -------------------------------------------------------------------------
BACKGROUND = "#05070d"
PALETTE = ["#2f6bff", "#6fc3e8", "#f3eedb", "#ffb94a", "#ff6a3d"]  # by position
BEAD = hex_to_bgr("#fff4dc")
SPARK = np.array(hex_to_bgr("#fffaf0"), np.float32)
INK = hex_to_bgr("#f4f0e7")
DIM_INK = hex_to_bgr("#9aa3b5")
CURVE = hex_to_bgr("#fff1d0")
BACKDROP_ALPHA = 0.82  # how dark the text panels are

# --- Sound ----------------------------------------------------------------------------
STYLE = (
    "mallet_garden"  # common.music.STYLES; an --audio-only tag naming one overrides it
)
NOTE_GAP = 0.13  # s: at most one touch note per gap
CLOSE_GAP = 0.4  # s: ... and one close-call note
LAND_GAP = 0.11  # s: ... and one landing note
ROLL = 9  # central levels of the last row played as the closing roll


def gue(rng):
    """A complex Hermitian Gaussian matrix with E|H_ij|^2 = 1/N (spectrum ~ [-2, 2])."""
    x = (rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))) / np.sqrt(2)
    return (x + x.conj().T) / np.sqrt(2 * N)


def mixing(u):
    """
    The mixing angle φ(u): 0 above U_ON, then (π/2) G_MIN^(1 - w), w eased from
    0 to 1 by U_FULL, so the coupling sin φ grows geometrically and lands
    smoothly on a pure random matrix.
    """
    w = smoothstep((np.asarray(u, float) - U_ON) / (U_FULL - U_ON))
    phi = 0.5 * np.pi * G_MIN ** (1.0 - w)
    return np.where(np.asarray(u) < U_ON, 0.0, phi)


def pen_u(t):
    """Height u drawn at time t: fast at first, easing into the bottom at T_PEN."""
    x = np.clip(np.asarray(t, float) / T_PEN, 0.0, 1.0)
    return U0 + (1 - U0) * (1.0 - (1.0 - x) ** PEN_EASE)


PEN_SPEED0 = (1 - U0) * PEN_EASE / T_PEN  # du/dt at t = 0


def pen_time(u):
    """Inverse of pen_u; above U0 it extrapolates back in time at the opening speed."""
    u = np.asarray(u, float)
    x = np.clip((u - U0) / (1 - U0), 0.0, 1.0)
    t = T_PEN * (1.0 - (1.0 - x) ** (1 / PEN_EASE))
    return np.where(u < U0, (u - U0) / PEN_SPEED0, t)


def u_to_y(u):
    return Y_TOP + np.asarray(u, float) * (Y_BOTTOM - Y_TOP)


def lam_to_x(lam):
    return X_LEFT + (X_RIGHT - X_LEFT) * (np.asarray(lam) + LAMBDA_MAX) / (
        2 * LAMBDA_MAX
    )


def spectra(rng, rows):
    """Sorted eigenvalues of H(u) for the given heights u: shape (len(rows), N)."""
    diag = [SIGMA_D * rng.standard_normal(N) for _ in range(3)]
    full = [gue(rng) for _ in range(3)]
    norm, norm_g = np.sqrt(1 + EPS**2), np.sqrt(1 + EPS_G**2)
    out = np.empty((len(rows), N))
    for k, u in enumerate(rows):
        theta = 2 * np.pi * TURNS * u
        c, s = np.cos(theta), np.sin(theta)
        d = (diag[0] + EPS * (c * diag[1] + s * diag[2])) / norm
        f = (full[0] + EPS_G * (c * full[1] + s * full[2])) / norm_g
        phi = float(mixing(u))
        out[k] = np.linalg.eigvalsh(np.cos(phi) * np.diag(d) + np.sin(phi) * f)
    return out


def touches(lam, limit=TOUCH):
    """
    Closest approaches of neighbouring levels: local minima in u of the gap,
    in units of the local mean spacing (the mean of the 7 surrounding gaps).
    Returns arrays (row index, pair index, normalised gap) with gap < limit.
    """
    gaps = np.diff(lam, axis=1)  # (rows, N - 1)
    pad = np.pad(gaps, ((0, 0), (3, 3)), mode="edge")
    local = np.mean([pad[:, k : k + N - 1] for k in range(7)], axis=0)
    s = gaps / local
    minimum = (s[1:-1] <= s[:-2]) & (s[1:-1] < s[2:]) & (s[1:-1] < limit)
    r, i = np.nonzero(minimum)
    return r + 1, i, s[r + 1, i]


def unfold(levels):
    """Gaps of one row in units of the local mean gap (UNFOLD-gap window), edges cut."""
    gaps = np.diff(levels)
    h = UNFOLD // 2
    local = np.convolve(np.pad(gaps, h, mode="edge"), np.ones(UNFOLD) / UNFOLD, "valid")
    return (gaps / local)[EDGE:-EDGE], np.arange(len(gaps))[EDGE:-EDGE]


def poisson(s):
    return np.exp(-s)


def wigner(s):
    """The GUE Wigner surmise, (32/π²) s² exp(-4s²/π)."""
    return 32 / np.pi**2 * s**2 * np.exp(-4 * s**2 / np.pi)


def camera(t):
    """
    World -> screen map at time t: screen = world * (sx, sy) + (ox, oy). Follows the
    pen at Z0, pulls back to the identity, then compresses u = SQ_U0 .. 1 into
    SQ_TOP .. SQ_BOTTOM.
    """
    w = float(smoothstep((t - T_PULL0) / (T_PULL1 - T_PULL0)))
    z = Z0 + (1 - Z0) * w
    pen_y = float(u_to_y(pen_u(t)))
    sway = 30 * np.sin(0.5 * t) * (1 - w)
    ox = WIDTH / 2 - (WIDTH / 2 + sway) * z
    oy = (1 - w) * (PEN_FRAC * HEIGHT - pen_y * z)
    q = float(smoothstep((t - T_SQ0) / (T_SQ1 - T_SQ0)))
    if q > 0:
        y0, y1 = float(u_to_y(SQ_U0)), float(u_to_y(1.0))
        sy_sq = (SQ_BOTTOM - SQ_TOP) / (y1 - y0)
        return 1.0, 1 + (sy_sq - 1) * q, 0.0, q * (SQ_TOP - y0 * sy_sq)
    return z, z, ox, oy


def backdrop(x0, y0, x1, y1, radius=26, soft=6):
    """A full-frame soft-edged rounded-rectangle mask in [0, 1], for a text panel."""
    m = np.zeros((HEIGHT, WIDTH), np.uint8)
    x0, y0, x1, y1 = (int(v) for v in (x0, y0, x1, y1))
    cv2.rectangle(m, (x0 + radius, y0), (x1 - radius, y1), 255, -1)
    cv2.rectangle(m, (x0, y0 + radius), (x1, y1 - radius), 255, -1)
    for cx in (x0 + radius, x1 - radius):
        for cy in (y0 + radius, y1 - radius):
            cv2.circle(m, (cx, cy), radius, 255, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), soft)


def draw_thread(image, pts, colour_index, colours, width, shift):
    """
    One thread as anti-aliased polylines, one per run of segments with the same
    colour index (far fewer draw calls than a line per segment). `pts` are fixed
    point (`shift` bits), `colours` one BGR row per point.
    """
    w = max(1, int(round(width)))
    breaks = np.flatnonzero(np.diff(colour_index)) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [len(pts) - 1]])
    for a, b in zip(starts, ends):
        c = tuple(float(v) for v in colours[a])
        cv2.polylines(image, [pts[a : b + 1]], False, c, w, cv2.LINE_AA, shift)


def text_with_halo(tex, size):
    mask = latex_mask(tex, size)
    halo = np.clip(cv2.GaussianBlur(np.pad(mask, 14), (0, 0), 7) * 2.2, 0, 1)
    return mask, halo


def draw_text(image, text, x, y, colour, alpha, anchor="left"):
    """A (mask, halo) pair with its dark halo underneath, so it reads over the threads."""
    if alpha <= 0:
        return
    mask, halo = text
    hx = x if anchor == "centre" else x - 14
    if anchor == "right":
        x, hx = x - mask.shape[1], x - mask.shape[1] - 14
    blit_mask(image, halo, hx, y - 14, (0, 0, 0), 0.7 * alpha, anchor)
    blit_mask(image, mask, x, y, colour, alpha, anchor)


def number_masks(size):
    """Glyphs for live numbers, each in a cell of the widest digit's width."""
    glyphs = {c: latex_mask(f"${c}$", size) for c in "0123456789"}
    glyphs["."] = latex_mask(r"$.$", size)
    cell = max(g.shape[1] for g in glyphs.values()) - 2
    height = max(g.shape[0] for g in glyphs.values())
    return glyphs, cell, height


def number_text(value, glyphs, cell, height):
    """A (mask, halo) pair for the string `value`, glyphs bottom-aligned, tabular."""
    widths = [cell if c != "." else cell // 2 for c in value]
    mask = np.zeros((height, sum(widths) + 4), np.float32)
    x = 0
    for c, w in zip(value, widths):
        g = glyphs[c]
        gx = x + (w - g.shape[1]) // 2 + 2
        gx = max(gx, 0)
        gw = min(g.shape[1], mask.shape[1] - gx)
        mask[height - g.shape[0] :, gx : gx + gw] = np.maximum(
            mask[height - g.shape[0] :, gx : gx + gw], g[:, :gw]
        )
        x += w
    halo = np.clip(cv2.GaussianBlur(np.pad(mask, 14), (0, 0), 7) * 2.2, 0, 1)
    return mask, halo


def histogram_bricks(lam, rows, xs, ys, lut, colour_index):
    """
    The gaps that fall into the histograms: for each band, BAND_ROWS rows, every
    unfolded gap of the central levels. Returns a dict of arrays: source (world x, y),
    target rectangle, launch time, panel, bin and colour.
    """
    src_x, src_y, panel, sval, colour, order = [], [], [], [], [], []
    for p, (lo, hi) in enumerate(BANDS):
        picks = np.linspace(
            np.searchsorted(rows, lo), np.searchsorted(rows, hi), BAND_ROWS
        )
        for j, k in enumerate(picks.astype(int)):
            s, i = unfold(lam[k])
            keep = s < S_MAX
            s, i = s[keep], i[keep]
            src_x.append(0.5 * (xs[k, i] + xs[k, i + 1]))
            src_y.append(np.full(len(i), ys[k]))
            panel.append(np.full(len(i), p))
            sval.append(s)
            colour.append(lut[colour_index[k, i]])
            order.append(j + 0.9 * (i - i.min()) / max(1, np.ptp(i)))
    b = {
        "x": np.concatenate(src_x),
        "y": np.concatenate(src_y),
        "panel": np.concatenate(panel),
        "s": np.concatenate(sval),
        "colour": np.concatenate(colour),
        "order": np.concatenate(order),
    }
    b["bin"] = np.minimum((b["s"] / (S_MAX / BINS)).astype(int), BINS - 1)
    n = len(b["s"])
    launch = np.empty(n)
    stack = np.empty(n, int)
    for p in range(2):
        sel = np.nonzero(b["panel"] == p)[0]
        sel = sel[np.argsort(b["order"][sel], kind="stable")]
        launch[sel] = T_FLY0 + (T_FLY1 - T_FLY0) * np.arange(len(sel)) / len(sel)
        counts = np.zeros(BINS, int)
        for k in sel:
            stack[k] = counts[b["bin"][k]]
            counts[b["bin"][k]] += 1
        logger.info(
            f"Histogram {p}: {len(sel)} gaps, density "
            f"{np.round(counts / len(sel) / (S_MAX / BINS), 2)}"
        )
    b["launch"] = launch
    per_panel = np.array([np.sum(b["panel"] == p) for p in range(2)])
    brick_h = DENSITY_PX / (per_panel[b["panel"]] * (S_MAX / BINS))
    bin_w = (PANELS[0][1] - PANELS[0][0]) / BINS
    x0 = np.array([PANELS[p][0] for p in b["panel"]]) + b["bin"] * bin_w
    b["rect"] = np.stack(
        [
            x0 + 2,
            BASE - (stack + 1) * brick_h + 0.6,
            x0 + bin_w - 2,
            BASE - stack * brick_h - 0.6,
        ],
        axis=1,
    )
    return b


def soundtrack(lam, rows, events, bricks, style_name, rng):
    """
    One-shot. Touches (closest approaches under TOUCH spacings) in the order the
    pen reaches them strike the style's voice, at most one per NOTE_GAP s: pitch
    from the position (left low, right high, scale degrees -4 .. 9), louder the
    closer the touch, panned by x. They are dense while the levels are free and
    thin out as the coupling grows. Below U_CLOSE, close calls (closest
    approaches between TOUCH and CLOSE spacings, the swerves of repelled
    levels) strike softer notes, at most one per CLOSE_GAP s. A soft pad on the
    home chord swells in with the coupling. As the gaps land in the histograms,
    soft notes patter (one per LAND_GAP s), higher for smaller gaps, panned to
    their panel. When the theory curves draw, the ROLL central levels of the last
    row are struck left to right with onsets proportional to their positions, so
    the rhythm is their (repelled, near-even) spacing, over a bass note.
    """
    style = STYLES[style_name]
    scale = Scale(int(rng.choice(style.roots)), style.mode)
    track = audio.silence(DURATION)
    kw = dict(circular=False)

    def degree_of(value):
        pos = float(np.clip(value / LAMBDA_MAX, -1, 1))
        return pos, int(round(-4 + 13 * (pos + 1) / 2))

    when, ev_lam, s = events
    last, notes = -1.0, 0
    for k in np.argsort(when):
        if when[k] < 0 or when[k] - last < NOTE_GAP or when[k] > T_PEN:
            continue
        last = when[k]
        pos, degree = degree_of(ev_lam[k])
        velocity = 0.2 + 0.4 * (1 - s[k] / TOUCH)
        note = audio.pan(style.voice(scale.hz(degree), velocity), 0.7 * pos)
        audio.add(track, note, float(when[k]), **kw)
        notes += 1

    r, i, s = touches(lam, CLOSE)
    keep = (rows[r] >= U_CLOSE) & (s >= TOUCH)
    r, i, s = r[keep], i[keep], s[keep]
    close_when = pen_time(rows[r])
    close_lam = 0.5 * (lam[r, i] + lam[r, i + 1])
    last, calls = -1.0, 0
    for k in np.argsort(close_when):
        if close_when[k] - last < CLOSE_GAP or close_when[k] > T_PEN:
            continue
        last = close_when[k]
        pos, degree = degree_of(close_lam[k])
        velocity = 0.12 + 0.2 * (1 - s[k] / CLOSE)
        note = audio.pan(style.voice(scale.hz(degree), velocity), 0.7 * pos)
        audio.add(track, note, float(close_when[k]), **kw)
        calls += 1

    on = float(pen_time(U_ON + 0.25 * (U_FULL - U_ON)))
    length = DURATION - on
    for degree in (0, 2, 4):
        voice = audio.pad(scale.hz(degree, -1), length, 0.16, 4.0, 1.5, 0.3)
        audio.add(track, voice, on, **kw)

    land = bricks["launch"] + FLY
    last, pats = -1.0, 0
    for k in np.argsort(land):
        if land[k] - last < LAND_GAP:
            continue
        last = land[k]
        degree = 9 - int(round(bricks["bin"][k] * 0.8))
        pos = -0.6 if bricks["panel"][k] == 0 else 0.6
        note = audio.pan(style.voice(scale.hz(degree), 0.13), pos)
        audio.add(track, note, float(land[k]), **kw)
        pats += 1

    last_row = lam[-1]
    centre = N // 2 - ROLL // 2
    roll = last_row[centre : centre + ROLL]
    span = 1.4  # s for the whole roll
    onsets = T_CURVE0 + span * (roll - roll[0]) / (roll[-1] - roll[0])
    for j, (at, value) in enumerate(zip(onsets, roll)):
        pos = float(value / LAMBDA_MAX)
        note = audio.pan(style.voice(scale.hz(j), 0.45), 0.7 * pos)
        audio.add(track, note, float(at), **kw)
    audio.add(track, style.bass(scale.hz(0, -2), 0.55, length=2.4), T_CURVE0, **kw)
    logger.info(
        f"Soundtrack: {style_name}, root MIDI {scale.root}, {notes} touch notes, "
        f"{calls} close calls, {pats} landing notes, "
        f"roll gaps {np.round(np.diff(onsets), 3)}"
    )
    return audio.master(style.room(track, rng, circular=False), loop=False)


def generate(settings: ImageProcessingSettings = None):
    """
    Level dynamics of a random Hermitian matrix with a coupling switched on, and the
    spacing statistics it ends in.

    H(u) = cos φ(u) D(u) + sin φ(u) G(u), where u is the height in the drawing,
    D(u) is diagonal (N independent N(0, SIGMA_D²) levels) and G(u) a GUE matrix
    (E|G_ij|² = 1/N, semicircle on [-2, 2]); both wander as M0 + EPS (M1 cos θ +
    M2 sin θ), normalised, with θ = 2π TURNS u, so each stays in its ensemble.
    φ(u) = 0 above U_ON (the levels are independent and cross), then grows from
    (π/2) G_MIN geometrically to π/2 at U_FULL (`mixing`; Wigner-Dyson repulsion,
    P(s) ~ s²). The sorted eigenvalues (eigvalsh) are computed once for every world
    pixel row from u = U_MIN (above the screen, so frame 0 is full) to 1, and drawn
    as polylines coloured by position into a static 2x canvas, with 1x and
    half-height mip levels for the zoomed-out views.

    A frame is a pure function of t. A camera (`camera`) maps the world to the
    screen: at Z0 it follows the pen, which reveals the drawing (a soft edge, a
    fading "wet ink" glow), with beads at the pen row, sparks at every touch
    (closest approach of neighbours under TOUCH local mean spacings) and live
    readouts of sin φ and the collision count; it pulls back to the whole drawing,
    then compresses it to the top. Two bands of rows (BANDS: independent and fully
    coupled) are unfolded (gap / mean of UNFOLD neighbouring gaps) and every gap
    flies from its place in the drawing into a stacked histogram, one brick each,
    scaled so the bars are densities; then e^(-s) and the GUE surmise
    (32/π²) s² e^(-4s²/π) draw over them, with P(0) = 1 and P(0) = 0 marked.
    Frames render on the thread pool. The posted video and soundtrack use --seed 0
    (the default).
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    y_min = float(u_to_y(U_MIN))
    world_rows = np.arange(np.floor(y_min), Y_BOTTOM + 1)
    rows = (world_rows - Y_TOP) / (Y_BOTTOM - Y_TOP)
    lam = spectra(rng, rows)
    xs = lam_to_x(lam)
    ys = u_to_y(rows)

    r, i, s = touches(lam)
    ev_time = pen_time(rows[r])
    ev_lam = 0.5 * (lam[r, i] + lam[r, i + 1])
    ev_x, ev_y = lam_to_x(ev_lam), ys[r]
    ev_strength = 1.0 - s / TOUCH
    counted = np.sort(ev_time[rows[r] >= U0])
    logger.info(
        f"{len(counted)} collisions after frame 0; "
        f"{np.sum(rows[r] >= U_FULL)} fully coupled"
    )

    # The static drawing, in world coordinates offset by WY0.
    lut = (palette_lut(PALETTE) * 255)[:, ::-1]
    colour_index = np.clip(
        np.round(255 * (lam + LAMBDA_MAX) / (2 * LAMBDA_MAX)), 0, 255
    ).astype(int)
    wy0 = y_min - 20
    canvas_h = int(np.ceil(HEIGHT - wy0))
    big = np.zeros((canvas_h * SS, WIDTH * SS, 3), np.uint8)
    shift = 4
    px = np.round(xs * SS * (1 << shift)).astype(np.int64)
    py = np.round((ys - wy0) * SS * (1 << shift)).astype(np.int64)
    # Each thread its own width: mostly fine, a few bold; the bold ones are brighter
    # and drawn last (in front), each a coloured tube around a whitish core.
    widths = LINE_W_MIN + (LINE_W_MAX - LINE_W_MIN) * rng.random(N) ** 2.2
    nearness = np.sqrt((widths - LINE_W_MIN) / (LINE_W_MAX - LINE_W_MIN))
    brightness = 0.55 + 0.45 * nearness
    for n in np.argsort(widths):
        pts = np.stack([px[:, n], py], axis=1).astype(np.int32)
        body = lut[colour_index[:, n]] * brightness[n]
        core = (0.5 * lut[colour_index[:, n]] + 0.5 * 255) * brightness[n]
        draw_thread(big, pts, colour_index[:, n], body, widths[n] * SS, shift)
        draw_thread(
            big, pts, colour_index[:, n], core, max(1.0, CORE * widths[n] * SS), shift
        )
    big = cv2.GaussianBlur(big, (0, 0), 0.5)
    one = cv2.resize(big, (WIDTH, canvas_h), interpolation=cv2.INTER_AREA)
    half = cv2.resize(one, (WIDTH, canvas_h // 2), interpolation=cv2.INTER_AREA)
    levels = [(big, SS, SS), (one, 1, 1), (half, 1, (canvas_h // 2) / canvas_h)]
    # Bloom: a tight halo and a wide haze, at half resolution (it is all blur).
    small = cv2.resize(
        one, (WIDTH // 2, canvas_h // 2), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    bloom = GLOW_NEAR * cv2.GaussianBlur(small, (0, 0), 2.5)
    bloom += GLOW_FAR * cv2.GaussianBlur(small, (0, 0), 10)
    bloom_level = (bloom, (WIDTH // 2) / WIDTH, (canvas_h // 2) / canvas_h)
    del small

    def warp(level, sx, sy, ox, oy):
        src, ax, ay = level
        m = np.float32([[sx / ax, 0, ox], [0, sy / ay, wy0 * sy + oy]])
        out = cv2.warpAffine(src, m, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
        return out.astype(np.float32)

    bricks = histogram_bricks(lam, rows, xs, ys, lut, colour_index)
    band_lo = u_to_y(np.array([b[0] for b in BANDS])) - 12
    band_hi = u_to_y(np.array([b[1] for b in BANDS])) + 12

    # Text, typeset once.
    glyphs, cell, glyph_h = number_masks(44)
    t_formula = text_with_halo(r"$H = \cos\varphi\ D\ +\ \sin\varphi\ G$", 50)
    t_coupling = text_with_halo(r"$\mathrm{coupling}\ \ \sin\varphi\ =$", 40)
    t_collisions = text_with_halo(r"$\mathrm{collisions}\ =$", 40)
    t_titles = [
        text_with_halo(r"$\mathrm{independent}$", 46),
        text_with_halo(r"$\mathrm{random\ matrix}$", 46),
    ]
    t_laws = [
        text_with_halo(r"$P(s) = e^{-s}$", 40),
        text_with_halo(r"$P(s) = \frac{32}{\pi^2}\,s^2\,e^{-4s^2/\pi}$", 40),
    ]
    t_p0 = [
        text_with_halo(r"$P(0) = 1$", 38),
        text_with_halo(r"$P(0) = 0$", 38),
    ]
    t_axis = text_with_halo(r"$\mathrm{gap\ between\ neighbours}\ \ s$", 34)

    bg = np.array(hex_to_bgr(BACKGROUND), np.float32)
    y_axis = np.arange(HEIGHT, dtype=np.float32)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    rr = np.hypot(
        (xx - WIDTH / 2) / (0.75 * WIDTH), (yy - HEIGHT / 2) / (0.62 * HEIGHT)
    )
    vignette = (1 - 0.4 * smoothstep(rr - 0.35))[..., None].astype(np.float32)
    del yy, xx, rr
    s_curve = np.linspace(0, S_MAX, 240)
    curves = [poisson(s_curve), wigner(s_curve)]
    readout_y = int(PEN_FRAC * HEIGHT) + 70
    # Dark rounded backdrops behind the text that sits over the threads.
    lines = hook_masks(HOOK)
    hook_h = sum(int(m.shape[0] * 1.25) for m in lines)
    hook_w = max(m.shape[1] for m in lines)
    hook_panel = backdrop(
        WIDTH // 2 - hook_w // 2 - 40,
        HOOK_Y - 28,
        WIDTH // 2 + hook_w // 2 + 40,
        HOOK_Y + hook_h + 12,
    )
    fh, fw = t_formula[0].shape
    formula_panel = backdrop(
        WIDTH // 2 - fw // 2 - 36, 210 - 22, WIDTH // 2 + fw // 2 + 36, 210 + fh + 22
    )
    readout_w = max(
        t_coupling[0].shape[1] + 5 * cell, t_collisions[0].shape[1] + 4 * cell
    )
    readout_panel = backdrop(
        70 - 28, readout_y - 24, 70 + readout_w + 50, readout_y + 66 + glyph_h + 28
    )

    def render(frame):
        t = frame / (FRAME_COUNT - 1) * DURATION
        sx, sy, ox, oy = camera(t)
        u = float(pen_u(t))
        pen_y = float(u_to_y(u))
        pen_screen = pen_y * sy + oy

        # The drawing through the camera, blended between mip levels.
        if sy >= 1:
            w0 = float(np.clip((sx - 1.0) / 0.4, 0, 1))
            pairs = [(levels[0], w0), (levels[1], 1 - w0)]
        else:
            w2 = float(np.clip((1 - sy) / 0.5, 0, 1))
            pairs = [(levels[1], 1 - w2), (levels[2], w2)]
        drawing = sum(warp(lv, sx, sy, ox, oy) * w for lv, w in pairs if w > 0)
        drawing += warp(bloom_level, sx, sy, ox, oy)

        behind = pen_screen - y_axis
        reveal = np.clip(behind / 4.0 + 0.5, 0.0, 1.0)
        wet = 1.0 + 0.35 * np.exp(-np.maximum(behind / sy, 0.0) / 90.0) * reveal
        if t > T_PEN:  # the ink dries
            wet = 1.0 + (wet - 1.0) * np.exp(-(t - T_PEN) / 0.4)
        row_gain = reveal * wet
        if t > T_SQ0:  # the two sampled bands stay lit, the rest dims
            world_y = (y_axis - oy) / sy
            in_band = np.zeros(HEIGHT, np.float32)
            for lo, hi in zip(band_lo, band_hi):
                in_band = np.maximum(
                    in_band,
                    smoothstep((world_y - lo) / 15) * smoothstep((hi - world_y) / 15),
                )
            dim = float(smoothstep((t - T_SQ0) / 0.8))
            row_gain = row_gain * (1 - dim * 0.6 * (1 - in_band))
        image = bg + drawing * row_gain[:, None, None]
        glow = np.zeros((HEIGHT, WIDTH, 3), np.float32)

        # Sparks at touches the pen has just passed.
        age = t - ev_time
        spark_r = np.sqrt(sx)
        for k in np.nonzero((age >= 0) & (age < FLASH))[0]:
            a = 1.0 - age[k] / FLASH
            amp = ev_strength[k] * a * a
            centre = (
                int(round((ev_x[k] * sx + ox) * 16)),
                int(round((ev_y[k] * sy + oy) * 16)),
            )
            cv2.circle(
                glow,
                centre,
                int((6 + 22 * (1 - a)) * spark_r * 16),
                tuple(float(v) for v in SPARK * amp * 1.2),
                -1,
                cv2.LINE_AA,
                4,
            )
            cv2.circle(
                glow,
                centre,
                int(3 * spark_r * 16),
                tuple(float(v) for v in SPARK * amp * 3.0),
                -1,
                cv2.LINE_AA,
                4,
            )

        # Beads on the pen row, while the pen moves (they fade into the rest).
        if t <= T_PEN + 1.0:
            fade_beads = 1.0 - smoothstep((t - T_PEN) / 1.0)
            row = (pen_y - world_rows[0]) / (world_rows[-1] - world_rows[0])
            row *= len(rows) - 1
            k0 = min(int(row), len(rows) - 2)
            f = row - k0
            bx = (xs[k0] * (1 - f) + xs[k0 + 1] * f) * sx + ox
            colour = tuple(float(v) * fade_beads for v in BEAD)
            rad = 4 * np.sqrt(sx)
            for x in bx:
                c = (int(round(x * 16)), int(round(pen_screen * 16)))
                cv2.circle(image, c, int(rad * 16), colour, -1, cv2.LINE_AA, 4)
                cv2.circle(
                    glow,
                    c,
                    int(rad * 2.2 * 16),
                    tuple(0.5 * v for v in colour),
                    -1,
                    cv2.LINE_AA,
                    4,
                )
            cv2.line(
                glow,
                (0, int(pen_screen)),
                (WIDTH - 1, int(pen_screen)),
                tuple(25.0 * fade_beads for _ in range(3)),
                1,
            )

        # The histograms: bricks in flight and landed.
        if t >= T_FLY0:
            for p, (x0, x1) in enumerate(PANELS):
                a = float(smoothstep((t - T_FLY0) / 0.5))
                cv2.line(
                    image,
                    (x0 * 16, BASE * 16 + 8),
                    (x1 * 16, BASE * 16 + 8),
                    tuple(0.55 * a * v for v in DIM_INK),
                    2,
                    cv2.LINE_AA,
                    4,
                )
            tau = (t - bricks["launch"]) / FLY
            sq = camera(T_SQ1)
            for k in np.nonzero(tau >= 0)[0]:
                colour = bricks["colour"][k]
                x0r, y0r, x1r, y1r = bricks["rect"][k]
                if tau[k] < 1:
                    e = float(smoothstep(tau[k]))
                    srcx = bricks["x"][k] * sq[0] + sq[2]
                    srcy = bricks["y"][k] * sq[1] + sq[3]
                    dstx, dsty = 0.5 * (x0r + x1r), 0.5 * (y0r + y1r)
                    x = srcx + (dstx - srcx) * e
                    y = srcy + (dsty - srcy) * tau[k] ** 2 - 50 * np.sin(np.pi * tau[k])
                    c = (int(round(x * 16)), int(round(y * 16)))
                    cv2.circle(
                        image,
                        c,
                        2 * 16 + 8,
                        tuple(float(v) for v in colour),
                        -1,
                        cv2.LINE_AA,
                        4,
                    )
                    cv2.circle(
                        glow,
                        c,
                        5 * 16,
                        tuple(0.6 * float(v) for v in colour),
                        -1,
                        cv2.LINE_AA,
                        4,
                    )
                else:
                    landed = tau[k] - 1
                    flash = 1.0 + 1.5 * np.exp(-landed * FLY / 0.12)
                    col = tuple(float(min(255, v * flash)) for v in colour)
                    cv2.rectangle(
                        image,
                        (int(x0r * 16), int(y0r * 16)),
                        (int(x1r * 16), int(y1r * 16)),
                        col,
                        -1,
                        cv2.LINE_AA,
                        4,
                    )
                    if landed * FLY < 0.25:
                        cv2.rectangle(
                            glow,
                            (int(x0r * 16), int(y0r * 16)),
                            (int(x1r * 16), int(y1r * 16)),
                            tuple(0.8 * float(v) for v in colour),
                            -1,
                            cv2.LINE_AA,
                            4,
                        )

        # The theory curves draw over the bars.
        if t >= T_CURVE0:
            prog = float(smoothstep((t - T_CURVE0) / (T_CURVE1 - T_CURVE0)))
            m = max(2, int(prog * len(s_curve)))
            for p, (x0, x1) in enumerate(PANELS):
                cx = x0 + (x1 - x0) * s_curve[:m] / S_MAX
                cy = BASE - DENSITY_PX * curves[p][:m]
                pts = np.round(np.stack([cx, cy], 1) * 16).astype(np.int32)
                cv2.polylines(image, [pts], False, CURVE, 3, cv2.LINE_AA, 4)
                cv2.polylines(
                    glow, [pts], False, tuple(0.7 * v for v in CURVE), 6, cv2.LINE_AA, 4
                )
            if t >= T_LABEL:  # P(0): the top of the left curve, the empty right origin
                a = float(smoothstep((t - T_LABEL) / 0.6))
                pulse = 1 + 0.35 * np.exp(-(t - T_LABEL) / 0.5)
                for p, (x0, x1) in enumerate(PANELS):
                    cy = BASE - DENSITY_PX * float(curves[p][0])
                    c = (x0 * 16, int(round(cy * 16)))
                    cv2.circle(
                        image,
                        c,
                        6 * 16,
                        tuple(a * v for v in CURVE),
                        -1,
                        cv2.LINE_AA,
                        4,
                    )
                    cv2.circle(
                        glow,
                        c,
                        int(16 * 16 * pulse),
                        tuple(0.9 * a * v for v in CURVE),
                        -1,
                        cv2.LINE_AA,
                        4,
                    )

        image += cv2.GaussianBlur(glow, (0, 0), 7) * 1.3 + glow * 0.3
        image *= vignette
        # Backdrops for the text (the hook itself is drawn on top by render_frames).
        shade = hook_alpha(frame) * hook_panel
        if t < T_PULL0 + 1.2:
            a = float(smoothstep(t / 0.3 + 1) * (1 - smoothstep((t - T_PULL0) / 1.0)))
            shade = np.maximum(shade, a * readout_panel)
        if 3.0 < t < T_SQ0 + 0.5:
            a = float(smoothstep((t - 3.0) / 0.6) * (1 - smoothstep((t - T_SQ0) / 0.5)))
            shade = np.maximum(shade, a * formula_panel)
        shade = BACKDROP_ALPHA * shade[..., None]
        image = image * (1 - shade) + bg * shade

        # Text.
        if t < T_PULL0 + 1.2:  # live readouts under the pen line
            a = float(smoothstep(t / 0.3 + 1) * (1 - smoothstep((t - T_PULL0) / 1.0)))
            coupling = f"{float(np.sin(mixing(u))):.2f}"
            hits = str(int(np.searchsorted(counted, t, side="right")))
            draw_text(image, t_coupling, 70, readout_y, DIM_INK, a)
            gx = 70 + t_coupling[0].shape[1] + 14
            draw_text(
                image,
                number_text(coupling, glyphs, cell, glyph_h),
                gx,
                readout_y + 4,
                INK,
                a,
            )
            y2 = readout_y + 66
            draw_text(image, t_collisions, 70, y2, DIM_INK, a)
            gx = 70 + t_collisions[0].shape[1] + 14
            draw_text(
                image, number_text(hits, glyphs, cell, glyph_h), gx, y2 + 4, INK, a
            )
        if 3.0 < t < T_SQ0 + 0.5:  # the matrix, after the hook
            a = float(smoothstep((t - 3.0) / 0.6) * (1 - smoothstep((t - T_SQ0) / 0.5)))
            draw_text(image, t_formula, WIDTH // 2, 210, INK, a, "centre")
        if t >= T_SQ1 - 0.3:
            a = float(smoothstep((t - T_SQ1 + 0.3) / 0.6))
            for p, (x0, x1) in enumerate(PANELS):
                centre = (x0 + x1) // 2
                draw_text(image, t_titles[p], centre, 905, INK, a, "centre")
                draw_text(
                    image,
                    t_laws[p],
                    centre,
                    975,
                    DIM_INK if t < T_CURVE0 else INK,
                    a,
                    "centre",
                )
            draw_text(image, t_axis, WIDTH // 2, BASE + 22, DIM_INK, a, "centre")
        if t >= T_LABEL:
            a = float(smoothstep((t - T_LABEL) / 0.6))
            for p, (x0, x1) in enumerate(PANELS):
                draw_text(image, t_p0[p], x0 + 24, BASE - DENSITY_PX - 62, INK, a)
            # A dotted guide down the right panel's empty origin.
            x0 = PANELS[1][0]
            for yd in range(BASE - DENSITY_PX - 10, BASE - 20, 18):
                cv2.line(
                    image,
                    (x0, yd),
                    (x0, yd + 8),
                    tuple(0.5 * a * v for v in INK),
                    1,
                    cv2.LINE_AA,
                )

        image *= smoothstep((DURATION - t) / FADE)
        return image

    render_frames(
        settings, render, FRAME_COUNT, hook=HOOK, hook_y=HOOK_Y, hook_colour=HOOK_COLOUR
    )
    tag = settings.audio_tag
    track = soundtrack(
        lam,
        rows,
        (ev_time, ev_lam, s),
        bricks,
        tag if tag in STYLES else STYLE,
        settings.audio_rng,
    )
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


if __name__ == "__main__":
    generate()
