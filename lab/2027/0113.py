"""
An AI Learned to Add With Five Clocks

Researchers trained a small AI, a one-layer transformer, to add on a clock with 113 hours:
47 + 85 comes out as 19, because 132 wraps past 113. It was shown only 30% of the 12,769
possible sums. It memorised those first, and only thousands of training steps later did it
suddenly get the unseen sums right. That late jump is called grokking.

When Neel Nanda and colleagues opened up the trained network, they found how it adds. Each
number n becomes a point on a circle at the angle w·n, with w = 2πk/113, on five clocks at
once (k = 14, 35, 41, 42, 52). Adding a + b is turning a clock hand by a, then by b. To read
off the answer, it scores every candidate c with cos w(a + b − c): five waves that all peak
together only at the right sum. Nobody told it about clocks; it found them by itself.

Listen: a kalimba plays the numbers over a slow pad, and a soft choir joins each time the
five clocks agree.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#grokking #machinelearning #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
from loguru import logger

from common import audio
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
HOOK = "Nobody told this AI\nabout clocks"
HOOK_Y = 250
HOOK_COLOUR = "#eaf4ff"

DURATION = 15.0  # seconds, a one-shot
FRAME_COUNT = frame_count(DURATION)

# --- The maths (Nanda, Chan, Lieberum, Smith & Steinhardt, ICLR 2023) ---------------
P = 113  # addition mod 113
KEYS = (14, 35, 41, 42, 52)  # the trained network's five key frequencies
A, B, D = 47, 85, 101  # 47 + 85 = 132 = 19 (mod 113); 19 + 101 = 120 = 7 (mod 113)
ANSWER_1, ANSWER_2 = (A + B) % P, (A + B + D) % P

# --- Timeline (s) -------------------------------------------------------------------
GATHER = (0.35, 3.1)  # the jumble pulls into five clocks (staggered per number)
INTRO = (3.1, 4.6)  # "inside a small AI that learned to add" + the embedding formula
QUESTION = 4.75  # "47 + 85 = ?"
SWEEPS = ((A, 5.0, 6.2), (B, 6.6, 8.2), (D, 9.6, 11.0))  # (turn by, start, end)
SECOND = 9.15  # "19 + 101 = ?"
END_TEXT = 11.9  # closing lines
FADE_OUT = 0.4

# --- Layout (px) --------------------------------------------------------------------
CX, CY, R = WIDTH / 2, 738.0, 268.0  # the big clock (k = 14)
SMALL_Y, SMALL_R = 1162.0, 98.0  # the four small clocks
SMALL_X = (138.0, 406.0, 674.0, 942.0)
BEAD_R, SMALL_BEAD_R, STEM_BEAD_R = 8.0, 2.6, 3.8
TEXT_Y1, TEXT_Y2 = 240, 314
WAVE_X0, WAVE_X1, WAVE_Y, WAVE_AMP = 92.0, 988.0, 1440.0, 104.0
FORMULA_Y = 1572

# --- Look ---------------------------------------------------------------------------
PALETTE = ("#38e0d0", "#4f8bff", "#9a6bff", "#ff6bb5", "#ffb057", "#38e0d0")
CYAN = np.array([0.35, 0.95, 1.0])
MAGENTA = np.array([1.0, 0.35, 0.82])
GOLD = np.array([1.0, 0.78, 0.36])
PALE = np.array([0.62, 0.78, 1.0])
WHITE = np.array([1.0, 1.0, 1.0])
BG = np.array([0.008, 0.011, 0.024])
HAZE = np.array([0.020, 0.030, 0.070])
TEXT_RGB = np.array([0.93, 0.96, 1.0])
ANSWER_RGB = 0.5 * GOLD + 0.5 * TEXT_RGB
LINE_GAIN = 2.4  # emission of the line art at full ink
EXPOSURE = 1.05
WORKERS = 8  # CPU threads (the GPU is not used)
SHIFT = 4  # cv2 sub-pixel bits
SUB = 1 << SHIFT

# --- Sound --------------------------------------------------------------------------
ROOTS = (50, 52, 53)  # D, E or F lydian
CHORDS = ((0.0, 0), (QUESTION, 1), (8.2, 0), (SECOND, 5), (11.0, 0))  # (s, degree)


def ease(x):
    return smoothstep(np.clip(x, 0.0, 1.0))


def window(s, t_in, t_out, ramp_in=0.4, ramp_out=0.45):
    """0 -> 1 from t_in, back to 0 from t_out (smoothstep ramps)."""
    return float(ease((s - t_in) / ramp_in) * (1 - ease((s - t_out) / ramp_out)))


def hand_angles(s):
    """Hand angle of every clock at time s (radians, clockwise from the top)."""
    keys = np.array(KEYS)
    phi = np.zeros(len(KEYS))
    for x, t0, t1 in SWEEPS:
        phi += 2 * np.pi * ((keys * x) % P) / P * float(ease((s - t0) / (t1 - t0)))
    return phi


def sweep_arcs(s):
    """For each sweep that has started: (start angles, swept angles, index)."""
    keys = np.array(KEYS)
    arcs, base = [], np.zeros(len(KEYS))
    for j, (x, t0, t1) in enumerate(SWEEPS):
        full = 2 * np.pi * ((keys * x) % P) / P
        e = float(ease((s - t0) / (t1 - t0)))
        if e > 0:
            arcs.append((base.copy(), full * e, j))
        base = base + full
    return arcs


def bead_glass(dx, dy, radius):
    """
    Shading terms of a glass sphere of `radius` px at offsets (dx, dy) from its
    centre: coverage, specular, rim (Fresnel), core and caustic, each (N, h, w).
    """
    r = np.sqrt(dx * dx + dy * dy) / radius
    cover = np.clip((1 - r) * radius + 0.5, 0, 1)
    nx, ny = np.clip(dx / radius, -1, 1), np.clip(dy / radius, -1, 1)
    nz = np.sqrt(np.clip(1 - nx * nx - ny * ny, 0, 1))
    h = np.array([-0.30, -0.38, 1.35])
    h /= np.linalg.norm(h)
    spec = np.clip(nx * h[0] + ny * h[1] + nz * h[2], 0, 1) ** 46
    rim = (1 - nz) ** 2.2
    core = nz**3
    caustic = np.exp(-((nx - 0.34) ** 2 + (ny - 0.40) ** 2) / 0.05)
    return cover, spec, rim, core, caustic


def draw_beads(canvas, xs, ys, radius, colours, gains):
    """Add glowing glass beads (emission) to a float RGB canvas, in place."""
    n = len(xs)
    if n == 0:
        return
    half = int(np.ceil(radius)) + 2
    size = 2 * half + 1
    x0 = np.floor(xs).astype(int) - half
    y0 = np.floor(ys).astype(int) - half
    grid = np.arange(size, dtype=np.float32)
    dx = grid[None, None, :] - (xs - x0)[:, None, None]
    dy = grid[None, :, None] - (ys - y0)[:, None, None]
    cover, spec, rim, core, caustic = bead_glass(dx, dy, radius)
    body = 0.22 * core + 1.15 * rim + 0.85 * caustic + 0.10
    emit = cover[..., None] * (
        colours[:, None, None, :] * body[..., None] + 1.7 * spec[..., None]
    )
    emit *= gains[:, None, None, None]
    height, width = canvas.shape[:2]
    for i in range(n):
        ya, xa = y0[i], x0[i]
        yb, xb = ya + size, xa + size
        if xb <= 0 or yb <= 0 or xa >= width or ya >= height:
            continue
        cy0, cx0 = max(ya, 0), max(xa, 0)
        cy1, cx1 = min(yb, height), min(xb, width)
        canvas[cy0:cy1, cx0:cx1] += emit[i, cy0 - ya : cy1 - ya, cx0 - xa : cx1 - xa]


def pt(x, y):
    return int(round(x * SUB)), int(round(y * SUB))


def ink(rgb, level):
    """A uint8 RGB colour for the line-art layer."""
    return tuple(int(np.clip(255 * level * c, 0, 255)) for c in rgb)


def generate(settings: ImageProcessingSettings = None):
    """
    Grokking's modular-addition circuit (Nanda et al., "Progress measures for grokking via
    mechanistic interpretability", ICLR 2023), as a 15 s one-shot. A one-layer transformer
    trained on 30% of the 113^2 = 12,769 sums a + b mod 113 embeds each number n as
    (cos w_k n, sin w_k n), w_k = 2 pi k / 113, at five key frequencies k = 14, 35, 41, 42, 52;
    it composes rotations to get cos/sin w_k(a + b) and scores each c by
    sum_k cos w_k(a + b - c), which peaks only at c = a + b mod 113.

    Picture: five clocks, one per key frequency (k = 14 large, the others small), 113 glass
    beads each, bead n at angle w_k n clockwise from the top. 0-3.1 s the beads drift as a
    jumble (each a fixed random offset, swirled and wobbled by sinusoids in t, the only use
    of settings.rng besides the stagger) and pull into the rings, staggered per number. Then
    every hand turns by (k x mod 113) / 113 of a turn for x = 47, then 85 (landing on 19 on
    every clock), then 101 (landing on 7), each sweep smoothstepped, its arc drawn. The panel
    below draws, live from the hand angles phi_k(t), the five waves cos(phi_k - w_k c) and
    their mean at integer c as stems topped by glass beads: aligned at 0, 47, 19 and 7,
    smeared mid-sweep. Every frame is a closed form in s = 15 frame / 899.

    Render: NumPy/OpenCV on the CPU, WORKERS threads. Line art (rings, hands, arcs, waves)
    is drawn anti-aliased with sub-pixel coordinates on a uint8 layer and added as emission;
    beads are shaded analytically as glass spheres (Fresnel rim, specular, caustic, core) in
    vectorised patches; a two-scale bloom at quarter size; tone map 1 - exp(-x); LaTeX text
    (common.video.latex_mask) over a soft dark halo. The posted video is `--seed 0`, frames
    and soundtrack (default audio seed).
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    keys = np.array(KEYS)
    numbers = np.arange(P)

    # --- Clocks: centres, radii, bead angles ----------------------------------------
    centres = [(CX, CY)] + [(x, SMALL_Y) for x in SMALL_X]
    radii = [R] + [SMALL_R] * 4
    bead_radii = [BEAD_R] + [SMALL_BEAD_R] * 4
    theta = 2 * np.pi * ((keys[:, None] * numbers[None, :]) % P) / P  # (5, 113)

    # the jumble: one random offset per number (shared by all clocks, scaled), swirl
    # and wobble phases, and a stagger for the gathering
    offset = rng.normal(0, 0.55, (P, 2))
    offset *= np.minimum(1, 1.05 / np.linalg.norm(offset, axis=1))[:, None]
    wobble_f = rng.uniform(0.25, 0.7, (P, 2))
    wobble_p = rng.uniform(0, 2 * np.pi, (P, 2))
    stagger = rng.uniform(0, 1, P)
    swirl = rng.choice([-1.0, 1.0])

    lut = palette_lut(PALETTE, 512)
    base_colour = lut[(numbers * 511 // P)]  # (113, 3) RGB
    wave_colour = lut[(np.arange(len(KEYS)) * 511 // len(KEYS))]

    def bead_positions(s):
        """(5, 113) x and y of every bead at time s."""
        g0, g1 = GATHER
        u = ease((s - g0 - 1.25 * stagger) / (g1 - g0 - 1.25))
        wob = 0.10 * np.sin(2 * np.pi * wobble_f * s + wobble_p)
        ang = swirl * (0.55 * s + 1.6 * (1 - u))
        ca, sa = np.cos(ang), np.sin(ang)
        jx = (ca * offset[:, 0] - sa * offset[:, 1]) + wob[:, 0]
        jy = (sa * offset[:, 0] + ca * offset[:, 1]) + wob[:, 1]
        xs, ys = np.empty((5, P)), np.empty((5, P))
        for j, ((cx, cy), rad) in enumerate(zip(centres, radii)):
            rx, ry = cx + rad * np.sin(theta[j]), cy - rad * np.cos(theta[j])
            xs[j] = (1 - u) * (cx + rad * jx) + u * rx
            ys[j] = (1 - u) * (cy + rad * jy) + u * ry
        return xs, ys, u

    # --- Static layers ----------------------------------------------------------------
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    haze = np.exp(-(((cols - CX) / 560) ** 2) - ((rows - (CY + 250)) / 820) ** 2)
    background = (BG[None, None, :] + haze[..., None] * HAZE[None, None, :]).astype(
        np.float32
    )
    del rows, cols, haze

    tracks = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    for j, ((cx, cy), rad) in enumerate(zip(centres, radii)):
        cv2.circle(
            tracks,
            pt(cx, cy),
            int(round(rad * SUB)),
            ink(PALE, 0.22),
            2 if j == 0 else 1,
            cv2.LINE_AA,
            SHIFT,
        )
        if j == 0:  # hour ticks on the big dial, outside the beads
            for m in range(12):
                a = 2 * np.pi * m / 12
                p0 = pt(cx + (rad + 14) * np.sin(a), cy - (rad + 14) * np.cos(a))
                p1 = pt(cx + (rad + 22) * np.sin(a), cy - (rad + 22) * np.cos(a))
                cv2.line(tracks, p0, p1, ink(PALE, 0.3), 1, cv2.LINE_AA, SHIFT)
    tracks_f = tracks.astype(np.float32) * (LINE_GAIN / 255)
    baseline = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    cv2.line(
        baseline,
        pt(WAVE_X0 - 14, WAVE_Y),
        pt(WAVE_X1 + 14, WAVE_Y),
        ink(PALE, 0.2),
        1,
        cv2.LINE_AA,
        SHIFT,
    )
    baseline_f = baseline.astype(np.float32) * (LINE_GAIN / 255)
    del tracks, baseline

    # --- Text, built once ------------------------------------------------------------
    num_masks = [latex_mask(rf"${n}$", 40) for n in range(P)]
    k_masks = [latex_mask(rf"$k = {k}$", 34 if j else 38) for j, k in enumerate(KEYS)]
    texts = {
        "intro1": latex_mask(
            r"$\mathrm{inside\ a\ small\ AI\ that\ learned\ to\ add}$", 50
        ),
        "intro2": latex_mask(
            r"$n\ \mapsto\ (\cos w_k n,\ \sin w_k n),\quad w_k = \frac{2\pi k}{113}$",
            46,
        ),
        "q1": latex_mask(rf"${A} + {B} = \ ?$", 58),
        "a1": latex_mask(
            rf"${A} + {B} = {A + B} \equiv {ANSWER_1}\ \ (\mathrm{{mod}}\ {P})$", 58
        ),
        "q2": latex_mask(rf"${ANSWER_1} + {D} = \ ?$", 52),
        "a2": latex_mask(rf"${ANSWER_1} + {D} = {ANSWER_1 + D} \equiv {ANSWER_2}$", 52),
        "end1": latex_mask(r"$\mathrm{shown\ 30\%\ of\ all\ 12{,}769\ sums{,}}$", 52),
        "end2": latex_mask(r"$\mathrm{it\ built\ five\ clocks\ on\ its\ own}$", 52),
        "formula": latex_mask(
            r"$\mathrm{score}(c) = \sum_k\ \cos\, w_k(a + b - c)$", 44
        ),
    }

    # highlights: (number, colour, on, off); a landing flares
    highlights = (
        (A, CYAN, QUESTION, 8.6),
        (B, MAGENTA, QUESTION, 8.6),
        (ANSWER_1, GOLD, SWEEPS[1][2] - 0.05, 11.3),
        (D, MAGENTA, SECOND + 0.1, 11.6),
        (ANSWER_2, GOLD, SWEEPS[2][2] - 0.05, 99.0),
    )
    landings = (SWEEPS[0][2], SWEEPS[1][2], SWEEPS[2][2])

    c_int = np.arange(P)
    c_fine = np.linspace(0, P - 1, 4 * (P - 1) + 1)

    def wave_x(c):
        return WAVE_X0 + (WAVE_X1 - WAVE_X0) * c / (P - 1)

    def render(frame):
        s = DURATION * frame / (FRAME_COUNT - 1)
        canvas = background.copy()
        lines = np.zeros((HEIGHT, WIDTH, 3), np.uint8)

        xs, ys, u = bead_positions(s)
        formed = float(ease((s - 2.6) / 0.6))
        canvas += formed * tracks_f
        phi = hand_angles(s)

        # bead colours and gains: base palette, highlights, a glint sweeping the dial
        mix = np.zeros((P, 3))
        weight = np.zeros(P)
        gain = np.full(P, 1.15)
        flare = sum(2.2 * np.exp(-(s - t) / 0.35) if s >= t else 0.0 for t in landings)
        for n, rgb, t_on, t_off in highlights:
            h = window(s, t_on, t_off, 0.35, 0.45)
            if h > 0:
                mix[n] += h * rgb
                weight[n] += h
                gain[n] += h * (1.6 + (flare if n in (ANSWER_1, ANSWER_2, A) else 0))
        colours = base_colour * (1 - np.clip(weight, 0, 1))[:, None] + mix

        for j, ((cx, cy), rad) in enumerate(zip(centres, radii)):
            glint = 1 + 0.8 * formed * np.exp(
                -((np.angle(np.exp(1j * (theta[j] - 1.3 * s - 0.4 * j)))) ** 2) / 0.04
            )
            g = gain * glint * (1.0 if j == 0 else 1.25)
            draw_beads(canvas, xs[j], ys[j], bead_radii[j], colours, g)

            # hand, hub and sweep arcs
            hand_alpha = float(ease((s - 3.0) / 0.5))
            if hand_alpha > 0:
                tip = rad - (16 if j == 0 else 7)
                hx, hy = cx + tip * np.sin(phi[j]), cy - tip * np.cos(phi[j])
                cv2.line(
                    lines,
                    pt(cx, cy),
                    pt(hx, hy),
                    ink(WHITE, 0.75 * hand_alpha),
                    3 if j == 0 else 2,
                    cv2.LINE_AA,
                    SHIFT,
                )
                cv2.circle(
                    lines,
                    pt(cx, cy),
                    int((7 if j == 0 else 4) * SUB),
                    ink(WHITE, 0.6 * hand_alpha),
                    -1,
                    cv2.LINE_AA,
                    SHIFT,
                )
            for start, swept, k in sweep_arcs(s):
                t1 = SWEEPS[k][2]
                fade = 1 - float(ease((s - (t1 + 1.2)) / 0.8))
                if fade <= 0:
                    continue
                arc_r = rad * (0.74 - 0.08 * (k % 2))
                rgb = CYAN if k == 0 else MAGENTA
                a0 = np.degrees(start[j]) - 90
                cv2.ellipse(
                    lines,
                    pt(cx, cy),
                    pt(arc_r, arc_r),
                    0,
                    a0,
                    a0 + np.degrees(swept[j]),
                    ink(rgb, 0.8 * fade),
                    3 if j == 0 else 2,
                    cv2.LINE_AA,
                    SHIFT,
                )

        # the readout panel: five waves and their mean, live from the hand angles
        panel = float(ease((s - 1.0) / 0.9))
        score = np.zeros(P)
        if panel > 0:
            canvas += panel * baseline_f
            waves_fine = np.cos(phi[:, None] - 2 * np.pi * keys[:, None] * c_fine / P)
            for j in range(len(KEYS)):
                yy = WAVE_Y - 0.55 * WAVE_AMP * waves_fine[j]
                poly = np.stack([wave_x(c_fine), yy], 1) * SUB
                cv2.polylines(
                    lines,
                    [np.round(poly).astype(np.int32)],
                    False,
                    ink(wave_colour[j], 0.13 * panel),
                    1,
                    cv2.LINE_AA,
                    SHIFT,
                )
            score = np.cos(
                phi[:, None] - 2 * np.pi * keys[:, None] * c_int[None, :] / P
            ).mean(0)
            peakness = np.clip((score - 0.55) / 0.45, 0, 1) ** 2
            for c in range(P):
                x = wave_x(c)
                level = 0.35 + 0.3 * max(score[c], 0) + 0.4 * peakness[c]
                rgb = PALE * (1 - peakness[c]) + GOLD * peakness[c]
                cv2.line(
                    lines,
                    pt(x, WAVE_Y),
                    pt(x, WAVE_Y - WAVE_AMP * score[c]),
                    ink(rgb, level * panel),
                    2 if peakness[c] < 0.3 else 4,
                    cv2.LINE_AA,
                    SHIFT,
                )
            stem_col = (
                PALE[None, :] * (1 - peakness[:, None])
                + GOLD[None, :] * peakness[:, None]
            )
            draw_beads(
                canvas,
                wave_x(c_int).astype(np.float64),
                WAVE_Y - WAVE_AMP * score,
                STEM_BEAD_R,
                stem_col,
                panel * (0.7 + 2.2 * peakness),
            )

        canvas += lines.astype(np.float32) * (LINE_GAIN / 255)

        # bloom at quarter size, then tone map
        small = cv2.resize(
            canvas, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA
        )
        bloom = 0.55 * cv2.GaussianBlur(small, (0, 0), 1.6) + 0.45 * cv2.GaussianBlur(
            small, (0, 0), 7.0
        )
        canvas += cv2.resize(bloom, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        image = 1.0 - np.exp(-EXPOSURE * canvas)

        # --- text: (mask, x, y, alpha, colour), over a soft dark halo ----------------
        items = []

        def put(mask, x, y, alpha, rgb=TEXT_RGB, anchor="centre"):
            if alpha > 0.003:
                items.append((mask, int(x), int(y), alpha, rgb, anchor))

        intro = window(s, INTRO[0], INTRO[1], 0.4, 0.35)
        put(texts["intro1"], CX, TEXT_Y1, intro)
        put(texts["intro2"], CX, TEXT_Y2 - 6, intro)
        q1 = window(s, QUESTION, END_TEXT - 0.5, 0.35, 0.4)
        # the question fades out, then the answer fades in (no crossfade of glyphs)
        t1, t2 = SWEEPS[1][2] + 0.05, SWEEPS[2][2] + 0.05
        put(texts["q1"], CX, TEXT_Y1, q1 * (1 - float(ease((s - t1) / 0.15))))
        put(
            texts["a1"],
            CX,
            TEXT_Y1,
            q1 * float(ease((s - t1 - 0.12) / 0.25)),
            ANSWER_RGB,
        )
        q2 = window(s, SECOND, END_TEXT - 0.5, 0.35, 0.4)
        put(texts["q2"], CX, TEXT_Y2 + 8, q2 * (1 - float(ease((s - t2) / 0.15))))
        put(
            texts["a2"],
            CX,
            TEXT_Y2 + 8,
            q2 * float(ease((s - t2 - 0.12) / 0.25)),
            ANSWER_RGB,
        )
        end = float(ease((s - END_TEXT) / 0.5))
        put(texts["end1"], CX, TEXT_Y1, end)
        put(texts["end2"], CX, TEXT_Y2, end)
        put(texts["formula"], CX, FORMULA_Y, float(ease((s - 2.0) / 0.6)))

        labels = float(ease((s - 3.0) / 0.5))
        for j, ((cx, cy), rad) in enumerate(zip(centres, radii)):
            if j == 0:
                put(k_masks[0], cx, cy + 0.42 * rad, labels, PALE)
            else:
                put(k_masks[j], cx, cy + rad + 16, labels, PALE)
        put(num_masks[0], CX, CY - R - 26 - num_masks[0].shape[0], labels * 0.8, PALE)
        for n, rgb, t_on, t_off in highlights:
            h = window(s, t_on, t_off, 0.35, 0.45)
            if h > 0 and n != 0:
                a = theta[0, n]
                lx = CX + (R + 38) * np.sin(a)
                ly = CY - (R + 38) * np.cos(a) - num_masks[n].shape[0] / 2
                put(num_masks[n], lx, ly, h, rgb)
        if panel > 0:
            c_peak = int(np.argmax(score))
            clear = float(np.clip((score[c_peak] - 0.88) / 0.1, 0, 1))
            m = num_masks[c_peak]
            px = np.clip(wave_x(c_peak), 40, WIDTH - 40)
            put(
                m,
                px + 12,
                WAVE_Y - WAVE_AMP * score[c_peak] - m.shape[0] + 6,
                panel * clear,
                GOLD,
                "left",
            )

        if items:
            alpha = np.zeros((HEIGHT, WIDTH, 1), np.float32)
            for mask, x, y, a, rgb, anchor in items:
                blit_mask(alpha, mask, x, y, (1.0,), a, anchor)
            small_a = cv2.resize(
                alpha[..., 0], (WIDTH // 4, HEIGHT // 4), cv2.INTER_AREA
            )
            halo = 2.6 * cv2.GaussianBlur(
                small_a, (0, 0), 3.0
            ) + 1.6 * cv2.GaussianBlur(small_a, (0, 0), 9.0)
            halo = np.clip(cv2.resize(halo, (WIDTH, HEIGHT)), 0, 1)
            image *= 1 - 0.88 * halo[..., None]
            for mask, x, y, a, rgb, anchor in items:
                blit_mask(image, mask, x, y, rgb, a, anchor)

        fade = 1 - float(ease((s - (DURATION - FADE_OUT)) / FADE_OUT))
        return 255.0 * image * fade

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        rgb=True,
        workers=WORKERS,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    track = soundtrack(settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def degree_of(n):
    """A number's note: 0..112 spread over ten scale degrees."""
    return int(round(9 * n / (P - 1)))


def soundtrack(rng):
    """
    Ambient: a slow lydian pad bed (one chord per scene: I, II at the question, I at the
    first answer, vi at the second question, I at the second answer) with a soft choir
    ("u") swelling in whenever the five clocks agree on an answer. The lead is a kalimba
    playing the maths: one note per clock as its ring closes (rising), the two addends
    when the question appears, a soft tick each time the big hand passes an hour mark
    during a sweep (from the same hand angle), the number at each landing (pitch from
    its value), and a five-note arpeggio, one per clock, under the closing line.
    One-shot: circular=False everywhere, master(loop=False).
    """
    scale = Scale(int(rng.choice(ROOTS)), "lydian")
    track = audio.silence(DURATION)

    def kal(degree, when, velocity, position=0.0, octave=1):
        when += float(rng.normal(0, 0.006))
        note = audio.kalimba(scale.hz(degree, octave), round(velocity, 2), 2.6)
        audio.add(track, audio.pan(note, position), max(when, 0.0), circular=False)

    # pad bed
    for i, (start, degree) in enumerate(CHORDS):
        stop = CHORDS[i + 1][0] if i + 1 < len(CHORDS) else DURATION
        length = stop - start + 0.6
        for m, midi in enumerate(scale.chord(degree, 3)):
            hz = float(audio.midi_to_hz(midi))
            held = audio.pad(hz, length, 0.2 if m else 0.24, 1.1, 2.0, 0.3)
            audio.add(track, held, max(start - 0.4, 0.0), circular=False)
        low = audio.pad(scale.hz(degree, -1), length, 0.16, 1.4, 2.0, 0.2)
        audio.add(track, low, max(start - 0.4, 0.0), circular=False)
    for when in (SWEEPS[1][2], SWEEPS[2][2]):  # the clocks agree
        for midi in scale.chord(0, 3, 1):
            voice = audio.choir(float(audio.midi_to_hz(midi)), 2.6, 0.17, 0.5, 2.2, "u")
            audio.add(track, voice, when - 0.15, circular=False)

    # kalimba: rings closing, one per clock
    for j, degree in enumerate((0, 2, 4, 6, 7)):
        kal(degree, 2.45 + 0.16 * j, 0.34, -0.6 + 0.3 * j)
    # the question: both addends
    kal(degree_of(A), QUESTION + 0.05, 0.42, -0.3)
    kal(degree_of(B), QUESTION + 0.32, 0.38, 0.3)
    kal(degree_of(D), SECOND + 0.15, 0.38, 0.3)
    # ticks as the big hand passes each hour mark (from the same closed form)
    s = np.linspace(0, DURATION, 30001)
    phi = np.array([hand_angles(x)[0] for x in s])
    hours = np.floor(phi / (2 * np.pi / 12))
    for i in np.flatnonzero(np.diff(hours) > 0):
        kal(9 + (int(hours[i + 1]) % 2), s[i + 1], 0.12, 0.25, 1)
    # landings
    for (x, t0, t1), n in zip(SWEEPS, (A, ANSWER_1, ANSWER_2)):
        kal(degree_of(n), t1 + 0.02, 0.5 if n != A else 0.42, 0.0)
        kal(degree_of(n), t1 + 0.02, 0.26, 0.0, 0)
    # closing: one note per clock
    for j, degree in enumerate((7, 6, 4, 2, 0)):
        kal(degree, END_TEXT + 0.3 + 0.22 * j, 0.36, 0.6 - 0.3 * j)

    track = audio.highpass(track, 60.0, circular=False)
    track = audio.lowpass(track, 5600.0, circular=False)
    track = audio.delay(track, 0.375, feedback=0.28, wet=0.14, circular=False)
    track = audio.reverb(track, rng, rt60=4.2, wet=0.4, tone=3800.0, circular=False)
    logger.info(f"Soundtrack: kalimba over a lydian pad, root MIDI {scale.root}")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
