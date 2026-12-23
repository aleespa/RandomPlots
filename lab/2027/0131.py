"""
An AI Solved This Olympiad Problem in 19 Seconds

Problem 4 of the 2024 International Mathematical Olympiad: draw a triangle, its
incircle and circumcircle, mark six more points, and prove that the pink angle and
the orange angle always add up to 180°. Here the triangle never stops changing shape,
and the sum never moves.

Google DeepMind's AI AlphaGeometry 2 proved it within 19 seconds of receiving the
problem in formal language. Its key move was one extra point: E on the line BI with a
right angle at E. Together with AlphaProof, the AI scored 28 of 42 at IMO 2024,
silver-medal level.

Listen: a choir holds the chords; a marimba note marks every 3° the pink angle turns.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#alphageometry #imo2024 #geometry #mathart #randomplots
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
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "An AI proved this\nin 19 seconds"
HOOK_Y = 238
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 5.36  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)
WORKERS = 6  # other renders share the machine

# --- The triangle -----------------------------------------------------------------
# Vertices on a fixed circumcircle (unit circle), by the triangle's angles in degrees:
# P (the arc midpoint of BC) sits at the bottom, B at -90 - A, C at -90 + A.
ANGLE_A = (70.0, 85.0)  # range of the angle at A (the largest: AB < AC < BC)
W_MIN, W_MARGIN, W_MAX = (
    0.07,
    0.035,
    0.14,
)  # B = (180 - A)(1/2 + w): keeps C < B < A apart
SWAY = 7.0  # degrees the whole figure rocks
STOP = (13.0, 14.2)  # s: the motion eases to rest

# --- Layout (px) --------------------------------------------------------------------
CX, CY, R = 500.0, 878.0, 422.0  # circumcircle on screen
TOP_Y = 236  # the captions at the top, after the hook
READ_Y = 1392  # the two live angle readouts
SUM_Y = 1474  # the equation under them
LABEL_SIZE = 56
FADE_OUT = 0.35

# --- Story (s) ------------------------------------------------------------------------
READ_IN = (-1.0, -0.5)  # on screen from frame 0
SUM_IN = (1.1, 1.6)
CAPTIONS = (  # (start, end, lines): never two at once
    (3.2, 5.95, ("IMO\\ 2024{,}\\ Problem\\ 4", "any\\ triangle\\ with\\ #")),
    (6.3, 10.25, ("AlphaGeometry\\ 2\\ added\\ one\\ point", "#")),
    (
        10.6,
        99.0,
        ("Proof\\ found\\ in\\ 19\\ seconds", "AI\\ scored\\ 28/42\\ at\\ IMO\\ 2024"),
    ),
)
E_IN = (6.3, 7.2)  # the AI's extra point appears

# --- Look: dark glass -------------------------------------------------------------
BG_TOP = np.array([0.010, 0.014, 0.030])  # linear BGR
BG_GLOW = np.array([0.030, 0.020, 0.012])
ICE = np.array([1.00, 0.86, 0.62])  # circumcircle and triangle (BGR)
TEAL = np.array([0.80, 0.85, 0.30])  # incircle and the two tangent lines
ROSE = np.array([0.75, 0.30, 1.10])  # angle KIL
AMBER = np.array([0.18, 0.62, 1.15])  # angle YPX
GOLD = np.array([0.30, 0.85, 1.20])  # the AI's point E
DIM = np.array([0.55, 0.50, 0.45])  # the bisector AP
TEXT = np.array([1.6, 1.55, 1.5])
GLINT = np.array([1.7, 1.7, 1.7])  # specular streaks on the circles
HEAD = 1.75  # headroom: uint8 canvases hold colour / HEAD
EXPOSURE = 1.15


def triangle_angles(tau, phases):
    """The triangle's angles (A, B, C) in degrees and the sway, at motion time tau."""
    p = phases
    a_mid, a_amp = np.mean(ANGLE_A), (ANGLE_A[1] - ANGLE_A[0]) / 2
    sa = 0.72 * np.sin(0.55 * tau + p[0]) + 0.28 * np.sin(1.31 * tau + p[1])
    ang_a = a_mid + a_amp * sa
    rest = 180.0 - ang_a
    w_max = min(ang_a / rest - 0.5 - W_MARGIN, W_MAX)
    sw = 0.5 + 0.5 * (0.7 * np.sin(0.83 * tau + p[2]) + 0.3 * np.sin(1.7 * tau + p[3]))
    w = W_MIN + (w_max - W_MIN) * sw
    ang_b = rest * (0.5 + w)
    sway = SWAY * np.sin(0.47 * tau + p[4])
    return ang_a, ang_b, 180.0 - ang_a - ang_b, sway


def geometry(ang_a, ang_b, sway):
    """
    Every point of IMO 2024 Problem 4 in unit-circumcircle coordinates (y up).
    Returns a dict of 2-vectors plus the inradius r and both angles in degrees.
    """
    th = np.radians(
        np.array([-90 + ang_a + 2 * ang_b, -90 - ang_a, -90 + ang_a]) + sway
    )
    A, B, C = (np.array([np.cos(t), np.sin(t)]) for t in th)
    a, b, c = np.linalg.norm(B - C), np.linalg.norm(C - A), np.linalg.norm(A - B)
    I = (a * A + b * B + c * C) / (a + b + c)
    u, v = B - A, C - A
    r = abs(u[0] * v[1] - u[1] * v[0]) / (a + b + c)

    def far_tangent(p0, p1):
        """Where the tangent to the incircle parallel to p0p1, on its far side, meets BC."""
        d = (p1 - p0) / np.linalg.norm(p1 - p0)
        n = np.array([-d[1], d[0]])
        if np.dot(I - p0, n) < 0:
            n = -n
        q = I + r * n  # its point of tangency
        s, k = np.linalg.solve(np.array([d, B - C]).T, B - q)
        return B + k * (C - B), q

    X, TX = far_tangent(A, C)
    Y, TY = far_tangent(A, B)
    d = (I - A) / np.linalg.norm(I - A)
    P = A - 2 * np.dot(A, d) * d  # second meeting of AI with the circumcircle
    K, L = (A + C) / 2, (A + B) / 2
    e = (I - B) / np.linalg.norm(I - B)
    E = B + np.dot(A - B, e) * e  # on line BI with angle AEB = 90 degrees

    def angle(o, p, q):
        p, q = p - o, q - o
        return np.degrees(
            np.arccos(np.dot(p, q) / np.linalg.norm(p) / np.linalg.norm(q))
        )

    pts = dict(A=A, B=B, C=C, I=I, X=X, Y=Y, P=P, K=K, L=L, E=E, TX=TX, TY=TY)
    return pts, r, angle(I, K, L), angle(P, Y, X)


def motion_time(s):
    """Motion clock: runs at 1 per second, then eases to rest over STOP."""
    grid = np.linspace(0, DURATION, 3001)
    speed = 1 - smoothstep((grid - STOP[0]) / (STOP[1] - STOP[0]))
    tau = np.concatenate([[0], np.cumsum((speed[1:] + speed[:-1]) / 2 * np.diff(grid))])
    return np.interp(s, grid, tau)


def bead_sprites(radius, tint):
    """
    A glass bead (dark tinted body, Fresnel rim, specular from the upper left) as
    4x4 subpixel-shifted (premultiplied colour, alpha) sprites.
    """
    size = int(np.ceil(radius * 3)) * 2 + 1
    half = size // 2
    sprites = {}
    for oy in range(4):
        for ox in range(4):
            yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
            dx = (xx - half - ox / 4) / radius
            dy = (yy - half - oy / 4) / radius
            rr = np.sqrt(dx * dx + dy * dy)
            cover = np.clip((1 - rr) * radius + 0.5, 0, 1)
            nz = np.sqrt(np.clip(1 - rr * rr, 0, 1))
            light = np.array([-0.45, -0.6, 0.66])
            light /= np.linalg.norm(light)
            half_v = light + np.array([0, 0, 1.0])
            half_v /= np.linalg.norm(half_v)
            ndh = np.clip(dx * half_v[0] + dy * half_v[1] + nz * half_v[2], 0, 1)
            spec = ndh**60 * 3.5
            rim = (1 - nz) ** 2.5 * 1.6
            body = 0.18 + 0.35 * np.clip(-(dx * 0.4 + dy * 0.6) + 0.3, 0, 1)  # caustic
            colour = cover[..., None] * (
                tint[None, None, :] * (body + rim)[..., None] + spec[..., None]
            )
            halo = 0.35 * np.exp(-((rr - 1.0).clip(0) ** 2) * 2.2) * (1 - cover)
            colour += halo[..., None] * tint[None, None, :]
            sprites[(ox, oy)] = (
                colour.astype(np.float32),
                0.85 * cover.astype(np.float32),
            )
    return sprites, half


def number_glyphs(size):
    """Masks for 0..9 in equal cells, '.', and a degree sign, on one baseline."""
    row = latex_mask(r"$0\,1\,2\,3\,4\,5\,6\,7\,8\,9$", size)
    ink = row.max(0) > 0.02
    edges = np.flatnonzero(np.diff(ink.astype(int)))
    starts, ends = edges[0::2] + 1, edges[1::2] + 1
    cell = int(0.5 * size) + 3
    digits = []
    for a, b in zip(starts, ends):
        box = np.zeros((row.shape[0], cell), np.float32)
        x = (cell - (b - a)) // 2
        box[:, x : x + b - a] = row[:, a:b]
        digits.append(box)
    assert len(digits) == 10, len(digits)
    dot = latex_mask(r"$.$", size)
    degree = latex_mask(r"$^{\circ}$", size)
    return digits, dot, degree


def compose(parts, height):
    """
    Lay masks side by side on a common baseline. parts: (mask, align) with align
    'base' (bottom on the baseline) or 'top' (top at the digits' top), plus gaps (int).
    """
    width = sum(p if isinstance(p, int) else p[0].shape[1] for p in parts)
    out = np.zeros((height, width), np.float32)
    x = 0
    for p in parts:
        if isinstance(p, int):
            x += p
            continue
        m, align = p
        h, w = m.shape
        y = height - h if align == "base" else 0
        out[max(y, 0) : max(y, 0) + min(h, height), x : x + w] = np.maximum(
            out[max(y, 0) : max(y, 0) + min(h, height), x : x + w], m[-min(h, height) :]
        )
        x += w
    return out


def generate(settings: ImageProcessingSettings = None):
    """
    IMO 2024 Problem 4, live. ABC has AB < AC < BC, incentre I and incircle w; X on
    BC (not C) where the tangent to w parallel to AC meets BC, Y on BC (not B) where
    the tangent parallel to AB meets it; P is the second meeting of AI with the
    circumcircle; K, L are the midpoints of AC, AB. Then angle KIL + angle YPX = 180.

    Geometry: the vertices sit on a fixed unit circumcircle, placed by the triangle's
    angles (P, the arc midpoint of BC, stays at the bottom up to a slow sway). The
    angle at A is a sum of two sines of a motion clock tau, B = (180 - A)(1/2 + w) with
    w kept inside (W_MIN, min(A/(180 - A) - 1/2 - W_MARGIN, W_MAX)) so
    C < B < A at every instant.
    tau runs at 1/s and eases to rest over STOP (a one-shot). Each frame recomputes
    every point in closed form (incentre by side-weighted average, the far tangent
    lines through I + r n, P by reflecting along AI, E as the foot of A on BI) and
    the readouts show the two angles to 0.1 degree; generate() asserts at startup that
    the true sum is 180 to 1e-9 and the displayed tenths add to 180.0 in every frame.
    From E_IN the AI's auxiliary point E (on BI, angle AEB = 90, as AlphaGeometry 2
    constructed it) joins in gold with its right-angle mark.

    Rendering: CPU, cv2 on WORKERS threads. Each colour group is drawn at 1x with
    anti-aliased sub-pixel lines into uint8 masks (a thin core and a wide glow), mixed
    in linear light over a dark gradient; angle wedges are translucent glass fills
    with bright edges; points are glass-bead sprites (Fresnel rim, specular, 4x4
    sub-pixel offsets); circles get a specular glint facing the upper-left light. A
    two-scale bloom at 1/4 size, a soft dark halo under all text, then 1 - exp(-x).
    Text (labels, readouts, captions) is LaTeX via latex_mask, built once; readout
    digits are composed from cached glyphs. settings.rng draws the five motion phases
    (final render: --seed 0).
    """
    settings = settings or ImageProcessingSettings(1)
    phases = settings.rng.uniform(0, 2 * np.pi, 5)

    # --- Every frame's geometry, up front (cheap), and the theorem check ----------
    times = DURATION * np.arange(FRAME_COUNT) / (FRAME_COUNT - 1)
    taus = motion_time(times)
    frames_geo = []
    for tau in taus:
        ang_a, ang_b, ang_c, sway = triangle_angles(tau, phases)
        assert ang_c + 1 < ang_b + 1 < ang_a, (ang_a, ang_b, ang_c)
        pts, r, kil, ypx = geometry(ang_a, ang_b, sway)
        assert abs(kil + ypx - 180) < 1e-9, kil + ypx
        k10, y10 = round(kil * 10), round(ypx * 10)
        assert k10 + y10 == 1800, (kil, ypx)
        frames_geo.append((pts, r, k10, y10))
    kils = np.array([g[2] for g in frames_geo]) / 10
    logger.info(f"Angle KIL from {kils.min():.1f} to {kils.max():.1f} degrees")

    def to_screen(p):
        return np.array([CX + R * p[0], CY - R * p[1]])

    # --- Text, built once ------------------------------------------------------------
    labels = {k: latex_mask(rf"$\mathbfit{{{k}}}$", LABEL_SIZE) for k in "ABCIPKLXYE"}
    digits, dot, degree = number_glyphs(64)
    dh = digits[0].shape[0]
    kil_prefix = latex_mask(r"$\angle KIL =$", 64)
    ypx_prefix = latex_mask(r"$\angle YPX =$", 64)
    sum_mask = latex_mask(r"$\angle KIL + \angle YPX = 180^{\circ}$", 66)
    cond_mask = latex_mask(r"$AB < AC < BC$", 60)
    e_mask = latex_mask(
        r"$E\ \mathrm{on}\ BI\ \mathrm{with}\ \angle AEB = 90^{\circ}$", 60
    )
    captions = []
    for start, end, lines in CAPTIONS:
        masks = []
        for line in lines:
            if line == "#":
                masks.append(cond_mask if start < 6 else e_mask)
            elif line.endswith("#"):
                word = latex_mask(
                    rf"$\mathrm{{{line[:-1].rstrip().removesuffix(chr(92))}}}$", 60
                )
                gap = np.zeros((cond_mask.shape[0], 22), np.float32)
                h = max(word.shape[0], cond_mask.shape[0])
                pad = lambda m: np.pad(m, ((h - m.shape[0], 0), (0, 0)))
                masks.append(np.hstack([pad(word), pad(gap), pad(cond_mask)]))
            else:
                masks.append(latex_mask(rf"$\mathrm{{{line}}}$", 62))
        captions.append((start, end, masks))

    def reading(prefix, tenths):
        whole, frac = divmod(int(tenths), 10)
        parts = [(prefix, "base"), 18]
        parts += [(digits[int(ch)], "base") for ch in str(whole)]
        parts += [(dot, "base"), (digits[frac], "base"), 2, (degree, "top")]
        return compose(parts, max(dh, prefix.shape[0]))

    beads = {
        "ice": bead_sprites(10.0, ICE),
        "teal": bead_sprites(8.0, TEAL),
        "rose": bead_sprites(9.0, ROSE),
        "amber": bead_sprites(9.0, AMBER),
        "gold": bead_sprites(11.0, GOLD),
    }

    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    glow = np.exp(-(((xx - CX) / 640) ** 2) - ((yy - CY) / 820) ** 2)
    background = (
        BG_TOP[None, None, :] * (1 - 0.4 * yy / HEIGHT)[..., None]
        + glow[..., None] * BG_GLOW[None, None, :]
    ).astype(np.float32)
    del yy, xx, glow
    SH = 4  # cv2 sub-pixel shift bits
    SCALE = 1 << SH

    def ip(p):
        return (int(round(p[0] * SCALE)), int(round(p[1] * SCALE)))

    def render(frame):
        s = times[frame]
        pts, r, k10, y10 = frames_geo[frame]
        sp = {k: to_screen(v) for k, v in pts.items()}
        e_alpha = float(smoothstep((s - E_IN[0]) / (E_IN[1] - E_IN[0])))
        pulse = 1 + 0.35 * np.exp(-(((s - E_IN[0] - 0.9) / 0.5) ** 2))

        # three uint8 BGR canvases (thin cores, wide glows, glass fills), colours
        # scaled by 1/HEAD so the brightest tint fits; mixed back in linear light below
        core = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        wide_c = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        fill = np.zeros((HEIGHT, WIDTH, 3), np.uint8)

        def col(tint, gain=1.0):
            return tuple(float(v) for v in np.clip(255 * gain * tint / HEAD, 0, 255))

        def line(tint, p, q, thin=2, wide=9, gain=1.0):
            cv2.line(core, ip(p), ip(q), col(tint, gain), thin, cv2.LINE_AA, SH)
            cv2.line(wide_c, ip(p), ip(q), col(tint, gain), wide, cv2.LINE_AA, SH)

        def circle(tint, centre, radius, thin=2, wide=11):
            cv2.circle(
                core, ip(centre), int(radius * SCALE), col(tint), thin, cv2.LINE_AA, SH
            )
            cv2.circle(
                wide_c,
                ip(centre),
                int(radius * SCALE),
                col(tint),
                wide,
                cv2.LINE_AA,
                SH,
            )
            # a specular streak where the rim faces the upper-left light
            cv2.ellipse(
                core,
                ip(centre),
                (int(radius * SCALE),) * 2,
                0,
                -142,
                -112,
                col(GLINT),
                3,
                cv2.LINE_AA,
                SH,
            )

        def wedge(tint, centre, p, q, radius):
            """A translucent glass sector between rays centre->p and centre->q."""
            a1 = np.degrees(np.arctan2(p[1] - centre[1], p[0] - centre[0]))
            a2 = np.degrees(np.arctan2(q[1] - centre[1], q[0] - centre[0]))
            span = (a2 - a1 + 540) % 360 - 180
            start, end = (a1, a1 + span) if span > 0 else (a1 + span, a1)
            arc = cv2.ellipse2Poly(
                (int(centre[0]), int(centre[1])),
                (int(radius), int(radius)),
                0,
                int(np.floor(start)),
                int(np.ceil(end)),
                2,
            )
            poly = np.vstack([[int(centre[0]), int(centre[1])], arc]).astype(np.int32)
            cv2.fillPoly(fill, [poly], col(tint), cv2.LINE_AA)
            cv2.polylines(
                core, [arc.astype(np.int32)], False, col(tint), 3, cv2.LINE_AA
            )
            cv2.polylines(
                wide_c, [arc.astype(np.int32)], False, col(tint), 12, cv2.LINE_AA
            )

        # the figure
        O = np.array([CX, CY])
        rad = r * R
        circle(ICE, O, R)
        line(DIM, sp["A"], sp["P"], 1, 5)
        for x, tang, par in (("X", "TX", ("A", "C")), ("Y", "TY", ("A", "B"))):
            d = sp[par[1]] - sp[par[0]]
            d /= np.linalg.norm(d)
            if np.dot(sp[tang] - sp[x], d) < 0:
                d = -d
            line(TEAL, sp[x] - 45 * d, sp[tang] + 1.1 * rad * d, 2, 8, 0.8)
        circle(TEAL, sp["I"], rad)
        tri = np.array([ip(sp[k]) for k in "ABC"], np.int32)
        cv2.fillPoly(fill, [tri], col(ICE, 0.28), cv2.LINE_AA, SH)
        for p, q in (("A", "B"), ("B", "C"), ("C", "A")):
            line(ICE, sp[p], sp[q])
        # the two angles
        wedge(ROSE, sp["I"], sp["K"], sp["L"], 64)
        line(ROSE, sp["I"], sp["K"])
        line(ROSE, sp["I"], sp["L"])
        wedge(AMBER, sp["P"], sp["Y"], sp["X"], 150)
        line(AMBER, sp["P"], sp["X"])
        line(AMBER, sp["P"], sp["Y"])
        # the AI's point
        if e_alpha > 0:
            g = e_alpha * pulse
            bi = sp["I"] - sp["B"]
            bi /= np.linalg.norm(bi)
            reach = max(np.dot(sp["E"] - sp["B"], bi), np.dot(sp["I"] - sp["B"], bi))
            line(GOLD, sp["B"], sp["B"] + bi * (reach + 40) * e_alpha, 2, 8, g)
            ae = sp["E"] - sp["A"]
            line(GOLD, sp["A"], sp["A"] + ae * e_alpha, 2, 8, g)
            if e_alpha > 0.6:
                u = (
                    (sp["B"] - sp["E"])
                    / max(np.linalg.norm(sp["B"] - sp["E"]), 1e-6)
                    * 24
                )
                v = (
                    (sp["A"] - sp["E"])
                    / max(np.linalg.norm(sp["A"] - sp["E"]), 1e-6)
                    * 24
                )
                corner = np.array(
                    [ip(sp["E"] + u), ip(sp["E"] + u + v), ip(sp["E"] + v)], np.int32
                )
                cv2.polylines(core, [corner], False, col(GOLD, g), 2, cv2.LINE_AA, SH)
                cv2.polylines(wide_c, [corner], False, col(GOLD, g), 7, cv2.LINE_AA, SH)

        light = cv2.addWeighted(
            core.astype(np.float32),
            HEAD / 255,
            wide_c.astype(np.float32),
            0.16 * HEAD / 255,
            0,
        )
        light += fill.astype(np.float32) * (0.13 * HEAD / 255)

        # glass beads
        image = background + light
        bead_of = dict(A="ice", B="ice", C="ice", P="amber", X="amber", Y="amber")
        bead_of.update(I="teal", K="rose", L="rose")
        items = list(bead_of.items()) + ([("E", "gold")] if e_alpha > 0 else [])
        for key, kind in items:
            sprites, half = beads[kind]
            x, y = sp[key]
            xi, yi = int(np.floor(x)), int(np.floor(y))
            ox, oy = int((x - xi) * 4), int((y - yi) * 4)
            col, alpha = sprites[(ox, oy)]
            k = e_alpha if key == "E" else 1.0
            x0, y0 = xi - half, yi - half
            region = image[y0 : y0 + col.shape[0], x0 : x0 + col.shape[1]]
            if region.shape[:2] != col.shape[:2]:
                continue
            region *= 1 - k * alpha[..., None]
            region += k * col

        # bloom
        small = cv2.resize(
            image - background, (WIDTH // 4, HEIGHT // 4), cv2.INTER_AREA
        )
        bloom = 0.5 * cv2.GaussianBlur(small, (0, 0), 2.5) + 0.4 * cv2.GaussianBlur(
            small, (0, 0), 12
        )
        image += cv2.resize(bloom, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)

        # --- text layer -------------------------------------------------------------
        text = np.zeros((HEIGHT, WIDTH, 1), np.float32)
        colour_text = np.zeros((HEIGHT, WIDTH, 3), np.float32)

        def put(mask, x, y, alpha, tint=TEXT, anchor="centre"):
            if alpha <= 0.002:
                return
            blit_mask(text, mask, int(x), int(y), (1.0,), alpha, anchor)
            blit_mask(colour_text, mask, int(x), int(y), tuple(tint), alpha, anchor)

        # point labels, pushed outwards
        mid_kl = (sp["K"] + sp["L"]) / 2
        bc = sp["C"] - sp["B"]
        n_bc = np.array([bc[1], -bc[0]]) / np.linalg.norm(bc)
        if np.dot(sp["A"] - sp["B"], n_bc) > 0:
            n_bc = -n_bc
        away = {
            "A": sp["A"] - O,
            "B": sp["B"] - O,
            "C": sp["C"] - O,
            "P": sp["P"] - O,
            "K": sp["K"] - sp["I"],
            "L": sp["L"] - sp["I"],
            "I": sp["I"] - mid_kl,
            "X": n_bc + 0.35 * bc / np.linalg.norm(bc),
            "Y": n_bc - 0.35 * bc / np.linalg.norm(bc),
            "E": sp["E"] - sp["A"],
        }
        tints = dict(K=ROSE, L=ROSE, X=AMBER, Y=AMBER, P=AMBER, E=GOLD, I=TEAL)
        for key, direction in away.items():
            alpha = e_alpha if key == "E" else 1.0
            if alpha <= 0:
                continue
            d = direction / max(np.linalg.norm(direction), 1e-6)
            m = labels[key]
            dist = 26 + 0.5 * max(m.shape)
            x, y = sp[key] + d * dist
            tint = 0.55 * TEXT + 0.45 * tints.get(key, ICE)
            put(m, x, y - m.shape[0] / 2, alpha, tint)

        read = float(smoothstep((s - READ_IN[0]) / (READ_IN[1] - READ_IN[0])))
        put(reading(kil_prefix, k10), 292, READ_Y, read, 0.5 * TEXT + 0.6 * ROSE)
        put(reading(ypx_prefix, y10), 772, READ_Y, read, 0.5 * TEXT + 0.6 * AMBER)
        sum_a = float(smoothstep((s - SUM_IN[0]) / (SUM_IN[1] - SUM_IN[0])))
        put(sum_mask, CX + 18, SUM_Y, sum_a)
        for start, end, cap in captions:
            a = float(smoothstep((s - start) / 0.4)) * (
                1 - float(smoothstep((s - (end - 0.35)) / 0.35))
            )
            y = TOP_Y
            for m in cap:
                put(m, WIDTH / 2 - 40, y, a)
                y += int(m.shape[0] + 22)

        small_t = cv2.resize(text, (WIDTH // 4, HEIGHT // 4), cv2.INTER_AREA)
        halo = 2.6 * cv2.GaussianBlur(small_t, (0, 0), 4.5) + 1.6 * cv2.GaussianBlur(
            small_t, (0, 0), 12
        )
        halo = np.clip(cv2.resize(halo, (WIDTH, HEIGHT)), 0, 1)[..., None]
        image = image * (1 - 0.88 * halo) * (1 - text) + colour_text

        image = 1 - np.exp(-EXPOSURE * image)
        fade = 1 - float(smoothstep((s - (DURATION - FADE_OUT)) / FADE_OUT))
        return 255 * image * fade

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        workers=WORKERS,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    track = soundtrack(kils, times, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(kils, times, rng):
    """
    Ambient, in D dorian. The bed is a soft choir ("u") over a low pad, one chord per
    chapter of the picture: Dm(add9) while the triangle first moves, Bbmaj7 when the
    AI's point E appears (E_IN), C(add9) on "Proof found in 19 seconds", and D minor
    for the rest. The accents are a marimba: one note each time the pink angle KIL
    crosses a whole multiple of 3 degrees (found from the same per-frame closed form
    as the readout), its pitch climbing the scale with the angle and panned with it.
    A low fifth lands as the equation appears, a high pair as E appears, a rolled
    chord on the 19 seconds and a low D as the motion comes to rest.
    settings.audio_rng only humanises timing and touch and seeds the reverb.
    One-shot: circular=False everywhere, master(loop=False).
    """
    kw = dict(circular=False)
    track = audio.silence(DURATION)
    scale = Scale(62, "dorian")  # D4
    hz = lambda m: float(audio.midi_to_hz(m))

    chords = (  # (start, end, MIDI): bass first
        (0.0, E_IN[0], (38, 50, 57, 64, 65)),
        (E_IN[0], CAPTIONS[2][0], (34, 50, 53, 57, 62)),
        (CAPTIONS[2][0], STOP[1] - 0.6, (36, 52, 55, 62, 64)),
        (STOP[1] - 0.6, DURATION, (38, 50, 57, 62, 65)),
    )
    for i, (start, end, notes) in enumerate(chords):
        lead_in = 0.0 if i == 0 else 0.5
        attack = 0.25 if i == 0 else 1.0
        length = end - start + lead_in
        bass = audio.pad(hz(notes[0] + 12), length, 0.2, attack, 2.0, 0.25)
        audio.add(track, bass, start - lead_in if i else 0.0, **kw)
        for j, m in enumerate(notes[1:]):
            voice = audio.choir(hz(m), length, 0.15, attack + 0.15 * j, 2.2, "u")
            audio.add(track, voice, start - lead_in if i else 0.0, **kw)

    def strike(when, midi, velocity, position, length=3.0):
        when = max(when + float(rng.normal(0, 0.006)), 0.0)
        velocity = float(np.clip(velocity + rng.normal(0, 0.02), 0.05, 0.9))
        note = audio.marimba(hz(midi), round(velocity, 2), length)
        audio.add(track, audio.pan(note, position), when, **kw)

    # the angle's 3-degree crossings
    steps = np.floor(kils / 3.0)
    base = steps.min()
    last = -1.0
    count = 0
    for k in np.flatnonzero(np.diff(steps) != 0) + 1:
        when = float(times[k])
        if when - last < 0.22 or when > STOP[1]:
            continue
        degree = int(steps[k] - base)
        position = float(np.clip((kils[k] - 155) / 20, -0.6, 0.6))
        strike(when, scale.note(degree, -1 if degree > 9 else 0), 0.34, position)
        last, count = when, count + 1
    # the chapter accents
    strike(0.04, scale.note(int(steps[0] - base)), 0.36, 0.0, 3.5)  # frame 0
    strike(SUM_IN[0], 50, 0.42, -0.1, 4.0)
    strike(SUM_IN[0] + 0.04, 57, 0.36, 0.1, 4.0)
    strike(E_IN[0] + 0.9, 81, 0.3, 0.3, 3.0)
    strike(E_IN[0] + 1.05, 76, 0.26, 0.2, 3.0)
    for i, m in enumerate((60, 64, 67, 74)):
        strike(CAPTIONS[2][0] + 0.07 * i, m, 0.34, -0.2 + 0.13 * i, 4.0)
    strike(STOP[1] - 0.6, 38 + 12, 0.45, 0.0, 5.0)
    strike(STOP[1] - 0.55, 62, 0.3, 0.1, 5.0)

    track = audio.lowpass(track, 6500.0, **kw)
    track = audio.delay(track, 0.375, feedback=0.25, wet=0.1, **kw)
    track = audio.reverb(track, rng, rt60=4.2, wet=0.4, tone=4200.0, **kw)
    logger.info(f"Soundtrack: choir and pad in D dorian, {count} marimba crossings")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
