"""
Every Circle Is a Whole Number

An Apollonian gasket, the fractal you get by packing circles into a circle, then into the
gaps between them, forever. Each circle is labelled with its curvature, one over its
radius, and every label is a whole number: 2, 3, 6, 11, 14, 15, 23, ...

The reason is a theorem by Descartes: four circles that all touch satisfy
(k₁ + k₂ + k₃ + k₄)² = 2(k₁² + k₂² + k₃² + k₄²). So the circle filling a gap is
k = 2(k₁ + k₂ + k₃) − k₄, built from its neighbours by adding and subtracting. Start
with whole numbers (−1 for the outside circle, 2, 2 and 3) and you can never leave them.
The zoom dives over 6 million times deeper into the fractal: the numbers reach the
tens of millions, still whole, and the last circle is checked against its three neighbours.

Listen: a slow pad and a soft choir hold one chord; every time the zoom goes ten times
deeper the harmony steps down, and it comes home when the dive lands.

Made with Python, NumPy, PyTorch & OpenCV. Sound synthesized in NumPy.
#apolloniangasket #fractal #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
import torch
from loguru import logger

from common import audio
from common.gpu import blur, gaussian_kernel, select_device, wide_blur
from common.image_processing import ImageProcessingSettings
from common.music import Scale
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    blit_mask,
    frame_count,
    hex_to_bgr,
    latex_mask,
    render_frames,
    smoothstep,
)

DURATION = 18.75
FRAME_COUNT = frame_count(DURATION)

# --- Timeline (s) ------------------------------------------------------------------
POP = 0.3  # a circle grows to full size over this long
BUILD = (0.05, 4.2)  # circles appear, by curvature, between these times
BUILD_POWER = 1.25  # > 1: the big circles arrive quickly, the dust later
TEXT_IN = (0.9, 1.4)  # Descartes' theorem fades in under the gasket
TEXT_OUT = (4.4, 5.0)  # the opening text fades out
ZOOM = (4.5, 16.6)  # the dive; then the picture rests
HUD_IN = (4.8, 5.3)  # the zoom counter
END_IN = (16.2, 17.0)  # the closing check

# --- The gasket --------------------------------------------------------------------
# The integral gasket (-1, 2, 2, 3): the unit circle, two of radius 1/2 above and
# below, two of radius 1/3 left and right. Every other circle follows from Descartes.
START_K = np.array([-1.0, 2.0, 2.0, 3.0, 3.0])
START_Z = np.array([0, 0.5j, -0.5j, 2 / 3, -2 / 3])
START_GAPS = ((0, 1, 3, 2), (0, 2, 3, 1), (1, 2, 3, 0), (0, 1, 4, 2), (0, 2, 4, 1))
START_GAPS += ((1, 2, 4, 0),)  # each gap: three touching circles + the one opposite
TARGET_K = (6.0e6, 1.2e7)  # the dive ends on a circle with k in this range
TARGET_RADIUS = 300.0  # px: its radius at the end of the zoom
MIN_RADIUS = 0.3  # px: circles smaller than this on screen are never generated

# --- Layout (px) -------------------------------------------------------------------
R0 = 520.0  # px radius of the outer circle before the zoom
CX, CY = WIDTH / 2, HEIGHT / 2
LABEL_R = 18.0  # px: a circle gets its number once its radius passes this
LABEL_FADE = 14.0  # px of radius over which the label fades in
DIGIT_SIZE = 150  # px per em of the digit masks (scaled down per label)
EXACT_R = 60.0  # px: discs bigger than this are rasterised analytically, not by cv2
HUD_Y, HUD_HEIGHT = 150, 46
EDGE_FADE = 40.0  # px: labels fade out as their box nears the frame's edge
PARENT_LABEL = 52  # px: height of a parent's number written by the target at the end
PARENT_INSET = 110.0  # px: how far inside the parent, beyond the target's rim
SHADOW = 0.82
CLOSING_TOP = 1600  # px: labels below this fade out as the closing lines come in  # how much the glass dims behind the counter and the closing line

# --- Look: dark glass --------------------------------------------------------------
BG_TOP, BG_BOTTOM = "#080c1c", "#020308"
# Glass tints, cyclic in log k (k and CYCLE * k share a colour), so every depth looks
# alike: cyan, blue, violet, magenta, amber, teal.
PALETTE = ["#38d6ff", "#5b7cff", "#a36bff", "#ff5fb4", "#ffae4a", "#2fe3b0"]
CYCLE = 4.0
COLOUR_PHASE = 0.1
OUTER = "#bfe8ff"  # the k = -1 circle
TEXT = (1.75, 1.7, 1.6)  # BGR, linear: tone-mapped to a warm white
LIGHT = np.array([-0.55, -0.83]) / np.hypot(0.55, 0.83)  # from the top left
EXPOSURE = 1.2
GPU_WORKERS = 6  # CPU threads feeding the GPU (cv2 ID maps, labels)

# --- Sound -------------------------------------------------------------------------
SOUND = "ambient"  # "ambient", "shepard" or "handpan"; an --audio-only tag overrides it
ROOTS = (45, 46, 48, 50)  # A2, Bb2, C3, D3


def view(s, target, zoom_end):
    """Zoom Z(s) and view centre c(s): Z = 1 until ZOOM[0], then a log-smooth dive to
    zoom_end while the target slides from where it sits to the middle of the screen."""
    u = smoothstep((np.asarray(s, float) - ZOOM[0]) / (ZOOM[1] - ZOOM[0]))
    z = np.exp(np.log(zoom_end) * u)
    return z, target - target * (1 - u) / z


def appear_time(k):
    """When a circle of curvature k pops in: increasing with k, BUILD[0] .. BUILD[1].
    The outer circle and the four biggest (k = 2, 3) are there from frame 0."""
    k_top = R0 / MIN_RADIUS
    k = np.asarray(k, float)
    x = np.clip(np.log(np.abs(k) / 2) / np.log(k_top / 2), 0, 1)
    when = BUILD[0] + (BUILD[1] - BUILD[0]) * x**BUILD_POWER
    return np.where(np.abs(k) <= 3, -POP, when)


def deep_target(rng):
    """
    A circle deep in the gasket, by a random walk down Descartes' recursion: start in
    one of the six first gaps, fill it (k = 2(a + b + c) - d), step into one of the
    three new gaps, repeat until k lands in TARGET_K (start over if it overshoots).
    Returns the circle (k, centre) and its gap (three parents + the opposite circle).
    """
    w0 = START_K * START_Z
    while True:
        gap = list(START_GAPS[int(rng.integers(len(START_GAPS)))])
        qk, qw = START_K[gap], w0[gap]
        while True:
            kn = 2 * qk[:3].sum() - qk[3]
            wn = 2 * qw[:3].sum() - qw[3]
            if kn > TARGET_K[1]:
                break
            if kn >= TARGET_K[0]:
                return kn, wn / kn, qk.copy(), qw / qk
            drop = int(rng.integers(3))
            keep = [i for i in range(3) if i != drop]
            qk = np.array([qk[keep[0]], qk[keep[1]], kn, qk[drop]])
            qw = np.array([qw[keep[0]], qw[keep[1]], wn, qw[drop]])


def gasket(levels):
    """
    Every circle that is ever bigger than MIN_RADIUS on screen, by Descartes' theorem:
    a gap between three touching circles (k1, k2, k3) whose fourth neighbour is k4 is
    filled by k = 2(k1 + k2 + k3) - k4, centre kz = 2(k1z1 + k2z2 + k3z3) - k4z4 (the
    complex Descartes theorem). Breadth first over gaps; a gap is dropped once its new
    circle is too small for every view (`levels`: zoom, centre, curvature limit) whose
    window overlaps the gap's bounding box (from its three tangency points, padded).
    """
    zoom, centre, k_limit = levels
    half_x = (CX + 4) / (R0 * zoom)
    half_y = (CY + 4) / (R0 * zoom)
    w_start = START_K * START_Z
    gaps = np.array(START_GAPS)
    gk, gw = START_K[gaps], w_start[gaps]
    ks, ws = [START_K], [w_start]
    while len(gk):
        kn = 2 * gk[:, :3].sum(1) - gk[:, 3]
        wn = 2 * gw[:, :3].sum(1) - gw[:, 3]
        pairs = ((0, 1), (0, 2), (1, 2))
        touch = np.stack(
            [(gw[:, i] + gw[:, j]) / (gk[:, i] + gk[:, j]) for i, j in pairs], 1
        )
        lo_x, hi_x = touch.real.min(1), touch.real.max(1)
        lo_y, hi_y = touch.imag.min(1), touch.imag.max(1)
        pad = 0.3 * np.maximum(hi_x - lo_x, hi_y - lo_y)
        lo_x, hi_x, lo_y, hi_y = lo_x - pad, hi_x + pad, lo_y - pad, hi_y + pad
        overlap = (
            (lo_x[:, None] < centre.real + half_x)
            & (hi_x[:, None] > centre.real - half_x)
            & (lo_y[:, None] < centre.imag + half_y)
            & (hi_y[:, None] > centre.imag - half_y)
        )
        keep = kn <= np.where(overlap, k_limit, 0).max(1)
        gk, gw, kn, wn = gk[keep], gw[keep], kn[keep], wn[keep]
        ks.append(kn)
        ws.append(wn)
        a, b, c = gk[:, 0], gk[:, 1], gk[:, 2]
        wa, wb, wc = gw[:, 0], gw[:, 1], gw[:, 2]
        gk = np.concatenate(
            [np.stack(q, 1) for q in ((a, b, kn, c), (a, c, kn, b), (b, c, kn, a))]
        )
        gw = np.concatenate(
            [
                np.stack(q, 1)
                for q in ((wa, wb, wn, wc), (wa, wc, wn, wb), (wb, wc, wn, wa))
            ]
        )
    k = np.concatenate(ks)
    z = np.concatenate(ws) / k
    order = np.argsort(k, kind="stable")
    return k[order], z[order]


def screen(s, k, z, target, zoom_end):
    """Screen x, y and full-grown radius (px) of circles (k, z) at time s."""
    zoom, centre = view(s, target, zoom_end)
    scale = R0 * zoom
    x = CX + (z.real - centre.real) * scale
    y = CY - (z.imag - centre.imag) * scale
    return x, y, scale / np.abs(k)


def on_screen(x, y, r):
    return (x + r > -2) & (x - r < WIDTH + 2) & (y + r > -2) & (y - r < HEIGHT + 2)


def label_events(k, z, target, zoom_end, step=0.01):
    """
    (time, index) of every circle's label appearing: when its grown radius first passes
    LABEL_R while on screen, sampled on a fixed 10 ms grid (independent of FPS), and
    never before the circle has popped in. The outer circle (k = -1) has no label.
    """
    first = np.full(len(k), np.inf)
    born = appear_time(k) + 0.5 * POP
    candidates = np.flatnonzero((k > 0) & (k <= R0 * zoom_end / LABEL_R))
    kc, zc = k[candidates], z[candidates]
    for s in np.arange(0.0, DURATION, step):
        x, y, r = screen(s, kc, zc, target, zoom_end)
        hit = (r >= LABEL_R) & on_screen(x, y, r) & (born[candidates] <= s)
        hit &= np.isinf(first[candidates])
        first[candidates[hit]] = s
    index = np.flatnonzero(np.isfinite(first))
    return first[index], index


def digit_masks():
    """Masks of 0..9 in Computer Modern, each in an equal-width cell on one baseline."""
    row = latex_mask(r"$0\,1\,2\,3\,4\,5\,6\,7\,8\,9$", DIGIT_SIZE)
    ink = row.max(0) > 0.02
    edges = np.flatnonzero(np.diff(ink.astype(int)))
    starts, ends = edges[0::2] + 1, edges[1::2] + 1
    cell = int(0.5 * DIGIT_SIZE) + 4
    digits = []
    for a, b in zip(starts, ends):
        glyph = row[:, a:b]
        box = np.zeros((row.shape[0], cell), np.float32)
        x = (cell - glyph.shape[1]) // 2
        box[:, x : x + glyph.shape[1]] = glyph
        digits.append(box)
    assert len(digits) == 10, len(digits)
    return digits


def grouped(n: int) -> str:
    """A whole number for LaTeX with thousands separators: 84771 -> 84{,}771."""
    return f"{n:,}".replace(",", "{,}")


def generate(settings: ImageProcessingSettings = None):
    """
    The integral Apollonian gasket (-1, 2, 2, 3) as dark glowing glass, built and then
    zoomed ~4 x 10^6 deep, as a one-shot.

    Circles come from Descartes' circle theorem, (Σk)^2 = 2Σk^2: the circle filling a
    gap between touching circles k1, k2, k3 with fourth neighbour k4 is
    k = 2(k1 + k2 + k3) - k4, and by the complex Descartes theorem its centre satisfies
    kz = 2(k1z1 + k2z2 + k3z3) - k4z4, so all curvatures stay integers (exact in float64).
    The dive's target is a random walk down that recursion (`deep_target`, the only use
    of settings.rng) to a circle with k in TARGET_K; `gasket` then generates, breadth
    first over gaps, every circle at least MIN_RADIUS px on screen along the zoom path.

    Time: circles pop in by curvature (appear_time) and grow with an ease-out over POP;
    then from ZOOM[0] to ZOOM[1] the view zooms with log Z = smoothstep(u) log Z_end onto
    the target, which slides to the centre and ends TARGET_RADIUS px wide; a zoom counter
    runs at the top; at END_IN the target and its three parents light up and the closing
    line checks k = 2(a + b + c) - d with their numbers; then it rests.

    Look: each circle is a glass disc, shaded per pixel from its own geometry: an ID map
    (cv2 filled discs, exact half-plane-like tests for big ones) gives each pixel its
    circle; from the distance to its edge come a thin rim line, a soft inner glow that
    gathers on the side away from the light (a caustic), a Fresnel-like brightening and,
    on discs over ~5 px, a specular highlight top left. Widths are in px capped by the
    radius, so huge discs stay crisp. Tint cyclic in log k (period CYCLE). Sub-pixel
    circles are additive specks. Rims, highlights, labels and text are emissive and get a
    two-scale bloom; everything is tone-mapped with 1 - exp(-EXPOSURE x). Labels and
    text are Computer Modern masks (latex_mask), built once.

    Render: NumPy + cv2 per frame on the render_frames thread pool.

    Sound: `soundtrack` (SOUND, or an --audio-only tag: ambient, shepard, handpan). The
    posted soundtrack is `--seed 0` with the default audio seed (= --seed 0).
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    k_target, target, parent_k, parent_z = deep_target(rng)
    zoom_end = TARGET_RADIUS * k_target / R0
    samples = np.concatenate([[0.0], np.linspace(ZOOM[0], DURATION, 300)])
    zoom, centre = view(samples, target, zoom_end)
    k, z = gasket((zoom, centre, R0 * zoom / MIN_RADIUS))
    logger.info(
        f"Gasket: {len(k)} circles, target k = {k_target:.0f}, parents "
        f"{parent_k[:3].astype(int).tolist()}, opposite {int(parent_k[3])}, "
        f"zoom x{zoom_end:.0f}, largest k = {k.max():.0f}"
    )

    def find(kk, zz):
        same = np.flatnonzero(k == kk)
        return int(same[np.argmin(np.abs(z[same] - zz))]) if len(same) else -1

    highlight = [find(k_target, target)] + [
        find(kk, zz) for kk, zz in zip(parent_k[:3], parent_z[:3])
    ]
    highlight = [i for i in highlight if i >= 0 and k[i] > 0]
    outer_highlight = parent_k[:3].min() < 0  # the k = -1 circle is a parent

    born = appear_time(k)
    swatches = np.array([hex_to_bgr(c) for c in PALETTE], np.float32) / 255
    hue = (np.log(np.abs(k)) / np.log(CYCLE) + COLOUR_PHASE) % 1.0
    tint = swatches[(hue * len(PALETTE)).astype(int) % len(PALETTE)]
    outer_tint = np.array(hex_to_bgr(OUTER), np.float32) / 255
    text = np.array(TEXT, np.float32)

    # Background: a vertical gradient with a soft vignette (linear, before tone mapping).
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    top, bottom = (
        np.array(hex_to_bgr(c), np.float32) / 255 for c in (BG_TOP, BG_BOTTOM)
    )
    v = (rows / (HEIGHT - 1))[..., None]
    background = top * (1 - v) + bottom * v
    vignette = 1 - 0.45 * (((cols - CX) / WIDTH) ** 2 + ((rows - CY) / HEIGHT) ** 2)
    background = (background * vignette[..., None]).astype(np.float32)
    hud_shadow = np.exp(
        -(((rows - HUD_Y - HUD_HEIGHT / 2) / 70) ** 2) - ((cols - CX) / 420) ** 2
    )
    end_shadow = np.exp(-(((rows - 1712) / 135) ** 2))

    # Labels: digits composed per number (only numbers that ever show are built).
    digits = digit_masks()
    _, shown = label_events(k, z, target, zoom_end)
    labels = {
        int(kk): np.hstack([digits[int(d)] for d in str(int(kk))])
        for kk in np.unique(k[shown])
    }

    # The zoom counter: "zoom x" then digits in groups of three, on one baseline.
    prefix = latex_mask(r"$\mathrm{zoom}\ \times$", DIGIT_SIZE)
    prefix = np.pad(prefix, ((digits[0].shape[0] - prefix.shape[0], 0), (0, 30)))
    thin = np.zeros((digits[0].shape[0], DIGIT_SIZE // 5), np.float32)

    def counter(n: int) -> np.ndarray:
        parts = [prefix]
        for i, d in enumerate(str(n)):
            if i and (len(str(n)) - i) % 3 == 0:
                parts.append(thin)
            parts.append(digits[int(d)])
        mask = np.hstack(parts)
        scale = HUD_HEIGHT / mask.shape[0]
        size = (int(mask.shape[1] * scale), HUD_HEIGHT)
        return cv2.resize(mask, size, interpolation=cv2.INTER_AREA)

    # Text (LaTeX), built once.
    opening_top = [
        latex_mask(r"$\mathrm{Label\ every\ circle\ with\ its\ curvature}$", 50),
        latex_mask(
            r"$k = 1/r\mathrm{{,}\ \ and\ every\ one\ is\ a\ whole\ number}$", 50
        ),
    ]
    opening_bottom = [
        latex_mask(r"$(k_1+k_2+k_3+k_4)^2 = 2\,(k_1^2+k_2^2+k_3^2+k_4^2)$", 46),
        latex_mask(r"$(-1+2+2+3)^2 = 2\,(1+4+4+9) = 36$", 46),
    ]
    a, b, c, d = (int(round(v)) for v in parent_k)
    closing = [
        latex_mask(
            rf"${grouped(int(k_target))} = 2\,({grouped(a)} + {grouped(b)} + "
            rf"{grouped(c)}) - {grouped(d)}$",
            34,
        ),
        latex_mask(r"$\mathrm{the\ same\ rule{,}\ all\ the\ way\ down}$", 44),
    ]

    # GPU state, built once: grids, background, shadows, bloom kernels.
    device = select_device()

    def gpu(a, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)

    gx64 = torch.arange(WIDTH, dtype=torch.float64, device=device)[None, :]
    gy64 = torch.arange(HEIGHT, dtype=torch.float64, device=device)[:, None]
    gx32, gy32 = gx64.float(), gy64.float()
    background_t = gpu(background)
    hud_shadow_t, end_shadow_t = gpu(hud_shadow), gpu(end_shadow)
    tint_t = gpu(tint)
    outer_t, light = gpu(outer_tint), LIGHT.astype(np.float32)
    halo_kernel = gaussian_kernel(1.5, device)

    def glow(emission):
        """Two-scale bloom (sigma 10 and 40 px) plus a tight halo (1.5 px)."""
        return (
            0.35 * blur(emission, halo_kernel)
            + 0.55 * wide_blur(emission, 10.0, 4)
            + 0.6 * wide_blur(emission, 40.0, 8)
        )

    def parent_spot(i, x, y, r_full, size):
        """Where a parent's number goes at the end: on the line from the target to the
        parent, the first point where the whole label lies inside the parent and on
        screen (or None). x, y, r_full: this frame's circles; the target is first in
        `highlight`."""
        t = highlight[0]
        tx, ty, t_radius = x[t], y[t], r_full[t]
        ux, uy = x[i] - tx, y[i] - ty
        norm = np.hypot(ux, uy)
        ux, uy = ux / norm, uy / norm
        half_w, half_h = size[0] / 2 + 10, size[1] / 2 + 10
        for depth in np.arange(t_radius + 30, t_radius + 700, 10.0):
            px, py = tx + ux * depth, ty + uy * depth
            corners = [
                (px + a, py + b) for a in (-half_w, half_w) for b in (-half_h, half_h)
            ]
            if all(
                0 <= cx_ <= WIDTH
                and 0 <= cy_ <= HEIGHT
                and np.hypot(cx_ - x[i], cy_ - y[i]) <= r_full[i] - 8
                for cx_, cy_ in corners
            ):
                return px, py
        return None

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)
        x, y, r_full = screen(s, k, z, target, zoom_end)
        grow = np.clip((s - born) / POP, 0, 1)
        r = r_full * (1 - (1 - grow) ** 3)
        visible = on_screen(x, y, r) & (r > 0.1) & (k > 0)
        end = float(smoothstep((s - END_IN[0]) / (END_IN[1] - END_IN[0])))
        hud = float(smoothstep((s - HUD_IN[0]) / (HUD_IN[1] - HUD_IN[0])))
        gain = np.ones(len(k), np.float32)
        gain[highlight] += 1.3 * end
        zoom_s, centre_s = view(s, target, zoom_end)

        # Which disc covers each pixel: small discs drawn by cv2 (CPU), big ones tested
        # exactly on the GPU (float64 there: their centres can be 10^7 px away).
        discs = np.flatnonzero(visible & (r >= 1.0))
        ids = np.full((HEIGHT, WIDTH), -1, np.float32)
        big = []
        for j, i in enumerate(discs):
            if r[i] >= EXACT_R:
                big.append((j, i))
                continue
            centre_px = (int(round(x[i] * 16)), int(round(y[i] * 16)))
            cv2.circle(ids, centre_px, int(round(r[i] * 16)), j, -1, cv2.LINE_8, 4)

        # Labels and text, composited "over" the glass: premultiplied colour + alpha.
        over = np.zeros((HEIGHT, WIDTH, 4), np.float32)
        colour_layer, alpha_layer = over[..., :3], over[..., 3:]

        def put(mask, px, py, colour, alpha):
            blit_mask(colour_layer, mask, px, py, colour, alpha, "centre")
            blit_mask(alpha_layer, mask, px, py, (1.0,), alpha, "centre")

        shown_alpha = {}
        for i in discs:
            if r[i] < LABEL_R or int(k[i]) not in labels:
                continue
            mask = labels[int(k[i])]
            h, w = mask.shape
            fit = min(0.55 * r[i] / h, 1.2 * r[i] / w, 1.0)
            size = (max(1, int(w * fit)), max(1, int(h * fit)))
            margin = min(
                x[i] - size[0] / 2,
                WIDTH - x[i] - size[0] / 2,
                y[i] - size[1] / 2,
                HEIGHT - y[i] - size[1] / 2,
            )
            alpha = float(smoothstep((r[i] - LABEL_R) / LABEL_FADE))
            alpha *= float(smoothstep(margin / EDGE_FADE))
            # Keep clear of the zoom counter and the closing lines.
            top, bottom = y[i] - size[1] / 2, y[i] + size[1] / 2
            if top < HUD_Y + HUD_HEIGHT + 16 and abs(x[i] - CX) < 300 + size[0] / 2:
                alpha *= 1 - hud
            if bottom > CLOSING_TOP:
                alpha *= 1 - end
            shown_alpha[i] = alpha
            if alpha > 0:
                m = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
                colour = text * (0.85 + 0.35 * (gain[i] - 1))
                put(
                    m,
                    int(round(x[i])),
                    int(round(y[i] - size[1] / 2)),
                    colour,
                    0.92 * alpha,
                )
        if end > 0:  # a parent whose own number is off screen: write it by the target
            t = highlight[0]
            for i in highlight[1:]:
                alpha = end * (1 - shown_alpha.get(i, 0.0))
                if alpha <= 0 or int(k[i]) not in labels:
                    continue
                mask = labels[int(k[i])]
                fit = PARENT_LABEL / mask.shape[0]
                size = (int(mask.shape[1] * fit), PARENT_LABEL)
                spot = parent_spot(i, x, y, r_full, size)
                if spot is not None:
                    m = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
                    put(m, int(spot[0]), int(spot[1] - size[1] / 2), text * 1.2, alpha)
        fade_out = 1 - float(
            smoothstep((s - TEXT_OUT[0]) / (TEXT_OUT[1] - TEXT_OUT[0]))
        )
        if fade_out > 0:
            fade_in = float(smoothstep((s - TEXT_IN[0]) / (TEXT_IN[1] - TEXT_IN[0])))
            for mask, ty in zip(opening_top, (190, 290)):
                put(mask, int(CX), ty, text, fade_out)
            for mask, ty in zip(opening_bottom, (1580, 1680)):
                put(mask, int(CX), ty, text, fade_in * fade_out)
        if hud > 0:
            put(counter(int(round(zoom_s))), int(CX), HUD_Y, text, hud)
        if end > 0:
            for mask, ty in zip(closing, (1640, 1730)):
                put(mask, int(CX), ty, text, end)

        with torch.no_grad():
            n = len(discs)
            idx = gpu(ids).long()
            exact = torch.zeros((HEIGHT, WIDTH), dtype=torch.bool, device=device)
            exact_edge = torch.zeros((HEIGHT, WIDTH), device=device)
            for j, i in big:
                x0, x1 = max(int(x[i] - r[i]), 0), min(int(x[i] + r[i]) + 2, WIDTH)
                y0, y1 = max(int(y[i] - r[i]), 0), min(int(y[i] + r[i]) + 2, HEIGHT)
                if x0 >= x1 or y0 >= y1:
                    continue
                d = r[i] - torch.sqrt(
                    (gx64[:, x0:x1] - x[i]) ** 2 + (gy64[y0:y1] - y[i]) ** 2
                )
                inside = d >= 0
                idx[y0:y1, x0:x1][inside] = j
                exact[y0:y1, x0:x1] |= inside
                exact_edge[y0:y1, x0:x1][inside] = d[inside].float()
            covered = (idx >= 0).float()
            idx = torch.where(idx < 0, n, idx)  # the sentinel

            def per_pixel(values, sentinel):
                return gpu(np.append(values, sentinel))[idx]

            radius_d = r[discs].astype(np.float32)
            dx = gx32 - per_pixel(x[discs], -1e9)
            dy = gy32 - per_pixel(y[discs], -1e9)
            dist = torch.sqrt(dx * dx + dy * dy).clamp_min(1e-6)
            edge = torch.where(exact, exact_edge, per_pixel(radius_d, 1.0) - dist)
            edge = edge.clamp_min(0)
            inv_r = per_pixel(1 / np.maximum(radius_d, 1e-6), 0.0)
            w_rim = per_pixel(np.clip(0.010 * radius_d, 0.75, 2.6), 1.0)
            w_glow = per_pixel(np.minimum(0.14 * radius_d, 90.0), 1.0)
            w_fres = per_pixel(np.minimum(0.35 * radius_d, 260.0), 1.0)
            spot_gain = per_pixel(np.clip((radius_d - 5.0) / 15.0, 0, 1), 0.0)
            col = torch.cat([tint_t[gpu(discs, torch.long)], tint_t.new_zeros(1, 3)])[
                idx
            ]
            g = per_pixel(gain[discs], 1.0) * covered

            # Glass shading, from the distance to the edge and the side facing the light.
            facing = (dx * light[0] + dy * light[1]) / dist  # 1 towards the light
            lit = facing.clamp(0, 1)
            away = (-facing).clamp(0, 1)
            rim = torch.exp(-(((edge - 1.2 * w_rim) / w_rim) ** 2)) * covered
            caustic = torch.exp(-edge / w_glow) * (0.18 + 0.82 * away * away)
            fresnel = torch.exp(-edge / w_fres) * covered
            spot2 = (dx * inv_r + 0.36) ** 2 + (dy * inv_r + 0.40) ** 2
            spot = 0.22 * torch.exp(-spot2 / 0.05) + 0.55 * torch.exp(-spot2 / 0.005)
            spot = spot * spot_gain
            emission = (
                col * ((rim * (0.62 + 0.66 * lit) + 0.55 * caustic) * g)[..., None]
            )
            emission += (0.45 * rim * lit * lit + spot)[..., None]  # white reflections
            body = col * (0.035 + 0.12 * fresnel)[..., None]

            # The outer circle (k = -1): a glass bowl rim, while it is on screen.
            corners = np.array([-1, 1]) * CX / (R0 * zoom_s)
            far = max(
                abs(complex(centre_s.real + p, centre_s.imag + q))
                for p in corners
                for q in corners * CY / CX
            )
            if far > 1 - 1e-9:
                bowl = R0 * zoom_s * float(grow[0])
                inner = bowl - torch.sqrt((gx64 - x[0]) ** 2 + (gy64 - y[0]) ** 2)
                inner = inner.float()
                free = ((inner > 0) & (covered == 0)).float()
                ring = torch.exp(-(((inner - 2.2) / 1.6) ** 2)) * free
                haze = torch.exp(-inner.clamp_min(0) / 110.0) * free
                boost = 1 + 1.3 * end * outer_highlight
                emission += outer_t * ((0.9 * ring + 0.12 * haze) * boost)[..., None]

            # Dust: sub-pixel circles as glowing specks.
            dust = np.flatnonzero(visible & (r < 1.0))
            if len(dust):
                ix = np.clip(np.round(x[dust]).astype(np.int64), 0, WIDTH - 1)
                iy = np.clip(np.round(y[dust]).astype(np.int64), 0, HEIGHT - 1)
                amount = np.clip(np.pi * r[dust] ** 2 * 1.6, 0, 1.2)[:, None]
                specks = gpu(tint[dust] * amount)
                emission.view(-1, 3).index_add_(
                    0, gpu(iy * WIDTH + ix, torch.long), specks
                )

            dim = (1 - SHADOW * (hud * hud_shadow_t + end * end_shadow_t))[..., None]
            over_t = gpu(over)
            emission = emission * dim * (1 - over_t[..., 3:]) + over_t[..., :3]
            image = (background_t + body) * dim + emission + glow(emission)
            return 255.0 * (1.0 - torch.exp(-EXPOSURE * image))

    render_frames(settings, render, FRAME_COUNT, workers=GPU_WORKERS)
    sound = settings.audio_tag or SOUND
    track = soundtrack(zoom_end, sound, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def crossings(zoom_end):
    """Times (s) at which the zoom passes x10, x100, ... (from the closed-form view)."""
    s = np.linspace(ZOOM[0], ZOOM[1], 20001)
    zoom = np.exp(np.log(zoom_end) * smoothstep((s - ZOOM[0]) / (ZOOM[1] - ZOOM[0])))
    return [
        float(s[np.argmax(zoom >= 10.0**n)]) for n in range(1, 8) if zoom_end > 10.0**n
    ]


def soundtrack(zoom_end, sound, rng):
    """
    Drone & pad on the timeline of the picture. No beat. A pad chord with a soft "u"
    choir pedal on the tonic and fifth; the harmony steps down each time the zoom passes
    a power of ten (I, vi, IV, ii, iii, vi, V sus4), a low accent marking each step, and the
    home chord when the dive lands (ZOOM[1]), ringing over the rest. The pad's low-pass
    opens as the gasket builds and as log Z grows. A few soft notes greet the first
    circles (k = 2, 3, 6, 11, 23), big circles low.

    Variants (`sound`): "ambient" (piano accents), "handpan" (handpan accents, natural
    minor), "shepard" (ambient plus a quiet Shepard tone that rises one octave per x10
    of zoom yet never gets higher: the sound of a self-similar dive).
    One-shot: circular=False everywhere, master(loop=False).
    """
    if sound not in ("ambient", "shepard", "handpan"):
        raise ValueError(f"Unknown sound {sound!r}")
    root = int(rng.choice(ROOTS))
    minor = sound == "handpan"
    scale = Scale(root, "minor" if minor else "major")
    accent = audio.handpan if minor else audio.piano
    sr = audio.SAMPLE_RATE
    track = audio.silence(DURATION)
    n = len(track)
    s = np.arange(n) / sr

    steps = crossings(zoom_end)
    land = ZOOM[1] - 0.1
    # I vi IV ii iii vi ..., always V (sus4) last before home
    progression = [0, 5, 3, 1, 2, 5, 3][: len(steps)] + [4]
    starts = [0.0] + steps + [land]
    degrees = progression + [0]

    # The pad, one chord per section, crossfaded by overlapping swells.
    bed = audio.silence(DURATION)
    for i, degree in enumerate(degrees):
        start = starts[i]
        stop = starts[i + 1] if i + 1 < len(starts) else DURATION
        notes = scale.chord(degree, 3)
        if degree == 4 and i == len(degrees) - 2:  # the last step before home: sus4
            notes[1] = scale.note(degree + 3)
        if i == len(degrees) - 1:  # home, with an added ninth
            notes.append(scale.note(degree + 8))
        length = max(stop - start, 0.3) + 0.4
        attack = 0.4 if start == 0.0 else 0.9
        for j, midi in enumerate(notes):
            held = audio.pad(
                float(audio.midi_to_hz(midi)), length, 0.32, attack, 2.6, 0.45
            )
            audio.add(
                bed,
                audio.pan(held[:, 0], 0.4 * (j - 1)),
                start - 0.2 * (start > 0),
                False,
            )
        low = audio.pad(
            float(audio.midi_to_hz(notes[0] - 12)), length, 0.28, attack, 2.6, 0.3
        )
        audio.add(bed, low, start - 0.2 * (start > 0), circular=False)
    # The low-pass opens with the build, then with log Z.
    zoom = np.exp(np.log(zoom_end) * smoothstep((s - ZOOM[0]) / (ZOOM[1] - ZOOM[0])))
    opening = 0.3 * smoothstep(s / BUILD[1]) + 0.7 * np.log(zoom) / np.log(zoom_end)
    dark = audio.lowpass(bed, 420.0, circular=False)
    bright = audio.lowpass(bed, 2600.0, circular=False)
    track += dark * (1 - opening)[:, None] + bright * opening[:, None]

    # The choir pedal: tonic and fifth under every chord.
    for degree in (0, 4):
        voice = audio.choir(
            scale.hz(degree), DURATION - 1.0, 0.15, attack=2.5, release=3.0, vowel="u"
        )
        audio.add(track, voice, 0.1, circular=False)

    # Accents: the first circles, each step deeper, the landing.
    for kk, degree in ((2, 0), (3, 2), (6, 4), (11, 5), (23, 7)):
        when = max(float(appear_time(kk)), 0.0) + (0.05 if kk == 2 else 0.0)
        note = accent(scale.hz(degree, 1), 0.34 - 0.03 * degree / 2)
        audio.add(track, audio.pan(note, 0.3 * np.sin(degree)), when, circular=False)
    for i, when in enumerate(steps):
        note = accent(scale.hz(degrees[i + 1], 0), 0.42)
        audio.add(track, audio.pan(note, 0.25 * (-1) ** i), when, circular=False)
    for j, midi in enumerate(scale.chord(0, 3, octave=1) + [scale.note(8, 1)]):
        note = accent(float(audio.midi_to_hz(midi)), 0.36)
        audio.add(track, audio.pan(note, 0.3 * (j - 1.5) / 1.5), land + 0.18 * j, False)
    audio.add(track, accent(scale.hz(0, -1), 0.45), land, circular=False)

    if sound == "shepard":
        # Octave-spaced sines under a fixed bell-shaped envelope in log frequency; the
        # pitch class climbs one octave per x10 of zoom, so it rises without end.
        climb = np.log10(zoom)
        base = scale.hz(0, -2)
        shepard = np.zeros(n)
        for octave in range(7):
            f = base * 2.0 ** ((octave + climb) % 7)
            phase = 2 * np.pi * np.cumsum(f) / sr
            centre = np.log2(base) + 3.0
            weight = np.exp(-0.5 * ((np.log2(f) - centre) / 1.1) ** 2)
            shepard += weight * np.sin(phase)
        swell = smoothstep((s - ZOOM[0] + 0.5) / 1.5) * (
            1 - smoothstep((s - ZOOM[1]) / 1.2)
        )
        shepard = audio.lowpass(shepard * swell * 0.05, 1800.0, circular=False)
        track += np.stack([shepard, shepard], 1)

    track = audio.highpass(track, 50.0, circular=False)
    track = audio.delay(track, 0.5, feedback=0.38, wet=0.2, circular=False)
    track = audio.reverb(track, rng, rt60=5.5, wet=0.45, tone=3800.0, circular=False)
    logger.info(
        f"Soundtrack {sound}: root {root}, steps at {[round(t, 2) for t in steps]}"
    )
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
