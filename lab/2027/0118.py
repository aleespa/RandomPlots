"""
The Reason This Series Breaks Is Imaginary

The curve 1/(1+x²) is perfectly smooth, yet its power series 1 − x² + x⁴ − x⁶ + ⋯ only
works between −1 and 1. Add more terms and the sums hug the curve inside that window and
shoot off to infinity outside it.

The reason lives in the complex numbers. Below the graph, the complex plane is coloured by
the same partial sums: they settle inside a disc and blow up outside it. The disc's edge
runs through z = i and z = −i, where 1 + z² = 0. A power series converges out to the
nearest such pole and no further. Move the poles and the wall moves with them.

Listen: glass bells ring as the series grows, over a soft choir and pad that darken as
the poles close in and open up as they move away.

Made with Python, NumPy, PyTorch & OpenCV. Sound synthesized in NumPy.
#radiusofconvergence #complexanalysis #mathart #generativeart #randomplots
"""

import gc

import numpy as np
import torch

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
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "The curve is smooth.\nWhy does the series explode?"
HOOK_Y = 250
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 5.36  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The maths ----------------------------------------------------------------------
# f(x) = b² / ((x − a)² + b²): a bump of height 1 at x = a, poles at p = a ± ib.
# a = 0, b = 1 is 1 / (1 + x²).
N_START, N_RANGE, N_TAU = 3.0, 57.0, 4.5  # terms in the partial sum: 3 -> 60, easing
K_MAX = 64  # coefficients kept
SHRINK = (6.2, 8.8)  # s: the poles close in, b: 1 -> B_MID
B_MID = 0.5
SWING = (9.4, 12.4)  # s: the poles swing out to A_END ± i B_END
A_END, B_END = 1.2, 0.9  # |p| = 1.5

# --- Layout (px) --------------------------------------------------------------------
SCALE = 200.0  # px per unit, shared by the graph and the plane
CX = WIDTH / 2
GRAPH_Y0 = 880.0  # the graph's x axis
GRAPH_H = 300.0  # px per unit of height: the bump peaks at y = 580
GRAPH_TOP, GRAPH_BOTTOM = 440.0, 1000.0  # partial sums fade out at these rows
PLANE_Y = 1310.0  # the plane's real axis
PLANE_TOP, PLANE_BOTTOM = 1000, 1640  # rows of the plane, faded at both ends
PLANE_FADE = 70.0
TEXT_Y1, TEXT_Y2 = 250, 350  # top band, under Instagram's top bar
FADE_OUT = 0.35  # s to black at the very end

# --- Timing of the reveal -----------------------------------------------------------
WALLS_IN = (1.6, 2.4)  # s: dashed walls at x = ±|p|
POLES_IN = (2.9, 3.5)  # s: the poles ignite
RING_IN = (3.3, 4.6)  # s: the circle grows from the walls to the poles

# --- Look: dark glass ---------------------------------------------------------------
BG_TOP = np.array([0.006, 0.008, 0.02])
BG_BOTTOM = np.array([0.004, 0.004, 0.012])
PHASE_COLOURS = ["#2a4fd6", "#22b8c8", "#7a3cd8", "#d0367e", "#e8952e", "#2a4fd6"]
CURVE_RGB = np.array([0.62, 0.86, 1.0]) * 1.6  # the true function, cool white
SUM_NEW = np.array([1.0, 0.62, 0.22]) * 2.6  # the newest partial sum, amber
SUM_OLD = np.array([0.95, 0.22, 0.55]) * 1.3  # older sums fade to rose
TRAIL = 3.0  # terms of e-folding for older partial sums
RING_RGB = np.array([0.35, 0.9, 1.0])
POLE_RGB = np.array([1.0, 0.93, 0.85])
TEXT_RGB = np.array([1.9, 1.75, 1.55])  # linear, tone-maps to warm white
SHADOW = 0.92
EXPOSURE = 1.0
GPU_WORKERS = 4

# --- Sound --------------------------------------------------------------------------
ROOT = 57  # A minor
# (start s, chord degree, pad brightness): i | VI | iv | VII | III
CHORDS = ((0.0, 0, 0.35), (2.9, 5, 0.45), (6.2, 3, 0.2), (9.4, 6, 0.5), (12.4, 2, 0.6))


def ease(x):
    return float(smoothstep(np.clip(x, 0.0, 1.0)))


def window(s, start, end, rise=0.35, fall=0.35):
    """1 between start and end, smoothstepped in and out."""
    return ease((s - start) / rise) * (1 - ease((s - end) / fall))


def terms(s):
    """Number of terms in the partial sum at time s (fractional: blended)."""
    shape = (1 - np.exp(-s / N_TAU)) / (1 - np.exp(-DURATION / N_TAU))
    return N_START + N_RANGE * shape


def poles(s):
    """(a, b): the poles at a ± ib at time s."""
    shrink = ease((s - SHRINK[0]) / (SHRINK[1] - SHRINK[0]))
    swing = ease((s - SWING[0]) / (SWING[1] - SWING[0]))
    b = 1 + (B_MID - 1) * shrink
    b += (B_END - B_MID) * swing
    return A_END * swing, b


def coefficients(a, b):
    """Taylor coefficients at 0 of b² / ((x − a)² + b²): c_k = −b Im(p^−(k+1))."""
    p = complex(a, b)
    return -b * (p ** -(np.arange(K_MAX + 2) + 1.0)).imag


def make_render():
    """Build every t-independent array and return render(frame)."""
    device = select_device()
    f64 = torch.float64

    # --- graph ---------------------------------------------------------------------
    xs = np.linspace(-CX / SCALE, CX / SCALE, 2700)
    powers = xs[:, None] ** np.arange(K_MAX + 2)[None, :]
    xs_px = CX + SCALE * xs

    def densify(px, py, rgb, gain, reach=None):
        """
        Sample the polyline every ~0.7 px; weights fade outside the graph band and, for
        partial sums, beyond |x| = reach (where they have long since left the band).
        """
        py = np.clip(py, GRAPH_TOP - 30, GRAPH_BOTTOM + 30)
        dx, dy = np.diff(px), np.diff(py)
        length = np.hypot(dx, dy)
        count = np.clip(np.ceil(length / 0.7), 1, 2000).astype(int)
        seg = np.repeat(np.arange(len(dx)), count)
        start = np.repeat(np.cumsum(count) - count, count)
        u = (np.arange(len(seg)) - start + 0.5) / count[seg]
        x = px[seg] + u * dx[seg]
        y = py[seg] + u * dy[seg]
        fade = np.clip((y - GRAPH_TOP) / 60, 0, 1) * np.clip(
            (GRAPH_BOTTOM - y) / 60, 0, 1
        )
        weight = gain * (length / count)[seg] * fade**2
        if reach is not None:
            beyond = np.abs((x - CX) / SCALE) - reach
            weight = weight * np.clip(1 - beyond / 0.25, 0, 1)
        keep = weight > 1e-4
        return x[keep], y[keep], weight[keep, None] * rgb[None, :]

    # --- plane ---------------------------------------------------------------------
    rows = torch.arange(PLANE_TOP, PLANE_BOTTOM, device=device, dtype=f64) + 0.5
    cols = torch.arange(WIDTH, device=device, dtype=f64) + 0.5
    zy = (PLANE_Y - rows)[:, None].expand(-1, WIDTH) / SCALE
    zx = (cols - CX)[None, :].expand(len(rows), -1) / SCALE
    z = torch.complex(zx, zy)
    plane_h = len(rows)
    edge = torch.minimum(rows - PLANE_TOP, PLANE_BOTTOM - rows)
    plane_fade = (torch.clamp(edge / PLANE_FADE, 0, 1) ** 2)[:, None, None].float()
    u = np.linspace(0, 1, len(PHASE_COLOURS))
    anchors = np.array(
        [[int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)] for c in PHASE_COLOURS]
    )
    lut_np = np.stack(
        [np.interp(np.linspace(0, 1, 512), u, anchors[:, c]) for c in range(3)], 1
    )
    lut = torch.tensor(lut_np**2.0, dtype=torch.float32, device=device)  # to linear
    light = torch.tensor([-0.45, -0.55, 0.70], device=device)
    light = light / light.norm()
    half = light + torch.tensor([0.0, 0.0, 1.0], device=device)
    half = half / half.norm()

    def partial_sum(m, p):
        """S_m(z) = Σ_{k<=m} c_k z^k in closed form, for poles p and conj(p)."""
        q = p.conjugate()
        scale = (p.imag**2) / (p - q)
        out = 0
        for pole, sign in ((p, 1), (q, -1)):
            power = torch.exp((m + 1) * torch.log(z / pole))
            out = out + sign * (1 - power) / (z - pole)
        return scale * out

    def lines(value, grad, spacing, width=1.1):
        """Anti-aliased iso-lines of `value` every `spacing`, faded where too dense."""
        u = value / spacing
        dist = (u - torch.round(u)).abs() * spacing / (grad + 1e-9)
        density = grad / spacing  # lines per px
        fade = torch.clamp(1 - (density - 0.1) / 0.22, 0, 1)
        fill = (1 - fade) * torch.clamp(density * 1.6, 0, 1)
        return torch.exp(-((dist / width) ** 2)) * fade, fill

    def plane(n_terms, a, b):
        p = complex(a, b)
        lo = int(np.floor(n_terms))
        phi = n_terms - lo
        s_val = (1 - phi) * partial_sum(lo, p) + phi * partial_sum(lo + 1, p)
        s_val = torch.where(torch.isfinite(s_val), s_val, torch.full_like(s_val, 1e30))
        h = torch.log(s_val.abs() + 1e-30)
        theta = torch.angle(s_val)
        # gradients in px from neighbour ratios (no phase unwrapping needed)
        ratio_x = s_val[:, 2:] / s_val[:, :-2]
        ratio_y = s_val[2:, :] / s_val[:-2, :]
        pad_x = lambda t: torch.nn.functional.pad(t[None], (1, 1), mode="replicate")[0]
        pad_y = lambda t: torch.nn.functional.pad(t.T[None], (1, 1), mode="replicate")[
            0
        ].T
        hx = pad_x(torch.log(ratio_x.abs() + 1e-30) / 2)
        hy = pad_y(torch.log(ratio_y.abs() + 1e-30) / 2)
        tx = pad_x(torch.angle(ratio_x) / 2)
        ty = pad_y(torch.angle(ratio_y) / 2)
        grad_h = torch.sqrt(hx**2 + hy**2)
        grad_t = torch.sqrt(tx**2 + ty**2)
        mod_lines, mod_fill = lines(h, grad_h, 0.5)
        arg_lines, arg_fill = lines(theta, grad_t, 2 * np.pi / 12, 0.9)
        idx = ((theta / (2 * np.pi)) % 1.0 * 511).long()
        base = lut[idx]
        # glass relief: height = log|S|, lit from the top left
        slope = 30.0
        nx, ny = (-slope * hx).float(), (slope * hy).float()
        nz = torch.ones_like(nx)
        norm = torch.sqrt(nx**2 + ny**2 + 1)
        nx, ny, nz = nx / norm, ny / norm, nz / norm
        diffuse = torch.clamp(nx * light[0] + ny * light[1] + nz * light[2], 0, 1)
        spec = torch.clamp(nx * half[0] + ny * half[1] + nz * half[2], 0, 1) ** 240
        rim = (1 - nz) ** 2
        ml, mf = mod_lines.float()[..., None], mod_fill.float()[..., None]
        al, af = arg_lines.float()[..., None], arg_fill.float()[..., None]
        busy = torch.clamp(mf + af, 0, 1)
        colour = base * (0.05 + 0.22 * diffuse[..., None]) * (1 - 0.5 * busy)
        colour = colour + base * (1.1 * ml + 0.22 * mf)
        colour = colour + 0.3 * al * (0.4 + 0.6 * base) + 0.06 * af * base
        colour = colour + 0.55 * rim[..., None] * base * (1 - 0.6 * busy)
        colour = colour * (1 - 0.35 * busy)
        glint = 0.12 * spec[..., None] * (1 - busy)
        return colour * plane_fade, glint * plane_fade

    # --- overlays (analytic, full frame) --------------------------------------------
    yy, xx = torch.meshgrid(
        torch.arange(HEIGHT, device=device, dtype=torch.float32) + 0.5,
        torch.arange(WIDTH, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    rel_x = xx - CX
    rel_y = PLANE_Y - yy
    radius_px = torch.sqrt(rel_x**2 + rel_y**2)
    angle = torch.atan2(rel_y, rel_x)  # from the positive real axis
    from_axis = torch.minimum(angle.abs(), np.pi - angle.abs())  # 0 at ±1, π/2 at ±i
    band_rows = (yy >= GRAPH_TOP + 30) & (yy <= PLANE_Y)
    dash = (torch.sin(yy * 2 * np.pi / 14) > -0.2).float()
    axis_rgb = torch.tensor([0.5, 0.55, 0.65], device=device)
    ring_rgb = torch.tensor(RING_RGB, dtype=torch.float32, device=device)
    pole_rgb = torch.tensor(POLE_RGB, dtype=torch.float32, device=device)
    graph_axis = torch.exp(-(((yy - GRAPH_Y0) / 0.9) ** 2)) * (
        (xx > 40) & (xx < WIDTH - 40)
    )
    ticks = torch.zeros_like(xx)
    for k in (-2, -1, 1, 2):
        ticks += torch.exp(-(((xx - CX - k * SCALE) / 1.0) ** 2)) * (
            (yy - GRAPH_Y0).abs() < 9
        )
    plane_axis = torch.exp(-(((yy - PLANE_Y) / 0.8) ** 2)) + torch.exp(
        -(((xx - CX) / 0.8) ** 2)
    ) * ((yy > PLANE_TOP + 40) & (yy < PLANE_BOTTOM - 40))
    rows_np = np.linspace(0, 1, HEIGHT)[:, None, None]
    background = torch.tensor(
        BG_TOP + (BG_BOTTOM - BG_TOP) * rows_np, dtype=torch.float32, device=device
    ).expand(HEIGHT, WIDTH, 3)
    core = gaussian_kernel(0.9, device)

    def bead(cx, cy, size, alpha):
        """A glass bead: lit sphere, rim and a hot core, plus its halo."""
        dx, dy = xx - cx, yy - cy
        d = torch.sqrt(dx**2 + dy**2) / size
        inside = (d < 1).float()
        nzb = torch.sqrt(torch.clamp(1 - d**2, 0, 1))
        nxb, nyb = dx / size, dy / size
        lit = torch.clamp(nxb * light[0] + nyb * light[1] + nzb * light[2], 0, 1)
        spec = torch.clamp(nxb * half[0] + nyb * half[1] + nzb * half[2], 0, 1) ** 60
        body = inside * (0.35 + 0.8 * lit + 0.9 * (1 - nzb) ** 3)
        glow = torch.exp(-((d - 1).clamp(min=0) * size / 10)) * (1 - inside) * 0.5
        return (
            alpha * (body + glow)[..., None] * pole_rgb
            + alpha * (inside * 2.2 * spec)[..., None]
        )

    # --- text -----------------------------------------------------------------------
    def tex(s, size):
        return latex_mask(s, size)

    t_series = tex(r"$\frac{1}{1+x^2} = 1 - x^2 + x^4 - x^6 + \cdots$", 64)
    t_only = tex(r"$\mathrm{only\ works\ for\ } -1 < x < 1$", 50)
    t_blocked = tex(r"$\mathrm{blocked\ by\ two\ poles\ at\ } z = \pm i$", 50)
    t_move = tex(r"$\mathrm{move\ the\ poles{,}\ the\ wall\ moves}$", 60)
    t_rule = tex(r"$\mathrm{radius} = \mathrm{distance\ to\ the\ nearest\ pole}$", 48)
    t_end1 = tex(r"$\mathrm{the\ reason\ is\ imaginary}$", 66)
    t_end2 = tex(
        r"$\mathrm{radius\ of\ convergence} = |\,\mathrm{nearest\ pole}\,|$", 48
    )
    t_zi = tex(r"$z = i$", 46)
    t_zmi = tex(r"$z = -i$", 46)
    t_ticks = {k: tex(rf"${k}$", 40) for k in (-1, 1)}
    t_plane = tex(r"$\mathrm{complex\ plane}$", 40)
    t_real = tex(r"$\mathrm{real\ line}$", 40)
    text_rgb = torch.tensor(TEXT_RGB, dtype=torch.float32, device=device)

    def render(frame):
        s = DURATION * frame / (FRAME_COUNT - 1)
        n_terms = terms(s)
        a, b = poles(s)
        radius = float(np.hypot(a, b))
        coef = coefficients(a, b)

        # --- graph lines (CPU geometry, GPU splat) ----------------------------------
        sums = np.cumsum(powers * coef[None, :], axis=1)
        lo = int(np.floor(n_terms))
        phi = n_terms - lo
        truth = b * b / ((xs - a) ** 2 + b * b)
        parts = [densify(xs_px, GRAPH_Y0 - GRAPH_H * truth, CURVE_RGB, 1.0)]
        newest = (1 - phi) * sums[:, lo] + phi * sums[:, lo + 1]
        for n in range(max(0, lo - 8), lo + 1):
            age = n_terms - n
            mix = min(1.0, age / 8.0)
            rgb = SUM_NEW * (1 - mix) + SUM_OLD * mix
            parts.append(
                densify(
                    xs_px,
                    GRAPH_Y0 - GRAPH_H * sums[:, n],
                    rgb,
                    0.3 * np.exp(-age / TRAIL),
                    radius + 0.15,
                )
            )
        parts.append(
            densify(xs_px, GRAPH_Y0 - GRAPH_H * newest, SUM_NEW, 0.75, radius + 0.15)
        )
        px = np.concatenate([q[0] for q in parts])
        py = np.concatenate([q[1] for q in parts])
        col = np.concatenate([q[2] for q in parts])

        # --- text layer -------------------------------------------------------------
        text = np.zeros((HEIGHT, WIDTH, 1), np.float32)

        def put(mask, x, y, alpha, anchor="centre"):
            if alpha > 0.003:
                blit_mask(text, mask, int(x), int(y), (1.0,), alpha, anchor)

        a_series = window(s, 2.95, 6.1, 0.4, 0.4)
        put(t_series, CX, TEXT_Y1, a_series)
        put(t_only, CX, TEXT_Y2 + 8, window(s, 3.15, 4.5, 0.35, 0.3))
        put(t_blocked, CX, TEXT_Y2 + 8, window(s, 4.85, 6.1, 0.35, 0.4))
        put(t_move, CX, TEXT_Y1 + 10, window(s, 6.6, 12.2, 0.4, 0.4))
        put(t_rule, CX, TEXT_Y2 + 14, window(s, 7.4, 12.2, 0.4, 0.4))
        a_end = ease((s - 12.55) / 0.5)
        put(t_end1, CX, TEXT_Y1 + 4, a_end)
        put(t_end2, CX, TEXT_Y2 + 14, ease((s - 12.85) / 0.5))
        a_labels = window(s, RING_IN[0], 6.0, 0.4, 0.4)
        pole_x = CX + SCALE * a
        put(t_zi, pole_x + 30, PLANE_Y - SCALE * b - 52, a_labels, "left")
        put(t_zmi, pole_x + 30, PLANE_Y + SCALE * b + 10, a_labels, "left")
        for k, mask in t_ticks.items():
            put(mask, CX + k * SCALE + 10, GRAPH_Y0 + 14, 0.8, "left")
        put(t_real, 36, GRAPH_TOP - 10, 0.75 * ease(s / 0.6 + 0.5), "left")
        put(t_plane, 36, PLANE_TOP + 22, 0.75 * ease(s / 0.6 + 0.5), "left")

        with torch.no_grad():
            canvas = torch.zeros((HEIGHT, WIDTH, 3), device=device)
            splat(
                canvas,
                torch.tensor(px, dtype=torch.float32, device=device),
                torch.tensor(py, dtype=torch.float32, device=device),
                torch.tensor(col, dtype=torch.float32, device=device),
            )
            emissive = blur(canvas, core)

            # the plane
            colour, glint = plane(n_terms, a, b)
            image = background.clone()
            image[PLANE_TOP:PLANE_BOTTOM] += colour
            emissive[PLANE_TOP:PLANE_BOTTOM] += glint

            # axes
            emissive += 0.18 * (graph_axis + 0.8 * ticks)[..., None] * axis_rgb
            emissive += (
                0.14
                * plane_axis[..., None]
                * axis_rgb
                * ((yy > PLANE_TOP + 20) & (yy < PLANE_BOTTOM - 20))[..., None]
            )

            # the walls: dashed verticals at x = ±|p|, from the graph down to the plane
            walls = ease((s - WALLS_IN[0]) / (WALLS_IN[1] - WALLS_IN[0]))
            if walls > 0:
                wall_x = SCALE * radius
                near = torch.minimum((rel_x - wall_x).abs(), (rel_x + wall_x).abs())
                streak = torch.exp(-((near / 1.3) ** 2)) * dash * band_rows
                emissive += walls * 0.75 * streak[..., None] * ring_rgb
                # the interval of convergence on the plane's real axis
                seg = torch.exp(-(((yy - PLANE_Y) / 1.4) ** 2)) * (rel_x.abs() < wall_x)
                emissive += walls * 0.6 * seg[..., None] * ring_rgb

            # the circle |z| = |p|, growing from the walls towards the poles
            reveal = ease((s - RING_IN[0]) / (RING_IN[1] - RING_IN[0]))
            if reveal > 0:
                d = (radius_px - SCALE * radius).abs()
                if s < SHRINK[0]:  # grows from the real axis, both ways, to ±i
                    front = reveal * (np.pi / 2 + 0.05)
                    shown = torch.clamp((front - from_axis) / 0.06, 0, 1)
                else:
                    shown = 1.0
                ring = torch.exp(-((d / 1.6) ** 2)) + 0.25 * torch.exp(-((d / 7) ** 2))
                emissive += 1.1 * (ring * shown)[..., None] * ring_rgb

            # the poles
            pole_alpha = ease((s - POLES_IN[0]) / (POLES_IN[1] - POLES_IN[0]))
            if pole_alpha > 0:
                for sign in (1, -1):
                    emissive += bead(
                        CX + SCALE * a, PLANE_Y - sign * SCALE * b, 15.0, pole_alpha
                    )

            text_t = torch.tensor(text, device=device)
            shadow = (
                3.0 * wide_blur(text_t, 12.0, 4) + 2.2 * wide_blur(text_t, 40.0, 8)
            ).clamp(0, 1)
            bloom = (
                0.4 * wide_blur(emissive, 5.0, 2)
                + 0.3 * wide_blur(emissive, 22.0, 4)
                + 0.25 * wide_blur(emissive, 70.0, 8)
            )
            glyphs = text_t * text_rgb
            image = (image + emissive + bloom) * (1 - SHADOW * shadow) + glyphs
            image = 1.0 - torch.exp(-EXPOSURE * image)
            fade = 1 - ease((s - (DURATION - FADE_OUT)) / FADE_OUT)
            return 255.0 * image * fade

    return render


def generate(settings: ImageProcessingSettings = None):
    """
    Radius of convergence, made visible. f(x) = b²/((x − a)² + b²) is smooth on the
    real line; its Taylor series at 0 has c_k = −b·Im(p^−(k+1)) with p = a + ib, and
    converges exactly for |x| < |p|, the distance from 0 to the poles a ± ib.

    Time drives three things, all in closed form (frames are pure functions of t and
    render in parallel on GPU_WORKERS threads): the number of terms N(t), easing from 3
    to 60 (fractional N blends S_⌊N⌋ and S_⌊N⌋+1); the poles, fixed at ±i (f = 1/(1+x²))
    until 6.2 s, then closing in to ±0.5i by 8.8 s, then swinging out to 1.2 ± 0.9i
    (|p| = 1.5) by 12.4 s; and the reveal (walls at x = ±|p| from 1.6 s, poles at 2.9 s,
    the circle |z| = |p| grown from the walls to the poles by 4.6 s).

    Top: the graph of f (cool white) and the partial sums S_n(x) (amber, older ones
    fading to rose), sampled every 0.4 px and splatted on the GPU. Bottom: the complex
    plane coloured by S_N(z) = b²/(p − p̄)·[(1 − (z/p)^(N+1))/(z − p) − (1 − (z/p̄)^(N+1))/
    (z − p̄)] in complex128: hue = arg S, glowing iso-lines of log|S| and arg S (faded
    where they pack closer than ~3 px), and a glass relief lit from the top left with
    height log|S| (diffuse, rim, specular). Bloom from three wide blurs, a dark halo
    under all text, exp tone map, a 0.35 s fade to black at the end.

    Nothing is random in the picture; the posted render is --seed 0 (the seed only
    seeds the soundtrack's reverb and touch). Soundtrack: see soundtrack().
    """
    settings = settings or ImageProcessingSettings(1)
    render = make_render()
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
    track = soundtrack(settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(rng):
    """
    Ambient: a soft pad and, from the moment the poles ignite, a choir on "u" hold the
    chords of CHORDS (A minor: i | VI | iv | VII | III), changing with the picture: VI
    as the poles appear, iv (darker pad) while they close in, VII as they swing out, and
    III, the relative major, under the closing line. A glass bell rings each time N(t)
    crosses a multiple of 4 (every second new term of 1 − x² + x⁴ − ⋯), climbing
    through the current chord, alternating left and right; its velocity falls as the
    sum settles. Two low bells mark the poles igniting, a high fifth the circle closing
    on them. One-shot: circular=False, master(loop=False). rng (settings.audio_rng)
    humanises timing and seeds the reverb.
    """
    scale = Scale(ROOT, "minor")
    track = audio.silence(DURATION)

    def ring(midi, when, velocity, position=0.0, length=3.5):
        when = max(0.0, when + float(rng.normal(0, 0.006)))
        note = audio.bell(float(audio.midi_to_hz(midi)), round(velocity, 2), length)
        audio.add(track, audio.pan(note, position), when, circular=False)

    ends = [c[0] for c in CHORDS[1:]] + [DURATION]
    for (start, degree, bright), end in zip(CHORDS, ends):
        length = end - start + 0.6
        for i, midi in enumerate(scale.chord(degree, 3, octave=-1)):
            hz = float(audio.midi_to_hz(midi))
            pad = audio.pad(
                hz,
                length,
                0.32,
                attack=1.2 if start else 0.3,
                release=2.5,
                brightness=bright,
            )
            audio.add(track, pad, start, circular=False)
            if start >= 2.9:
                voice = audio.choir(
                    hz * 2 if i else hz,
                    length,
                    0.22,
                    attack=1.4,
                    release=2.5,
                    vowel="u",
                )
                audio.add(track, voice, start, circular=False)
        bass_midi = scale.note(degree, octave=-2)
        bass_midi += 12 if bass_midi < 40 else 0  # nothing under ~80 Hz
        bass = float(audio.midi_to_hz(bass_midi))
        audio.add(
            track,
            audio.pad(bass, length, 0.3, attack=0.8, release=2.5, brightness=0.1),
            start,
            circular=False,
        )

    def chord_at(s):
        degree = CHORDS[0][1]
        for start, deg, _ in CHORDS:
            if s >= start:
                degree = deg
        return degree

    # a bell for every fourth term
    fine = np.linspace(0, DURATION - 1.0, 20000)
    n_fine = terms(fine)
    count = 0
    for m in range(4, int(n_fine.max()) + 1, 4):
        when = float(np.interp(m, n_fine, fine))
        if when <= 0 or when > DURATION - 1.2:
            continue
        chord = scale.chord(chord_at(when), 3, octave=1)
        midi = chord[count % 3] + (12 if (count // 3) % 2 else 0)
        midi = min(midi, 88)
        velocity = 0.34 * np.exp(-when / 9.0) + 0.1
        ring(midi, when, velocity, 0.5 if count % 2 else -0.5)
        count += 1

    ring(scale.note(0, octave=-1), POLES_IN[0], 0.5, -0.15, 5.0)
    ring(scale.note(4, octave=-1), POLES_IN[0] + 0.05, 0.42, 0.15, 5.0)
    ring(scale.note(4, octave=1), RING_IN[1], 0.32, 0.0, 4.0)
    ring(scale.note(0, octave=2), RING_IN[1] + 0.12, 0.24, 0.0, 4.0)
    # the poles move: a falling pair as they close in, a rising pair as they swing out
    ring(scale.note(4, octave=0), SHRINK[0], 0.3, -0.3)
    ring(scale.note(2, octave=0), SHRINK[0] + 1.3, 0.26, 0.3)
    ring(scale.note(0, octave=0), SHRINK[1], 0.3, 0.0, 4.0)
    ring(scale.note(6, octave=0), SWING[0], 0.28, 0.3)
    ring(scale.note(1, octave=1), SWING[0] + 1.5, 0.26, -0.3)
    for i, midi in enumerate(scale.chord(2, 3, octave=1)):  # the closing chord
        ring(midi, 12.55 + 0.18 * i, 0.3, (-0.3, 0.0, 0.3)[i], 4.0)

    track = audio.lowpass(track, 6500.0, circular=False)
    track = audio.reverb(track, rng, rt60=3.2, wet=0.35, tone=4500.0, circular=False)
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
