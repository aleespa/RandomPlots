"""
This AI Image Starts as Pure Noise

This is how a diffusion model, the maths behind AI image generators like Stable
Diffusion, draws a picture. 40,000 dots start as pure random noise. At each of 1,000
steps a denoiser guesses the clean picture and moves every dot a little towards it,
until a butterfly appears.

Training goes the other way: blend a picture with noise, x_t = √ᾱ_t x₀ + √(1−ᾱ_t) ε,
over 1,000 small steps, and learn to undo each one (Ho, Jain & Abbeel, 2020). Run the
butterfly backwards and every dot returns to its own noise. The same noise with a new
prompt grows a spiral galaxy. Here the denoiser is exact, not learned.

Listen: a chord mixed with hiss by the same two weights, so the sound clears with the
picture.

Made with Python, NumPy & PyTorch. Sound synthesized in NumPy.
#diffusionmodel #machinelearning #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from scipy.interpolate import PchipInterpolator

from common import audio
from common.gpu import blur, gaussian_kernel, select_device, splat, wide_blur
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
HOOK = "Stable Diffusion starts\nfrom pure noise"
HOOK_Y = 250
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0
COVER_SECONDS = 5.36  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- Diffusion (DDPM, Ho, Jain & Abbeel 2020) ----------------------------------------
STEPS = 1000  # T
BETA = (1e-4, 0.02)  # linear forward-variance schedule beta_1 .. beta_T
PARTICLES = 40_000
CENTRES = 4000  # Gaussian blobs that make up each picture
BLOB = 0.008  # their std, in data units (data lies in [-1, 1])

# --- Timeline (s) ------------------------------------------------------------------
DENOISE_A = (0.0, 4.6)  # noise -> butterfly
NOISE_UP = (6.0, 8.0)  # butterfly -> back along its own path to the same noise
DENOISE_B = (8.0, 12.6)  # the same noise -> galaxy
COLOUR_SWAP = (6.3, 7.8)  # dots take on their next destination's colour
END_FADE = 0.45
LABELS = (  # top line: (tex, start, end); fades never overlap
    (r"$\mathrm{prompt:}\ \ \mathit{butter}\!\!\mathit{fly}$", 3.15, 5.9),
    (r"$\mathrm{run\ it\ back\ to\ the\ same\ noise}$", 6.15, 7.85),
    (r"$\mathrm{same\ noise{,}\ new\ prompt}$", 8.05, 10.4),
    (r"$\mathrm{prompt:}\ \ \mathit{spiral\ galaxy}$", 10.65, 14.6),
)
LABEL_FADE = 0.25

# --- Layout (px) --------------------------------------------------------------------
SCALE = 410.0  # px per data unit
CENTRE = (520.0, 835.0)  # data origin on screen (left of centre: Instagram's buttons)
LABEL_Y = 275
FORMULA_Y = 1292
COUNTER_Y = 1372
BARS_Y = 1452
TEXT_SIZE = 54
SMALL_SIZE = 48
BAR_LEN, BAR_H = 210, 12

# --- Look --------------------------------------------------------------------------
BUTTERFLY = ["#ffd98a", "#ff8a4c", "#ff3f8e", "#b45cff", "#47c8ff"]
GALAXY = ["#fff6e2", "#ffd49a", "#a9c8ff", "#6c86ff", "#9a6bff"]
NEBULA = "#ff6fb4"  # star-forming knots in the arms
BG_CENTRE, BG_EDGE = "#0c0b22", "#020205"
INK = "#f4f0e7"
PICTURE_BAR, NOISE_BAR = "#ffcf6a", "#8fd8ff"
DOT_GAIN = 0.85
NOISE_BOOST = 1.8  # extra brightness of a dot at full noise
EXPOSURE = 1.35

# --- Sound -------------------------------------------------------------------------
ROOTS = (50, 51, 53)  # MIDI: D3, Eb3, F3


def schedule():
    """alpha-bar_t for t = 0..T (alpha-bar_0 = 1) and its log signal-to-noise ratio."""
    betas = np.linspace(BETA[0], BETA[1], STEPS)
    abar = np.concatenate([[1.0], np.cumprod(1.0 - betas)])
    lam = np.log(abar[1:] / (1.0 - abar[1:]))
    lam = np.concatenate([[lam[0] + 2.0], lam])  # t = 0 has no noise; pacing only
    return abar, lam


ABAR, LAMBDA = schedule()
# Pacing: denoising progress u in [0, 1] -> log SNR, quick through the featureless
# high-noise steps, slow where the picture forms, then settling.
_PACE = PchipInterpolator([0.0, 0.14, 0.62, 1.0], [LAMBDA[STEPS], -3.0, 4.0, LAMBDA[0]])


def step_of(u):
    """Continuous step t (1000 -> 0) at denoising progress u."""
    lam = _PACE(np.clip(u, 0.0, 1.0))
    return float(np.interp(lam, LAMBDA[::-1], np.arange(STEPS + 1)[::-1]))


def abar_at(t):
    return float(np.interp(t, np.arange(STEPS + 1), ABAR))


def timeline(s):
    """(picture, continuous t) at time s: A forwards, A rewound to its noise, B."""
    if s < NOISE_UP[0]:
        u = (s - DENOISE_A[0]) / (DENOISE_A[1] - DENOISE_A[0])
        return "A", step_of(u)
    if s < DENOISE_B[0]:
        u = smoothstep((s - NOISE_UP[0]) / (NOISE_UP[1] - NOISE_UP[0]))
        return "A", step_of(1.0 - float(u))
    u = (s - DENOISE_B[0]) / (DENOISE_B[1] - DENOISE_B[0])
    return "B", step_of(u)


def butterfly_centres():
    """Temple Fay's butterfly curve, sampled evenly by arc length, in [-1, 1]."""
    th = np.linspace(0.0, 24 * np.pi, 400_000)
    r = np.exp(np.cos(th)) - 2 * np.cos(4 * th) - np.sin(th / 12) ** 5
    x, y = np.sin(th) * r, np.cos(th) * r
    x -= 0.5 * (x.max() + x.min())
    y -= 0.5 * (y.max() + y.min())
    k = 0.97 / max(np.abs(x).max(), np.abs(y).max())
    x, y = x * k, y * k
    arc = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    pick = np.searchsorted(arc, np.linspace(0, arc[-1], CENTRES, endpoint=False))
    pts = np.stack([x[pick], y[pick]], 1)
    radius = np.hypot(pts[:, 0], pts[:, 1] - 0.05)
    lut = palette_lut(BUTTERFLY, 256)
    colours = lut[np.clip((radius / radius.max()) ** 0.8 * 255, 0, 255).astype(int)]
    return pts, colours


def galaxy_centres(rng):
    """A two-armed logarithmic spiral galaxy with a bulge, in [-1, 1]."""
    n_bulge, n_field = 700, 350
    n_arm = (CENTRES - n_bulge - n_field) // 2
    parts, kinds = [], []
    bulge = rng.normal(0.0, 0.11, (n_bulge, 2)) * np.array([1.0, 0.85])
    parts.append(bulge)
    kinds.append(np.zeros(n_bulge))
    for arm in range(2):
        th = np.sqrt(rng.random(n_arm)) * 3.1 * np.pi + 0.25
        r = 0.10 * np.exp(0.235 * th)
        phi = th + np.pi * arm
        spread = 0.018 + 0.05 * r
        x = r * np.cos(phi) + rng.normal(0, 1, n_arm) * spread
        y = r * np.sin(phi) + rng.normal(0, 1, n_arm) * spread
        parts.append(np.stack([x, y], 1))
        kinds.append(np.ones(n_arm))
    rad = 0.95 * np.sqrt(rng.random(n_field))
    ang = rng.random(n_field) * 2 * np.pi
    parts.append(np.stack([rad * np.cos(ang), rad * np.sin(ang)], 1))
    kinds.append(np.full(n_field, 2.0))
    pts, kind = np.concatenate(parts), np.concatenate(kinds)
    pts *= 0.95 / np.abs(pts).max()
    radius = np.hypot(pts[:, 0], pts[:, 1])
    lut = palette_lut(GALAXY, 256)
    colours = lut[np.clip(radius / 0.95 * 255, 0, 255).astype(int)].copy()
    knots = (kind == 1) & (rng.random(len(pts)) < 0.12)
    colours[knots] = palette_lut([NEBULA, NEBULA], 2)[0]
    return pts, colours


def ddim(x_start, centres, device):
    """
    Deterministic DDIM sampling (eta = 0) from t = T to 0 with the exact denoiser of a
    mixture of Gaussians N(c_i, BLOB^2 I). Returns positions at every t, (T + 1, N, 2).

    The posterior weights softmax(-|x - a c_i|^2 / 2v) over the centres are exactly an
    attention layer (query x, keys and values the centres), so they run through
    torch's fused fp32 attention kernel: q = (x, 1), k = (a c / v, -a^2 |c|^2 / 2v),
    v = c, scale 1.
    """
    n, m = len(x_start), len(centres)
    c = torch.tensor(centres, device=device, dtype=torch.float32)
    c2 = (c * c).sum(1)
    q = torch.zeros(1, 1, n, 8, device=device)
    q[0, 0, :, :2] = torch.tensor(x_start, device=device)
    q[0, 0, :, 2] = 1.0
    keys = torch.zeros(1, 1, m, 8, device=device)
    values = torch.zeros(1, 1, m, 8, device=device)
    values[0, 0, :, :2] = c
    out = torch.empty((STEPS + 1, n, 2), device=device)
    out[STEPS] = q[0, 0, :, :2]
    for t in range(STEPS, 0, -1):
        ab, ab_prev = ABAR[t], ABAR[t - 1]
        a = float(np.sqrt(ab))
        var = a * a * BLOB**2 + (1.0 - ab)
        keys[0, 0, :, :2] = (a / var) * c
        keys[0, 0, :, 2] = (-0.5 * a * a / var) * c2
        mean = F.scaled_dot_product_attention(q, keys, values, scale=1.0)
        x = q[0, 0, :, :2]
        mc = mean[0, 0, :, :2]  # posterior mean of the blob centre
        x0 = mc + (a * BLOB**2 / var) * (x - a * mc)  # E[x0 | x_t]
        eps = (x - a * x0) / np.sqrt(1.0 - ab)
        q[0, 0, :, :2] = np.sqrt(ab_prev) * x0 + np.sqrt(1.0 - ab_prev) * eps
        out[t - 1] = q[0, 0, :, :2]
    return out.cpu().numpy()


def nearest(points, centres, device):
    """Index of the nearest centre for every point."""
    p = torch.tensor(points, device=device)
    c = torch.tensor(centres, device=device, dtype=torch.float32)
    idx = [torch.cdist(p[i : i + 8192], c).argmin(1) for i in range(0, len(p), 8192)]
    return torch.cat(idx).cpu().numpy()


def digit_cells(size):
    """Masks of 0..9 in Computer Modern, equal-width cells on one baseline."""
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


def halo_of(mask, pad=16, sigma=8.0):
    padded = np.pad(mask, pad)
    return np.clip(cv2.GaussianBlur(padded, (0, 0), sigma) * 2.4, 0, 1), pad


def generate(settings: ImageProcessingSettings = None):
    """
    A 2D diffusion model sampled exactly, as a one-shot (seed 0 for the post).

    Data: two pictures, each a mixture of CENTRES equal Gaussians N(c_i, BLOB^2 I) in
    [-1, 1]^2 (DDPM's data range): Temple Fay's butterfly curve sampled by arc length,
    and a two-armed logarithmic spiral galaxy (bulge, arms, field; jitter from
    settings.rng). Forward process (DDPM, Ho et al. 2020): T = 1000, beta linear from
    1e-4 to 0.02, q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I). Because the data
    is a Gaussian mixture, the ideal denoiser is exact: with a = sqrt(abar_t) and
    v = a^2 BLOB^2 + 1 - abar_t, the responsibilities are softmax(-|x - a c_i|^2 / 2v)
    and E[x_0 | x_t] = m + (a BLOB^2 / v)(x - a m), m their weighted mean of c_i. No
    network is trained. Sampling is deterministic DDIM (eta = 0, Song, Meng & Ermon
    2020) over all 1000 steps: x_{t-1} = sqrt(abar_{t-1}) x0_hat +
    sqrt(1 - abar_{t-1}) eps_hat.

    PARTICLES samples start from eps ~ N(0, I) (settings.rng; the post uses --seed 0).
    Picture A is sampled from eps; then the same DDIM trajectory is played backwards
    (DDIM is deterministic, so this is its exact inversion) and every dot returns to its
    own eps; picture B is sampled from exactly that eps. Both trajectories are
    precomputed on the GPU (all 1001 states stored, ~15 s); a frame interpolates the
    stored states at its continuous t, a pure function of time. Pacing: progress u maps
    to log SNR through a monotone spline (fast through the featureless high-noise
    steps). Timeline: 0-4.6 s denoise A, rest, 6-8 s rewind A, 8-12.6 s denoise B,
    rest, fade over the last 0.45 s.

    Rendering (torch): dots are splatted with their colour (the colour of the blob they
    land on, swapped to B's during the rewind), with a per-dot twinkle. A blurred
    density gives a height field whose normals light the dots as glass: diffuse,
    rim and a sharp specular from a slowly turning light; two-scale bloom; tone map
    1 - exp(-EXPOSURE x). Text is LaTeX (latex_mask) with dark halos: the forward
    formula, the step counter t and two glowing bars for sqrt(abar_t) and
    sqrt(1 - abar_t). The opening hook is drawn by render_frames.

    Soundtrack: see soundtrack().
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    device = select_device()

    eps = rng.standard_normal((PARTICLES, 2)).astype(np.float32)
    cent_a, col_a = butterfly_centres()
    cent_b, col_b = galaxy_centres(rng)
    twinkle_f = rng.uniform(0.35, 1.1, PARTICLES).astype(np.float32)
    twinkle_p = rng.uniform(0, 2 * np.pi, PARTICLES).astype(np.float32)

    logger.info("Sampling picture A (1000 DDIM steps, exact denoiser)")
    traj_a = ddim(eps, cent_a, device)
    x0_a = traj_a[0]
    logger.info("Sampling picture B from the same noise")
    traj_b = ddim(eps, cent_b, device)
    colour_a = col_a[nearest(x0_a, cent_a, device)]
    colour_b = col_b[nearest(traj_b[0], cent_b, device)]

    def positions(s):
        phase, t = timeline(s)
        traj = traj_a if phase == "A" else traj_b
        i = min(int(np.floor(t)), STEPS - 1)
        f = t - i
        return (1 - f) * traj[i] + f * traj[i + 1], t

    # --- GPU state, built once ----------------------------------------------------
    def gpu(a):
        return torch.tensor(np.asarray(a, np.float32), device=device)

    col_a_t, col_b_t = gpu(colour_a), gpu(colour_b)
    tw_f, tw_p = gpu(twinkle_f), gpu(twinkle_p)
    yy, xx = torch.meshgrid(
        torch.arange(HEIGHT, device=device, dtype=torch.float32),
        torch.arange(WIDTH, device=device, dtype=torch.float32),
        indexing="ij",
    )
    rr = torch.sqrt(((xx - CENTRE[0]) / WIDTH) ** 2 + ((yy - CENTRE[1]) / WIDTH) ** 2)
    bg_c = gpu(palette_lut([BG_CENTRE, BG_CENTRE], 2)[0])
    bg_e = gpu(palette_lut([BG_EDGE, BG_EDGE], 2)[0])
    mix = torch.clamp(rr / 1.05, 0, 1)[..., None] ** 1.2
    background = bg_c * (1 - mix) + bg_e * mix
    k_core = gaussian_kernel(1.0, device)
    k_height = gaussian_kernel(2.2, device)
    k_glow = gaussian_kernel(7.0, device)

    def hex_rgb(h):
        return gpu([int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)])

    ink = hex_rgb(INK)
    picture_c, noise_c = hex_rgb(PICTURE_BAR), hex_rgb(NOISE_BAR)

    # --- Text, built once (masks as GPU tensors) ------------------------------------
    def tex_item(tex, size):
        mask = latex_mask(tex, size)
        halo, pad = halo_of(mask)
        return gpu(mask), gpu(halo), pad

    labels = [(tex_item(tex, TEXT_SIZE), a, b) for tex, a, b in LABELS]
    formula = tex_item(
        r"$x_t = \sqrt{\bar\alpha_t}\ x_0 + \sqrt{1-\bar\alpha_t}\ \epsilon$",
        TEXT_SIZE,
    )
    digits = digit_cells(SMALL_SIZE)
    prefix = np.pad(latex_mask(r"$t\ =$", SMALL_SIZE), ((0, 0), (0, 16)))
    prefix = np.pad(prefix, ((max(0, digits[0].shape[0] - prefix.shape[0]), 0), (0, 0)))
    prefix = prefix[-digits[0].shape[0] :]
    lab_pic = tex_item(r"$\sqrt{\bar\alpha_t}$", SMALL_SIZE)
    lab_noise = tex_item(r"$\sqrt{1-\bar\alpha_t}$", SMALL_SIZE)
    counter_cache = {}

    def counter(n):
        if n not in counter_cache:
            mask = np.hstack([prefix] + [digits[int(d)] for d in str(n)])
            halo, pad = halo_of(mask)
            counter_cache[n] = (gpu(mask), gpu(halo), pad)
        return counter_cache[n]

    def put(img, item, x, y, colour, alpha, centre=True):
        mask, halo, pad = item
        x, y = int(x), int(y)
        h, w = mask.shape
        if centre:
            x -= w // 2
        hy0, hx0 = y - pad, x - pad
        hh, hw = halo.shape
        img[hy0 : hy0 + hh, hx0 : hx0 + hw] *= 1 - 0.7 * alpha * halo[..., None]
        a = alpha * mask[..., None]
        region = img[y : y + h, x : x + w]
        region.mul_(1 - a).add_(a * colour)
        return x + w

    bar_x = {}

    def render(frame):
        s = frame / (FRAME_COUNT - 1) * DURATION
        pts, t = positions(s)
        ab = abar_at(t)
        zoom = (
            1.0
            + 0.035 * float(smoothstep((s - 4.4) / 1.6))
            - 0.035 * float(smoothstep((s - 6.0) / 1.6))
            + 0.045 * float(smoothstep((s - 12.4) / 2.6))
        )
        p = gpu(pts)
        px = CENTRE[0] + SCALE * zoom * p[:, 0]
        py = CENTRE[1] - SCALE * zoom * p[:, 1]
        swap = float(
            smoothstep((s - COLOUR_SWAP[0]) / (COLOUR_SWAP[1] - COLOUR_SWAP[0]))
        )
        colours = col_a_t * (1 - swap) + col_b_t * swap
        twinkle = 0.72 + 0.28 * torch.sin(2 * np.pi * tw_f * s + tw_p)
        twinkle = twinkle * (1.0 + NOISE_BOOST * (1.0 - ab))  # lone dots read as noise
        canvas = torch.zeros(HEIGHT, WIDTH, 4, device=device)
        weights = torch.cat([colours, torch.ones_like(colours[:, :1])], 1)
        splat(canvas, px, py, weights * (DOT_GAIN * twinkle)[:, None])
        emission, density = canvas[..., :3], canvas[..., 3:]

        # Glass: a height field from the density, lit from a slowly turning light.
        height = blur(density, k_height)[..., 0]
        gy = torch.zeros_like(height)
        gx = torch.zeros_like(height)
        gx[:, 1:-1] = height[:, 2:] - height[:, :-2]
        gy[1:-1] = height[2:] - height[:-2]
        k = 5.0
        nx, ny, nz = -k * gx, -k * gy, torch.ones_like(height)
        norm = torch.rsqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx * norm, ny * norm, nz * norm
        ang = 2.4 + 0.22 * s
        light = np.array([np.cos(ang), -np.sin(ang), 1.2])
        light /= np.linalg.norm(light)
        half = light + np.array([0, 0, 1.0])
        half /= np.linalg.norm(half)
        diffuse = torch.clamp(nx * light[0] + ny * light[1] + nz * light[2], 0, 1)
        spec = torch.clamp(nx * half[0] + ny * half[1] + nz * half[2], 0, 1) ** 70
        presence = 1 - torch.exp(-2.2 * height)
        rim = (1 - nz) ** 1.5 * presence
        core = blur(emission, k_core)
        tint = core / (core.amax(-1, keepdim=True) + 1e-3)
        lit = (
            core * (0.55 + 0.65 * diffuse)[..., None]
            + (0.9 * rim)[..., None] * tint
            + (1.1 * spec * presence)[..., None]
        )
        # Bars (into the light, so they bloom too).
        bars = torch.zeros(HEIGHT, WIDTH, 3, device=device)
        for key, value, colour in (("pic", np.sqrt(ab), picture_c),
                                   ("noise", np.sqrt(1 - ab), noise_c)):  # fmt: skip
            x0 = bar_x.get(key)
            if x0 is None:
                continue
            y0 = BARS_Y + 14
            bars[y0 : y0 + BAR_H, x0 : x0 + BAR_LEN] += 0.12 * colour
            n = int(round(BAR_LEN * value))
            if n > 0:
                bars[y0 : y0 + BAR_H, x0 : x0 + n] += 0.95 * colour
        total = lit + bars
        glow = 0.55 * blur(total, k_glow) + 0.45 * wide_blur(total, 36.0, 6)
        image = background + total + glow
        image = 1 - torch.exp(-EXPOSURE * image)

        # Text.
        for item, a, b in labels:
            alpha = float(
                smoothstep((s - a) / LABEL_FADE)
                * (1 - smoothstep((s - b) / LABEL_FADE))
            )
            if alpha > 0:
                put(image, item, CENTRE[0], LABEL_Y, ink, alpha)
        put(image, formula, CENTRE[0], FORMULA_Y, ink, 1.0)
        put(image, counter(int(round(t))), CENTRE[0] - 70, COUNTER_Y, ink, 1.0, False)
        x = 90
        end = put(image, lab_pic, x, BARS_Y, picture_c, 1.0, False)
        bar_x["pic"] = end + 18
        x = 545
        end = put(image, lab_noise, x, BARS_Y, noise_c, 1.0, False)
        bar_x["noise"] = end + 18

        fade = 1 - float(smoothstep((s - (DURATION - END_FADE)) / END_FADE))
        return image * (255.0 * fade)

    render(0)  # sets the bar positions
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
    The diffusion formula applied to sound. One-shot: circular=False, loop=False.

    x0 is a chord (a choir on "u" over strings), eps is a fixed take of soft, filtered
    noise (the same noise in both halves, like the dots). At every instant the track is
    sqrt(abar_t) x0 + sqrt(1 - abar_t) eps with the picture's own t(s), so the hiss
    clears into the chord as the butterfly forms, swamps it again as the butterfly is
    noised, and clears into a second chord (the galaxy) from the same hiss. Chord A is
    the tonic major ninth, chord B a brighter IV-add9. Sparse accents: a soft piano
    note whenever the picture weight sqrt(abar_t) crosses 0.5, 0.8 and 0.97 while
    denoising (the shape appearing), rising through the chord; a low piano octave as
    each picture lands. Long reverb; master(loop=False).
    """
    sr = audio.SAMPLE_RATE
    root = int(rng.choice(ROOTS))
    scale = Scale(root, "lydian")
    n = int(DURATION * sr)
    s = np.arange(n) / sr
    grid = np.linspace(0, DURATION, 1501)
    w_pic = np.array([np.sqrt(abar_at(timeline(x)[1])) for x in grid])
    w_pic = np.interp(s, grid, w_pic)
    w_noise = np.sqrt(np.clip(1 - w_pic**2, 0, 1))
    end = 1 - smoothstep((s - (DURATION - 1.2)) / 1.2)

    def chord(degrees, start, length):
        """Choir on every note, strings on the bass, sounding over [start, start+length]."""
        out = np.zeros((n, 2))
        for j, d in enumerate(degrees):
            f = scale.hz(d)
            v = audio.choir(f, length, 0.16, attack=0.05, release=0.1, vowel="u")
            audio.add(out, v, start, circular=False)
        bass = audio.strings(scale.hz(degrees[0], octave=-1), length, 0.14,
                             attack=0.05, release=0.1, brightness=0.25)  # fmt: skip
        audio.add(out, bass, start, circular=False)
        return out

    split = NOISE_UP[1]
    chord_a = chord((0, 2, 4, 8), 0.0, split + 0.5)  # I add9 (lydian: bright, dreamy)
    chord_b = chord((3, 5, 7, 11), split - 0.5, DURATION - split + 0.5)  # #iv colour
    in_b = smoothstep((s - (NOISE_UP[1] - 0.3)) / 0.6)[:, None]
    x0 = chord_a * (1 - in_b) + chord_b * in_b
    noise = rng.standard_normal((n, 2))
    noise = audio.lowpass(audio.highpass(noise, 300.0, circular=False), 2600.0,
                          order=2, circular=False)  # fmt: skip
    noise *= np.sqrt((x0**2).mean()) / np.sqrt((noise**2).mean())
    track = (w_pic[:, None] * x0 + 0.55 * w_noise[:, None] * noise) * end[:, None]

    # Accents.
    for a, b, deg0 in (
        (DENOISE_A[0], DENOISE_A[1], 0),
        (DENOISE_B[0], DENOISE_B[1], 3),
    ):
        for k, level in enumerate((0.5, 0.8, 0.97)):
            inside = (s >= a) & (s <= b) & (w_pic >= level)
            if inside.any():
                when = s[np.argmax(inside)]
                note = audio.piano(scale.hz(deg0 + 2 * k + 4), 0.32, length=4.0)
                audio.add(track, audio.pan(note, 0.35 * (k - 1)), when, circular=False)
        land = b + 0.05
        low = audio.piano(scale.hz(deg0, octave=-1), 0.4, length=5.0)
        audio.add(track, audio.pan(low, 0.0), land, circular=False)
    room = audio.reverb(track, rng, rt60=4.0, wet=1.0, tone=3500.0, circular=False)
    track = 0.75 * track + 0.45 * room
    track = audio.lowpass(track, 5000.0, order=4, circular=False)
    track = audio.highpass(track, 55.0, circular=False)
    logger.info(f"Soundtrack: root MIDI {root}, lydian")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
