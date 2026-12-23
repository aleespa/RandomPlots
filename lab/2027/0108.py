"""
A Rogue Wave Is Just Bad Timing

A rogue wave is a wall of water two or three times taller than the sea around it,
appearing out of nowhere on an ordinary day. Sailors told of them for centuries;
in 1995 the Draupner oil platform measured one: a 25.6 metre wave in a 12 metre sea.

You don't need a storm to make one. An ocean is a sum of simple waves, and on deep
water the long ones travel faster than the short ones (ω = √(gk)). Every so often
their crests arrive at the same place at the same moment, and they simply add up:
ordinary waves, bad timing, a monster.

Here the sea is rewound and split into long, medium and short waves. Each one rolls
along at its own speed, and all three crest at the glowing marker at once.

Listen: a slow pad that opens up and swells as the waves fall into step, and a
soft marimba only when it matters.

Made with Python, NumPy & PyTorch. Sound synthesized in NumPy.
#roguewave #oceanwaves #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from common import audio
from common.gpu import select_device, wide_blur
from common.image_processing import ImageProcessingSettings
from common.music import Scale
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    frame_count,
    latex_mask,
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "Can calm water build\na monster wave?"
HOOK_Y = 268
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds
COVER_SECONDS = 5.36  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- Timeline (video seconds) ------------------------------------------------------
T_FOCUS = 4.6  # sea time at which every focused crest meets at the marker
REWIND = (6.7, 8.4)  # sea time runs backwards over this window...
REWIND_TO = 1.0  # ...back to this sea time, then forwards again
SPLIT = (6.55, 7.15)  # the sea splits into its three bands
MERGE = (11.1, 11.9)  # and comes back together just before the second focus
SLOW = (11.6, 12.6, 0.45)  # slow motion through the second focus: from, full, rate
FADE = 0.45  # s of fade to black at the end

# --- The sea (metres, seconds) -----------------------------------------------------
G = 9.81
SIGMA = 0.6  # standard deviation of the surface height
PEAK_RATIO = 8.0  # focused crest height over SIGMA (a rogue wave: > ~5)
N_FOCUSED, N_RANDOM = 44, 64
LAMBDA = (2.5, 36.0)  # wavelengths of the background sea, metres
LAMBDA_FOCUSED = (3.0, 50.0)  # and of the focused group
SPREAD_FOCUSED = 1.0  # rad, half-width of the focused group's directions
FOCUSED_TILT = 0.35  # focused amplitudes grow as wavelength^this
SPREAD_RANDOM = 0.65  # rad, sd of the background sea's directions
CREST = 0.1  # second-order (Stokes-like) sharpening, per metre
BANDS = (11.0, 22.0)  # metres: short < 11 < medium < 22 < long
AA_PX = 3.0  # a component fades out where one wavelength spans fewer px than this

# --- Camera ------------------------------------------------------------------------
EYE, EYE_STRIP = 5.0, 7.0  # m above the mean sea level
RADIUS = (18.0, 13.0)  # m from the focus point, dollying in over the video
PSI0, PSI_SWEEP = 0.0, 0.42  # camera yaw and how far it orbits (rad)
WAVE_HEADING = np.pi + 0.3  # the swell runs towards the camera, a little across
F_FULL, HORIZON_FULL = 1300.0, 585.0  # focal length (px) and horizon row
F_STRIP, HORIZON_STRIP = 700.0, 64.0
STRIP_TOP, STRIP_H, STRIP_GAP = 430, 418, 24  # the three band panels
DEPTH = (0.6, 2500.0, 1000)  # near, far (m), samples per column
FOG = 260.0  # m
MOON_AZ, MOON_EL, MOON_R = 0.07, 0.045, 0.011  # rad, relative to the camera's start
PILLAR = 3.0  # m, height of the marker of light at the focus point

# --- Look: dark glass sea, cyan light, warm counter-accent -------------------------
ZENITH, HORIZON_SKY = "#010309", "#0b2440"
BODY = "#010912"
CYAN = "#33cfff"
ICE = "#c9f4ff"
ORANGE = "#ff8a2a"
MOON = "#ff9d52"
CONTOUR_STEP = 0.5  # contour spacing in SIGMA
EXPOSURE = 1.25
TEXT = (0.96, 0.95, 0.92)
GPU_WORKERS = 3
CAST = 2  # the ray caster runs on every CAST-th column; shading is per pixel
CHUNK = 6  # wave components per GPU pass

# --- Sound -------------------------------------------------------------------------
ROOTS = (45, 47, 50)  # A2, B2, D3: a minor key on one of these


def rgb(colour):
    return np.array([int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)], np.float32)


def tsmooth(x):
    """smoothstep for torch tensors."""
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def sea_time(t):
    """Video time -> sea time: forward, a smooth rewind, forward, slow motion."""
    grid = np.linspace(0.0, DURATION, 6001)
    a, b = REWIND
    bump = 6 * (grid - a) * (b - grid) / (b - a) ** 3  # integrates to 1 over REWIND
    bump = np.where((grid > a) & (grid < b), bump, 0.0)
    shift = REWIND[1] - REWIND_TO  # what the rewind takes away, on top of 1x
    slow = smoothstep((grid - SLOW[0]) / (SLOW[1] - SLOW[0])) * (1 - SLOW[2])
    speed = 1.0 - shift * bump - slow
    s = np.concatenate(
        [[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(grid))]
    )
    return np.interp(t, grid, s)


def make_sea(rng):
    """
    The wave components: wavenumber vectors k, frequencies ω = √(g|k|), amplitudes and
    phases. The focused group's phases put every crest at the origin at sea time T_FOCUS;
    the background sea has random phases. Amplitudes are scaled so the focused crest is
    PEAK_RATIO standard deviations of the whole surface.
    """
    lam_f = np.geomspace(*LAMBDA_FOCUSED, N_FOCUSED) * np.exp(
        rng.normal(0, 0.04, N_FOCUSED)
    )
    lam_r = np.exp(rng.uniform(np.log(LAMBDA[0]), np.log(LAMBDA[1]), N_RANDOM))
    lam = np.concatenate([lam_f, lam_r])
    heading = np.concatenate(
        [
            WAVE_HEADING + SPREAD_FOCUSED * rng.uniform(-1, 1, N_FOCUSED),
            WAVE_HEADING + SPREAD_RANDOM * rng.standard_normal(N_RANDOM),
        ]
    )
    k = 2 * np.pi / lam
    omega = np.sqrt(G * k)
    shape = (lam / LAMBDA[1]) ** 0.75  # longer waves are taller
    shape[:N_FOCUSED] = (lam[:N_FOCUSED] / LAMBDA[1]) ** FOCUSED_TILT
    shape_f, shape_r = shape[:N_FOCUSED], shape[N_FOCUSED:]
    alpha_f = PEAK_RATIO * SIGMA / shape_f.sum()
    rest = SIGMA**2 - 0.5 * (alpha_f * shape_f) @ (alpha_f * shape_f)
    alpha_r = np.sqrt(2 * max(rest, 0.05 * SIGMA**2) / (shape_r @ shape_r))
    amp = np.concatenate([alpha_f * shape_f, alpha_r * shape_r])
    phase = np.concatenate(
        [omega[:N_FOCUSED] * T_FOCUS, rng.uniform(0, 2 * np.pi, N_RANDOM)]
    )
    focused = np.arange(len(k)) < N_FOCUSED
    return dict(
        kx=k * np.cos(heading),
        ky=k * np.sin(heading),
        k=k,
        omega=omega,
        amp=amp,
        phase=phase,
        lam=lam,
        focused=focused,
    )


def surface_at_origin(sea, s, mask=None):
    """Height and envelope of the (unsharpened) surface at the focus point, sea time s."""
    s = np.atleast_1d(s)
    mask = np.ones(len(sea["k"]), bool) if mask is None else mask
    z = (
        sea["amp"][mask]
        * np.exp(1j * (sea["phase"][mask] - np.outer(s, sea["omega"][mask])))
    ).sum(1)
    return z.real, np.abs(z)


def camera(t):
    """Camera position, forward and right unit vectors (horizontal) at video time t."""
    u = t / DURATION
    psi = PSI0 + PSI_SWEEP * (u - 0.5)
    radius = RADIUS[0] + (RADIUS[1] - RADIUS[0]) * smoothstep(u)
    fwd = np.array([np.cos(psi), np.sin(psi)])
    right = np.array([fwd[1], -fwd[0]])
    return -radius * fwd, fwd, right


def generate(settings: ImageProcessingSettings = None):
    """
    Dispersive focusing of linear deep-water waves, as a one-shot: a rogue wave that
    forms out of an ordinary sea, then the same sea rewound and split into three
    wavelength bands, each running at its own speed, crest together at the marker.

    The sea is a closed-form sum of N_FOCUSED + N_RANDOM plane waves,
    η(x, s) = Σ aₙ cos(kₙ·x − ωₙ s + φₙ), with the deep-water dispersion ωₙ = √(g|kₙ|).
    The focused group's phases φₙ = ωₙ T_FOCUS make every crest meet at the origin at
    sea time T_FOCUS (linear superposition: the peak is Σ aₙ = PEAK_RATIO σ); the
    background sea has random phases. A second-order term CREST·(η² − σ²) sharpens
    crests and flattens troughs. `make_sea` draws every component from settings.rng.

    Time: sea time s(t) (`sea_time`) runs at 1x through the first focus (t = 4.6 s),
    then a smooth rewind over REWIND back to REWIND_TO, forwards again, and slow
    motion through the second focus (~12 s). The camera orbits the focus point at
    EYE metres, yawing PSI_SWEEP and dollying from RADIUS[0] to RADIUS[1] m.
    During SPLIT the full view cross-fades into three stacked panels (long, medium,
    short bands, whose sum is the sea) with a marker of light at the focus point;
    during MERGE they fade back into the full view.

    Rendering (torch, GPU): a height-field ray caster ("voxel space"). The camera has
    no pitch (an off-centre horizon instead), so each screen column is a vertical
    plane; along it the surface is sampled at DEPTH geometric depths, each sample is
    projected, and a running minimum of the projected rows (cummin) gives occlusion;
    `searchsorted` finds each pixel's sample, interpolated between neighbours.
    Components fade out where their wavelength is under AA_PX px on screen. Shading:
    Fresnel reflection of a night sky with a low orange moon (its glitter path), a
    dark glass body, cyan subsurface glow on crests, and glowing height contours every
    CONTOUR_STEP σ whose colour runs from cyan to orange with height, so only the
    rogue wave gets warm rings. Two-scale bloom, exponential tone mapping. Text is
    LaTeX (latex_mask), composited on the GPU with a soft glow.

    The posted soundtrack is `--seed 0` with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    sea = make_sea(rng)
    peak = sea["amp"][sea["focused"]].sum()
    logger.info(
        f"Sea: {len(sea['k'])} components, focused crest {peak:.2f} m "
        f"= {peak / SIGMA:.1f} sigma, Hs = {4 * SIGMA:.2f} m"
    )
    lam = sea["lam"]
    bands = [lam >= BANDS[1], (lam >= BANDS[0]) & (lam < BANDS[1]), lam < BANDS[0]]
    speeds = [np.sqrt(G / sea["k"][b]).mean() for b in bands]  # phase speed c = √(g/k)

    device = select_device()

    def gpu(a, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)

    comps = {
        key: gpu(sea[key]) for key in ("kx", "ky", "k", "omega", "amp", "phase", "lam")
    }
    masks = [gpu(np.ones(len(lam), bool), torch.bool)] + [
        gpu(b, torch.bool) for b in bands
    ]
    z_samples = np.geomspace(DEPTH[0], DEPTH[1], DEPTH[2])
    zs = gpu(z_samples)
    cols = torch.arange(WIDTH, device=device, dtype=torch.float32) + 0.5
    cast_cols = cols.view(-1, CAST).mean(1)

    def antialias(f, eye):
        """(D, N) amplitude weights: a component fades where its wavelength, seen along
        the ray at depth Z, spans fewer than AA_PX rows (f·eye·λ / Z²)."""
        span = f * eye * comps["lam"][None, :] / zs[:, None] ** 2
        return 1 - torch.exp(-((span / AA_PX) ** 2))

    aa = {F_FULL: antialias(F_FULL, EYE), F_STRIP: antialias(F_STRIP, EYE_STRIP)}

    sky_top, sky_horizon = gpu(rgb(ZENITH)), gpu(rgb(HORIZON_SKY))
    body, cyan, ice = gpu(rgb(BODY)), gpu(rgb(CYAN)), gpu(rgb(ICE))
    orange, moon_rgb = gpu(rgb(ORANGE)), gpu(rgb(MOON))
    moon_dir = np.array(
        [
            np.cos(MOON_EL) * np.cos(PSI0 - PSI_SWEEP / 2 + MOON_AZ),
            np.cos(MOON_EL) * np.sin(PSI0 - PSI_SWEEP / 2 + MOON_AZ),
            np.sin(MOON_EL),
        ]
    )

    def sky(dx, dy, dz):
        """Night-sky radiance for (unnormalised) directions: gradient, moon, haze."""
        norm = torch.sqrt(dx * dx + dy * dy + dz * dz)
        dx, dy, dz = dx / norm, dy / norm, dz / norm
        e = dz.clamp(min=0)
        mix = (e / 0.4).clamp(max=1) ** 0.55
        out = sky_horizon * (1 - mix)[..., None] + sky_top * mix[..., None]
        cos_m = dx * moon_dir[0] + dy * moon_dir[1] + dz * moon_dir[2]
        ang2 = (2 * (1 - cos_m)).clamp(min=0)
        ang = torch.sqrt(ang2)
        disc = torch.sigmoid((MOON_R - ang) / 0.0012)
        halo = 0.5 * torch.exp(-ang2 / 0.03**2) + 0.12 * torch.exp(-ang2 / 0.16**2)
        glow = 0.25 * torch.exp(-((dz / 0.05) ** 2)) * torch.exp(-ang2 / 0.6**2)
        out = out + moon_rgb * (1.6 * disc + 0.6 * halo + glow)[..., None]
        return out

    def view(s, t, rows, horizon, f, eye, mask, with_pillar):
        """
        One perspective view of the sea (the components in `mask`) at sea time s:
        a linear-light (rows, WIDTH, 3) image and its emissive part.
        """
        cam, fwd, right = camera(t)
        u = (cols - WIDTH / 2) / f
        dx = fwd[0] + u * right[0]
        dy = fwd[1] + u * right[1]
        uc = (cast_cols - WIDTH / 2) / f
        cdx, cdy = fwd[0] + uc * right[0], fwd[1] + uc * right[1]
        px = cam[0] + cdx[:, None] * zs[None, :]  # (W / CAST, D)
        py = cam[1] + cdy[:, None] * zs[None, :]
        eta = torch.zeros_like(px)
        gx = torch.zeros_like(px)
        gy = torch.zeros_like(px)
        idx = torch.nonzero(mask).flatten()
        weights = aa[f]
        for start in range(0, len(idx), CHUNK):
            c = idx[start : start + CHUNK]
            ph = (
                px[..., None] * comps["kx"][c]
                + py[..., None] * comps["ky"][c]
                + (comps["phase"][c] - comps["omega"][c] * s)
            )
            a = comps["amp"][c] * weights[:, c]  # (D, n)
            cs, sn = torch.cos(ph), torch.sin(ph)
            eta += (cs * a).sum(-1)
            sa = sn * a
            gx -= (sa * comps["kx"][c]).sum(-1)
            gy -= (sa * comps["ky"][c]).sum(-1)
        var = (comps["amp"][idx] ** 2).sum() / 2
        sharp = 1 + 2 * CREST * eta
        eta = eta + CREST * (eta * eta - var)
        gx, gy = gx * sharp, gy * sharp

        y = horizon + f * (eye - eta) / zs[None, :]  # projected row of every sample
        m = torch.cummin(y, dim=1).values
        r = torch.arange(rows, device=device, dtype=torch.float32) + 0.5
        target = (-r)[None, :].expand(len(cast_cols), rows).contiguous()
        hit = torch.searchsorted((-m).contiguous(), target)  # first j with m_j <= r
        is_sky = (hit >= DEPTH[2]).float()  # (W / CAST, rows)
        j = hit.clamp(1, DEPTH[2] - 1)
        jm = j - 1
        yj, yjm = torch.gather(y, 1, j), torch.gather(y, 1, jm)
        lam_ = ((yjm - r[None, :]) / (yjm - yj).clamp(min=1e-4)).clamp(0, 1)
        attrs = torch.stack([eta, gx, gy, zs.expand_as(eta)], -1)  # (W, D, 4)
        a1 = torch.gather(attrs, 1, j[..., None].expand(-1, -1, 4))
        a0 = torch.gather(attrs, 1, jm[..., None].expand(-1, -1, 4))
        at = a0 + (a1 - a0) * lam_[..., None]  # (W / CAST, rows, 4)
        at = torch.cat([at, is_sky[..., None]], -1).permute(1, 2, 0)  # (rows, 5, W/C)
        at = F.interpolate(at, size=WIDTH, mode="linear", align_corners=False)
        e_, sx, sy, z, is_sky = at.permute(0, 2, 1).unbind(-1)  # (rows, W) each
        is_sky = is_sky > 0.5

        # Rays for every pixel (sky pixels look up, sea pixels reflect).
        vv = (horizon - r)[:, None] / f  # (rows, 1)
        rdx, rdy = dx[None, :].expand(rows, -1), dy[None, :].expand(rows, -1)
        sky_rgb = sky(rdx, rdy, vv.expand(rows, WIDTH))

        # Sea shading.
        nx, ny, nz = -sx, -sy, torch.ones_like(sx)
        nn = torch.sqrt(nx * nx + ny * ny + 1)
        nx, ny, nz = nx / nn, ny / nn, nz / nn
        vx, vy, vz = -z * rdx, -z * rdy, eye - e_  # towards the eye
        vn = torch.sqrt(vx * vx + vy * vy + vz * vz)
        vx, vy, vz = vx / vn, vy / vn, vz / vn
        ndv = (nx * vx + ny * vy + nz * vz).clamp(min=0.0)
        rx, ry, rz = 2 * ndv * nx - vx, 2 * ndv * ny - vy, 2 * ndv * nz - vz
        rz = rz.clamp(min=0.004)
        fresnel = 0.02 + 0.98 * (1 - ndv) ** 5
        reflected = sky(rx, ry, rz)
        sigma = float(torch.sqrt(var))
        height = e_ / sigma
        crest = tsmooth((height - 2.0) / 5.0) ** 1.4
        sss = (0.1 * crest + 0.05 * tsmooth((height + 0.5) / 3.0))[..., None]
        sea_rgb = fresnel[..., None] * reflected + (1 - fresnel)[..., None] * (
            body + sss * cyan
        )
        # Glowing height contours: distance to the nearest level, in screen pixels.
        step = CONTOUR_STEP * sigma
        level = e_ / step
        gy_s = torch.zeros_like(e_)
        gx_s = torch.zeros_like(e_)
        gy_s[1:-1] = 0.5 * (e_[2:] - e_[:-2])
        gx_s[:, 1:-1] = 0.5 * (e_[:, 2:] - e_[:, :-2])
        slope = torch.sqrt(gx_s * gx_s + gy_s * gy_s).clamp(min=1e-5)
        index = torch.floor(level + 0.5)
        dist = (level - index).abs() * step / slope
        width = 0.7 + 0.12 * index.clamp(0, 10)
        line = torch.exp(-((dist / width) ** 2))
        line = (
            line
            * (0.18 + 0.82 * tsmooth((index - 1.0) / 3.0))
            * (slope < 0.6 * step).float()
        )
        line = line * torch.exp(-z / 120.0)
        warm = tsmooth((height - 3.6) / 3.0)[..., None]
        line_rgb = cyan * (1 - warm) + orange * warm
        emission = line[..., None] * line_rgb * (0.9 + 0.5 * warm)
        emission = emission + (0.22 * crest**2)[..., None] * (cyan * 0.6 + ice * 0.4)
        sea_rgb = sea_rgb + emission
        fog = (1 - torch.exp(-z / FOG))[..., None]
        sea_rgb = sea_rgb * (1 - fog) + sky_horizon * 1.4 * fog
        emission = emission * (1 - fog)
        image = torch.where(is_sky[..., None], sky_rgb, sea_rgb)
        emission = torch.where(is_sky[..., None], torch.zeros_like(emission), emission)
        # The bright specular moon path goes to bloom too.
        emission = emission + (image - 1.2).clamp(min=0) * 0.6

        if with_pillar > 0:  # a marker of light standing at the focus point
            zf = float(-(cam @ fwd))  # depth of the origin
            xf = float(WIDTH / 2 + f * (-(cam @ right)) / zf)
            h0, _ = surface_at_origin(sea, s, mask.cpu().numpy())
            h0 = float(h0[0]) + CREST * (float(h0[0]) ** 2)
            y_base = horizon + f * (eye - h0) / zf
            y_top = horizon + f * (eye - h0 - PILLAR) / zf
            across = torch.exp(-(((cols - xf) / 2.2) ** 2))[None, :]
            up = ((r - y_top) / (y_base - y_top)).clamp(0, 1)[:, None]
            inside = ((r >= y_top) & (r <= y_base + 2))[:, None].float()
            visible = (is_sky | (z > zf - 0.4)).float()
            beam = across * inside * visible * (0.25 + 0.75 * up**2)
            ring = (
                torch.exp(-(((cols - xf) / 9.0) ** 2))[None, :]
                * torch.exp(-(((r - y_base) / 3.0) ** 2))[:, None]
            )
            light = (
                with_pillar * (1.6 * beam + 0.8 * ring * visible)[..., None] * orange
            )
            image = image + light
            emission = emission + light
        return image, emission

    # --- Text, typeset once ------------------------------------------------------
    def text_item(tex, size, y, x=None):
        mask = latex_mask(tex, size)
        glow = cv2.GaussianBlur(np.pad(mask, 24), (0, 0), 9)
        h, w = mask.shape
        x0 = (WIDTH - w) // 2 if x is None else x
        return dict(mask=gpu(mask), glow=gpu(glow), x=x0, y=y)

    t_formula = text_item(
        r"$\eta = \sum_n a_n \cos(k_n x - \omega_n t + \varphi_n)$", 44, 322
    )
    t_timing = text_item(r"$\mathrm{No\ storm.\ Just\ timing.}$", 66, 232)
    t_rewind = text_item(
        r"$\mathrm{rewind{,}\ and\ split\ the\ sea\ in\ three}$", 48, 300
    )
    t_disp = text_item(
        r"$\omega = \sqrt{g\,k}\quad\mathrm{long\ waves\ run\ faster}$", 46, 300
    )
    t_once = text_item(
        r"$\mathrm{every\ crest{,}\ one\ place{,}\ one\ moment}$", 52, 300
    )
    names = ("long", "medium", "short")
    t_bands = [
        text_item(
            rf"$\mathrm{{{name}\ waves}}\quad c \approx {c:.0f}\ \mathrm{{m/s}}$",
            40,
            STRIP_TOP + i * (STRIP_H + STRIP_GAP) + 14,
            x=48,
        )
        for i, (name, c) in enumerate(zip(names, speeds))
    ]
    text_rgb = gpu(np.array(TEXT, np.float32))

    def put(canvas_lin, overlay, item, alpha):
        """Glow into the linear image now; the crisp glyphs go on after tone mapping."""
        if alpha <= 0:
            return
        g, m = item["glow"], item["mask"]
        x, y = item["x"], item["y"]
        h, w = g.shape
        y0, x0 = y - 24, x - 24
        ys, xs = slice(max(y0, 0), min(y0 + h, HEIGHT)), slice(
            max(x0, 0), min(x0 + w, WIDTH)
        )
        gg = g[ys.start - y0 : ys.stop - y0, xs.start - x0 : xs.stop - x0]
        region = canvas_lin[ys, xs]
        region *= 1 - 0.55 * alpha * gg[..., None].clamp(max=1)  # soft shadow
        region += 0.35 * alpha * gg[..., None] * gpu(rgb(ICE))
        h, w = m.shape
        overlay.append((m, x, y, alpha))

    def window(t, a, b, c, d):
        return float(
            smoothstep((t - a) / (b - a)) * (1 - smoothstep((t - c) / (d - c)))
        )

    strip_tops = [STRIP_TOP + i * (STRIP_H + STRIP_GAP) for i in range(3)]
    feather = torch.ones(STRIP_H, device=device)
    ramp = torch.linspace(0, 1, 18, device=device)
    feather[:18] = ramp
    feather[-18:] = ramp.flip(0)

    def render(frame):
        t = DURATION * frame / (FRAME_COUNT - 1)
        s = float(sea_time(t))
        split = float(smoothstep((t - SPLIT[0]) / (SPLIT[1] - SPLIT[0])))
        split *= 1 - float(smoothstep((t - MERGE[0]) / (MERGE[1] - MERGE[0])))
        with torch.no_grad():
            image = torch.zeros(HEIGHT, WIDTH, 3, device=device)
            emission = torch.zeros_like(image)
            if split < 1:
                pillar = float(t > MERGE[0]) * (1 - smoothstep((t - 13.0) / 0.8))
                full, e_full = view(
                    s, t, HEIGHT, HORIZON_FULL, F_FULL, EYE, masks[0], pillar
                )
                if pillar:  # the marker fades out after the merge
                    pass
                image += (1 - split) * full
                emission += (1 - split) * e_full
            if split > 0:
                canvas = torch.zeros_like(image)
                glow_c = torch.zeros_like(image)
                canvas += gpu(rgb(ZENITH))
                for i in range(3):
                    slide = int(
                        (1 - split) * (HEIGHT / 2 - strip_tops[i] - STRIP_H / 2) * 0.35
                    )
                    top = strip_tops[i] + slide
                    img, em = view(
                        s,
                        t,
                        STRIP_H,
                        HORIZON_STRIP,
                        F_STRIP,
                        EYE_STRIP,
                        masks[i + 1],
                        True,
                    )
                    w = feather[:, None, None]
                    canvas[top : top + STRIP_H] = (
                        canvas[top : top + STRIP_H] * (1 - w) + img * w
                    )
                    glow_c[top : top + STRIP_H] += em * w
                image += split * canvas
                emission += split * glow_c
            image = (
                image
                + 0.5 * wide_blur(emission, 7.0, 4)
                + 0.55 * wide_blur(emission, 28.0, 8)
            )

            overlay = []
            put(image, overlay, t_formula, window(t, 3.0, 3.5, 6.2, 6.6))
            put(image, overlay, t_timing, window(t, 4.3, 4.8, 6.2, 6.6))
            put(image, overlay, t_rewind, window(t, 6.7, 7.1, 8.3, 8.7))
            put(image, overlay, t_disp, window(t, 8.7, 9.1, 10.9, 11.3))
            for item in t_bands:
                put(image, overlay, item, split * window(t, 7.2, 7.7, 10.9, 11.3))
            put(image, overlay, t_once, window(t, 11.9, 12.4, 14.3, 14.7))

            out = 1 - torch.exp(-EXPOSURE * image)
            for m, x, y, alpha in overlay:
                h, w = m.shape
                ys = slice(max(y, 0), min(y + h, HEIGHT))
                xs = slice(max(x, 0), min(x + w, WIDTH))
                mm = m[ys.start - y : ys.stop - y, xs.start - x : xs.stop - x, None]
                out[ys, xs] = out[ys, xs] * (1 - alpha * mm) + alpha * mm * text_rgb
            fade = 1 - float(smoothstep((t - (DURATION - FADE)) / FADE))
            return 255.0 * out * fade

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
    track = soundtrack(sea, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


# Chords (degrees of the minor scale) on the picture's timeline: calm i, the build VI,
# the rewind iv, i, the tension VII, and home (i, add 9) on the second focus.
CHORDS = ((0.0, 0), (3.2, 5), (6.6, 3), (8.4, 0), (10.4, 6), (11.95, 0))


def focusing(sea, t):
    """How far the focused waves are in step at the marker, 0..1, at video times t:
    |Σ aₙ e^{iθₙ}| / Σ aₙ over the focused group (1 exactly at the focus)."""
    focused = sea["focused"]
    _, envelope = surface_at_origin(sea, sea_time(t), focused)
    return envelope / sea["amp"][focused].sum()


def soundtrack(sea, rng):
    """
    Drone & pad. Evolving pad chords (CHORDS) whose low-pass opens and whose level
    swells with `focusing`, the degree to which the focused waves are in step at the
    marker (computed from the same closed form as the picture): dark and quiet on the
    calm sea, open and loud as the rogue wave rises, and again on the rewind and the
    second focus. A few soft marimba notes are the only accents: the first frame, the
    first peak (root and fifth), one per wave band as the panels appear (low, middle,
    high), and a slow rising arpeggio on the second peak. One-shot: circular=False
    everywhere, master(loop=False).
    """
    sr = audio.SAMPLE_RATE
    root = int(rng.choice(ROOTS))
    scale = Scale(root, "minor")
    track = audio.silence(DURATION)
    n = len(track)
    t = np.arange(n) / sr
    q = np.interp(
        t, np.linspace(0, DURATION, 3001), focusing(sea, np.linspace(0, DURATION, 3001))
    )
    q = np.clip(q, 0, 1)

    bed = audio.silence(DURATION)
    for i, (start, degree) in enumerate(CHORDS):
        stop = CHORDS[i + 1][0] if i + 1 < len(CHORDS) else DURATION
        notes = scale.chord(degree, 3)
        if i == len(CHORDS) - 1:
            notes.append(scale.note(degree + 8))  # add 9
        length = stop - start + 0.5
        attack = 0.5 if start == 0 else 1.1
        begin = max(start - 0.35, 0.0)
        for j, midi in enumerate(notes):
            held = audio.pad(
                float(audio.midi_to_hz(midi)), length, 0.3, attack, 2.4, 0.5
            )
            audio.add(bed, audio.pan(held[:, 0], 0.35 * (j - 1)), begin, circular=False)
        low = audio.pad(
            float(audio.midi_to_hz(notes[0] - 12)), length, 0.14, attack, 2.4, 0.3
        )
        audio.add(bed, low, begin, circular=False)
    opening = (0.12 + 0.88 * q**1.5)[:, None]
    dark = audio.lowpass(bed, 320.0, circular=False)
    bright = audio.lowpass(bed, 2600.0, circular=False)
    track += (dark * (1 - opening) + bright * opening) * (0.55 + 0.65 * q)[:, None]

    def marimba(degree, octave, when, velocity, position=0.0):
        note = audio.marimba(scale.hz(degree, octave), velocity)
        audio.add(track, audio.pan(note, position), when, circular=False)

    marimba(0, 1, 0.12, 0.34, -0.2)
    marimba(0, 1, T_FOCUS, 0.5, -0.15)
    marimba(4, 1, T_FOCUS + 0.16, 0.4, 0.2)
    for i, (degree, octave) in enumerate(((0, 0), (2, 1), (4, 1))):
        marimba(degree, octave, 7.6 + 0.35 * i, 0.36, -0.4 + 0.4 * i)
    grid = np.linspace(0, DURATION, 15001)
    s = sea_time(grid)
    second = float(grid[np.flatnonzero((grid > 10) & (s >= T_FOCUS))[0]])
    for i, degree in enumerate((0, 2, 4, 8)):
        marimba(degree, 1, second + 0.2 * i, 0.42 - 0.03 * i, -0.3 + 0.2 * i)
    marimba(0, 0, second, 0.45)

    track = audio.highpass(track, 55.0, circular=False)
    track = audio.delay(track, 0.48, feedback=0.35, wet=0.18, circular=False)
    track = audio.reverb(track, rng, rt60=5.0, wet=0.45, tone=3500.0, circular=False)
    logger.info(f"Soundtrack: root {root}, second focus at {second:.2f} s")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
