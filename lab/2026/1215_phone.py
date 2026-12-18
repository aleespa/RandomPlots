"""
A Phone Inside Itself

The Droste effect, Escher's way: a picture that contains itself, spiralling in
forever. Here a phone shows the photo it sits in, and that photo shows the
phone again, all the way down.

Escher's 1956 Print Gallery left a blank hole at its centre. In 2003 Hendrik
Lenstra and Bart de Smit found the rule that fills it: bend the picture with a
conformal map from complex analysis, z ↦ z^α. Angles survive, but once around
the centre now takes you one picture deeper. The screens never close: they form
one endless spiral.

Listen: strings and a soft choir hold slow chords, and a music-box bell rings
now and then.

Made with Python & PyTorch. Sound synthesized in NumPy.
#drosteeffect #complexanalysis #mathart #generativeart #randomplots
"""

import gc
import importlib
import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

from common.gpu import select_device
from common.image_processing import ImageProcessingSettings
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    blit_mask,
    frame_count,
    latex_mask,
    render_frames,
)

PHOTO = Path(__file__).resolve().parents[2] / "assets" / "droste_phone_cosy.png"

DURATION = 15.0  # seconds, one exact loop
FRAME_COUNT = frame_count(DURATION)

LEVELS = 3  # pictures zoomed through per loop (whole, so the loop closes)
SHIFT0 = 0.35  # where in the zoom the loop starts, in pictures
UNIT = 240  # output pixels per unit of z (1 unit = half the screen's width)
FEATHER = 0.12  # outer fraction of the photo faded to black (hides the seam)
SS = 2  # supersampling
KEY_LOW, KEY_HIGH = 30, 90  # green minus max(red, blue): start / full key

TEXT = "#f4ead2"
TITLE = r"$\mathrm{A\ picture\ inside\ itself}$"
FORMULA = r"$z\ \mapsto\ z^{\,1\,-\,\frac{i\,\ln s}{2\pi}}$"
TITLE_Y, FORMULA_Y = 150, 1660


def _text_layer():
    """Full-frame alpha of the on-screen LaTeX (title and formula), built once."""
    layer = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    blit_mask(layer, latex_mask(TITLE, 62), WIDTH // 2, TITLE_Y, (1, 1, 1), 1, "centre")
    blit_mask(
        layer, latex_mask(FORMULA, 96), WIDTH // 2, FORMULA_Y, (1, 1, 1), 1, "centre"
    )
    return layer[..., :1]


def load_photo(path=PHOTO):
    """
    The photo as premultiplied RGBA (alpha = 1 - green key), and its screen: the
    centre (cx, cy), half-width and half-height in pixels, from the key's bbox.
    """
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    rgb = bgr[..., ::-1].astype(np.float32) / 255.0
    r, g, b = (rgb[..., i] * 255 for i in range(3))
    spill = g - np.maximum(r, b)
    key = np.clip((spill - KEY_LOW) / (KEY_HIGH - KEY_LOW), 0.0, 1.0)
    rgb[..., 1] = np.minimum(rgb[..., 1], np.maximum(rgb[..., 0], rgb[..., 2]) + 0.12)
    ys, xs = np.nonzero(key > 0.5)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    screen = ((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2)
    alpha = 1.0 - key
    rgba = np.concatenate([rgb * alpha[..., None], alpha[..., None]], axis=-1)
    return rgba, screen


def generate(settings: ImageProcessingSettings = None):
    """
    The Droste effect (Lenstra & de Smit, 2003) on a photo of a phone whose screen
    is chroma-key green, as a loop.

    The picture: z' in units of the screen's half-width w, centred on the screen;
    hh = screen half-height / w; n(z') = max(|X|, |Y| / hh), so the screen's
    bounding box is n < 1. The scale s is the largest factor that keeps the box
    s·(screen) inside the photo. The green, keyed to alpha, is the hole; the
    picture is P(z') = photo(z'/s) over P(z') where z'/s is in the photo (the
    rounded corners, the bezel), the fundamental domain being the region between
    the screen outline C and s·C. The photo's outer FEATHER fades to black so the
    seam (photo edge against the bezel) reads as a dark band.

    The map: u = α·log z + shift(t), α = 1 − i·ln s / 2π, reduced to the ring
    1 <= n < s by subtracting k·ln s, z' = e^u; shift(t) = (LEVELS·t + SHIFT0)·ln s
    closes the loop. Texture filtering: a mip pyramid of the premultiplied RGBA,
    level from the pixel's footprint |z'|·|α|/|z| (trilinear), plus SS = 2
    supersampling. Per-pixel on the GPU (torch), render_frames(parallel=False).
    The picture uses no randomness. Soundtrack: the one posted with the gallery
    version, `lab.2026.1215.soundtrack("swell", settings.audio_rng)`, so with
    --seed 0 (the default) it is the same WAV as outputs/20261215/20261215.wav.
    Its bells were timed to the gallery frame's corners, not to these phones.
    """
    settings = settings or ImageProcessingSettings(1)
    device = select_device()

    rgba, (cx, cy, hw, hh_px) = load_photo()
    ph, pw = rgba.shape[:2]
    hh = hh_px / hw
    scale = 0.995 * min(cx / hw, (pw - cx) / hw, cy / hh_px, (ph - cy) / hh_px)
    L = math.log(scale)
    twist = L / (2.0 * math.pi)
    logger.info(
        f"Photo {pw}x{ph}, screen at ({cx:.1f}, {cy:.1f}), {2 * hw:.0f}x{2 * hh_px:.0f}"
        f" px; scale {scale:.3f}, twist {twist:.4f}, {LEVELS} pictures a loop"
    )

    # Mip pyramid of the premultiplied photo, outer edge feathered to black.
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32) + 0.5
    n = np.maximum(np.abs(xx - cx) / hw, np.abs(yy - cy) / hh_px)
    fade = np.clip((scale - n) / (FEATHER * scale), 0.0, 1.0)
    fade = fade * fade * (3 - 2 * fade)
    rgba[..., :3] *= fade[..., None]
    level = torch.tensor(rgba, device=device).permute(2, 0, 1)[None]
    mips = [level]
    while min(level.shape[-2:]) > 1:
        level = F.avg_pool2d(level, 2, ceil_mode=True)
        mips.append(level)
    mean_rgb = mips[-1][0, :3, 0, 0] / mips[-1][0, 3, 0, 0].clamp(min=1e-6)

    def sample(X, Y, lod):
        """Premultiplied RGBA of the photo at z' = X + iY, trilinear in lod."""
        gx = 2.0 * (cx + X * hw) / pw - 1.0
        gy = 2.0 * (cy - Y * hw) / ph - 1.0
        grid = torch.stack([gx, gy], -1)
        lod = lod.clamp(0.0, len(mips) - 1.0)
        out = torch.zeros(X.shape + (4,), device=device)
        for i, mip in enumerate(mips):
            wgt = (1.0 - (lod - i).abs()).clamp(min=0.0)
            idx = torch.nonzero(wgt > 0, as_tuple=True)
            if idx[0].numel() == 0:
                continue
            g = grid[idx][None, None]
            s = F.grid_sample(mip, g, mode="bilinear", align_corners=False)
            out[idx] += s[0, :, 0].T * wgt[idx][:, None]
        return out

    # Screen grid, log z, and the parts of the map that don't depend on t.
    h, w = HEIGHT * SS, WIDTH * SS
    ys = (h / 2 - (torch.arange(h, device=device) + 0.5)) / (SS * UNIT)
    xs = ((torch.arange(w, device=device) + 0.5) - w / 2) / (SS * UNIT)
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    log_r = 0.5 * torch.log(x * x + y * y + 1e-12)
    theta = torch.atan2(y, x)
    u_re0 = log_r + twist * theta
    u_im = theta - twist * log_r
    cos_u, sin_u = torch.cos(u_im), torch.sin(u_im)
    box = torch.log(torch.maximum(cos_u.abs(), sin_u.abs() / hh))  # log n(z')/|z'|
    # Photo pixels per supersample per unit |z'|: |alpha| hw / (|z| SS UNIT).
    foot0 = math.hypot(1.0, twist) * hw / (torch.exp(log_r) * SS * UNIT)
    del ys, xs, y, x, theta

    vy = torch.linspace(-1, 1, HEIGHT, device=device)[:, None]
    vx = torch.linspace(-1, 1, WIDTH, device=device)[None, :]
    shade = 1.0 - 0.3 * (vx**2 * 0.6 + vy**2 * 0.4)
    band = 1.0 - 0.55 * (
        torch.exp(-(((vy + 0.86) / 0.12) ** 2))
        + torch.exp(-(((vy - 0.76) / 0.16) ** 2))
    )
    shade = (shade * band)[..., None]
    text_alpha = torch.tensor(_text_layer(), device=device)
    text = torch.tensor(
        [int(TEXT[i : i + 2], 16) / 255.0 for i in (1, 3, 5)], device=device
    )
    max_lod = len(mips) - 1.0

    def render(frame):
        t = frame / FRAME_COUNT  # loop: [0, 1)
        u_re = u_re0 + (LEVELS * t + SHIFT0) * L
        k = torch.floor((u_re + box) / L)
        radius = torch.exp(u_re - k * L)  # n(z') in [1, scale)
        X, Y = radius * cos_u, radius * sin_u
        lod = torch.log2((radius * foot0).clamp(min=1.0))
        outer = sample(X, Y, lod)  # the ring: photo between C and s * box
        inner = sample(X / scale, Y / scale, lod - math.log2(scale))
        a1 = outer[..., 3:].clamp(min=1e-4)
        img = inner[..., :3] + (1.0 - inner[..., 3:]) * outer[..., :3] / a1
        far = ((lod - (max_lod - 3)) / 3).clamp(0.0, 1.0)[..., None]
        img = img + (mean_rgb - img) * far
        img = F.avg_pool2d(img.permute(2, 0, 1)[None], SS)[0].permute(1, 2, 0)
        img = img * shade
        img = img + (text - img) * text_alpha
        return img.clamp(0, 1) * 255.0

    render_frames(settings, render, FRAME_COUNT, parallel=False, rgb=True)
    gallery = importlib.import_module("lab.2026.1215")
    track = gallery.soundtrack("swell", settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


if __name__ == "__main__":
    generate()
