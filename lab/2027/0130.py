"""
Can You Hear the Shape of a Drum?

Two drums with different shapes, each made of seven half-squares. They ring at exactly
the same frequencies, every tone all the way up, so no ear could tell them apart.

In 1966 Mark Kac asked whether the sound of a drum fixes its shape. In 1992 Gordon, Webb
and Wolpert answered no, with this pair. Each tone is a standing wave on the drumhead, a
solution of ∇²u = −λu that is zero on the rim, and the two drums share every λ. The
video plays the tones one by one: the patterns look nothing alike, the pitch is the same.

Listen: the sound is the drums themselves, tuned so the lowest tone is 220 Hz, each tone
struck as it lights up.

Made with Python, NumPy, SciPy & OpenCV. Sound synthesized in NumPy.
#isospectral #spectralgeometry #mathart #generativeart #randomplots
"""

import gc
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from loguru import logger
from matplotlib.path import Path

from common import audio
from common.image_processing import ImageProcessingSettings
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
HOOK = "Can you hear a drum's shape?"
HOOK_Y = 236
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 4.29  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)
WORKERS = 6  # modest: other renders share the machine

# --- The drums --------------------------------------------------------------------
# Gordon-Webb-Wolpert pair (vertices as in Cleve Moler's MATLAB demo), unit half-squares.
DRUM_A = np.array(
    [[0, 0], [0, 1], [2, 3], [2, 2], [3, 2], [2, 1], [1, 1], [1, 0]], float
)
DRUM_B = np.array(
    [[1, 0], [0, 1], [0, 2], [2, 2], [2, 3], [3, 2], [2, 1], [1, 1]], float
)
GRID = (
    85  # finite-difference points per unit (the grid follows the triangles' diagonals)
)
MODES = 10  # eigenmodes computed and played
# sqrt(lambda_k / lambda_1) for the true drums: Richardson extrapolation of the 5-point
# Laplacian on 64/128/256 points per unit (lambda_1 = 4 x 2.53791, cf. Driscoll 1997,
# 2.53794). The on-screen Hz are 220 x these, far from any rounding edge.
RATIOS = np.array(
    [1.0, 1.2001, 1.4280, 1.6050, 1.6901, 1.9049, 2.0434, 2.1325, 2.2048, 2.2680]
)
F1 = 220.0  # Hz, the lowest tone in the soundtrack and on screen
TOUR = 6  # tones shown one by one
VIS_F1 = 0.9  # Hz, how fast the lowest mode swings on screen (higher modes faster)

# --- Timeline (s) -----------------------------------------------------------------
PAYOFF = (2.95, 3.35)  # "No." fades in once the hook has gone
CREDIT = (3.6, 4.0)
TOUR_START, TOUR_STEP = 4.7, 1.3  # tone k lights at TOUR_START + (k - 1) TOUR_STEP
TOUR_END = TOUR_START + TOUR * TOUR_STEP  # 12.5: back to the full chord
END_TEXT = (TOUR_END + 0.15, TOUR_END + 0.55)
RING_OUT = (13.4, 15.0)  # the strike fades to a hum
FADE_OUT = 0.35

# --- Layout (px) ------------------------------------------------------------------
SCALE = 175.0  # px per unit; each drum is 525 px across
PAD = 0.2  # units of margin around each drum, so its rim and glow are never clipped
BOX = int(round((3 + 2 * PAD) * SCALE))
CX = 490  # centre column, clear of Instagram's buttons on the right
BOX_X = CX - BOX // 2
BOX_Y = {0: 337, 1: 960}  # top of each drum's box (the drum starts PAD lower)
TOP_TEXT_Y = 236  # payoff and ending lines (hook band)
MID_Y = 904  # band between the drums: the tone label and the spectrum
SPEC_Y0, SPEC_Y1 = 950, 986  # spectrum ticks
SPEC_X0, SPEC_X1 = 150, 830

# --- Look: dark glass -------------------------------------------------------------
BG_TOP, BG_BOTTOM = np.array([0.012, 0.010, 0.020]), np.array([0.004, 0.012, 0.018])
UP = np.array([0.30, 0.85, 1.00])  # RGB emission where the membrane is up: ice blue
DOWN = np.array([0.85, 0.30, 1.00])  # down: violet
RIM = np.array([0.70, 0.88, 1.00])
TEXT = (231, 240, 244)  # BGR of #f4f0e7
LABEL = (255, 236, 190)  # BGR, pale cyan
HEIGHT_PX = 22.0  # membrane height for the normals, px per unit amplitude
LIGHT = np.array([-0.45, -0.65, 0.62])  # from the top left, towards the viewer
EXPOSURE = 1.25


def eigenmodes(poly):
    """Lowest MODES Dirichlet eigenpairs of the 5-point Laplacian on the drum (grid)."""
    h = 1.0 / GRID
    xs = np.arange(-1, 3 * GRID + 2) * h
    gx, gy = np.meshgrid(xs, xs)
    pts = np.c_[gx.ravel(), gy.ravel()]
    path = Path(poly)
    inside = path.contains_points(pts, radius=-1e-9) & path.contains_points(
        pts, radius=1e-9
    )  # strictly inside, whatever the orientation: rim points are fixed at zero
    inside = inside.reshape(gx.shape)
    index = -np.ones(gx.shape, int)
    count = int(inside.sum())
    index[inside] = np.arange(count)
    rows, cols = np.nonzero(inside)
    r, c = [np.arange(count)], [np.arange(count)]
    v = [np.full(count, 4.0)]
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nb = index[rows + di, cols + dj]
        ok = nb >= 0
        r.append(index[rows, cols][ok])
        c.append(nb[ok])
        v.append(-np.ones(ok.sum()))
    lap = sp.csr_matrix(
        (np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (count, count)
    )
    lam, vec = sla.eigsh(lap / h**2, k=MODES, sigma=0, which="LM")
    order = np.argsort(lam)
    fields = np.zeros((MODES,) + gx.shape, np.float32)
    for k, j in enumerate(order):
        mode = vec[:, j]
        mode = mode / np.abs(mode).max()
        if mode[np.abs(mode).argmax()] < 0:
            mode = -mode
        fields[k][inside] = mode
    return lam[order], fields


def to_pixels(fields):
    """Grid fields (y up) -> (MODES, BOX, BOX) images on the screen box, bicubic."""
    p = (np.arange(BOX, dtype=np.float32) + 0.5) / SCALE - PAD
    map_x = np.broadcast_to(p[None, :] * GRID + 1, (BOX, BOX)).astype(np.float32)
    map_y = np.broadcast_to((3 - p[:, None]) * GRID + 1, (BOX, BOX)).astype(np.float32)
    return np.stack(
        [cv2.remap(f, map_x, map_y, cv2.INTER_CUBIC) for f in fields]
    ).astype(np.float32)


def polygon_mask(poly, factor=4):
    """Anti-aliased coverage of the drum on its screen box, and the rim's distance."""
    big = np.zeros((BOX * factor, BOX * factor), np.uint8)
    pts = np.c_[poly[:, 0] + PAD, 3 - poly[:, 1] + PAD] * SCALE * factor
    cv2.fillPoly(big, [np.round(pts).astype(np.int32)], 255)
    cover = cv2.resize(big, (BOX, BOX), interpolation=cv2.INTER_AREA) / 255.0
    edge = np.zeros((BOX, BOX), np.uint8)
    cv2.polylines(
        edge, [np.round(pts / factor).astype(np.int32)], True, 255, 1, cv2.LINE_AA
    )
    dist = cv2.distanceTransform(
        255 - (edge > 60).astype(np.uint8) * 255, cv2.DIST_L2, 5
    )
    return cover.astype(np.float32), dist.astype(np.float32)


def envelopes(s):
    """Amplitude of each mode at time s (seconds): the chord, the tour, the ring-out."""
    s = np.asarray(s, float)
    base = 0.95 / np.sqrt(np.arange(1, MODES + 1))  # the full chord
    k = np.arange(MODES)[:, None]
    # tour weight: 1 for the lit tone, the rest dimmed
    into = smoothstep(np.clip((s - TOUR_START + 0.45) / 0.45, 0, 1))
    out = smoothstep(np.clip((s - TOUR_END + 0.05) / 0.5, 0, 1))
    tour = into * (1 - out)
    lit = np.zeros((MODES,) + s.shape)
    for j in range(TOUR):
        a = TOUR_START + j * TOUR_STEP
        rise = smoothstep(np.clip((s - a + 0.25) / 0.35, 0, 1))
        fall = 1 - smoothstep(np.clip((s - a - TOUR_STEP + 0.25) / 0.35, 0, 1))
        if j == TOUR - 1:
            fall = 1 - out
        lit[j] = rise * fall
    solo = 0.06 * base[:, None] + 1.5 * lit
    amp = base[:, None] * (1 - tour) + solo * tour
    swell = 1 + 0.35 * smoothstep(np.clip((s - TOUR_END) / 0.6, 0, 1))
    ring = 1 - 0.7 * smoothstep(
        np.clip((s - RING_OUT[0]) / (RING_OUT[1] - RING_OUT[0]), 0, 1)
    )
    return amp * swell * ring * (k >= 0)


def text_with_halo(tex, size):
    mask = latex_mask(tex, size)
    halo = np.clip(cv2.GaussianBlur(np.pad(mask, 18), (0, 0), 9) * 2.4, 0, 1)
    return mask, halo


def blit_text(image, item, y, colour, alpha):
    if alpha <= 0:
        return
    mask, halo = item
    blit_mask(image, halo, CX, y - 18, (0, 0, 0), 0.7 * alpha, "centre")
    blit_mask(image, mask, CX, y, colour, alpha, "centre")


def ramp(s, window):
    return float(smoothstep(np.clip((s - window[0]) / (window[1] - window[0]), 0, 1)))


def generate(settings: ImageProcessingSettings = None):
    """
    Kac's question, answered by the Gordon-Webb-Wolpert isospectral pair (1992): two
    polygons of seven right isosceles half-squares each (same area 7/2, same perimeter
    6 + 3 sqrt 2), with identical Dirichlet spectra.

    Maths: both drums' lowest MODES eigenpairs of the 5-point Laplacian on a grid of
    GRID points per unit aligned with the triangles (on such grids the two discrete
    spectra agree to rounding, ~1e-13, as Moler's demo shows; the log prints both). Each
    mode is normalised to max |phi| = 1 and bicubically resampled to the screen
    box. The membrane is u(x, t) = sum_k A_k(t) cos(2 pi VIS_F1 RATIOS_k t + theta_k)
    phi_k(x), the same A_k, frequencies and phases on both drums (they "sound" alike).
    RATIOS are the true sqrt(lambda_k / lambda_1), from Richardson extrapolation of 64,
    128 and 256 points per unit; on screen and in the sound the tones are 220 x RATIOS Hz.
    A_k(t) (`envelopes`): the full chord, then a tour lighting modes 1..TOUR one at a
    time (TOUR_STEP s each, the rest dimmed), the full chord again swelling, then a ring-
    out to 30 % and a fade to black. Phases theta_k come from settings.rng, except the
    toured modes, phased to swing fully 0.25 s after each lights.

    Render: per frame and drum, u and its gradient are tensordots of the precomputed
    mode images and their gradients; normals from height HEIGHT_PX u give a Blinn
    specular, a Fresnel rim and a diffuse sheen over an emission that glows ice blue
    where the membrane is up and violet where it is down; the rim is a glowing outline
    from a distance transform. Bloom at quarter resolution, tone map 1 - exp(-x). Between
    the drums a spectrum of glowing ticks at 220 x RATIOS shows each tone's loudness.
    Text: LaTeX masks over a soft dark halo. render_frames on WORKERS threads, one-shot.

    Sound: `soundtrack`, the drums' own tones (220 x RATIOS Hz): a sine bed whose partial
    k follows A_k(t), plus struck "membrane" notes (decaying partials) at the payoff, at
    each lit tone and at the return of the chord. The posted video is `--seed 0`.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    theta = rng.uniform(0, 2 * np.pi, MODES)
    for j in range(TOUR):  # each toured mode is at full swing just after it lights
        peak = TOUR_START + j * TOUR_STEP + 0.25
        theta[j] = -2 * np.pi * VIS_F1 * RATIOS[j] * peak

    drums = []
    for which, poly in enumerate((DRUM_A, DRUM_B)):
        lam, fields = eigenmodes(poly)
        modes = to_pixels(fields)
        cover, dist = polygon_mask(poly)
        modes *= cover[None]
        gy, gx = np.gradient(modes, axis=(1, 2))
        drums.append(
            dict(
                lam=lam,
                modes=modes.reshape(MODES, -1),
                gx=gx.reshape(MODES, -1).astype(np.float32),
                gy=gy.reshape(MODES, -1).astype(np.float32),
                cover=cover,
                rim=np.exp(-dist / 1.3) + 0.35 * np.exp(-dist / 7.0),
                y=BOX_Y[which],
            )
        )
    lam_a, lam_b = drums[0]["lam"], drums[1]["lam"]
    logger.info(f"Drum A lambda: {np.array2string(lam_a, precision=4)}")
    logger.info(f"Drum B lambda: {np.array2string(lam_b, precision=4)}")
    logger.info(f"max |lambda_A - lambda_B| = {np.abs(lam_a - lam_b).max():.2e}")
    logger.info(
        f"grid ratios {np.array2string(np.sqrt(lam_a / lam_a[0]), precision=4)}"
    )

    # Static background: a dark gradient and vignette.
    yy = np.linspace(0, 1, HEIGHT)[:, None, None]
    bg = (BG_TOP * (1 - yy) + BG_BOTTOM * yy) * np.ones((1, WIDTH, 1))
    xx = np.linspace(-1, 1, WIDTH)[None, :, None]
    bg *= 1 - 0.35 * (xx**2)
    bg = bg[..., ::-1].astype(np.float32)  # BGR from here on
    up, down, rim_c = UP[::-1], DOWN[::-1], RIM[::-1]
    light = LIGHT / np.linalg.norm(LIGHT)
    half = light + np.array([0, 0, 1.0])
    half /= np.linalg.norm(half)

    spec_x = SPEC_X0 + (RATIOS - 1) / (RATIOS[-1] - 1) * (SPEC_X1 - SPEC_X0)

    # Text, typeset once.
    payoff = text_with_halo(r"$\mathrm{No.\ They\ sound\ exactly\ alike.}$", 58)
    credit = text_with_halo(r"$\mathrm{Gordon{,}\ Webb\ and\ Wolpert{,}\ 1992}$", 42)
    end1 = text_with_halo(r"$\mathrm{Different\ shapes.}$", 58)
    end2 = text_with_halo(
        r"$\mathrm{Same\ area{,}\ same\ perimeter{,}\ same\ tones.}$", 46
    )
    labels = [
        text_with_halo(
            rf"$\mathrm{{tone\ {k + 1}\ is\ {F1 * RATIOS[k]:.0f}\ Hz\ on\ both}}$",
            44,
        )
        for k in range(TOUR)
    ]
    chord_label = text_with_halo(
        r"$\mathrm{220{,}\ 264{,}\ 314{,}\ 353{,}\ 372{,}\ 419\ Hz\ \ldots}$", 44
    )

    def drum_light(d, c, glow):
        """Linear BGR light of one drum's box for mode coefficients c."""
        u = (c @ d["modes"]).reshape(BOX, BOX)
        nx = -HEIGHT_PX * (c @ d["gx"]).reshape(BOX, BOX)
        ny = -HEIGHT_PX * (c @ d["gy"]).reshape(BOX, BOX)
        inv = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
        nx, ny, nz = nx * inv, ny * inv, inv
        diffuse = np.clip(nx * light[0] + ny * light[1] + nz * light[2], 0, 1)
        spec = np.clip(nx * half[0] + ny * half[1] + nz * half[2], 0, 1) ** 90
        fresnel = (1 - nz) ** 1.5
        cover = d["cover"]
        pos, neg = np.clip(u, 0, None) ** 1.1, np.clip(-u, 0, None) ** 1.1
        out = (
            (0.9 * pos)[..., None] * up
            + (0.9 * neg)[..., None] * down
            + (0.05 * diffuse)[..., None] * np.array([1.0, 0.75, 0.55])
            + (2.2 * spec + 3.0 * fresnel)[..., None] * np.array([1.0, 0.95, 0.9])
            + np.array([0.035, 0.022, 0.014])  # the glass itself, faintly tinted
        ) * cover[..., None]
        out += (glow * d["rim"])[..., None] * rim_c
        return out.astype(np.float32)

    def render(frame):
        s = frame / (FRAME_COUNT - 1) * DURATION
        amp = envelopes(np.array([s]))[:, 0]
        c = (amp * np.cos(2 * np.pi * VIS_F1 * RATIOS * s + theta)).astype(np.float32)
        img = bg.copy()
        energy = float(np.sqrt((amp**2).sum()))
        glow = 0.55 + 0.25 * energy
        for d in drums:
            y = d["y"]
            img[y : y + BOX, BOX_X : BOX_X + BOX] += drum_light(d, c, glow)
        # spectrum: one glowing tick per tone, its height and light from A_k
        for k in range(MODES):
            a = float(amp[k])
            x = int(round(spec_x[k]))
            top = int(round(SPEC_Y1 - (SPEC_Y1 - SPEC_Y0) * min(1.0, 0.4 + 0.6 * a)))
            colour = tuple(float(v) for v in (0.35 + 1.2 * a) * rim_c)
            cv2.line(img, (x, top), (x, SPEC_Y1), colour, 4, cv2.LINE_AA)
        cv2.line(
            img,
            (SPEC_X0 - 30, SPEC_Y1 + 4),
            (SPEC_X1 + 30, SPEC_Y1 + 4),
            tuple(float(v) for v in 0.12 * rim_c),
            1,
            cv2.LINE_AA,
        )
        small = cv2.resize(img, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA)
        bloom = cv2.GaussianBlur(small, (0, 0), 5) + 0.6 * cv2.GaussianBlur(
            small, (0, 0), 18
        )
        img += 0.55 * cv2.resize(bloom, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        img = 255.0 * (1 - np.exp(-EXPOSURE * img))

        # Text: the payoff over the old hook band, labels between the drums.
        end = ramp(s, END_TEXT)
        gone = 1 - ramp(s, (TOUR_END - 0.45, TOUR_END - 0.1))
        blit_text(img, payoff, TOP_TEXT_Y, TEXT, ramp(s, PAYOFF) * gone)
        blit_text(img, credit, TOP_TEXT_Y + 82, LABEL, ramp(s, CREDIT) * gone)
        blit_text(img, end1, TOP_TEXT_Y, TEXT, end)
        blit_text(
            img,
            end2,
            TOP_TEXT_Y + 82,
            LABEL,
            ramp(s, (END_TEXT[0] + 0.3, END_TEXT[1] + 0.3)),
        )
        chord_alpha = (1 - ramp(s, (TOUR_START - 0.75, TOUR_START - 0.45))) + ramp(
            s, (TOUR_END + 0.05, TOUR_END + 0.4)
        )
        blit_text(img, chord_label, MID_Y, LABEL, min(chord_alpha, 1.0))
        for j in range(TOUR):
            a = TOUR_START + j * TOUR_STEP
            alpha = ramp(s, (a - 0.35, a - 0.15)) * (
                1 - ramp(s, (a + TOUR_STEP - 0.6, a + TOUR_STEP - 0.4))
            )
            blit_text(img, labels[j], MID_Y, LABEL, alpha)

        fade = 1 - ramp(s, (DURATION - FADE_OUT, DURATION))
        return img * fade

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        workers=WORKERS,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    track = soundtrack(settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def membrane(freqs, gains, velocity, length=4.5, sr=audio.SAMPLE_RATE):
    """A struck membrane: decaying sine partials (higher ones die faster), soft mallet."""
    t = np.arange(int(length * sr)) / sr
    out = np.zeros_like(t)
    for f, g in zip(freqs, gains):
        decay = 1.1 * (F1 / f) ** 1.2  # s
        out += g * np.sin(2 * np.pi * f * t) * np.exp(-t / decay)
    attack = np.clip(t / 0.012, 0, 1)
    return velocity * out * attack


def soundtrack(rng):
    """
    The drums' own tones, 220 x RATIOS Hz (the same RATIOS the picture swings at).
    Bed: each partial k is a sine (with a slightly detuned twin for slow beating, panned
    apart) whose loudness follows the picture's envelope A_k(t), so the chord, the tour
    and the ring-out are heard as they are seen. Accents: a struck membrane (all
    partials, higher ones decaying faster) at the payoff, a soft strike of the lit tone
    at each step of the tour, and a full strike when the chord returns, ringing out.
    rng only humanises the strikes and seeds the reverb. One-shot: circular=False,
    master(loop=False).
    """
    sr = audio.SAMPLE_RATE
    n = int(round(DURATION * sr))
    t = np.arange(n) / sr
    freqs = F1 * RATIOS
    env = envelopes(t[:: sr // 200])  # 200 Hz control rate
    track = audio.silence(DURATION)
    fade = 1 - smoothstep(np.clip((t - (DURATION - 0.6)) / 0.6, 0, 1))
    attack = smoothstep(np.clip(t / 0.25, 0, 1))
    for k, f in enumerate(freqs):
        a = np.interp(t, t[:: sr // 200], env[k]) * attack * fade
        gain = 0.07 / (1 + 0.25 * k)
        for side, cents in ((-0.45, -3.0), (0.45, 3.0)):
            ff = f * 2 ** (cents / 1200)
            tone = gain * a * np.sin(2 * np.pi * ff * t + rng.uniform(0, 2 * np.pi))
            track += audio.pan(tone, side)
    gains = 1.0 / (1 + np.arange(MODES)) ** 0.8

    def strike(when, fs, gs, velocity, position):
        when += float(rng.normal(0, 0.006))
        note = membrane(fs, gs, velocity * float(rng.uniform(0.94, 1.0)))
        audio.add(track, audio.pan(note, position), max(when, 0.0), circular=False)

    strike(0.0, freqs, gains, 0.10, 0.0)
    strike(PAYOFF[0], freqs, gains, 0.16, 0.0)
    for j in range(TOUR):
        when = TOUR_START + j * TOUR_STEP - 0.2
        strike(when, freqs[j : j + 1], [1.0], 0.22, -0.25 + 0.1 * j)
        strike(when + 0.02, freqs[j : j + 1] * 2.0, [0.12], 0.22, 0.3)  # a little air
    strike(TOUR_END, freqs, gains, 0.2, 0.0)

    track = audio.lowpass(track, 4200.0, circular=False)
    track = audio.reverb(track, rng, rt60=4.5, wet=0.4, tone=3000.0, circular=False)
    logger.info(f"Soundtrack: drum tones {np.array2string(freqs, precision=1)} Hz")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
