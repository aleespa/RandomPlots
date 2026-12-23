"""
Why No Two Fingerprints Match

Your fingerprints were drawn before you were born, by waves. About ten weeks
into development, ridges start at three spots on each fingertip (the centre of
the pad, the tip and the crease) and spread outward like ripples on a pond.
Where the ripples meet, they settle into the pattern you carry for life.

The rule behind them is a Turing pattern, here in its simplest form, the
Swift–Hohenberg equation ∂u/∂t = εu − (1 + ∇²)²u − u³: it can only make
stripes of one width. The same equation gives a whorl, a loop or an arch,
depending only on when and where the waves start. That is roughly what your genes
decide. Where each ridge ends or forks is left to chance, which is why even
identical twins have different fingerprints.

Listen: a slow breathy flute line over a deep pad, its filter opening as the
ridges fill each fingertip.

Made with Python, NumPy, PyTorch & OpenCV. Sound synthesized in NumPy.
#fingerprints #turingpattern #mathart #generativeart #randomplots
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

DURATION = 15.0  # seconds, one-shot
COVER_SECONDS = 4.29  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

HOOK = "This is how your fingerprints formed"
HOOK_Y = 250
HOOK_COLOUR = "#e6fff5"

# --- The simulation (units: x in sim units, one cell = DX; time in sim units) --------
SIM_H, SIM_W = 400, 780  # cells; three fingertips side by side
FINGER_W = SIM_W // 3
PERIOD = 10.0  # cells per ridge (the Swift-Hohenberg wavelength 2 pi)
DX = 2 * np.pi / PERIOD
OVAL_A, OVAL_B = 112.0, 175.0  # half-width, half-height of a fingertip, cells
OVAL_POWER = 2.3  # superellipse exponent
OVAL_CY = 210.0  # row of the oval's centre
CREASE = 0.62  # the crease cuts the oval at OVAL_CY + CREASE * OVAL_B
EPS_ON, EPS_OFF, EPS_OUT = 0.35, -0.6, -1.0  # behind the front, ahead of it, outside
WAVE_SPEED = 0.6  # sim units of distance per sim time unit
FRONT = 3.0  # width of the activation front, sim units
DT = 0.5
NOISE = 1e-4  # initial noise amplitude
SEED_AMP = 0.08  # amplitude of the seeded first ridge at the pad centre
WARP = 4.0  # sim units of random waviness of the fronts
SIDE_DELAY = 110.0  # the outer fingers start this much later (sim time)

# --- Time map: video seconds -> sim time ---------------------------------------------
SIM_T0 = 40.0  # sim time at frame 0 (the first rings are already out)
SIM_RATE = 26.0  # sim time per video second
SIM_EASE = (9.0, 1.6)  # from 9 s the sim slows to a stop over 1.6 s (pattern frozen)

# --- Camera --------------------------------------------------------------------------
FOCAL = 1800.0  # px
# keyframes: (time s, px per cell, tilt deg, yaw deg, target col, target row)
SHOT = (
    (0.0, 3.55, 34.0, -9.0, 390.0, 205.0),
    (4.6, 3.15, 24.0, -3.0, 390.0, 200.0),
    (9.2, 1.36, 13.0, 0.0, 390.0, 262.0),  # prints centred lower: no empty bottom
)

# --- Timeline (s) --------------------------------------------------------------------
WAVES_TEXT = (3.0, 3.4, 5.0, 5.4)  # in, in, out, out: "ridges spread as waves"
EQUATION_IN = (5.4, 6.0)
SUBTITLE_IN = (7.4, 8.0)
LABELS_IN = (8.9, 9.6)
PULSES = (9.8, 12.4)  # glow pulses retrace the waves; the first lights the minutiae
PULSE_SPEED = 55.0  # sim units of distance per video second
CHANCE_IN = (10.4, 11.0)
CHANCE_Y = 1250  # px, top line of the closing text, under the finger labels
FADE = 0.4  # s: fade to black at the end

# --- Look: deep-sea bioluminescence ---------------------------------------------------
BG_CENTRE, BG_EDGE = "#021214", "#000203"
RIDGE = "#19e3b5"  # settled ridges, green-cyan
RIDGE_EDGE = "#22c8ff"  # towards the rim, cyan
FRESH = "#b8ff3c"  # newly formed ridges, lime
FRONT_COLOUR = "#c8ff5a"
VALLEY = "#021a16"
RIM = "#38e8ff"
SPECULAR = "#e8fff4"
SPARK = "#d8ff6a"
TEXT = "#e6fff5"
FRESH_TAU = 30.0  # sim time for a new ridge to cool from lime to green-cyan
RELIEF = 1.6  # ridge height, cells
DOME = 38.0  # height of the fingertip's glass dome, cells
EXPOSURE = 1.25
MOTES = 260  # drifting particles ("marine snow")
GPU_WORKERS = 1

# --- Sound ---------------------------------------------------------------------------
ROOTS = (50, 52, 53)  # D3, E3, F3
RIDGE_LAG = 8.0  # sim time for a ridge to grow once the front has passed


def _rgb(colour: str) -> np.ndarray:
    return np.array([int(colour[i : i + 2], 16) / 255.0 for i in (1, 3, 5)], np.float32)


def sim_time(s):
    """Sim time at video time s: linear, then an ease-out to a stop (frozen pattern)."""
    s = np.asarray(s, float)
    start, length = SIM_EASE
    x = np.clip((s - start) / length, 0, 1)
    eased = np.where(s < start, s, start + 0.5 * length * (1 - (1 - x) ** 2))
    return SIM_T0 + SIM_RATE * eased


def sim_steps(s) -> int:
    """Steps taken by video time s (a fixed DT, so any FPS sees the same states)."""
    return int(round(float(sim_time(s)) / DT))


def finger_configs(rng):
    """
    The three fingertips: initiation sites as polylines in oval units (x / A, y / B
    from the oval centre) with start times, plus the tip and crease start times.
    Left: a loop (a seeded ridge from the core to the right edge, so the rings are
    hairpins opening down-right). Centre: a whorl (a seeded one-armed spiral).
    Right: an arch (no pad site; the crease lines bulge up in the middle).
    """
    turns = 2.2
    theta = np.linspace(0.0, turns * 2 * np.pi, 60)
    r = PERIOD * theta / (2 * np.pi)  # Archimedean, one ridge per turn
    spin = float(rng.uniform(0, 2 * np.pi))
    hand = float(rng.choice([-1.0, 1.0]))
    spiral = [
        (
            r_ * np.cos(hand * t + spin) / OVAL_A,
            -0.05 + r_ * np.sin(hand * t + spin) / OVAL_B,
        )
        for r_, t in zip(r, theta)
    ]
    loop_end = float(rng.uniform(0.25, 0.42))
    return [
        dict(
            pad=[(-0.1, -0.1), (1.05, loop_end)],
            pad_t=SIDE_DELAY,
            tip=SIDE_DELAY,
            crease=SIDE_DELAY,
            hump=0.0,
            name="loop",
        ),
        dict(pad=spiral, pad_t=0.0, tip=0.0, crease=0.0, hump=0.0, name="whorl"),
        dict(
            pad=None,
            pad_t=0.0,
            tip=SIDE_DELAY,
            crease=SIDE_DELAY,
            hump=float(rng.uniform(0.22, 0.32)),
            name="arch",
        ),
    ]


def smooth_noise(rng, rows, cols, amplitude, waves=14):
    """A smooth random field: a sum of plane waves of wavelength 80-220 cells."""
    field = np.zeros_like(rows)
    for _ in range(waves):
        angle = rng.uniform(0, 2 * np.pi)
        k = 2 * np.pi / rng.uniform(80, 220)
        phase = rng.uniform(0, 2 * np.pi)
        field += np.sin(k * (np.cos(angle) * cols + np.sin(angle) * rows) + phase)
    return amplitude * field / np.sqrt(waves / 2)


def build_fields(configs, rng):
    """
    Static maps on the sim grid: the inside distance of the fingertips (cells), the
    arrival phase Phi = min over sites (v t0 + d) (sim units, so the front reaches a
    point at time Phi / v), the seeded first ridges, the initiation-site beacons, the
    glass dome height, and per-cell finger index.
    """
    rows, cols = np.mgrid[0:SIM_H, 0:SIM_W].astype(np.float64)
    inside = np.full((SIM_H, SIM_W), -1e3)
    phi = np.full((SIM_H, SIM_W), 1e9)
    local = np.full((SIM_H, SIM_W), 1e9)  # phi measured from each finger's first site
    seed = np.zeros((SIM_H, SIM_W))
    dome = np.zeros((SIM_H, SIM_W))
    beacons = []  # (distance map in cells, start sim time)
    warp = smooth_noise(rng, rows, cols, WARP)
    for f, cfg in enumerate(configs):
        cx = FINGER_W * (f + 0.5)
        x = (cols - cx) / OVAL_A
        y = (rows - OVAL_CY) / OVAL_B
        radius = (np.abs(x) ** OVAL_POWER + np.abs(y) ** OVAL_POWER) ** (1 / OVAL_POWER)
        crease_row = OVAL_CY + CREASE * OVAL_B
        d_in = np.minimum((1 - radius) * OVAL_B, crease_row - rows)
        mine = np.abs(cols - cx) < FINGER_W / 2
        inside = np.where(mine, d_in, inside)
        dome = np.where(mine, DOME * (1 - (1 - np.clip(d_in / 80, 0, 1)) ** 2), dome)

        sites = []
        if cfg["pad"] is not None:
            pts = [(cx + px * OVAL_A, OVAL_CY + py * OVAL_B) for px, py in cfg["pad"]]
            d = np.full_like(rows, 1e9)
            for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
                sx, sy = x1 - x0, y1 - y0
                q = np.clip(
                    ((cols - x0) * sx + (rows - y0) * sy) / (sx * sx + sy * sy), 0, 1
                )
                d = np.minimum(d, np.hypot(cols - x0 - q * sx, rows - y0 - q * sy))
            sites.append((d, cfg["pad_t"]))
            seed += SEED_AMP * np.exp(-((d / 1.6) ** 2)) * mine
        apex = np.hypot(cols - cx, rows - (OVAL_CY - OVAL_B + 12))
        sites.append((apex, cfg["tip"]))
        hump = cfg["hump"] * OVAL_B * np.exp(-(((cols - cx) / (0.5 * OVAL_A)) ** 2))
        crease = np.clip((crease_row - 4) - rows - hump, 0, None)
        sites.append((crease, cfg["crease"]))
        band = np.exp(-((((crease_row - 4) - rows) / 3.0) ** 2))
        seed += 0.05 * band * np.exp(-(((cols - cx) / (0.55 * OVAL_A)) ** 4)) * mine
        first = min(t0 for _, t0 in sites)
        for d, t0 in sites:
            phi = np.where(mine, np.minimum(phi, WAVE_SPEED * t0 + d * DX + warp), phi)
            beacons.append((np.where(mine, d, 1e3), t0))
        local = np.where(mine, phi - WAVE_SPEED * first, local)
    # Smooth the dome across the medial axis (a crease in the inside distance).
    dome = cv2.GaussianBlur(dome, (0, 0), 10.0) * np.clip(inside / 3.0, 0, 1)
    return dict(
        local=local,
        rows=rows,
        cols=cols,
        inside=inside,
        phi=phi,
        seed=seed,
        dome=dome,
        beacons=beacons,
    )


class Simulation:
    """Swift-Hohenberg, semi-implicit pseudo-spectral: (1 + dt L) u' = u + dt N(u)."""

    def __init__(self, fields, device, generator_seed):
        self.device = device
        gen = torch.Generator(device).manual_seed(generator_seed)
        self.u0 = NOISE * torch.randn(SIM_H, SIM_W, device=device, generator=gen)
        self.u0 += torch.tensor(fields["seed"], device=device, dtype=torch.float32)
        self.phi = torch.tensor(fields["phi"], device=device, dtype=torch.float32)
        inside = torch.tensor(fields["inside"], device=device, dtype=torch.float32)
        self.mask = torch.clamp(inside / 4.0, 0, 1)
        ky = torch.fft.fftfreq(SIM_H, d=DX, device=device) * 2 * np.pi
        kx = torch.fft.rfftfreq(SIM_W, d=DX, device=device) * 2 * np.pi
        k2 = ky[:, None] ** 2 + kx[None, :] ** 2
        self.denominator = 1 + DT * (1 - k2) ** 2
        self.reset()

    def reset(self):
        self.u = self.u0.clone()
        self.steps = 0

    def epsilon(self, t):
        act = torch.clamp((WAVE_SPEED * t - self.phi) / FRONT, 0, 1)
        local = EPS_ON * act + EPS_OFF * (1 - act)
        return self.mask * local + (1 - self.mask) * EPS_OUT

    def advance(self, steps: int):
        while self.steps < steps:
            eps = self.epsilon(self.steps * DT)
            nonlinear = eps * self.u - self.u**3
            spectrum = torch.fft.rfft2(self.u) + DT * torch.fft.rfft2(nonlinear)
            self.u = torch.fft.irfft2(spectrum / self.denominator, s=(SIM_H, SIM_W))
            self.steps += 1
        return self.u


def thin(image: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning of a binary image to one-pixel-wide ridges."""
    img = image.astype(np.uint8).copy()
    while True:
        changed = False
        for step in (0, 1):
            p = np.pad(img, 1)
            p2, p3, p4, p5 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:]
            p6, p7, p8, p9 = p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]
            ring = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            count = sum(q.astype(int) for q in ring[:-1])
            flips = sum(
                ((a == 0) & (b == 1)).astype(int) for a, b in zip(ring, ring[1:])
            )
            if step == 0:
                side = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                side = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            remove = (img == 1) & (count >= 2) & (count <= 6) & (flips == 1) & side
            if remove.any():
                img[remove] = 0
                changed = True
        if not changed:
            return img


def minutiae(u: np.ndarray, inside: np.ndarray, phi: np.ndarray):
    """
    Ridge endings and bifurcations of the final pattern (what fingerprint matching
    compares): skeletonise u > 0, then crossing number 1 (ending) or 3 (fork), away
    from the fingertip's edge, merged when closer than half a ridge. Sorted by the
    time the front reached them. Returns (rows, cols, kinds) with kind 1 or 3.
    """
    skeleton = thin(u > 0)
    p = np.pad(skeleton, 1).astype(int)
    ring = [
        p[:-2, 1:-1],
        p[:-2, 2:],
        p[1:-1, 2:],
        p[2:, 2:],
        p[2:, 1:-1],
        p[2:, :-2],
        p[1:-1, :-2],
        p[:-2, :-2],
    ]
    crossing = sum(np.abs(ring[i] - ring[(i + 1) % 8]) for i in range(8)) // 2
    found = []
    for kind in (1, 3):
        rr, cc = np.nonzero((skeleton == 1) & (crossing == kind) & (inside > 12))
        found += [(r, c, kind) for r, c in zip(rr, cc)]
    found.sort(key=lambda m: phi[m[0], m[1]])
    kept = []
    for r, c, kind in found:
        if all(np.hypot(r - r2, c - c2) > PERIOD * 0.6 for r2, c2, _ in kept):
            kept.append((r, c, kind))
    if not kept:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    kept = np.array(kept, float)
    return kept[:, 0], kept[:, 1], kept[:, 2]


def camera(s):
    """Camera at video time s: (rotation columns right/up/back, origin, focal)."""
    keys = SHOT
    if s <= keys[0][0]:
        values = np.array(keys[0][1:])
    else:
        values = np.array(keys[-1][1:])
        for (t0, *a), (t1, *b) in zip(keys[:-1], keys[1:]):
            if t0 <= s <= t1:
                u = float(smoothstep((s - t0) / (t1 - t0)))
                a, b = np.array(a), np.array(b)
                values = a + (b - a) * u
                values[0] = np.exp(np.log(a[0]) + (np.log(b[0]) - np.log(a[0])) * u)
                break
    scale, tilt, yaw, col, row = values
    tilt, yaw = np.radians(tilt), np.radians(yaw)
    back = np.array(
        [np.sin(yaw) * np.sin(tilt), -np.cos(yaw) * np.sin(tilt), np.cos(tilt)]
    )
    up = np.array([0.0, 1.0, 0.0]) - back[1] * back
    up /= np.linalg.norm(up)
    right = np.cross(up, back)
    target = np.array([col - SIM_W / 2, SIM_H / 2 - row, 0.0])
    distance = FOCAL / scale
    return np.stack([right, up, back], 1), target + distance * back


def project(s, cols, rows):
    """Screen (x, y) of plane points (col, row) at video time s."""
    rotation, origin = camera(s)
    world = np.stack([cols - SIM_W / 2, SIM_H / 2 - rows, np.zeros_like(cols)], -1)
    cam = (world - origin) @ rotation
    depth = -cam[..., 2]
    return (
        WIDTH / 2 + FOCAL * cam[..., 0] / depth,
        HEIGHT / 2 - FOCAL * cam[..., 1] / depth,
    )


def generate(settings: ImageProcessingSettings = None):
    """
    Fingerprint ridges as a Swift-Hohenberg pattern spreading from initiation sites,
    rendered as glowing glass, one-shot.

    The model: du/dt = eps(x, t) u - (1 + lap)^2 u - u^3 on a 400 x 780 grid (10 cells
    per ridge, dx = 2 pi / 10), three fingertips (superellipse ovals cut by a crease)
    side by side. eps = EPS_ON behind an activation front, EPS_OFF ahead of it and
    EPS_OUT outside the fingertips; the front reaches a point at Phi / v with
    Phi = min over sites (v t0 + distance), v = WAVE_SPEED, plus a small smooth random
    warp. The sites follow Glover et al. (Cell, 2023): the pad centre, the apex and the
    crease. Because a slowly advancing front lays stripes parallel to itself, each site
    emits ripples and their collisions make triradii (deltas). Centre: the pad site is
    a seeded one-armed spiral, all sites at t = 0: a whorl. Left: a seeded ridge from
    the core to the edge, so the rings are hairpins opening down-right: a loop. Right:
    no pad site, the crease front bulging up: an arch. The outer two start SIDE_DELAY
    later. Semi-implicit pseudo-spectral stepping (torch FFT), DT = 0.5; the number of
    steps taken by video time s is round(sim_time(s) / DT), so previews at any FPS see
    the same states. sim_time is linear (SIM_RATE per second from SIM_T0) and eases to
    a stop at ~10.6 s, freezing the final prints. settings.rng draws the spiral's angle
    and hand, the loop's slant, the arch's hump, the warp, the noise seed and the motes.

    Minutiae (ridge endings and forks) are found on the final state of a first, silent
    run of the same simulation: Zhang-Suen skeleton, crossing numbers 1 and 3, away
    from the edge; they light up as lime sparks when the first of two glow pulses
    (PULSES), retracing the waves from each finger's sites, reaches them.

    Render, per frame on the GPU (render_frames in order, sim state carried): the
    field's ridge height h = (1 + tanh 1.8u) / 2 plus a glass dome, their gradients,
    the freshness exp(-(t - Phi/v) / FRESH_TAU), the activation front, site beacons
    and spark rings are stacked on the sim grid and sampled through a pinhole camera
    (ray-plane intersection, bicubic grid_sample) whose zoom, tilt, yaw and target
    ease through SHOT. Shading: ridge emission coloured lime -> green-cyan by
    freshness (cyan towards the rim), Blinn specular from a slowly circling light,
    a Fresnel rim on the dome, two-scale bloom, drifting motes, tone-mapped with
    1 - exp(-EXPOSURE x). Text is LaTeX (latex_mask), composited in screen space.

    Sound: `soundtrack`, a breathy flute line over a pad (see there). The posted
    soundtrack is `--seed 0` with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    device = select_device()

    configs = finger_configs(rng)
    fields = build_fields(configs, rng)
    sim = Simulation(fields, device, int(rng.integers(2**31 - 1)))
    final_steps = sim_steps(DURATION)
    final = sim.advance(final_steps).cpu().numpy()
    m_rows, m_cols, m_kinds = minutiae(final, fields["inside"], fields["phi"])
    sim.reset()
    logger.info(
        f"{final_steps} sim steps, {len(m_rows)} minutiae "
        f"({int((m_kinds == 1).sum())} endings, {int((m_kinds == 3).sum())} forks)"
    )
    # Each minutia sparks when the first glow pulse reaches it.
    m_local = fields["local"][m_rows.astype(int), m_cols.astype(int)]
    spark_t = PULSES[0] + m_local / PULSE_SPEED

    def gpu(a):
        return torch.as_tensor(
            np.ascontiguousarray(a), dtype=torch.float32, device=device
        )

    # --- Static maps on the sim grid --------------------------------------------------
    inside = gpu(fields["inside"])
    mask = torch.clamp(inside / 2.5, 0, 1)
    phi = gpu(fields["phi"])
    local_phi = gpu(fields["local"])
    arrival = phi / WAVE_SPEED
    dome = gpu(fields["dome"])
    rim_line = torch.exp(-(((inside - 0.5) / 1.4) ** 2))
    # radial position inside each finger (0 centre .. 1 rim) for the colour shift
    edge_mix = torch.clamp(1 - inside / 60.0, 0, 1)
    beacon_maps = [
        (torch.exp(-((gpu(d) / 1.6) ** 2)), t0) for d, t0 in fields["beacons"]
    ]
    sim_rows = torch.arange(SIM_H, device=device, dtype=torch.float32)[:, None]
    sim_cols = torch.arange(SIM_W, device=device, dtype=torch.float32)[None, :]

    # --- Screen-space constants -------------------------------------------------------
    xs = (
        torch.arange(WIDTH, device=device, dtype=torch.float32) + 0.5 - WIDTH / 2
    ) / FOCAL
    ys = (
        -(torch.arange(HEIGHT, device=device, dtype=torch.float32) + 0.5 - HEIGHT / 2)
        / FOCAL
    )
    xs, ys = xs[None, :], ys[:, None]
    gy, gx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    r2 = ((gx - WIDTH / 2) / WIDTH) ** 2 + ((gy - HEIGHT * 0.42) / HEIGHT) ** 2
    glow = np.exp(-r2 / 0.08)[..., None]
    background = gpu(_rgb(BG_EDGE) + (_rgb(BG_CENTRE) - _rgb(BG_EDGE)) * glow)
    colours = {
        name: gpu(_rgb(c))
        for name, c in dict(
            ridge=RIDGE,
            edge=RIDGE_EDGE,
            fresh=FRESH,
            front=FRONT_COLOUR,
            valley=VALLEY,
            rim=RIM,
            spec=SPECULAR,
            spark=SPARK,
            text=TEXT,
        ).items()
    }

    # Motes: closed-form drift, parallax by depth, all drawn up front from rng.
    mote_x0 = rng.uniform(0, WIDTH, MOTES)
    mote_y0 = rng.uniform(0, HEIGHT, MOTES)
    mote_depth = rng.uniform(0.2, 1.0, MOTES)
    mote_phase = rng.uniform(0, 2 * np.pi, (MOTES, 2))
    mote_freq = rng.uniform(0.08, 0.25, MOTES)
    mote_size = 0.6 + 2.2 * mote_depth**2

    # --- Text, typeset once -----------------------------------------------------------
    def text_item(tex, size, y, x=WIDTH // 2):
        mask_np = latex_mask(tex, size)
        h, w = mask_np.shape
        return dict(mask=gpu(mask_np)[..., None], y=int(y), x=int(x - w // 2), h=h, w=w)

    waves = [
        text_item(r"$\mathrm{Ridges\ start\ at\ three\ spots}$", 50, 250),
        text_item(r"$\mathrm{and\ spread\ out\ as\ waves}$", 50, 322),
    ]
    equation = text_item(
        r"$\frac{\partial u}{\partial t} = \varepsilon\, u - (1+\nabla^2)^2 u - u^3$",
        60,
        270,
    )
    subtitle = text_item(
        r"$\mathrm{one\ equation{,}\ three\ different\ start\ times}$", 40, 382
    )
    chance = [
        text_item(
            r"$\mathrm{Where\ ridges\ end\ or\ fork\ is\ pure\ chance{:}}$", 50, CHANCE_Y
        ),
        text_item(
            r"$\mathrm{even\ identical\ twins\ have\ different\ prints}$", 50, CHANCE_Y + 68
        ),
    ]
    # Finger labels under each print, placed for the final camera.
    labels = []
    for f, cfg in enumerate(configs):
        cx = FINGER_W * (f + 0.5)
        lx, ly = project(
            SHOT[-1][0], np.array(cx), np.array(OVAL_CY + CREASE * OVAL_B + 22)
        )
        labels.append(
            text_item(rf"$\mathrm{{{cfg['name']}}}$", 46, float(ly), float(lx))
        )

    def put(canvas, emit, item, alpha, colour, glow_gain=0.35):
        if alpha <= 0:
            return
        y0, x0, h, w = item["y"], item["x"], item["h"], item["w"]
        a = alpha * item["mask"]
        region = canvas[y0 : y0 + h, x0 : x0 + w]
        region.mul_(1 - a).add_(a * colour)
        emit[y0 : y0 + h, x0 : x0 + w] += glow_gain * a * colour

    def eased(s, start, end):
        return float(smoothstep((s - start) / (end - start)))

    def grid_maps(s):
        """The per-frame stack of fields on the sim grid (channels first)."""
        u = sim.advance(sim_steps(s))
        t = float(sim_time(s))
        h = 0.5 + 0.5 * torch.tanh(1.8 * u)
        height = RELIEF * h * mask + dome
        hx = 0.5 * (torch.roll(height, -1, 1) - torch.roll(height, 1, 1))
        hy = 0.5 * (torch.roll(height, -1, 0) - torch.roll(height, 1, 0))
        age = t - arrival
        fresh = torch.exp(-torch.clamp(age, min=0) / FRESH_TAU) * (age > -4).float()
        front = torch.exp(-(((WAVE_SPEED * age - 1.0) / 2.2) ** 2))
        pulse = torch.zeros_like(u)
        for start, gain in zip(PULSES, (1.0, 0.6)):
            if s > start - 0.2:
                reach = PULSE_SPEED * (s - start)
                pulse += gain * torch.exp(-(((local_phi - reach) / 5.0) ** 2))
        beacon = torch.zeros_like(u)
        for bmap, t0 in beacon_maps:
            a = t - t0
            if -2 < a < 60:
                beacon += bmap * float(
                    np.clip((a + 2) / 4, 0, 1) * np.exp(-max(a, 0) / 12)
                )
        spark = torch.zeros_like(u)
        for r, c, ts in zip(m_rows, m_cols, spark_t):
            a = s - ts
            if a < 0:
                continue
            radius = 3.0 + 6.0 * (1 - np.exp(-a / 0.25))
            strength = 0.45 + 1.6 * np.exp(-a / 0.4)
            r0, r1 = int(max(r - 15, 0)), int(min(r + 16, SIM_H))
            c0, c1 = int(max(c - 15, 0)), int(min(c + 16, SIM_W))
            d = torch.sqrt((sim_rows[r0:r1] - r) ** 2 + (sim_cols[:, c0:c1] - c) ** 2)
            ring = torch.exp(-(((d - radius) / 1.4) ** 2)) + 0.8 * torch.exp(
                -((d / 1.3) ** 2)
            )
            spark[r0:r1, c0:c1] += strength * ring
        return torch.stack(
            [
                h * mask,
                hx,
                hy,
                fresh * mask,
                front * mask,
                beacon * mask,
                spark,
                pulse * mask,
                mask,
                rim_line,
                edge_mix,
            ]
        )

    def render(frame):
        s = DURATION * frame / (FRAME_COUNT - 1)
        with torch.no_grad():
            maps = grid_maps(s)

            # Rays through every pixel, intersected with the plane z = 0.
            rotation, origin = camera(s)
            R = rotation.astype(np.float32)
            dx = R[0, 0] * xs + R[0, 1] * ys - R[0, 2]
            dy = R[1, 0] * xs + R[1, 1] * ys - R[1, 2]
            dz = R[2, 0] * xs + R[2, 1] * ys - R[2, 2]
            t_hit = -float(origin[2]) / dz
            px = float(origin[0]) + t_hit * dx
            py = float(origin[1]) + t_hit * dy
            col = px + SIM_W / 2
            row = SIM_H / 2 - py
            grid = torch.stack(
                [(col + 0.5) / SIM_W * 2 - 1, (row + 0.5) / SIM_H * 2 - 1], -1
            )[None]
            sampled = F.grid_sample(
                maps[None],
                grid,
                mode="bicubic",
                padding_mode="zeros",
                align_corners=False,
            )[0]
            h, hx, hy, fresh, front, beacon, spark, pulse, inside_m, rim, edge = sampled

            # Normal (world: x = col, y = -row), view and light vectors.
            nx, ny = -hx, hy
            norm = torch.rsqrt(nx * nx + ny * ny + 1)
            nx, ny, nz = nx * norm, ny * norm, norm
            vx, vy, vz = -dx, -dy, -dz
            vn = torch.rsqrt(vx * vx + vy * vy + vz * vz)
            vx, vy, vz = vx * vn, vy * vn, vz * vn
            az = np.radians(125 - 70 * s / DURATION)
            el = np.radians(38)
            light = np.array(
                [np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]
            )
            hxv, hyv, hzv = vx + light[0], vy + light[1], vz + light[2]
            hn = torch.rsqrt(hxv * hxv + hyv * hyv + hzv * hzv)
            n_dot_h = torch.clamp((nx * hxv + ny * hyv + nz * hzv) * hn, 0, 1)
            n_dot_v = torch.clamp(nx * vx + ny * vy + nz * vz, 0, 1)
            n_dot_l = torch.clamp(nx * light[0] + ny * light[1] + nz * light[2], 0, 1)

            ridge_col = (
                colours["ridge"]
                + (colours["edge"] - colours["ridge"]) * edge[..., None]
            )
            ridge_col = ridge_col + (colours["fresh"] - ridge_col) * fresh[..., None]
            crest = h**4
            emission = (
                ridge_col
                * (
                    (0.05 * inside_m + 1.1 * crest + 0.9 * fresh * crest)
                    * (0.75 + 0.45 * n_dot_l)
                )[..., None]
            )
            emission = emission + colours["front"] * (0.8 * front)[..., None]
            emission = emission + colours["fresh"] * (1.1 * beacon)[..., None]
            emission = (
                emission + colours["fresh"] * (1.3 * pulse * (0.15 + crest))[..., None]
            )
            emission = emission + colours["spark"] * (1.3 * spark)[..., None]
            emission = emission + colours["rim"] * (0.55 * rim)[..., None]
            fresnel = (1 - n_dot_v) ** 3 * inside_m
            specular = (0.9 * n_dot_h**90 + 0.12 * n_dot_h**14) * inside_m
            emission = emission + colours["rim"] * (0.16 * fresnel)[..., None]
            emission = emission + colours["spec"] * specular[..., None]
            body = colours["valley"] * (inside_m * (0.15 + 0.35 * n_dot_l))[..., None]

            image = background + body
            # Motes: soft specks drifting up, closer ones bigger and faster.
            k = np.arange(MOTES)
            mx = (
                mote_x0 + 18 * np.sin(2 * np.pi * mote_freq * s + mote_phase[:, 0])
            ) % WIDTH
            my = (
                mote_y0
                - (14 + 40 * mote_depth) * s
                + 10 * np.sin(2 * np.pi * 0.7 * mote_freq * s + mote_phase[:, 1])
            ) % HEIGHT
            motes = torch.zeros(HEIGHT, WIDTH, device=device)
            ix = torch.as_tensor(np.clip(mx.astype(int), 0, WIDTH - 1), device=device)
            iy = torch.as_tensor(np.clip(my.astype(int), 0, HEIGHT - 1), device=device)
            twinkle = 0.5 + 0.5 * np.sin(2 * np.pi * 0.3 * s + 3 * k)
            weight = torch.as_tensor(
                (0.25 + 0.75 * mote_depth) * (0.5 + 0.5 * twinkle) * mote_size,
                device=device,
                dtype=torch.float32,
            )
            motes.view(-1).index_add_(0, iy * WIDTH + ix, weight)
            motes = wide_blur(motes[..., None], 2.0, 1)[..., 0] * 3.0
            emission = emission + (0.35 * motes)[..., None] * colours["rim"]

            # Text, emissive.
            text_emit = torch.zeros_like(image)
            layer = emission + image
            a = eased(s, WAVES_TEXT[0], WAVES_TEXT[1]) * (
                1 - eased(s, WAVES_TEXT[2], WAVES_TEXT[3])
            )
            for item in waves:
                put(layer, text_emit, item, a, colours["text"])
            put(layer, text_emit, equation, eased(s, *EQUATION_IN), colours["text"])
            put(
                layer,
                text_emit,
                subtitle,
                0.85 * eased(s, *SUBTITLE_IN),
                colours["text"],
            )
            for item in labels:
                put(layer, text_emit, item, 0.9 * eased(s, *LABELS_IN), colours["text"])
            for item in chance:
                put(layer, text_emit, item, eased(s, *CHANCE_IN), colours["text"])

            bloom_src = emission + text_emit
            bloom = 0.3 * wide_blur(bloom_src, 6.0, 2) + 0.3 * wide_blur(
                bloom_src, 28.0, 8
            )
            image = layer + bloom
            out = 1.0 - torch.exp(-EXPOSURE * image)
            fade = float(smoothstep((DURATION - s) / FADE))
            return 255.0 * out * fade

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
    track = soundtrack(fields, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def fill_times(fields, fractions=(1 / 3, 2 / 3, 0.97)):
    """
    For each fingertip, the video times at which its ridges cover the given fractions
    of its area: a cell is covered once the front has passed it (arrival Phi / v) plus
    RIDGE_LAG for the ridge to grow, mapped back through sim_time. Also returns the
    covered fraction of all three fingertips on a 10 ms grid (for the pad filter).
    """
    inside = fields["inside"] > 0
    arrival = fields["phi"] / WAVE_SPEED + RIDGE_LAG
    grid = np.arange(0.0, DURATION, 0.01)
    sim = sim_time(grid)
    times = []
    for f in range(3):
        cols = slice(f * FINGER_W, (f + 1) * FINGER_W)
        a = np.sort(arrival[:, cols][inside[:, cols]])
        covered = np.searchsorted(a, sim) / len(a)
        times.append([float(grid[np.argmax(covered >= q)]) for q in fractions])
    a = np.sort(arrival[inside])
    total = np.searchsorted(a, sim) / len(a)
    return times, grid, total


def soundtrack(fields, rng):
    """
    Ambient, one-shot: a breathy flute line over a dark pad, on the picture's timeline.

    The pad (D, E or F dorian, low register) holds i, VII, IV, i: i while the whorl
    grows, VII and IV as the camera pulls back over the loop and the arch, home when
    the glow pulses run. Its low-pass opens from 300 Hz to 2.4 kHz with the fraction
    of the three fingertips the ridges have covered (from the arrival map Phi / v,
    the same closed form that drives the picture). A soft "u" choir holds the root
    and fifth. The flute plays one slow line of held notes, each on a moment from the
    maths: the first rings, the whorl at 2/3 and full, the pull-back; the loop and the arch
    complete; the two glow pulses; the last note rings over the rest. Delay and a
    long reverb. circular=False everywhere, master(loop=False).
    """
    root = int(rng.choice(ROOTS))
    scale = Scale(root, "dorian")
    track = audio.silence(DURATION)
    n = len(track)
    t = np.arange(n) / audio.SAMPLE_RATE
    times, grid, covered = fill_times(fields)
    loop_done, whorl, arch_done = times[0][2], times[1], times[2][2]

    # The pad: one chord per section, overlapping swells.
    sections = [(0, 0.0, whorl[2] + 0.4), (6, whorl[2], 7.3), (3, 7.2, PULSES[0] + 0.2)]
    sections.append((0, PULSES[0], DURATION))
    bed = audio.silence(DURATION)
    for i, (degree, start, end) in enumerate(sections):
        notes = scale.chord(degree, 3, octave=-1)
        if i == len(sections) - 1:
            notes.append(scale.note(degree + 8, -1))  # home, with an added ninth
        attack = 0.6 if start == 0.0 else 1.4
        for j, midi in enumerate(notes):
            held = audio.pad(
                float(audio.midi_to_hz(midi)), end - start, 0.3, attack, 2.6, 0.45
            )
            audio.add(bed, audio.pan(held[:, 0], 0.45 * (j - 1)), start, circular=False)
        low = audio.pad(
            float(audio.midi_to_hz(notes[0] - 12)), end - start, 0.26, attack, 2.6, 0.3
        )
        audio.add(bed, low, start, circular=False)
    opening = np.interp(t, grid, covered)
    dark = audio.lowpass(bed, 300.0, circular=False)
    bright = audio.lowpass(bed, 2400.0, circular=False)
    track += dark * (1 - opening)[:, None] + bright * opening[:, None]

    for degree in (0, 4):
        voice = audio.choir(
            scale.hz(degree, -1),
            DURATION - 1.0,
            0.14,
            attack=2.5,
            release=3.0,
            vowel="u",
        )
        audio.add(track, voice, 0.1, circular=False)

    # The flute: (time, degree, velocity) on the maths' moments; each note is held
    # until just before the next one (at most 2.6 s), the last one to the end.
    line = [
        (0.12, 4, 0.42),
        (whorl[1], 5, 0.45),
        (whorl[2], 7, 0.5),
        (SHOT[1][0], 6, 0.46),
        (loop_done, 4, 0.44),
        (arch_done, 3, 0.42),
        (PULSES[0], 2, 0.46),
        (PULSES[1], 0, 0.5),
    ]
    line.sort()
    for k, (when, degree, velocity) in enumerate(line):
        nxt = line[k + 1][0] if k + 1 < len(line) else DURATION + 0.5
        length = float(
            np.clip(nxt - when - 0.08, 0.6, 2.6 if k + 1 < len(line) else 3.0)
        )
        note = audio.flute(scale.hz(degree, 1), velocity, length=round(length, 2))
        audio.add(track, audio.pan(note, 0.25 * np.sin(1.7 * k)), when, circular=False)

    track = audio.highpass(track, 50.0, circular=False)
    track = audio.delay(track, 0.55, feedback=0.35, wet=0.22, circular=False)
    track = audio.reverb(track, rng, rt60=5.5, wet=0.45, tone=3800.0, circular=False)
    logger.info(
        f"Soundtrack: root {root}, flute at {[round(w, 2) for w, _, _ in line]}"
    )
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
