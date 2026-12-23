"""
A Vortex Street Only Survives at 0.281

Behind a pole in a river or an island in the wind, the flow sheds swirls in two staggered
rows: a von Kármán vortex street. Here are three vortex streets in a perfect fluid, with the
same swirls and the same tiny nudge. Only the spacing differs: rows h apart, swirls a apart.

The top and bottom streets fall apart within seconds. The middle one keeps going. In
1911–12 Theodore von Kármán showed why: a small nudge to a vortex street grows unless
sinh(πh/a) = 1, that is h/a ≈ 0.281. Real wakes behind cylinders come out close to it.

Listen: a soft marimba note marks each wavelength of the middle street drifting by, and a
higher note sounds whenever two swirls of a breaking street pass close.

Made with Python & PyTorch. Sound synthesized in NumPy.
#vortexstreet #fluiddynamics #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger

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
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "Three vortex streets.\nOnly one survives."
HOOK_Y = 250
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0
COVER_SECONDS = 1.0  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The streets (px, math axes: x right, y up, origin on each street's centre line) ---
KARMAN = np.arcsinh(1.0) / np.pi  # h/a = 0.28055: sinh(pi h / a) = 1
RATIOS = (0.12, KARMAN, 0.6)  # top, middle, bottom panel
A = 270.0  # px between vortices of a row
PER_ROW = 4
L = PER_ROW * A  # the period: exactly the frame width, so the street tiles seamlessly
RATE = 1.7  # Gamma / a^2 in 1/s: sets how fast everything turns
GAMMA = RATE * A * A  # px^2/s; the top row spins clockwise (-GAMMA), the bottom +GAMMA
CORE = 11.0  # px: smoothing radius of each vortex (keeps close passes finite)
X0 = 5.0  # x of the first top-row vortex: no static vortex under the right-hand buttons
NUDGE = 0.02 * A  # rms size of the one random nudge every street gets at t = 0
STEPS_PER_SECOND = 180
WARMUP = (
    2.0  # s of steady (un-nudged) flow before t = 0, so the dye is already wound up
)

# --- Layout ---
PANEL_TOPS = (420, 795, 1170)
PANEL_HEIGHT = 355
PANEL_FADE = 34.0  # px: the dye fades out over this near a panel's edge
SEED_HALF = 380.0  # px: dense dye this far above / below each centre line
SEED_FAR = 720.0  # px: sparse dye out to here
DENSITY = 0.36  # dye particles per px^2 near the street
FAR_DENSITY = 0.09  # ... and everywhere out to SEED_FAR

# --- Look (RGB 0..1) ---
BACKGROUND = ("#02030a", "#080b1c")  # edge, centre
UPPER_DYE = ("#ffc867", "#45c8ff", "#2a5bd8", "#14246a")  # from the centre line up
LOWER_DYE = ("#ffc867", "#ff4fae", "#8a3cf0", "#3a1670")  # ... and down
WAKE_GAIN = 1.0  # dye brightness at the centre line
FAR_GAIN = 0.3  # ... and far from it
DYE_GAIN = 2.0  # optical gain per particle density
BEAD_RADIUS = 17.0
BEAD_TINTS = (
    (0.55, 0.85, 1.0),
    (1.0, 0.68, 0.32),
)  # clockwise (top row), anticlockwise
BEAD_SPIN = 3.0  # rad/s: the rotating glint that shows each vortex's sense of spin
BLOOM = 0.55
END_FADE = 0.4

# --- Text ---
TEXT_COLOUR = (0.957, 0.941, 0.906)
GOLD = (1.0, 0.82, 0.42)
CORAL = (1.0, 0.45, 0.42)
LABELS = (r"$h/a\ =\ 0.12$", r"$h/a\ =\ 0.281$", r"$h/a\ =\ 0.6$")
LABEL_SIZE = 50
LABEL_X = 40
STATUS = (r"$\mathrm{breaks\ apart}$", r"$\mathrm{holds}$", r"$\mathrm{breaks\ apart}$")
STATUS_IN = (3.9, 0.6)  # s: start, fade length
FORMULA = r"$\sinh(\pi h/a)\ =\ 1$"
FORMULA_SIZE = 66
FORMULA_Y = 236
FORMULA_IN = (3.1, 0.6)
VALUE = r"$h/a\ =\ \ln(1+\sqrt{2})\,/\,\pi\ \approx\ 0.2806$"
VALUE_SIZE = 50
VALUE_Y = 334
VALUE_IN = (6.0, 0.6)
MARKERS_IN = (5.0, 0.8)  # the a and h brackets on the middle street
MARK_SIZE = 46

# --- Sound ---
ROOTS = (45, 47, 48, 50)  # MIDI: A2, B2, C3, D3
COLLIDE = 0.42 * A  # two opposite vortices closer than this "collide" (an accent)


def _rgb(colour):
    return np.array([int(colour[i : i + 2], 16) / 255.0 for i in (1, 3, 5)])


def equilibrium(ratio):
    """Positions (complex, px) and circulations of a steady staggered street."""
    h = ratio * A
    top = X0 + A * np.arange(PER_ROW) + 0.5j * h
    bottom = X0 + 0.5 * A + A * np.arange(PER_ROW) - 0.5j * h
    z = np.concatenate([top, bottom])
    gamma = np.concatenate([-np.full(PER_ROW, GAMMA), np.full(PER_ROW, GAMMA)])
    return z, gamma


def street_speed(ratio):
    """Speed of the street through the fluid: (Gamma / 2a) tanh(pi h / a), leftwards."""
    return GAMMA / (2 * A) * np.tanh(np.pi * ratio)


def induced(xp, yp, xv, yv, gamma, lib=np):
    """
    Velocity (u, v) at points (xp, yp) from rows of vortices repeated every L in x,
    smoothed over CORE: the periodic point-vortex kernel u - iv = -(i Gamma / 2L)
    cot(pi (z - z_k) / L), times 1 - exp(-|s|^2 / CORE^2) with s = (L/pi) sin(pi(z-z_k)/L).
    Arrays broadcast as (..., points, 1) against (..., 1, vortices); summed over vortices.
    """
    X = (2 * np.pi / L) * (xp - xv)
    Y = (2 * np.pi / L) * (yp - yv)
    den = lib.cosh(Y) - lib.cos(X)
    c = (L / np.pi) ** 2 / (2 * CORE**2)
    if lib is np:
        smooth = -np.expm1(-c * den) / np.maximum(den, 1e-12)
    else:
        smooth = -torch.expm1(-c * den) / den.clamp_min(1e-12)
    k = gamma / (2 * L) * smooth
    u = (-k * lib.sinh(Y)).sum(-1)
    v = (k * lib.sin(X)).sum(-1)
    return u, v


def vortex_paths(nudge):
    """
    The vortices of every panel at each half step from t = 0 to DURATION, by RK4 in
    the frame moving with the unperturbed street (so a steady street stands still).
    Returns x, y of shape (panels, half steps, vortices).
    """
    dt = 0.5 / STEPS_PER_SECOND
    n = int(round(DURATION * STEPS_PER_SECOND)) * 2 + 1
    xs, ys = [], []
    for ratio in RATIOS:
        z0, gamma = equilibrium(ratio)
        z = z0 + nudge
        drift = street_speed(ratio)
        others = 1.0 - np.eye(len(z))

        def f(z):
            x, y = z.real, z.imag
            X = (2 * np.pi / L) * (x[:, None] - x[None, :])
            Y = (2 * np.pi / L) * (y[:, None] - y[None, :])
            den = np.cosh(Y) - np.cos(X)
            c = (L / np.pi) ** 2 / (2 * CORE**2)
            smooth = -np.expm1(-c * den) / np.maximum(den, 1e-12) * others
            k = gamma[None, :] / (2 * L) * smooth
            return (-k * np.sinh(Y)).sum(1) + drift + 1j * (k * np.sin(X)).sum(1)

        out = np.empty((n, len(z)), complex)
        out[0] = z
        for i in range(1, n):
            k1 = f(z)
            k2 = f(z + 0.5 * dt * k1)
            k3 = f(z + 0.5 * dt * k2)
            k4 = f(z + dt * k3)
            z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            out[i] = z
        xs.append(out.real)
        ys.append(out.imag)
    return np.array(xs), np.array(ys)


def disorder(xs, ys):
    """
    How far each street has strayed from its steady shape, in units of a, per half
    step: the largest displacement of a vortex once the common drift is taken out.
    """
    out = []
    for p, ratio in enumerate(RATIOS):
        z0, _ = equilibrium(ratio)
        d = xs[p] - z0.real + 1j * (ys[p] - z0.imag)
        d = d - d.mean(1, keepdims=True)
        out.append(np.abs(d).max(1) / A)
    return np.array(out)


def collisions(xs, ys):
    """
    Accent events of the breaking streets: (time, panel, x) whenever two opposite
    vortices close to within COLLIDE (periodic in x), at most one per pair per pass.
    """
    events = []
    dt = 0.5 / STEPS_PER_SECOND
    for p in (0, 2):
        dx = xs[p][:, :PER_ROW, None] - xs[p][:, None, PER_ROW:]
        dx = (dx + L / 2) % L - L / 2
        dy = ys[p][:, :PER_ROW, None] - ys[p][:, None, PER_ROW:]
        close = np.hypot(dx, dy) < COLLIDE
        first = close[1:] & ~close[:-1]
        for i, a, b in zip(*np.nonzero(first)):
            x = (0.5 * (xs[p][i + 1, a] + xs[p][i + 1, PER_ROW + b])) % L
            events.append(((i + 1) * dt, p, x))
    events.sort()
    kept, last = [], {0: -9.0, 2: -9.0}
    for when, p, x in events:
        if when - last[p] >= 0.45 and when < DURATION - 1.5:
            kept.append((when, p, x))
            last[p] = when
    return kept


def lut(colours, size=512):
    """An RGB gradient (size, 3) through the hex colours, evenly spaced."""
    rgb = np.array([_rgb(c) for c in colours])
    u = np.linspace(0, 1, size)
    anchors = np.linspace(0, 1, len(colours))
    return np.stack([np.interp(u, anchors, rgb[:, c]) for c in range(3)], 1)


def generate(settings: ImageProcessingSettings = None):
    """
    Three von Kármán vortex streets, stacked, in an ideal (inviscid) fluid: two staggered
    rows of point vortices, PER_ROW per period L = 4a (the frame width, so each panel
    tiles seamlessly), circulation -Gamma (top row, clockwise) and +Gamma, rows h apart.
    The panels differ only in h/a: 0.12, von Kármán's 0.2806 (sinh(pi h/a) = 1, the one
    linearly neutral spacing) and 0.6. A linear stability check of this periodic system
    gives growth rates of about 0.57 and 0.65 Gamma/a^2 for the outer two, 0 for the middle.

    Motion: Gamma / a^2 = RATE = 1.7 /s. Each panel is seen in the frame moving with its
    own steady street, so fluid far away streams right at (Gamma/2a) tanh(pi h/a). The
    vortices follow the periodic, CORE-smoothed point-vortex law (RK4, 360 half steps
    per second), precomputed once. Every street gets the same random nudge (rms 0.02 a
    per coordinate, drawn first from settings.rng) at t = 0; the outer two break within
    ~3-5 s, the middle one barely moves.

    Dye: DENSITY particles per px^2 seeded at random (settings.rng) within SEED_HALF of
    each centre line, coloured by their starting height (gold wake at the centre line,
    cyan/blue above, magenta/violet below), advected by RK2 midpoint at
    STEPS_PER_SECOND on the GPU through the same velocity field. WARMUP s of steady
    flow before t = 0 winds the dye round the vortices so frame 0 is already alive.
    This is the one sequential part (constant cost per step); frames render in order.
    Each frame: bilinear splat, 1 - exp tone map, glass beads for the vortices (rim
    light, a specular, a glint turning with the vortex's spin), wide bloom, LaTeX labels
    with dark halos. One-shot, t = frame / FPS seconds; fades to black over the last
    0.4 s.

    Timeline: hook to 3.0 s; sinh(pi h/a) = 1 from 3.1 s; "breaks apart" / "holds"
    from 3.9 s; a and h brackets on the middle street from 5.0 s; the value
    ln(1 + sqrt 2) / pi = 0.2806 from 6.0 s.

    Sound: a strings-and-choir bed in a minor key (one held tone per street; the outer
    two fade as their disorder grows), a soft marimba note each time the middle
    street drifts one wavelength a past the fluid (period a / U), alternating root and
    fifth, and a higher marimba note at each collision of two opposite vortices in a
    breaking street (pitch by panel, pan by x). The posted video is --seed 0.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    device = select_device()

    # Draws from settings.rng, in this order: the nudge, then the dye.
    nudge = NUDGE * (rng.normal(size=2 * PER_ROW) + 1j * rng.normal(size=2 * PER_ROW))
    # Dye: dense near the street (|y| < SEED_HALF), a sparser outer layer out to
    # SEED_FAR that refills a panel once a breaking street drags in outside fluid.
    inner = int(DENSITY * L * 2 * SEED_HALF)
    outer = int(FAR_DENSITY * L * 2 * SEED_FAR)
    seeds = [
        (
            rng.uniform(0, L, inner + outer),
            np.concatenate(
                [
                    rng.uniform(-SEED_HALF, SEED_HALF, inner),
                    rng.uniform(-SEED_FAR, SEED_FAR, outer),
                ]
            ),
        )
        for _ in RATIOS
    ]

    xs, ys = vortex_paths(nudge)
    mess = disorder(xs, ys)
    for second in (1, 2, 3, 4, 5, 8, 14):
        i = second * 2 * STEPS_PER_SECOND
        logger.info(f"t = {second:2d} s, disorder / a: {np.round(mess[:, i], 3)}")

    # --- Dye on the GPU ---
    f32 = dict(device=device, dtype=torch.float32)
    px = torch.tensor(np.array([s[0] for s in seeds]), **f32)  # (panels, count)
    py = torch.tensor(np.array([s[1] for s in seeds]), **f32)
    y0 = np.array([s[1] for s in seeds])
    local = FAR_DENSITY + DENSITY * (np.abs(y0) < SEED_HALF)
    weight = DENSITY / local  # every region of fluid starts equally bright
    height = np.abs(y0) / SEED_FAR  # 0 .. 1
    upper, lower = lut(UPPER_DYE), lut(LOWER_DYE)
    index = np.clip((height * 511).astype(int), 0, 511)
    colour = np.where(y0[..., None] >= 0, upper[index], lower[index])
    gain = FAR_GAIN + (WAKE_GAIN - FAR_GAIN) * np.exp(-((y0 / 60) ** 2))
    gain *= 0.7 + 0.3 * np.cos(2 * np.pi * y0 / 120)  # soft layers
    colour = torch.tensor(colour * (gain * weight)[..., None], **f32)
    gam = torch.tensor(np.array([equilibrium(r)[1] for r in RATIOS]), **f32)[:, None]
    drift = torch.tensor([street_speed(r) for r in RATIOS], **f32)[:, None]
    vx_all = torch.tensor(xs, **f32)  # (panels, half steps, vortices)
    vy_all = torch.tensor(ys, **f32)
    still_x = torch.tensor(np.array([equilibrium(r)[0].real for r in RATIOS]), **f32)
    still_y = torch.tensor(np.array([equilibrium(r)[0].imag for r in RATIOS]), **f32)

    def velocity(x, y, vx, vy):
        u, v = induced(x[..., None], y[..., None], vx[:, None], vy[:, None], gam, torch)
        return u + drift, v

    def step(x, y, h, vx0, vy0, vxm, vym):
        u, v = velocity(x, y, vx0, vy0)
        u, v = velocity(x + 0.5 * h * u, y + 0.5 * h * v, vxm, vym)
        return torch.remainder(x + h * u, L), y + h * v

    h = 1.0 / STEPS_PER_SECOND
    with torch.no_grad():
        for _ in range(int(WARMUP * STEPS_PER_SECOND)):  # steady street, no nudge
            px, py = step(px, py, h, still_x, still_y, still_x, still_y)
    state = {"frame": 0, "step": 0, "x": px, "y": py}
    steps_per_frame = int(round(STEPS_PER_SECOND / FPS))

    # --- Static layers ---
    centres = np.array([top + PANEL_HEIGHT / 2 for top in PANEL_TOPS], float)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    r = np.hypot((xx - WIDTH / 2) / WIDTH, (yy - 980) / HEIGHT) / 0.6
    edge, middle = _rgb(BACKGROUND[0]), _rgb(BACKGROUND[1])
    background = middle + (edge - middle) * np.clip(r, 0, 1)[..., None] ** 1.5
    panel_glass = np.zeros((HEIGHT, WIDTH), np.float32)  # faint glass slabs
    for top in PANEL_TOPS:
        panel_glass[top : top + PANEL_HEIGHT] = 0.018
        for yline in (top, top + PANEL_HEIGHT - 1):
            panel_glass[yline] = 0.10
    panel_glass[:, :] = cv2.GaussianBlur(panel_glass, (0, 0), 1.2)
    background = background + panel_glass[..., None] * np.array([0.7, 0.85, 1.0])
    background_t = torch.tensor(background, **f32)
    centres_t = torch.tensor(centres, **f32)[:, None]

    # Bead sprite grid (offsets in px around a bead centre).
    span = int(3.2 * BEAD_RADIUS)
    oy, ox = torch.meshgrid(
        torch.arange(-span, span + 1, **f32),
        torch.arange(-span, span + 1, **f32),
        indexing="ij",
    )
    tints = torch.tensor(
        [BEAD_TINTS[0]] * PER_ROW + [BEAD_TINTS[1]] * PER_ROW, **f32
    )  # (vortices, 3)
    spin = torch.tensor([1.0] * PER_ROW + [-1.0] * PER_ROW, **f32)  # screen angle sign
    light = torch.tensor([-0.45, -0.55, 0.70], **f32)
    light = light / light.norm()
    half = light + torch.tensor([0.0, 0.0, 1.0], **f32)
    half = half / half.norm()

    def beads(image, bx, by, fade, seconds):
        """Composite glass beads at screen positions (bx, by), opacity fade, (n,) tensors."""
        n = bx.shape[0]
        cx, cy = torch.floor(bx), torch.floor(by)
        dx = ox[None] - (bx - cx)[:, None, None]  # (n, S, S)
        dy = oy[None] - (by - cy)[:, None, None]
        rr = torch.sqrt(dx * dx + dy * dy) / BEAD_RADIUS
        inside = (rr < 1).float()
        nz = torch.sqrt(torch.clamp(1 - rr * rr, min=0))
        nx, ny = dx / BEAD_RADIUS, dy / BEAD_RADIUS
        tint = tints.repeat(n // len(tints), 1)[:, None, None]  # (n, 1, 1, 3)
        spec = torch.clamp(nx * half[0] + ny * half[1] + nz * half[2], min=0) ** 60
        rim = (1 - nz) ** 3
        angle = torch.atan2(dy, dx) - spin.repeat(n // len(spin))[:, None, None] * (
            BEAD_SPIN * seconds
        )
        glint = (
            torch.exp(-(((rr - 0.58) / 0.13) ** 2))
            * (0.5 + 0.5 * torch.cos(angle)) ** 6
        )
        body = tint * (0.10 + 0.30 * (1 - nz))[..., None]
        colour = (
            body + tint * (1.3 * rim + 0.9 * glint)[..., None] + 1.4 * spec[..., None]
        )
        fade = fade[:, None, None]
        alpha = torch.clamp((1 - rr) * BEAD_RADIUS / 1.2, 0, 1) * 0.9 * fade
        glow = (
            torch.exp(-((rr * BEAD_RADIUS) ** 2) / (2 * 13.0**2))
            * (1 - inside)
            * 0.55
            * fade
        )
        ix = (cx[:, None, None] + ox[None]).long()
        iy = (cy[:, None, None] + oy[None]).long()
        ok = (ix >= 0) & (ix < WIDTH) & (iy >= 0) & (iy < HEIGHT)
        flat = (iy.clamp(0, HEIGHT - 1) * WIDTH + ix.clamp(0, WIDTH - 1))[ok]
        a = torch.zeros(HEIGHT * WIDTH, **f32)
        c = torch.zeros(HEIGHT * WIDTH, 3, **f32)
        g = torch.zeros(HEIGHT * WIDTH, 3, **f32)
        a.index_add_(0, flat, alpha[ok])
        c.index_add_(0, flat, (alpha[..., None] * colour)[ok])
        g.index_add_(0, flat, (glow[..., None] * tint.expand_as(colour))[ok])
        a = a.clamp(max=1).view(HEIGHT, WIDTH, 1)
        return image * (1 - a) + c.view(HEIGHT, WIDTH, 3) + g.view(HEIGHT, WIDTH, 3)

    # --- Text and brackets: masks built once, composited on the GPU ---
    def halo_of(mask):
        return np.clip(cv2.GaussianBlur(np.pad(mask, 16), (0, 0), 8) * 2.2, 0, 1)

    def item(tex, size, x, y, colour, anchor="left"):
        """A text item: its ink and dark halo as GPU tensors, placed at (x, y)."""
        mask = latex_mask(tex, size)
        if anchor == "centre":
            x -= mask.shape[1] // 2
        return dict(
            mask=torch.tensor(mask[..., None], **f32),
            halo=torch.tensor(halo_of(mask)[..., None], **f32),
            x=int(x),
            y=int(y),
            colour=torch.tensor(colour, **f32),
            width=mask.shape[1],
        )

    def put(image, it, alpha, shift=(0, 0)):
        if alpha <= 0:
            return
        m, g = it["mask"], it["halo"]
        x, y = it["x"] + shift[0], it["y"] + shift[1]
        region = image[y - 16 : y - 16 + g.shape[0], x - 16 : x - 16 + g.shape[1]]
        region *= 1 - 0.75 * alpha * g
        region = image[y : y + m.shape[0], x : x + m.shape[1]]
        region *= 1 - alpha * m
        region += alpha * m * it["colour"]

    def fade_in(seconds, start_length):
        start, length = start_length
        return float(smoothstep(np.clip((seconds - start) / length, 0, 1)))

    texts = []  # (item, (start, length) or None, follows the middle street)
    for p, tex in enumerate(LABELS):
        label = item(tex, LABEL_SIZE, LABEL_X, PANEL_TOPS[p] + 14, TEXT_COLOUR)
        texts.append((label, None, False))
        x = LABEL_X + label["width"] + 28
        tone = GOLD if p == 1 else CORAL
        texts.append(
            (item(STATUS[p], LABEL_SIZE, x, PANEL_TOPS[p] + 18, tone), STATUS_IN, False)
        )
    texts.append(
        (
            item(FORMULA, FORMULA_SIZE, WIDTH // 2, FORMULA_Y, TEXT_COLOUR, "centre"),
            FORMULA_IN,
            False,
        )
    )
    texts.append(
        (item(VALUE, VALUE_SIZE, WIDTH // 2, VALUE_Y, GOLD, "centre"), VALUE_IN, False)
    )

    # The a and h brackets on the middle street (its vortices barely move).
    top_y = centres[1] - 0.5 * KARMAN * A  # screen y of the middle top row
    bottom_y = centres[1] + 0.5 * KARMAN * A
    layer = np.zeros((HEIGHT, WIDTH), np.float32)
    x1, x2 = X0 + 2 * A, X0 + 3 * A
    yb = top_y - 36
    xh = X0 + 1.5 * A - 46  # just left of a bottom-row vortex

    def line(p, q):
        s = 16  # sub-pixel precision (shift 4)
        cv2.line(
            layer,
            (int(p[0] * s), int(p[1] * s)),
            (int(q[0] * s), int(q[1] * s)),
            1.0,
            2,
            cv2.LINE_AA,
            4,
        )

    line((x1, yb), (x2, yb))
    for xe in (x1, x2):
        line((xe, yb - 10), (xe, yb + 10))
    line((xh, top_y), (xh, bottom_y))
    for ye in (top_y, bottom_y):
        line((xh - 10, ye), (xh + 10, ye))
    ink = np.clip(layer + 1.2 * cv2.GaussianBlur(layer, (0, 0), 4), 0, 1)
    bracket_ink = torch.tensor(ink[..., None], **f32)
    gold = torch.tensor(GOLD, **f32)
    texts.append(
        (
            item(r"$a$", MARK_SIZE, 0.5 * (x1 + x2), yb - 60, GOLD, "centre"),
            MARKERS_IN,
            True,
        )
    )
    texts.append(
        (
            item(r"$h$", MARK_SIZE, xh - 40, centres[1] - 22, GOLD, "centre"),
            MARKERS_IN,
            True,
        )
    )
    # The middle street as a whole creeps a few px (the nudge has a mean); the
    # brackets follow its mean position, in whole px, per half step.
    still_mid = equilibrium(KARMAN)[0]
    follow_x = np.rint((xs[1] - still_mid.real).mean(1)).astype(int)
    follow_y = np.rint(-(ys[1] - still_mid.imag).mean(1)).astype(int)

    panel_tops_t = torch.tensor(PANEL_TOPS, **f32)[:, None]
    half_canvas = torch.zeros(HEIGHT // 2, WIDTH // 2, 3, **f32)
    soften = gaussian_kernel(1.3, device)

    def render(frame):
        assert frame == state["frame"], "frames must render in order"
        seconds = frame / FPS
        x, y = state["x"], state["y"]
        with torch.no_grad():
            if frame > 0:
                for _ in range(steps_per_frame):
                    i = 2 * state["step"]
                    x, y = step(
                        x,
                        y,
                        h,
                        vx_all[:, i],
                        vy_all[:, i],
                        vx_all[:, i + 1],
                        vy_all[:, i + 1],
                    )
                    state["step"] += 1
            state["x"], state["y"], state["frame"] = x, y, frame + 1
            i = 2 * state["step"]

            # Dye, splatted at half resolution (smooth, ~2 particles per cell).
            sy = centres_t - y  # screen y
            local = sy - panel_tops_t
            window = torch.clamp(local / PANEL_FADE, 0, 1) * torch.clamp(
                (PANEL_HEIGHT - local) / PANEL_FADE, 0, 1
            )
            window = window * window * (3 - 2 * window)
            keep = window > 0
            half_canvas.zero_()
            splat(
                half_canvas,
                0.5 * x[keep] - 0.25,
                0.5 * sy[keep] - 0.25,
                (colour * window[..., None])[keep],
            )
            dye = 1 - torch.exp(-DYE_GAIN * 0.25 * blur(half_canvas, soften))
            dye = F.interpolate(
                dye.permute(2, 0, 1)[None],
                size=(HEIGHT, WIDTH),
                mode="bilinear",
                align_corners=False,
            )[0].permute(1, 2, 0)
            image = background_t + 1.2 * dye**1.35  # deeper darks, brighter filaments

            # Glass beads, with copies one period over for the ones at the edges.
            bx = torch.remainder(vx_all[:, i], L)
            by = centres_t - vy_all[:, i]
            inset = by - panel_tops_t
            fade = torch.clamp((inset - 8) / 40, 0, 1) * torch.clamp(
                (PANEL_HEIGHT - 8 - inset) / 40, 0, 1
            )  # a vortex leaving its panel fades out
            bx = torch.where(fade > 0, bx, torch.full_like(bx, -1e4))
            bxs = torch.cat(
                [bx.reshape(-1), (bx - L).reshape(-1), (bx + L).reshape(-1)]
            )
            image = beads(
                image,
                bxs,
                by.reshape(-1).repeat(3),
                fade.reshape(-1).repeat(3),
                seconds,
            )

            bloom = wide_blur(torch.clamp(image - 0.35, min=0), 22.0, 4)
            image = image + BLOOM * bloom
            image = 1 - torch.exp(-1.25 * image)

            # Text and brackets.
            shift = (int(follow_x[i]), int(follow_y[i]))
            for it, timing, follows in texts:
                alpha = 1.0 if timing is None else fade_in(seconds, timing)
                put(image, it, alpha, shift if follows else (0, 0))
            a = fade_in(seconds, MARKERS_IN)
            if a > 0:
                ink = torch.roll(bracket_ink, shifts=shift, dims=(1, 0))
                image = image * (1 - 0.5 * a * ink) + 0.9 * a * ink * gold
            image = image * (
                1 - float(smoothstep((seconds - (DURATION - END_FADE)) / END_FADE))
            )
            return 255 * image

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
    track = soundtrack(mess, collisions(xs, ys), settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(mess, events, rng):
    """
    Drone & pad with sparse marimba accents, from the same vortex paths. One-shot.

    - Bed: one held tone per street, strings for the outer two (third and fifth above
      the root) and a soft "u" choir on the root and fifth for the middle one. The
      outer tones fade as their street's disorder (largest stray, in units of a) grows
      past 0.3; the middle street's chord stays, and a home chord swells at the end.
    - Pulse: the middle street drifts one wavelength a past the fluid every a / U
      seconds (U = (Gamma/2a) tanh(pi h/a)); a soft marimba note marks each,
      alternating root and fifth.
    - Accents: each collision of two opposite vortices in a breaking street strikes a
      higher marimba note (top street higher, bottom lower), panned by x.
    """
    sr = audio.SAMPLE_RATE
    scale = Scale(int(rng.choice(ROOTS)), "minor")
    track = audio.silence(DURATION)
    n = len(track)
    s = np.arange(n) / sr
    half_steps = np.arange(mess.shape[1]) * 0.5 / STEPS_PER_SECOND

    def envelope(p):
        alive = 1 - smoothstep(
            np.clip((np.interp(s, half_steps, mess[p]) - 0.3) / 0.6, 0, 1)
        )
        return np.minimum.accumulate(alive)

    for p, degree in ((0, 4), (2, 2)):
        tone = audio.strings(
            scale.hz(degree, octave=-1),
            DURATION,
            0.16,
            attack=1.2,
            release=0.1,
            brightness=0.25,
        )
        tone = tone[:n] * envelope(p)[: len(tone), None]
        audio.add(track, tone, 0.0, circular=False)
    for degree, octave in ((0, 0), (4, 0)):
        voice = audio.choir(
            scale.hz(degree, octave),
            DURATION - 1.0,
            0.11,
            attack=1.0,
            release=1.0,
            vowel="u",
        )
        audio.add(track, voice, 0.0, circular=False)
    for j, degree in enumerate((0, 2, 4)):
        chord = audio.strings(
            scale.hz(degree), 2.6, 0.08, attack=1.6, release=1.4, brightness=0.3
        )
        audio.add(track, chord, 11.0 + 0.2 * j, circular=False)

    period = A / street_speed(KARMAN)
    when, k = 0.25, 0
    while when < DURATION - 1.0:
        note = audio.marimba(
            scale.hz(
                0 if k % 2 == 0 else 4,
            ),
            0.36,
        )
        audio.add(track, audio.pan(note, 0.25 * (-1) ** k), when, circular=False)
        when += period
        k += 1
    melody = (7, 9, 8, 11, 10, 12)
    for j, (when, p, x) in enumerate(events):
        degree = melody[j % len(melody)] - (3 if p == 2 else 0)
        note = audio.marimba(scale.hz(degree), 0.5)
        audio.add(track, audio.pan(note, 0.8 * (x / L * 2 - 1)), when, circular=False)

    echoes = audio.delay(track, 0.38, feedback=0.3, wet=1.0, circular=False) - track
    room = audio.reverb(
        track + 0.5 * echoes, rng, rt60=3.8, wet=1.0, tone=3500.0, circular=False
    )
    track = 0.8 * track + 0.1 * echoes + 0.45 * room
    track = audio.lowpass(track, 5000.0, circular=False)
    logger.info(
        f"Soundtrack: root MIDI {scale.root}, {len(events)} collisions, pulse every {period:.2f} s"
    )
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
