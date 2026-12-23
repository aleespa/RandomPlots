"""
Every Ring Is Linked to Every Other

This is the Hopf fibration: the 3-sphere, the round sphere one dimension up that lives
in 4D space, filled entirely with circles. Every circle you see is linked with every
other one, like two links of a chain, and no two of them ever touch.

Each circle stands for one point on an ordinary sphere (the small glass globe below):
light a dot on the globe and its circle appears. Dots on one line of latitude give
circles that wrap a doughnut, and the doughnuts nest inside each other until they fill
all of space. Then the whole 3-sphere turns in the fourth dimension: circles swell,
fly off through infinity and come back, and every pair stays linked.

The map behind it, found by Heinz Hopf in 1931: (z₁, z₂) ↦ (2z₁z̄₂, |z₁|² − |z₂|²).

Listen: a soft choir holds the chords, one more voice for each doughnut that fills in,
and a few low bells mark the moments the picture changes.

Made with Python, NumPy, PyTorch & OpenCV. Sound synthesized in NumPy.
#hopffibration #topology #fourthdimension #mathart #randomplots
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
    frame_count,
    latex_mask,
    palette_lut,
    render_frames,
    smoothstep,
)

DURATION = 15.0
COVER_SECONDS = 4.29  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

HOOK = "Every ring is linked to every other ring"
HOOK_Y = 250
HOOK_COLOUR = "#f6ecff"

# --- The fibration ---------------------------------------------------------------
# Latitude bands of base points on S^2: (polar angle / pi, number of fibres).
BANDS = ((0.0, 1), (0.22, 8), (0.38, 11), (0.5, 14), (0.62, 14), (0.74, 12), (1.0, 1))
FIRST = (3, 2, 4, 9)  # (band, index) x 2: the two linked rings shown at frame 0
SAMPLES = 220  # points per fibre
CLIP = 60.0  # world units: points projected farther than this are dropped
TUBE = 0.034  # tube radius, world units, scaled by the stereographic stretch
STRETCH_POWER = 0.55
MAX_RADIUS = 15.0  # px: tubes flying past the camera stay slim
FAR = (20.0, 60.0)  # a fibre fades out as its largest stretch 1/(1 - y2) goes from 20 to 60

# --- Timeline (s) ----------------------------------------------------------------
BUILD = (0.35, 4.1)  # fibres start appearing between these times
GROW = 0.55  # a fibre draws itself in this long
HIGHLIGHT = (4.6, 6.2)  # two random fibres light up, the rest dim
TURN = (6.0, 12.6)  # the 3-sphere turns by TURN_ANGLE in the (y1, y2) plane
TURN_ANGLE = np.pi
FADE = 0.4  # fade to black at the very end
TEXTS = (  # (start, end) of the three captions
    (3.0, 6.1),
    (6.5, 12.2),
    (12.5, DURATION + 1),
)

# --- Camera ----------------------------------------------------------------------
FOCAL = 1500.0  # px
CX, CY = WIDTH / 2, 880.0  # where the origin projects
DIST = (7.8, 10.2)  # camera distance: close on the first two rings, then pulled back
PULL = (0.0, 4.6)
YAW0, YAW_SPEED = 1.309, 0.12  # rad, rad/s (eases to rest at the end)
PITCH = 0.36  # rad, looking slightly down
NEAR = 0.8

# --- Globe (the base sphere S^2) -------------------------------------------------
GX, GY, GR = 205, 1460, 92  # px
GBOX = 150  # half size of the globe's crop box
GTILT = 0.45  # rad, the globe's axis tilted towards us

# --- Look: violet / magenta / rose glass on black --------------------------------
PALETTE = ["#ff8fe0", "#ff5fc8", "#e04dff", "#a45cff", "#7462ff"]  # by polar angle
BG_CENTRE, BG_EDGE = "#140a26", "#020104"
LIGHT = np.array([-0.45, -0.75, 0.55])  # towards the light, screen coords (y down)
EXPOSURE = 1.15
TEXT_RGB = (1.6, 1.35, 1.75)  # linear, before tone mapping
GPU_WORKERS = 4
SHADOW = 0.8
DOF_RANGE, DOF_MAX, DOF_EMPTY = 3.5, 0.9, 0.45  # world units, blur weights
DOF_SIGMA = 3.5  # px  # how much the scene dims under a caption

# --- Sound -----------------------------------------------------------------------
ROOTS = (45, 47, 48, 50)  # A2, B2, C3, D3


def fibres():
    """
    Base points (polar angle phi, azimuth alpha) and the Hopf fibre over each:
    (z1, z2) = (cos(phi/2) e^{i theta}, sin(phi/2) e^{i(alpha + theta)}), theta in [0, 2pi),
    as points (x1, y1, x2, y2) of S^3 in R^4. Returns phi, alpha, band index, points
    (F, SAMPLES, 4) and the base point h(z1, z2) on S^2 (F, 3).
    """
    phis, alphas, bands = [], [], []
    for b, (phi, count) in enumerate(BANDS):
        offset = 0.5 * (b % 2)
        for j in range(count):
            phis.append(np.pi * phi)
            alphas.append(2 * np.pi * (j + offset) / count)
            bands.append(b)
    phi, alpha, band = np.array(phis), np.array(alphas), np.array(bands)
    theta = 2 * np.pi * np.arange(SAMPLES) / SAMPLES
    z1 = np.cos(phi / 2)[:, None] * np.exp(1j * theta)[None]
    z2 = np.sin(phi / 2)[:, None] * np.exp(1j * (alpha[:, None] + theta[None]))
    points = np.stack([z1.real, z1.imag, z2.real, z2.imag], -1)
    w = 2 * z1[:, 0] * np.conj(z2[:, 0])
    base = np.stack([w.real, w.imag, np.abs(z1[:, 0]) ** 2 - np.abs(z2[:, 0]) ** 2], 1)
    return phi, alpha, band, points, base


def turn_angle(s):
    """The 4D rotation angle at time s: 0 until TURN[0], eased to TURN_ANGLE."""
    return TURN_ANGLE * smoothstep(
        (np.asarray(s, float) - TURN[0]) / (TURN[1] - TURN[0])
    )


def project(points, beta):
    """
    Rotate S^3 by beta in the (y1, y2) plane, then stereographic projection from
    (0, 0, 0, 1): P = (x1, y1, x2) / (1 - y2). World axes: X = x1, up = x2, Z = y1.
    Returns world points (..., 3) and the stretch 1 / (1 - y2).
    """
    c, s = np.cos(beta), np.sin(beta)
    x1, y1, x2, y2 = np.moveaxis(points, -1, 0)
    y1, y2 = c * y1 - s * y2, s * y1 + c * y2
    stretch = 1.0 / np.maximum(1.0 - y2, 1e-6)
    world = np.stack([x1, x2, y1], -1) * stretch[..., None]
    return world, stretch


def camera(s):
    """Yaw, pitch and distance of the orbiting camera at time s."""
    s = float(s)
    yaw = YAW0 + YAW_SPEED * (s - s**3 / (3 * DURATION**2))
    dist = DIST[0] + (DIST[1] - DIST[0]) * float(
        smoothstep((s - PULL[0]) / (PULL[1] - PULL[0]))
    )
    return yaw, PITCH, dist


def to_screen(world, s):
    """World (..., 3) -> screen x, y (px), depth z (camera space)."""
    yaw, pitch, dist = camera(s)
    X, Y, Z = np.moveaxis(world, -1, 0)
    cy, sy = np.cos(yaw), np.sin(yaw)
    X, Z = cy * X + sy * Z, -sy * X + cy * Z
    cp, sp = np.cos(pitch), np.sin(pitch)
    Y, Z = cp * Y - sp * Z, sp * Y + cp * Z
    z = dist + Z
    zs = np.maximum(z, 1e-3)
    return CX + FOCAL * X / zs, CY - FOCAL * Y / zs, z


def appear_times(band, alpha):
    """When each fibre starts drawing itself: the two first rings at -GROW (already
    there), then band by band from the equator outwards, by azimuth within a band."""
    order_key = np.abs(np.array([BANDS[b][0] for b in band]) - 0.5) * 10 + alpha / (
        2 * np.pi
    )
    order = np.argsort(order_key, kind="stable")
    times = np.empty(len(band))
    times[order] = np.linspace(BUILD[0], BUILD[1], len(band))
    return times


def generate(settings: ImageProcessingSettings = None):
    """
    The Hopf fibration S^1 -> S^3 -> S^2 as glowing glass rings, built, highlighted
    and turned in 4D, as a one-shot.

    Maths: the fibre over a point of S^2 with polar angle phi and azimuth alpha is the
    great circle (cos(phi/2) e^{i theta}, sin(phi/2) e^{i(alpha + theta)}) of S^3 in C^2;
    the Hopf map h(z1, z2) = (2 z1 conj(z2), |z1|^2 - |z2|^2) sends all of it to that
    point. Fibres over a line of latitude fill a torus; any two fibres link once.
    Stereographic projection from (0, 0, 0, 1) maps every fibre to a round circle in
    R^3, except the one through the pole, which becomes a straight line.
    BANDS gives 61 base points on 7 latitudes (the poles included).

    Time (one-shot, s = 15 t): two linked rings at frame 0 (FIRST), the other fibres
    draw themselves band by band over BUILD (equator first), each over GROW s; a dot
    lights on the globe (S^2) as its fibre starts. HIGHLIGHT: two fibres chosen with
    settings.rng (the only use of it) brighten while the rest dim. TURN: S^3 rotates
    by pi in the (y1, y2) plane (eased) before projecting, so fibres swell, pass
    through infinity and return; a fibre fades out as its largest stretch nears
    infinity (FAR), so none is ever drawn as a clipped straight line. A light pulse runs round every fibre at once (the
    circle action e^{i theta}, the flow along the fibres). The camera orbits (eased
    yaw) and pulls back over PULL; the last FADE s fade to black.

    Render: per frame, every fibre segment is projected (NumPy) and painted far to
    near into a float32 ID map with cv2 lines (painter's occlusion); on the GPU each
    covered pixel looks up its segment, gets its cross-section coordinate u from the
    distance to the segment's axis, and is shaded as a glass tube: dark tinted body,
    Fresnel rim, a caustic on the side away from the light, an emissive core carrying
    the pulse, and a sharp specular streak; analytic coverage anti-aliases the
    edges. The globe is a glass sphere shaded per pixel with the base points as dots.
    Emission (tubes, dots, LaTeX captions) gets a two-scale bloom, then tone mapping
    1 - exp(-EXPOSURE x). render_frames on GPU_WORKERS threads.

    Sound: `soundtrack`, a choir with sparse low bells. The posted soundtrack is
    `--seed 0` with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    phi, alpha, band, points, base = fibres()
    n_fib = len(phi)
    born = appear_times(band, alpha)
    first = [
        int(np.flatnonzero(band == FIRST[0])[FIRST[1]]),
        int(np.flatnonzero(band == FIRST[2])[FIRST[3]]),
    ]
    born[first] = -GROW
    # Two fibres from different tori for the highlight: among those wholly on screen
    # and seen open (not edge-on) at the highlight, a random one of each.
    world0, _ = project(points, 0.0)
    hx, hy, _ = to_screen(world0, HIGHLIGHT[0] + 0.6)
    inside = (hx.min(1) > 40) & (hx.max(1) < WIDTH - 40) & (hy.min(1) > 420)
    inside &= hy.max(1) < 1350
    openness = np.minimum(np.ptp(hx, 1), np.ptp(hy, 1))
    chosen = []
    for b in (2, 4):
        pool = np.flatnonzero((band == b) & inside)
        pool = pool[np.argsort(-openness[pool])][: max(2, len(pool) // 2)]
        chosen.append(int(rng.choice(pool)))
    logger.info(f"Hopf fibration: {n_fib} fibres, highlight {chosen}")

    lut = palette_lut(PALETTE, 256)
    colour = lut[np.clip((phi / np.pi * 255).astype(int), 0, 255)]
    colour = colour * (0.9 + 0.2 * np.cos(alpha * 2))[:, None]  # neighbours differ
    theta = 2 * np.pi * np.arange(SAMPLES) / SAMPLES

    device = select_device()

    def gpu(a, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)

    # Background: a soft violet radial glow behind the structure (linear RGB).
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    centre_rgb = np.array([int(BG_CENTRE[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    edge_rgb = np.array([int(BG_EDGE[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    rad = np.sqrt(((cols - CX) / 700) ** 2 + ((rows - CY) / 950) ** 2)
    mix = np.clip(rad, 0, 1)[..., None] ** 1.3
    background = gpu(centre_rgb * (1 - mix) + edge_rgb * mix)

    # Captions as full-frame GPU masks (they glow with the bloom).
    def placed(tex, size, y, centre_x=CX):
        mask = latex_mask(tex, size)
        h, w = mask.shape
        full = np.zeros((HEIGHT, WIDTH), np.float32)
        x = int(centre_x - w / 2)
        full[y : y + h, x : x + w] = mask
        return full

    def caption(*lines):
        """A caption's glowing text and the soft shadow that dims the scene under it."""
        text = sum(placed(*line) for line in lines)
        shadow = cv2.dilate((text > 0.05).astype(np.float32), np.ones((15, 15)))
        shadow = np.clip(cv2.GaussianBlur(shadow, (0, 0), 22) * 2.2, 0, 1)
        return gpu(text), gpu(shadow)

    captions = [
        caption((r"$\mathrm{each\ point\ of\ a\ sphere\ is\ one\ circle}$", 52, 262)),
        caption(
            (
                r"$(z_1{,}\, z_2)\ \mapsto\ (2z_1\bar{z}_2{,}\ \ |z_1|^2-|z_2|^2)$",
                50,
                250,
            ),
            (r"$\mathrm{the\ Hopf\ fibration{,}\ turning\ in\ 4D}$", 44, 335),
        ),
        caption((r"$\mathrm{any\ two\ circles\ link\ exactly\ once}$", 54, 262)),
    ]
    globe_label = gpu(placed(r"$S^2$", 44, GY + GR + 22, GX))
    text_rgb = gpu(TEXT_RGB)

    # Globe geometry, in its crop box.
    gy0, gx0 = GY - GBOX, GX - GBOX
    gyy, gxx = np.mgrid[0 : 2 * GBOX, 0 : 2 * GBOX].astype(np.float32)
    gdx, gdy = (gxx + gx0 - GX) / GR, (gyy + gy0 - GY) / GR
    gd2 = gdx**2 + gdy**2
    ginside = (gd2 < 1).astype(np.float32)
    gnz = np.sqrt(np.clip(1 - gd2, 0, 1))
    light = LIGHT / np.linalg.norm(LIGHT)
    half = light + np.array([0, 0, 1.0])
    half /= np.linalg.norm(half)
    gspec = np.clip(gdx * half[0] + gdy * half[1] + gnz * half[2], 0, 1) ** 90
    gfres = (1 - gnz) ** 2.2
    gedge = np.clip(GR * (1 - np.sqrt(gd2)) + 0.5, 0, 1)
    shell_rgb = np.array([0.75, 0.55, 1.0])
    globe_shell = gpu(
        (gfres * gedge * ginside)[..., None] * shell_rgb * 0.9
        + (gspec * gedge)[..., None] * 1.4
    )
    globe_body = gpu((ginside * gedge * (0.04 + 0.05 * gnz))[..., None] * shell_rgb)
    rim = np.exp(-(((np.sqrt(gd2) - 1) * GR / 1.4) ** 2))
    globe_shell += gpu(rim[..., None] * shell_rgb * 0.55)

    halo_kernel = gaussian_kernel(1.5, device)
    light_t = gpu(light)
    half_t = gpu(half)

    def glow(emission):
        return (
            0.3 * blur(emission, halo_kernel)
            + 0.5 * wide_blur(emission, 9.0, 4)
            + 0.55 * wide_blur(emission, 36.0, 8)
        )

    def fibre_state(s):
        """Per-fibre growth (0..1) and gain at time s."""
        grow = smoothstep((s - born) / GROW)
        h = float(
            smoothstep((s - HIGHLIGHT[0]) / 0.4)
            * (1 - smoothstep((s - HIGHLIGHT[1] + 0.5) / 0.5))
        )
        gain = np.full(n_fib, 1.0 - 0.78 * h)
        gain[chosen] = 1.0 + 1.8 * h
        return grow, gain, h

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)
        beta = float(turn_angle(s))
        grow, gain, h = fibre_state(s)
        world, stretch = project(points, beta)
        # A fibre through (or near) the projection pole is a circle through infinity:
        # drawn, it is a clipped straight line across the frame, so it fades out as it
        # nears infinity and fades back in as it returns.
        reach = np.log(stretch.max(1))
        far = 1 - smoothstep((reach - np.log(FAR[0])) / np.log(FAR[1] / FAR[0]))
        sx, sy, z = to_screen(world, s)
        radius = (
            FOCAL
            * TUBE
            * np.clip(stretch, 0.4, 2.5) ** STRETCH_POWER
            / np.maximum(z, 1e-3)
        )
        radius = np.minimum(radius, MAX_RADIUS)
        ok = (np.linalg.norm(world, axis=-1) < CLIP) & (z > NEAR)

        # Segments k -> k+1 (cyclic) of every fibre drawn so far.
        nxt = np.roll(np.arange(SAMPLES), -1)
        prv = np.roll(np.arange(SAMPLES), 1)
        drawn = (np.arange(SAMPLES)[None] + 1) / SAMPLES <= grow[:, None] + 1e-9
        near = (np.abs(sx) < 4 * WIDTH) & (np.abs(sy) < 4 * HEIGHT) & ok
        valid = near & near[:, nxt] & drawn & (far > 0.01)[:, None]
        f_idx, k_idx = np.nonzero(valid)
        k2 = nxt[k_idx]
        r = 0.5 * (radius[f_idx, k_idx] + radius[f_idx, k2])
        depth = 0.5 * (z[f_idx, k_idx] + z[f_idx, k2])
        # While highlighted, the two chosen fibres are painted over the others (still
        # in depth order between themselves, so their link reads).
        on_top = np.isin(f_idx, chosen) & (h > 0.02)
        order = np.argsort(-(depth - 1e3 * on_top), kind="stable")
        f_idx, k_idx, k2, r, depth = (v[order] for v in (f_idx, k_idx, k2, r, depth))
        # Each segment also knows its neighbours (k-1 and k+2) so a pixel can find the
        # nearest point of the local polyline: the tube stays seamless at the joints.
        k0, k3 = prv[k_idx], nxt[k2]
        has_prev = valid[f_idx, k0]
        has_next = valid[f_idx, k2]
        k0 = np.where(has_prev, k0, k_idx)
        k3 = np.where(has_next, k3, k2)

        # Pulse: one light running round every fibre at once (the Hopf flow), plus
        # a bright head on fibres still drawing themselves.
        flow = 2 * np.pi * 0.3 * s

        def pulse(k, f):
            p = (0.5 + 0.5 * np.cos(theta[k] - flow)) ** 8
            g = grow[f]
            head = np.exp(-((((k + 1) / SAMPLES - g) * SAMPLES / 7) ** 2)) * (g < 1)
            return p + 1.6 * head

        _, _, dist = camera(s)
        fog = np.clip(np.exp(-(depth - dist) / 6.0), 0.4, 1.1)
        table = np.zeros((len(order) + 1, 17), np.float32)
        for j, k in enumerate((k0, k_idx, k2, k3)):
            table[1:, 2 * j] = sx[f_idx, k]
            table[1:, 2 * j + 1] = sy[f_idx, k]
        table[1:, 8] = r
        table[1:, 9:12] = colour[f_idx]
        table[1:, 12] = fog * gain[f_idx] * far[f_idx]
        table[1:, 13], table[1:, 14] = pulse(k_idx, f_idx), pulse(k2, f_idx)
        table[1:, 15] = 0.6 + 0.6 * (gain[f_idx] > 1.01) * h
        table[1:, 16] = depth
        table[0, 16] = dist
        ax, ay = table[1:, 2], table[1:, 3]
        bx, by = table[1:, 4], table[1:, 5]

        ids = np.zeros((HEIGHT, WIDTH), np.float32)
        # Exactly the tube's width: a wider fringe would notch the segments painted
        # before it on the same tube.
        thick = np.clip(np.round(2 * r), 1, 400).astype(int).tolist()
        pa_i = np.round(np.stack([ax, ay], 1) * 4).astype(np.int64).tolist()
        pb_i = np.round(np.stack([bx, by], 1) * 4).astype(np.int64).tolist()
        for i in range(len(thick)):
            cv2.line(ids, pa_i[i], pb_i[i], float(i + 1), thick[i], cv2.LINE_8, 2)

        # Globe dots (CPU, in the crop box): base points on the tilted, turning globe.
        yaw, _, _ = camera(s)
        dots = np.zeros((2 * GBOX, 2 * GBOX, 3), np.float32)
        bx_, by_, bz_ = base[:, 0], base[:, 1], base[:, 2]
        c, sn = np.cos(yaw), np.sin(yaw)
        X, Z = c * bx_ + sn * by_, -sn * bx_ + c * by_
        ct, st = np.cos(GTILT), np.sin(GTILT)
        Y, Zt = ct * bz_ + st * Z, -st * bz_ + ct * Z  # Zt > 0: towards the viewer
        lit = np.clip((s - born) / 0.25, 0, 1)
        for i in np.argsort(Zt):
            if lit[i] <= 0:
                continue
            front = 0.35 + 0.65 * (Zt[i] > 0) * min(1.0, 0.5 + Zt[i])
            size = 4.2 + 2.5 * (gain[i] > 1.01) * h
            centre = (
                int(round((GBOX + GR * X[i]) * 4)),
                int(round((GBOX - GR * Y[i]) * 4)),
            )
            col = (colour[i] * 2.4 * lit[i] * front * gain[i]).tolist()
            cv2.circle(dots, centre, int(size * 4), col, -1, cv2.LINE_AA, 2)

        with torch.no_grad():
            ids_t = gpu(ids).view(-1)
            pix = torch.nonzero(ids_t > 0).squeeze(1)
            seg = gpu(table)[ids_t[pix].long()]
            px = (pix % WIDTH).float()
            py = torch.div(pix, WIDTH, rounding_mode="floor").float()
            rr, col = seg[:, 8], seg[:, 9:12]
            g, w_gain = seg[:, 12], seg[:, 15]
            best_d2 = torch.full_like(px, 1e12)
            dx = torch.zeros_like(px)
            dy = torch.zeros_like(px)
            pl = torch.zeros_like(px)
            for j in range(3):  # (k-1, k), (k, k+1), (k+1, k+2)
                a_x, a_y = seg[:, 2 * j], seg[:, 2 * j + 1]
                b_x, b_y = seg[:, 2 * j + 2], seg[:, 2 * j + 3]
                abx, aby = b_x - a_x, b_y - a_y
                tt = ((px - a_x) * abx + (py - a_y) * aby) / (
                    abx * abx + aby * aby + 1e-6
                )
                tt = tt.clamp(0, 1)
                ex, ey = px - (a_x + tt * abx), py - (a_y + tt * aby)
                d2 = ex * ex + ey * ey
                if j == 0:
                    pj = seg[:, 13]
                elif j == 1:
                    pj = seg[:, 13] + tt * (seg[:, 14] - seg[:, 13])
                else:
                    pj = seg[:, 14]
                better = d2 < best_d2
                best_d2 = torch.where(better, d2, best_d2)
                dx = torch.where(better, ex, dx)
                dy = torch.where(better, ey, dy)
                pl = torch.where(better, pj, pl)
            d = torch.sqrt(best_d2).clamp_min(1e-4)
            cover = (rr + 0.5 - d).clamp(0, 1)
            u = (d / rr.clamp_min(0.5)).clamp(0, 1)
            nx, ny = dx / d * u, dy / d * u
            nz = torch.sqrt((1 - u * u).clamp_min(0))
            ndh = (nx * half_t[0] + ny * half_t[1] + nz * half_t[2]).clamp_min(0)
            spec = ndh**70 + 0.12 * ndh**6
            spec = spec * ((rr - 2.0) / 3.0).clamp(0, 1)  # no glints on hairlines
            fres = (1 - nz) ** 2.5
            away = (-(dx * light_t[0] + dy * light_t[1]) / d).clamp_min(0)
            caustic = torch.exp(-(((u - 0.68) / 0.17) ** 2)) * away
            core = torch.exp(-((u / 0.42) ** 2))
            emit = (
                col
                * (
                    g
                    * (0.75 * fres + 0.55 * caustic + core * (0.10 + 0.95 * pl))
                    * cover
                )[:, None]
            )
            emit = (
                emit
                + ((0.9 * spec * w_gain + 0.45 * core * pl * pl) * g * cover)[:, None]
            )
            hl = (w_gain - 0.6) / 0.6  # 1 on the highlighted fibres
            emit = emit + col * (hl * (1.3 * core + 0.6 * fres) * cover)[:, None]
            body = col * (0.07 * g * cover)[:, None]
            focus = ((seg[:, 16] - dist).abs() / DOF_RANGE).clamp(0, 1) * DOF_MAX

            emission = torch.zeros(HEIGHT * WIDTH, 3, device=device)
            coverage = torch.zeros(HEIGHT * WIDTH, device=device)
            bodies = torch.zeros(HEIGHT * WIDTH, 3, device=device)
            emission[pix] = emit
            coverage[pix] = cover
            defocus = torch.full((HEIGHT * WIDTH,), DOF_EMPTY, device=device)
            defocus[pix] = focus * cover + DOF_EMPTY * (1 - cover)
            bodies[pix] = body
            emission = emission.view(HEIGHT, WIDTH, 3)
            coverage = coverage.view(HEIGHT, WIDTH, 1)
            bodies = bodies.view(HEIGHT, WIDTH, 3)
            defocus = defocus.view(HEIGHT, WIDTH, 1)

            # Depth of field: the scene (not the globe or the text) is blurred by how
            # far each tube is from the focal plane through the centre.
            scene = background * (1 - 0.8 * coverage) + bodies + emission
            scene = scene + defocus * (wide_blur(scene, DOF_SIGMA, 2) - scene)

            # Globe and labels fade in with the first dots.
            gal = float(smoothstep((s - 0.1) / 0.6))
            box = (slice(gy0, gy0 + 2 * GBOX), slice(gx0, gx0 + 2 * GBOX))
            globe = gal * (globe_shell + gpu(dots))
            emission[box] += globe
            scene[box] += globe + gal * globe_body
            label = (gal * 0.55) * globe_label[..., None] * text_rgb
            emission += label
            scene += label
            dim = torch.zeros(HEIGHT, WIDTH, 1, device=device)
            text = torch.zeros(HEIGHT, WIDTH, 1, device=device)
            for (t0, t1), (mask, shadow) in zip(TEXTS, captions):
                a = float(
                    smoothstep((s - t0) / 0.45) * (1 - smoothstep((s - t1) / 0.45))
                )
                if a > 0:
                    dim = torch.maximum(dim, (SHADOW * a) * shadow[..., None])
                    text += (0.75 * a) * mask[..., None]
            emission = emission * (1 - dim) + text * text_rgb
            image = scene * (1 - dim) + text * text_rgb + glow(emission)
            fade = 1 - float(smoothstep((s - (DURATION - FADE)) / FADE))
            return 255.0 * (1.0 - torch.exp(-EXPOSURE * image * fade))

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
    track = soundtrack(points, born, band, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def swell_curve(points, s):
    """How far the projected fibration spreads at times s: the mean over fibres of the
    largest stereographic stretch 1 / (1 - y2) (from the same closed forms)."""
    out = []
    for si in s:
        _, stretch = project(points[:, ::4], float(turn_angle(si)))
        out.append(np.log(np.clip(stretch.max(1), 1, 200)).mean())
    return np.array(out)


def soundtrack(points, born, band, rng):
    """
    Ambient, on the timeline of the picture (one-shot: circular=False everywhere,
    master(loop=False)). Lead: a soft choir holding chords, "u" for the low pedal and
    "o" for the chord tones. While the fibration builds, each latitude band (torus)
    that starts drawing adds one more choir voice to the home chord, so the chord
    thickens as the tori nest. The 4D turn walks the harmony I -> vi -> IV -> V sus4
    as the turn angle passes 1/4, 1/2 and 3/4 of the way, and lands on I add9 when the
    turn ends; the choir's low-pass opens with how far the fibres swell (the mean log
    stretch of the stereographic projection). The only accents are a few low bells,
    darkened by a low-pass: the first two linked rings, the finished fibration, the
    highlight, each chord change of the turn and the landing.
    """
    root = int(rng.choice(ROOTS))
    scale = Scale(root, "major")
    sr = audio.SAMPLE_RATE
    voices = audio.silence(DURATION)
    bells = audio.silence(DURATION)

    def hold(midi, start, end, velocity, vowel="o", position=0.0, attack=1.2):
        length = max(end - start, 0.4)
        sound = audio.choir(
            float(audio.midi_to_hz(midi)), length, velocity, attack, 2.5, vowel
        )
        audio.add(
            voices,
            sound * np.array([1 - 0.4 * position, 1 + 0.4 * position]),
            start,
            False,
        )

    def bell(midi, when, velocity, position=0.0):
        note = audio.bell(float(audio.midi_to_hz(midi)), velocity, length=5.0)
        audio.add(bells, audio.pan(note, position), when, circular=False)

    # Pedal: tonic and fifth, "u", for the whole piece.
    hold(scale.note(0), 0.0, DURATION - 2.0, 0.22, "u", 0.0, 1.0)
    hold(scale.note(4), 0.3, DURATION - 2.0, 0.14, "u", 0.0, 1.5)

    # Build: one more chord tone per band, as the band's first fibre appears.
    # The turn angle is eased: find when it passes each quarter.
    s_fine = np.linspace(TURN[0], TURN[1], 4001)
    beta = turn_angle(s_fine) / TURN_ANGLE
    turn_marks = [float(s_fine[np.argmax(beta >= q)]) for q in (0.25, 0.5, 0.75)]
    build_tones = [0, 2, 4, 7, 9, 11, 14]  # degrees: I, then 3rd, 5th, octave, 9th...
    band_start = sorted(
        {float(max(born[band == b].min(), 0.0)) for b in range(len(BANDS))}
    )
    end_build = turn_marks[0]
    for i, when in enumerate(band_start):
        degree = build_tones[i % len(build_tones)]
        hold(
            scale.note(degree),
            when,
            end_build,
            0.16 - 0.008 * i,
            "o",
            0.5 * np.sin(1.7 * i),
        )

    # The turn: vi -> IV -> V sus4, then home with an added ninth.
    changes = [(5, turn_marks[0], turn_marks[1]), (3, turn_marks[1], turn_marks[2])]
    changes.append((4, turn_marks[2], TURN[1]))
    for degree, start, end in changes:
        notes = scale.chord(degree, 3)
        if degree == 4:
            notes[1] = scale.note(degree + 3)  # sus4
        for j, midi in enumerate(notes):
            hold(midi, start - 0.3, end, 0.15, "o", 0.4 * (j - 1), 1.4)
    home = scale.chord(0, 3) + [scale.note(8)]
    for j, midi in enumerate(home):
        hold(midi, TURN[1] - 0.3, DURATION - 1.2, 0.15, "o", 0.35 * (j - 1.5), 1.6)

    # Low bells, the only accents.
    bell(scale.note(0), 0.05, 0.5, -0.2)
    bell(scale.note(4), 0.25, 0.32, 0.25)
    finished = float(BUILD[1] + GROW)
    bell(scale.note(0), finished, 0.55, 0.0)
    bell(scale.note(2), HIGHLIGHT[0] + 0.2, 0.38, -0.3)
    bell(scale.note(4), HIGHLIGHT[0] + 0.55, 0.34, 0.3)
    for (degree, start, _), position in zip(changes, (-0.25, 0.25, 0.0)):
        bell(scale.note(degree), start, 0.5, position)
    bell(scale.note(0), TURN[1], 0.6, 0.0)
    bell(scale.note(4), TURN[1] + 0.35, 0.34, 0.3)
    bells = audio.lowpass(bells, 1400.0, circular=False)

    # The choir opens with the swell of the projection.
    s = np.arange(len(voices)) / sr
    grid = np.linspace(0, DURATION, 121)
    curve = swell_curve(points, grid)
    curve = (curve - curve.min()) / max(np.ptp(curve), 1e-9)
    opening = np.interp(s, grid, curve)
    opening = 0.25 + 0.75 * np.maximum(opening, smoothstep(s / BUILD[1]) * 0.4)
    dark = audio.lowpass(voices, 500.0, circular=False)
    bright = audio.lowpass(voices, 2400.0, circular=False)
    track = dark * (1 - opening)[:, None] + bright * opening[:, None] + bells

    track = audio.highpass(track, 55.0, circular=False)
    track = audio.delay(track, 0.6, feedback=0.35, wet=0.18, circular=False)
    track = audio.reverb(track, rng, rt60=6.0, wet=0.45, tone=3200.0, circular=False)
    logger.info(
        f"Soundtrack: root {root}, bands at {[round(b, 2) for b in band_start]}, "
        f"turn marks {[round(m, 2) for m in turn_marks]}"
    )
    audio.fade(track, 0.0, FADE + 0.3)  # with the picture's fade to black
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
