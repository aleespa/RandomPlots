"""
The Heart in Your Coffee Cup

Shine a light into a cup and a bright curve appears on the bottom: the famous heart in
your coffee cup. Here the light is traced ray by ray inside a glass cup. Every ray
bounces off the curved wall, and where the reflected rays crowd together the light piles
up into a glowing line, a caustic.

With the lamp right on the rim, that line is an exact heart-shaped curve, a cardioid.
But in a real cup the light comes from far away, the Sun or a ceiling lamp, so watch the
lamp back away: the heart opens into a different curve, a nephroid ("kidney"), and that
is the one you really see in your coffee. The fainter curves inside are light that
bounced two and three times.

Listen: a soft vibraphone over a slow pad. A note each time the light crosses the cup,
the chords move as the lamp backs away, and they come home when the nephroid appears.

Made with Python, NumPy & PyTorch. Sound synthesized in NumPy.
#caustic #cardioid #optics #mathart #randomplots
"""

import gc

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

DURATION = 15.0
COVER_SECONDS = 5.36  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "There's a heart in your coffee cup"
HOOK_Y = 240
HOOK_COLOUR = "#f4f0e7"

# --- Timeline (s) ------------------------------------------------------------------
LIGHT_SPEED = 2.4  # cup radii per second: the light front in the opening
FRONT_START = 0.7  # cup radii the light has already travelled at frame 0
RISE = (0.0, 4.2)  # the camera rises from an oblique view to straight down
CARDIOID_DRAW = (3.6, 4.5)  # the exact cardioid traces itself over the caustic
TEXT_A = (3.7, 4.2, 6.7, 7.1)  # in, in, out, out
RECEDE = (7.0, 10.4)  # the lamp backs away from the rim to (nearly) infinity
NEPHROID_DRAW = (10.3, 11.2)
TEXT_B = (10.3, 10.8, 13.9, 14.3)
FALL = (11.6, 14.2)  # the camera tilts back down; the Sun swings round
END_FADE = 0.4

# --- The cup (world units: cup radius 1, floor z = 0) -------------------------------
WALL = 0.9  # wall height
RAYS = 6000
SEGMENTS = 4  # the light coming in, then three reflections
SEG_WEIGHT = (0.3, 1.0, 0.55, 0.3)
SAMPLES = 640  # points per chord
CHUNK = 1500  # rays per GPU batch
TEX = 1280  # floor texture, texels per side
EXTENT = 1.08  # it covers [-EXTENT, EXTENT]^2
BINS = 1024  # wall-glint histogram
FAR = 300.0  # the lamp's last distance (cup radii): sunlight, to the eye
PSI0 = -np.pi / 2  # the lamp sits on the near rim (bottom of the screen)
PSI_DRIFT = -0.14  # slow turn over the whole video, rad
SUN_TURN = 0.55  # extra turn while the camera tilts back down, rad

# --- Camera ------------------------------------------------------------------------
CAM_DIST = 6.0
FOCAL = 2340.0  # px: the floor's rim is 390 px across from straight above
CX, CY = WIDTH / 2, 1000.0
ELEV_START, ELEV_END = np.radians(46.0), np.radians(62.0)
AZIM_START, AZIM_END = 0.32, -0.30

# --- Look: gold light on deep blue-black glass -------------------------------------
GOLD = (1.0, 0.70, 0.36)  # RGB of the light; per-channel tone mapping whitens it
LIGHT_GAIN = 0.24
LIGHT_GAMMA = 1.75  # > 1: the caustics stand out from the wash
FLOOR_BASE = (0.012, 0.022, 0.050)
TABLE_TOP, TABLE_BOTTOM = (0.010, 0.016, 0.040), (0.003, 0.004, 0.010)
GLASS = (0.62, 0.74, 1.0)  # cool reflections on the glass
CURVE = (1.0, 0.93, 0.80)  # the exact curves, drawn over the light
TEXT = (1.0, 0.94, 0.84)  # display RGB
EXPOSURE = 1.15
GPU_WORKERS = 4

# --- Sound -------------------------------------------------------------------------
ROOTS = (50, 51, 53)  # D3, Eb3, F3


def eased(s, span):
    return float(smoothstep((s - span[0]) / (span[1] - span[0])))


def window(s, times):
    """0 -> 1 over times[0..1], 1 -> 0 over times[2..3]."""
    return eased(s, times[:2]) * (1 - eased(s, times[2:]))


def lamp_distance(s):
    """Distance of the lamp from the cup's centre: 1/d falls smoothly from 1 to 1/FAR."""
    inv = 1 - eased(s, RECEDE)
    return 1 / max(inv, 1 / FAR)


def lamp_angle(s):
    return PSI0 + PSI_DRIFT * s / DURATION + SUN_TURN * eased(s, FALL)


def front(s):
    """How far the light has travelled inside the cup (cup radii)."""
    return FRONT_START + LIGHT_SPEED * s


def camera(s):
    """Position, forward, right and up vectors of the camera at time s."""
    rise, fall = eased(s, RISE), eased(s, FALL)
    elev = ELEV_START + (np.pi / 2 - ELEV_START) * rise
    elev += (ELEV_END - np.pi / 2) * fall
    azim = AZIM_START * (1 - rise) + AZIM_END * fall
    target = np.array([0.0, 0.0, 0.0])
    pos = target + CAM_DIST * np.array(
        [np.cos(elev) * np.sin(azim), -np.cos(elev) * np.cos(azim), np.sin(elev)]
    )
    forward = (target - pos) / np.linalg.norm(target - pos)
    right = np.array([np.cos(azim), np.sin(azim), 0.0])
    up = np.cross(right, forward)
    return pos, forward, right, up


def rays(d, psi, q):
    """
    Rays from a lamp at distance d >= 1 in direction psi, spread evenly in angle over
    every direction that enters the cup (q in (-1, 1)). A ray enters at angle phi0 and,
    since a circular mirror keeps a chord's distance |b| from the centre, every chord
    after it has the same length 2 sqrt(1 - b^2) and turns by the same angle delta.
    Returns phi0, delta, chord (float64 arrays).
    """
    u = np.array([np.cos(psi), np.sin(psi)])
    lamp = d * u
    a_max = np.pi / 2 if d <= 1 + 1e-9 else np.arcsin(1 / d)
    a = q * a_max * (1 - 1e-6)
    dx = -u[0] * np.cos(a) + u[1] * np.sin(a)
    dy = -u[1] * np.cos(a) - u[0] * np.sin(a)
    b = lamp[0] * dy - lamp[1] * dx
    along = lamp[0] * dx + lamp[1] * dy
    mx, my = lamp[0] - along * dx, lamp[1] - along * dy  # closest point to the centre
    h = np.sqrt(np.clip(1 - b * b, 0, 1))
    phi0 = np.arctan2(my - h * dy, mx - h * dx)
    phi1 = np.arctan2(my + h * dy, mx + h * dx)
    delta = (phi1 - phi0 + np.pi) % (2 * np.pi) - np.pi
    return phi0, delta, 2 * h


def cardioid(psi, n):
    """The catacaustic of the unit circle for a source on it at angle psi: a cardioid
    with its cusp at the paraxial focus, a third of a radius from the centre, and its
    round end at the source (traced from the cusp)."""
    t = np.linspace(0, 2 * np.pi, n)
    z = -np.exp(1j * psi) * (2 / 3 * np.exp(1j * t) - np.exp(2j * t) / 3)
    return z


def nephroid(psi, n):
    """Half a nephroid: the catacaustic of the unit circle for parallel light coming
    from direction psi (cusp at the paraxial focus, half a radius from the centre)."""
    t = np.linspace(-np.pi / 2, np.pi / 2, n)
    t = np.concatenate([t[n // 2 :], t[: n // 2][::-1]])  # trace from the cusp out
    z = -np.exp(1j * psi) * (3 * np.exp(1j * t) - np.exp(3j * t)) / 4
    return z


def generate(settings: ImageProcessingSettings = None):
    """
    The catacaustic of a circular mirror, ray traced as gold light inside a glass cup,
    as a one-shot: a lamp on the rim makes a cardioid, then the lamp backs away to
    infinity and it opens into the nephroid of parallel light.

    Optics: RAYS rays leave the lamp (distance d, direction psi) evenly in angle over
    the directions that enter the cup (from outside they pass over the near rim). A
    circular mirror conserves the chord's distance |b| from the centre, so after the
    entry angle phi0 every chord has length 2 sqrt(1 - b^2) and turns by the same delta:
    the path is phi0, phi0 + delta, phi0 + 2 delta, ... in closed form. SEGMENTS chords
    (incoming + three reflections, weights SEG_WEIGHT) are sampled SAMPLES times each
    and binned on the GPU into a floor texture, weighted by length, so the texture is
    the irradiance on the floor: caustics are where it piles up, no envelope is ever
    computed. Where the rays hit the wall, a 1-D histogram lights the wall's base.

    Time: in the opening the light front runs at LIGHT_SPEED (a sample shows only when
    its path length is below front(s), the front itself glows), building the cardioid
    (lamp on the rim, d = 1) and then the 2- and 3-bounce curves; the exact cardioid
    -e^{i psi}(2/3 e^{it} - e^{2it}/3) traces itself over the light. RECEDE: 1/d
    falls smoothly from 1 to 1/FAR and the caustic opens into the half nephroid
    -e^{i psi}(3e^{it} - e^{3it})/4, which is then traced too. Meanwhile the camera
    rises from 46 degrees to straight down (RISE) and tilts back to 62 degrees at the
    end (FALL) while the lamp's direction psi swings by SUN_TURN.

    Render: per frame on the GPU (torch), pixel rays from a pinhole camera hit the floor
    (texture by grid_sample), the glass cylinder (front and back wall: Fresnel-like
    reflection, lip and base highlights, wall glints) and the lamp (a glowing bead);
    two-scale bloom, per-channel exponential tone mapping (gold whitens where bright),
    LaTeX text masks with a soft glow. All randomness (ray strata jitter, sample offsets)
    is drawn once from settings.rng.

    Sound: `soundtrack`, a pad bed with soft vibraphone accents on the same timeline.
    The posted soundtrack is `--seed 0` with the default audio seed (= --seed 0).
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    device = select_device()

    def gpu(a, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)

    q = -1 + 2 * (np.arange(RAYS) + rng.uniform(0.15, 0.85, RAYS)) / RAYS
    jitter = gpu(rng.uniform(0, 1, RAYS))
    steps = torch.arange(SAMPLES, device=device, dtype=torch.float32)
    texels_per_unit = TEX / (2 * EXTENT)
    norm = texels_per_unit**2 / RAYS  # density = irradiance (a fan gives 1 / (pi r))
    soft = gaussian_kernel(0.9, device)
    curve_kernel = gaussian_kernel(1.4, device)
    gold, glass, curve_col = gpu(GOLD), gpu(GLASS), gpu(CURVE)
    floor_base = gpu(FLOOR_BASE)
    text_col = gpu(TEXT)

    # Pixel offsets of the pinhole camera, and the table's gradient.
    py, px = torch.meshgrid(
        torch.arange(HEIGHT, device=device, dtype=torch.float32),
        torch.arange(WIDTH, device=device, dtype=torch.float32),
        indexing="ij",
    )
    ox_px, oy_px = (px - CX) / FOCAL, (py - CY) / FOCAL
    v = (py / (HEIGHT - 1))[..., None]
    table = gpu(TABLE_TOP) * (1 - v) + gpu(TABLE_BOTTOM) * v

    # Text: LaTeX masks and their glows, on the GPU, built once.
    def text_mask(tex, size):
        mask = gpu(latex_mask(tex, size))
        glow = F.pad(mask, (24, 24, 24, 24))
        glow = blur(glow[..., None], gaussian_kernel(9.0, device))[..., 0]
        return mask, glow

    text_a = [
        text_mask(r"$\mathrm{a\ lamp\ on\ the\ rim\ draws\ a\ cardioid}$", 54),
        text_mask(r"$r = \frac{2}{3}\,R\,(1 - \cos\theta)$", 58),
    ]
    text_b = [
        text_mask(r"$\mathrm{sunlight\ draws\ a\ nephroid}$", 54),
        text_mask(r"$z = \frac{R}{4}\,(3e^{it} - e^{3it})$", 58),
    ]

    def put(image, masks, top, alpha):
        if alpha <= 0:
            return
        y = top
        for mask, glow in masks:
            h, w = mask.shape
            x = int(CX - w / 2)
            gh, gw = glow.shape
            region = image[y - 24 : y - 24 + gh, x - 24 : x - 24 + gw]
            region += (0.35 * alpha) * glow[..., None] * gold
            region = image[y : y + h, x : x + w]
            a = alpha * mask[..., None]
            region.mul_(1 - a).add_(a * text_col)
            y += int(h * 1.45) + 10

    def floor_light(d, psi, reach):
        """Irradiance on the floor (TEX, TEX) and on the wall's base (BINS,)."""
        phi0, delta, chord = (gpu(a) for a in rays(d, psi, q))
        density = torch.zeros(TEX * TEX, device=device)
        glints = torch.zeros(BINS, device=device)
        travelling = reach < SEGMENTS * 2 + 0.5
        for c0 in range(0, RAYS, CHUNK):
            p0 = phi0[c0 : c0 + CHUNK, None]
            dl = delta[c0 : c0 + CHUNK, None]
            ch = chord[c0 : c0 + CHUNK, None]
            u = (steps[None, :] + jitter[c0 : c0 + CHUNK, None]) / SAMPLES
            for k in range(SEGMENTS):
                a0, a1 = p0 + k * dl, p0 + (k + 1) * dl
                x = torch.cos(a0) * (1 - u) + torch.cos(a1) * u
                y = torch.sin(a0) * (1 - u) + torch.sin(a1) * u
                w = (SEG_WEIGHT[k] * norm / SAMPLES) * ch * torch.ones_like(u)
                if travelling:
                    path = (k + u) * ch
                    ahead = reach - path
                    w = w * (ahead > 0) * (1 + 5.0 * torch.exp(-ahead.abs() / 0.05))
                ix = ((x + EXTENT) * texels_per_unit).long().clamp(0, TEX - 1)
                iy = ((y + EXTENT) * texels_per_unit).long().clamp(0, TEX - 1)
                density.index_add_(0, (iy * TEX + ix).reshape(-1), w.reshape(-1))
                # The light reaching the wall at the end of this chord.
                hit = (a1[:, 0] % (2 * np.pi)) / (2 * np.pi) * BINS
                power = torch.full_like(hit, SEG_WEIGHT[k] / RAYS)
                if travelling:
                    power = power * ((k + 1) * ch[:, 0] < reach)
                glints.index_add_(0, hit.long().clamp(0, BINS - 1), power)
        density = blur(density.view(TEX, TEX, 1), soft)[..., 0]
        kernel = gaussian_kernel(6.0, device).view(1, 1, -1)
        r = kernel.shape[-1] // 2
        glints = F.conv1d(F.pad(glints.view(1, 1, -1), (r, r), mode="circular"), kernel)
        return density, glints.view(-1) * BINS / (2 * np.pi)

    def curve_layer(z, progress):
        """An exact curve, traced up to `progress` (0..1), as a thin glowing line."""
        layer = torch.zeros(TEX, TEX, 1, device=device)
        n = max(2, int(len(z) * progress))
        z = z[:n]
        cx = gpu((z.real + EXTENT) * texels_per_unit - 0.5)
        cy = gpu((z.imag + EXTENT) * texels_per_unit - 0.5)
        tip = torch.linspace(0, 1, n, device=device)
        weight = 5.0 + 12.0 * torch.exp(-(1 - tip) * n / 120.0) * (progress < 1)
        splat(layer, cx, cy, weight[:, None])
        return blur(layer, curve_kernel)[..., 0]

    def render(frame):
        s = DURATION * frame / (FRAME_COUNT - 1)
        d, psi, reach = lamp_distance(s), lamp_angle(s), front(s)
        pos, fwd, right, up = camera(s)
        a_curve = window(s, (CARDIOID_DRAW[0], CARDIOID_DRAW[0] + 0.01) + TEXT_A[2:])
        b_curve = window(s, (NEPHROID_DRAW[0], NEPHROID_DRAW[0] + 0.01) + TEXT_B[2:])
        with torch.no_grad():
            density, glints = floor_light(d, psi, reach)
            overlay = torch.zeros(TEX, TEX, device=device)
            if a_curve > 0:
                progress = eased(s, CARDIOID_DRAW)
                overlay += a_curve * curve_layer(cardioid(psi, 3000), progress)
            if b_curve > 0:
                progress = eased(s, NEPHROID_DRAW)
                overlay += b_curve * curve_layer(nephroid(psi, 2400), progress)

            # Pixel rays.
            dx = fwd[0] + ox_px * right[0] - oy_px * up[0]
            dy = fwd[1] + ox_px * right[1] - oy_px * up[1]
            dz = fwd[2] + ox_px * right[2] - oy_px * up[2]
            norm_d = torch.sqrt(dx * dx + dy * dy + dz * dz)

            # The floor plane: inside the cup the light, outside the table.
            tf = -pos[2] / torch.clamp(dz, max=-1e-4)
            fx, fy = pos[0] + tf * dx, pos[1] + tf * dy
            rf = torch.sqrt(fx * fx + fy * fy)
            grid = torch.stack([fx / EXTENT, fy / EXTENT], -1)[None]
            planes = torch.stack([density, overlay])[None]
            sampled = F.grid_sample(planes, grid, align_corners=False)[0]
            inside = (rf < 1).float()[..., None]
            light = (
                (LIGHT_GAIN * sampled[0].clamp_min(0) ** LIGHT_GAMMA)[..., None]
                * gold
                * inside
            )
            curve = sampled[1][..., None] * curve_col * inside
            base = floor_base * (0.7 + 0.3 * torch.exp(-rf * rf))[..., None]
            # The table: the cup's light spills around its base; the lamp lights it.
            glow_mean = float(glints.mean())
            spill = 0.08 * glow_mean * torch.exp(-(rf - 1).clamp_min(0) / 0.18)
            lamp = np.array([d * np.cos(psi), d * np.sin(psi), 0.06 + 0.3 * (d - 1)])
            lamp[2] = min(lamp[2], 2.5)
            lx, ly = fx - lamp[0], fy - lamp[1]
            pool = lamp[2] / (lx * lx + ly * ly + lamp[2] ** 2) ** 1.5
            pool = 0.004 * pool * (1 - torch.exp(-(rf - 1).clamp_min(0) / 0.04))
            outside = table + (spill + pool)[..., None] * gold
            image = torch.where(inside > 0, base + light + curve, outside)

            # The glass wall: front (outer) and back (inner) surfaces, both seen.
            a = (dx * dx + dy * dy).clamp_min(1e-9)
            bq = 2 * (pos[0] * dx + pos[1] * dy)
            cq = pos[0] ** 2 + pos[1] ** 2 - 1
            disc = bq * bq - 4 * a * cq
            root = torch.sqrt(disc.clamp_min(0))
            emission = torch.zeros_like(image)
            for t, side in (
                ((-bq - root) / (2 * a), 0.55),
                ((-bq + root) / (2 * a), 1),
            ):
                t = torch.nan_to_num(t, nan=-1.0, posinf=-1.0, neginf=-1.0)
                z = pos[2] + t * dz
                valid = ((disc > 0) & (t > 0) & (z >= 0) & (z <= WALL)).float()
                t, z = t.clamp(0, 50), z.clamp(0, WALL)
                wx, wy = pos[0] + t * dx, pos[1] + t * dy
                cosi = (dx * wx + dy * wy).abs() / norm_d
                fres = 0.04 + 0.96 * (1 - cosi) ** 5
                phi = torch.atan2(wy, wx) % (2 * np.pi)
                g = glints[(phi / (2 * np.pi) * BINS).long().clamp(0, BINS - 1)]
                band = torch.exp(-z / 0.07) + 0.18 * torch.exp(-z / 0.4)
                lip = torch.exp(-(((WALL - z) / 0.018) ** 2))
                foot = torch.exp(-((z / 0.014) ** 2))
                shine = (0.2 * fres + 0.008 + 0.5 * lip + 0.2 * foot) * valid
                emission += shine[..., None] * glass
                emission += (side * 0.08 * g * band * valid)[..., None] * gold
                image = image * (1 - 0.12 * valid)[..., None]

            # The lamp: a glowing bead (while it is in front of the camera).
            rel = lamp - pos
            depth = rel @ fwd
            if depth > 0.1:
                sx = CX + FOCAL * (rel @ right) / depth
                sy = CY - FOCAL * (rel @ up) / depth
                r2 = (px - sx) ** 2 + (py - sy) ** 2
                bead = 3.0 * torch.exp(-r2 / (2 * 5.0**2))
                bead += 0.35 * torch.exp(-r2 / (2 * 30.0**2))
                emission += bead[..., None] * gpu((1.0, 0.9, 0.75))

            image = image + emission
            bright = light + curve + emission
            image = image + 0.45 * wide_blur(bright, 8.0, 4)
            image = image + 0.55 * wide_blur(bright, 40.0, 8)
            display = 1 - torch.exp(-EXPOSURE * image)

            put(display, text_a, 1520, window(s, TEXT_A))
            put(display, text_b, 1520, window(s, TEXT_B))
            fade = 1 - eased(s, (DURATION - END_FADE, DURATION))
            return (255 * fade) * display.clamp(0, 1)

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


def crossing(f, level, lo, hi):
    """First time in [lo, hi] at which the increasing/decreasing f(s) passes level."""
    s = np.linspace(lo, hi, 4001)
    values = np.array([f(x) for x in s])
    above = values >= level if values[-1] >= values[0] else values <= level
    return float(s[np.argmax(above)])


def soundtrack(rng):
    """
    Ambient: a slow pad bed (with a soft "u" choir pedal) under a soft vibraphone, on the
    picture's timeline. One-shot: circular=False everywhere, master(loop=False).

    Bed: I while the lamp sits on the rim; as the lamp backs away the chord steps
    through IV and ii as 1/d passes 2/3 and 1/3; V (sus4) while the nephroid is traced;
    home (I add9) as the camera tilts back, ringing out. The bed's low-pass opens with
    the light front and again as the lamp recedes.

    Vibraphone (low velocity, mid register): the lamp lights (frame 0); each time the
    light front has crossed the cup's diameter once more (front = 2, 4, 6: the light
    returns to the rim, a new caustic forms); two notes as the cardioid is traced; a
    falling note each time 1/d passes 3/4, 1/2, 1/4; two as the nephroid is traced; a
    soft arpeggio when the camera lands. Pan follows the lamp's direction on screen.
    """
    root = int(rng.choice(ROOTS))
    scale = Scale(root, "major")
    track = audio.silence(DURATION)
    n = len(track)
    s = np.arange(n) / audio.SAMPLE_RATE

    inv = lambda x: 1 / lamp_distance(x)  # noqa: E731
    step_iv = crossing(inv, 2 / 3, *RECEDE)
    step_ii = crossing(inv, 1 / 3, *RECEDE)
    sections = [
        (0.0, 0, 3),
        (step_iv, 3, 3),
        (step_ii, 1, 3),
        (NEPHROID_DRAW[0], 4, 3),
        (FALL[0] + 0.4, 0, 4),
    ]
    bed = audio.silence(DURATION)
    for i, (start, degree, size) in enumerate(sections):
        stop = sections[i + 1][0] if i + 1 < len(sections) else DURATION
        notes = scale.chord(degree, 3)
        if i == 3:
            notes[1] = scale.note(degree + 3)  # sus4
        if size == 4:
            notes.append(scale.note(degree + 8))  # add9
        length = stop - start + 0.6
        attack = 0.5 if start == 0 else 1.0
        lead_in = 0.0 if start == 0 else 0.3
        for j, midi in enumerate(notes):
            held = audio.pad(float(audio.midi_to_hz(midi)), length, 0.3, attack, 2.8)
            pos = 0.45 * (j - (len(notes) - 1) / 2) / max(1, (len(notes) - 1) / 2)
            audio.add(bed, audio.pan(held[:, 0], pos), start - lead_in, False)
        low = audio.pad(float(audio.midi_to_hz(notes[0] - 12)), length, 0.17, attack)
        audio.add(bed, low, start - lead_in, circular=False)
    opening = (
        0.25
        + 0.35 * smoothstep(s / 3.4)
        + 0.4 * smoothstep((s - RECEDE[0]) / (RECEDE[1] - RECEDE[0]))
    )
    dark = audio.lowpass(bed, 380.0, circular=False)
    bright = audio.lowpass(bed, 2200.0, circular=False)
    track += dark * (1 - opening)[:, None] + bright * opening[:, None]
    for degree in (0, 4):
        voice = audio.choir(
            scale.hz(degree), DURATION - 1.2, 0.12, attack=2.5, release=3.0, vowel="u"
        )
        audio.add(track, voice, 0.2, circular=False)

    def vib(degree, when, velocity, position=0.0, octave=1):
        note = audio.vibraphone(scale.hz(degree, octave), velocity, 5.0, 3.6)
        audio.add(track, audio.pan(note, position), when, circular=False)

    def lamp_pan(when):
        pos, fwd, right, _ = camera(when)
        d, psi = lamp_distance(when), lamp_angle(when)
        rel = np.array([d * np.cos(psi), d * np.sin(psi), 0.0]) - pos
        return float(np.clip(1.2 * (rel @ right) / max(rel @ fwd, 0.1), -0.6, 0.6))

    vib(0, 0.04, 0.32, lamp_pan(0.04))
    vib(4, 0.04, 0.2, lamp_pan(0.04), octave=0)
    for k, degree in ((1, 2), (2, 4), (3, 7)):
        when = (2 * k - FRONT_START) / LIGHT_SPEED
        vib(degree, when, 0.26 + 0.03 * k, 0.25 * (-1) ** k)
    vib(4, CARDIOID_DRAW[0], 0.3, -0.2)
    vib(2, CARDIOID_DRAW[0] + 0.55, 0.26, 0.2)
    for level, degree in ((3 / 4, 5), (1 / 2, 3), (1 / 4, 1)):
        when = crossing(inv, level, *RECEDE)
        vib(degree, when, 0.27, lamp_pan(when))
    vib(4, NEPHROID_DRAW[0], 0.3, 0.2)
    vib(7, NEPHROID_DRAW[0] + 0.55, 0.26, -0.2)
    land = FALL[0] + 0.4
    for j, degree in enumerate((0, 2, 4, 8)):
        vib(degree, land + 0.22 * j, 0.3 - 0.03 * j, -0.3 + 0.2 * j)
    vib(0, land, 0.3, 0.0, octave=0)

    track = audio.highpass(track, 70.0, circular=False)
    track = audio.delay(track, 0.42, feedback=0.35, wet=0.2, circular=False)
    track = audio.reverb(track, rng, rt60=5.0, wet=0.42, tone=3500.0, circular=False)
    logger.info(
        f"Soundtrack: root {root}, chord steps at {step_iv:.2f} and {step_ii:.2f} s"
    )
    track *= (1 - smoothstep((s - (DURATION - 1.2)) / 1.2))[:, None]  # with the picture
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
