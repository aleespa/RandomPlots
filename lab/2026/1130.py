"""
Why DNA Coils

A closed ribbon of light starts as a flat ring twisted four times. Within a
second it buckles into a coil, and the twist drains away into the coils. Watch the
numbers at the bottom: twist plus writhe always add up to exactly 4.

This is Călugăreanu's theorem. For any closed ribbon, Lk = Tw + Wr: the linking
number (how many times the two edges wind round each other) is a whole number
that cannot change unless you cut the ribbon. Twist is how much the ribbon turns
about its own centre line; writhe is how much that centre line coils in space.
Either can change, but only by trading with the other.

That is why a circular DNA molecule with too much twist supercoils into
plectonemes, and why a twisted phone cord or garden hose curls up on itself.

Listen: the twist and the writhe each have their own chord, and they crossfade
exactly as the two numbers trade. A harp note sounds each time the writhe
passes a half-turn: rising fast as the ring snaps into a coil, falling slowly
as it unwinds.

Made with Python, NumPy, Numba & PyTorch. Sound synthesized in NumPy.
#dnasupercoiling #differentialgeometry #mathart #generativeart #randomplots
"""

import gc

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from numba import njit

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
HOOK = "Why twisted cords coil up"
HOOK_Y = 150
HOOK_COLOUR = "#f4f0e7"

DURATION = 17.0  # seconds, a loop
FRAME_COUNT = frame_count(DURATION)

# --- Topology -----------------------------------------------------------------------
LINKING = 4  # Lk: full turns the two edges make round each other, fixed forever

# --- Geometry (world px; x is the long axis, drawn vertically) ----------------------
RING = 380.0  # radius of the flat ring
LONG, SHORT = 500.0, 76.0  # half-length and half-width of the fully coiled loop
CROSSINGS = 7.25  # half-turns of the two arms round each other when fully coiled
HALF_WIDTH = 38.0  # ribbon half-width
SAMPLES = 8192  # points along the centre line
WRITHE_STRIDE = 16  # subsampling for the (only approximate) writhe integral
CENTRE = (WIDTH / 2, 755.0)
TILT = 0.32  # rad, camera pitch about the screen's horizontal axis
FOCAL = 2600.0  # px, perspective

# --- Timing (fractions of the loop) -------------------------------------------------
COIL = (0.0, 0.08)  # ring -> coil: a sudden buckle in the first 1.4 s
UNCOIL = (0.60, 0.90)  # coil -> ring: a slow unwinding
FLASH = 0.9  # extra light while the ring snaps into the coil
EXPLORE = (0.13, 0.25, 0.44, 0.57)  # the camera's tour: in from..to, out from..to
ZOOM = 2.1  # magnification at the closest point of the dolly
PAN = 0.6  # the tour glides between +-PAN * LONG along the coil
EXPLORE_TILT = 0.22  # rad of extra pitch while close, looking along the helix
SCRIM = 0.85  # darkening behind the equations (matters while the braid is close)
SCRIM_Y = (1235, 1285, 1575, 1640)  # px: fade in, full, full, fade out

# --- Look ---------------------------------------------------------------------------
BACKGROUND = "#030208"
HAZE = "#0b0720"  # faint coloured air behind the ribbon
HAZE_RADIUS = (460.0, 760.0)  # px, the haze's half-axes
VIGNETTE = 0.55  # brightness left in the corners
FILM = ("#6a14c0", "#ec2f95", "#ff7350", "#ffc86b", "#6fe8d2", "#2f6fe8", "#2a1a8c")
FILM_SPREAD = 0.22  # how much the film colour also shifts across the ribbon
KEY_LIGHT = (0.55, -0.45, 0.70)  # view coordinates: from the upper left, in front
AMBIENT = 0.3  # diffuse light on a ribbon turned away from the key
SHEEN, SHEEN_POWER = 1.3, 300.0  # silk's anisotropic highlight (Kajiya-Kay)
SHEEN_COLOUR = "#fff4e6"
SHEEN_FACE = 6.0  # the sheen also needs the surface turned towards the light
OCCLUDED = 0.22  # light left in a thread hidden behind the front surface
OCCLUSION_DEPTH = 22.0  # px of depth over which a thread goes behind
SHIMMER = 0.9  # pulses of light running along the threads
PULSES, PULSE_CYCLES = 5, 3  # pulses round the loop; times each passes a point
PULSE_SHARPNESS = 10.0
BREATH_TILT, BREATH_ROLL = 0.07, 0.035  # rad, the camera's slow drift
THREAD_LIGHT = 22.0  # total light of all threads at one point of the ribbon
FOCUS_SOFTNESS = 140.0  # px of depth over which a thread passes out of focus
DEFOCUS = 3.2  # px, blur of the far side
THREADS = 64  # silk threads across the ribbon
FUZZ = 2.0  # px, threads' spread off the ribbon's surface
EDGE_GAIN = 2.2  # the two edges (whose linking number is LINKING) shine brighter
DEPTH_FALLOFF = 900.0  # px: light fades with depth
EXPOSURE, GAMMA = 1.3, 0.8
SOFT = 0.6
GLOWS = ((5.0, 2, 0.22), (28.0, 6, 0.12), (110.0, 12, 0.07))  # (sigma px, shrink, gain)

# --- Sound (ambient) ----------------------------------------------------------------
SOUNDS = {"piano": audio.piano, "rhodes": audio.rhodes, "harp": audio.pluck}
SOUND = "harp"  # lead voice; an --audio-only tag naming a key of SOUNDS overrides it
ROOTS = range(50, 54)  # the key's root, MIDI (D to F)
MODE = "lydian"
WRITHE_NOTES = (4, 6, 8, 10)  # scale degrees struck as writhe passes 0.5 .. 3.5
SNAP_SWELL = 2.2  # s of low swell rising into the buckle (wraps round the seam)

# --- On-screen maths (LaTeX): words, live numbers, then the two integrals ------------
TEXT_COLOUR, TWIST_COLOUR, WRITHE_COLOUR = "#f4f0e7", "#ffc86b", "#7ff0d8"
COLUMNS = (190, 350, 530, 705, 885)  # x centres: Lk, =, Tw, +, Wr
WORDS_Y, WORDS_SIZE = 1296, 36
NUMBERS_Y, NUMBERS_SIZE = 1346, 66
INTEGRALS_Y, INTEGRALS_SIZE = 1458, 36
INTEGRAL_X = (285, 795)  # x centres of the twist and writhe integrals
DIM = 0.4  # opacity of an integral whose quantity is ~0
TWIST_TEX = (
    r"$\mathrm{Tw} = \frac{1}{2\pi}\int_0^L (\mathbf{T}\times\mathbf{V})"
    r"\cdot\mathbf{V}^{\prime}\,ds$"
)
WRITHE_TEX = (
    r"$\mathrm{Wr} = \frac{1}{4\pi}\int_0^L\!\!\int_0^L "
    r"\frac{(\mathbf{T}\times\mathbf{T}^{\prime})\cdot(\mathbf{X}-\mathbf{X}^{\prime})}"
    r"{|\mathbf{X}-\mathbf{X}^{\prime}|^{3}}\,ds\,ds^{\prime}$"
)


def coil_amount(t):
    """lambda(t) in [0, 1]: 0 is the flat ring, 1 the full coil. Periodic in t."""
    up = smoothstep((t - COIL[0]) / (COIL[1] - COIL[0]))
    down = smoothstep((t - UNCOIL[0]) / (UNCOIL[1] - UNCOIL[0]))
    return float(up - down)


def snap_light(t):
    """1 + a flash peaking halfway through the buckle, 1 elsewhere."""
    x = np.clip((t - COIL[0]) / (COIL[1] - COIL[0]), 0.0, 1.0)
    return float(1.0 + FLASH * (4 * x * (1 - x)) ** 2)


def spin(t):
    """Turns about the long axis: one whole turn while coiled, face-on as a ring."""
    a, b = COIL[0] + 0.04, UNCOIL[1] - 0.1
    return float(2 * np.pi * smoothstep((t - a) / (b - a)))


def centre_line(lam: float, n: int = SAMPLES) -> np.ndarray:
    """
    (n, 3) points of the closed centre line at coil amount lam. An oval in the
    (x, y) plane, stretched from the ring to a long thin loop, then twisted about
    its long axis by an angle proportional to x: the two arms wind round each
    other like a plectoneme. The twist map is a diffeomorphism of space, so the
    line never passes through itself and its writhe changes continuously.
    """
    s = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    stretch = smoothstep(lam / 0.55)
    a = RING + (LONG - RING) * stretch
    b = RING + (SHORT - RING) * stretch
    x, y = a * np.cos(s), b * np.sin(s)
    angle = -0.5 * np.pi * CROSSINGS * smoothstep((lam - 0.2) / 0.8) * (x / a)
    return np.stack([x, y * np.cos(angle), y * np.sin(angle)], 1)


@njit(cache=True, nogil=True)
def _transport(points):
    """
    Unit tangents, a parallel-transported (Bishop) normal U along the closed
    curve, arclength at each point, total length and the holonomy angle phi:
    transporting U once round the loop turns it by phi about the tangent.
    """
    n = points.shape[0]
    tangent = np.empty_like(points)
    arc = np.empty(n)
    total = 0.0
    for i in range(n):
        j = (i + 1) % n
        k = (i - 1) % n
        d = points[j] - points[k]
        tangent[i] = d / np.sqrt(np.sum(d * d))
        arc[i] = total
        e = points[j] - points[i]
        total += np.sqrt(np.sum(e * e))
    u = np.empty_like(points)
    t0 = tangent[0]
    seed = np.array([0.0, 0.0, 1.0])
    if abs(np.sum(seed * t0)) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    u0 = seed - np.sum(seed * t0) * t0
    u[0] = u0 / np.sqrt(np.sum(u0 * u0))
    current = u[0].copy()
    for i in range(1, n + 1):
        a = tangent[i - 1]
        b = tangent[i % n]
        axis = np.cross(a, b)
        c = np.sum(a * b)
        # Rodrigues rotation taking a to b, applied to current
        current = (
            current * c
            + np.cross(axis, current)
            + axis * np.sum(axis * current) / (1.0 + c)
        )
        current -= np.sum(current * b) * b
        current /= np.sqrt(np.sum(current * current))
        if i < n:
            u[i] = current
    phi = np.arctan2(np.sum(np.cross(u[0], current) * t0), np.sum(u[0] * current))
    return tangent, u, arc, total, phi


@njit(cache=True, nogil=True)
def _writhe(points):
    """Gauss double integral of a closed polygon, on segment midpoints."""
    n = points.shape[0]
    mid = np.empty_like(points)
    seg = np.empty_like(points)
    for i in range(n):
        j = (i + 1) % n
        mid[i] = 0.5 * (points[i] + points[j])
        seg[i] = points[j] - points[i]
    total = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            r = mid[i] - mid[j]
            dist = np.sqrt(np.sum(r * r))
            total += np.sum(np.cross(seg[i], seg[j]) * r) / dist**3
    return 2.0 * total / (4.0 * np.pi)


@njit(cache=True, nogil=True)
def linking(curve_a, curve_b):
    """Gauss linking integral of two closed polygons (for checking)."""
    n, m = curve_a.shape[0], curve_b.shape[0]
    total = 0.0
    for i in range(n):
        ma = 0.5 * (curve_a[i] + curve_a[(i + 1) % n])
        da = curve_a[(i + 1) % n] - curve_a[i]
        for j in range(m):
            mb = 0.5 * (curve_b[j] + curve_b[(j + 1) % m])
            db = curve_b[(j + 1) % m] - curve_b[j]
            r = ma - mb
            dist = np.sqrt(np.sum(r * r))
            total += np.sum(np.cross(da, db) * r) / dist**3
    return total / (4.0 * np.pi)


def ribbon(lam: float, n: int = SAMPLES):
    """
    The relaxed ribbon at coil amount lam: centre line X, tangent T, ribbon
    direction V (unit, normal to T), and its twist Tw and writhe Wr = LINKING - Tw.

    V turns about T at a constant rate relative to the parallel-transported
    normal U, by a total angle 2 pi Tw. V closes up only if 2 pi Tw = -phi
    (mod 2 pi), phi the holonomy of U; of those values we take the one with
    Tw + Wr = LINKING, using a coarse writhe integral only to pick the branch.
    """
    points = centre_line(lam, n)
    tangent, u, arc, length, phi = _transport(points)
    wr_estimate = _writhe(points[::WRITHE_STRIDE])
    k = np.round((2 * np.pi * (LINKING - wr_estimate) + phi) / (2 * np.pi))
    theta_total = -phi + 2 * np.pi * k
    theta = theta_total * arc / length
    binormal = np.cross(tangent, u)
    v = np.cos(theta)[:, None] * u + np.sin(theta)[:, None] * binormal
    twist = theta_total / (2 * np.pi)
    return points, tangent, v, twist, LINKING - twist, wr_estimate


def camera(points, angle, tilt=TILT, roll=0.0):
    """
    World -> view coordinates (screen up, screen right, towards the viewer):
    spin about the long axis by `angle`, pitch by `tilt`, roll by `roll`.
    """
    c, s = np.cos(angle), np.sin(angle)
    x = points[..., 0]
    y = c * points[..., 1] - s * points[..., 2]
    z = s * points[..., 1] + c * points[..., 2]
    ct, st = np.cos(tilt), np.sin(tilt)
    up, depth = x * ct - z * st, x * st + z * ct
    cr, sr = np.cos(roll), np.sin(roll)
    return np.stack([cr * up - sr * y, sr * up + cr * y, depth], -1)


def backdrop(device) -> torch.Tensor:
    """(H, W, 3) RGB: near-black, a soft haze of HAZE behind the ribbon, a vignette."""
    y, x = torch.meshgrid(
        torch.arange(HEIGHT, device=device, dtype=torch.float32),
        torch.arange(WIDTH, device=device, dtype=torch.float32),
        indexing="ij",
    )
    r2 = ((x - CENTRE[0]) / HAZE_RADIUS[0]) ** 2 + (
        (y - CENTRE[1]) / HAZE_RADIUS[1]
    ) ** 2
    haze = torch.exp(-r2)[..., None]
    corner = ((x / WIDTH - 0.5) ** 2 + (y / HEIGHT - 0.5) ** 2) / 0.5
    vignette = (1 - (1 - VIGNETTE) * corner.clamp(0, 1) ** 1.5)[..., None]

    def rgb(colour):
        return torch.tensor(palette_lut([colour, colour], 2)[0], device=device)

    base, tint = rgb(BACKGROUND), rgb(HAZE)
    return (base + (tint - base) * haze) * vignette


def explore(t):
    """The close-up tour: (closeness in [0, 1], world x the camera looks at)."""
    a, b, c, d = EXPLORE
    close = float(smoothstep((t - a) / (b - a)) - smoothstep((t - c) / (d - c)))
    glide = float(smoothstep((t - a) / (d - a)))
    return close, PAN * LONG * (1 - 2 * glide) * close


def breathing(t):
    """The camera's slow hand-held drift: (tilt, roll), whole cycles per loop."""
    tilt = TILT + BREATH_TILT * np.sin(2 * np.pi * t)
    roll = BREATH_ROLL * np.sin(2 * np.pi * 2 * t + 1.0)
    return tilt, roll


def shares(points: int = 340):
    """Tw / LINKING and the camera's closeness at `points` times round the loop."""
    t = np.arange(points) / points
    twist = np.array([ribbon(coil_amount(x), 1024)[3] for x in t])
    close = np.array([explore(x)[0] for x in t])
    return t, np.clip(twist / LINKING, 0, 1), close


def envelope(t, values, n):
    """A loop-periodic control curve sampled at n audio samples."""
    u = np.arange(n) / n
    return np.interp(u, np.r_[t, 1.0], np.r_[values, values[0]])


def writhe_crossings(t, twist_share):
    """(time in s, level k, rising?) where Wr = LINKING (1 - share) passes k + 1/2."""
    wr = LINKING * (1 - twist_share)
    events = []
    for i in range(len(t)):
        a, b = wr[i], wr[(i + 1) % len(t)]
        for k in range(LINKING):
            level = k + 0.5
            if (a - level) * (b - level) < 0:
                f = (level - a) / (b - a)
                events.append(((t[i] + f / len(t)) * DURATION, k, b > a))
    return events


def soundtrack(sound_name, rng):
    """
    Ambient loop where the harmony follows Lk = Tw + Wr.

    Two sustained beds play the whole loop: the twist chord (scale chord I,
    warm pad + bass) and the writhe chord (II of the lydian mode, a choir on
    "oo" + pad). Their gains are sqrt(Tw/4) and sqrt(Wr/4): an equal-power
    crossfade, so the total stays constant as the sum does. A lead note
    (SOUNDS[sound_name]) sounds each time the writhe passes a half-integer,
    pitched by the level: a fast rising arpeggio on the snap, slow falling
    notes on the unwind. A low swell rises through the final rest into the
    rising arpeggio, and a deep chord lands just after its top note; a soft choir opens with the
    camera's closeness. Delay on the accents, a long room, all circular.
    The posted track is the harp, --seed 0 (audio seed 0).
    """
    voice = SOUNDS[sound_name]
    scale = Scale(int(rng.choice(ROOTS)), MODE)
    n = len(audio.silence(DURATION))
    t, twist_share, close = shares()
    g_twist = np.sqrt(envelope(t, twist_share, n))[:, None]
    g_writhe = np.sqrt(envelope(t, 1 - twist_share, n))[:, None]
    g_close = envelope(t, close, n)[:, None]

    def held(make, notes, velocity, **kwargs):
        bed = audio.silence(DURATION)
        for note in notes:
            hz = float(audio.midi_to_hz(note))
            audio.add(
                bed,
                make(hz, DURATION, velocity, attack=3.0, release=3.0, **kwargs),
                0.0,
            )
        return bed

    twist_chord = scale.chord(0, 4)
    writhe_chord = scale.chord(1, 4)
    twist_bed = held(audio.pad, twist_chord, 0.22, brightness=0.3)
    twist_bed += held(audio.pad, [scale.note(0, -1)], 0.35, brightness=0.2)
    writhe_bed = held(audio.choir, writhe_chord, 0.16, vowel="u")
    writhe_bed += held(
        audio.pad, writhe_chord[:2] + [scale.note(1, -1)], 0.16, brightness=0.25
    )
    tour = held(audio.choir, scale.chord(1, 3, 1), 0.07, vowel="o")
    track = twist_bed * g_twist + writhe_bed * g_writhe + tour * g_close

    accents = audio.silence(DURATION)
    events = writhe_crossings(t, twist_share)
    for when, k, rising in events:
        degree = WRITHE_NOTES[k]
        velocity = 0.42 if rising else 0.5
        side = -0.35 + 0.7 * k / (LINKING - 1)
        audio.add(accents, audio.pan(voice(scale.hz(degree), velocity), side), when)

    rises = [w for w, _, up in events if up]
    snap = max(rises) + 0.18  # the chord lands as the coil locks in
    for note in (scale.note(0, -1), scale.note(4, -1), scale.note(0)):
        hz = float(audio.midi_to_hz(note))
        audio.add(accents, audio.pan(voice(hz, 0.55), 0.0), snap)
        swell = audio.strings(hz, SNAP_SWELL, 0.12, attack=SNAP_SWELL, release=0.8)
        audio.add(track, swell, min(rises) - SNAP_SWELL)

    accents = audio.delay(accents, 0.43, feedback=0.4, wet=0.28)
    track = audio.lowpass(track + accents, 6000.0)
    track = audio.reverb(track, rng, rt60=5.5, wet=0.42, tone=3500.0)
    logger.info(
        f"Soundtrack: {sound_name}, {MODE} on MIDI {scale.root}, "
        f"{len(events)} writhe notes at " + ", ".join(f"{w:.2f}s" for w, _, _ in events)
    )
    return audio.master(track)


def generate(settings: ImageProcessingSettings = None):
    """
    Călugăreanu's theorem Lk = Tw + Wr on a closed ribbon, a loop.

    The centre line (`centre_line`) morphs with lambda(t) from a flat ring of
    radius RING to a plectoneme: a long thin oval whose two arms are wound
    round each other CROSSINGS half-turns by rotating space about the long axis
    through an angle proportional to x (an ambient isotopy, so no self-crossing).
    For each frame the ribbon direction V is built from a parallel-transported
    (Bishop) frame, computed with Numba, turned at a uniform rate so that the
    ribbon closes with linking number LINKING: the relaxed ribbon, all of whose
    twist is spread evenly. The twist Tw = theta_total / 2 pi is exact; the
    writhe shown is LINKING - Tw (a direct Gauss integral on a coarse polygon
    only selects the branch of theta_total).

    Rendering (torch, GPU when available): THREADS silk threads X + u V w + fuzz
    across the ribbon, SAMPLES points each, are perspective-projected and
    splatted. Colour is a thin-film palette indexed by how squarely the ribbon
    faces the camera (|(T x V) . view|), so the twist shows as bands, shaded
    by a KEY_LIGHT (two-sided Lambert) plus a silk sheen (Kajiya-Kay on the
    thread direction T, narrowed by |N . H|). A z-buffer (scatter_reduce amax,
    dilated) dims threads behind the front surface; light pulses run along the
    fibres (whole cycles per loop); the edges are brighter; light falls off
    with depth and the far side is defocused. Three-scale bloom, exponential
    tone mapping, over a faint haze and vignette (`backdrop`). The camera
    pitches by TILT, drifts slowly (`breathing`) and spins one turn about the
    long axis while the ribbon is coiled. While coiled it also tours the braid
    (`explore`): a dolly in to ZOOM with true perspective, gliding along the
    long axis and pitching to look along the helix, then back out; thread
    light scales with magnification and a scrim keeps the maths legible. Lambda and the spin are periodic in t, so
    the loop closes. The ribbon buckles within the first COIL[1] of the loop,
    with a flash (`snap_light`), and unwinds slowly. Below it, in LaTeX:
    Lk = Tw + Wr with live values, and the twist and writhe integrals, each
    brighter the larger its share of LINKING.
    `settings.rng` only sets the threads' fuzz and brightness.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    device = select_device()
    f32 = dict(device=device, dtype=torch.float32)

    offsets = np.linspace(-1.0, 1.0, THREADS)
    fuzz = rng.normal(0.0, FUZZ, THREADS)
    gain = rng.uniform(0.6, 1.0, THREADS)
    gain[[0, -1]] = EDGE_GAIN
    offsets_t = torch.tensor(offsets, **f32)[:, None, None]
    fuzz_t = torch.tensor(fuzz, **f32)[:, None, None]
    gain_t = torch.tensor(gain, **f32)[:, None]
    lut = torch.tensor(palette_lut(FILM, 512), **f32)
    background = backdrop(device)
    key = torch.tensor(KEY_LIGHT, **f32)
    key = key / key.norm()
    halfway = key + torch.tensor((0.0, 0.0, 1.0), **f32)
    halfway = halfway / halfway.norm()  # Blinn's half vector for a distant viewer
    sheen_rgb = torch.tensor(palette_lut([SHEEN_COLOUR, SHEEN_COLOUR], 2)[0], **f32)
    along = torch.arange(SAMPLES, **f32)[None] / SAMPLES  # 0..1 round the loop
    pulse_phase = torch.tensor(rng.uniform(0, 0.15, THREADS), **f32)[:, None]
    zbuffer = torch.empty(HEIGHT * WIDTH, **f32)
    rows = torch.arange(HEIGHT, **f32)
    a, b, c, d = SCRIM_Y
    band = torch.clamp((rows - a) / (b - a), 0, 1) * torch.clamp(
        (d - rows) / (d - c), 0, 1
    )
    scrim = (1 - SCRIM * band * band * (3 - 2 * band))[:, None, None]
    soft = gaussian_kernel(SOFT, device)
    defocus = gaussian_kernel(DEFOCUS, device)
    sharp = torch.zeros(HEIGHT, WIDTH, 3, **f32)
    far = torch.zeros(HEIGHT, WIDTH, 3, **f32)
    across = torch.tensor(0.5 + 0.5 * offsets, **f32)[:, None]  # 0..1 across the ribbon

    def rgb(colour):
        return torch.tensor(palette_lut([colour, colour], 2)[0], **f32)

    def mask_of(tex, size):
        return torch.tensor(latex_mask(tex, size), **f32)

    cream, gold, teal = rgb(TEXT_COLOUR), rgb(TWIST_COLOUR), rgb(WRITHE_COLOUR)
    words = [
        (mask_of(r"$\mathrm{linking}$", WORDS_SIZE), COLUMNS[0], cream, False),
        (mask_of(r"$\mathrm{twist}$", WORDS_SIZE), COLUMNS[2], gold, False),
        (mask_of(r"$\mathrm{writhe}$", WORDS_SIZE), COLUMNS[4], teal, False),
        (mask_of(rf"${LINKING}$", NUMBERS_SIZE), COLUMNS[0], cream, True),
        (mask_of(r"$=$", NUMBERS_SIZE), COLUMNS[1], cream, True),
        (mask_of(r"$+$", NUMBERS_SIZE), COLUMNS[3], cream, True),
    ]
    integrals = (
        mask_of(TWIST_TEX, INTEGRALS_SIZE),
        mask_of(WRITHE_TEX, INTEGRALS_SIZE),
    )
    numbers = {}

    def number(value):
        key = f"{value:.1f}"
        if key not in numbers:
            numbers[key] = mask_of(rf"${key}$", NUMBERS_SIZE)
        return numbers[key]

    def blit(image, mask, x_centre, top, colour, alpha=1.0, middle=None):
        """Composite a mask, centred at x_centre; vertically centred on `middle` if given."""
        h, w = mask.shape
        if middle is not None:
            top = middle - h // 2
        x0 = x_centre - w // 2
        a = alpha * mask[..., None]
        region = image[top : top + h, x0 : x0 + w]
        region.mul_(1 - a).add_(a * colour)

    def draw_maths(image, tw, wr):
        row = NUMBERS_Y + NUMBERS_SIZE // 2
        for mask, x, colour, big in words:
            if big:
                blit(image, mask, x, 0, colour, middle=row)
            else:
                blit(image, mask, x, WORDS_Y, colour, 0.8)
        blit(image, number(round(tw, 1) + 0.0), COLUMNS[2], 0, gold, middle=row)
        blit(image, number(round(wr, 1) + 0.0), COLUMNS[4], 0, teal, middle=row)
        for mask, x, colour, share in zip(
            integrals, INTEGRAL_X, (gold, teal), (tw, wr)
        ):
            share = float(np.clip(share / LINKING, 0, 1))
            blit(image, mask, x, INTEGRALS_Y, colour, DIM + (1 - DIM) * share)

    def render(frame):
        t = frame / FRAME_COUNT
        lam = coil_amount(t)
        points, tangent, v, tw, wr, _ = ribbon(lam)
        normal = np.cross(tangent, v)
        close, target = explore(t)
        tilt, roll = breathing(t)
        view = (spin(t), tilt + EXPLORE_TILT * close, roll)
        # Dolly: the camera moves to FOCAL / zoom from the point it looks at.
        distance = FOCAL / (1 + (ZOOM - 1) * close)
        aim = torch.tensor(camera(np.array([target, 0.0, 0.0]), *view), **f32)
        X = torch.tensor(camera(points, *view), **f32)
        T = torch.tensor(camera(tangent, *view), **f32)
        V = torch.tensor(camera(v, *view), **f32)
        N = torch.tensor(camera(normal, *view), **f32)
        P = X[None] + HALF_WIDTH * offsets_t * V[None] + fuzz_t * N[None] - aim
        scale = FOCAL / (distance - P[..., 2])
        sx = CENTRE[0] + P[..., 1] * scale
        sy = CENTRE[1] - P[..., 0] * scale

        # Colour: thin film by viewing angle, shaded by a key light, plus silk sheen.
        facing = N[:, 2].abs() ** 0.8
        film = (1 - FILM_SPREAD) * facing[None] + FILM_SPREAD * across
        colour = lut[(film.clamp(0, 1) * 511).long()]
        diffuse = AMBIENT + (1 - AMBIENT) * (N @ key).abs()
        sheen = (1 - (T @ halfway) ** 2).clamp_min(0) ** (SHEEN_POWER / 2)
        sheen = sheen * (N @ halfway).abs() ** SHEEN_FACE
        colour = (
            colour * diffuse[None, :, None] + SHEEN * sheen[None, :, None] * sheen_rgb
        )

        # Light running along the fibres: PULSES pulses, PULSE_CYCLES laps a loop.
        wave = torch.cos(
            2 * np.pi * (PULSES * (along + pulse_phase) - PULSE_CYCLES * t)
        )
        pulse = 1 + SHIMMER * (0.5 + 0.5 * wave) ** PULSE_SHARPNESS

        # Occlusion: a thread behind the nearest surface at its pixel dims.
        ix = sx.round().long().clamp(0, WIDTH - 1)
        iy = sy.round().long().clamp(0, HEIGHT - 1)
        pixel = (iy * WIDTH + ix).reshape(-1)
        zbuffer.fill_(-1e9)
        zbuffer.scatter_reduce_(0, pixel, P[..., 2].reshape(-1), "amax")
        front = F.max_pool2d(zbuffer.view(1, 1, HEIGHT, WIDTH), 5, 1, 2).view(-1)
        behind = (front[pixel].view_as(sx) - P[..., 2]).clamp_min(0)
        hidden = OCCLUDED + (1 - OCCLUDED) * torch.exp(-behind / OCCLUSION_DEPTH)

        depth = torch.exp(P[..., 2] / DEPTH_FALLOFF).clamp_max(2.0)
        weight = (THREAD_LIGHT / THREADS * snap_light(t)) * gain_t * depth
        weight = weight * pulse * hidden * scale  # lines keep their brightness up close
        near = torch.sigmoid(P[..., 2] / FOCUS_SOFTNESS)
        light = 0
        for canvas, share, kernel in ((sharp, near, soft), (far, 1 - near, defocus)):
            canvas.zero_()
            lit = (weight * share)[..., None] * colour
            splat(canvas, sx, sy, lit.reshape(-1, 3))
            light = light + blur(canvas, kernel)
        canvas = sharp + far
        glow = sum(g * wide_blur(canvas, s, f) for s, f, g in GLOWS)
        image = 1 - torch.exp(-EXPOSURE * (light + glow).clamp_min(0) ** GAMMA)
        image = background + image * (1 - background)
        image.mul_(scrim)
        draw_maths(image, tw, wr)
        return image.clamp(0, 1) * 255.0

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
    tag = settings.audio_tag
    track = soundtrack(tag if tag in SOUNDS else SOUND, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


if __name__ == "__main__":
    generate()
