"""
Every Boat Leaves a 19.47° Wake

A duck, a kayak and a container ship all leave the same V-shaped wake. In deep water,
the waves behind anything moving at a steady speed stay inside a wedge of 19.47° on
each side of its path, about 39° in all, whatever the speed. Lord Kelvin worked it out
in 1887.

Here two boats cross the same calm water, one twice as fast as the other. Its waves are
four times as long (wavelength = 2πv²/g), yet both wakes open at exactly the same angle:
speed changes the size of the pattern, never its shape. The number, arcsin(1/3), comes
from deep-water waves carrying their energy at half the speed of their crests. (Very
fast hulls make their brightest waves narrower, but the wake's edge stays at 19.47°.)

Listen: each boat strikes an electric-piano note whenever one of its wave crests passes,
so the slow boat's short waves ring twice as often as the fast boat's long ones.

Made with Python, NumPy, SciPy & OpenCV. Sound synthesized in NumPy.
#kelvinwake #fluiddynamics #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
import scipy.fft as sfft
import torch
import torch.nn.functional as F
from loguru import logger

from common import audio
from common.gpu import select_device, wide_blur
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
HOOK = "Every boat's wake has\nthe same angle"
HOOK_Y = 250
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 6.43  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The water (screen pixels and seconds) ----------------------------------------
KELVIN = np.arcsin(1.0 / 3.0)  # 19.47 degrees, the half-angle of every deep-water wake
WAVELENGTH = 40.0  # px: transverse wavelength behind the slow boat
SPEEDS = (30.0, 60.0)  # px/s through the water: the second boat is twice as fast
GRAVITY = 2 * np.pi * SPEEDS[0] ** 2 / WAVELENGTH  # px/s^2, so lambda = 2 pi v^2 / g
SCALE = (SPEEDS[1] / SPEEDS[0]) ** 2  # the fast wake is the slow one magnified 4x
SOURCE = 0.08  # Gaussian pressure source radius, in transverse wavelengths
DECAY = 62.0  # wavelengths over which a wake fades by 1/e (radiation damping)
CELL = 2.0  # px per cell of the wake grid
GRID = (4096, 2048)  # rows (along the path), columns
AHEAD = 1800.0  # px of grid ahead of the boat
SLOPE = 0.32  # 99th-percentile wave slope near the boats

# --- Layout ---------------------------------------------------------------------
CAMERA = 20.0  # px/s: the camera drifts forward, so boats move at v - CAMERA on screen
LANES = (322.0, 742.0)  # px: x of the slow and the fast boat
START_Y = (780.0, 1060.0)  # px: their y at t = 0
TEXT_X = WIDTH // 2

# --- Timeline (s) ---------------------------------------------------------------
LINES_IN = (3.0, 4.2)  # the wedge edges grow out of both boats
LABEL_IN = 4.2  # "19.47°" at both arcs: the payoff
FORMULA_IN = 5.4  # sin(theta) = 1/3 at the top
SPEED_IN = 7.0  # v, 2v by the boats, the wavelength law
SAME_IN = 9.4  # "twice as fast ... same angle" replaces the law
LINES_DIM, LINE_REST = 6.5, 0.5  # the drawn edges dim to let the water show
FADE_OUT = 0.4

# --- Look: black glass (BGR, linear light) ---------------------------------------
BASE = np.array([0.022, 0.010, 0.004])  # near-black navy
SKY = np.array([0.050, 0.030, 0.016])  # sheen on tilted glass
TINTS = (np.array([1.0, 0.86, 0.36]), np.array([0.30, 0.62, 1.0]))  # cyan, amber
KEY_ELEVATION = np.radians(64.0)
KEY_AZIMUTH = (np.radians(-118.0), np.radians(-62.0))  # sweeps over the 15 s
RIM_ELEVATION = np.radians(58.0)
RIM_AZIMUTH = np.radians(70.0)
RING_SLOPE, RING_WIDTH = 0.16, 0.012  # a ring of sky light: glints at this slope
SOFT_SLOPE, SOFT_WIDTH = 0.07, 0.006  # a dimmer, softer ring: the gentle far waves
BEAD = ((2.6, 9.0), (5.0, 16.0))  # px: core and halo of the slow and the fast boat
LINE_COLOUR = np.array([0.95, 0.95, 1.0])
TEXT_RGB = np.array([0.93, 0.95, 0.96])
TAPER = ((0.02, 0.25, 3, 255), (0.25, 0.55, 2, 190), (0.55, 1.0, 1, 130))
ARC_RADIUS = 150  # px
LABEL_RADIUS, LABEL_ANGLE = 245, 31  # px, degrees from the path: outside the wedge
EXPOSURE = 1.25
GPU_WORKERS = 4

# --- Sound ----------------------------------------------------------------------
# Crests pass a point of the water every lambda / v = 2 pi v / g seconds: 1.33 s behind
# the slow boat and 2.67 s behind the fast one (twice as fast, half as often).
PERIODS = tuple(2 * np.pi * v / GRAVITY for v in SPEEDS)
CHORDS = ((0, 3, 7, 10), (-2, 2, 5, 9), (5, 9, 12, 16), (0, 3, 7, 14))  # i  VII  IV  i
SLOW_FIGURE = (19, 15, 12, 14, 17, 14, 12, 10, 12, 15, 19, 22)  # semitones over root
FAST_FIGURE = (0, -2, 5, 0, 7, 0)


def wake_field():
    """
    Steady wave slopes (d eta/dx, d eta/dy) around a pressure point moving up the
    screen at SPEEDS[0], on a GRID of CELL px with the boat AHEAD px from the top row
    and centred in x. Linear deep-water theory: each Fourier mode obeys
    eta'' + omega^2 eta = -(k / rho) p, omega^2 = g k; integrating the forcing along the
    path (age tau, damping exp(-eps tau)) gives, in the boat's frame,
      eta^(k) = -(k P^(k) / omega) int_0^inf exp(i a tau - eps tau) sin(omega tau) dtau
              = -(k P^ / omega) [1/(eps - i(a + omega)) - 1/(eps - i(a - omega))] / 2i,
    a = v k.e with e the direction of travel, P^ a Gaussian of radius SOURCE
    wavelengths. Slopes are i k eta^, inverse-FFT'd. Returns two float32 arrays scaled
    so the 99th-percentile slope just behind the boat is SLOPE.
    """
    ny, nx = GRID
    kx = (2 * np.pi * sfft.fftfreq(nx, CELL)).astype(np.float32)
    ky = (2 * np.pi * sfft.fftfreq(ny, CELL)).astype(np.float32)
    KX, KY = np.meshgrid(kx, ky)
    k = np.hypot(KX, KY)
    k[0, 0] = 1e-6
    omega = np.sqrt(GRAVITY * k)
    v = SPEEDS[0]
    a = v * (-KY)  # travelling towards -y (up the screen)
    eps = v / (DECAY * WAVELENGTH)
    kernel = (1 / (eps - 1j * (a + omega)) - 1 / (eps - 1j * (a - omega))) / 2j
    sigma = SOURCE * WAVELENGTH
    spectrum = -(k / omega) * np.exp(-0.5 * (k * sigma) ** 2) * kernel
    spectrum[0, 0] = 0
    # put the boat at (AHEAD, centre) of the grid
    spectrum *= np.exp(-1j * KY * AHEAD) * np.exp(1j * KX * (nx * CELL / 2))
    sx = sfft.ifft2(1j * KX * spectrum, workers=8).real.astype(np.float32)
    sy = sfft.ifft2(1j * KY * spectrum, workers=8).real.astype(np.float32)
    row0, col0 = int(AHEAD / CELL), nx // 2
    near = np.hypot(
        sx[row0 : row0 + 200, col0 - 200 : col0 + 200],
        sy[row0 : row0 + 200, col0 - 200 : col0 + 200],
    )
    gain = SLOPE / np.percentile(near, 99)
    return sx * gain, sy * gain


def boat_y(i, s):
    """Screen y of boat i at time s."""
    return START_Y[i] - (SPEEDS[i] - CAMERA) * s


def light(elevation, azimuth):
    """Unit vector towards a light; screen axes (x right, y down, z towards viewer)."""
    return np.array(
        [
            np.cos(elevation) * np.cos(azimuth),
            np.cos(elevation) * np.sin(azimuth),
            np.sin(elevation),
        ],
        np.float32,
    )


def generate(settings: ImageProcessingSettings = None):
    """
    Kelvin's ship wake: two point pressure sources ("boats") cross deep water at v and
    2v, and both wakes open at arcsin(1/3) = 19.47 degrees, as a 15 s one-shot.

    Waves: linear deep-water theory, solved once in Fourier space (`wake_field`): the
    steady wave field in the frame of a Gaussian pressure source moving at constant
    speed, with a weak Rayleigh damping for the radiation condition (the wake trails
    behind and fades over DECAY wavelengths). Only slopes are kept (spectral
    derivatives). Dimensional analysis: with source size and damping length scaled as
    v^2/g, the wake at 2v is the wake at v magnified 4x with the same slopes, so a
    single FFT serves both boats: the fast one samples the grid at 1/SCALE. The scale
    (lambda = 2 pi v^2 / g = WAVELENGTH and 4 WAVELENGTH on screen) is the only thing
    speed changes. Waves are linear, so the two wakes add.

    Time: the water is at rest; the boats move up at v and 2v from START_Y while the
    camera drifts up at CAMERA px/s (a pure translation, angles stay true; the view is
    straight down, orthographic). Each frame is a pure function of t: per boat, the
    slope grid is resampled onto the screen (torch grid_sample, bicubic, on the GPU),
    the two are summed and shaded as black glass: normals from the slopes, mirror
    reflection of a straight-down view, a ring of sky light (two rings, at slopes
    RING_SLOPE and SOFT_SLOPE, brighter towards the key), a sharp warm-white key whose
    azimuth sweeps KEY_AZIMUTH, a cool rim, and a sheen growing with tilt; glints are
    tinted by which boat's wake dominates (cyan slow, amber fast). Annotations (wedge
    edges at +-19.47 degrees, dashed paths, arcs; cv2 on the CPU) and LaTeX text
    (common.video.latex_mask) are emissive over a soft dark halo; glowing beads for the
    boats, bloom (common.gpu.wide_blur), tone-mapped 1 - exp(-x). render_frames on
    GPU_WORKERS threads.

    Nothing is random in the picture; settings.rng is unused. Sound: `soundtrack`
    (Rhodes notes on each crest passage, pad bed, two glass bells). The posted video is
    `--seed 0` with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)

    sx, sy = wake_field()
    logger.info(
        f"Kelvin angle {np.degrees(KELVIN):.4f} deg; g = {GRAVITY:.1f} px/s^2; "
        f"wavelengths {WAVELENGTH:.0f} and {WAVELENGTH * SCALE:.0f} px; "
        f"boats pass each other at {overtake_time():.2f} s"
    )
    ny, nx = GRID

    # --- t-independent state --------------------------------------------------------
    device = select_device()
    slopes = torch.tensor(np.stack([sx, sy])[None], device=device)  # (1, 2, ny, nx)
    del sx, sy
    xs = torch.arange(WIDTH, device=device, dtype=torch.float32)
    ys = torch.arange(HEIGHT, device=device, dtype=torch.float32)
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    vignette = 1.0 - 0.35 * (
        ((X - WIDTH / 2) / WIDTH) ** 2 + ((Y - 0.55 * HEIGHT) / HEIGHT) ** 2
    )
    base = torch.tensor(BASE, device=device, dtype=torch.float32)
    sky = torch.tensor(SKY, device=device, dtype=torch.float32)
    tints = [torch.tensor(c, device=device, dtype=torch.float32) for c in TINTS]
    line_rgb = torch.tensor(LINE_COLOUR, device=device, dtype=torch.float32)
    text_rgb = torch.tensor(TEXT_RGB, device=device, dtype=torch.float32)
    rim = light(RIM_ELEVATION, RIM_AZIMUTH)
    ring_rz = float(np.cos(2 * np.arctan(RING_SLOPE)))  # r_z of the ring light's glints
    soft_rz = float(np.cos(2 * np.arctan(SOFT_SLOPE)))

    formula = latex_mask(
        r"$\sin\theta = \frac{1}{3}\qquad\theta = 19.47^{\!\circ}$", 64
    )
    law = latex_mask(r"$\lambda = \dfrac{2\pi v^2}{g}$", 50)
    same = latex_mask(
        r"$\mathrm{twice\ as\ fast{,}\ waves\ 4{\times}\ as\ long{,}\ same\ angle}$", 44
    )
    angle_label = latex_mask(r"$19.47^{\!\circ}$", 52)
    speed_labels = (latex_mask(r"$v$", 50), latex_mask(r"$2v$", 50))

    def sample(i, s):
        """Slopes (2, H, W) of boat i's wake on the screen at time s (bicubic)."""
        scale = CELL * (SCALE if i else 1.0)
        col = (X - LANES[i]) / scale + nx / 2
        row = (Y - boat_y(i, s)) / scale + AHEAD / CELL
        grid = torch.stack([col / (nx - 1) * 2 - 1, row / (ny - 1) * 2 - 1], -1)
        return F.grid_sample(
            slopes, grid[None], mode="bicubic", padding_mode="zeros", align_corners=True
        )[0]

    def annotations(s):
        """Wedge edges, dashed paths and arcs (uint8 mask) and the text alpha layer."""
        grow = float(smoothstep((s - LINES_IN[0]) / (LINES_IN[1] - LINES_IN[0])))
        label = float(smoothstep((s - LABEL_IN) / 0.5))
        lines = np.zeros((HEIGHT, WIDTH), np.uint8)
        text = np.zeros((HEIGHT, WIDTH, 1), np.float32)
        fade_text = 1 - float(smoothstep((s - (DURATION - FADE_OUT - 0.2)) / 0.3))

        def put(mask, x, y, alpha, anchor="centre"):
            if alpha > 0.002:
                if anchor == "right":
                    x, anchor = x - mask.shape[1], "left"
                blit_mask(text, mask, int(x), int(y), (1.0,), alpha, anchor)

        for i in range(2):
            bx, by = LANES[i], boat_y(i, s)
            side = -1 if i == 0 else 1  # the arc and label sit on the outer side
            if grow > 0:
                length = 1700.0 * grow
                for edge in (-1, 1):
                    dx, dy = edge * np.sin(KELVIN), np.cos(KELVIN)
                    # tapered: thick and bright by the boat, thin and dim further out
                    for f0, f1, width, ink in TAPER:
                        p0 = (int(bx + dx * length * f0), int(by + dy * length * f0))
                        p1 = (int(bx + dx * length * f1), int(by + dy * length * f1))
                        cv2.line(lines, p0, p1, ink, width, cv2.LINE_AA)
                for d in range(34, int(560 * grow), 26):  # the path, dashed
                    p0, p1 = (int(bx), int(by + d)), (int(bx), int(by + d + 12))
                    cv2.line(lines, p0, p1, 90, 1, cv2.LINE_AA)
            if label > 0:
                start = 90.0
                sweep = side * -np.degrees(KELVIN) * label  # cv2 angles run clockwise
                cv2.ellipse(
                    lines,
                    (int(bx), int(by)),
                    (ARC_RADIUS, ARC_RADIUS),
                    0,
                    min(start, start + sweep),
                    max(start, start + sweep),
                    int(230 * label),
                    2,
                    cv2.LINE_AA,
                )
                ax = bx + side * LABEL_RADIUS * np.sin(np.radians(LABEL_ANGLE))
                ay = by + LABEL_RADIUS * np.cos(np.radians(LABEL_ANGLE))
                ay -= angle_label.shape[0] / 2
                put(
                    angle_label,
                    ax,
                    ay,
                    label * fade_text,
                    "right" if i == 0 else "left",
                )
            sp = float(smoothstep((s - SPEED_IN - 0.3 * i) / 0.5)) * fade_text
            lx = bx + side * (30 + 8 * i)
            ly = by - 34 - 8 * i - speed_labels[i].shape[0] / 2
            put(speed_labels[i], lx, ly, sp, "right" if i == 0 else "left")
        put(formula, TEXT_X, 232, float(smoothstep((s - FORMULA_IN) / 0.6)) * fade_text)
        # the law gives way to its upshot: one out, then the other in
        law_out = float(smoothstep((s - SAME_IN) / 0.4))
        same_in = float(smoothstep((s - SAME_IN - 0.45) / 0.5))
        put(law, TEXT_X, 330, float(smoothstep((s - SPEED_IN) / 0.6)) * (1 - law_out))
        put(same, TEXT_X, 346, same_in * fade_text)
        return lines, text

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)
        lines, text = annotations(s)
        with torch.no_grad():
            # --- water: black glass -------------------------------------------------
            g0, g1 = sample(0, s), sample(1, s)
            e0, e1 = (g0 * g0).sum(0), (g1 * g1).sum(0)
            w_slow = (e0 / (e0 + e1 + 1e-6))[..., None]
            px, py = g0[0] + g1[0], g0[1] + g1[1]
            nz = torch.rsqrt(1.0 + px * px + py * py)
            rx, ry, rz = -2 * nz * nz * px, -2 * nz * nz * py, 2 * nz * nz - 1
            az = KEY_AZIMUTH[0] + (KEY_AZIMUTH[1] - KEY_AZIMUTH[0]) * s / DURATION
            key = light(KEY_ELEVATION, az)
            dot_key = rx * key[0] + ry * key[1] + rz * key[2]
            dot_rim = rx * rim[0] + ry * rim[1] + rz * rim[2]
            # a ring of sky light all round (stronger towards the key), a sharp key,
            # a cool rim from the other side
            facing = 0.5 + 0.5 * (rx * np.cos(az) + ry * np.sin(az)) * torch.rsqrt(
                rx * rx + ry * ry + 1e-9
            )
            ring = torch.exp(-(((rz - ring_rz) / RING_WIDTH) ** 2)) * (
                0.25 + 0.75 * facing**2
            )
            soft = torch.exp(-(((rz - soft_rz) / SOFT_WIDTH) ** 2)) * (
                0.3 + 0.7 * facing
            )
            glint = (
                0.9 * ring
                + 0.35 * soft
                + 1.3 * torch.exp(70.0 * (dot_key - 1.0))
                + 2.5 * torch.exp(800.0 * (dot_key - 1.0))
            )
            rim_glint = 0.7 * torch.exp(50.0 * (dot_rim - 1.0))
            tint = w_slow * tints[0] + (1 - w_slow) * tints[1]
            tilt = (1.0 - rz)[..., None]  # 0 flat, grows with slope: a Fresnel sheen
            image = (base + sky * (0.4 + 8.0 * tilt)) * vignette[..., None]
            image = image + tint * (glint + rim_glint)[..., None]
            image = image + 0.12 * (glint * glint)[..., None]  # white-hot cores

            # --- boats: glowing beads ------------------------------------------------
            glow = torch.zeros_like(image)
            for i in range(2):
                size = SOURCE * WAVELENGTH * (SCALE if i else 1.0)
                d2 = (X - LANES[i]) ** 2 + (Y - boat_y(i, s)) ** 2
                core = torch.exp(-d2 / (2 * BEAD[i][0] ** 2))
                halo = torch.exp(-d2 / (2 * BEAD[i][1] ** 2))
                glow += (2.6 * core + 0.35 * halo)[..., None] * (0.45 * tints[i] + 0.55)

            line_t = torch.tensor(lines, device=device, dtype=torch.float32) / 255.0
            text_t = torch.tensor(text, device=device)
            dim = 1 - (1 - LINE_REST) * float(smoothstep((s - LINES_DIM) / 1.0))
            emissive = (
                glow + dim * line_t[..., None] * line_rgb + text_t * text_rgb * 1.15
            )
            lit = (image + emissive).clamp(0, 6)
            bloom = 0.35 * wide_blur(lit, 6.0, 2) + 0.3 * wide_blur(lit, 30.0, 4)
            # a soft dark halo behind text and lines, so they read over the glints
            cover = torch.maximum(text_t, 0.6 * line_t[..., None])
            shadow = (3.0 * wide_blur(cover, 14.0, 4)).clamp(0, 0.85)
            out = (image + bloom) * (1 - shadow) + emissive
            out = 1.0 - torch.exp(-EXPOSURE * out)
            fade = 1 - float(smoothstep((s - (DURATION - FADE_OUT)) / FADE_OUT))
            return 255.0 * out * fade

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
        workers=GPU_WORKERS,
    )
    track = soundtrack(settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def overtake_time():
    """When the fast boat draws level with the slow one (same screen y)."""
    return (START_Y[1] - START_Y[0]) / (SPEEDS[1] - SPEEDS[0])


def soundtrack(rng):
    """
    Ambient, one-shot, in D dorian: a soft pad bed (i - VII - IV - i, a chord every
    3.75 s) and two Rhodes lines, one per boat, struck whenever one of the boat's
    transverse crests passes a point of the water, i.e. every lambda / v = 2 pi v / g
    seconds (PERIODS: 1.33 s for the slow boat, 2.67 s for the fast one, a 2:1 rhythm
    because the period grows with speed). The slow boat's short waves play high
    (SLOW_FIGURE, panned to its lane), the fast boat's long waves play low. Two glass
    bells: a fifth when the 19.47 degree labels land (LABEL_IN) and an octave when the
    fast boat draws level (overtake_time). audio_rng only humanises timing and touch and
    seeds the reverb. circular=False everywhere, master(loop=False).
    """
    root = 50  # D3
    track = audio.silence(DURATION)
    span = DURATION / len(CHORDS)

    def place(sound, when, position):
        if sound.ndim == 1:
            sound = audio.pan(sound, position)
        audio.add(track, sound, max(when, 0.0), circular=False)

    for c, chord in enumerate(CHORDS):
        for j, interval in enumerate(chord):
            note = audio.pad(
                float(audio.midi_to_hz(root + interval)),
                span + 0.6,
                velocity=0.22 if j else 0.28,
                attack=1.4 if c else 0.4,
                release=2.2,
                brightness=0.25,
            )
            place(note, c * span - (0.0 if c == 0 else 0.5), 0.0)

    for i, (period, figure) in enumerate(zip(PERIODS, (SLOW_FIGURE, FAST_FIGURE))):
        position = 2 * LANES[i] / WIDTH - 1
        n = 0
        when = 0.12 + 0.5 * period * i
        while when < DURATION - 0.6:
            midi = root + figure[n % len(figure)]
            velocity = (0.34 if i == 0 else 0.42) + float(rng.normal(0, 0.02))
            note = audio.rhodes(
                float(audio.midi_to_hz(midi)), round(velocity, 2), 3.5 if i else 2.6
            )
            place(note, when + float(rng.normal(0, 0.006)), 0.8 * position)
            n += 1
            when += period

    for when, intervals in ((LABEL_IN, (24, 31)), (overtake_time(), (24, 36))):
        for j, interval in enumerate(intervals):
            note = audio.bell(float(audio.midi_to_hz(root + interval)), 0.32, 4.0)
            place(note, when + 0.05 * j, 0.15 * (2 * j - 1))

    track = audio.highpass(track, 80.0, circular=False)
    track = audio.lowpass(track, 5200.0, circular=False)
    track = audio.delay(track, PERIODS[0] / 4, feedback=0.28, wet=0.14, circular=False)
    track = audio.reverb(track, rng, rt60=4.5, wet=0.4, tone=3600.0, circular=False)
    logger.info(
        f"Soundtrack: D dorian, crest periods {PERIODS[0]:.2f} s and {PERIODS[1]:.2f} s"
    )
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
