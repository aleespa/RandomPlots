"""
Every Note Draws Its Own Picture

Sprinkle sand on a square metal plate and bow its edge. The sand is thrown off wherever
the metal moves and comes to rest on the lines that stay still. These Chladni figures are
a picture of the note: play a higher one and more lines appear.

Each figure is a standing wave of the plate, drawn with the classic approximation
cos(nπx)cos(mπy) ± cos(mπx)cos(nπy) = 0, where the pitch goes as n² + m². Ernst Chladni
published these figures in 1787 and later showed them to Napoleon.

Listen: a bowed note for each figure, rising as the patterns get finer, and the hiss of
sand as it jumps.

Made with Python, NumPy, PyTorch & OpenCV. Sound synthesized in NumPy.
#chladnifigures #cymatics #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
import torch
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
HOOK = "What does a note look like?"
HOOK_Y = 250
HOOK_COLOUR = "#fff1dc"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 11.79  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The notes ----------------------------------------------------------------------
# (n, m, sign) of u = cos(nπx)cos(mπy) + sign·cos(mπx)cos(nπy) on the unit square, in
# order of n² + m² (the model's pitch): 20, 34, 53, 65, 100, 130.
MODES = ((2, 4, 1), (3, 5, 1), (2, 7, 1), (4, 7, -1), (6, 8, 1), (7, 9, 1))
SWITCH = (
    -1.0,
    1.6,
    4.0,
    6.4,
    8.8,
    11.2,
)  # s: each note starts; the first before frame 0
RAMP = 0.35  # s for the plate's vibration to cross-fade between notes

# --- Sand ---------------------------------------------------------------------------
GRAINS = 160_000
KICK = 0.07  # how far (plate widths) a grain at an antinode is thrown before settling
LINE_WIDTH = 0.0024  # spread of the settled sand across a nodal line (plate widths)
HOP_PX = 16.0  # height of the biggest bounce on screen

# --- Layout (px) --------------------------------------------------------------------
PLATE = 860  # plate side
PX0, PY0 = 60, 420  # plate top-left
CX = PX0 + PLATE // 2  # text column centre (clear of Instagram's right-hand buttons)
TOP_Y = 262  # explanatory line, after the hook
EQ_Y = 1336  # the note's equation
LABEL_Y = 1426  # n, m and its pitch number
FADE_OUT = 0.4  # s to black at the very end

# --- Look: dark glass, gold sand ---------------------------------------------------
GLASS = (0.006, 0.014, 0.034)
MOTION = (0.03, 0.16, 0.55)  # where the plate moves: a cool glow
SPEC = (0.55, 0.75, 1.0)
RIM = (0.35, 0.75, 1.3)
SAND = (1.0, 0.62, 0.24)
TEXT = (1.0, 0.95, 0.86)  # RGB 0..1 after tone mapping
EXPOSURE = 1.25

# --- Sound --------------------------------------------------------------------------
ROOT = 50  # D3: the first figure's note; the rest follow n² + m², rounded to the scale
MODE = "major_pentatonic"


def mode_field(n, m, sign, x, y):
    """u, ∂u/∂x, ∂u/∂y of one mode at (x, y) in the unit square."""
    pn, pm = n * np.pi, m * np.pi
    u = np.cos(pn * x) * np.cos(pm * y) + sign * np.cos(pm * x) * np.cos(pn * y)
    ux = -pn * np.sin(pn * x) * np.cos(pm * y) - sign * pm * np.sin(pm * x) * np.cos(
        pn * y
    )
    uy = -pm * np.cos(pn * x) * np.sin(pm * y) - sign * pn * np.cos(pm * x) * np.sin(
        pn * y
    )
    return u, ux, uy


def project(mode, p, rng):
    """Newton steps along ∇u from points p (N, 2) onto the nodal set u = 0."""
    p = p.copy()
    for _ in range(25):
        u, ux, uy = mode_field(*mode, p[:, 0], p[:, 1])
        g2 = ux * ux + uy * uy + 1e-3
        step = np.stack([u * ux / g2, u * uy / g2], 1)
        norm = np.linalg.norm(step, axis=1, keepdims=True)
        step *= np.minimum(1.0, 0.04 / np.maximum(norm, 1e-12))
        p = np.clip(p - step, 0.002, 0.998)
    u, ux, uy = mode_field(*mode, p[:, 0], p[:, 1])
    lost = np.abs(u) > 0.02
    if lost.any():  # stuck at a flat spot: borrow a settled grain's place
        good = np.flatnonzero(~lost)
        p[lost] = p[rng.choice(good, lost.sum())]
        u, ux, uy = mode_field(*mode, p[:, 0], p[:, 1])
    g = np.stack([ux, uy], 1)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
    p += g * LINE_WIDTH * rng.standard_normal((len(p), 1))
    return np.clip(p, 0.002, 0.998), int(lost.sum())


def transitions(rng):
    """Every grain's start and end position and timing for each note."""
    plans = []
    p = rng.random((GRAINS, 2))
    for k, mode in enumerate(MODES):
        u = mode_field(*mode, p[:, 0], p[:, 1])[0]
        shake = np.abs(u) / 2.0  # 0 on a nodal line, 1 at the strongest antinode
        start = p
        thrown = p + (k > 0) * KICK * shake[:, None] * rng.standard_normal((GRAINS, 2))
        end, lost = project(mode, np.clip(thrown, 0.002, 0.998), rng)
        dist = np.linalg.norm(end - start, axis=1)
        delay = 0.32 * (1 - shake) + 0.12 * rng.random(GRAINS)
        length = 0.55 + 4.0 * np.minimum(dist, 0.2) + 0.35 * rng.random(GRAINS)
        hops = rng.integers(2, 6, GRAINS).astype(np.float64)
        height = (0.25 + 0.75 * shake) * (0.5 + 0.5 * rng.random(GRAINS))
        if k == 0:
            height = 0.4 * height
        wobble = 0.006 * (0.3 + shake) * rng.standard_normal(GRAINS)
        phase = 2 * np.pi * rng.random(GRAINS)
        plans.append(
            dict(
                start=start,
                end=end,
                delay=delay,
                length=length,
                hops=hops,
                height=height,
                wobble=wobble,
                phase=phase,
            )
        )
        logger.info(
            f"Note {k} {mode}: settles by {SWITCH[k] + (delay + length).max():.2f} s, "
            f"{lost} grains re-seated"
        )
        p = end
    return plans


def moving_fraction(plans, times):
    """Share of grains in flight at each time (for the sand hiss), same closed form."""
    out = np.zeros_like(times)
    for k, plan in enumerate(plans):
        a = SWITCH[k] + plan["delay"]
        b = a + plan["length"]
        a, b = np.sort(a), np.sort(b)
        out += (np.searchsorted(a, times) - np.searchsorted(b, times)) / GRAINS
    return out


def generate(settings: ImageProcessingSettings = None):
    """
    Chladni figures on a dark glass plate: sand jumps off the moving parts of a
    vibrating square plate and settles on its nodal lines, for six notes in a row.

    Plate modes: u = cos(nπx)cos(mπy) ± cos(mπx)cos(nπy) on the unit square (the classic
    Chladni approximation for a square plate; its pitch in the model goes as n² + m²).
    MODES lists six, rising in n² + m² (20 to 130); note k starts at SWITCH[k].

    Sand (the only use of settings.rng, all drawn up front): GRAINS uniform points. For
    each note, every grain is thrown by KICK times its local |u| in a random direction
    and projected onto u = 0 by damped Newton steps along ∇u (then spread by
    LINE_WIDTH across the line). Its flight is closed form in t: it leaves after a delay
    that is shortest at the antinodes, travels with the smooth ease 1 - (1-s)³(1+3s),
    hops |sin(π h s)|(1-s)^1.5 (drawn as a lift on screen and extra brightness) and
    wobbles sideways. The first note began before frame 0, so the opening frame is a
    figure already half drawn. Every frame is a pure function of t.

    Look (torch on the GPU, frames in order): the plate is a glass slab whose vibration
    w = Σ a_k(t) u_k cos(2π·2t) drives a cool glow where it moves and a moving specular
    from the slope of w; a bevelled rim light; gold sand splatted bilinearly; two-scale
    bloom; tone map 1 - exp(-EXPOSURE x). Text: Computer Modern masks (latex_mask)
    composited on the GPU with a dark halo: the hook, then two lines in turn at the top,
    and each note's equation and (n, m, n² + m²) under the plate, cross-faded one after
    the other (never overlapping).

    Sound (`soundtrack`, settings.audio_rng): one bowed string note per figure at a pitch
    following n² + m² from D3, rounded to D major pentatonic, over a soft choir drone; a
    sand hiss of noise ticks whose rate follows the share of grains in flight.
    The posted render is `--seed 0` (audio seed = seed).
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    plans = transitions(rng)

    device = select_device()

    def gpu(a, dtype=torch.float32):
        return torch.as_tensor(np.asarray(a), dtype=dtype, device=device)

    # Plate grids (pixel centres) and every mode's field and slope.
    s = (np.arange(PLATE) + 0.5) / PLATE
    gx, gy = np.meshgrid(s, s)
    fields, slopes_x, slopes_y = [], [], []
    for mode in MODES:
        u, ux, uy = mode_field(*mode, gx, gy)
        g = np.sqrt(ux**2 + uy**2).max()
        fields.append(u / 2.0)
        slopes_x.append(ux / g)
        slopes_y.append(uy / g)
    fields, slopes_x, slopes_y = gpu(fields), gpu(slopes_x), gpu(slopes_y)

    # Background: a dark vertical gradient with a vignette, and the static glass.
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    r = np.hypot((xx - CX) / WIDTH, (yy - (PY0 + PLATE / 2)) / HEIGHT)
    bg = (0.012 + 0.01 * (1 - yy / HEIGHT)) * np.exp(-3.0 * r**2)
    background = np.stack([0.5 * bg, 0.7 * bg, 1.3 * bg], -1)
    edge = np.minimum.reduce([gx, gy, 1 - gx, 1 - gy]) * PLATE  # px to the rim
    sheen = 0.5 + 0.5 * np.cos(2.2 * (gx + gy) - 0.6)
    glass = np.array(GLASS)[None, None] * (0.8 + 0.6 * sheen[..., None])
    bevel = np.exp(-edge / 2.0) + 0.35 * np.exp(-edge / 9.0)
    light_side = 0.55 + 0.45 * np.clip((1 - gx) + (1 - gy) - 0.9, 0, 1)  # top left
    rim = np.array(RIM)[None, None] * (bevel * light_side)[..., None]
    background = gpu(background)
    glass, rim = gpu(glass), gpu(rim)
    motion_c, spec_c, sand_c = gpu(MOTION), gpu(SPEC), gpu(SAND)

    # Grains, per note, on the GPU.
    plans_t = [{k: gpu(v) for k, v in plan.items()} for plan in plans]
    sparkle = gpu(0.55 + 0.9 * rng.random(GRAINS))
    twinkle_f = gpu(0.3 + 0.9 * rng.random(GRAINS))
    twinkle_p = gpu(2 * np.pi * rng.random(GRAINS))
    tight = gaussian_kernel(1.3, device)

    # Text, built once: (mask tensor, halo tensor) pairs.
    def mask(tex, size):
        m = latex_mask(tex, size)
        halo = cv2.GaussianBlur(np.pad(m, 18), (0, 0), 9)
        halo = np.clip(halo * 2.5, 0, 1)
        return gpu(m), gpu(halo)

    tops = [
        (
            mask(r"$\mathrm{Sand\ settles\ where\ the\ plate\ stands\ still}$", 52),
            3.05,
            8.45,
        ),
        (mask(r"$\mathrm{Higher\ note{,}\ more\ lines}$", 56), 8.85, 15.0),
    ]
    sign_tex = {1: "+", -1: "-"}
    notes = []
    for k, (n, m, sg) in enumerate(MODES):
        eq = mask(
            rf"$\cos\,{n}\pi x\,\cos\,{m}\pi y\ {sign_tex[sg]}\ \cos\,{m}\pi x\,"
            rf"\cos\,{n}\pi y = 0$",
            50,
        )
        lab = mask(
            rf"$n = {n}{{,}}\ \ m = {m}\qquad \mathrm{{pitch}} \propto n^2 + m^2 = {n * n + m * m}$",
            46,
        )
        start = SWITCH[k] + 0.15 if k else -1.0
        end = SWITCH[k + 1] - 0.05 if k + 1 < len(MODES) else 15.0
        notes.append((eq, lab, start, end))
    for (mk, _), *_ in tops:
        assert CX - mk.shape[1] // 2 > 20 and CX + mk.shape[1] // 2 < WIDTH - 110
    for (eq, _), (lab, _), *_ in notes:
        for mk in (eq, lab):
            assert CX + mk.shape[1] // 2 < WIDTH - 110, mk.shape

    def put(img, pair, y, alpha):
        """Composite a text mask (RGB 0..1 image) centred on CX, with a dark halo."""
        if alpha <= 0:
            return
        m, halo = pair
        h, w = halo.shape
        x0, y0 = CX - w // 2, y - 18
        region = img[y0 : y0 + h, x0 : x0 + w]
        region *= 1 - 0.7 * alpha * halo[..., None]
        h, w = m.shape
        x0 = CX - w // 2
        region = img[y : y + h, x0 : x0 + w]
        a = alpha * m[..., None]
        region.mul_(1 - a).add_(a * torch.tensor(TEXT, device=device))

    def window(t, a, b, fade=0.3):
        return float(
            smoothstep((t - a) / fade) * (1 - smoothstep((t - (b - fade)) / fade))
        )

    def ease(x):
        return 1 - (1 - x) ** 3 * (1 + 3 * x)

    def render(frame):
        t = frame / (FRAME_COUNT - 1) * DURATION

        # The plate's vibration: active notes cross-fade over RAMP.
        weights = []
        for k in range(len(MODES)):
            on = smoothstep((t - SWITCH[k]) / RAMP)
            off = (
                1 - smoothstep((t - SWITCH[k + 1]) / RAMP) if k + 1 < len(MODES) else 1
            )
            weights.append(on * off)
        w = gpu(weights)
        osc = np.cos(2 * np.pi * 2.0 * t)
        field = torch.einsum("k,khw->hw", w, fields)
        sx = torch.einsum("k,khw->hw", w, slopes_x) * osc
        sy = torch.einsum("k,khw->hw", w, slopes_y) * osc
        moving = field.abs() * (0.55 + 0.45 * abs(osc))
        spec = torch.exp(-((sx - 0.35) ** 2 + (sy - 0.25) ** 2) / 0.03)
        plate = (
            glass
            + 0.32 * moving[..., None] ** 1.5 * motion_c
            + 0.4 * spec[..., None] * spec_c * (0.3 + moving[..., None])
        )
        emission = torch.zeros(HEIGHT, WIDTH, 3, device=device)
        emission[PY0 : PY0 + PLATE, PX0 : PX0 + PLATE] = rim

        # Sand: the current note's flight, closed form in t.
        k = max(i for i in range(len(MODES)) if SWITCH[i] <= t)
        plan = plans_t[k]
        prog = ((t - SWITCH[k] - plan["delay"]) / plan["length"]).clamp(0, 1)
        e = ease(prog)
        pos = plan["start"] + (plan["end"] - plan["start"]) * e[:, None]
        d = plan["end"] - plan["start"]
        normal = torch.stack([-d[:, 1], d[:, 0]], 1)
        normal = normal / normal.norm(dim=1, keepdim=True).clamp_min(1e-6)
        side = plan["wobble"] * torch.sin(np.pi * 2 * prog + plan["phase"]) * (1 - prog)
        pos = pos + normal * side[:, None]
        hop = (
            torch.sin(np.pi * plan["hops"] * prog).abs()
            * (1 - prog) ** 1.5
            * plan["height"]
        )
        px = PX0 + pos[:, 0] * PLATE
        py = PY0 + pos[:, 1] * PLATE - HOP_PX * hop
        glint = 1 + 0.25 * torch.sin(2 * np.pi * twinkle_f * t + twinkle_p)
        bright = 0.32 * sparkle * glint * (1 + 1.6 * hop)
        sand = torch.zeros(HEIGHT, WIDTH, 3, device=device)
        splat(sand, px, py, bright[:, None] * sand_c)

        emission = emission + sand
        glow = (
            0.5 * blur(emission, tight)
            + 0.35 * wide_blur(emission, 12.0, 4)
            + 0.3 * wide_blur(emission, 44.0, 8)
        )
        img = background.clone()
        img[PY0 : PY0 + PLATE, PX0 : PX0 + PLATE] += plate
        img = img + 0.85 * emission + glow
        img = 1 - torch.exp(-EXPOSURE * img)

        # Text.
        for pair, a, b in tops:
            put(img, pair, TOP_Y, window(t, a, b))
        for eq, lab, a, b in notes:
            alpha = window(t, a, b, 0.25)
            put(img, eq, EQ_Y, alpha)
            put(img, lab, LABEL_Y, alpha)

        img = img * (1 - smoothstep((t - (DURATION - FADE_OUT)) / FADE_OUT))
        return img * 255.0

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
    track = soundtrack(plans, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def note_pitches():
    """MIDI note per figure: D3 times (n² + m²) / 20, rounded to the nearest scale note."""
    scale = Scale(ROOT, MODE)
    allowed = np.array([scale.note(d) for d in range(0, 20)])
    base = MODES[0][0] ** 2 + MODES[0][1] ** 2
    out = []
    for n, m, _ in MODES:
        target = ROOT + 12 * np.log2((n * n + m * m) / base)
        note = int(allowed[np.argmin(np.abs(allowed - target))])
        if out and note <= out[-1]:
            note = int(allowed[allowed > out[-1]][0])
        out.append(note)
    return out


def soundtrack(plans, rng):
    """Bowed notes per figure over a choir drone, plus a sand hiss from grains in flight."""
    track = audio.silence(DURATION)
    pitches = note_pitches()
    # Drone: D and A, soft choir "u", the whole length.
    for midi, vel in ((ROOT - 12, 0.22), (ROOT - 5, 0.14), (ROOT, 0.12)):
        hz = float(audio.midi_to_hz(midi))
        audio.add(
            track,
            audio.choir(hz, DURATION - 2.0, vel, attack=1.2, release=2.0, vowel="u"),
            0.0,
            circular=False,
        )
    # One bowed note per figure, from when the sand lifts to the next note.
    for k, midi in enumerate(pitches):
        start = max(SWITCH[k], 0.0)
        end = SWITCH[k + 1] if k + 1 < len(MODES) else DURATION - 1.4
        hz = float(audio.midi_to_hz(midi))
        held = max(end - start - 0.4, 0.5)
        attack = 0.15 if k == 0 else 0.35
        note = audio.strings(
            hz, held, 0.30, attack=attack, release=1.6, brightness=0.35
        )
        audio.add(track, note, start, circular=False)
        under = audio.strings(hz / 2, held, 0.14, attack=attack + 0.2, release=1.8)
        audio.add(track, under, start, circular=False)
    # Sand hiss: ticks whose rate follows the grains in flight.
    times = np.arange(0.0, DURATION, 0.01)
    rate = 160.0 * moving_fraction(plans, times)
    count = rng.poisson(rate * 0.01)
    for t0, c in zip(times, count):
        for _ in range(int(c)):
            when = t0 + 0.01 * rng.random()
            tick = audio.tick(
                rng, velocity=0.05 + 0.05 * rng.random(), decay=0.012, tone=2500.0
            )
            audio.add(
                track, audio.pan(tick, rng.uniform(-0.6, 0.6)), when, circular=False
            )
    track = audio.lowpass(track, 6000.0, order=4, circular=False)
    track = audio.reverb(track, rng, rt60=4.0, wet=0.4, tone=4000.0, circular=False)
    logger.info(f"Soundtrack: notes {pitches} (MIDI)")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
