"""
The Room You Can't Light

A room of mirrors that no lamp can fully light. Three coloured lights drift
around the central hall and their light bounces off the walls forever, yet the
two side wings stay pitch black, though they open wide onto the glowing domes.

The trick is Roger Penrose's, from 1958. Each dome is half an ellipse, and
the thin walls end exactly at its two focal points. In an elliptical mirror, a
ray passing between the foci always bounces back between them; a ray passing
outside them stays outside. Light from the hall can only fall back into the
hall, wherever the lamp stands.

Then two more lights are lit in the wings. Wherever they wander, they light
both wings, even the far one, but never the hall between them. Two worlds in
one room that never meet. Then, one by one, the lights go out.

The music changes chord as each world lights up, with one soft note for
every new light.

Made with Python & PyTorch. Sound synthesized in NumPy.
#penroseunilluminableroom #optics #billiards #mathart #randomplots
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
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "A room no light can fill"
HOOK_Y = 560
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0
FRAME_COUNT = frame_count(DURATION)

# --- The room (px, y up, origin at the centre of the frame) ------------------------
SEMI_A, SEMI_B = 515.0, 400.0  # each dome is the half-ellipse x^2/a^2 + y'^2/b^2 = 1
HALF_H = 505.0  # the domes' flat sides sit at y = +-HALF_H
FOCUS = float(np.sqrt(SEMI_A**2 - SEMI_B**2))  # the partitions stand at x = +-FOCUS
WING_X = (FOCUS + SEMI_A) / 2  # centre line of each wing
CENTRE = (WIDTH / 2, HEIGHT / 2)

# --- The lights -----------------------------------------------------------------------
# Each wanders on a Lissajous path inside its region: centre (px), amplitude (px),
# cycles over the clip, phase (rad), then lit at s and its colour in linear RGB.
LIGHTS = (
    dict(
        home="hall",
        centre=(0, -170),
        amp=(250, 290),
        cycles=(1.4, 1.0),
        phase=(0.0, -1.2),
        lit=0.0,
        off=13.1,
        colour=(1.0, 0.46, 0.10),
        gain=0.45,
    ),
    dict(
        home="hall",
        centre=(0, 170),
        amp=(240, 280),
        cycles=(1.1, 1.5),
        phase=(2.2, 0.4),
        lit=1.6,
        off=12.45,
        colour=(1.0, 0.14, 0.40),
        gain=0.75,
    ),
    dict(
        home="hall",
        centre=(0, 0),
        amp=(230, 420),
        cycles=(0.8, 1.2),
        phase=(4.0, 2.6),
        lit=3.2,
        off=11.8,
        colour=(0.40, 1.0, 0.22),
        gain=0.7,
    ),
    dict(
        home="wing",
        centre=(-WING_X, 0),
        amp=(52, 410),
        cycles=(1.6, 1.0),
        phase=(1.0, 0.0),
        lit=6.0,
        off=11.15,
        colour=(0.10, 0.70, 1.0),
        gain=0.85,
    ),
    dict(
        home="wing",
        centre=(WING_X, 0),
        amp=(52, 410),
        cycles=(1.3, 0.85),
        phase=(3.0, 3.1),
        lit=8.0,
        off=10.5,
        colour=(0.55, 0.28, 1.0),
        gain=0.85,
    ),
)
OFF_SPEED = 2400.0  # px/s: the dark front chasing a switched-off light's last rays
RAYS = 3000  # per light, at fixed angles so the texture moves smoothly with the lamp
SPEED = 900.0  # px of path per second, while a light's first rays spread out
HEAD_START = 0.0  # px the first light's rays have already run at t = 0
REACH = 3600.0  # px of path drawn per ray once the light has spread
FADE_LEN = 1000.0  # px: rays dim as exp(-path / FADE_LEN), like light losing energy
STEP = 1.5  # px between samples along each ray
MAX_BOUNCES = 80  # grazing rays that hop more often than this stop early
CHUNK = 400  # samples per ray per GPU batch

# --- Look -----------------------------------------------------------------------------
BACKGROUND = (0.012, 0.010, 0.016)
EXPOSURE, GAMMA = 0.42, 0.8  # light = 1 - exp(-EXPOSURE * density^GAMMA)
SOFT = 1.0  # px blur of the ray density
SPARK_TRAIL, SPARK_GAIN = (
    28,
    0.06,
)  # samples of comet trail at each spreading ray's head
GLOWS = ((10.0, 2, 0.10), (40.0, 8, 0.06))  # (sigma px, shrink, gain) halos
WALL_COLOUR, WALL_ALPHA, WALL_WIDTH = (0.86, 0.80, 0.70), 0.7, 3
FLAME_SIGMA = 7.0  # px

# --- Sound ----------------------------------------------------------------------------
SOUNDS = {  # --audio-only tag: (bed, accent)
    "glow": ("choir", "bell"),
    "strings": ("strings", "pluck"),
    "drone": ("drone", "piano"),
}
SOUND = "strings"  # the default; an --audio-only tag naming another wins
ROOTS = range(50, 56)  # home key, MIDI


def position(light: dict, seconds: float) -> tuple[float, float]:
    u = seconds / DURATION * 2 * np.pi
    return tuple(
        c + a * np.sin(k * u + p)
        for c, a, k, p in zip(
            light["centre"], light["amp"], light["cycles"], light["phase"]
        )
    )


def gone(light: dict, seconds: float) -> float:
    """How much of a light's path is already dark: 0 until it is switched off."""
    return max(0.0, OFF_SPEED * (seconds - light["off"]))


def reach(light: dict, seconds: float) -> float:
    """How far a light's rays run at `seconds`: spreading at SPEED, then REACH."""
    if seconds < light["lit"]:
        return 0.0
    head = HEAD_START if light["lit"] == 0 else 0.0
    return min(REACH, head + SPEED * (seconds - light["lit"]))


def wall_hit(p: torch.Tensor, d: torch.Tensor):
    """Distance along d from each p (inside the room) to the next wall, and its normal."""
    best = torch.full_like(p[:, 0], float("inf"))
    normal = torch.zeros_like(p)
    for side in (1.0, -1.0):  # the two domes, centred at (0, +-HALF_H)
        qx, qy = p[:, 0], p[:, 1] - side * HALF_H
        dx, dy = d[:, 0], d[:, 1]
        qa = dx**2 / SEMI_A**2 + dy**2 / SEMI_B**2
        qb = 2 * (qx * dx / SEMI_A**2 + qy * dy / SEMI_B**2)
        qc = qx**2 / SEMI_A**2 + qy**2 / SEMI_B**2 - 1
        disc = qb * qb - 4 * qa * qc
        root = torch.sqrt(disc.clamp_min(0))
        for s in ((-qb - root) / (2 * qa), (-qb + root) / (2 * qa)):
            y = qy + s * dy
            ok = (disc > 0) & (s > 1e-6) & (side * y >= -1e-9) & (s < best)
            best = torch.where(ok, s, best)
            n = torch.stack([(qx + s * dx) / SEMI_A**2, y / SEMI_B**2], 1)
            n = n / n.norm(dim=1, keepdim=True)
            normal = torch.where(ok[:, None], n, normal)
    across = torch.tensor([1.0, 0.0], dtype=p.dtype, device=p.device)
    for x in (SEMI_A, -SEMI_A, FOCUS, -FOCUS):  # outer walls and the two partitions
        s = (x - p[:, 0]) / d[:, 0]
        y = p[:, 1] + s * d[:, 1]
        ok = (s > 1e-6) & (y.abs() <= HALF_H) & (s < best)
        best = torch.where(ok, s, best)
        normal = torch.where(ok[:, None], across, normal)
    return best, normal


def trace(sources: torch.Tensor, angles: torch.Tensor, lengths: torch.Tensor, bounces):
    """
    Bounce one ray per row of `sources`/`angles` until it has run its `lengths`
    px (or `bounces` reflections): the arc length at which each straight segment
    starts, its start point and direction, (rays, segments) tensors, plus the arc
    length where each ray's traced path ends.
    """
    p = sources.clone()
    d = torch.stack([torch.cos(angles), torch.sin(angles)], 1)
    s = torch.zeros_like(angles)
    keep = [(s, p, d)]
    for _ in range(bounces):
        active = s <= lengths
        if not bool(active.any()):
            break
        step, n = wall_hit(p, d)
        p = torch.where(active[:, None], p + step[:, None] * d, p)
        reflected = d - 2 * (d * n).sum(1, keepdim=True) * n
        reflected = reflected / reflected.norm(dim=1, keepdim=True)
        d = torch.where(active[:, None], reflected, d)
        s = torch.where(active, s + step, torch.full_like(s, float("inf")))
        keep.append((s, p, d))
    step, _ = wall_hit(p, d)
    end = torch.where(s <= lengths, s + step, lengths)  # cut short after `bounces`
    starts, points, dirs = (torch.stack(k, 1) for k in zip(*keep))
    return starts, points, dirs, torch.minimum(end, lengths)


def in_wing(x, y):
    return (x.abs() > FOCUS) & (x.abs() < SEMI_A) & (y.abs() < HALF_H)


def in_hall(x, y):
    return (x.abs() < FOCUS) & (y.abs() < HALF_H)


def walls() -> np.ndarray:
    """The mirrors as an alpha mask (H, W), drawn at 4x and shrunk."""
    big = np.zeros((HEIGHT * 4, WIDTH * 4), np.uint8)
    u = np.linspace(0, np.pi, 1500)
    dome = np.stack([SEMI_A * np.cos(u), HALF_H + SEMI_B * np.sin(u)], 1)
    outline = np.concatenate([dome, dome[::-1] * [1, -1]])
    lines = [outline]
    for x in (FOCUS, -FOCUS):
        lines.append(np.array([[x, HALF_H], [x, -HALF_H]]))
    for pts, closed in zip(lines, (True, False, False)):
        pix = np.stack([CENTRE[0] + pts[:, 0], CENTRE[1] - pts[:, 1]], 1)
        cv2.polylines(
            big,
            [np.round(pix * 16 * 4).astype(np.int32)],
            closed,
            255,
            WALL_WIDTH * 4,
            cv2.LINE_AA,
            4,
        )
    for x in (FOCUS, -FOCUS):  # the foci, where the partitions end
        for y in (HALF_H, -HALF_H):
            centre = (int(4 * (CENTRE[0] + x)), int(4 * (CENTRE[1] - y)))
            cv2.circle(big, centre, 4 * WALL_WIDTH * 2, 255, -1, cv2.LINE_AA)
    mask = cv2.resize(big, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return mask.astype(np.float32) / 255.0


def soundtrack(sound: str, rng: np.random.Generator):
    """
    An ambient loop on the timeline of the picture: no beat, no note per
    bounce. A sustained bed holds a chord per chapter -- I while the hall
    lights come on, vi when the first wing light proves the wings are a world
    of their own, IV with the second, I again as the lights go out -- and its
    lowpass opens as the room fills with light and closes as it empties.
    The lights go out last-lit first, each with a softer accent falling down
    the home chord. Each light gets one soft accent when it is lit, on a tone of the chord
    that is sounding, panned to where it stands (x / SEMI_A); hall lights sit
    in the middle register, wing lights an octave lower. A long delay and room.

    `sound` picks the voices (SOUNDS): "glow" pad + "u" choir + bells,
    "strings" a string section + harp plucks, "drone" a low pad drone + felt
    piano. A loop: every voice and tail wraps round (circular), so the final
    I chord flows back into the opening one.
    """
    bed_voice, accent = SOUNDS[sound]
    root = int(rng.choice(ROOTS))
    scale = Scale(root, "major")
    track = audio.silence(DURATION)
    wings = sorted(light["lit"] for light in LIGHTS if light["home"] == "wing")
    first_off = min(light["off"] for light in LIGHTS)
    chapters = [  # (degree, start, end)
        (0, 0.0, wings[0] + 0.4),
        (5, wings[0] - 0.4, wings[1] + 0.4),
        (3, wings[1] - 0.4, first_off + 0.6),
        (0, first_off - 0.4, DURATION),
    ]
    bed = audio.silence(DURATION)
    for c, (degree, start, end) in enumerate(chapters):
        notes = scale.chord(degree, 4 if c == len(chapters) - 1 else 3, octave=-1)
        if c == len(chapters) - 1:
            notes[-1] = scale.note(degree + 8, -1)  # add9 instead of the 7th
        attack = 0.6 if start == 0.0 else 1.8
        for i, midi in enumerate(notes):
            hz = float(audio.midi_to_hz(midi))
            if bed_voice == "strings":
                held = audio.strings(hz, end - start, 0.22, attack=attack, release=2.4)
            else:
                held = audio.pad(hz, end - start, 0.26, attack=attack, release=2.4)
            pos = 0.45 * (i - (len(notes) - 1) / 2)
            audio.add(bed, audio.pan(held[:, 0], pos), start, circular=True)
        low = float(audio.midi_to_hz(notes[0] - 12))
        audio.add(
            bed, audio.pad(low, end - start, 0.28, attack=attack), start, circular=True
        )
    seconds = np.arange(len(bed)) / audio.SAMPLE_RATE
    last_lit = max(light["lit"] for light in LIGHTS)
    t = np.interp(seconds, [0, last_lit, first_off, DURATION], [0, 1, 1, 0])[:, None]
    dark = audio.lowpass(bed, 450.0, circular=True)
    bright = audio.lowpass(bed, 2200.0, circular=True)
    track += dark * (1 - t) + bright * t
    if bed_voice == "choir":
        for midi in scale.chord(0, 3):
            voice = audio.choir(
                float(audio.midi_to_hz(midi)),
                DURATION - 0.5,
                0.14,
                attack=3.0,
                release=3.0,
                vowel="u",
            )
            audio.add(track, voice, 0.3, circular=True)
    elif bed_voice == "drone":
        drone = audio.pad(float(audio.midi_to_hz(root - 24)), DURATION, 0.3, attack=1.0)
        audio.add(track, drone, 0.0, circular=True)

    tones = {0: (0, 2, 4), 5: (5, 7, 9), 3: (3, 5, 7)}  # chord tones per chapter
    for n, light in enumerate(LIGHTS):
        lit = light["lit"]
        degree = next(d for d, s, e in reversed(chapters) if s <= lit + 0.4)
        tone = tones[degree][n % 3]
        octave = 0 if light["home"] == "hall" else -1
        hz = scale.hz(tone, octave)
        if accent == "bell":
            note = audio.bell(hz, 0.3, length=6.0)
        elif accent == "pluck":
            note = audio.pluck(hz, 0.4, length=4.0)
        else:
            note = audio.piano(hz, 0.34, length=5.0)
        x, _ = position(light, lit)
        audio.add(track, audio.pan(note, 0.7 * x / SEMI_A), lit + 0.03, circular=True)
    # The lights going out, last lit first: a falling line down the home chord.
    outs = sorted(LIGHTS, key=lambda light: light["off"])
    for n, light in enumerate(outs):
        hz = scale.hz((4, 2, 1, 0, -3)[n] if len(outs) == 5 else -n, 0)
        velocity = 0.32 - 0.03 * n
        if accent == "bell":
            note = audio.bell(hz, velocity, length=6.0)
        elif accent == "pluck":
            note = audio.pluck(hz, velocity + 0.05, length=4.0)
        else:
            note = audio.piano(hz, velocity, length=5.0)
        x, _ = position(light, light["off"])
        audio.add(track, audio.pan(note, 0.7 * x / SEMI_A), light["off"], circular=True)
    track = audio.highpass(track, 50.0, circular=True)
    track = audio.delay(track, 0.5, feedback=0.42, wet=0.24, circular=True)
    track = audio.reverb(track, rng, rt60=5.5, wet=0.45, tone=3800.0, circular=True)
    logger.info(f"Ambient soundtrack ({sound}): root MIDI {root}")
    return audio.master(track, loop=True)


def generate(settings: ImageProcessingSettings = None):
    """
    Penrose's unilluminable room, lit by five wandering coloured lights.

    The room fills the frame: two half-ellipses (semi-axes SEMI_A, SEMI_B)
    with flat sides at y = +-HALF_H, joined by vertical outer walls at
    x = +-SEMI_A, plus two two-sided partitions at x = +-FOCUS =
    +-sqrt(a^2 - b^2) from one dome's focus to the other's. A chord of an
    ellipse that crosses the major axis between the foci reflects into another
    such chord (its caustic is a confocal hyperbola); one that crosses outside
    them stays outside (a confocal ellipse). Reflection in the flat side
    preserves this, so the domes return light from the hall (|x| < FOCUS) to
    the hall and light from the wings (FOCUS < |x| < SEMI_A) to the wings, from
    any point of either: three lights wander the hall and never light the
    wings, two wander the wings and never light the hall (`leaks` counts
    forbidden samples at a few times; 0).

    Each light follows a Lissajous path inside its region (`position`). A frame is a pure function of t:
    every lit light sends RAYS rays at fixed angles (one random phase per light
    from settings.rng, so the hair-fine texture slides with the lamp instead of
    flickering) from where it is now; all rays are traced together on the GPU
    in float64 (`trace`: quadratic for the domes, linear for the walls) to
    `reach` px of path -- growing at SPEED for a newly lit light, so its first
    rays visibly spread out with comet heads, then REACH. Every ray is sampled
    every STEP px, weighted exp(-path / FADE_LEN) and bincounted per light into
    a density image; the lights' colours are tone-mapped together as
    1 - exp(-EXPOSURE * density^GAMMA), glowed, and the mirrors and foci laid
    on top.

    A loop (t = frame / FRAME_COUNT): from 10.5 s the lights go out one by one, last lit first (each light's
    `off`): the lamp and its flame vanish and a dark front runs out along its
    rays at OFF_SPEED (`gone`), chasing the last light round the mirrors,
    and amber's last light fades as the clip wraps to frame 0, where amber is
    lit again from nothing. Lights are invisible while off, so their paths
    need no whole cycles.

    Render: ~0.1 s a frame on an RTX 5060 (sequential, GPU).
    The posted render uses --seed 0 (the default); soundtrack: see SOUNDS.
    """
    settings = settings or ImageProcessingSettings(1)
    phases = [settings.rng.uniform(0, 2 * np.pi / RAYS) for _ in LIGHTS]

    if not settings.audio_only:
        device = select_device()
        to = dict(device=device, dtype=torch.float32)
        f64 = dict(device=device, dtype=torch.float64)
        count = len(LIGHTS)
        base_angles = [p + 2 * np.pi * torch.arange(RAYS, **f64) / RAYS for p in phases]
        colours = torch.tensor(
            [
                [g * c for c in light["colour"]]
                for light, g in zip(LIGHTS, (light["gain"] for light in LIGHTS))
            ],
            **to,
        )
        area = (4 * SEMI_A * HALF_H) + np.pi * SEMI_A * SEMI_B  # px^2
        scale = STEP * area / (RAYS * FADE_LEN)
        soft = gaussian_kernel(SOFT, device)
        wall = torch.tensor(walls(), **to)[..., None]
        wall_rgb = torch.tensor(WALL_COLOUR, **to)
        background = torch.tensor(BACKGROUND, **to)
        yy, xx = torch.meshgrid(
            torch.arange(HEIGHT, **to), torch.arange(WIDTH, **to), indexing="ij"
        )
        pixels = HEIGHT * WIDTH

    def light_field(seconds: float, check: bool = False):
        """Per-light density and spark images (count, H*W) at `seconds`."""
        lit = [
            i
            for i, light in enumerate(LIGHTS)
            if seconds >= light["lit"] and gone(light, seconds) < REACH
        ]
        density = torch.zeros(count * pixels, **to)
        sparks = torch.zeros(count * pixels, **to)
        leaks = 0
        if not lit:
            return density.view(count, -1), sparks.view(count, -1), leaks
        src = torch.cat(
            [
                torch.tensor(position(LIGHTS[i], seconds), **f64).expand(RAYS, 2)
                for i in lit
            ]
        )
        angles = torch.cat([base_angles[i] for i in lit])
        caps = torch.cat(
            [torch.full((RAYS,), reach(LIGHTS[i], seconds), **f64) for i in lit]
        )
        owner = torch.cat(
            [torch.full((RAYS,), i, device=device, dtype=torch.long) for i in lit]
        )
        dark = torch.cat(
            [torch.full((RAYS,), gone(LIGHTS[i], seconds), **to) for i in lit]
        )
        spreading = caps < REACH
        starts, points, dirs, ends = trace(src, angles, caps, MAX_BOUNCES)
        starts = torch.where(torch.isinf(starts), torch.full_like(starts, 1e30), starts)
        starts, points, dirs = starts.float(), points.float(), dirs.float()
        ends, caps = ends.float(), caps.float()
        offset = (owner * pixels)[:, None]
        n_rays = starts.shape[0]
        samples = int(float(ends.max()) / STEP) + 1
        trail = SPARK_TRAIL * STEP
        for j0 in range(0, samples, CHUNK):
            j = torch.arange(j0, min(samples, j0 + CHUNK), **to)
            query = (j * STEP)[None, :].expand(n_rays, -1).contiguous()
            k = (torch.searchsorted(starts, query, right=True) - 1).clamp_min(0)
            s0 = starts.gather(1, k)
            x = points[..., 0].gather(1, k) + (query - s0) * dirs[..., 0].gather(1, k)
            y = points[..., 1].gather(1, k) + (query - s0) * dirs[..., 1].gather(1, k)
            live = (query <= ends[:, None]) & (query >= dark[:, None])
            if check:
                home_hall = torch.tensor(
                    [LIGHTS[i]["home"] == "hall" for i in lit], device=device
                ).repeat_interleave(RAYS)[:, None]
                bad = torch.where(home_hall, in_wing(x, y), in_hall(x, y)) & live
                leaks += int(bad.sum())
            px = torch.round(CENTRE[0] + x).clamp(0, WIDTH - 1).long()
            py = torch.round(CENTRE[1] - y).clamp(0, HEIGHT - 1).long()
            index = (py * WIDTH + px + offset).reshape(-1)
            weight = torch.exp(-query / FADE_LEN) * live
            density.index_add_(0, index, weight.reshape(-1))
            if bool(spreading.any()):
                behind = caps[:, None] - query
                head = (behind >= 0) & (behind < trail) & live & spreading[:, None]
                w = (0.15 + 0.85 * (1 - behind / trail)) * head
                sparks.index_add_(0, index, w.reshape(-1))
        return density.view(count, -1), sparks.view(count, -1), leaks

    def render(frame: int) -> torch.Tensor:
        seconds = frame / FRAME_COUNT * DURATION  # a loop: t = DURATION is frame 0
        density, sparks, _ = light_field(seconds)
        linear = (density.T * scale) @ colours
        spark_rgb = sparks.T @ colours
        linear = blur(linear.view(HEIGHT, WIDTH, 3), soft)
        linear = linear + SPARK_GAIN * 40 * blur(spark_rgb.view(HEIGHT, WIDTH, 3), soft)
        for i, light in enumerate(LIGHTS):
            if seconds < light["lit"]:
                continue
            x, y = position(light, seconds)
            r2 = (xx - CENTRE[0] - x) ** 2 + (yy - CENTRE[1] + y) ** 2
            flame = torch.exp(-r2 / (2 * FLAME_SIGMA**2))[..., None]
            on = float(smoothstep((seconds - light["lit"]) / 0.3))
            on *= 1 - float(smoothstep((seconds - light["off"]) / 0.25))
            if on <= 0:
                continue
            flicker = 1 + 0.12 * np.sin(11.3 * seconds + 2 * i) * np.sin(3.7 * seconds)
            linear = linear + 6.0 * on * flicker * flame * colours[i] / light["gain"]
        glow = sum(g * wide_blur(linear, sigma, f) for sigma, f, g in GLOWS)
        light = 1 - torch.exp(-EXPOSURE * (linear.clamp_min(0) ** GAMMA + glow))
        image = background + (1 - background) * light
        image = image * (1 - WALL_ALPHA * wall) + WALL_ALPHA * wall * wall_rgb
        return image.clamp(0, 1) * 255.0

    if not settings.audio_only:
        for seconds in (2.0, 9.0, DURATION):
            logger.info(
                f"Leak check at {seconds:.0f} s: {light_field(seconds, True)[2]}"
            )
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
