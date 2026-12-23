"""
2027 Is Prime

Every whole number from 1 to 2029, wound into a spiral, then put through the oldest algorithm in
mathematics: the Sieve of Eratosthenes. Each prime knocks out its multiples (2 takes every
second number, 3 every third, and so on), and whatever is left standing is a prime number.

You only need to sieve with the primes up to 43, because 47² = 2209 is already past 2029. The
last number to fall is 2021 = 43 × 47. Two beads at the edge survive: 2027, the 307th prime,
and 2029. So the new year opens on a pair of twin primes. Every year around them breaks
into smaller factors (2025 = 3⁴ × 5², 2028 = 2² × 3 × 13²); the last prime year was 2017,
and the next one after 2029 is 2039.

Look at the survivors lining up along diagonals: this is the Ulam spiral, first doodled by
Stanisław Ulam in 1963. Why prime numbers favour those lines is still only conjectured.

Happy New Year!

Listen: each prime in the sieve plays a note as it starts, higher and sooner every time. When
2027 lights up the horns come in, and every firework cracks as it bursts.

Made with Python, NumPy, PyTorch & OpenCV. Sound synthesized in NumPy.
#ulamspiral #primenumbers #mathart #generativeart #randomplots
"""

import gc

import numpy as np
import torch
import torch.nn.functional as F

from common import audio
from common.gpu import blur, gaussian_kernel, select_device, splat, wide_blur
from common.image_processing import ImageProcessingSettings
from common.music import Scale, beat
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    frame_count,
    hook_alpha,
    latex_mask,
    render_frames,
    smoothstep,
)

DURATION = 15.0
COVER_SECONDS = (
    12.0  # grid cover (tools.post_reel): 2027, its factorised neighbours, the greeting
)
FRAME_COUNT = frame_count(DURATION)

HOOK = "Is 2027 a prime number?"
HOOK_Y = 300
HOOK_COLOUR = "#f4f0e7"

# --- The numbers -------------------------------------------------------------------
N = 2029  # 1 .. N on the spiral: 45 x 45 = 2025 fills a square, 2026-2029 start the next ring
YEAR, TWIN = 2027, 2029
SIEVE = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43)  # 47^2 = 2209 > N

# --- Timeline (s) ------------------------------------------------------------------
# Sweep k starts after gaps FIRST_GAP * GAP_RATIO^k and lasts max(SWEEP_LONG * ...^k, MIN).
SIEVE_START, FIRST_GAP, GAP_RATIO = 0.6, 0.82, 0.78
SWEEP_LONG, SWEEP_RATIO, SWEEP_MIN = 1.25, 0.8, 0.38
FLASH = 0.2  # s: a crossed-out bead's flash decays with this time constant
FALL = 0.28  # s: a crossed-out bead dims to a ghost over this long
# Survivors turn gold: start, spread from the centre to the edge, ramp.
GOLD_WAVE = (4.7, 0.5, 0.3)
FLARE = 5.0  # 2027 and 2029 flare up
ZOOM = (5.0, 9.4)  # the camera flies to 2027
DRIFT = 0.1  # and keeps pushing in this much more until the end
TEXT = [  # (tex, em px, y, fade-in start), centred
    (r"$2027\ \mathrm{is\ prime}$", 104, 270, 4.95),
    (
        r"$\mathrm{the\ }307\mathrm{th\ prime{,}\ and\ }2029\mathrm{\ is\ its\ twin}$",
        44,
        400,
        6.0,
    ),
]
# The neighbouring years, factorised, one line at a time down the left side.
YEARS = range(2025, 2030)
YEARS_X, YEARS_Y, YEARS_STEP, YEARS_EM = 64, 500, 72, 52
YEARS_IN, YEARS_EVERY = 6.6, 0.3  # s: first line, then one more every this long
# The greeting under them: (words, y), then em px and the fade-in start.
GREETING = (("Happy", 920), ("New Year", 1040))
GREETING_EM, GREETING_IN = 116, 9.4
TEXT_FADE = 0.45
# Dark band behind the opening line and the list: rows fully dark, soft edge px, strength.
HOOK_BAND, HOOK_BAND_EDGE, HOOK_BAND_DARK = (270, 490), 110.0, 0.86
LIST_Y, LIST_EM, LIST_OUT = 420, 46, (4.75, 5.2)  # the growing list of sieving primes
END_FADE = 0.4  # s: fade to black at the very end

# --- Layout ------------------------------------------------------------------------
CELL0 = 1000 / 46  # px per cell before the zoom: the spiral is 46 cells wide
ANCHOR = np.array([WIDTH / 2, HEIGHT / 2])
START_CENTRE = np.array([0.5, 3.0])  # world point at the anchor at t = 0
TARGET = np.array([23.0, -20.0])  # between 2027 and 2029
TARGET_END = np.array([830.0, 1000.0])  # where TARGET sits on screen after the zoom
CELL_END = 118.0  # px per cell after the zoom
BEAD = 0.4  # bead radius in cells
LABEL_FROM = (52.0, 80.0)  # px per cell over which the numbers on the beads fade in
LABEL_EM = 0.31  # label size, in cells
# The thread 1, 2, 3, ...: fades out between these times (s), having reached this n.
THREAD = (2.0, 2.7, 520)
BREATH = 0.05  # slow zoom over the sieve
# The opening close-up of 1 holds, then pulls back by OPEN (s); px per cell at the start.
OPEN, OPEN_HOLD, CELL_OPEN = 2.1, 0.35, 92.0

# --- Look: dark glass --------------------------------------------------------------
BG_TOP, BG_BOTTOM = "#0a0e20", "#020308"
UNTESTED = "#7fa8ff"  # a bead not yet decided
GOLD = "#ffbe4d"  # a prime
WHITE_GOLD = "#fff1c8"  # 2027 and 2029
SIEVE_COLOURS = ["#38d6ff", "#5b7cff", "#a36bff", "#ff5fb4", "#ff7a4a", "#2fe3b0"]
FIREWORK_COLOURS = ["#ffd27a", "#fff4dc", "#ff8fb8", "#7fe3ff", "#ffb347", "#c8a6ff"]
TEXT_COLOUR = np.array([244, 240, 231], np.float32) / 255  # RGB
LIGHT = np.array([-0.55, 0.83]) / np.hypot(0.55, 0.83)  # from the top left (world y up)
EXPOSURE = 1.25
RING_LIFE, RING_RADIUS = 1.1, 320.0  # s, px: the flare rings
FIREWORK_TRAIL = 12  # samples of each particle's recent path
GPU_WORKERS = 6

# --- Soundtrack: a festive nu-disco one-shot whose drop lands on the flare of 2027 -----
STYLE = (
    "horns"  # "horns" (brass stabs) or "steel" (steel pans); an --audio-only tag wins
)
BPM = 126.0
ROOT, MODE = 62, "major"  # D major
CHORDS = (3, 4, 2, 5, 4)  # G, A, F sharp minor, B minor, A: one per bar from the drop
HOME_BEAT = 18  # beats after the drop: the home chord, left to ring
# The riff, bar by bar: (sixteenth, scale degree of its top note, length in sixteenths).
RIFF = (
    ((0, 9, 2), (3, 9, 1), (6, 11, 2), (10, 9, 1), (12, 7, 3)),
    ((0, 8, 2), (3, 8, 1), (6, 11, 2), (10, 10, 1), (12, 8, 3)),
    ((0, 11, 2), (3, 11, 1), (6, 13, 2), (10, 11, 1), (12, 9, 3)),
    ((0, 12, 2), (3, 11, 1), (6, 9, 2), (8, 11, 1), (10, 12, 1), (12, 14, 3)),
    ((0, 11, 1), (2, 11, 1), (4, 13, 1), (6, 13, 1)),
)


def rgb(colour: str) -> np.ndarray:
    return np.array([int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)], np.float32)


def ulam(n_max: int) -> np.ndarray:
    """(n_max + 1, 2) world positions: 1 at the origin, 2 to its right, then
    counter-clockwise (up, left, down, right) with run lengths 1, 1, 2, 2, 3, 3, ..."""
    pos = np.zeros((n_max + 1, 2))
    x = y = 0
    n, run, d = 1, 1, 0
    steps = ((1, 0), (0, 1), (-1, 0), (0, -1))
    while n < n_max:
        for _ in range(2):
            for _ in range(run):
                if n >= n_max:
                    break
                x, y = x + steps[d][0], y + steps[d][1]
                n += 1
                pos[n] = x, y
            d = (d + 1) % 4
        run += 1
    return pos


def sieve_schedule():
    """Start and length of each prime's sweep."""
    starts = SIEVE_START + np.concatenate(
        [[0], np.cumsum(FIRST_GAP * GAP_RATIO ** np.arange(len(SIEVE) - 1))]
    )
    lengths = np.maximum(SWEEP_LONG * SWEEP_RATIO ** np.arange(len(SIEVE)), SWEEP_MIN)
    return starts, lengths


def hits():
    """Every crossing-out of the sieve: (time, number, sweep index), and for each number
    the time it first falls (inf for primes) and the sweep that took it (-1)."""
    starts, lengths = sieve_schedule()
    times, numbers, sweeps = [], [], []
    for k, p in enumerate(SIEVE):
        m = np.arange(p * p, N + 1, p)
        u = (m - p * p) / max(N - p * p, 1)
        times.append(starts[k] + lengths[k] * u**0.9)
        numbers.append(m)
        sweeps.append(np.full(len(m), k))
    times, numbers, sweeps = map(np.concatenate, (times, numbers, sweeps))
    order = np.argsort(times, kind="stable")
    times, numbers, sweeps = times[order], numbers[order], sweeps[order]
    death = np.full(N + 1, np.inf)
    killer = np.full(N + 1, -1)
    for t, n, k in zip(times, numbers, sweeps):
        if death[n] == np.inf:
            death[n], killer[n] = t, k
    death[1] = 1.6  # 1 is not prime: it dims once the opening has shown it
    return times, numbers, sweeps, death, killer


def factor_tex(n: int) -> str:
    """'2024 = 2^{3} \\times 11 \\times 23' by trial division (or 'n\\ \\mathrm{is\\ prime}')."""
    factors, m, p = [], n, 2
    while p * p <= m:
        e = 0
        while m % p == 0:
            m, e = m // p, e + 1
        if e:
            factors.append(f"{p}^{{{e}}}" if e > 1 else str(p))
        p += 1
    if m > 1:
        factors.append(str(m))
    if len(factors) == 1 and "^" not in factors[0]:
        return rf"${n}\ \ \mathrm{{is\ prime}}$"
    return rf"${n} = " + r" \times ".join(factors) + "$"


def camera(s: float):
    """(px per cell, world point at the anchor) at time s: an opening pull-back from a
    close-up of 1 at the centre, a slow breath during the sieve, then a flight that
    brings TARGET to TARGET_END while zooming in."""
    breath = 1 + BREATH * smoothstep(s / ZOOM[0])
    cell0 = CELL0 * breath
    if s < OPEN:
        u = float(smoothstep((s - OPEN_HOLD) / (OPEN - OPEN_HOLD)))
        cell = float(
            np.exp(np.log(CELL_OPEN) + u * (np.log(cell0) - np.log(CELL_OPEN)))
        )
        one_px = ANCHOR + cell0 * (0 - START_CENTRE) * np.array([1, -1])
        one_px = ANCHOR + u * (one_px - ANCHOR)  # where 1 sits on screen
        return cell, -(one_px - ANCHOR) / cell * np.array([1, -1])
    u = float(smoothstep((s - ZOOM[0]) / (ZOOM[1] - ZOOM[0])))
    cell = float(np.exp(np.log(cell0) + u * (np.log(CELL_END) - np.log(cell0))))
    cell *= 1 + DRIFT * float(smoothstep((s - ZOOM[1]) / (DURATION - ZOOM[1])))
    start_px = ANCHOR + cell0 * (TARGET - START_CENTRE) * np.array([1, -1])
    target_px = start_px + u * (TARGET_END - start_px)
    centre = TARGET - (target_px - ANCHOR) / cell * np.array([1, -1])
    return cell, centre


def fireworks(rng):
    """Shells as arrays: burst time, world centre, particle velocities, colours, life.
    The first two burst out of 2029 and 2027; the rest fill the sky around them."""
    pos = ulam(N)
    shells = [(FLARE + 0.1, pos[TWIN], 15.0, 0), (FLARE + 0.3, pos[YEAR], 13.0, 1)]
    for t0 in np.linspace(6.3, 11.6, 7) + rng.uniform(-0.25, 0.25, 7):
        centre = TARGET + np.array([rng.uniform(-2.5, 1.8), rng.uniform(0.0, 6.0)])
        shells.append((t0, centre, rng.uniform(7.0, 9.5), int(rng.integers(0, 6))))
    t0s, centres, vels, cols, lives, phases, rises = [], [], [], [], [], [], []
    for t0, centre, speed, colour in shells:
        count = 700
        v = rng.normal(size=(count, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)  # a sphere seen from the side
        v = v[:, :2] * speed * rng.uniform(0.85, 1.0, (count, 1))
        second = (colour + 1 + rng.integers(0, 5)) % 6
        mix = rng.random(count) < 0.3
        c = np.where(
            mix[:, None], rgb(FIREWORK_COLOURS[second]), rgb(FIREWORK_COLOURS[colour])
        )
        t0s.append(np.full(count, t0))
        centres.append(np.repeat(centre[None], count, 0))
        vels.append(v)
        cols.append(c)
        lives.append(rng.uniform(1.5, 2.3, count))
        phases.append(rng.uniform(0, 2 * np.pi, count))
        rises.append(np.full(count, t0 > FLARE + 0.5))
    return [
        np.concatenate(a).astype(np.float32)
        for a in (t0s, centres, vels, cols, lives, phases, rises)
    ]


def brass(freq, length, velocity=0.6, bright=1.0):
    """
    A synth horn: three detuned saws whose upper harmonics bloom just after the attack
    and close again, with a small scoop up into the note. STEREO (samples, 2).
    """
    release = 0.09
    t = np.arange(int((length + release) * audio.SAMPLE_RATE)) / audio.SAMPLE_RATE
    bloom = (1 - np.exp(-t / 0.018)) * (0.45 + 0.55 * np.exp(-t / 0.22)) * bright
    scoop = 2.0 ** (-0.5 * np.exp(-t / 0.016) / 12)
    out = np.zeros((len(t), 2))
    for cents, left, right in ((-8, 0.8, 0.3), (0, 0.6, 0.6), (8, 0.3, 0.8)):
        phase = 2 * np.pi * freq * 2 ** (cents / 1200) * np.cumsum(scoop)
        phase /= audio.SAMPLE_RATE
        voice = np.zeros_like(t)
        for k in range(1, 23):
            if k * freq > 12000:
                break
            cutoff = 500 + 4200 * bloom
            voice += np.sin(k * phase + cents) / k / (1 + (k * freq / cutoff) ** 2)
        out += voice[:, None] * np.array([left, right])
    gate = np.clip(t / 0.006, 0, 1) * np.clip((length + release - t) / release, 0, 1)
    return 0.3 * velocity * gate[:, None] * out


def steel(freq, length, velocity=0.6, bright=1.0):
    """A steel pan: a wobbling fundamental with strong octave and twelfth. STEREO."""
    t = np.arange(int((length + 0.6) * audio.SAMPLE_RATE)) / audio.SAMPLE_RATE
    note = np.zeros_like(t)
    for ratio, gain, ring in ((1, 1, 0.5), (2.003, 0.7, 0.32), (3.01, 0.35, 0.16)):
        wobble = 0.4 * np.sin(2 * np.pi * 5.5 * t) * np.exp(-t / 0.4)
        note += gain * np.sin(2 * np.pi * ratio * freq * t + wobble) * np.exp(-t / ring)
    note += 0.25 * bright * np.sin(2 * np.pi * 5.2 * freq * t) * np.exp(-t / 0.03)
    note *= (1 - np.exp(-t / 0.002)) * np.clip((t[-1] - t) / 0.05, 0, 1)
    return 0.55 * velocity * audio.pan(note, 0.15)


def bass_note(freq, length, velocity=0.6):
    """A round disco bass: a few harmonics closing quickly. Mono."""
    t = np.arange(int((length + 0.03) * audio.SAMPLE_RATE)) / audio.SAMPLE_RATE
    note = sum(
        np.sin(2 * np.pi * k * freq * t) / k * np.exp(-t * (k - 1) / 0.12)
        for k in range(1, 9)
    )
    gate = np.clip(t / 0.004, 0, 1) * np.clip((length + 0.03 - t) / 0.03, 0, 1)
    return 0.6 * velocity * gate * note


def clap(rng, velocity=0.6):
    """Three quick bursts of band-passed noise and a short tail. Mono."""
    t = np.arange(int(0.3 * audio.SAMPLE_RATE)) / audio.SAMPLE_RATE
    env = 0.7 * np.exp(-np.clip(t - 0.022, 0, None) / 0.07) * (t >= 0.022)
    for start in (0.0, 0.011):
        env += (t >= start) * np.exp(-np.clip(t - start, 0, None) / 0.004)
    noise = rng.standard_normal((len(t), 1))
    noise = audio.lowpass(
        audio.highpass(noise, 900, circular=False), 5200, circular=False
    )
    return velocity * env * noise[:, 0]


def firework(rng, velocity=0.5):
    """A distant shell: a soft thump, then crackle thinning out. Mono."""
    t = np.arange(int(1.4 * audio.SAMPLE_RATE)) / audio.SAMPLE_RATE
    thump = np.sin(2 * np.pi * 75 * t * np.exp(-t / 1.5)) * np.exp(-t / 0.12)
    crackle = np.zeros_like(t)
    for when in rng.exponential(0.35, 60) + 0.08:
        i = int(when * audio.SAMPLE_RATE)
        grain = min(260, len(t) - i)
        if grain > 0:
            pop = rng.standard_normal(grain) * np.exp(-np.arange(grain) / 50)
            crackle[i : i + grain] += pop * np.exp(-when / 0.6)
    return velocity * (thump + 0.3 * crackle)


def soundtrack(shells, style, rng):
    """
    One-shot nu-disco at 126 BPM on a grid anchored to FLARE, the moment 2027 lights up.

    Build (0 - 5 s): each sieving prime plays one note when its sweep starts (pulled to
    the nearest sixteenth), climbing the scale, so the shrinking gaps of the sieve are the
    acceleration. A muffled kick, a clap roll and a riser join in; half a beat of air
    before the drop. Drop (5 s): four on the floor, claps, off-beat hats, an octave bass
    and RIFF in `style`'s voice over one chord a bar; every firework of the picture
    cracks where it bursts. The home chord lands HOME_BEAT beats later and rings out.
    """
    b = beat(BPM)
    step = b / 4
    voice = {"horns": brass, "steel": steel}[style]
    scale = Scale(ROOT, MODE)
    lead, music, drums = (audio.silence(DURATION) for _ in range(3))

    def put(track, sound, when):
        if when >= 0:
            audio.add(track, sound, when, circular=False)

    # Build: the sieve plays itself.
    starts, _ = sieve_schedule()
    for k, when in enumerate(starts):
        when = FLARE + round((when - FLARE) / step) * step
        rise = k / (len(starts) - 1)
        for degree, gain in ((k, 1.0), (k - 7, 0.6)):
            note = voice(
                scale.hz(degree), 0.2, (0.45 + 0.3 * rise) * gain, 0.3 + 0.7 * rise
            )
            put(lead, note, when)
    for degree in (0, 4, 8):  # a held open chord from the first frame
        swell = audio.pad(scale.hz(degree, -1), 4.2, 0.35, 0.05, 0.4, 0.45)
        put(music, swell, 0.0)
    for j in range(1, 11):
        soft = audio.lowpass(audio.kick(0.75)[:, None], 220, circular=False)
        put(drums, np.repeat(soft, 2, 1), FLARE - j * b)
    for j in range(2, 17):  # a clap roll over the last four beats
        put(drums, clap(rng, 0.09 + 0.25 * (1 - j / 17) ** 1.5), FLARE - j * step)
    put(drums, audio.riser(2.2, rng, 300, 2400, 0.28), FLARE - 0.5 * b - 2.2)

    # Drop.
    kicks = [FLARE + j * b for j in range(HOME_BEAT + 1)]
    for j, when in enumerate(kicks):
        put(drums, audio.kick(1.0, 50), when)
        if j < HOME_BEAT:
            if j % 2:
                put(drums, clap(rng, 0.5), when)
            put(drums, audio.pan(audio.tick(rng, 0.5, 0.07, 6500), 0.2), when + b / 2)
            for q in (1, 3):
                hat = audio.tick(rng, 0.2, 0.02, 8000)
                put(drums, audio.pan(hat, -0.3), when + q * step)
    put(drums, audio.tick(rng, 0.7, 0.35, 4500), FLARE)  # crash
    put(drums, audio.tick(rng, 0.6, 0.35, 4500), kicks[-1])

    for bar, (root, riff) in enumerate(zip(CHORDS, RIFF)):
        start = FLARE + 4 * bar * b
        beats = 4 if bar < len(CHORDS) - 1 else HOME_BEAT - 4 * bar
        for j in range(2 * beats):  # bass: low on the beat, the octave off it
            freq = scale.hz(root - 7 if root > 2 else root, -1 - (j % 2 == 0))
            put(music, bass_note(freq, 0.17, 0.62), start + j * b / 2)
        for note in scale.chord(root, 4):
            chord = audio.pad(
                audio.midi_to_hz(note - 12), beats * b - 0.1, 0.2, 0.02, 0.12, 0.7
            )
            put(music, chord, start)
            for j in range(beats):  # "ah" on the off-beats, a crowd answering
                chop = audio.choir(
                    audio.midi_to_hz(note), 0.12, 0.2, 0.02, 0.08, vowel="a"
                )
                put(music, chop, start + (j + 0.5) * b)
        for sixteenth, top, length in riff:
            for degree, gain in (
                (top, 1.0),
                (top - 2, 0.6),
                (top - 4, 0.6),
                (top - 7, 0.7),
            ):
                note = voice(scale.hz(degree, -1), length * step * 0.85, 0.75 * gain)
                put(lead, note, start + sixteenth * step)
    for degree, gain in ((0, 0.8), (4, 0.6), (7, 0.8), (9, 0.6), (11, 0.6), (14, 0.7)):
        put(lead, voice(scale.hz(degree, -1), 0.75, 0.75 * gain), kicks[-1])
        put(
            music, audio.pad(scale.hz(degree, -1), 0.7, 0.22, 0.01, 0.7, 0.6), kicks[-1]
        )
    put(music, bass_note(scale.hz(0, -1), 0.6, 0.7), kicks[-1])

    for when, side in shells:
        put(drums, audio.pan(firework(rng, 0.42), side), when)

    # The kick ducks everything held (the pumping of a dance record).
    t = np.arange(len(music)) / audio.SAMPLE_RATE
    since = np.where(t >= FLARE, (t - FLARE) % b, 9.0)
    since[t >= kicks[-1]] = (t - kicks[-1])[t >= kicks[-1]]
    music *= (1 - 0.6 * np.exp(-since / 0.09))[:, None]
    lead = audio.delay(lead, 3 * step, 0.3, 0.16, circular=False)
    wet = audio.reverb(lead + 0.8 * music, rng, 1.4, 0.18, circular=False)
    track = audio.fade(wet + 0.85 * drums, 0.005, 0.5)
    return audio.master(track, loop=False)


def generate(settings: ImageProcessingSettings = None):
    """
    The numbers 1..2029 on an Ulam spiral (1 at the centre, then counter-clockwise rings;
    45^2 = 2025 closes a square and 2026-2029 start the next ring, so 2027 and 2029 stick
    out on the right edge), run through the Sieve of Eratosthenes with the primes up to 43.

    Timeline (seconds; every frame is a pure function of s = 15 * frame / 899):
    - 0-2.1: a close-up of 1 at the centre, numbered beads and a thread winding out
      through 1, 2, 3, ..., pulls back to the whole spiral.
    - 0.6-4.7: one sweep per sieving prime p, starting after gaps 0.82 * 0.78^k and lasting
      max(1.25 * 0.8^k, 0.38). Its multiples p^2, p^2 + p, ... <= 2029 are hit in order of
      size; a hit flashes the bead in p's colour (exp decay, 0.2 s), and the first hit
      (by the smallest prime factor) also drops the bead to a dim ghost tinted by p, shrinks
      it, and throws three sparks on ballistic paths. The prime p itself pulses during its
      sweep and joins a growing list of sieving primes under the hook.
    - 4.7-5.5: the survivors turn gold in a wave from the centre outward; at 5.0 the
      beads 2027 and 2029 flare white-gold and burst into the first two fireworks.
    - 5.0-9.4: the camera flies to 2027: log zoom from ~22 to 118 px per cell (smoothstep),
      with the screen position of the point between 2027 and 2029 moving linearly in the
      same eased parameter, then drifts 10% closer. From ~52 px per cell each bead shows
      its number.
    - 4.95 "2027 is prime", 6.0 the subtitle, from 6.6 the years 2025-2029 factorised
      (trial division) one line every 0.3 s down the left side, the primes in gold, then
      "Happy New Year" from 9.4; dark shading under the text. Seven more shells burst around the
      target between 6.3 and 11.6 (closed-form ballistic particles with drag and gravity,
      trails from earlier times); the last 0.4 s fades to black.

    Rendering (torch, GPU): each pixel maps to world coordinates, then to its grid cell,
    whose number comes from a lookup table. The bead in that cell is shaded analytically
    as dark glass, as in lab/2026/1208.py: a rim, a caustic glow on the side away from the
    light, a Fresnel body and a specular spot, from the distance to its edge in px (which
    also anti-aliases it). Per-bead colour, gain and size are computed per frame on the CPU
    (a few thousand values) and gathered per pixel. Sparks and fireworks are splatted
    points; everything emissive gets a two-scale bloom, then 1 - exp(-1.25 x) tone mapping.
    Text and the numbers on the beads are LaTeX masks composited last. Render about 20-40 s.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    device = select_device()

    def gpu(a, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)

    # --- The spiral and the sieve, once ------------------------------------------------
    pos = ulam(N)
    lo = pos[1:].min(0).astype(int) - 1
    hi = pos[1:].max(0).astype(int) + 1
    grid = np.zeros((hi[1] - lo[1] + 1, hi[0] - lo[0] + 1), np.int64)  # [y, x] -> n
    grid[(pos[1:, 1] - lo[1]).astype(int), (pos[1:, 0] - lo[0]).astype(int)] = (
        np.arange(1, N + 1)
    )
    hit_t, hit_n, hit_k, death, killer = hits()
    starts, lengths = sieve_schedule()
    prime = np.isinf(death)
    prime[0] = False
    sieve_rgb = np.array([rgb(SIEVE_COLOURS[k % 6]) for k in range(len(SIEVE))])
    hit_rgb = sieve_rgb[hit_k]
    killer_rgb = np.where(killer[:, None] >= 0, sieve_rgb[np.maximum(killer, 0)], 0.55)
    radius_from_centre = np.hypot(*(pos - pos[1]).T)
    gold_at = (
        GOLD_WAVE[0] + GOLD_WAVE[1] * radius_from_centre / radius_from_centre.max()
    )
    sieve_index = {p: k for k, p in enumerate(SIEVE)}
    untested, gold, white_gold = rgb(UNTESTED), rgb(GOLD), rgb(WHITE_GOLD)

    # Sparks: three per crossed-out bead, thrown when it falls.
    fallen = np.flatnonzero(np.isfinite(death) & (np.arange(N + 1) > 1))
    spark_n = np.repeat(fallen, 3)
    spark_t0 = death[spark_n].astype(np.float32)
    angle = rng.uniform(0, 2 * np.pi, len(spark_n))
    speed = rng.uniform(0.8, 2.4, len(spark_n))
    spark_v = np.stack([np.cos(angle), np.sin(angle) + 0.6], 1) * speed[:, None]
    spark_p = pos[spark_n].astype(np.float32)
    spark_rgb = killer_rgb[spark_n].astype(np.float32)
    spark_life = rng.uniform(0.5, 0.9, len(spark_n)).astype(np.float32)

    fw_t0, fw_c, fw_v, fw_rgb, fw_life, fw_phase, fw_rise = fireworks(rng)

    # --- Text --------------------------------------------------------------------------
    def tensor_mask(tex, em):
        return gpu(latex_mask(tex, em))

    lines = [(tensor_mask(tex, em), y, t0) for tex, em, y, t0 in TEXT]
    list_masks = [tensor_mask(rf"${p}$", LIST_EM) for p in SIEVE]
    gap = 0.42 * LIST_EM
    widths = [m.shape[1] for m in list_masks]
    x = (WIDTH - (sum(widths) + gap * (len(widths) - 1))) / 2
    list_x = []
    for w in widths:
        list_x.append(int(round(x)))
        x += w + gap
    years = [(tensor_mask(factor_tex(y), YEARS_EM), y in (YEAR, TWIN)) for y in YEARS]
    greeting = [
        (tensor_mask(rf"$\mathrm{{{words}}}$".replace(" ", r"\ "), GREETING_EM), y)
        for words, y in GREETING
    ]
    # Numbers on the beads: those inside the opening and the final views.
    near = []
    for when in (0.0, DURATION):
        cell_v, centre_v = camera(when)
        half = ANCHOR / cell_v + 1
        near += [
            n
            for n in range(1, N + 1)
            if abs(pos[n, 0] - centre_v[0]) < half[0]
            and abs(pos[n, 1] - centre_v[1]) < half[1]
        ]
    labels = {n: tensor_mask(rf"${n}$", 64) for n in sorted(set(near))}

    # --- GPU state ---------------------------------------------------------------------
    gx = torch.arange(WIDTH, dtype=torch.float32, device=device)[None, :]
    gy = torch.arange(HEIGHT, dtype=torch.float32, device=device)[:, None]
    ramp = torch.linspace(0, 1, HEIGHT, device=device)[:, None, None]
    background = (1 - ramp) * gpu(rgb(BG_TOP)) + ramp * gpu(rgb(BG_BOTTOM))
    background = background.expand(HEIGHT, WIDTH, 3).contiguous()
    grid_t = gpu(grid, torch.long)
    # The thread through 1, 2, 3, ...: from each bead, the unit steps to n - 1 and n + 1.
    step_prev = np.zeros((N + 2, 2), np.float32)
    step_next = np.zeros((N + 2, 2), np.float32)
    step_prev[2 : N + 1] = pos[1:N] - pos[2 : N + 1]
    step_next[1:N] = pos[2 : N + 1] - pos[1:N]
    step_prev_t, step_next_t = gpu(step_prev), gpu(step_next)
    thread_rgb = gpu(rgb(WHITE_GOLD))
    rows_from_band = np.maximum(
        HOOK_BAND[0] - np.arange(HEIGHT), np.arange(HEIGHT) - HOOK_BAND[1]
    )
    hook_shade = gpu(1 - smoothstep(rows_from_band / HOOK_BAND_EDGE))[:, None, None]
    top_shade = gpu(1 - smoothstep((np.arange(HEIGHT) - 460) / 160.0))[:, None, None]
    column = 1 - smoothstep((np.arange(WIDTH) - 560) / 160.0)[None, :]
    rows = 1 - smoothstep((np.abs(np.arange(HEIGHT) - 870) - 440) / 120.0)[:, None]
    side_shade = gpu(column * rows)[..., None]
    halo_kernel = gaussian_kernel(1.5, device)
    text_halo_kernel = gaussian_kernel(7.0, device)
    light = LIGHT.astype(np.float32)
    spark_tensors = [
        gpu(a) for a in (spark_t0, spark_p, spark_v, spark_rgb, spark_life)
    ]
    fw_tensors = [
        gpu(a) for a in (fw_t0, fw_c, fw_v, fw_rgb, fw_life, fw_phase, fw_rise)
    ]

    def glow(emission):
        return (
            0.35 * blur(emission, halo_kernel)
            + 0.55 * wide_blur(emission, 10.0, 4)
            + 0.6 * wide_blur(emission, 40.0, 8)
        )

    def to_screen(world, cell, centre):
        return (
            ANCHOR[0] + (world[..., 0] - float(centre[0])) * cell,
            ANCHOR[1] - (world[..., 1] - float(centre[1])) * cell,
        )

    def blit(image, mask, x0, y0, colour, alpha, halo=0.0):
        """Composite a (h, w) mask onto the display-space RGB image, top-left (x0, y0)."""
        if alpha <= 0:
            return
        if halo > 0:
            pad = 18
            soft = blur(F.pad(mask, (pad,) * 4)[..., None], text_halo_kernel)[..., 0]
            soft = (soft * 2.2).clamp(0, 1)
            blit_region(image, soft, x0 - pad, y0 - pad, None, halo * alpha)
        blit_region(image, mask, x0, y0, colour, alpha)

    def blit_region(image, mask, x0, y0, colour, alpha):
        h, w = mask.shape
        xa, ya = max(x0, 0), max(y0, 0)
        xb, yb = min(x0 + w, WIDTH), min(y0 + h, HEIGHT)
        if xa >= xb or ya >= yb:
            return
        a = alpha * mask[ya - y0 : yb - y0, xa - x0 : xb - x0, None]
        region = image[ya:yb, xa:xb]
        region.mul_(1 - a)
        if colour is not None:
            region.add_(a * colour)

    text_rgb = gpu(TEXT_COLOUR * 255)
    dark_ink = gpu(rgb(BG_BOTTOM) * 255)
    gold_ink = gpu(rgb(GOLD) * 255)

    def bead_state(s):
        """Per number (index 0 = empty cell): colour, emissive gain and radius in cells."""
        alive = 1 - smoothstep((s - death) / FALL)
        tint = alive[:, None] * untested + (1 - alive[:, None]) * killer_rgb
        gain = 0.95 * alive + 0.07 * (1 - alive)
        radius = BEAD * (0.62 + 0.38 * alive)
        # Flashes of every crossing-out so far.
        live = (hit_t <= s) & (hit_t > s - 6 * FLASH)
        if live.any():
            age = s - hit_t[live]
            f = np.exp(-age / FLASH) * smoothstep(age / 0.04)
            flash = np.zeros((N + 1, 3))
            np.add.at(flash, hit_n[live], f[:, None] * hit_rgb[live])
            tint = tint + flash * 1.6
            gain = gain + 0.9 * flash.max(1)
        # The prime doing the sieving pulses while its sweep runs.
        for k, p in enumerate(SIEVE):
            u = (s - starts[k]) / lengths[k]
            if -0.15 < u < 1.15:
                bump = float(np.sin(np.pi * np.clip(u + 0.15, 0, 1.3) / 1.3))
                tint[p] = tint[p] + bump * sieve_rgb[k]
                gain[p] += 1.2 * bump
        # Survivors turn gold; 2027 and 2029 flare.
        g = smoothstep((s - gold_at) / GOLD_WAVE[2]) * prime
        tint = (1 - g[:, None]) * tint + g[:, None] * gold
        gain = gain + 0.45 * g
        flare = float(smoothstep((s - FLARE) / 0.3))
        pulse = flare * (1 + 0.8 * np.exp(-max(s - FLARE, 0) / 0.6))
        for n in (YEAR, TWIN):
            tint[n] = (1 - flare) * tint[n] + flare * white_gold
            gain[n] += 0.9 * pulse
            radius[n] = BEAD * (1 + 0.06 * flare)
        one = 1 - smoothstep((s - 1.3) / 0.4)  # 1 glows while the opening shows it
        tint[1] = (1 - one) * tint[1] + one * white_gold
        gain[1] += 0.8 * one
        tint[0], gain[0], radius[0] = 0, 0, 0.0
        return (
            tint.astype(np.float32),
            gain.astype(np.float32),
            radius.astype(np.float32),
        )

    def particles(s, cell, centre, emission):
        # Sparks from fallen beads.
        t0, p0, v, colour, life = spark_tensors
        age = s - t0
        on = (age > 0) & (age < life)
        if on.any():
            a = age[on, None]
            damp = (1 - torch.exp(-2.5 * a)) / 2.5
            world = (
                p0[on] + v[on] * damp - torch.tensor([0, 1.4], device=device) * a * a
            )
            px, py = to_screen(world, cell, centre)
            fade = ((1 - a / life[on, None]) ** 2) * 1.4
            splat(emission, px, py, colour[on] * fade)
        # Fireworks: a rising streak before each later shell, then the burst with trails.
        t0, c, v, colour, life, phase, rise = fw_tensors
        for j in range(FIREWORK_TRAIL):
            lag, weight = 0.022 * j, 2.6 * 0.8**j
            age = s - lag - t0
            on = (age > 0) & (age < life)
            if not on.any():
                continue
            a = age[on, None]
            damp = (1 - torch.exp(-2.2 * a)) / 2.2
            world = c[on] + v[on] * damp - torch.tensor([0, 0.9], device=device) * a * a
            px, py = to_screen(world, cell, centre)
            u = a / life[on, None]
            twinkle = 1 + 0.6 * (u > 0.55) * torch.sin(31 * a + phase[on, None])
            fade = (1 - u) ** 1.6 * twinkle * (1.6 + 2.4 * torch.exp(-a / 0.12))
            splat(emission, px, py, colour[on] * fade * weight)
        rising = (s > t0 - 0.55) & (s < t0) & (rise > 0)
        if rising.any():
            for j in range(10):
                tau = (t0[rising] - s + 0.035 * j) / 0.55  # 0 at burst, 1 at launch
                world = c[rising] - torch.stack([0.3 * tau, 7.0 * tau * (2 - tau)], 1)
                px, py = to_screen(world, cell, centre)
                fade = (0.9 * (1 - 0.09 * j) * (tau < 1).float())[:, None]
                splat(emission, px, py, colour[rising] * fade)

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)
        cell, centre = camera(s)
        tint, gain, radius = bead_state(s)
        alive = 1 - smoothstep((s - death) / FALL)
        gold_now = smoothstep((s - gold_at) / GOLD_WAVE[2])
        with torch.no_grad():
            wx = (gx - float(ANCHOR[0])) / cell + float(centre[0])
            wy = -(gy - float(ANCHOR[1])) / cell + float(centre[1])
            ix, iy = torch.round(wx), torch.round(wy)
            inside = (ix >= lo[0]) & (ix <= hi[0]) & (iy >= lo[1]) & (iy <= hi[1])
            gix = (ix - lo[0]).clamp(0, grid.shape[1] - 1).long()
            giy = (iy - lo[1]).clamp(0, grid.shape[0] - 1).long()
            n = torch.where(inside, grid_t[giy, gix], 0)
            col = gpu(tint)[n]
            g = gpu(gain)[n]
            r_px = gpu(radius)[n] * cell
            dx, dy = (wx - ix) * cell, (wy - iy) * cell
            dist = torch.sqrt(dx * dx + dy * dy).clamp_min(1e-4)
            edge = r_px - dist
            covered = (edge + 0.5).clamp(0, 1) * (r_px > 0)
            edge = edge.clamp_min(0)
            w_rim = (0.05 * r_px).clamp(0.7, 2.6)
            w_glow = (0.3 * r_px).clamp_min(1.0)
            w_fres = (0.55 * r_px).clamp_min(1.0)
            facing = (dx * light[0] + dy * light[1]) / dist
            lit, away = facing.clamp(0, 1), (-facing).clamp(0, 1)
            rim = torch.exp(-(((edge - 1.2 * w_rim) / w_rim) ** 2)) * covered
            caustic = torch.exp(-edge / w_glow) * (0.2 + 0.8 * away * away) * covered
            fresnel = torch.exp(-edge / w_fres) * covered
            inv_r = 1 / r_px.clamp_min(1e-3)
            spot2 = (dx * inv_r + 0.36) ** 2 + (-dy * inv_r + 0.40) ** 2
            spot = 0.22 * torch.exp(-spot2 / 0.05) + 0.55 * torch.exp(-spot2 / 0.005)
            spot = spot * ((r_px - 4.0) / 12.0).clamp(0, 1) * covered * g.clamp(0, 1.2)
            emission = (
                col * ((rim * (0.62 + 0.66 * lit) + 0.6 * caustic) * g)[..., None]
            )
            emission = emission + (0.35 * rim * lit * lit * g + spot)[..., None]
            body = (
                col * ((0.04 + 0.16 * fresnel) * covered * g.clamp(0, 1.5))[..., None]
            )
            # The thread: winds out from 1 through the beads in order, then fades.
            fade = 1 - float(smoothstep((s - THREAD[0]) / (THREAD[1] - THREAD[0])))
            if fade > 0:
                reach = 1 + (THREAD[2] - 1) * min(s / 1.8, 1.0) ** 2  # radius ~ time
                n_f = n.float()
                ox, oy = wx - ix, wy - iy  # offset from the bead centre, cells
                line = torch.zeros_like(ox)
                for steps, lit in (
                    (step_next_t, (reach - n_f).clamp(0, 1)),
                    (step_prev_t, (reach - n_f + 1).clamp(0, 1)),
                ):
                    sx, sy = steps[n, 0], steps[n, 1]
                    along = ox * sx + oy * sy
                    perp = (ox * sy - oy * sx).abs() * cell
                    on = (
                        (along >= 0) & (along <= 0.5 * lit) & (sx * sx + sy * sy > 0)
                    ).float()
                    line = torch.maximum(line, on * torch.exp(-((perp / 1.6) ** 2)))
                line = line * (1 - 0.7 * covered) * fade
                emission = emission + thread_rgb * (0.9 * line)[..., None]
            # Two rings spread from 2027 and 2029 as they flare.
            for n, delay in ((TWIN, 0.0), (YEAR, 0.12)):
                age = s - FLARE - delay
                if 0 < age < RING_LIFE:
                    x, y = to_screen(pos[n], cell, centre)
                    d = torch.sqrt((gx - float(x)) ** 2 + (gy - float(y)) ** 2)
                    u = age / RING_LIFE
                    radius_px = RING_RADIUS * (1 - (1 - u) ** 3)
                    ring = torch.exp(-(((d - radius_px) / (6 + 18 * u)) ** 2))
                    emission = (
                        emission
                        + gpu(white_gold) * (1.4 * (1 - u) ** 2 * ring)[..., None]
                    )
            emission = emission.contiguous()
            particles(s, cell, centre, emission)

            image = background + body + emission + glow(emission)
            out = 255.0 * (1.0 - torch.exp(-EXPOSURE * image))

            # Numbers on the beads near the target.
            show = float(
                smoothstep((cell - LABEL_FROM[0]) / (LABEL_FROM[1] - LABEL_FROM[0]))
            )
            if show > 0:
                em = LABEL_EM * cell
                for k, mask in labels.items():
                    x, y = to_screen(pos[k], cell, centre)
                    if not (-cell < x < WIDTH + cell and -cell < y < HEIGHT + cell):
                        continue
                    h = max(2, int(round(mask.shape[0] * em / 64)))
                    w = max(2, int(round(mask.shape[1] * em / 64)))
                    m = F.interpolate(mask[None, None], (h, w), mode="area")[0, 0]
                    a = show * (0.45 + 0.5 * max(alive[k], prime[k] * gold_now[k]))
                    x0, y0 = int(round(x - w / 2)), int(round(y - h / 2))
                    ink = dark_ink if k in (YEAR, TWIN) else text_rgb
                    blit(out, m, x0, y0, ink, a)

            # A dark band keeps the opening line readable over the numbered beads.
            band = HOOK_BAND_DARK * hook_alpha(frame)
            if band > 0:
                out.lerp_(255.0 * background, band * hook_shade)

            # The list of sieving primes, then the lines of text.
            list_alpha = 1 - float(
                smoothstep((s - LIST_OUT[0]) / (LIST_OUT[1] - LIST_OUT[0]))
            )
            for k, (mask, x0) in enumerate(zip(list_masks, list_x)):
                a = float(smoothstep((s - starts[k] + 0.05) / 0.15)) * list_alpha
                u = (s - starts[k]) / lengths[k]
                active = 0.0 <= u <= 1.0
                colour = gpu(sieve_rgb[k] * 255) if active else text_rgb * 0.8
                blit(out, mask, x0, LIST_Y, colour, a, halo=0.6)
            shade = float(smoothstep((s - lines[1][2] + 0.3) / TEXT_FADE))
            if shade > 0:
                out.mul_(1 - 0.55 * shade * top_shade)
                out.mul_(1 - 0.7 * shade * side_shade)
            for mask, y0, t0 in lines:
                a = float(smoothstep((s - t0) / TEXT_FADE))
                x0 = (WIDTH - mask.shape[1]) // 2
                blit(out, mask, x0, y0, text_rgb, a, halo=0.65)
            for j, (mask, special) in enumerate(years):
                t0 = YEARS_IN + j * YEARS_EVERY
                a = float(smoothstep((s - t0) / 0.3))
                y0 = YEARS_Y + j * YEARS_STEP
                colour = gold_ink if special else text_rgb * 0.92
                blit(out, mask, YEARS_X, y0, colour, a, halo=0.65)
            for j, (mask, y0) in enumerate(greeting):
                a = float(smoothstep((s - GREETING_IN - 0.3 * j) / TEXT_FADE))
                blit(out, mask, YEARS_X, y0, gold_ink, a, halo=0.65)

            end = float(smoothstep((s - (DURATION - END_FADE)) / END_FADE))
            return out * (1 - end)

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
    style = settings.audio_tag if settings.audio_tag in ("horns", "steel") else STYLE
    bursts = np.unique(fw_t0, return_index=True)
    shells = [
        (float(t0), float(np.clip((fw_c[i, 0] - TARGET[0]) / 4 + 0.3, -0.8, 0.8)))
        for t0, i in zip(*bursts)
    ]
    track = soundtrack(shells, style, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


if __name__ == "__main__":
    generate()
