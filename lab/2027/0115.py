"""
Three Stars Let Go From Rest. One Gets Thrown Out.

The three-body problem, in its most famous form. Three stars with masses 3, 4 and 5
sit at the corners of a 3-4-5 right triangle, each opposite the side of its own
length, and are let go from rest. Newton's law of gravity does the rest: they fall
together, whip around each other in more than twenty near misses, and finally the lightest
star is flung out for good while the other two leave as a pair.

Then the same three stars again, with the small one moved by 0.0001, on a triangle
whose sides are 3, 4 and 5. For a while nothing changes. Then the dance drifts, and
this time the 4 is thrown out. That is chaos: exact laws, no randomness, and a future
that hangs on the tenth decimal.

Meissel and Burrau posed this puzzle in 1913; only in 1967 could Szebehely and Peters
follow it to the end, by computer.

Listen: a choir holds the chord; a glass bell rings at every near miss, and each
ejection lands on a low note.

Made with Python, NumPy, SciPy & OpenCV. Sound synthesized in NumPy.
#threebodyproblem #chaostheory #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
from loguru import logger
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.signal import find_peaks

from common import audio
from common.image_processing import ImageProcessingSettings
from common.music import Scale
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
HOOK = "Three stars at rest.\nWhich one gets thrown out?"
HOOK_Y = 236
HOOK_COLOUR = "#eef6ff"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 3.21  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The problem (G = 1) -----------------------------------------------------------
MASSES = np.array([3.0, 4.0, 5.0])
START = np.array([[1.0, 3.0], [-2.0, -1.0], [1.0, -1.0]])  # opposite sides 3, 4, 5
NUDGE = 1e-4  # the second run moves star 3 this far along +x
TOLERANCE = 3e-14  # DOP853 rtol; 1e-13 gives the same two endings
SAMPLE_DT = 2e-4  # dense-output spacing for the trails (physical time)
ARC_STEP = 0.004  # trail points kept every this much path length (0.4 px)

# --- Timeline: video seconds -> physical time, per run ------------------------------
# Run A (exact start): the dance, slow motion through the ejection at t = 59.35.
RUN_A = ((0.0, 0.2), (0.6, 5.6), (4.3, 57.3), (5.2, 59.0), (6.3, 60.4), (7.7, 65.5))
# Run B (star 3 nudged): replays faster, slow motion through the ejection at t = 53.59.
RUN_B = ((7.7, 0.2), (8.2, 6.5), (11.5, 51.6), (12.3, 53.1), (13.4, 54.6), (15.0, 56.9))
SWITCH = (7.45, 7.95)  # s: run A fades out, run B fades in
FADE_OUT = 0.35  # s to black at the very end

# --- Layout ------------------------------------------------------------------------
SCALE = 128.0  # px per unit of length
CX, CY = WIDTH / 2 - 10, 840.0  # screen point of the centre of mass
RADII = 11.0 * MASSES**0.75  # px: 25.1, 31.1, 36.8
COLOURS = np.array(  # BGR, linear-ish emission
    [[1.0, 0.86, 0.38], [0.30, 0.66, 1.0], [0.62, 0.36, 1.0]]
)
TRAIL_WINDOW = 0.55  # s of video over which a trail fades from full to the floor
TRAIL_FLOOR = 0.09  # the whole history stays this bright: the tangle
TRAIL_GAIN = 1.5
TEXT_SIZE = 68  # px per em, main lines
TEXT_Y = 236  # top band, below Instagram's bar
TEXT_COLOUR = np.array([1.0, 0.97, 0.93])
WORKERS = 6  # other renders share the machine

# Close encounters (pair distance below this) flash and ring a bell.
FLASH_DISTANCE = 0.06
FLASH_WIDTH = 0.07  # s of video
PAIRS = ((0, 1), (0, 2), (1, 2))


def accelerations(_, y):
    """Newton's three-body equations, G = 1: y = (positions, velocities), flattened."""
    p = y[:6].reshape(3, 2)
    d = p[[1, 2, 2]] - p[[0, 0, 1]]  # 3->4, 3->5, 4->5
    g = d / ((d**2).sum(1) ** 1.5)[:, None]
    a = np.empty((3, 2))
    a[0] = MASSES[1] * g[0] + MASSES[2] * g[1]
    a[1] = -MASSES[0] * g[0] + MASSES[2] * g[2]
    a[2] = -MASSES[0] * g[1] - MASSES[1] * g[2]
    return np.concatenate([y[6:], a.ravel()])


def solve(start, t_end):
    y0 = np.concatenate([start.ravel(), np.zeros(6)])
    return solve_ivp(
        accelerations,
        (0.0, t_end),
        y0,
        method="DOP853",
        rtol=TOLERANCE,
        atol=TOLERANCE * 1e-2,
        dense_output=True,
    ).sol


def time_map(keys):
    """Monotone smooth map video s -> physical t through the (s, t) keys."""
    s, t = np.array(keys).T
    return PchipInterpolator(s, t, extrapolate=True), s[0], s[-1]


class Run:
    """One run of the problem: dense trajectory, arc-length trail samples, events."""

    def __init__(self, start, keys):
        self.tau, self.s0, self.s1 = time_map(keys)
        t_end = float(self.tau(self.s1)) + 0.5
        self.sol = solve(start, t_end)
        times = np.arange(0.0, t_end, SAMPLE_DT)
        pos = self.sol(times)[:6].T.reshape(-1, 3, 2)
        self.trail_t, self.trail_p = [], []
        for k in range(3):
            step = np.linalg.norm(np.diff(pos[:, k], axis=0), axis=1)
            arc = np.concatenate([[0.0], np.cumsum(step)])
            keep = np.flatnonzero(np.diff(np.floor(arc / ARC_STEP), prepend=-1) > 0)
            self.trail_t.append(times[keep])
            self.trail_p.append(pos[keep, k])
        # close encounters: (time, pair index, distance)
        self.events = []
        for index, (i, j) in enumerate(PAIRS):
            r = np.linalg.norm(pos[:, i] - pos[:, j], axis=1)
            peaks, _ = find_peaks(-r)
            for p in peaks[r[peaks] < FLASH_DISTANCE]:
                self.events.append((times[p], index, r[p]))
        self.events.sort()
        # video time of each event (invert the monotone map on a fine grid)
        grid = np.linspace(self.s0, self.s1, 20001)
        self.grid_s, self.grid_t = grid, self.tau(grid)
        self.event_s = np.array([self.video_time(e[0]) for e in self.events])

    def video_time(self, t):
        return float(np.interp(t, self.grid_t, self.grid_s))

    def physical(self, s):
        return float(self.tau(np.clip(s, self.s0, self.s1)))

    def positions(self, t):
        return self.sol(t)[:6].reshape(3, 2)

    def ejection(self):
        """(time, star) after which one star's two-body energy against the pair stays > 0."""
        times = np.linspace(0.0, float(self.tau(self.s1)), 60001)
        y = self.sol(times)
        p, v = y[:6].T.reshape(-1, 3, 2), y[6:].T.reshape(-1, 3, 2)
        for k in range(3):
            o = [i for i in range(3) if i != k]
            mo = MASSES[o].sum()
            cm_v = (MASSES[o[0]] * v[:, o[0]] + MASSES[o[1]] * v[:, o[1]]) / mo
            mu = MASSES[k] * mo / MASSES.sum()
            energy = 0.5 * mu * ((v[:, k] - cm_v) ** 2).sum(1) - sum(
                MASSES[k] * MASSES[i] / np.linalg.norm(p[:, k] - p[:, i], axis=1)
                for i in o
            )
            if energy[-1] > 0:
                return times[np.flatnonzero(energy < 0)[-1]], k
        return None, None


def to_screen(p):
    p = np.asarray(p)
    return np.stack([CX + SCALE * p[..., 0], CY - SCALE * p[..., 1]], -1)


def glass_sprite(radius, colour):
    """A glass sphere: dark core, fresnel rim, a caustic glow, a sharp specular. (rgb, alpha)."""
    size = int(np.ceil(radius)) + 2
    y, x = np.mgrid[-size : size + 1, -size : size + 1].astype(np.float32) / radius
    r2 = x**2 + y**2
    inside = np.clip((1.0 - np.sqrt(r2)) * radius + 0.5, 0, 1)  # AA edge
    nz = np.sqrt(np.clip(1.0 - r2, 0, 1))
    rim = (1.0 - nz) ** 2.5
    light = np.array([-0.45, -0.55, 0.70])
    light /= np.linalg.norm(light)
    half = light + np.array([0, 0, 1.0])
    half /= np.linalg.norm(half)
    ndoth = np.clip(x * half[0] + y * half[1] + nz * half[2], 0, 1)
    spec = ndoth**90 * 4.0 + ndoth**12 * 0.25
    caustic = np.exp(-((x - 0.38) ** 2 + (y - 0.42) ** 2) / 0.09)
    body = 0.10 + 1.7 * rim + 0.9 * caustic
    rgb = inside[..., None] * (
        body[..., None] * colour[None, None] + spec[..., None] * np.array([1, 1, 1.0])
    )
    alpha = inside * (0.55 + 0.4 * rim)
    return rgb.astype(np.float32), alpha.astype(np.float32)


def halo_of(mask, spread=10, strength=2.0):
    pad = 3 * spread
    halo = cv2.GaussianBlur(np.pad(mask, pad), (0, 0), spread)
    return np.clip(halo * strength, 0, 1), pad


def text_lines(texts, size):
    """LaTeX masks for words, each with its dark halo."""
    masks = []
    for text in texts:
        escaped = text.replace(" ", r"\ ").replace(",", "{,}").replace("'", r"\text{'}")
        mask = latex_mask(rf"$\mathrm{{{escaped}}}$", size)
        masks.append((mask, *halo_of(mask)))
    return masks


def draw_text(image, lines, y, alpha, colour=TEXT_COLOUR, x=WIDTH // 2):
    if alpha <= 0:
        return
    for mask, halo, pad in lines:
        blit_mask(image, halo, x, y - pad, (0, 0, 0), 0.8 * alpha, "centre")
        blit_mask(image, mask, x, y, colour, alpha, "centre")
        y += int(mask.shape[0] * 1.3)


def window(s, start, end, ramp=0.35):
    """1 inside [start, end] with smooth ramps of `ramp` s at both ends."""
    a = smoothstep(np.clip((s - start) / ramp, 0, 1))
    b = 1 - smoothstep(np.clip((s - end + ramp) / ramp, 0, 1))
    return float(min(a, b))


def soundtrack(run_a, run_b, rng):
    """
    Glass bells over a choir, D minor, a one-shot. The choir holds i (Dm) through run
    A, VI (Bb) once star 3 is thrown out, i again for run B's identical start, and III
    (F major) after star 4 is thrown out, ringing out to the end. Every close
    encounter (pair minimum < 0.06) strikes a bell: the pair picks the chord tone
    (4-5 root, 3-5 third, 3-4 fifth), a closer pass goes an octave up and louder, pan
    by the pair's x. Each ejection lands a low pluck and a strings swell.
    """
    scale = Scale(50, "minor")  # D3
    track = audio.silence(DURATION)
    eject_a = run_a.video_time(run_a.ejection()[0])
    eject_b = run_b.video_time(run_b.ejection()[0])
    sections = (  # (start, end, chord degree)
        (0.0, eject_a, 0),
        (eject_a, SWITCH[1], 5),
        (SWITCH[1], eject_b, 0),
        (eject_b, DURATION, 2),
    )
    for start, end, degree in sections:
        for i, note in enumerate(scale.chord(degree, 3)):
            sound = audio.choir(
                float(audio.midi_to_hz(note)),
                end - start,
                0.3,
                attack=0.6,
                release=1.2,
                vowel="u",
            )
            audio.add(track, sound, max(start - 0.15, 0.0), circular=False)
        bass = audio.pad(
            scale.hz(degree, octave=-1),
            end - start,
            0.35,
            attack=0.5,
            release=1.2,
            brightness=0.2,
        )
        audio.add(track, bass, max(start - 0.15, 0.0), circular=False)
    tones = (4, 2, 0)  # chord-tone offsets for pairs 3-4, 3-5, 4-5
    for run, chord_at in ((run_a, (0, 5)), (run_b, (0, 2))):
        eject = run.video_time(run.ejection()[0])
        for (te, pair, dist), when in zip(run.events, run.event_s):
            if when < run.s0 or when > DURATION - 0.3:
                continue
            degree = (chord_at[0] if when < eject else chord_at[1]) + tones[pair]
            octave = 1 + (dist < 0.015)
            velocity = float(0.22 + 0.3 * np.clip(0.012 / dist, 0, 1))
            note = audio.bell(scale.hz(degree, octave=octave), velocity, length=2.5)
            i, j = PAIRS[pair]
            x = run.positions(te)[[i, j]].mean(0)[0] / 4.0
            audio.add(
                track,
                audio.pan(note, float(np.clip(x, -0.8, 0.8))),
                when,
                circular=False,
            )
        degree = chord_at[1]
        audio.add(
            track,
            audio.pan(audio.pluck(scale.hz(degree, octave=-1), 0.8, length=4.0), 0.0),
            eject,
            circular=False,
        )
        swell = audio.strings(
            scale.hz(degree, octave=0),
            1.6,
            0.3,
            attack=0.25,
            release=1.5,
            brightness=0.35,
        )
        audio.add(track, swell, eject, circular=False)
    track = audio.reverb(track, rng, rt60=3.2, wet=0.35, tone=5500.0, circular=False)
    return audio.master(track, loop=False)


def generate(settings: ImageProcessingSettings = None):
    """
    The Pythagorean (Burrau) three-body problem: point masses 3, 4, 5 at (1, 3),
    (-2, -1), (1, -1), at rest, G = 1. The 18-dimensional ODE is integrated once up
    front with DOP853 (rtol 3e-14; the endings agree with 1e-13): run A from the exact
    start, run B with star 3 moved by 1e-4 along x. A ends with star 3 escaping at
    t = 59.35 (its two-body energy against the 4-5 pair turns positive for good); B
    with star 4 escaping at t = 53.59. Each frame is a pure function of video time s:
    a monotone PCHIP map s -> t per run (fast dance, slow motion around the ejection)
    gives the positions from the dense output, and each trail is the arc-length
    resampled path up to t, faded by its age in video seconds over a dim floor (the
    tangle of the whole history). Pair minima below 0.06 flash a white glint for
    ~0.07 s. Drawn with cv2 polylines on float buffers (one per star), glass-sphere
    sprites (fresnel rim, caustic, specular), a two-scale bloom and a soft tone map;
    text is LaTeX via latex_mask with dark halos. 6 render threads. The picture uses
    no randomness except a faint star field from settings.rng; the posted render is
    --seed 0. Soundtrack: a choir chord bed (D dorian), a glass bell at every close
    encounter (pitch by pair, octave by closeness, pan by x), a low pluck + strings
    swell at each ejection, the home chord ringing out at the end.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    logger.info("Integrating the two runs")
    run_a = Run(START, RUN_A)
    start_b = START.copy()
    start_b[0, 0] += NUDGE
    run_b = Run(start_b, RUN_B)
    for name, run in (("A", run_a), ("B", run_b)):
        t, k = run.ejection()
        logger.info(
            f"Run {name}: star {MASSES[k]:.0f} ejected at t = {t:.2f}, "
            f"video {run.video_time(t):.2f} s, {len(run.events)} close encounters"
        )

    # --- static layers ------------------------------------------------------------
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    rr = np.hypot((xx - CX) / WIDTH, (yy - CY) / WIDTH)
    background = np.zeros((HEIGHT, WIDTH, 3), np.float32)
    background += (
        np.array([0.020, 0.010, 0.006], np.float32) * np.exp(-(rr**2) / 0.35)[..., None]
    )
    background += np.array([0.004, 0.002, 0.002], np.float32)
    n_stars = 900
    sx, sy = rng.uniform(0, WIDTH, n_stars), rng.uniform(0, HEIGHT, n_stars)
    sb = rng.uniform(0.02, 0.11, n_stars) ** 1.5 * 3
    dust = np.zeros((HEIGHT, WIDTH), np.float32)
    for x, y, b in zip(sx, sy, sb):
        cv2.circle(dust, (int(x), int(y)), 1, float(b), -1, cv2.LINE_AA)
    background += cv2.GaussianBlur(dust, (0, 0), 0.7)[..., None] * np.array(
        [1.0, 0.95, 0.9], np.float32
    )
    sprites = [glass_sprite(RADII[k], COLOURS[k]) for k in range(3)]

    labels = [text_lines([f"{m:.0f}"], 64) for m in MASSES]
    side_labels = [text_lines([f"{m:.0f}"], 60) for m in MASSES]
    text_a = text_lines(["The lightest star", "is thrown out for good"], TEXT_SIZE)
    text_b = text_lines(["Same start, but star 3", "moved by 0.0001"], TEXT_SIZE)
    text_c = text_lines(["This time the 4", "is thrown out"], TEXT_SIZE)

    corners = to_screen(START)

    def draw_trails(canvas, run, s, t, gain):
        for k in range(3):
            tt, pp = run.trail_t[k], run.trail_p[k]
            n = np.searchsorted(tt, t)
            pts = np.vstack([pp[:n], run.positions(t)[k][None]])
            if len(pts) < 2:
                continue
            ages = np.zeros(len(pts))
            ages[:n] = s - np.interp(tt[:n], run.grid_t, run.grid_s)
            px = (to_screen(pts) * 16).astype(np.int32)  # 4 bits of subpixel
            layer = np.zeros((HEIGHT, WIDTH), np.float32)
            old = ages > TRAIL_WINDOW
            last_old = np.flatnonzero(old)
            if len(last_old):
                end = last_old[-1] + 2
                cv2.polylines(layer, [px[:end]], False, TRAIL_FLOOR, 1, cv2.LINE_AA, 4)
            chunks = 14
            recent = np.flatnonzero(~old)
            if len(recent) > 1:
                start = max(recent[0] - 1, 0)
                edges = np.linspace(start, len(pts) - 1, chunks + 1).astype(int)
                for c in range(chunks):
                    a, b = edges[c], edges[c + 1] + 1
                    if b - a < 2:
                        continue
                    f = (c + 1) / chunks
                    level = TRAIL_FLOOR + (1 - TRAIL_FLOOR) * f**1.6
                    thick = 1 if f < 0.4 else (2 if f < 0.8 else 3)
                    cv2.polylines(layer, [px[a:b]], False, level, thick, cv2.LINE_AA, 4)
            canvas += (
                (TRAIL_GAIN * gain) * layer[..., None] * COLOURS[k].astype(np.float32)
            )

    def draw_flashes(canvas, run, s, gain):
        if not len(run.event_s):
            return
        near = np.flatnonzero(np.abs(run.event_s - s) < 3 * FLASH_WIDTH)
        for e in near:
            te, pair, dist = run.events[e]
            amp = np.exp(-(((s - run.event_s[e]) / FLASH_WIDTH) ** 2))
            amp *= gain * np.clip(0.02 / dist, 0.5, 2.5)
            i, j = PAIRS[pair]
            mid = to_screen(run.positions(te)[[i, j]].mean(0))
            x0, y0 = int(mid[0]), int(mid[1])
            r = 70
            ys, xs = slice(max(y0 - r, 0), min(y0 + r, HEIGHT)), slice(
                max(x0 - r, 0), min(x0 + r, WIDTH)
            )
            if ys.start >= ys.stop or xs.start >= xs.stop:
                continue
            gy, gx = np.mgrid[ys, xs]
            d2 = ((gx - x0) ** 2 + (gy - y0) ** 2).astype(np.float32)
            glint = amp * (np.exp(-d2 / 30.0) * 2.5 + np.exp(-d2 / 600.0) * 0.5)
            canvas[ys, xs] += glint[..., None] * np.array([1.0, 0.97, 0.94], np.float32)

    def draw_sprite(canvas, sprite, centre, alpha_gain=1.0):
        rgb, alpha = sprite
        h = rgb.shape[0] // 2
        x0, y0 = int(round(centre[0])) - h, int(round(centre[1])) - h
        x1, y1 = x0 + rgb.shape[1], y0 + rgb.shape[0]
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, WIDTH), min(y1, HEIGHT)
        if cx0 >= cx1 or cy0 >= cy1:
            return
        a = alpha[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0, None] * alpha_gain
        region = canvas[cy0:cy1, cx0:cx1]
        region *= 1 - a
        region += alpha_gain * rgb[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]

    def draw_run(canvas, run, s, gain):
        t = run.physical(s)
        draw_trails(canvas, run, s, t, gain)
        draw_flashes(canvas, run, s, gain)
        return t, to_screen(run.positions(t))

    def render(frame):
        s = frame / (FRAME_COUNT - 1) * DURATION
        canvas = background.copy()
        gain_a = 1 - smoothstep(
            np.clip((s - SWITCH[0]) / (SWITCH[1] - SWITCH[0]), 0, 1)
        )
        gain_b = smoothstep(np.clip((s - SWITCH[1] + 0.25) / 0.45, 0, 1))
        glow_layer = np.zeros_like(canvas)
        stars = []
        if gain_a > 0:
            _, scr = draw_run(glow_layer, run_a, s, gain_a)
            stars.append((scr, gain_a))
        if gain_b > 0:
            _, scr = draw_run(glow_layer, run_b, s, gain_b)
            stars.append((scr, gain_b))
        # the starting triangle, fading out
        tri = 1 - smoothstep(np.clip((s - 1.0) / 0.8, 0, 1))
        tri_b = window(s, 7.9, 8.9, 0.3)
        tri = max(tri, 0.6 * tri_b)
        if tri > 0:
            line = np.zeros((HEIGHT, WIDTH), np.float32)
            pts = (corners * 16).astype(np.int32)
            cv2.polylines(line, [pts], True, 0.35 * tri, 2, cv2.LINE_AA, 4)
            glow_layer += line[..., None] * np.array([0.9, 0.9, 1.0], np.float32)
        # bloom from the emissive layer (trails, glints)
        small = cv2.resize(
            glow_layer, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA
        )
        bloom = (
            cv2.GaussianBlur(small, (0, 0), 3) * 0.9
            + cv2.GaussianBlur(small, (0, 0), 14) * 1.3
        )
        canvas += glow_layer + cv2.resize(
            bloom, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR
        )
        # the stars in glass
        for scr, g in stars:
            for k in sorted(range(3), key=lambda k: -MASSES[k]):
                draw_sprite(canvas, sprites[k], scr[k], g)
        # star glow (a soft emissive halo around each sphere)
        halo = np.zeros((HEIGHT // 4, WIDTH // 4, 3), np.float32)
        for scr, g in stars:
            for k in range(3):
                c = (int(scr[k][0] / 4), int(scr[k][1] / 4))
                cv2.circle(
                    halo,
                    c,
                    max(2, int(RADII[k] / 4)),
                    (COLOURS[k] * 0.9 * g).tolist(),
                    -1,
                    cv2.LINE_AA,
                )
        halo = cv2.GaussianBlur(halo, (0, 0), 6)
        canvas += cv2.resize(halo, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)

        # tone map
        image = 1.0 - np.exp(-1.25 * canvas)
        image *= 255.0

        # --- text ---------------------------------------------------------------
        if tri > 0.02:  # side lengths on the starting triangle
            for k in range(3):
                o = [i for i in range(3) if i != k]
                mid = corners[o].mean(0)
                out = mid - corners[k]
                out = out / np.linalg.norm(out)
                pos = mid + 42 * out
                mask = side_labels[k][0][0]
                draw_text(
                    image,
                    side_labels[k],
                    int(pos[1] - mask.shape[0] / 2),
                    tri,
                    (210, 215, 230),
                    int(pos[0]),
                )
        label_alpha = max(
            window(s, -1, 2.4, 0.4),
            window(s, 4.6, 7.4, 0.35),
            window(s, 8.0, 9.4, 0.35),
            window(s, 12.0, 16.0, 0.35),
        )
        if label_alpha > 0:
            for scr, g in stars:
                for k in range(3):
                    off = RADII[k] * 0.75 + 12
                    x, y = scr[k][0] + off + 12, scr[k][1] - off - 40
                    draw_text(
                        image,
                        labels[k],
                        int(y),
                        label_alpha * g,
                        (COLOURS[k] * 0.45 + 0.55) * 255,
                        int(x),
                    )
        draw_text(image, text_a, TEXT_Y, window(s, 5.3, 7.5, 0.3), TEXT_COLOUR * 255)
        draw_text(image, text_b, TEXT_Y, window(s, 7.8, 11.0, 0.3), TEXT_COLOUR * 255)
        draw_text(image, text_c, TEXT_Y, window(s, 12.2, 16.0, 0.3), TEXT_COLOUR * 255)

        fade = 1 - smoothstep(np.clip((s - (DURATION - FADE_OUT)) / FADE_OUT, 0, 1))
        return image * fade

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        workers=WORKERS,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    track = soundtrack(run_a, run_b, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


if __name__ == "__main__":
    generate()
