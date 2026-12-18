"""
651 Million Pixels of Galaxies

A flight through one of the first images from NASA's Nancy Grace Roman Space
Telescope, released on 7 December 2026. It is a deep field around Abell 3128, a
cluster of a few hundred galaxies about 800 million light-years away. The file is
31,000 × 21,000 pixels, so we fly into it: the giant galaxies at the heart of the
cluster, a spiral trailing a tail, a patch crowded with faint, distant galaxies, and
a star in our own Milky Way that wandered into the shot.

The camera takes the smoothest route between stops. Zooming and panning together
behave like a hyperbolic plane, so the shortest path to a far-off spot is not a
straight slide: you pull back, glide, and dive in again (van Wijk and Nuij's
optimal pan-and-zoom path).

At the same sharpness, a 24-megapixel iPhone photo would cover only a small box of
this picture; even a 100-megapixel Hasselblad covers about a sixth of it.

The music follows the camera: a soft pad changes chord at every stop, a shimmer
grows the deeper we zoom, the air rises on each glide, and a note rings as each
camera's box appears.

Image: NASA's Nancy Grace Roman Space Telescope. Credit: NASA, Caltech/IPAC, STScI.
Made with Python & OpenCV. Sound synthesized in NumPy.
#nasa #romanspacetelescope #deepfield #galaxycluster #mathart
"""

import gc
import math

import cv2
import numpy as np
from loguru import logger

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
HOOK = "651 million pixels.\nYour phone takes 24 million."
HOOK_Y = 300
HOOK_COLOUR = "#f4f0e7"

DURATION = 38.0  # seconds, a one-shot
FRAME_COUNT = frame_count(DURATION)

PICTURE = r"C:/Users/Alejandro/Pictures/roman_abell3128.jpg"  # 31000 x 21000 px
SS = 2  # supersampling of the warp
RHO = 1.0  # van Wijk-Nuij zoom/pan trade-off (smaller: less pull-back)
DRIFT = 0.86  # each stop slowly zooms in to this fraction of its width

# Camera stops: (centre x, centre y, visible width) in source pixels, arrival time,
# leave time, label lines. The frame shows `width` source px across its 1080 px.
STOPS = [
    (15500, 9100, 9500, 0.0, 0.0, ()),
    (
        16304,
        10932,
        2600,
        3.8,
        7.2,
        (
            r"$\mathrm{Abell\ 3128{,}\ a\ cluster\ of\ galaxies}$",
            r"$\mathrm{800\ million\ light\text{-}years\ away}$",
        ),
    ),
    (
        16020,
        6944,
        1700,
        9.6,
        12.8,
        (
            r"$\mathrm{giant\ galaxies{,}\ several\ in\ one\ glow}$",
            r"$\mathrm{the\ heart\ of\ the\ cluster}$",
        ),
    ),
    (
        14292,
        13636,
        900,
        15.6,
        18.6,
        (r"$\mathrm{a\ spiral{,}\ trailing\ a\ tail}$",),
    ),
    (
        20400,
        15500,
        1000,
        21.2,
        24.4,
        (
            r"$\mathrm{every\ faint\ smudge\ is\ a\ galaxy}$",
            r"$\mathrm{hundreds\ of\ thousands\ in\ one\ picture}$",
        ),
    ),
    (
        12660,
        7892,
        2600,
        27.0,
        30.0,
        (
            r"$\mathrm{a\ star\ in\ our\ own\ Milky\ Way}$",
            r"$\mathrm{its\ spikes\ come\ from\ Roman\text{'}s\ mirror\ supports}$",
        ),
    ),
    (15500, 10500, 26660, 32.0, 38.0, ()),  # the whole field, for the comparison
]

# End: other cameras' photos at Roman's sharpness, i.e. their real pixel dimensions
# drawn in source pixels, sharing a bottom-left corner. They grow in one by one.
CAMERAS = [  # (width px, height px, legend, colour, appear at s)
    (5712, 4284, r"$\mathrm{iPhone}\quad 24\ \mathrm{MP}$", "#8ce1c8", 33.0),
    (8192, 5464, r"$\mathrm{Canon\ EOS\ R5}\quad 45\ \mathrm{MP}$", "#f2be6a", 33.9),
    (
        11656,
        8742,
        r"$\mathrm{Hasselblad\ X2D\ II}\quad 100\ \mathrm{MP}$",
        "#f58c96",
        34.8,
    ),
]
CAMERA_CORNER = (9800, 15300)  # shared bottom-left corner, source px
GROW = 0.6  # s for a rectangle to grow to full size
END_TITLE = (
    r"$\mathrm{Roman{,}\ 651\ million\ pixels}$",
    r"$\mathrm{the\ same\ number\ of\ pixels\ in\ a\ photo\ from\ldots}$",
)
END_TITLE_AT = 32.2  # s

# --- Sound -------------------------------------------------------------------------
LEADS = {  # --audio-only tag -> (voice, octave above the root)
    "bells": (audio.bell, 2),
    "rhodes": (audio.rhodes, 1),
    "harp": (audio.pluck, 1),
}
LEAD = "rhodes"
MODE = "lydian"  # dreamy, floating
ROOTS = range(50, 54)  # MIDI roots, D3..F3
CHORDS = (0, 1, 5, 2, 1, 4, 0)  # lydian degrees: the opening, each stop, the end

# --- Layout & look -----------------------------------------------------------------
LABEL_Y = 1390  # top of the first label line
LABEL_SIZE = (52, 40)
LABEL_GAP = 72
ZOOM_Y = 1250
TEXT, TEXT_DIM, ACCENT = "#f4f0e7", "#a59fb8", "#f2b46a"
FADE = 0.4  # s
LEAD_IN = 0.8  # s a label shows before the camera arrives
LINGER = 0.6  # s it stays after the camera leaves


def van_wijk_nuij(a, b):
    """
    Optimal pan & zoom path from a = (x, y, w) to b: returns (S, f) with f(s) ->
    (x, y, w) for s in [0, S], S the path length in the hyperbolic pan-zoom metric.
    """
    (x0, y0, w0), (x1, y1, w1) = a, b
    dx, dy = x1 - x0, y1 - y0
    u1 = math.hypot(dx, dy)
    r2, r4 = RHO**2, RHO**4
    if u1 < 1e-6:
        k = 1.0 if w1 > w0 else -1.0
        S = abs(math.log(w1 / w0)) / RHO
        return S, lambda s: (x0, y0, w0 * math.exp(k * RHO * s))

    def r(i):
        w = (w0, w1)[i]
        bi = (w1**2 - w0**2 + (-1) ** i * r4 * u1**2) / (2 * w * r2 * u1)
        return math.log(-bi + math.sqrt(bi * bi + 1))

    r0, r1 = r(0), r(1)
    S = (r1 - r0) / RHO

    def f(s):
        u = w0 / r2 * (math.cosh(r0) * math.tanh(RHO * s + r0) - math.sinh(r0))
        w = w0 * math.cosh(r0) / math.cosh(RHO * s + r0)
        return x0 + dx * u / u1, y0 + dy * u / u1, w

    return S, f


def camera(seconds):
    """(x, y, w) at time `seconds`: eased optimal paths between drifting stops."""
    for i, (x, y, w, arrive, leave, _) in enumerate(STOPS):
        if seconds <= leave or i == len(STOPS) - 1:
            if seconds >= arrive:  # resting: a slow zoom in at the stop
                span = max(leave - arrive, 1e-6)
                q = min((seconds - arrive) / span, 1.0)
                return x, y, w * (DRIFT**q if 0 < i < len(STOPS) - 1 else 1)
            px, py, pw, _, pleave, _ = STOPS[i - 1]
            start = (px, py, pw * (DRIFT if i > 1 else 1))
            S, f = van_wijk_nuij(start, (x, y, w))
            q = (seconds - pleave) / (arrive - pleave)
            return f(S * float(smoothstep(q)))
    raise AssertionError(seconds)


def pyramid(image):
    """Mip levels: level l is the picture area-averaged by 2**l."""
    levels = [image]
    while max(levels[-1].shape[:2]) > 1500:
        prev = levels[-1]
        h, w = prev.shape[:2]
        levels.append(cv2.resize(prev, (w // 2, h // 2), interpolation=cv2.INTER_AREA))
    return levels


def generate(settings: ImageProcessingSettings = None):
    """
    A 35 s one-shot camera tour of the Nancy Grace Roman Space Telescope's first deep
    field around the galaxy cluster Abell 3128 (released 2026-12-07; NASA, Caltech/IPAC,
    STScI), a 31000 x 21000 px JPEG at PICTURE.

    Camera: a state (x, y, w), centre and visible width in source pixels. Between
    STOPS it follows van Wijk & Nuij's optimal pan-and-zoom path (2003) with
    rho = 1: with u the distance along the line between the centres,
    u(s) = w0/rho^2 (cosh r0 tanh(rho s + r0) - sinh r0), w(s) = w0 cosh r0 /
    cosh(rho s + r0), a geodesic of the hyperbolic metric ds^2 = (rho^2 du^2 +
    dw^2)/(rho w)^2-ish on pan-zoom space; the path parameter is eased with smoothstep
    over each travel. At each stop the camera drifts in to DRIFT of its width.

    Rendering: the picture is decoded once and area-averaged into a mip pyramid. A
    frame at source scale s = w / 1080 (per output px) renders at SS = 2 x size:
    the two levels around s / SS are warped (cv2.warpAffine, bilinear, on a cropped
    window) and blended by the fractional level (trilinear), then INTER_AREA
    downsampled. LaTeX labels fade in at each stop, with a zoom counter
    (31000 / w). Frames are a pure
    function of time, rendered on the thread pool. Nothing is random, so --seed does
    not change the picture.

    End: CAMERAS draws the iPhone (24 MP, 5712 x 4284), Canon EOS R5 (45 MP,
    8192 x 5464) and Hasselblad X2D II 100C (100 MP, 11656 x 8742) frames at Roman's
    pixel scale, sharing a corner, growing in one by one, with a legend.

    Soundtrack (`soundtrack`, ambient one-shot, lydian): a 4-note pad chord per stop
    (CHORDS, changing on arrival) over a root drone, a bright pad octave whose level
    follows the zoom depth, band-passed noise following the camera speed (both from
    `camera`, the same closed form as the frames), a rising 4-note arpeggio on each
    arrival plus two random "passing star" notes per stop, one note per camera box
    and a rolled home chord with a "u" choir at the end; reverb 4.5 s. `--audio-only
    bells|rhodes|harp` picks the lead (LEAD = "rhodes", seed 0, is the posted one).
    """
    settings = settings or ImageProcessingSettings(1)
    if settings.audio_only:
        levels = None
    else:
        image = cv2.imread(PICTURE, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(PICTURE)
        logger.info(f"Picture {image.shape[1]} x {image.shape[0]} px")
        levels = pyramid(image)
        del image

    def colour(hex_):
        return np.array([int(hex_[i : i + 2], 16) for i in (5, 3, 1)], np.float32)

    text, dim, accent = colour(TEXT), colour(TEXT_DIM), colour(ACCENT)
    labels = [
        [latex_mask(t, LABEL_SIZE[min(j, 1)]) for j, t in enumerate(stop[5])]
        for stop in STOPS
    ]
    end_title = [latex_mask(END_TITLE[0], 52), latex_mask(END_TITLE[1], 38)]
    legends = [latex_mask(c[2], 40) for c in CAMERAS]
    zooms = {}

    def zoom_mask(z):
        if z not in zooms:
            zooms[z] = latex_mask(rf"$\times {z}$", 46)
        return zooms[z]

    for z in range(1, 50):  # build up front: render() runs on many threads
        zoom_mask(z)

    def label_alpha(seconds, i):
        _, _, _, arrive, leave, _ = STOPS[i]
        if i == len(STOPS) - 1:
            leave = DURATION + 1
        start, end = arrive - LEAD_IN, leave + LINGER
        return float(
            smoothstep((seconds - start) / FADE) * smoothstep((end - seconds) / FADE)
        )

    def render(frame):
        seconds = frame / FRAME_COUNT * DURATION
        x, y, w = camera(seconds)
        out_w, out_h = WIDTH * SS, HEIGHT * SS
        scale = w / out_w  # full-res px per supersampled px
        lv = min(max(math.log2(max(scale, 1e-9)), 0.0), len(levels) - 1.0)
        l0 = int(math.floor(lv))
        l1 = min(l0 + 1, len(levels) - 1)
        t = lv - l0
        # level l holds the picture at 1/2**l: source point (x, y) is at (x, y)/2**l,
        # and one output px spans scale/2**l level px.
        k0 = scale / 2**l0
        i0 = warp(levels[l0], k0, x / 2**l0, y / 2**l0, out_w, out_h)
        if t > 1e-3 and l1 != l0:
            k1 = scale / 2**l1
            i1 = warp(levels[l1], k1, x / 2**l1, y / 2**l1, out_w, out_h)
            i0 = cv2.addWeighted(i0, 1 - t, i1, t, 0)
        image = cv2.resize(i0, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        image = image.astype(np.float32)

        for i, masks in enumerate(labels):
            if not masks:
                continue
            a = label_alpha(seconds, i)
            if a <= 0:
                continue
            for j, m in enumerate(masks):
                blit_mask(
                    image,
                    m,
                    WIDTH // 2,
                    LABEL_Y + j * LABEL_GAP,
                    text if j == 0 else dim,
                    a,
                    anchor="centre",
                )
        z = max(1, round(31000 / w))
        a_zoom = float(smoothstep((31.0 - seconds) / FADE))
        if a_zoom > 0 and z < 50:
            blit_mask(image, zoom_mask(z), WIDTH // 2, ZOOM_Y, accent, a_zoom, "centre")
        if seconds >= END_TITLE_AT:
            draw_end(image, seconds, x, y, w, text, dim)
        return image

    def draw_end(image, seconds, x, y, w, text, dim):
        """The closing comparison: title, growing camera rectangles, legend."""
        a = float(smoothstep((seconds - END_TITLE_AT) / FADE))
        blit_mask(image, end_title[0], WIDTH // 2, 300, text, a, "centre")
        blit_mask(image, end_title[1], WIDTH // 2, 372, dim, a, "centre")
        per_px = w / WIDTH

        def screen(sx, sy):
            return (sx - x) / per_px + WIDTH / 2, (sy - y) / per_px + HEIGHT / 2

        cx, cy = CAMERA_CORNER
        legend_y = int(screen(0, 21000)[1]) + 40
        glow = np.zeros_like(image)
        lines = []
        for j, (rw, rh, _, hex_, at) in enumerate(CAMERAS):
            g = float(smoothstep((seconds - at) / GROW))
            if g <= 0:
                continue
            c = colour(hex_)
            x0, y1 = screen(cx, cy)
            x1, y0 = screen(cx + g * rw, cy - g * rh)
            p0, p1 = (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1)))
            cv2.rectangle(glow, p0, p1, tuple(map(float, c)), 6, cv2.LINE_AA)
            lines.append((p0, p1, c))
            blit_mask(image, legends[j], WIDTH // 2, legend_y + 64 * j, c, g, "centre")
        if lines:
            image += 0.8 * cv2.GaussianBlur(glow, (0, 0), 6)
            for p0, p1, c in lines:
                cv2.rectangle(image, p0, p1, tuple(map(float, c)), 2, cv2.LINE_AA)

    def warp(level, k, sx, sy, out_w, out_h):
        h, w = level.shape[:2]
        half_w, half_h = out_w * k / 2 + 4, out_h * k / 2 + 4
        x0, y0 = int(max(sx - half_w, 0)), int(max(sy - half_h, 0))
        x1, y1 = int(min(sx + half_w + 2, w)), int(min(sy + half_h + 2, h))
        if x0 >= x1 or y0 >= y1:
            return np.zeros((out_h, out_w, 3), np.uint8)
        m = np.array(
            [
                [1 / k, 0, out_w / 2 - (sx - x0) / k],
                [0, 1 / k, out_h / 2 - (sy - y0) / k],
            ]
        )
        return cv2.warpAffine(
            level[y0:y1, x0:x1],
            m,
            (out_w, out_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    lead = settings.audio_tag if settings.audio_tag in LEADS else LEAD
    track = soundtrack(lead, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def camera_curves(step: float = 0.01):
    """Depth (0 at the opening view .. 1 at the deepest zoom) and camera speed, per step."""
    times = np.arange(0.0, DURATION + step, step)
    xyw = np.array([camera(t) for t in times])
    w = xyw[:, 2]
    depth = np.clip(np.log(STOPS[0][2] / w) / np.log(STOPS[0][2] / w.min()), 0, 1)
    # speed in the pan-zoom metric: screen widths panned and e-folds zoomed per second
    dx = np.gradient(xyw[:, 0], step) / w
    dy = np.gradient(xyw[:, 1], step) / w
    dz = np.gradient(np.log(w), step)
    speed = np.sqrt(dx**2 + dy**2 + dz**2)
    return times, depth, speed / speed.max()


def envelope(times, values, n, sr=audio.SAMPLE_RATE):
    """A per-sample (n, 1) envelope interpolated from a curve."""
    return np.interp(np.arange(n) / sr, times, values)[:, None]


def soundtrack(lead, rng):
    """Ambient one-shot: lydian pad bed, depth shimmer, travel air, lead motifs."""
    sr = audio.SAMPLE_RATE
    voice, octave = LEADS[lead]
    scale = Scale(int(rng.choice(ROOTS)), MODE)
    times, depth, speed = camera_curves()
    n = len(audio.silence(DURATION))
    bed, shimmer, leads = (audio.silence(DURATION) for _ in range(3))

    # Bed: a chord per stop, changing as the camera arrives, crossfading over ~2 s.
    changes = [s[3] for s in STOPS]
    for i, (start, degree) in enumerate(zip(changes, CHORDS)):
        end = changes[i + 1] if i + 1 < len(changes) else DURATION
        on = max(start - 1.0, 0.0)
        hold = end - on
        for note in Scale.chord(scale, degree, 4, octave=-1):
            hz = float(audio.midi_to_hz(note))
            attack = 0.5 if i == 0 else 2.0
            audio.add(bed, audio.pad(hz, hold, 0.32, attack, 2.5, 0.3), on, False)
            audio.add(
                shimmer, audio.pad(2 * hz, hold, 0.35, attack, 2.5, 0.85, 12), on, False
            )
    sub = audio.pad(scale.hz(0, octave=-1), DURATION - 1.5, 0.3, 1.0, 1.5, 0.0, 3)
    audio.add(bed, sub, 0.0, False)
    bed += shimmer * (0.15 + 0.85 * envelope(times, depth, n))

    # Air: soft filtered noise that follows the camera's speed on the glides.
    air = rng.standard_normal((n, 2))
    air = audio.lowpass(audio.highpass(air, 300, circular=False), 2200, circular=False)
    air *= 0.05 * envelope(times, speed**1.5, n) / np.abs(air).max()
    bed += air

    # Lead: a hello note, a rising figure on each arrival, a few passing stars.
    def strike(degree, when, velocity, where=0.0, octave_shift=0):
        hz = scale.hz(degree, octave=octave + octave_shift)
        audio.add(leads, audio.pan(voice(hz, velocity), where), when, False)

    strike(0, 0.05, 0.5)
    for i, stop in enumerate(STOPS[1:-1], start=1):
        arrive, leave = stop[3], stop[4]
        root = CHORDS[i]
        for k, step in enumerate((0, 2, 4, 6)):
            strike(
                root + step, arrive - 0.3 + 0.32 * k, 0.5 - 0.06 * k, -0.4 + 0.27 * k
            )
        for when in np.sort(rng.uniform(arrive + 1.4, leave, 2)):
            strike(
                int(rng.choice((0, 2, 4, 7, 9))) + root,
                when,
                0.28,
                float(rng.uniform(-0.7, 0.7)),
                1,
            )

    # End: one note per camera rectangle, then the home chord with a soft choir.
    for j, cam in enumerate(CAMERAS):
        strike((4, 7, 9)[j], cam[4], 0.5, (-0.4, 0.0, 0.4)[j])
    final = CAMERAS[-1][4] + 0.9
    for k, degree in enumerate((0, 4, 7, 8)):
        strike(degree, final + 0.08 * k, 0.45, -0.3 + 0.2 * k, -1)
    for note in Scale.chord(scale, 0, 3):
        hz = float(audio.midi_to_hz(note))
        audio.add(
            bed,
            audio.choir(hz, DURATION - final, 0.35, 1.5, 1.0, "u"),
            final - 0.5,
            False,
        )

    if lead == "rhodes":
        leads = audio.delay(leads, 0.45, 0.35, 0.3, circular=False)
    mix = bed + leads
    mix = audio.reverb(mix, rng, 4.5, 0.38, tone=5000, circular=False)
    audio.fade(mix, 0.0, 1.5)
    return audio.master(mix, loop=False)


if __name__ == "__main__":
    generate()
