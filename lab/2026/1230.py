"""
Why e^(iπ) = −1

Euler's identity, e^(iπ) = −1, built from nothing but multiplication. Start at 1 and
multiply by the complex number 1 + iπ/n, n times. Each multiplication turns you a
little and stretches you a little, so the walk is a fan of glass triangles, all the
same shape. With n = 1 it overshoots wildly; as n grows the steps shrink, the fan
closes into a half circle, and the walk lands exactly on −1. That limit is what
e^(iπ) means: half a turn.

Then the same recipe, (1 + z/n)^n, is applied to every point of the plane at once.
A rectangle of straight lines rolls up: the horizontal lines become rays, the
vertical ones become circles, and the top and bottom edges zip shut along the
negative numbers. That is the complex exponential, e^(x+iy) = eˣ(cos y + i sin y):
x sets the radius, y the angle.

Listen: bowed strings hold a suspended chord while the walk searches and resolve the
moment it lands on −1; a harp note marks each early step, then the strings swell
again as the whole plane rolls up.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#eulersidentity #complexnumbers #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
from loguru import logger
from scipy.signal import resample_poly

from common import audio
from common.image_processing import ImageProcessingSettings
from common.music import Scale
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    blit_mask,
    draw_hook,
    frame_count,
    hex_to_bgr,
    hook_alpha,
    hook_frames,
    latex_mask,
    palette_lut,
    render_frames,
    smoothstep,
)

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 6.43  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# Opening line (LaTeX, drawn with common.video.draw_hook over the first 3 s).
HOOK_TEX = r"$\mathrm{Why\ does\ }e^{i\pi}\mathrm{\ equal\ }{-}1\mathrm{?}$"
HOOK_Y = 250
HOOK_COLOUR = "#f4f0e7"
HOOK_SIZE = 70

# --- Timeline (s) ------------------------------------------------------------------
ACT1 = (0.0, 5.2)  # the walk: n grows 1 -> N1
N1 = 400
LAND_TOL = 0.03  # the walk "lands" when |(1 + i pi/n)^n + 1| drops below this
REVEAL = (4.2, 4.8)  # e^{i pi} = -1 fades in at the top
SWAP = (6.4, 7.3)  # the camera pulls back
WALK_OUT = (6.5, 7.0)  # the walk fades
GRID_IN = (7.0, 7.6)  # the grid comes in
ACT2 = (7.6, 12.9)  # the plane: n grows 1 -> N2
N2 = 3000
EULER_IN = (12.5, 13.2)  # closing formula
FADE = 0.4  # fade to black at the very end
START_SPEED = 0.35  # share of linear in the n-schedule: motion from frame 0

# --- Layout (px) -------------------------------------------------------------------
CX = WIDTH / 2
ACT1_ORIGIN_Y = 1150  # the real axis in act 1
ACT1_SPAN = 460  # px: the walk's farthest point from 0
ACT2_ORIGIN_Y = 880
ACT2_SCALE = (510.0, 205.0)  # px for the grid's farthest point; max px per unit
TOP_Y = 255  # the big formula
BOTTOM1_Y = (1300, 1410)  # act 1 formula + subtitle
BOTTOM2_Y = (1450, 1555)  # act 2 formula + subtitle / closing formula

# --- The grid of act 2 (the strip -pi <= Im z <= pi) ----------------------------------
GRID_X = (-2.4, 0.8)  # Re z range; vertical lines every 0.4 (x = 0 included)
GRID_COLS, GRID_ROWS = 8, 12  # cells; horizontal lines every pi/6
SUB = 16  # samples per cell edge

# --- Look -----------------------------------------------------------------------------
BG_TOP, BG_BOTTOM = "#07081a", "#020206"
# Iridescent cyclic hues by angle (0 = the positive real axis): gold, rose, violet,
# azure, cyan, mint. The same wheel colours the fan, the grid and the cells.
WHEEL = ["#ffc65c", "#ff6f91", "#a97bff", "#4d8bff", "#33d9e6", "#6cf0a2"]
LIGHT_ANGLE = 2.2  # rad: glass facets facing this direction catch the light
TEXT = (1.75, 1.7, 1.6)  # BGR, linear (tone-mapped to a warm white)
EXPOSURE = 1.15
LINE_GAIN = 1.5
HOT_GAIN = 2.6
SHEENS = ((0.15, 2.0), (4.6, 6.2), (12.6, 14.2))  # (start, end) of light sweeps


def eased(s, a, b):
    return float(smoothstep((s - a) / (b - a)))


def n_of(s, span, top):
    """n(s): from 1 to `top` over `span`, log-eased, with some speed at the start."""
    u = np.clip((np.asarray(s, float) - span[0]) / (span[1] - span[0]), 0, 1)
    f = START_SPEED * u + (1 - START_SPEED) * smoothstep(u)
    return top**f


def walk_end(n):
    """(1 + i pi / n)^n for real n >= 1 (principal power; Re(1 + i pi/n) = 1 > 0)."""
    n = np.asarray(n, float)
    return np.exp(n * np.log(1 + 1j * np.pi / n))


def power(z, n):
    """(1 + z/n)^n for integer n, linearly blended between floor(n) and floor(n) + 1, so
    it is single-valued (no branch cut) and moves continuously with real n."""
    m = int(np.floor(n))
    f = n - m

    def p(k):
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.exp(k * np.log(1 + z / k))
        return np.nan_to_num(out)

    return p(m) if f < 1e-9 else (1 - f) * p(m) + f * p(m + 1)


def land_time():
    """When the walk's end first comes within LAND_TOL of -1 (sampled finely)."""
    s = np.linspace(ACT1[0], ACT1[1], 20001)
    near = np.abs(walk_end(n_of(s, ACT1, N1)) + 1) < LAND_TOL
    return float(s[np.argmax(near)])


def land_time_plane():
    """When the image of i pi under the act-2 power first comes within LAND_TOL of -1."""
    for s in np.linspace(ACT2[0], ACT2[1], 4001):
        if abs(power(np.array(1j * np.pi), float(n_of(s, ACT2, N2))) + 1) < LAND_TOL:
            return float(s)
    return ACT2[1]


def crossing(k, span, top):
    """The time at which n(s) = k on `span` (sampled finely)."""
    s = np.linspace(span[0], span[1], 20001)
    return float(s[np.argmax(n_of(s, span, top) >= k)])


def digit_masks(size):
    """Masks of 0..9 in Computer Modern, each in an equal-width cell on one baseline."""
    row = latex_mask(r"$0\,1\,2\,3\,4\,5\,6\,7\,8\,9$", size)
    ink = row.max(0) > 0.02
    edges = np.flatnonzero(np.diff(ink.astype(int)))
    starts, ends = edges[0::2] + 1, edges[1::2] + 1
    cell = int(0.52 * size) + 2
    digits = []
    for a, b in zip(starts, ends):
        glyph = row[:, a:b]
        box = np.zeros((row.shape[0], cell), np.float32)
        x = (cell - glyph.shape[1]) // 2
        box[:, x : x + glyph.shape[1]] = glyph
        digits.append(box)
    assert len(digits) == 10, len(digits)
    return digits


def views(s):
    """Origin (x, y) and scale (px per unit) of the camera at time s."""
    r = abs(walk_end(n_of(s, ACT1, N1)))  # the walk's end is its farthest point
    scale1 = ACT1_SPAN / max(r, 1.0)
    right_edge = GRID_X[1] + 1j * np.linspace(-np.pi, np.pi, 97)
    extent = np.abs(power(right_edge, float(n_of(s, ACT2, N2)))).max()
    scale2 = min(ACT2_SCALE[1], ACT2_SCALE[0] / extent)
    b = eased(s, *SWAP)
    oy = ACT1_ORIGIN_Y + (ACT2_ORIGIN_Y - ACT1_ORIGIN_Y) * b
    scale = np.exp(np.log(scale1) * (1 - b) + np.log(scale2) * b)
    return CX, oy, scale, b


def generate(settings: ImageProcessingSettings = None):
    """
    Euler's identity as a limit, e^{i pi} = lim (1 + i pi/n)^n, then the whole complex
    exponential as the limit of (1 + z/n)^n on a strip of the plane. A one-shot.

    Act 1 (0-6.5 s): n(s) grows from 1 to N1 = 400 (log-eased, START_SPEED of linear so
    it moves from frame 0). The walk P_k = w^k, w = 1 + i pi/n, k = 0..floor(n), ends at
    w^n (real n, principal power). Its triangles (0, P_k, P_k+1) are all similar, and
    are drawn as a fan of glass: per pixel, the hue is the angle (domain-colouring
    wheel WHEEL), the brightness rises towards the rim along the log spiral
    r = exp(phi log|w| / arg w) through the vertices, and each facet is lit by its
    facing relative to LIGHT_ANGLE. Spokes and vertex dots fade as n grows. The end
    w^n trails a fading tail (its path for n' in [n/4, n]) spiralling onto -1; at
    land_time() (|w^n + 1| < LAND_TOL) a ring pulses at -1 and e^{i pi} = -1 appears.
    The camera keeps the walk's farthest point ACT1_SPAN px from 0.

    Act 2 (6.4-15 s): the camera pulls back and a grid on Re z in GRID_X,
    |Im z| <= pi comes in, then rolls up under (1 + z/n)^n as n grows 1 -> N2 (integer
    powers blended linearly between floor(n) and floor(n) + 1, single-valued). Lines of
    constant Im z = y are coloured by the wheel at angle y; in the limit they become
    rays at angle y and the lines Re z = x circles of radius e^x, so the colours land
    on their own angles. The segment [0, i pi] is white-hot and lands on the upper unit
    semicircle, a second ring pulsing at -1 when its end arrives (land_time_plane). The
    camera keeps the grid's farthest point ACT2_SCALE[0] px from 0. Cells are glass panes tinted by their
    centre's y and lit by facing. Closing line: e^{x+iy} = e^x (cos y + i sin y).

    Render: NumPy + cv2 per frame on the render_frames thread pool: lines and fills
    drawn antialiased into uint8 layers at 1x (cv2 subpixel shift 4), the fan shaded
    per pixel in its bounding box, a light sweep over the glass at SHEENS, a three-scale
    bloom (1.5, 10, 36 px) and tone mapping 1 - exp(-EXPOSURE x). Text is Computer
    Modern (latex_mask), built once and bloomed with the lines. settings.rng is unused:
    the picture is the same for every seed.

    Sound: `soundtrack`, bowed strings with sparse plucks on the picture's timeline.
    The posted soundtrack is `--seed 0` with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)

    t_land, t_land2 = land_time(), land_time_plane()
    logger.info(
        f"Lands within {LAND_TOL} of -1 at {t_land:.2f} s (walk), {t_land2:.2f} s (plane)"
    )

    lut = palette_lut(WHEEL + WHEEL[:1], 720)[:, ::-1].copy()  # BGR, cyclic

    def hue(angle):
        i = ((np.asarray(angle) / (2 * np.pi)) % 1.0 * 719).astype(int)
        return lut[i]

    text = np.array(TEXT, np.float32)

    # Background and constant grids.
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    top, bottom = (
        np.array(hex_to_bgr(c), np.float32) / 255 for c in (BG_TOP, BG_BOTTOM)
    )
    v = (rows / (HEIGHT - 1))[..., None]
    background = top * (1 - v) + bottom * v
    vignette = 1 - 0.5 * (((cols - CX) / WIDTH) ** 2 + ((rows - 900) / HEIGHT) ** 2)
    background = (background * vignette[..., None]).astype(np.float32)
    sweep_u = (0.8 * cols - 0.6 * rows).astype(np.float32)  # the light sweep's axis

    # Text masks.
    hook_masks = [latex_mask(HOOK_TEX, HOOK_SIZE)]
    big = latex_mask(r"$e^{i\pi} = -1$", 120)
    formula1 = latex_mask(r"$\left(1+\frac{i\pi}{n}\right)^{n}$", 66)
    sub1 = latex_mask(
        r"$\mathrm{start\ at\ 1{,}\ multiply\ by\ }1+\frac{i\pi}{n}"
        r"\mathrm{{,}\ \ }n\mathrm{\ times}$",
        40,
    )
    formula2 = latex_mask(r"$\left(1+\frac{z}{n}\right)^{n}$", 66)
    sub2 = latex_mask(
        r"$\mathrm{the\ same\ walk{,}\ for\ every\ point\ of\ the\ plane}$", 40
    )
    closing = latex_mask(r"$e^{x+iy} = e^{x}\,(\cos\,y + i\,\sin\,y)$", 58)
    closing_sub = latex_mask(
        r"$x\mathrm{\ sets\ the\ radius{,}\ \ }y\mathrm{\ the\ angle}$", 40
    )
    n_eq = latex_mask(r"$n =$", 52)
    n_inf = latex_mask(r"$n \to \infty$", 52)
    label_1, label_m1, label_0 = (latex_mask(t, 40) for t in ("$1$", "$-1$", "$0$"))
    label_ipi = latex_mask(r"$i\pi$", 40)
    digits = digit_masks(52)
    thin = np.zeros((digits[0].shape[0], 10), np.float32)

    def counter(n):
        parts = []
        for i, d in enumerate(str(n)):
            if i and (len(str(n)) - i) % 3 == 0:
                parts.append(thin)
            parts.append(digits[int(d)])
        return np.hstack(parts)

    # The grid of act 2, sampled once in the z-plane.
    gx = np.linspace(*GRID_X, GRID_COLS * SUB + 1)
    gy = np.linspace(-np.pi, np.pi, GRID_ROWS * SUB + 1)
    grid_z = gx[None, :] + 1j * gy[:, None]  # (rows, cols)
    row_hues = hue(gy[::SUB])
    cell_y = 0.5 * (gy[::SUB][:-1] + gy[::SUB][1:])
    cell_hues = hue(cell_y)
    zero_col = int(round((0.0 - GRID_X[0]) / (GRID_X[1] - GRID_X[0]) * GRID_COLS)) * SUB
    mid_row = GRID_ROWS * SUB // 2

    dash = [
        np.exp(1j * np.linspace(a, a + np.pi / 40, 6))
        for a in np.arange(0, np.pi - 1e-9, np.pi / 20)  # upper half
    ]

    def pts(z, ox, oy, scale):
        """Complex points -> int32 cv2 points with 4 fractional bits."""
        x = (ox + z.real * scale) * 16
        y = (oy - z.imag * scale) * 16
        out = np.stack([x, y], -1)
        return np.clip(out, -1e6, 1e6).astype(np.int32)

    def bgr255(colour, gain=1.0):
        return tuple(float(c) * 255 * gain for c in colour)

    def tail(layer, where, n, alpha, ox, oy, scale):
        """The recent path of a moving end, n' in [n/4, n], fading out behind it."""
        if n <= 1.001 or alpha <= 0.01:
            return
        p = pts(where(np.geomspace(max(1.0, n / 4), n, 48)), ox, oy, scale)
        for i in range(len(p) - 1):
            a = alpha * ((i + 1) / (len(p) - 1)) ** 1.5
            cv2.line(
                layer,
                tuple(p[i]),
                tuple(p[i + 1]),
                bgr255((1, 1, 1), a),
                2,
                cv2.LINE_AA,
                4,
            )

    def render(frame):
        s = DURATION * frame / (FRAME_COUNT - 1)
        ox, oy, scale, b = views(s)
        a1 = 1 - eased(s, *WALK_OUT)
        a2 = eased(s, *GRID_IN)
        lines = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        hot = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        fill = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
        body = np.zeros((HEIGHT, WIDTH, 3), np.float32)
        words = np.zeros((HEIGHT, WIDTH, 3), np.float32)
        aa, sh = cv2.LINE_AA, 4

        # Axes and the unit circle, faint.
        axis = bgr255((0.55, 0.5, 0.5), 0.28)
        cv2.line(lines, (0, int(oy * 16)), (WIDTH * 16, int(oy * 16)), axis, 1, aa, sh)
        cv2.line(lines, (int(ox * 16), 0), (int(ox * 16), HEIGHT * 16), axis, 1, aa, sh)
        circle = bgr255((0.9, 0.8, 0.75), 0.45 * a1 + 0.0 * a2)
        if a1 > 0.01:
            cv2.polylines(
                lines, [pts(d, ox, oy, scale) for d in dash], False, circle, 1, aa, sh
            )

        # The target -1 and the start 1.
        for z0, gain in ((1.0, 0.7), (-1.0, 1.0)):
            centre = tuple(pts(np.array(z0 + 0j), ox, oy, scale))
            cv2.circle(
                hot, centre, 7 * 16, bgr255((0.95, 0.92, 0.9), 0.6 * gain), 2, aa, sh
            )
        for landing in (t_land, t_land2):  # a ring expanding from -1 on each landing
            pulse = s - landing
            if not 0 <= pulse < 1.6:
                continue
            centre = tuple(pts(np.array(-1 + 0j), ox, oy, scale))
            radius = int((10 + 140 * (1 - (1 - pulse / 1.6) ** 3)) * 16)
            ring = bgr255(hue(np.pi), 0.9 * (1 - pulse / 1.6) ** 1.5)
            cv2.circle(hot, centre, radius, ring, 3, aa, sh)

        # ---- Act 1: the walk to -1 ----------------------------------------------
        if a1 > 0.01:
            n = float(n_of(s, ACT1, N1))
            w = 1 + 1j * np.pi / n
            k_max = int(np.floor(n))
            ks = np.arange(k_max + 1)
            chain = np.exp(ks * np.log(w))
            end = walk_end(n)
            theta = np.angle(w)  # turn per step
            growth = np.log(abs(w))
            spoke_alpha = float(smoothstep((150 - k_max) / 120)) * a1
            dot_alpha = float(smoothstep((40 - k_max) / 25)) * a1
            # sample at most 720 vertices for the outline
            idx = np.unique(np.linspace(0, k_max, min(k_max + 1, 720)).astype(int))
            outline = np.concatenate([[0j], chain[idx], [end]])
            mask = np.zeros((HEIGHT, WIDTH), np.uint8)
            poly = pts(outline, ox, oy, scale)
            cv2.fillPoly(mask, [poly], 255, aa, sh)
            xs, ys = poly[:, 0] / 16, poly[:, 1] / 16
            x0, x1 = int(max(xs.min() - 2, 0)), int(min(xs.max() + 3, WIDTH))
            y0, y1 = int(max(ys.min() - 2, 0)), int(min(ys.max() + 3, HEIGHT))
            if x1 > x0 and y1 > y0:
                X = (cols[y0:y1, x0:x1] - ox) / scale
                Y = (oy - rows[y0:y1, x0:x1]) / scale
                phi = np.clip(np.arctan2(Y, X), 0, None)
                rho = np.hypot(X, Y)
                spiral = np.exp(phi * growth / theta)
                q = np.clip(rho / spiral, 0, 1)
                facet = (np.floor(phi / theta) + 0.5) * theta
                lit = np.clip(np.cos(facet - LIGHT_ANGLE), 0, 1)
                facet_gain = 1 + spoke_alpha * (0.55 * lit - 0.2)
                shade = (0.05 + 0.32 * q**6 + 0.05 * q) * facet_gain
                cover = mask[y0:y1, x0:x1].astype(np.float32) / 255 * a1
                body[y0:y1, x0:x1] += hue(phi) * (shade * cover)[..., None]
            # spokes, rim, vertices
            if spoke_alpha > 0.01:
                o = tuple(pts(np.array(0j), ox, oy, scale))
                for k, p in zip(ks, pts(chain, ox, oy, scale)):
                    colour = bgr255(hue(k * theta), 0.5 * spoke_alpha)
                    cv2.line(lines, o, tuple(p), colour, 1, aa, sh)
            rim = pts(outline[1:], ox, oy, scale)
            rim_angles = np.angle(outline[1:])
            step = max(1, len(rim) // 240)
            for j in range(0, len(rim) - 1, step):
                k2 = min(j + step, len(rim) - 1)
                colour = bgr255(hue(max(rim_angles[j], 0)), 0.95 * a1)
                cv2.line(lines, tuple(rim[j]), tuple(rim[k2]), colour, 2, aa, sh)
            if dot_alpha > 0.01:
                for k, p in zip(ks, pts(chain, ox, oy, scale)):
                    colour = bgr255(hue(k * theta), dot_alpha)
                    cv2.circle(hot, tuple(p), 5 * 16, colour, -1, aa, sh)
            # the end's trajectory and the end itself
            tail(hot, walk_end, n, 0.6 * a1, ox, oy, scale)
            e = tuple(pts(np.array(end), ox, oy, scale))
            cv2.circle(hot, e, 6 * 16, bgr255((1, 1, 1), 0.95 * a1), -1, aa, sh)

        # ---- Act 2: the plane rolls up ------------------------------------------
        if a2 > 0.01:
            n2 = float(n_of(s, ACT2, N2))
            image = power(grid_z, n2)
            # glass panes
            for r in range(GRID_ROWS):
                for c in range(GRID_COLS):
                    r0, r1, c0, c1 = r * SUB, (r + 1) * SUB, c * SUB, (c + 1) * SUB
                    edge = np.concatenate(
                        [
                            image[r0, c0:c1],
                            image[r0:r1, c1],
                            image[r1, c1:c0:-1],
                            image[r1:r0:-1, c0],
                        ]
                    )
                    centre = image[(r0 + r1) // 2, (c0 + c1) // 2]
                    lit = max(np.cos(np.angle(centre) - LIGHT_ANGLE), 0.0)
                    gain = (0.55 + 0.6 * lit) * (0.75 + 0.25 * c / GRID_COLS)
                    cv2.fillPoly(
                        fill,
                        [pts(edge, ox, oy, scale)],
                        bgr255(cell_hues[r], gain),
                        aa,
                        sh,
                    )
            # vertical lines (future circles), faint lilac-white
            for c in range(0, GRID_COLS * SUB + 1, SUB):
                colour = bgr255((0.95, 0.82, 0.85), 0.42 * a2)
                if c == zero_col:
                    lower = pts(image[: mid_row + 1, c], ox, oy, scale)
                    cv2.polylines(
                        lines,
                        [lower],
                        False,
                        bgr255((0.95, 0.9, 0.9), 0.6 * a2),
                        2,
                        aa,
                        sh,
                    )
                    continue
                cv2.polylines(
                    lines, [pts(image[:, c], ox, oy, scale)], False, colour, 1, aa, sh
                )
            # horizontal lines (future rays), coloured by their own angle y
            for j, r in enumerate(range(0, GRID_ROWS * SUB + 1, SUB)):
                colour = bgr255(row_hues[j], 0.9 * a2)
                cv2.polylines(
                    lines, [pts(image[r], ox, oy, scale)], False, colour, 2, aa, sh
                )
            # the segment [0, i pi], white-hot, and its end
            upper = pts(image[mid_row:, zero_col], ox, oy, scale)
            cv2.polylines(hot, [upper], False, bgr255((1, 1, 1), 0.85 * a2), 3, aa, sh)
            e = tuple(pts(image[-1, zero_col], ox, oy, scale))
            cv2.circle(hot, e, 6 * 16, bgr255((1, 1, 1), 0.95 * a2), -1, aa, sh)
            body += fill.astype(np.float32) * (0.09 / 255 * a2)

        # ---- Labels and text ----------------------------------------------------
        def label(mask, z0, dy, alpha):
            x = int(ox + z0.real * scale)
            y = int(oy - z0.imag * scale + dy)
            blit_mask(words, mask, x, y, text * 0.8, alpha, "centre")

        land_a = eased(s, t_land - 1.0, t_land)
        label(label_1, 1 + 0j, 16, 0.85 * a1)
        label(label_m1, -1 + 0j, 16, 0.6 + 0.4 * land_a)
        label(label_0, 0j, 16, 0.6 * a1)
        if a2 > 0.01:
            ipi = power(np.array(1j * np.pi), float(n_of(s, ACT2, N2)))
            # the white segment's end is labelled i pi until it is near -1
            label(
                label_ipi, ipi, -58, a2 * (1 - eased(s, ACT2[0] + 2.0, ACT2[0] + 3.0))
            )

        reveal = eased(s, *REVEAL) * (1 - eased(s, SWAP[0], SWAP[0] + 0.5))
        reveal = max(reveal, eased(s, *EULER_IN))
        if reveal > 0:
            blit_mask(words, big, int(CX), TOP_Y, text * 1.05, reveal, "centre")

        def formula_row(formula, n_value, n_alpha_inf, y, alpha):
            cnt = n_eq_mask = None
            n_eq_mask = n_eq
            cnt = counter(n_value)
            gap = 44
            width = formula.shape[1] + gap + n_eq.shape[1] + 16 + 4 * digits[0].shape[1]
            x = int(CX - width / 2)
            fy = y
            blit_mask(words, formula, x, fy, text, alpha)
            nx = x + formula.shape[1] + gap
            ny = fy + (formula.shape[0] - n_eq.shape[0]) // 2
            if n_alpha_inf < 1:
                blit_mask(words, n_eq_mask, nx, ny, text, alpha * (1 - n_alpha_inf))
                dy = ny + n_eq.shape[0] - cnt.shape[0] + 4
                blit_mask(
                    words,
                    cnt,
                    nx + n_eq.shape[1] + 16,
                    dy,
                    text,
                    alpha * (1 - n_alpha_inf),
                )
            if n_alpha_inf > 0:
                blit_mask(words, n_inf, nx, ny, text, alpha * n_alpha_inf)

        alpha1 = 1 - eased(s, SWAP[0], SWAP[0] + 0.5)
        if alpha1 > 0:
            n_inf_a = eased(s, ACT1[1] - 0.2, ACT1[1] + 0.3)
            formula_row(formula1, int(n_of(s, ACT1, N1)), n_inf_a, BOTTOM1_Y[0], alpha1)
            blit_mask(words, sub1, int(CX), BOTTOM1_Y[1], text * 0.8, alpha1, "centre")
        alpha2 = eased(s, SWAP[1] - 0.5, SWAP[1]) * (
            1 - eased(s, EULER_IN[0] - 0.6, EULER_IN[0])
        )
        if alpha2 > 0:
            n_inf_a = eased(s, ACT2[1] - 0.2, ACT2[1] + 0.3)
            formula_row(formula2, int(n_of(s, ACT2, N2)), n_inf_a, BOTTOM2_Y[0], alpha2)
            blit_mask(words, sub2, int(CX), BOTTOM2_Y[1], text * 0.8, alpha2, "centre")
        alpha3 = eased(s, *EULER_IN)
        if alpha3 > 0:
            blit_mask(words, closing, int(CX), BOTTOM2_Y[0], text, alpha3, "centre")
            blit_mask(
                words,
                closing_sub,
                int(CX),
                BOTTOM2_Y[1] + 10,
                text * 0.8,
                alpha3,
                "centre",
            )

        # ---- Light: glass sheen, bloom, tone map ----------------------------------
        for a, z in SHEENS:
            if a <= s <= z:
                u = (s - a) / (z - a)
                centre = -900 + 2800 * float(smoothstep(u))
                band = np.exp(-(((sweep_u - centre) / 160.0) ** 2))
                body *= (1 + 1.8 * band)[..., None]
        emission = lines.astype(np.float32) * (LINE_GAIN / 255)
        emission += hot.astype(np.float32) * (HOT_GAIN / 255)
        emission += words
        glow_src = emission + 0.6 * body
        halo = cv2.GaussianBlur(emission, (0, 0), 1.5)
        small = cv2.resize(
            glow_src, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA
        )
        mid = cv2.GaussianBlur(small, (0, 0), 2.5)
        tiny = cv2.resize(
            small, (WIDTH // 8, HEIGHT // 8), interpolation=cv2.INTER_AREA
        )
        wide = cv2.GaussianBlur(tiny, (0, 0), 4.5)
        glow = 0.55 * cv2.resize(mid, (WIDTH, HEIGHT)) + 0.6 * cv2.resize(
            wide, (WIDTH, HEIGHT)
        )
        image = background + body + emission + 0.35 * halo + glow
        image = 255.0 * (1.0 - np.exp(-EXPOSURE * image))
        fade = eased(s, DURATION - FADE, DURATION)
        if fade > 0:
            image *= 1 - fade
        out = np.clip(image, 0, 255).astype(np.uint8)
        if frame < n_hook:
            out = draw_hook(out, hook_masks, hook_alpha(frame), HOOK_Y, HOOK_COLOUR)
        return out

    n_hook = hook_frames()
    render_frames(settings, render, FRAME_COUNT)
    track = soundtrack(t_land, t_land2, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


STRINGS_SR = 16_000  # strings are synthesised at a third of the rate, then upsampled


def bowed(freq, duration, velocity, attack, release, brightness):
    """audio.strings at STRINGS_SR, upsampled to audio.SAMPLE_RATE: the section is
    rolled off above ~4 kHz anyway, and this is several times faster."""
    held = audio.strings(
        freq, duration, velocity, attack, release, brightness, sr=STRINGS_SR
    )
    return resample_poly(held, audio.SAMPLE_RATE // STRINGS_SR, 1, axis=0)


def soundtrack(t_land, t_land2, rng):
    """
    Cinematic swell on the picture's timeline: bowed strings hold the harmony, sparse
    harp-like plucks mark the maths. No beat; one-shot (circular=False everywhere,
    master(loop=False)).

    Act 1: IV, then a suspended V that grows (louder, brighter) as the walk closes in,
    resolving to I with an added ninth at t_land, the moment |(1 + i pi/n)^n + 1| <
    LAND_TOL. A pluck sounds as n passes 2, 3, 4, 5, 6 and 8 (a new step of the walk),
    the pitch rising with the step and panned to where the walk's end is. Act 2: vi, IV,
    V sus4 while the plane rolls up (plucks as n passes 2, 3, 5 and 10), home to I when
    i pi lands on -1 again (t_land2), ringing out over the rest. Low strings double
    each chord root an octave down. Delay and a long room.
    """
    root = int(rng.choice((48, 50, 52)))  # C3, D3, E3
    scale = Scale(root, "major")
    track = audio.silence(DURATION)

    def chord(degree, start, end, velocity, brightness, sus=False, ninth=False):
        notes = scale.chord(degree, 3)
        if sus:
            notes[1] = scale.note(degree + 3)
        if ninth:
            notes.append(scale.note(degree + 8))
        attack = 0.5 if start <= 0.05 else 1.1
        for j, midi in enumerate(notes):
            held = bowed(
                float(audio.midi_to_hz(midi)),
                end - start,
                velocity,
                attack,
                2.2,
                brightness,
            )
            audio.add(track, held, start, circular=False)
        low = bowed(
            float(audio.midi_to_hz(notes[0] - 12)),
            end - start,
            0.8 * velocity,
            attack,
            2.2,
            0.3,
        )
        audio.add(track, low, start, circular=False)

    def pluck(degree, when, velocity, position, octave=1):
        note = audio.pluck(scale.hz(degree, octave), velocity, length=3.0)
        audio.add(track, audio.pan(note, position), when, circular=False)

    sus_from = crossing(12, ACT1, N1)
    chord(3, 0.0, sus_from + 0.3, 0.22, 0.35)
    chord(4, sus_from - 0.3, t_land + 0.25, 0.27, 0.55, sus=True)
    chord(0, t_land, SWAP[0] + 0.9, 0.3, 0.6, ninth=True)
    pluck(0, 0.03, 0.4, 0.3)
    for i, k in enumerate((2, 3, 4, 5, 6, 8)):
        when = crossing(k, ACT1, N1)
        end = walk_end(k)
        pluck(1 + i, when, 0.32 + 0.03 * i, float(np.clip(end.real / 3, -0.7, 0.7)))
    for j, degree in enumerate((0, 2, 4)):
        pluck(degree, t_land + 0.09 * j, 0.42, -0.6 + 0.2 * j, octave=1)

    a2 = GRID_IN[0]
    mid = crossing(5, ACT2, N2)
    chord(5, a2 - 0.4, mid + 0.3, 0.24, 0.4)
    chord(3, mid - 0.3, mid + 1.3, 0.26, 0.5)
    chord(4, mid + 1.0, t_land2 + 0.25, 0.29, 0.6, sus=True)
    chord(0, t_land2, DURATION - 1.8, 0.34, 0.65, ninth=True)
    for i, k in enumerate((2, 3, 5, 10)):
        pluck((5, 4, 2, 1)[i], crossing(k, ACT2, N2), 0.32, 0.4 - 0.25 * i)
    for j, degree in enumerate((0, 4, 7)):
        pluck(degree, t_land2 + 0.11 * j, 0.42, -0.4 + 0.4 * j, octave=1)
    pluck(0, t_land2, 0.4, 0.0, octave=0)

    track = audio.highpass(track, 45.0, circular=False)
    track = audio.delay(track, 0.42, feedback=0.38, wet=0.2, circular=False)
    track = audio.reverb(track, rng, rt60=5.5, wet=0.45, tone=3800.0, circular=False)
    audio.fade(track, 0.0, 0.6)
    logger.info(
        f"Soundtrack: root {root}, sus from {sus_from:.2f} s, lands at {t_land:.2f} s "
        f"and {t_land2:.2f} s"
    )
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
