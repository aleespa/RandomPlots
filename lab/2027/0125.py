"""
An AI Beat a 56-Year-Old Record by One Multiplication

Matrix multiplication the school way: two 4×4 matrices take 64 multiplications. In
1969 Volker Strassen did it with 49, and for 56 years nobody beat that for complex
numbers.

In 2025 Google DeepMind's AI AlphaEvolve found 48. Each glowing orb is one
multiplication; the tiles show which entries of A and B it mixes (with weights like
½ and i/2) and where it lands in C. Add all 48 and you get A×B exactly. This
arithmetic is what AI itself runs on. Can it be done with 47? Nobody knows.

Listen: a choir holds the chords; a glass bell rings for each product that mixes all
16 entries of A.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#matrixmultiplication #linearalgebra #mathart #generativeart #randomplots
"""

import gc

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
HOOK = "An AI broke a\n56-year-old record"
HOOK_Y = 236
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a one-shot
FRAME_COUNT = frame_count(DURATION)
WORKERS = 6  # threads: other renders share this machine

# --- Story (seconds) -----------------------------------------------------------------
VANISH = (1.3, 2.5)  # Strassen: 15 of the 64 orbs flare out, one after another
TO_STRASSEN = (2.0, 0.55, 0.9)  # start, stagger, duration: the cube -> 7 groups of 7
HEAT = (3.45, 4.2)  # the 49th orb heats up ... and bursts at HEAT[1]
TO_SPHERE = (4.25, 0.4, 0.9)  # the 48 survivors -> a sphere
SWEEP = (5.5, 13.3)  # one product after another lights up, with its recipe below
FINAL = 13.45  # all 48 lit, C complete
FADE_OUT = 0.4

# --- Layout (px) ---------------------------------------------------------------------
CX, CY = WIDTH / 2, 790.0  # centre of the orbs
FOCAL = 1500.0  # perspective
CUBE_STEP, CUBE_R = 160.0, 36.0  # the 4x4x4 cube of products a_ik * b_kj
HEPT_R1, HEPT_R2, HEPT_ORB = (
    280.0,
    92.0,
    35.0,
)  # 7 groups of 7 (Strassen inside Strassen)
SPHERE_R, SPHERE_ORB = 340.0, 46.0  # the 48 products
COUNT_Y = 1175  # the big counter (first five seconds)
TOP_Y = 240  # headline after the hook
PRODUCT_Y = 1172  # "product k of 48"
GRID_Y = 1250  # tiles: the recipe of the current product
TILE, GAP = 50, 6
GRID_W = 4 * TILE + 3 * GAP
GRID_X = (106, 432, 758)  # left edges of the A, B and C grids
SHADOW = 0.85  # darkness of the halo behind text

# --- Look: dark glass ----------------------------------------------------------------
BG = np.array([0.004, 0.006, 0.016])
NEBULA = np.array([0.020, 0.030, 0.075])
ICE = np.array([[0.25, 0.80, 1.00], [0.45, 0.55, 1.00], [0.75, 0.45, 1.00]])  # RGB
GOLD = np.array([1.00, 0.70, 0.28])
WHITE = np.array([1.0, 1.0, 1.0])
# coefficient colours by complex phase: +1, +i, -1, -i
PHASE_RGB = np.array(
    [[0.30, 0.85, 1.00], [0.78, 0.48, 1.00], [1.00, 0.62, 0.22], [0.40, 1.00, 0.62]]
)
TEXT_RGB = np.array([0.96, 0.94, 0.90])
EXPOSURE = 1.15

# --- Sound ---------------------------------------------------------------------------
ROOT = 50  # D3: D lydian
CHORDS = (  # (start s, MIDI notes) for the choir bed
    (0.0, (50, 57, 62, 66)),  # D add9 colour: the school method
    (2.0, (47, 54, 59, 62)),  # B minor: Strassen
    (4.2, (43, 50, 57, 62, 66)),  # G major 9 (lydian IV): the record falls
    (FINAL, (38, 50, 57, 62, 66, 69)),  # home: D
)

# The AlphaEvolve rank-48 decomposition of the 4x4 matrix multiplication tensor, as
# published by Google DeepMind (github.com/google-deepmind/alphaevolve_results,
# mathematical_results.ipynb, "decomposition_444"). Every coefficient is
# (a + b i) / 2 with a, b in {-1, 0, 1}; each is stored as two letters a..e = -2..2
# (twice the real part, twice the imaginary part). Term r multiplies
# m_r = (sum U[r, 4i+j] A[i, j]) * (sum V[r, 4j+k] B[j, k]) and adds W[r, 4k+i] m_r
# to C[i, k].
# U: term-major, 16 coefficients per term, 2 letters each (real, imag)
_U_CODE = (
    "ddddccccdbdbccccdbdbccccdbdbccccddccccbdddccccbdbbccccdbdbccccdd"
    "ccbcdccccccbcdcccccdcbcccccbcdcccbbcdcbccdbcdcdccbbcdcbcbccbcdcd"
    "ddbbccccbddbccccbddbccccdbbdccccccccdbbbccccdbbbccccbdddccccbbbd"
    "cdccccdcbccccccddccccccbbccccccdddbbccccbbddccccbbddccccbddbcccc"
    "cbcbbccbdcdccbdcbcbccbdcdcdccdbcbdccccbbddccccbdbbccccdbbbccccdb"
    "bddbccccbddbccccdbbdccccddbbccccdcdccbbcbcbccddcdcdccddccbcbdccb"
    "ccddbbccccbddbccccbddbccccdbbdccccdbbdccccdbbdccccdbbdccccddbbcc"
    "cdbcdcbcdccbcdcddccdcbcddccbcdcdccccbdddccccdbbbccccdbbbccccbbbd"
    "bccdcdcbbccbcbcbbccdcdcbcbdcdcdcddddccccddddccccddddccccbdbdcccc"
    "cdcdbccdcdcdbccdcdcddccbbcbccddcccccdbddccccdbddccccdbddccccddbd"
    "ccddbbccccddbbccccbbddccccdbbdcccdcbbccbcbcddccdcbcdbccbbcdccdbc"
    "bbccccbddbccccbbdbccccbbbdccccddccccbbdbccccdbddccccdbddccccbdbb"
    "bcdccbbccbcddccbcbcdbccdcdcbdccbccccdbddccccbbdbccccddbdccccddbd"
    "ccddddccccbbbbccccddddccccdbdbcccbcbdccdbcbccbdcbcbccdbcbcbccdbc"
    "bdbdccccbbbbccccddddccccbbbbccccddccccdbbbccccbdddccccdbdbccccbb"
    "ccddddccccbbbbccccbbbbccccbdbdccdcbccbdcdcbccbdcbcdccbdccbcddccd"
    "ccccdddbccccbdddccccdbbbccccbddddccdcbcbbccdcbcdbccbcdcdcddcbcdc"
    "cbcdbccdbcdccddcdcbccddcdcbccddcccccdbddccccbdbbccccdbddccccbbdb"
    "ccbbbbccccbdbdccccdbdbccccdbdbccdccbcbcbcdbcbcdccddcdcdccbdcdcbc"
    "ccdbdbccccbbbbccccbbbbccccbbbbccbccbcbcbbccdcdcbdccdcdcdcddcdcbc"
    "bbbbccccddddccccbbbbccccbdbdccccdbccccbbbdccccddbdccccddddccccdb"
    "ddccccbddbccccdddbccccdddbccccddcddcbcbcdccdcbcdbccdcbcbbccbcdcb"
    "ccccdbbbccccbbbdccccbbbdccccbbbdbddbccccddbbccccbbddccccbbddcccc"
    "dbccccdddbccccdddbccccddddccccbddccdcdcbcddcdcdccbdcdcbccddcdcdc"
)
# V: term-major, 16 coefficients per term, 2 letters each (real, imag)
_V_CODE = (
    "bcccccccbcccccccdccccccccbcccccccccdcccdcccdcccdcccdcccdccdcccdc"
    "ccddccccccbbccccccddccccccdbcccccbcccdcccccbcbcccccdcdccdcccbccc"
    "bcccdcdcdcccbcbcdcccbcbccdcccbcbccdcccdcccdcccdcccdcccdccccdcccd"
    "ccbbccccccddccccccddccccccdbccccbcccccdcdcccccbcbcccccdccdcccccb"
    "dcccbcbcdcccbcbcccdccccccccbcccccccdcdcdcccdcdcdcccbcbcbccdcdcdc"
    "cccdcccdcccbcccbcccbcccbccbcccbccbcccccdcbcccccdcccdcdccccbcbccc"
    "bcccdcdcbcccdcdcdcccbcbccdcccbcbcdcccbcccbcccdcccdcccbccbcccdccc"
    "ccbcccccbcccccccdccccccccccdcccccdcccccbcdcccccbcbcccccddcccccbc"
    "ccdcdcccdcccbcccdcccbccccccbcbcccbcccdcccbcccdcccbcccdccdcccbccc"
    "cccbcccbcccbcccbcbcccdccdcccbccccbcccdcccdcccbcccdcccbccdcccbccc"
    "cccbcccbcccbcccbcccdcccdccdcccdcccbcbcccccdcdcccbcccccdccdcccccb"
    "cbcccdcdcbcccdcdcbcccdcddcccbcbcbcccdcdcbcccdcdcbcccdcdccdcccbcb"
    "cccdcccccccbcccccbcccdcddcccbcbccccdcdcdcccdcdcdcccbcbcbccbcbcbc"
    "ccdcdcccccbcbcccccbcbccccccbcbcccccdcdcdcccdcdcdcbccccccbccccccc"
    "ccdcccccccdcccccccdccccccccbcccccccdcdcccccbcbcccccdcdccccbcbccc"
    "bcccccdcbcccccdcbcccccdccdcccccbdcccbcccbcccdcccccbcccbccccdcccd"
    "cccdcccccccbcccccccbccccccdcccccccbcccbcdcccccbcbcccccdccccbcccb"
    "cdcccccccbcccccccccdcdcdccbcbcbccccbcbcccccdcdcccccbcbccccbcbccc"
    "ccbcbcbcccbcbcbcccbcbcbccccbcbcbcccdcdcdcbcccdcdcbcccdcdccbcbcbc"
    "cdcccccccbcccccccbccccccbccccccccbcccccdcccdcccdcccdcccdbcccccdc"
    "cccdcdcccccdcdcccccbcbccccdcdcccdcccccbcdcccccbcbcccccdccdcccccb"
    "cdcccccccbcccccccdccccccdcccccccdcccbcbcccbcbcbcccdcdcdccbcccdcd"
    "cbcccccccdcccccccbccccccdccccccccccbcbcbcccdcdcdcccbcbcbccdcdcdc"
    "bcccdcccdcccbcccdcccbccccdcccbccdcccccccccdcccccccdccccccdcccccc"
)
# W: term-major, 16 coefficients per term, 2 letters each (real, imag)
_W_CODE = (
    "cdbccbcbcbdccdcdcccccccccdbccbcbcbbccdcbcccccccccccccccccbbccdcb"
    "ccccccccdcbccdbcbcdccbdcccccccccccccccccbbdbbbbbdcbcdccdcdcdcddc"
    "cccccccccccccccccccccccccbbccbcdbcbccddcdcdccbbcbcbccddccccccccc"
    "ccccccccdcdccddcccccccccbcbccbbcccccccccccccccccccccccccdcbccdbc"
    "dccbcbcdbccdcdcbcbbcdcbcdccbcbcdcdcbdccdcccccccccccccccccdcbdccd"
    "ccccccccccccccccccccccccbcbccbbcbddbddbddbbdbbdbcdcbcdbcbcdcdccd"
    "ccccccccbcdccdbcdcbccbdccccccccccccccccccdbccdcdcbdccbcbcccccccc"
    "dccbcdcbcdbcbcbccbdcdcdcdccbcdcbcbcdbccbcdcbdccdcbcdbccbcccccccc"
    "bbbdbbddccccccccbcbcbccdcbcdcbdccdcddccbcbcbbccdcccccccccdcddccb"
    "bbbbbddddddddbbbbcbcbccdcbcbcddccccccccccccccccccdcdbccdcccccccc"
    "ccccccccdccdbcbcbccbdcdccccccccccccccccccccccccccdcbcbdcbcdcbccb"
    "ccccccccbcbccddcccccccccdcdccbbcccccccccccccccccbccddcbccccccccc"
    "cbbcbcdccddcdcbccbbcbcdcdccbcdcbccccccccccccccccbccbdcdccccccccc"
    "cddccdcbcccccccccddccdcbcccccccccdbcdcdccbdcbcbcdccdcdcdcdbcdcdc"
    "dccbbcdcbccddcbcccccccccdccbbcdccccccccccbdccbcbcccccccccdbccdcd"
    "cddccbcdcccccccccddccbcdccccccccccccccccccccccccbcbcdccbcbcbcbbc"
    "cbbccbcdcddccdcbcbbccbcdccccccccccccccccbbdbdddddcbcbccbcdcdcbbc"
    "dccdcbcbbccbcdcddccdcbcbcdbcbcbccccccccccccccccccdcbbccbcccccccc"
    "dcdccbbcccccccccdcdccbbccccccccccbbcbcdcbccbcdcdcbbcbcdcdccdcbcb"
    "bcbccbbcccccccccbcbccbbcccccccccdbbbbddbcccccccccbcbcddcdcbcbccb"
    "cbcdbccbcdcbdccdcccccccccbcdbccbcccccccccdbccbcbcccccccccbdccdcd"
    "bcdccbdcccccccccccccccccbcdccbdcbccdcdcbcbdcbcbccdbcdcdcbccdcdcb"
    "bccbbcbcdccddcdcbccbbcbccccccccccccccccccccccccccccccccccbdccbcb"
    "cbbccbcdcccccccccccccccccbbccbcddccbcdcbcbdcdcdcdccbcdcbcdbcbcbc"
)


def coefficients():
    """U, V, W as (48, 16) complex arrays (see the comment above _U_CODE)."""
    value = {c: v for c, v in zip("abcde", (-2, -1, 0, 1, 2))}
    out = []
    for code in (_U_CODE, _V_CODE, _W_CODE):
        text = "".join(code)
        re_ = np.array([value[c] for c in text[0::2]], float)
        im_ = np.array([value[c] for c in text[1::2]], float)
        out.append(((re_ + 1j * im_) / 2).reshape(48, 16))
    return out


def check_decomposition(u, v, w):
    """Rebuild the 4x4 matrix multiplication tensor from the 48 terms, exactly."""
    tensor = np.einsum("ra,rb,rc->abc", u, v, w)
    target = np.zeros((16, 16, 16))
    for i in range(4):
        for j in range(4):
            for k in range(4):
                target[4 * i + j, 4 * j + k, 4 * k + i] = 1
    error = np.abs(tensor - target).max()
    assert error < 1e-12, error
    a = np.arange(16).reshape(4, 4) + 1j * np.arange(16).reshape(4, 4).T
    b = np.arange(16).reshape(4, 4) ** 2 - 3j
    m = (u @ a.ravel()) * (v @ b.ravel())
    assert np.allclose((w.T @ m).reshape(4, 4).T, a @ b)
    logger.info("Checked: 48 products give the 4x4 matrix product exactly")


def rotation(yaw, pitch, roll=0.0):
    """Camera-space rotation: roll about z, then yaw about y, then pitch about x."""
    cr, sr = np.cos(roll), np.sin(roll)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return rx @ ry @ rz


def cube_frame(s):
    return rotation(0.3 + 0.42 * s, -0.42)


def strassen_frame(s):
    return rotation(0.32 * np.sin(0.8 * (s - 2.5)), 0.22, 0.2 * s)


def sphere_frame(s):
    return rotation(0.45 * s, -0.3)


def ease(x):
    return smoothstep(np.clip(x, 0.0, 1.0))


class Scene:
    """Everything about the 64 orbs that does not depend on time, and their motion."""

    def __init__(self, rng):
        n = np.arange(64)
        i, k, j = n // 16, (n // 4) % 4, n % 4  # orb = the product a_ik * b_kj
        block = (i // 2) * 4 + (k // 2) * 2 + j // 2  # 2x2x2 blocks of 2x2x2
        local = (i % 2) * 4 + (k % 2) * 2 + j % 2
        self.vanish = (block == 7) | (local == 7)  # Strassen: 7 of 8, twice
        self.doomed = (block == 6) & (local == 6)  # AlphaEvolve: one more
        self.survivors = np.flatnonzero(~self.vanish & ~self.doomed)  # term order
        self.cube = (np.stack([j, i, k], 1) - 1.5) * CUBE_STEP
        a1 = -np.pi / 2 + 2 * np.pi * block / 7
        a2 = a1 + 2 * np.pi * local / 7
        self.hept = np.stack(
            [
                HEPT_R1 * np.cos(a1) + HEPT_R2 * np.cos(a2),
                HEPT_R1 * np.sin(a1) + HEPT_R2 * np.sin(a2),
                np.zeros(64),
            ],
            1,
        )
        self.lag1 = rng.random(64)
        self.lag2 = rng.random(64)
        self.phase = rng.random(64) * 2 * np.pi
        self.hue = (i + j + 0.5 * k) / 7.5
        # Strassen's 15 vanish one after another, in a random order.
        order = rng.permutation(np.flatnonzero(self.vanish))
        self.vanish_at = np.full(64, np.inf)
        steps = np.linspace(VANISH[0], VANISH[1], len(order))
        self.vanish_at[order] = steps + rng.uniform(-0.03, 0.03, len(order))
        # The sphere: a Fibonacci sphere; product r sits where the spotlight, wandering
        # over the side facing the camera, reaches it at its moment in the sweep.
        q = np.arange(48)
        y = 1 - 2 * (q + 0.5) / 48
        rr = np.sqrt(1 - y**2)
        phi = q * np.pi * (3 - np.sqrt(5))
        points = np.stack([rr * np.cos(phi), y, rr * np.sin(phi)], 1) * SPHERE_R
        self.term_time = SWEEP[0] + (np.arange(48) + 0.5) * (SWEEP[1] - SWEEP[0]) / 48
        self.sphere = np.zeros((64, 3))
        free = np.ones(48, bool)
        previous = None
        for r in range(48):
            cam = points @ sphere_frame(self.term_time[r]).T
            score = -cam[:, 2] / SPHERE_R
            if previous is not None:
                score -= 0.9 * np.linalg.norm(cam - cam[previous], axis=1) / SPHERE_R
            score[~free] = -np.inf
            previous = int(np.argmax(score))
            free[previous] = False
            self.sphere[self.survivors[r]] = points[previous]
        self.term_of = np.full(64, -1)
        self.term_of[self.survivors] = np.arange(48)

    def weights(self, s):
        """Progress cube -> 7x7 (a) and 7x7 -> sphere (b), per orb."""
        start, stagger, length = TO_STRASSEN
        a = ease((s - start - stagger * self.lag1) / length)
        a[self.vanish] = 0.0
        start, stagger, length = TO_SPHERE
        b = ease((s - start - stagger * self.lag2) / length)
        b[~np.isin(np.arange(64), self.survivors)] = 0.0
        return a, b

    def positions(self, s):
        """Camera-space positions (64, 3) and base radii (64,) at time s."""
        a, b = self.weights(s)
        p = self.cube @ cube_frame(s).T
        p = p * (1 - a[:, None]) + (self.hept @ strassen_frame(s).T) * a[:, None]
        p = p * (1 - b[:, None]) + (self.sphere @ sphere_frame(s).T) * b[:, None]
        radius = CUBE_R * (1 - a) + HEPT_ORB * a
        radius = radius * (1 - b) + SPHERE_ORB * b
        return p, radius

    def screen(self, s):
        p, radius = self.positions(s)
        scale = FOCAL / (FOCAL + p[:, 2])
        return CX + p[:, 0] * scale, CY + p[:, 1] * scale, p[:, 2], radius * scale

    def count(self, s):
        """Multiplications left: 64, down to 49 (Strassen), then 48."""
        return 64 - int(np.sum(self.vanish_at + 0.05 <= s)) - (1 if s >= HEAT[1] else 0)


# --- Drawing -------------------------------------------------------------------------
_L = np.array([-0.45, -0.6, 0.66])
_H = _L / np.linalg.norm(_L) + np.array([0, 0, 1.0])
_H /= np.linalg.norm(_H)


def draw_orb(image, x, y, r, tint, intensity):
    """A dark glass sphere: Fresnel rim light, a caustic, a sharp specular."""
    if r < 0.6:
        return
    x0, x1 = max(int(x - r - 2), 0), min(int(x + r + 3), WIDTH)
    y0, y1 = max(int(y - r - 2), 0), min(int(y + r + 3), HEIGHT)
    if x0 >= x1 or y0 >= y1:
        return
    dx = ((np.arange(x0, x1, dtype=np.float32) + 0.5 - x) / r)[None, :]
    dy = ((np.arange(y0, y1, dtype=np.float32) + 0.5 - y) / r)[:, None]
    d2 = dx * dx + dy * dy
    cover = np.clip((1 - np.sqrt(d2)) * r + 0.5, 0, 1)
    nz = np.sqrt(np.clip(1 - d2, 0, 1))
    fresnel = (1 - nz) ** 2.5
    rim = fresnel * np.clip(0.45 + 0.55 * (0.6 * dx + 0.7 * dy), 0.15, 1.3)
    ndh = np.clip(dx * _H[0] + dy * _H[1] + nz * _H[2], 0, 1)
    spec = ndh**70
    caustic = np.exp(-((dx - 0.3) ** 2 + (dy - 0.36) ** 2) / 0.1)
    body = intensity * (1.35 * rim + 0.5 * caustic * (1 - fresnel) + 0.07)
    white = (1.9 * spec + 0.1 * ndh**6) * min(intensity, 1.8)
    emission = body[..., None] * tint + white[..., None]
    alpha = cover * (0.55 + 0.4 * fresnel)
    region = image[y0:y1, x0:x1]
    region *= (1 - 0.88 * alpha)[..., None]
    region += cover[..., None] * emission


def draw_ring(image, x, y, radius, width, colour, intensity):
    """A soft expanding shock ring (a gaussian annulus)."""
    if intensity <= 1e-3:
        return
    reach = radius + 3 * width
    x0, x1 = max(int(x - reach), 0), min(int(x + reach + 1), WIDTH)
    y0, y1 = max(int(y - reach), 0), min(int(y + reach + 1), HEIGHT)
    if x0 >= x1 or y0 >= y1:
        return
    dx = np.arange(x0, x1, dtype=np.float32)[None, :] + 0.5 - x
    dy = np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5 - y
    d = np.abs(np.sqrt(dx * dx + dy * dy) - radius)
    image[y0:y1, x0:x1] += (intensity * np.exp(-((d / width) ** 2)))[..., None] * colour


def coefficient_rgb(z):
    """Colour of a coefficient by its phase (+1 cyan, +i violet, -1 amber, -i green)."""
    angle = np.angle(z)
    weights = np.clip(np.cos(angle - np.arange(4) * np.pi / 2), 0, None) ** 2
    rgb = weights @ PHASE_RGB / weights.sum()
    return rgb * abs(z) / 0.6


def tile_maps():
    """Alpha, body shading and rim of one rounded glass tile."""
    yy, xx = np.mgrid[0:TILE, 0:TILE].astype(np.float32) + 0.5
    c = TILE / 2
    q = np.maximum(np.abs(np.stack([xx - c, yy - c])) - (c - 11), 0)
    dist = np.sqrt((q**2).sum(0)) - 11  # signed distance to the rounded square
    alpha = np.clip(0.5 - dist, 0, 1)
    rim = np.exp(-(((dist + 2.0) / 2.2) ** 2)) * alpha
    body = (0.35 + 0.65 * (1 - yy / TILE)) * alpha
    spec = np.exp(-(((xx - 15) / 9) ** 2 + ((yy - 12) / 6) ** 2)) * alpha
    return alpha, body, rim, spec


def draw_grid(image, x0, y0, colours, maps, empty_level):
    """A 4x4 grid of glass tiles; colours (16, 3) in row-major order, 0 = empty."""
    alpha, body, rim, spec = maps
    for cell in range(16):
        row, col = divmod(cell, 4)
        x = x0 + col * (TILE + GAP)
        y = y0 + row * (TILE + GAP)
        rgb = colours[cell]
        lum = float(rgb.max())
        region = image[y : y + TILE, x : x + TILE]
        region *= (1 - 0.7 * alpha)[..., None]
        region += (empty_level * rim)[..., None] * np.array([0.35, 0.45, 0.7])
        if lum > 1e-3:
            region += (0.55 * body + 1.2 * rim)[..., None] * rgb
            region += (0.6 * min(lum, 1.5) * spec)[..., None]


class Text:
    """A LaTeX line with its soft dark halo, built once."""

    def __init__(self, tex, size):
        self.mask = latex_mask(tex, size)
        pad = 34
        halo = cv2.GaussianBlur(np.pad(self.mask, pad), (0, 0), 13)
        self.halo = np.clip(halo * 2.6, 0, 1)
        self.pad = pad
        self.width = self.mask.shape[1]
        assert self.width < WIDTH - 60, f"{tex} is {self.width} px wide"

    def draw(self, image, x, y, rgb, alpha, anchor="centre"):
        """On a display-space float image (0..1), centred on x (or left at x)."""
        if alpha <= 1e-3:
            return
        blit_mask(image, self.halo, x, y - self.pad, (0, 0, 0), SHADOW * alpha, anchor)
        blit_mask(image, self.mask, x, y, tuple(rgb), alpha, anchor)


def generate(settings: ImageProcessingSettings = None):
    """
    A one-shot on the rank of the 4x4 matrix multiplication tensor, 15 s at 60 fps.

    Maths. C = AB for 4x4 matrices is a bilinear map, the tensor T with
    T[(i,j),(j,k),(k,i)] = 1. A decomposition T = sum_r u_r (x) v_r (x) w_r of rank R is
    an algorithm with R multiplications m_r = <u_r, A> <v_r, B>, C = sum_r m_r w_r. The
    school method is rank 64 (one product a_ij b_jk per (i, j, k): the 4x4x4 cube of
    orbs). Strassen (1969) has rank 7 for 2x2; applied to 2x2 blocks of 2x2 blocks it
    gives 7 x 7 = 49 (shown as the 2x2x2 cube of 2x2x2 blocks losing one block and one
    orb per block, the 49 survivors regrouping as 7 groups of 7). AlphaEvolve (Google
    DeepMind, May 2025; arXiv:2506.13131) found a rank-48 decomposition over C with
    coefficients in {0, +-1/2, +-i/2, (+-1 +-i)/2}, embedded below from their published
    notebook and re-checked exactly at start-up (check_decomposition).

    Picture, as pure functions of the time s in seconds: 64 dark-glass orbs in a
    rotating cube (frame 0 already turns); 1.3-2.5 s the 15 Strassen orbs flare out one
    by one while the counter ticks 64 -> 49 and the rest fly into 7 groups of 7; the
    49th heats up and bursts at 4.2 s (counter 48, "AlphaEvolve"); the 48 survivors form
    a Fibonacci sphere. 5.2-13.2 s a spotlight visits product r = 0..47 in turn
    (assigned greedily up front so it wanders over the side facing the camera) and the
    grids below show its real recipe: u_r over A, v_r over B, w_r into C, tiles
    coloured by the coefficient's phase (+1 cyan, +i violet, -1 amber, -i green), C
    keeping a gold glow of the terms added so far. From 13.3 s all 48 glow and every C
    entry is complete; a 0.4 s fade closes it.

    Rendering: NumPy/cv2 on a thread pool (WORKERS threads); orbs shaded analytically
    (Fresnel rim, caustic, specular) and painted back to front with perspective, a
    three-scale bloom at quarter resolution, a 1 - exp(-x) tone map, then LaTeX text
    (common.video.latex_mask) over soft dark halos. settings.rng (seed 0 for the post)
    only sets the stagger of the moves, the order Strassen's orbs vanish, and the
    shimmer phases. Measured: 900 frames in 68 s, 81 s
    launch to finished MP4 (6 threads, machine shared).
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    u, v, w = coefficients()
    check_decomposition(u, v, w)
    scene = Scene(rng)

    # --- t-independent pictures ------------------------------------------------------
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    nebula = np.exp(-((xx - CX) ** 2 + (yy - CY) ** 2) / (2 * 430.0**2))
    low = np.exp(-((xx - CX) ** 2 / (2 * 520.0**2) + (yy - 1370) ** 2 / (2 * 190.0**2)))
    vignette = 1 - 0.45 * (((xx - CX) / WIDTH) ** 2 + ((yy - CY) / HEIGHT) ** 2)
    background = (
        BG + NEBULA * nebula[..., None] + 0.35 * NEBULA * low[..., None]
    ) * vignette[..., None]
    background = background.astype(np.float32)
    dither = (rng.random((HEIGHT, WIDTH, 1), dtype=np.float32) - 0.5) / 255.0
    del yy, xx, nebula, low, vignette
    maps = tile_maps()

    def grid_colours(coeffs, order):
        """Tile colours (16, 3) in screen order from 16 coefficients in `order`."""
        out = np.zeros((16, 3))
        for screen_cell, index in enumerate(order):
            z = coeffs[index]
            if abs(z) > 1e-9:
                out[screen_cell] = coefficient_rgb(z)
        return out

    order_a = [4 * i + j for i in range(4) for j in range(4)]  # A[i, j] at row i, col j
    order_b = [4 * j + k for j in range(4) for k in range(4)]  # B[j, k]
    order_c = [4 * k + i for i in range(4) for k in range(4)]  # C[i, k] is w[4k + i]
    recipes = [
        (
            grid_colours(u[r], order_a),
            grid_colours(v[r], order_b),
            grid_colours(w[r], order_c),
        )
        for r in range(48)
    ]
    touched = np.cumsum(np.abs(w[:, order_c]) > 0, axis=0)  # terms added into C[i, k]
    touched = touched / touched[-1].max()

    # --- text ------------------------------------------------------------------------
    numbers = {c: Text(rf"${c}$", 200) for c in range(48, 65)}
    for_line = Text(
        r"$\mathrm{multiplications\ for\ two}\ 4\times4\ \mathrm{matrices}$", 56
    )
    methods = (
        Text(r"$\mathrm{the\ school\ method}$", 64),
        Text(r"$\mathrm{Strassen{,}\ 1969}$", 64),
        Text(r"$\mathrm{AlphaEvolve\ (an\ AI){,}\ 2025}$", 64),
    )
    head = Text(r"$48\ \mathrm{multiplications{,}\ not}\ 49$", 70)
    sub = Text(r"$\mathrm{found\ by\ DeepMind\text{'}s\ AlphaEvolve}$", 58)
    open_q = Text(r"$\mathrm{Can\ it\ be\ done\ with\ 47?\ Nobody\ knows.}$", 56)
    products = [
        Text(rf"$\mathrm{{product}}\ {r + 1}\ \mathrm{{of}}\ 48$", 60)
        for r in range(48)
    ]
    exact = Text(r"$\mathrm{all\ 48\ added:}\ C = A\times B\ \mathrm{exactly}$", 58)
    labels = [Text(rf"${name}$", 64) for name in "ABC"]
    times = Text(r"$\times$", 64)
    arrow = Text(r"$\rightarrow$", 64)
    gold = 255 * np.array([1.0, 0.83, 0.5])
    ink = 255 * TEXT_RGB

    def render(frame):
        s = frame / (FRAME_COUNT - 1) * DURATION
        image = background.copy()
        x, y, z, radius = scene.screen(s)
        heat = float(ease((s - HEAT[0]) / (HEAT[1] - HEAT[0])))
        burst = float(np.exp(-(((s - HEAT[1]) / 0.25) ** 2)))
        final = float(ease((s - FINAL) / 0.6))

        # --- the orbs, back to front --------------------------------------------------
        for n in np.argsort(-z):
            size, intensity = 1.0, 0.9 + 0.12 * np.sin(
                2 * np.pi * 0.6 * s + scene.phase[n]
            )
            tint = ICE[0] + (ICE[2] - ICE[0]) * scene.hue[n]
            if scene.vanish[n]:
                flare = np.exp(-(((s - scene.vanish_at[n]) / 0.13) ** 2))
                size = 1 - ease((s - scene.vanish_at[n] + 0.02) / 0.28)
                intensity *= 1 + 3 * flare
                tint = tint + (WHITE - tint) * 0.6 * flare
            elif scene.doomed[n]:
                pulse = 1 + 0.18 * heat * np.sin(2 * np.pi * 6 * s)
                size = (1 + 0.3 * heat) * pulse * (1 - ease((s - HEAT[1]) / 0.1))
                intensity *= 1 + 3.5 * heat
                tint = tint + (GOLD - tint) * heat
            else:
                r = scene.term_of[n]
                spot = np.exp(-(((s - scene.term_time[r]) / 0.09) ** 2))
                done = ease((s - scene.term_time[r]) / 0.25)
                tint = tint + (GOLD - tint) * min(0.8 * done + 0.5 * final, 1.0)
                tint = tint + (WHITE - tint) * 0.45 * spot
                intensity *= 1 + 2.4 * spot + 0.3 * done + 0.5 * final + 0.8 * burst
                size = 1 + 0.4 * spot
                wave = 0.5 + 0.5 * np.sin(2 * np.pi * 0.9 * s - y[n] / 110)
                intensity *= 1 + 0.45 * final * wave  # a slow tide of light at the end
            if size <= 0.01:
                continue
            depth = np.clip((FOCAL / (FOCAL + z[n]) - 0.8) / 0.4, 0, 1)
            draw_orb(
                image,
                x[n],
                y[n],
                radius[n] * size,
                tint,
                intensity * (0.65 + 0.35 * depth),
            )

        # --- shock rings: Strassen's vanishing orbs, then the burst ----------------------
        for n in np.flatnonzero(scene.vanish):
            age = (s - scene.vanish_at[n]) / 0.6
            if 0 <= age < 1:
                draw_ring(
                    image,
                    x[n],
                    y[n],
                    20 + 120 * ease(age),
                    5.0,
                    ICE[0],
                    0.5 * (1 - age) ** 2,
                )
        age = (s - HEAT[1]) / 1.0
        if 0 <= age < 1:
            n = int(np.flatnonzero(scene.doomed)[0])
            for delay, colour, gain in ((0.0, GOLD, 1.3), (0.12, ICE[1], 0.7)):
                a = (age - delay) / (1 - delay)
                if 0 <= a < 1:
                    draw_ring(
                        image,
                        x[n],
                        y[n],
                        25 + 560 * ease(a**0.7),
                        10 + 25 * a,
                        colour,
                        gain * (1 - a) ** 2,
                    )

        # --- the recipe grids --------------------------------------------------------
        show = float(ease((s - 5.15) / 0.4))
        if show > 0:
            k = int(np.clip((s - SWEEP[0]) * 48 / (SWEEP[1] - SWEEP[0]), 0, 47))
            start = SWEEP[0] + k * (SWEEP[1] - SWEEP[0]) / 48
            pop = 1 + 0.7 * np.exp(-max(s - start, 0) / 0.08) if s >= SWEEP[0] else 1.0
            a_rgb, b_rgb, c_rgb = (g * pop for g in recipes[k])
            done = touched[k] if s >= SWEEP[0] else 0 * touched[0]
            c_rgb = c_rgb + 0.45 * done[:, None] * GOLD
            full_ab = np.tile(np.array([0.85, 0.85, 0.95]), (16, 1))
            a_rgb = a_rgb * (1 - final) + full_ab * 0.55 * final
            b_rgb = b_rgb * (1 - final) + full_ab * 0.55 * final
            c_rgb = c_rgb * (1 - final) + GOLD * 1.3 * final
            for x0, rgb in zip(GRID_X, (a_rgb, b_rgb, c_rgb)):
                draw_grid(image, x0, GRID_Y, rgb * show, maps, 0.6 * show)

        # --- bloom, tone map ----------------------------------------------------------
        small = cv2.resize(
            image, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA
        )
        glow = (
            0.5 * cv2.GaussianBlur(small, (0, 0), 2.0)
            + 0.4 * cv2.GaussianBlur(small, (0, 0), 7.0)
            + 0.35 * cv2.GaussianBlur(small, (0, 0), 22.0)
        )
        image += 0.6 * cv2.resize(glow, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        image = 1.0 - np.exp(-EXPOSURE * image)
        image *= 255.0

        # --- text ----------------------------------------------------------------------
        first = 1 - float(ease((s - 4.85) / 0.3))
        if first > 0:
            count = scene.count(s)
            numbers[count].draw(
                image, WIDTH // 2, COUNT_Y, gold if count == 48 else ink, first
            )
            for_line.draw(image, WIDTH // 2, COUNT_Y + 158, ink, first)
            fades = (
                1 - ease((s - 1.75) / 0.3),
                ease((s - 2.0) / 0.3) * (1 - ease((s - HEAT[1]) / 0.15)),
                ease((s - HEAT[1]) / 0.2),
            )
            for text, fade, colour in zip(methods, fades, (ink, ink, gold)):
                text.draw(image, WIDTH // 2, COUNT_Y + 248, colour, first * float(fade))
        if show > 0:
            head.draw(image, WIDTH // 2, TOP_Y, gold, show)
            swap = float(ease((s - FINAL - 0.3) / 0.4))
            sub.draw(image, WIDTH // 2, TOP_Y + 100, ink, show * (1 - swap))
            open_q.draw(image, WIDTH // 2, TOP_Y + 100, ink, swap)
            out = 1 - float(ease((s - FINAL) / 0.25))
            products[k].draw(image, WIDTH // 2, PRODUCT_Y, ink, show * out)
            enter = float(ease((s - FINAL - 0.25) / 0.4))
            exact.draw(image, WIDTH // 2, PRODUCT_Y, gold, enter)
            for x0, label in zip(GRID_X, labels):
                label.draw(image, x0 + GRID_W // 2, GRID_Y + GRID_W + 16, ink, show)
            mid = GRID_Y + GRID_W // 2 - times.mask.shape[0] // 2
            times.draw(image, (GRID_X[0] + GRID_W + GRID_X[1]) // 2, mid, ink, show)
            arrow.draw(image, (GRID_X[1] + GRID_W + GRID_X[2]) // 2, mid, ink, show)

        fade = 1 - float(ease((s - (DURATION - FADE_OUT)) / FADE_OUT))
        image = image * fade + 255.0 * dither
        return image

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        rgb=True,
        workers=WORKERS,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    track = soundtrack(scene, u, w, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(scene, u, w, rng):
    """
    Ambient: a soft choir ("u") holds a chord per chapter (D add9 for the school method,
    B minor for Strassen, G major 9 when the record falls, D at the end) over a low
    pad. Glass bells mark the events, computed from the same closed forms as the
    picture: a high soft bell for each of Strassen's 15 vanishing orbs (falling through
    D lydian, panned by the orb's screen x), a riser into the burst and a low bell pair
    on it, then in the sweep a bell for each product whose A-recipe uses all 16 entries
    (16 of the 48), pitched by how many C entries it feeds (more = lower), panned by
    its orb. A rolled D chord lands with the final image. One-shot: circular=False,
    master(loop=False). settings.audio_rng only humanises touch and seeds the reverb.
    """
    track = audio.silence(DURATION)
    scale = Scale(ROOT, "lydian")

    def bell(midi, when, velocity, position):
        velocity = float(np.clip(velocity + rng.normal(0, 0.02), 0.05, 0.9))
        note = audio.bell(float(audio.midi_to_hz(midi)), round(velocity, 2), 4.0)
        audio.add(track, audio.pan(note, position), max(when, 0.0), circular=False)

    def pan_at(n, when):
        x, _, _, _ = scene.screen(when)
        return float(np.clip((x[n] - CX) / (WIDTH / 2), -1, 1) * 0.7)

    for c, (start, notes) in enumerate(CHORDS):
        end = CHORDS[c + 1][0] if c + 1 < len(CHORDS) else DURATION
        for m, midi in enumerate(notes):
            hz = float(audio.midi_to_hz(midi))
            voice = audio.choir(
                hz,
                end - start + 0.4,
                0.2,
                attack=0.5 if c == 0 else 0.8,
                release=1.6,
                vowel="u",
            )
            audio.add(track, voice, max(start - 0.15, 0.0), circular=False)
        bass = float(audio.midi_to_hz(notes[0] - 12 if notes[0] >= 50 else notes[0]))
        audio.add(
            track,
            audio.pad(
                bass, end - start + 0.3, 0.28, attack=0.6, release=1.5, brightness=0.2
            ),
            max(start - 0.1, 0.0),
            circular=False,
        )

    vanishers = np.flatnonzero(scene.vanish)
    for rank, n in enumerate(vanishers[np.argsort(scene.vanish_at[vanishers])]):
        when = float(scene.vanish_at[n])
        bell(scale.note(14 - rank % 8), when, 0.16, pan_at(n, when))
    riser = audio.riser(HEAT[1] - HEAT[0], rng, 300.0, 1600.0, 0.08)
    audio.add(track, audio.pan(riser, 0.0), HEAT[0], circular=False)
    bell(62, HEAT[1], 0.5, 0.0)
    bell(74, HEAT[1] + 0.02, 0.32, 0.1)

    pitch = {4: 11, 8: 9, 12: 8, 16: 7}  # C entries fed -> scale degree
    for r in range(48):
        if np.count_nonzero(np.abs(u[r]) > 0) == 16:
            n = scene.survivors[r]
            when = float(scene.term_time[r])
            fed = int(np.count_nonzero(np.abs(w[r]) > 0))
            bell(scale.note(pitch[fed]), when, 0.26, pan_at(n, when))
    for m, midi in enumerate((62, 66, 69, 74)):
        bell(midi, FINAL + 0.07 * m, 0.3, -0.2 + 0.13 * m)

    track = audio.lowpass(track, 6500.0, circular=False)
    track = audio.reverb(track, rng, rt60=4.5, wet=0.4, tone=4500.0, circular=False)
    logger.info("Soundtrack: choir bed in D lydian with glass bells")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
