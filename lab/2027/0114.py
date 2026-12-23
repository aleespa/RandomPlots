"""
You Can't Stack Oranges Better Than This

Stack balls straight on top of each other and they fill 52% of the space. Let every
layer roll into the dimples of the one below, the way grocers stack oranges, and the
same balls fill 74.05%: exactly π/√18. Every orange now touches 12 others instead of 6.

In 1611 Johannes Kepler guessed that no way of packing equal spheres beats the grocer's
stack. Gauss proved it in 1831 for regular, lattice-like stacks, but the general claim,
the Kepler conjecture, stayed open for almost 400 years. Thomas Hales proved it in 1998
with a huge computer-assisted proof, and in 2014 his Flyspeck project finished having a
computer check every step of it.

Listen: a kalimba note each time a layer clicks into its dimples, twelve rising notes
for the twelve oranges touching one, over a string section that brightens as the stack
gets denser.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#keplerconjecture #spherepacking #mathart #generativeart #randomplots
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
HOOK = "Is this the best way to stack oranges?"
HOOK_Y = 236
HOOK_COLOUR = "#fff1dc"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 5.36  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)
WORKERS = 10  # CPU threads (the GPU is left to other renders)

# --- The stack ----------------------------------------------------------------------
NX = NY = 5  # spheres per row in each square layer
NZ = 8  # layers
R = 1.0  # sphere radius
ROLL_FIRST = -0.25  # s: the top layer starts rolling (already moving at frame 0)
ROLL_STAGGER = 0.33  # s between layers, top to bottom
ROLL_TIME = 1.3  # s for one layer to roll into the dimples
# pair k (layers k, k+1) lands when layer k finishes: the bottom pair lands last
LAND = ROLL_FIRST + (NZ - 1 - np.arange(NZ)) * ROLL_STAGGER + ROLL_TIME
PAYOFF = float(LAND[0])  # ~3.36 s: the whole stack is in the grocer's packing

# --- Camera -------------------------------------------------------------------------
FOCAL = 3200.0  # px
DIST = 62.0  # camera distance at rest
AZ0, AZ_SPAN = np.radians(28.0), np.radians(84.0)  # orbit: start, total turn
EL0 = np.radians(15.0)  # elevation at rest
PUSH = (4.7, 1.2, 8.9, 1.4)  # s: push in (start, ramp) and pull out (start, ramp)
PUSH_DIST = 0.5  # camera distance factor at the closest
PUSH_EL = np.radians(13.0)  # extra elevation while pushed in
DIM = 0.94  # how much the other oranges fade while one and its 12 neighbours show
CENTRE = (3, 2, 2)  # layer, i, j of the orange whose neighbours are counted
SPARK_START, SPARK_STEP = 5.45, 0.2  # s: the 12 contacts light one by one
CX, CY = WIDTH / 2, 820.0  # screen point of the camera target

# --- Look ---------------------------------------------------------------------------
BG_TOP = np.array([0.020, 0.012, 0.010])  # BGR linear, near-black, a little warm
BG_BOTTOM = np.array([0.006, 0.004, 0.004])
GLASS = np.array([0.08, 0.36, 1.0])  # BGR: amber glass
GLASS_SPREAD = 0.10  # random hue variation between oranges
RIM_WARM = np.array([0.42, 0.78, 1.0])  # BGR
RIM_COOL = np.array([1.0, 0.62, 0.30])  # BGR: cool sky rim on the shadow side
SPARK = np.array([0.62, 0.88, 1.0])  # BGR, warm white
HALO_GLOW = np.array([0.020, 0.045, 0.090])  # warm haze behind the stack
FOG = 22.0  # depth (world units) over which far oranges dim by 1/e
EXPOSURE = 1.0
TEXT = np.array([0.86, 0.95, 1.0])  # BGR, warm white, after tone mapping
GOLD = np.array([0.45, 0.82, 1.0])  # BGR for the final number
SPRITE = 512  # px, largest sprite; smaller mip levels are made from it
FADE_OUT = 0.4  # s to black at the very end

# --- Text layout (px) -------------------------------------------------------------
NUMBER_Y = 1318  # the packing counter
NUMBER_H = 92
LABEL_Y = 1430  # its label / formula
STORY_Y = 236  # story lines, after the hook has gone
STORY = (  # (start, end, lines)
    (4.1, 9.15, (r"$\mathrm{every\ orange\ now\ touches\ 12\ others}$",)),
    (
        9.45,
        DURATION,
        (
            r"$\mathrm{Kepler\ guessed\ it\ in\ 1611}$",
            r"$\mathrm{Hales\ proved\ it\ in\ 1998{,}\ by\ computer}$",
            r"$\mathrm{a\ computer\ checked\ every\ step\ in\ 2014}$",
        ),
    ),
)
STORY_STAGGER = 0.9  # s between the timeline lines

# --- Sound --------------------------------------------------------------------------
KEY = 62  # D: kalimba in D major pentatonic over strings in D major
CHORDS = (  # (start s, end s, MIDI notes): the string bed
    (0.0, PAYOFF, (43, 50, 55, 59, 62)),  # G (IV), waiting
    (PAYOFF, 9.3, (38, 45, 50, 54, 57)),  # D, the stack has landed
    (9.3, 12.9, (35, 42, 47, 50, 54)),  # Bm, the history
    (12.9, DURATION, (38, 45, 50, 54, 57, 62)),  # D, home
)


def roll_progress(s):
    """(NZ,) progress 0..1 of each layer rolling into the dimples at time s."""
    t0 = ROLL_FIRST + (NZ - 1 - np.arange(NZ)) * ROLL_STAGGER
    return smoothstep((s - t0) / ROLL_TIME)


def stack(s):
    """
    (NZ, NX, NY, 3) sphere centres at time s, and the (NZ - 1,) layer gaps. Even layers
    slide by -p/2 (1, 1), odd by +p/2 (1, 1), so neighbouring layers are offset by
    u = (p_k + p_k+1)/2 along (1, 1); each ball stays on the ball it started on, so the
    gap is sqrt(4 - 2 u^2) (R = 1): 2 (simple cubic) at u = 0, sqrt 2 (fcc) at u = 1.
    """
    p = roll_progress(s)
    sign = np.where(np.arange(NZ) % 2, 1.0, -1.0)
    shift = 0.5 * p * sign
    u = 0.5 * (p[:-1] + p[1:])
    gaps = np.sqrt(4.0 - 2.0 * u**2) * R
    z = R + np.concatenate([[0.0], np.cumsum(gaps)])
    i = np.arange(NX) * 2 * R - (NX - 1) * R
    j = np.arange(NY) * 2 * R - (NY - 1) * R
    pos = np.zeros((NZ, NX, NY, 3))
    pos[..., 0] = i[None, :, None] + shift[:, None, None]
    pos[..., 1] = j[None, None, :] + shift[:, None, None]
    pos[..., 2] = z[:, None, None]
    return pos, gaps


def density(gaps):
    """Packing fraction of the layers: one ball (4/3 pi) per 2 x 2 x mean gap."""
    return np.pi / (3.0 * float(np.mean(gaps)))


def contact_pairs():
    """Candidate touching pairs (flat indices a, b): neighbours in a layer and the 3x3
    block of balls in the next layer up."""
    index = np.arange(NZ * NX * NY).reshape(NZ, NX, NY)
    a, b, inter = [], [], []
    for k in range(NZ):
        for i in range(NX):
            for j in range(NY):
                if i + 1 < NX:
                    a.append(index[k, i, j]), b.append(index[k, i + 1, j])
                    inter.append(False)
                if j + 1 < NY:
                    a.append(index[k, i, j]), b.append(index[k, i, j + 1])
                    inter.append(False)
                if k + 1 < NZ:
                    for di in (-1, 0, 1):
                        for dj in (-1, 0, 1):
                            if 0 <= i + di < NX and 0 <= j + dj < NY:
                                a.append(index[k, i, j])
                                b.append(index[k + 1, i + di, j + dj])
                                inter.append(True)
    return np.array(a), np.array(b), np.array(inter)


def glass_sprite(tint):
    """
    A glass ball as a premultiplied BGRA float32 sprite of SPRITE px, lit from the upper
    left in camera space: a thin tinted body, Fresnel rim (warm on the lit side, cool on
    the shadow side), a caustic where the light focuses on the far side, and a sharp
    specular with a soft sheen. Channel 3 is the opacity used for compositing.
    """
    n = SPRITE
    half = n / 2 - 1.5
    c = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    u, v = (xx - c) / half, (yy - c) / half  # v points down
    d = np.sqrt(u * u + v * v)
    cover = np.clip((1 - d) * half + 0.5, 0, 1)
    dc = np.minimum(d, 1)
    nz = np.sqrt(1 - dc * dc)
    nx, ny = u, -v  # y up
    light = np.array([-0.55, 0.65, 0.52])
    light /= np.linalg.norm(light)
    fres = (1 - nz) ** 2.2
    side = (nx * light[0] + ny * light[1]) / (np.hypot(light[0], light[1]) * dc + 1e-6)
    side = np.clip(side, -1, 1)
    opacity = cover * (0.36 + 0.6 * (1 - nz) ** 2.5)
    body = 0.10 + 0.45 * (1 - nz) + 0.25 * np.clip(nx * light[0] + ny * light[1], 0, 1)
    caustic = np.exp(-((u - 0.30) ** 2 + (v - 0.38) ** 2) / 0.09)
    caustic *= 1.5 * (0.4 + 0.6 * dc)
    half_vec = light + np.array([0, 0, 1.0])
    half_vec /= np.linalg.norm(half_vec)
    ndoth = np.clip(nx * half_vec[0] + ny * half_vec[1] + nz * half_vec[2], 0, 1)
    spec = 7.0 * ndoth**260 + 0.22 * ndoth**18
    rim_w = 1.5 * fres * np.clip(0.5 + 0.5 * side, 0, 1) ** 1.5
    rim_c = 0.9 * fres * np.clip(0.5 - 0.5 * side, 0, 1) ** 1.5
    colour = (
        opacity[..., None] * body[..., None] * tint[None, None, :]
        + caustic[..., None] * (0.55 * tint + 0.45 * RIM_WARM)[None, None, :]
        + rim_w[..., None] * (0.5 * RIM_WARM + 0.5 * tint)[None, None, :]
        + rim_c[..., None] * RIM_COOL[None, None, :]
        + spec[..., None]
    ) * cover[..., None]
    sprite = np.concatenate([colour, opacity[..., None]], axis=2).astype(np.float32)
    levels = [sprite]
    while levels[-1].shape[0] > 24:
        size = levels[-1].shape[0] // 2
        levels.append(
            cv2.resize(levels[-1], (size, size), interpolation=cv2.INTER_AREA)
        )
    return levels


def glyph_masks(size):
    """Masks of 0..9, '.' and '%' in Computer Modern on one baseline; digits in
    equal-width cells."""
    row = latex_mask(r"$0\;1\;2\;3\;4\;5\;6\;7\;8\;9\;.\;\%$", size)
    ink = row.max(0) > 0.02
    edges = np.flatnonzero(np.diff(ink.astype(int)))
    starts, ends = edges[0::2] + 1, edges[1::2] + 1
    assert len(starts) == 12, len(starts)
    cell = int(0.52 * size) + 4
    glyphs = {}
    for ch, a, b in zip("0123456789.%", starts, ends):
        glyph = row[:, a:b]
        width = cell if ch.isdigit() else glyph.shape[1] + int(0.12 * size)
        box = np.zeros((row.shape[0], width), np.float32)
        x = (width - glyph.shape[1]) // 2
        box[:, x : x + glyph.shape[1]] = glyph
        glyphs[ch] = box
    return glyphs


def halo_of(mask, sigma=9.0, pad=26):
    """A soft dark halo for a text mask, padded by `pad` px on every side."""
    halo = cv2.GaussianBlur(np.pad(mask, pad), (0, 0), sigma)
    return np.clip(halo * 2.4, 0, 1)


def generate(settings: ImageProcessingSettings = None):
    """
    The Kepler conjecture, shown as one stack of glass oranges going from the simple
    cubic packing (density pi/6 = 52.36%) to the face-centred cubic "grocer's" packing
    (pi/sqrt(18) = 74.05%), as a one-shot.

    Geometry (`stack`): NX x NY x NZ balls of radius 1 in square layers of spacing 2.
    Layer k rolls with progress p_k = smoothstep((s - t0_k)/ROLL_TIME), top layer first
    (t0 staggered by ROLL_STAGGER). Even layers shift by -p/2 (1, 1), odd by +p/2 (1, 1),
    so adjacent layers are offset by u = (p_k + p_k+1)/2 along the diagonal, and every
    ball keeps touching the ball it started on: gap = sqrt(4 - 2u^2), from 2 (simple
    cubic) to sqrt(2) (fcc: square (001) layers, each in the hollows of the last). The
    counter is the exact density of that layering, pi / (3 mean(gap)): 52.36% -> 74.05%.
    Contacts (`contact_pairs`): pairs at distance 2 glow, with a gap falloff, so in-layer
    contacts and the one rolling contact glow throughout and the three new contacts per
    ball (12 neighbours in all, 6 before) light up and flash as each pair of layers lands.

    Camera: perspective (FOCAL px), orbiting AZ_SPAN with an ease-out (moving from frame
    0), aimed at the stack's centre; from PUSH[0] it dollies in to the CENTRE ball while
    the others dim, its 12 contacts light one by one (SPARK_START + SPARK_STEP k, ordered
    from below), then pulls back for the history lines.

    Render (CPU, no torch): each ball is a premultiplied BGRA glass sprite (`glass_sprite`,
    mip-mapped, one of 8 amber tints drawn from settings.rng) warped to its projected
    centre and radius with cv2.warpAffine and composited back to front (painter's order,
    glass absorbs what is behind it), dimmed by depth fog. Contact sparks are splatted at
    half resolution and blurred into a core and a glow; a two-scale bloom on the whole
    frame, tone map 1 - exp(-x), then LaTeX text (glyph masks for the counter) over soft
    dark halos. render_frames on WORKERS threads.

    Sound: `soundtrack`, strings in D major (G until the stack lands, then D, Bm, D) whose
    brightness follows the density, and a kalimba in D major pentatonic: a note for each
    pair of layers landing (higher layers higher), the root and fifth when the last lands,
    12 rising notes on the 12 contacts, one per history line and a closing roll.
    The posted video is `--seed 0` (frames and soundtrack) with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    # --- Balls and contacts, built once ------------------------------------------------
    n_ball = NZ * NX * NY
    tints = []
    for _ in range(8):
        jitter = 1 + GLASS_SPREAD * rng.normal(size=3) * np.array([0.6, 1.0, 0.3])
        tints.append(np.clip(GLASS * jitter, 0, 1.2))
    sprites = [glass_sprite(t) for t in tints]
    ball_tint = rng.integers(0, len(sprites), n_ball)
    pa, pb, inter = contact_pairs()
    final, _ = stack(DURATION)
    final = final.reshape(-1, 3)
    final_dist = np.linalg.norm(final[pa] - final[pb], axis=1)
    touching = final_dist < 2 * R + 1e-6
    pa, pb, inter = pa[touching], pb[touching], inter[touching]
    # the layer pair of each inter-layer contact, and whether it is new (not the
    # ball-on-ball contact kept throughout the roll)
    layer_of = np.arange(n_ball) // (NX * NY)
    pair_layer = np.minimum(layer_of[pa], layer_of[pb])
    start, _ = stack(-10.0)
    start = start.reshape(-1, 3)
    new = inter & (np.linalg.norm(start[pa] - start[pb], axis=1) > 2 * R + 1e-6)
    centre = np.ravel_multi_index(CENTRE, (NZ, NX, NY))
    mine = (pa == centre) | (pb == centre)
    neighbours = np.where(pa[mine] == centre, pb[mine], pa[mine])
    assert mine.sum() == 12, mine.sum()
    order = np.argsort(0.5 * (final[pa[mine], 2] + final[pb[mine], 2]), kind="stable")
    spark_time = np.full(len(pa), np.inf)
    spark_time[np.flatnonzero(mine)[order]] = SPARK_START + SPARK_STEP * np.arange(12)
    is_neighbour = np.zeros(n_ball, bool)
    is_neighbour[neighbours] = True
    logger.info(
        f"{n_ball} balls, {len(pa)} contacts in the final stack, "
        f"density {100 * np.pi / 6:.2f}% -> {100 * np.pi / np.sqrt(18):.2f}%, "
        f"stack lands at {PAYOFF:.2f} s"
    )

    def camera(s):
        """Eye position, the camera basis (right, up, forward), and the push 0..1."""
        push = float(
            smoothstep((s - PUSH[0]) / PUSH[1])
            * (1 - smoothstep((s - PUSH[2]) / PUSH[3]))
        )
        pos, _ = stack(s)
        flat = pos.reshape(-1, 3)
        middle = np.array([0.0, 0.0, 0.5 * (flat[:, 2].max() + R)])
        target = middle + push * (flat[centre] - middle)
        az = AZ0 + AZ_SPAN * (1 - (1 - s / DURATION) ** 1.7)
        el = EL0 + PUSH_EL * push
        dist = DIST * (1 - (1 - PUSH_DIST) * push)
        eye = target + dist * np.array(
            [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
        )
        fwd = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        return eye, right, up, fwd, push, pos

    def project(points, eye, right, up, fwd):
        d = points - eye
        zc = d @ fwd
        sx = CX + FOCAL * (d @ right) / zc
        sy = CY - FOCAL * (d @ up) / zc
        return sx, sy, zc

    # --- Background, built once ------------------------------------------------------
    rows = np.linspace(0, 1, HEIGHT)[:, None, None]
    background = (BG_TOP * (1 - rows) + BG_BOTTOM * rows) * np.ones((1, WIDTH, 1))
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    haze = np.exp(-(((xx - CX) / 520) ** 2) - ((yy - CY) / 640) ** 2)
    background = (background + haze[..., None] * HALO_GLOW).astype(np.float32)
    del yy, xx, haze

    # --- Text, built once --------------------------------------------------------------
    glyphs = glyph_masks(150)

    def number_mask(value):
        text = f"{value:.2f}%"
        mask = np.hstack([glyphs[ch] for ch in text])
        scale = NUMBER_H / mask.shape[0]
        size = (int(mask.shape[1] * scale), NUMBER_H)
        return cv2.resize(mask, size, interpolation=cv2.INTER_AREA)

    def with_halo(mask):
        return mask, halo_of(mask)

    label_before = with_halo(latex_mask(r"$\mathrm{of\ the\ space\ filled}$", 50))
    label_after = with_halo(
        latex_mask(r"$=\ \pi\,/\sqrt{18}{,}\ \mathrm{the\ densest\ possible}$", 54)
    )
    story = [[with_halo(latex_mask(line, 54)) for line in lines] for *_, lines in STORY]

    def put(image, mask_halo, y, alpha, colour=TEXT, pad=26):
        """Halo, then text, top-centre at y, onto a float BGR image in 0..1."""
        if alpha <= 0.003:
            return
        mask, halo = mask_halo
        blit_mask(
            image, halo, int(CX), y - pad, (0.0, 0.0, 0.0), 0.72 * alpha, "centre"
        )
        blit_mask(image, mask, int(CX), y, colour, alpha, "centre")

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)
        eye, right, up, fwd, push, pos = camera(s)
        flat = pos.reshape(-1, 3)
        sx, sy, zc = project(flat, eye, right, up, fwd)
        radius = FOCAL * R / np.sqrt(np.maximum(zc * zc - R * R, 1e-6))
        depth0 = zc.min()
        fog = np.exp(-(zc - depth0) / FOG)
        light = np.where(
            np.arange(n_ball) == centre,
            1 + 2.0 * push,
            np.where(is_neighbour, 1 + 0.25 * push, 1 - DIM * push),
        )
        image = background.copy()
        for b in np.argsort(-zc):
            rad = radius[b]
            levels = sprites[ball_tint[b]]
            level = levels[0]
            for candidate in levels:
                if candidate.shape[0] / 2 >= rad * 1.05:
                    level = candidate
            size = level.shape[0]
            k = rad / (size / 2 - 1.5 * size / SPRITE)
            x0 = int(np.floor(sx[b] - rad - 3))
            y0 = int(np.floor(sy[b] - rad - 3))
            w = h = int(np.ceil(2 * rad + 6))
            c = (size - 1) / 2
            m = np.array(
                [[k, 0, sx[b] - x0 - k * c], [0, k, sy[b] - y0 - k * c]], np.float32
            )
            spr = cv2.warpAffine(
                level,
                m,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            ax0, ay0 = max(x0, 0), max(y0, 0)
            ax1, ay1 = min(x0 + w, WIDTH), min(y0 + h, HEIGHT)
            if ax0 >= ax1 or ay0 >= ay1:
                continue
            spr = spr[ay0 - y0 : ay1 - y0, ax0 - x0 : ax1 - x0]
            region = image[ay0:ay1, ax0:ax1]
            opacity = min(1.0, light[b]) * (0.55 + 0.45 * fog[b])
            region *= 1 - opacity * spr[..., 3:]
            region += (light[b] * fog[b]) * spr[..., :3]

        # --- contact sparks -----------------------------------------------------------
        gap = np.linalg.norm(flat[pa] - flat[pb], axis=1) - 2 * R
        glow = np.where(inter, 0.5, 0.22) * np.exp(-np.maximum(gap, 0) / 0.05)
        since = s - LAND[pair_layer]
        flash = np.where(
            new & (since >= 0), 3.0 * np.exp(-np.maximum(since, 0) / 0.4), 0
        )
        glow = glow + flash
        glow *= np.where(mine, 1.0, 1 - 0.75 * push)
        lit = s - spark_time
        glow += np.where(
            lit >= 0, push * (3.0 + 6.0 * np.exp(-np.maximum(lit, 0) / 0.45)), 0
        )
        mid = 0.5 * (flat[pa] + flat[pb])
        mx, my, mz = project(mid, eye, right, up, fwd)
        glow *= np.exp(-(mz - depth0) / (1.6 * FOG))
        small = np.zeros((HEIGHT // 2, WIDTH // 2), np.float32)
        px, py = mx / 2, my / 2
        keep = (px >= 0) & (px < WIDTH // 2 - 1) & (py >= 0) & (py < HEIGHT // 2 - 1)
        px, py, g = px[keep], py[keep], glow[keep]
        ix, iy = px.astype(int), py.astype(int)
        fx, fy = px - ix, py - iy
        for dx, dy, wgt in (
            (0, 0, (1 - fx) * (1 - fy)),
            (1, 0, fx * (1 - fy)),
            (0, 1, (1 - fx) * fy),
            (1, 1, fx * fy),
        ):
            np.add.at(small, (iy + dy, ix + dx), g * wgt)
        sparks = 9.0 * cv2.GaussianBlur(small, (0, 0), 0.9) + 1.6 * cv2.GaussianBlur(
            small, (0, 0), 5.0
        )
        sparks = cv2.resize(sparks, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        image += sparks[..., None] * SPARK

        # --- bloom, tone map --------------------------------------------------------
        low = cv2.resize(image, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA)
        bloom = 0.22 * cv2.GaussianBlur(low, (0, 0), 3.0) + 0.20 * cv2.GaussianBlur(
            low, (0, 0), 14.0
        )
        image += cv2.resize(bloom, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        image = 1.0 - np.exp(-EXPOSURE * image)

        # --- text ---------------------------------------------------------------------
        value = 100 * density(np.diff(pos[:, 0, 0, 2]))
        landed = float(smoothstep((s - PAYOFF) / 0.5))
        number = number_mask(value)
        colour = TEXT * (1 - landed) + GOLD * landed
        put(image, (number, halo_of(number, 11.0, 30)), NUMBER_Y, 1.0, colour, 30)
        before = 1 - float(smoothstep((s - (PAYOFF - 0.45)) / 0.35))
        after = float(smoothstep((s - (PAYOFF + 0.05)) / 0.45))
        put(image, label_before, LABEL_Y, before)
        put(image, label_after, LABEL_Y - 6, after)
        for (start_s, end_s, _), lines in zip(STORY, story):
            fade_out = 1 - float(smoothstep((s - (end_s - 0.35)) / 0.35))
            if end_s >= DURATION:
                fade_out = 1.0
            y = STORY_Y
            for n, line in enumerate(lines):
                t_in = start_s + STORY_STAGGER * n
                alpha = float(smoothstep((s - t_in) / 0.45)) * fade_out
                put(image, line, y, alpha)
                y += 80
        fade = 1 - float(smoothstep((s - (DURATION - FADE_OUT)) / FADE_OUT))
        return 255.0 * image * fade

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        workers=WORKERS,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    # sound events from the same closed forms
    eye, right, up, fwd, _, pos = camera(SPARK_START + 1.0)
    mids = 0.5 * (final[pa[mine]] + final[pb[mine]])[order]
    mx, _, _ = project(mids, eye, right, up, fwd)
    spark_pan = np.clip((mx - CX) / (0.5 * WIDTH), -0.8, 0.8)
    track = soundtrack(spark_pan, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(spark_pan, rng):
    """
    Strings and kalimba in D major, a one-shot. The string section holds G (IV) while
    the layers roll, with brightness rising with the packing density, resolves to D the
    moment the last pair of layers lands (PAYOFF), moves to Bm under the history lines
    and comes home to D. The kalimba (D major pentatonic) strikes once per pair of layers
    landing (LAND, top pair first and highest), adds the root and fifth on the payoff,
    plays 12 rising notes as the 12 contacts of the centre orange light (panned by their
    screen position), one note per history line, and a rolled D chord to close.
    settings.audio_rng only humanises timing and touch and seeds the reverb.
    One-shot: circular=False everywhere, master(loop=False).
    """
    track = audio.silence(DURATION)
    scale = Scale(KEY, "major_pentatonic")

    def strike(midi, when, velocity, position=0.0, length=3.0):
        when += float(rng.normal(0, 0.006))
        velocity = float(np.clip(velocity + rng.normal(0, 0.02), 0.05, 0.9))
        note = audio.kalimba(float(audio.midi_to_hz(midi)), round(velocity, 2), length)
        audio.add(track, audio.pan(note, position), max(when, 0.0), circular=False)

    # the string bed, brightening with the density
    for start, end, notes in CHORDS:
        mid = 0.5 * (start + min(end, PAYOFF + 1.0))
        _, gaps = stack(mid)
        bright = float(np.clip((density(gaps) - 0.5) / 0.26, 0.1, 1.0))
        hold = end - start + (0.0 if end >= DURATION else 0.6)
        for n, midi in enumerate(notes):
            sound = audio.strings(
                float(audio.midi_to_hz(midi)),
                round(max(hold, 0.5), 2),
                0.16 if n else 0.2,
                attack=1.0 if start else 0.25,
                release=1.8,
                brightness=round(0.15 + 0.5 * bright, 2),
            )
            audio.add(track, sound, max(start - 0.2, 0.0), circular=False)

    # layers landing, top pair first: degrees 8 .. 2 above D4
    for k in range(NZ - 2, -1, -1):
        strike(scale.note(k + 2), float(LAND[k]), 0.42, 0.25 * ((k % 3) - 1))
    strike(KEY - 12, PAYOFF, 0.5, 0.0, 4.0)
    strike(KEY - 5, PAYOFF + 0.02, 0.42, 0.0, 4.0)
    # the 12 contacts: rising, degrees 0 .. 11 above D3
    for n in range(12):
        midi = scale.note(n, -1)
        strike(midi, SPARK_START + SPARK_STEP * n, 0.34 + 0.01 * n, float(spark_pan[n]))
    # one note per history line
    for n, midi in enumerate((scale.note(4), scale.note(3), scale.note(5))):
        strike(midi, STORY[1][0] + STORY_STAGGER * n, 0.36, 0.3 * (n - 1))
    for n, midi in enumerate((50, 57, 62, 66, 69)):
        strike(midi, 13.0 + 0.09 * n, 0.36, 0.15 * (n - 2), 4.0)

    track = audio.highpass(track, 45.0, circular=False)
    track = audio.delay(track, 0.375, feedback=0.28, wet=0.14, circular=False)
    track = audio.reverb(track, rng, rt60=3.6, wet=0.36, tone=4200.0, circular=False)
    logger.info("Soundtrack: kalimba over strings in D major")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
