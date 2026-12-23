"""
Two of These 23 People Probably Share a Birthday

The birthday paradox: in a room of 23 people, the chance that two share a birthday is
50.7%. With 70 people it is 99.9%.

It feels wrong because you compare yourself with only 22 others. But any two people can
match: 23 people make 253 pairs. The lines in the circle are those pairs, and they grow
with the square of the people. All n birthdays differ with chance
365·364·…·(366−n) / 365ⁿ; one minus that is the number at the top. Below, 100 random
rooms turn gold when two birthdays match: 51 by 23 people, all 100 by 70.

Listen: a pad and choir hold the room, a glass bell rings for each birthday.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#birthdayparadox #probability #mathart #generativeart #randomplots
"""

import gc
from math import comb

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
HOOK = "How many people until two share a birthday?"
HOOK_Y = 250
HOOK_COLOUR = "#f2f6ff"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 5.36  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The maths ----------------------------------------------------------------------
DAYS = 365  # no leap day, every day equally likely
PEOPLE = 70  # people per room at the end
ROOMS = 100  # the grid of random rooms
HERO_MATCH = (20, 23)  # the big room is the first one whose first match falls here

# --- Timing (s) ---------------------------------------------------------------------
# Person k (0-based) lands at ARRIVALS[k]: two are already in at frame 0, the third
# is flying in, the 23rd lands at STAGE_A_END (the payoff), then a pause, then the
# room fills to 70 by STAGE_B[1] and the picture rests.
PRESENT = (-1.0, -0.6)
STAGE_A = (0.2, 4.4)
STAGE_A_POWER = 1.35  # > 1: arrivals slow down as 23 approaches
STAGE_B = (6.3, 11.8)
FLY = 0.45  # s a bead takes to fly in
GROW = 0.35  # s a new pair's line takes to reach the other person
FLASH = 0.35  # s for a new line's flash to decay
TEXT_IN = 3.0  # the readout and formula fade in as the hook fades out
SPIN = -2.0  # degrees per second the big circle turns
FADE_OUT = 0.4  # s to black at the very end
# "You" (person 0) and your pairs light up while everyone's pairs dim: n - 1 of C(n, 2).
YOU_WINDOWS = ((4.75, 6.15), (12.3, 99.0))  # the second one lasts to the end
YOU_EASE = 0.35  # s to light up / dim back

# --- Layout (px) --------------------------------------------------------------------
CX, CY, R = 540.0, 818.0, 290.0  # the big room: a calendar circle, Jan 1 at the top
BEAD = 11.0  # bead radius
STACK = 23.0  # a second person on the same day sits this much further out
MONTH_R = R + 56.0  # month initials
READOUT_Y = 248
FORMULA_Y = 328
COUNTER_Y = 1208
GRID_Y0, GRID_DX, GRID_DY, GRID_COLS = 1292.0, 50.0, 44.0, 20
ROOM_R = 16.0
GRID_LABEL_Y = 1504

# --- Look: glass and light (linear RGB emission, tone-mapped 1 - exp(-x)) ------------
BG = np.array([0.006, 0.008, 0.02])
HAZE = np.array([0.02, 0.035, 0.09])  # faint blue light behind the circle
GLASS = np.array([0.55, 0.75, 1.25])  # the circle's tube and the rooms' rims
BEAD_BLUE = np.array([0.45, 0.75, 1.6])
GOLD = np.array([1.7, 1.05, 0.32])
CHORD_LONG = np.array([0.30, 0.38, 1.25])  # pairs far apart in the year: violet-blue
CHORD_SHORT = np.array([0.35, 1.05, 1.25])  # close birthdays: cyan
CHORD_GAIN = 0.36
YOU_CHORD = np.array([1.5, 1.2, 0.75])  # your pairs: warm white
YOU_GAIN = 0.55
DOT = np.array([0.55, 0.8, 1.4])  # a birthday in a small room
LIGHT = np.deg2rad(-130.0)  # direction the specular light comes from (screen angle)
WHITE_TEXT = np.array([235.0, 241.0, 255.0])  # RGB 0..255
GOLD_TEXT = np.array([255.0, 205.0, 110.0])
DIM_TEXT = np.array([150.0, 170.0, 215.0])
WORKERS = 6

# --- Sound --------------------------------------------------------------------------
ROOT = 62  # D: bells in D lydian over a D pad
BED = (  # (start s, end s, chord as MIDI notes): the pad and choir under everything
    (0.0, 4.4, (50, 57, 64, 69)),
    (4.4, 6.3, (55, 62, 66, 71)),
    (6.3, 9.0, (47, 54, 62, 66)),
    (9.0, 11.8, (52, 59, 64, 68)),
    (11.8, 15.0, (50, 57, 64, 66, 69)),
)


def arrivals():
    """Landing time of each person, s (shared by every room)."""
    a = np.linspace(0, 1, 23 - len(PRESENT)) ** STAGE_A_POWER
    stage_a = STAGE_A[0] + (STAGE_A[1] - STAGE_A[0]) * a
    u = np.linspace(0, 1, PEOPLE - 23 + 1)[1:]
    # slow at both ends, fast in the middle: x(u) = u - 0.6 sin(2 pi u) / (2 pi)
    x = u - 0.6 * np.sin(2 * np.pi * u) / (2 * np.pi)
    stage_b = STAGE_B[0] + (STAGE_B[1] - STAGE_B[0]) * x
    return np.concatenate([PRESENT, stage_a, stage_b])


def p_shared(n: int) -> float:
    """Chance that some two of n people share a birthday, exactly."""
    q = 1.0
    for k in range(n):
        q *= (DAYS - k) / DAYS
    return 1.0 - q


def first_match(days) -> int:
    """How many people a room holds when its first shared birthday appears."""
    seen = set()
    for i, d in enumerate(days):
        if d in seen:
            return i + 1
        seen.add(int(d))
    return 10**9


def text(words: str) -> str:
    return r"$\mathrm{" + words.replace(" ", r"\ ") + "}$"


def halo_of(mask):
    pad = 18
    halo = cv2.GaussianBlur(np.pad(mask, pad), (0, 0), 8)
    return np.clip(halo * 2.4, 0, 1), pad


def generate(settings: ImageProcessingSettings = None):
    """
    The birthday paradox as a one-shot, rendered at --seed 0 (the caption's counts,
    51 rooms by 23 people and all 100 by 70, are those of seed 0).

    Maths: 100 rooms of 70 people get uniform birthdays in 0..364 from settings.rng
    (one (100, 70) draw). Every room receives its k-th person at the same instant
    ARRIVALS[k]; a room turns gold when its first repeated day lands. The big circle is
    the first room whose first match comes at 20..23 people (room 3 at seed 0). The
    readout is the exact P(n) = 1 - prod_{k<n} (365 - k)/365 for the people landed, so
    it reads 50.7% at 23 and 99.9% at 70; the counter shows n and C(n, 2) pairs.

    Time: person k flies in radially over FLY s and lands at ARRIVALS[k] (3 people at
    0.2 s, 23 at 4.4 s, a pause on the payoff, 70 by 11.8 s, a rest, a fade). Every
    pair (i, j) is a chord that grows from the newer bead to the older over GROW s with a
    short flash; a repeated day stacks the bead STACK px outward and fires a gold flare
    and ripple. The circle turns SPIN deg/s from frame 0. Each frame is a pure function
    of t, so frames render on a thread pool.

    Look: linear-light emission on near-black: a glass tube for the calendar with a rim
    and a specular arc lit from the top left, glass beads (tinted body, bright rim,
    specular dot, soft outer glow), chords splatted bilinearly (1 sample per px, colour
    from violet for far-apart days to cyan for close ones), a two-scale bloom and a
    1 - exp(-x) tone map. Text is LaTeX (latex_mask) over a soft dark halo.

    Sound: a pad and an "u" choir hold five chords (BED); a bell in D lydian for each of
    the first 23 arrivals (pitch from the day of the year, pan from x); a low bell
    dyad on every match in the big room; from 6.3 s one bell per 0.25 s slot in which
    grid rooms turn gold, climbing with the number of gold rooms; the home chord rings
    out from 11.8 s. Computed from the same arrays as the frames.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    # ---- the maths, once ------------------------------------------------------------
    days = rng.integers(0, DAYS, size=(ROOMS, PEOPLE))
    matches = np.array([first_match(r) for r in days])
    hero_room = int(
        np.flatnonzero((matches >= HERO_MATCH[0]) & (matches <= HERO_MATCH[1]))[0]
    )
    hero = days[hero_room]
    landing = arrivals()
    logger.info(
        f"Hero room {hero_room}, first match at {matches[hero_room]}; "
        f"rooms matched by 23: {(matches <= 23).sum()}, by 70: {(matches <= 70).sum()}"
    )
    # stack level of each hero bead and the matches it makes
    stack = np.zeros(PEOPLE, int)
    partner_of = {}
    for j in range(PEOPLE):
        earlier = np.flatnonzero(hero[:j] == hero[j])
        stack[j] = len(earlier)
        if len(earlier):
            partner_of[j] = earlier
    gold_from = np.full(PEOPLE, np.inf)  # when each hero bead turns gold
    for j, earlier in partner_of.items():
        gold_from[j] = min(gold_from[j], landing[j])
        gold_from[earlier] = np.minimum(gold_from[earlier], landing[j])
    hero_angle = 2 * np.pi * hero / DAYS - np.pi / 2  # Jan 1 at the top, clockwise
    hero_radius = R + STACK * stack

    pairs_i, pairs_j = np.triu_indices(PEOPLE, 1)  # i < j: j is the newer one
    keep = hero[pairs_i] != hero[pairs_j]
    pairs_i, pairs_j = pairs_i[keep], pairs_j[keep]
    gap = np.abs(hero[pairs_i] - hero[pairs_j])
    gap = np.minimum(gap, DAYS - gap) / (DAYS / 2)  # 0 (close) .. 1 (opposite)
    short_share = np.exp(-gap / 0.18)  # how cyan a pair's line is
    pair_born = landing[pairs_j]

    def landed(t):
        return int(np.searchsorted(landing, t, side="right"))

    # ---- static layers -------------------------------------------------------------
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    dx, dy = xx - CX, yy - CY
    rr = np.hypot(dx, dy)
    phi = np.arctan2(dy, dx)
    lit = np.maximum(np.cos(phi - LIGHT), 0) ** 6
    static = np.empty((HEIGHT, WIDTH, 3), np.float32)
    static[:] = BG
    static += HAZE * np.exp(-(((rr - R) / 260.0) ** 2))[..., None]
    tube = 9.0  # half width of the glass tube
    rim = np.exp(-(((rr - R - tube) / 1.3) ** 2)) + np.exp(
        -(((rr - R + tube) / 1.3) ** 2)
    )
    fill = np.exp(-(((rr - R) / tube) ** 6))
    spec = np.exp(-(((rr - R - 0.3 * tube) / 2.6) ** 2)) * lit
    static += (
        GLASS * (0.32 * rim + 0.05 * fill)[..., None]
        + (1.6 * spec + 0.25 * rim * lit)[..., None] * np.array([1.0, 1.0, 1.0])
    ).astype(np.float32)
    del dx, dy, rr, phi, lit, rim, fill, spec

    room_xy = np.array(
        [
            (
                CX + (k % GRID_COLS - (GRID_COLS - 1) / 2) * GRID_DX,
                GRID_Y0 + (k // GRID_COLS) * GRID_DY,
            )
            for k in range(ROOMS)
        ]
    )
    # one small glass ring sprite, and its gold glow
    s = int(ROOM_R + 14)
    sy, sx = np.mgrid[-s : s + 1, -s : s + 1].astype(np.float32)
    sr_ = np.hypot(sx, sy)
    sphi = np.arctan2(sy, sx)
    slit = np.maximum(np.cos(sphi - LIGHT), 0) ** 4
    ring_sprite = (
        GLASS * (0.38 * np.exp(-(((sr_ - ROOM_R) / 1.1) ** 2)))[..., None]
        + (0.9 * np.exp(-(((sr_ - ROOM_R) / 1.4) ** 2)) * slit)[..., None]
    ).astype(np.float32)
    gold_sprite = (
        GOLD
        * (
            0.9 * np.exp(-(((sr_ - ROOM_R) / 1.6) ** 2))
            + 0.22 * np.exp(-((sr_ / (ROOM_R * 0.9)) ** 2))
        )[..., None]
    ).astype(np.float32)
    hero_mark = (
        np.ones(3) * (0.5 * np.exp(-(((sr_ - ROOM_R - 7) / 1.0) ** 2)))[..., None]
    ).astype(np.float32)

    def put(canvas, sprite, x, y, gain=1.0):
        h = sprite.shape[0] // 2
        xi, yi = int(round(x)), int(round(y))
        y0, y1, x0, x1 = yi - h, yi + h + 1, xi - h, xi + h + 1
        if y0 < 0 or x0 < 0 or y1 > HEIGHT or x1 > WIDTH:
            return
        canvas[y0:y1, x0:x1] += gain * sprite

    for k, (x, y) in enumerate(room_xy):
        put(static, ring_sprite, x, y)
        if k == hero_room:
            put(static, hero_mark, x, y)

    # ---- text, once ------------------------------------------------------------------
    readouts = {}
    for n in range(PEOPLE + 1):
        value = 100 * p_shared(n)
        readouts[n] = latex_mask(
            r"$P(\mathrm{shared\ birthday}) = " + f"{value:.1f}" + r"\%$", 66
        )
    formula = latex_mask(
        r"$P = 1 - \dfrac{365 \cdot 364 \cdots (366 - n)}{365^{n}}$", 52
    )
    counters = {
        n: latex_mask(
            r"$\mathrm{"
            + f"{n}\\ people"
            + r"}\quad\mathrm{"
            + f"{comb(n, 2):,}".replace(",", "{,}")
            + ("\\ pair" if comb(n, 2) == 1 else "\\ pairs")
            + "}$",
            56,
        )
        for n in range(PEOPLE + 1)
    }
    yours_masks = {
        n: latex_mask(
            text(f"your pairs: {n - 1} of {comb(n, 2):,}".replace(",", "{,}")), 56
        )
        for n in range(2, PEOPLE + 1)
    }
    you_mask = latex_mask(text("you"), 52)
    grid_labels = {
        c: latex_mask(text(f"100 random rooms: {c} have a match"), 52)
        for c in range(ROOMS + 1)
    }
    months = [latex_mask(text(m), 52) for m in "JFMAMJJASOND"]
    month_mid = (
        np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]) + 15
    ) / DAYS
    halos = {}

    def halo(mask):
        key = id(mask)
        if key not in halos:
            halos[key] = halo_of(mask)
        return halos[key]

    for m in [
        *readouts.values(),
        *counters.values(),
        *yours_masks.values(),
        formula,
        you_mask,
    ]:
        halo(m)
    for m in list(grid_labels.values()) + months:
        halo(m)

    def label(image, mask, x, y, colour, alpha=1.0, shadow=0.8):
        if alpha <= 0:
            return
        h, pad = halo(mask)
        blit_mask(image, h, int(x), int(y) - pad, (0, 0, 0), shadow * alpha, "centre")
        blit_mask(image, mask, int(x), int(y), colour, alpha, "centre")

    # ---- drawing helpers -------------------------------------------------------------
    def splat(layer, x, y, w):
        """Bilinear splat of weights w at (x, y) into a flat (H*W,) layer."""
        ok = (x >= 0) & (y >= 0) & (x < WIDTH - 1) & (y < HEIGHT - 1)
        x, y, w = x[ok], y[ok], w[ok]
        x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = x - x0, y - y0
        idx = y0 * WIDTH + x0
        allidx = np.concatenate([idx, idx + 1, idx + WIDTH, idx + WIDTH + 1])
        allw = np.concatenate(
            [w * (1 - fx) * (1 - fy), w * fx * (1 - fy), w * (1 - fx) * fy, w * fx * fy]
        )
        layer += np.bincount(allidx, allw, minlength=HEIGHT * WIDTH)

    def bead(canvas, x, y, colour, alpha, radius=BEAD):
        """A glass sphere: tinted body, rim, specular dot, outer glow; subpixel."""
        h = int(radius * 3)
        xi, yi = int(np.floor(x)), int(np.floor(y))
        y0, y1, x0, x1 = yi - h, yi + h + 2, xi - h, xi + h + 2
        if y0 < 0 or x0 < 0 or y1 > HEIGHT or x1 > WIDTH:
            return
        gy, gx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        ddx, ddy = gx - x, gy - y
        d = np.hypot(ddx, ddy) / radius
        body = np.where(d < 1, 0.22 + 0.25 * d**4, 0)
        rim = np.exp(-(((d - 0.9) / 0.12) ** 2))
        sx_, sy_ = np.cos(LIGHT) * 0.42, np.sin(LIGHT) * 0.42
        spec = np.exp(
            -(((ddx / radius - sx_) ** 2 + (ddy / radius - sy_) ** 2) / 0.035)
        )
        glow = np.exp(-np.maximum(d - 1, 0) / 0.5) * (d >= 1) * 0.35
        em = colour * (body + 1.1 * rim + glow)[..., None] + (2.2 * spec)[..., None]
        canvas[y0:y1, x0:x1] += alpha * em.astype(np.float32)

    tick_mask_angles = (
        2
        * np.pi
        * np.array([0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334])
        / DAYS
        - np.pi / 2
    )

    # ---- the frame -------------------------------------------------------------------
    def render(frame):
        t = DURATION * frame / (FRAME_COUNT - 1)
        theta = np.deg2rad(SPIN * t)
        canvas = static.copy()
        n = landed(t)
        you = max(
            smoothstep((t - a) / YOU_EASE) * (1 - smoothstep((t - b) / YOU_EASE))
            for a, b in YOU_WINDOWS
        )

        # month ticks across the tube, turning with the circle
        ticks = np.zeros((HEIGHT, WIDTH), np.float32)
        for a in tick_mask_angles + theta:
            c, s_ = np.cos(a), np.sin(a)
            p0 = (int((CX + (R - 14) * c) * 4), int((CY + (R - 14) * s_) * 4))
            p1 = (int((CX + (R + 14) * c) * 4), int((CY + (R + 14) * s_) * 4))
            cv2.line(ticks, p0, p1, 0.5, 2, cv2.LINE_AA, shift=2)
        canvas += ticks[..., None] * GLASS

        # the pairs: chords from the newer bead towards the older one
        show = pair_born - FLY <= t
        show &= pair_born <= t
        pi, pj = pairs_i[show], pairs_j[show]
        if len(pi):
            ai, aj = hero_angle[pi] + theta, hero_angle[pj] + theta
            xi_, yi_ = CX + hero_radius[pi] * np.cos(ai), CY + hero_radius[pi] * np.sin(
                ai
            )
            xj_, yj_ = CX + hero_radius[pj] * np.cos(aj), CY + hero_radius[pj] * np.sin(
                aj
            )
            age = t - pair_born[show]
            grow = smoothstep(age / GROW)
            ex, ey = xj_ + grow * (xi_ - xj_), yj_ + grow * (yi_ - yj_)
            length = np.hypot(ex - xj_, ey - yj_)
            count = np.maximum(np.ceil(length).astype(int), 1)
            owner = np.repeat(np.arange(len(pi)), count)
            start = np.repeat(np.cumsum(count) - count, count)
            u = (np.arange(count.sum()) - start + 0.5) / count[owner]
            sx_all = xj_[owner] + u * (ex - xj_)[owner]
            sy_all = yj_[owner] + u * (ey - yj_)[owner]
            dens = 1.0 / (1.0 + len(pi) / 900.0)  # thin the web as it fills
            bright = CHORD_GAIN * dens * (1 + 2.5 * np.exp(-age / FLASH))
            mine = pi == 0  # pairs that include you
            bright = np.where(mine, bright * (1 - you), bright * (1 - 0.6 * you))
            # fade the line in near its tip so it grows smoothly
            w = bright[owner] * np.clip((1 - u) * length[owner] / 30 + 0.2, 0, 1)
            w *= np.clip(u * length[owner] / 12, 0, 1)  # don't pile on the bead
            cyan = short_share[show][owner]
            layer = np.zeros(HEIGHT * WIDTH)
            splat(layer, sx_all, sy_all, w * cyan)
            canvas += layer.reshape(HEIGHT, WIDTH, 1).astype(np.float32) * CHORD_SHORT
            layer[:] = 0
            splat(layer, sx_all, sy_all, w * (1 - cyan))
            canvas += layer.reshape(HEIGHT, WIDTH, 1).astype(np.float32) * CHORD_LONG
            if you > 0:
                yours = mine[owner]
                yw = (
                    YOU_GAIN * you * np.clip(u[yours] * length[owner][yours] / 12, 0, 1)
                )
                layer[:] = 0
                splat(layer, sx_all[yours], sy_all[yours], yw)
                canvas += layer.reshape(HEIGHT, WIDTH, 1).astype(np.float32) * YOU_CHORD

        # the beads of the big room
        for k in range(PEOPLE):
            fly = (t - (landing[k] - FLY)) / FLY
            if fly < 0:
                continue
            e = 1 - (1 - min(fly, 1.0)) ** 3
            radius = hero_radius[k] + 520 * (1 - e)
            a = hero_angle[k] + theta
            x, y = CX + radius * np.cos(a), CY + radius * np.sin(a)
            g = (
                smoothstep((t - gold_from[k]) / 0.25)
                if np.isfinite(gold_from[k])
                else 0
            )
            colour = (1 - g) * BEAD_BLUE + g * GOLD
            if k == 0 and you > 0:
                colour = (1 - you) * colour + you * np.array([1.8, 1.5, 1.0])
            bead(canvas, x, y, colour, float(smoothstep(fly * 2.5)))

        # matches in the big room: gold flare and ripple at the landing
        for j, earlier in partner_of.items():
            age = t - landing[j]
            if age < 0:
                continue
            a = hero_angle[j] + theta
            rm = R + STACK * (stack[j] - 0.5)
            x, y = CX + rm * np.cos(a), CY + rm * np.sin(a)
            if age < 1.2:
                flare = np.exp(-age / 0.3)
                bead(canvas, x, y, GOLD, 1.4 * flare, radius=BEAD * (1.6 + 1.5 * age))
                rip = np.zeros((HEIGHT, WIDTH), np.float32)
                cv2.circle(
                    rip,
                    (int(x * 4), int(y * 4)),
                    int((20 + 150 * age) * 4),
                    float(0.9 * (1 - age / 1.2) ** 2),
                    3,
                    cv2.LINE_AA,
                    shift=2,
                )
                canvas += rip[..., None] * GOLD
            # a lasting gold spark outside the stacked pair
            out = R + STACK * stack[j] + 26
            bead(
                canvas,
                CX + out * np.cos(a),
                CY + out * np.sin(a),
                GOLD,
                0.55 * smoothstep(age / 0.4),
                radius=4.0,
            )

        # the small rooms: a dot per birthday, gold once they match
        if n:
            ang = 2 * np.pi * days[:, :n] / DAYS - np.pi / 2
            px = (room_xy[:, 0:1] + ROOM_R * np.cos(ang)).ravel()
            py = (room_xy[:, 1:2] + ROOM_R * np.sin(ang)).ravel()
            age = (t - landing[:n])[None, :].repeat(ROOMS, 0).ravel()
            w = 0.55 * (1 + 2 * np.exp(-age / 0.3))
            layer = np.zeros(HEIGHT * WIDTH)
            splat(layer, px, py, w)
            canvas += layer.reshape(HEIGHT, WIDTH, 1).astype(np.float32) * DOT
        lit_rooms = 0
        for k in range(ROOMS):
            if matches[k] > PEOPLE:
                continue
            age = t - landing[matches[k] - 1]
            if age < 0:
                continue
            lit_rooms += 1
            put(canvas, gold_sprite, *room_xy[k], 0.8 + 1.6 * np.exp(-age / 0.35))

        # bloom: two scales, then tone map
        small = cv2.resize(
            canvas, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA
        )
        b1 = cv2.GaussianBlur(small, (0, 0), 3.0)
        b2 = cv2.GaussianBlur(
            cv2.resize(
                small, (WIDTH // 16, HEIGHT // 16), interpolation=cv2.INTER_AREA
            ),
            (0, 0),
            2.5,
        )
        canvas += 0.55 * cv2.resize(b1, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        canvas += 0.45 * cv2.resize(b2, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        image = 255.0 * (1.0 - np.exp(-1.15 * canvas))

        # text
        for i, m in enumerate(months):
            a = 2 * np.pi * month_mid[i] - np.pi / 2 + theta
            mx, my = CX + MONTH_R * np.cos(a), CY + MONTH_R * np.sin(a)
            label(image, m, mx, my - m.shape[0] / 2, DIM_TEXT, 0.9, 0.6)
        reveal = smoothstep((t - TEXT_IN) / 0.4)
        p = p_shared(n)
        hot = smoothstep((p - 0.47) / 0.04)
        pulse = np.exp(-max(t - landing[22], 0) / 0.6) if t >= landing[22] else 0
        colour = (1 - hot) * WHITE_TEXT + hot * GOLD_TEXT
        label(image, readouts[n], CX, READOUT_Y, colour, reveal)
        if pulse > 0.01:  # a gold glow under the readout as it crosses one half
            h, pad = halo(readouts[n])
            blit_mask(
                image, h, int(CX), READOUT_Y - pad, GOLD_TEXT, 0.35 * pulse, "centre"
            )
            blit_mask(image, readouts[n], int(CX), READOUT_Y, colour, 1.0, "centre")
        label(image, formula, CX, FORMULA_Y, WHITE_TEXT, 0.9 * reveal)
        payoff = smoothstep((t - landing[22]) / 0.2) * (
            1 - smoothstep((t - STAGE_B[0]) / 0.4)
        )
        ccol = (1 - payoff) * WHITE_TEXT + payoff * GOLD_TEXT
        # one line gives way to the other: no overlap of two half-faded texts
        label(image, counters[n], CX, COUNTER_Y, ccol, 1 - smoothstep(2 * you))
        if you > 0:
            label(
                image, yours_masks[n], CX, COUNTER_Y, GOLD_TEXT, smoothstep(2 * you - 1)
            )
            a = hero_angle[0] + theta
            ux, uy = CX + (R - 58) * np.cos(a), CY + (R - 58) * np.sin(a)
            label(image, you_mask, ux, uy - you_mask.shape[0] / 2, GOLD_TEXT, you)
        label(image, grid_labels[lit_rooms], CX, GRID_LABEL_Y, WHITE_TEXT, 0.95)

        fade = 1 - smoothstep((t - (DURATION - FADE_OUT)) / FADE_OUT)
        return image * fade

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
    track = soundtrack(hero, landing, matches, partner_of, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(hero, landing, matches, partner_of, rng):
    """
    Ambient: a pad and a soft "u" choir hold BED's chords; a glass bell for each of the
    first 23 arrivals (degree from the day of the year, pan from the bead's x); a low
    bell dyad on each match in the big room; after the pause, one bell per 0.25 s slot
    in which grid rooms turn gold, its pitch climbing with the number of gold rooms;
    the home chord rings out at the end. One-shot: nothing wraps.
    """
    scale = Scale(ROOT, "lydian")
    track = audio.silence(DURATION)
    for start, end, chord in BED:
        last = end >= DURATION
        hold = end - start + (0.0 if last else 0.6)
        for i, note in enumerate(chord):
            f = float(audio.midi_to_hz(note))
            v = 0.16 if i == 0 else 0.11
            audio.add(
                track,
                audio.pad(f, hold, v, attack=0.9, release=1.6, brightness=0.35),
                max(start - 0.4, 0.0),
                circular=False,
            )
            if i:
                audio.add(
                    track,
                    audio.choir(f, hold, 0.1, attack=1.2, release=1.8, vowel="u"),
                    max(start - 0.4, 0.0),
                    circular=False,
                )
    angle = 2 * np.pi * hero / DAYS - np.pi / 2
    for k in range(1, 23):
        when = landing[k]
        if when < 0:
            continue
        degree = int(round(hero[k] / DAYS * 9))
        note = audio.bell(scale.hz(degree, octave=1), 0.28 + 0.008 * k)
        audio.add(
            track,
            audio.pan(note, 0.7 * np.cos(angle[k] + np.deg2rad(SPIN * when))),
            when,
            circular=False,
        )
    for j in partner_of:
        when = landing[j]
        for deg in (0, 4):
            audio.add(
                track,
                audio.pan(audio.bell(scale.hz(deg, octave=0), 0.5), 0.0),
                when,
                circular=False,
            )
    lit_times = np.sort(landing[matches[matches <= PEOPLE] - 1])
    slots = np.floor((lit_times - STAGE_B[0]) / 0.25)
    for slot in np.unique(slots[slots >= 0]):
        count = int((lit_times < STAGE_B[0] + (slot + 1) * 0.25).sum())
        degree = int(round(4 + 8 * (count - 51) / 49))
        hits = int((slots == slot).sum())
        note = audio.bell(scale.hz(degree, octave=1), min(0.25 + 0.08 * hits, 0.5))
        pan = float(rng.uniform(-0.5, 0.5))
        audio.add(track, audio.pan(note, pan), STAGE_B[0] + slot * 0.25, circular=False)
    for deg in (0, 2, 4, 7):  # the home chord as the last room turns gold
        audio.add(
            track,
            audio.bell(scale.hz(deg, octave=1 if deg < 7 else 0), 0.42),
            STAGE_B[1] + 0.05,
            circular=False,
        )
    track = audio.delay(track, 0.375, 0.22, circular=False)
    track = audio.reverb(track, rng, 3.2, 0.38, tone=6000.0, circular=False)
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
