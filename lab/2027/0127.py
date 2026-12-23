"""
The Mirror Apollo 11 Left on the Moon

Three mirrors meeting at right angles, like the inside corner of a box, make a
corner cube. Shine a laser into one and the light comes straight back
towards where it came from, however the corner is turned.

Each mirror flips one component of the beam's direction. After all three,
(dx, dy, dz) has become (−dx, −dy, −dz): the beam is reversed, whatever angle
it came in at.

In 1969 Apollo 11 left a panel of 100 glass corner cubes, each 3.8 cm across,
on the Moon. Observatories still fire laser pulses at it. The echo comes back
about 2.5 s later and shows the Moon drifting 3.8 cm farther away every year.

Listen: a glass bell rings as the light bounces inside the cube, over a slow
pad. When you see the whole panel, every note echoes 2.56 s later, the time light
takes to reach the Moon and come back.

Made with Python, NumPy & PyTorch. Sound synthesized in NumPy.
#retroreflector #optics #mathart #generativeart #randomplots
"""

import gc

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
    blit_mask,
    frame_count,
    latex_mask,
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "Apollo 11 left this mirror\non the Moon"
HOOK_Y = 236
HOOK_COLOUR = "#f2fbff"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 1.07  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- Geometry (world units: a cube edge is 1) ---------------------------------------
AXIS = np.ones(3) / np.sqrt(3)  # the corner's symmetry axis
E1 = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)  # the panel plane, perpendicular to AXIS
E2 = np.cross(AXIS, E1)
ENTRY_H = 0.45  # beams aim at h(1, 1, 1) + an offset across the axis
RIM_TOP = 2 / np.sqrt(3)  # height of the cube's outer corners along AXIS: the panel
GRID = 2.0  # spacing of the corner cubes on the panel
CELLS = 10  # 10 x 10 = 100 corner cubes; the close-up cube is cell (4, 4)
SOCKET = 0.95  # radius of each round socket (the cube's rim reaches 0.816)

# --- Beams in the close-up ----------------------------------------------------------
# (launch time s, tilt from the axis deg, azimuth deg, offset e1, offset e2, colour)
BEAMS = (
    (
        2.5,
        11.0,
        200.0,
        0.10,
        -0.06,
        (0.25, 1.0, 0.38),
    ),  # 532 nm green, as on the Moon
    (3.7, 12.0, 320.0, -0.08, 0.09, (1.0, 0.62, 0.16)),
    (4.7, 10.0, 80.0, 0.04, 0.12, (1.0, 0.28, 0.62)),
)
SPEED = 8.0  # units per second
S_START = -7.0  # the beams start this far before the entry point
S_END = 9.0
SWEEP = (5.4, 9.7)  # s: the beams' directions wander, eased in and out
SWEEP_TURN = 110.0  # degrees of azimuth each beam travels
TILT_SWING = 4.0  # degrees of tilt oscillation during the sweep (max tilt 16)
RIDE_EVERY = 0.8  # s between pulses riding each beam
RIDE_FROM = 5.0
BEAMS_OUT = (9.4, 10.4)  # s: the close-up beams fade
TRAIL = 0.7  # units: a pulse's glowing tail
FLASH = 0.16  # s: a bounce glint's decay

# --- The panel on the Moon ----------------------------------------------------------
PULSES_PER_CUBE = (2, 3)  # in the opening view and in the closing one
PULSE_LAUNCH = ((-1.8, 1.3), (8.9, 13.4))  # s, for each view
PULSE_TILT, PULSE_AZIMUTH = 6.0, 140.0  # degrees: the direction of the Earth
PULSE_START, PULSE_END = -34.0, 36.0
PULSE_SPEED = 30.0
PULSE_TRAIL = 2.6

# --- Camera ---------------------------------------------------------------------------
FOCAL = 1900.0  # px
CX, CY = WIDTH / 2, 900.0
NEAR = 0.25
ZOOM_IN = (1.5, 3.7)  # s: from the whole panel into one cube ...
ZOOM_OUT = (9.3, 11.3)  # ... and back out
DIST = (4.3, 3.85, 50.0, 46.0)  # start, end of close-up, start, end of the array view
TILT = (27.0, 37.0)  # camera's angle from the axis (deg): close-up, array
AZIMUTH = (-20.0, 40.0)  # camera azimuth (deg) at t = 0 and t = 15: always moving
FADE_OUT = 0.35

# --- Look -------------------------------------------------------------------------------
BG = np.array([0.006, 0.008, 0.016])
GLASS = np.array([0.30, 0.68, 1.0])  # body tint
RIM = np.array([0.55, 0.85, 1.0])
KEY = np.array([-0.35, 0.55, 0.76])  # environment light the faces reflect
KEY /= np.linalg.norm(KEY)
BEAM_GAIN = 4.0
PULSE_GAIN = 14.0
FLASH_GAIN = 900.0
STAR_COUNT = 520
TEXT = np.array([1.75, 1.85, 1.95])
SHADOW = 0.9
GPU_WORKERS = 4

# --- Text (px per em) and its timing (s) --------------------------------------------
TOP_Y, BOTTOM_Y = 250, 1400
PART_ONE = (3.7, 9.2)
PART_TWO_TOP = (10.6, 15.0)
PART_TWO_BOTTOM = (11.3, 15.0)

# --- Sound ------------------------------------------------------------------------------
ROOT = 62  # D lydian
ECHO = 2.56  # s: Earth to Moon and back, 2 x 384,400 km / c


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def direction(tilt, azimuth):
    """Unit vector at `tilt` degrees from AXIS, `azimuth` degrees round it (arrays ok)."""
    b, p = np.radians(tilt), np.radians(azimuth)
    b, p = np.asarray(b)[..., None], np.asarray(p)[..., None]
    return np.cos(b) * AXIS + np.sin(b) * (np.cos(p) * E1 + np.sin(p) * E2)


def crossings(m, u):
    """s where the unfolded line m - s u crosses each mirror plane, sorted, (P, 3)."""
    return np.sort(m / u, axis=-1)


def beam_state(t):
    """Directions u (3, 3) of the close-up beams at time t (they travel along -u)."""
    q = float(smoothstep((t - SWEEP[0]) / (SWEEP[1] - SWEEP[0])))
    tilt, az = [], []
    for k, (_, b0, a0, *_rest) in enumerate(BEAMS):
        sign = 1 if k % 2 == 0 else -1
        az.append(a0 + sign * SWEEP_TURN * q)
        tilt.append(
            b0 + TILT_SWING * np.sin(2 * np.pi * (1.5 * q + k / 3)) * np.sin(np.pi * q)
        )
    return direction(np.array(tilt), np.array(az))


def check_beams():
    """Every close-up beam hits all three mirrors inside the squares, at all times."""
    offsets = np.array([[b[3], b[4]] for b in BEAMS])
    m = ENTRY_H + offsets[:, :1] * E1 + offsets[:, 1:] * E2
    for t in np.linspace(0, DURATION, 601):
        u = beam_state(t)
        assert (u > 0).all() and (m > 0).all()
        s = crossings(m, u)
        for i in range(3):
            x = np.abs(m - s[:, i : i + 1] * u)
            assert (x <= 1.0 + 1e-9).all(), (t, x)
    return m


def camera(t):
    """Camera position, right, up, forward and the look-at target at time t."""
    q = 1 - float(smoothstep((t - ZOOM_IN[0]) / (ZOOM_IN[1] - ZOOM_IN[0])))
    q += float(smoothstep((t - ZOOM_OUT[0]) / (ZOOM_OUT[1] - ZOOM_OUT[0])))
    near = DIST[0] + (DIST[1] - DIST[0]) * min(t / ZOOM_OUT[0], 1.0)
    far = DIST[2] + (DIST[3] - DIST[2]) * max(
        0.0, (t - ZOOM_OUT[1]) / (DURATION - ZOOM_OUT[1])
    )
    dist = np.exp(np.log(near) * (1 - q) + np.log(far) * q)
    tilt = TILT[0] + (TILT[1] - TILT[0]) * q
    az = AZIMUTH[0] + (AZIMUTH[1] - AZIMUTH[0]) * t / DURATION
    look_close = 0.42 * np.ones(3)
    centre = (CELLS / 2 - 0.5 - 4) * GRID * (E1 + E2) + 0.4 * AXIS
    target = look_close * (1 - q) + centre * q
    pos = target + dist * direction(tilt, az)
    fwd = unit(target - pos)
    right = unit(np.cross(fwd, np.array([0.0, 0.0, 1.0])))
    up = np.cross(right, fwd)
    return pos, right, up, fwd, q


def generate(settings: ImageProcessingSettings = None):
    """
    A corner cube (three mutually perpendicular mirrors on the planes x = 0, y = 0,
    z = 0, each a unit square) retro-reflects every beam. The camera starts on a 10 x 10
    panel of them, Apollo 11's laser ranging array, with pulses raining in, dives into
    one cube to show how it works, and pulls back out.

    Optics: reflection in the mirror x = 0 negates d_x; after all three d -> -d. The
    path is closed form: unfold it into the straight line X(s) = m - s u (u the unit
    direction towards the source, s arc length) and fold it back with |.| per
    component, P(s) = c + |X(s) - c| for a cube with its apex at c. The bounces are
    at s = m_i / u_i. `check_beams` asserts every close-up beam meets each mirror
    inside its square at all times (tilt <= 16 deg from the axis, offsets <= 0.15,
    aimed at 0.45 (1,1,1)); outgoing and incoming lines are point reflections of each
    other through the apex, so they are parallel and offset by 2 m_perp.

    Time: ZOOM_IN takes the camera from the panel to the cube, where three coloured beams
    switch on one after another (a front moving at SPEED, with a pulse at its head);
    from SWEEP their directions wander (azimuth and tilt eased,
    always valid) with pulses riding them every RIDE_EVERY s. ZOOM_OUT eases the
    camera's distance in log scale from ~4 to ~50 cube edges while the panel and the
    other 99 cubes fade in; in both PULSE_LAUNCH windows each cube receives
    PULSES_PER_CUBE pulses at times from settings.rng (the only use of the picture's rng, with the stars and
    the pulses' offsets), all from one fixed Earth direction. The camera's azimuth
    turns steadily all the way (frame-0 motion). One-shot, t in [0, 15].

    Render (torch, GPU): per-pixel ray casting for the glass, against the three face
    planes of the close-up cube and, through the panel plane, of the cube whose socket
    the pixel's ray passes (nearest cell): soft coverage, a rim glow whose width never
    drops under a pixel, a body tint, view-angle sheen, a reflected key light and a
    moving glint band. The panel is an opaque dim plate with glowing socket rings that
    hides the cubes outside their sockets. Beams, pulses, glints and stars are sampled
    every ~0.75 px in screen space (perspective-correct, near-clipped) and splatted,
    core-blurred, bloomed at three scales and tone-mapped with 1 - exp(-x). Text is
    LaTeX masks over a feathered dark halo. render_frames on GPU_WORKERS threads.

    Sound: `soundtrack`, D lydian: a pad bed and bell notes at the bounces, echoed
    ECHO s later in the Moon section. The posted video is `--seed 0`.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    beam_m = check_beams()
    beam_colour = np.array([b[5] for b in BEAMS])
    launches = np.array([b[0] for b in BEAMS])

    # The 100 cubes: apex of cell (i, j) at GRID ((i - 4) E1 + (j - 4) E2).
    ij = np.stack(np.meshgrid(np.arange(CELLS), np.arange(CELLS), indexing="ij"), -1)
    ij = ij.reshape(-1, 2) - 4
    apexes = GRID * (ij[:, :1] * E1 + ij[:, 1:] * E2)
    n_cubes = len(apexes)
    cube = np.concatenate([np.repeat(np.arange(n_cubes), k) for k in PULSES_PER_CUBE])
    pulse_launch = np.concatenate(
        [rng.uniform(*w, n_cubes * k) for w, k in zip(PULSE_LAUNCH, PULSES_PER_CUBE)]
    )
    radius = 0.13 * np.sqrt(rng.uniform(0, 1, len(cube)))
    angle = rng.uniform(0, 2 * np.pi, len(cube))
    pulse_m = (
        ENTRY_H
        + (radius * np.cos(angle))[:, None] * E1
        + (radius * np.sin(angle))[:, None] * E2
    )
    pulse_u = direction(PULSE_TILT, PULSE_AZIMUTH)[None].repeat(len(cube), 0)
    stars = unit(rng.normal(size=(STAR_COUNT, 3)))
    star_level = 0.45 * rng.lognormal(0, 0.7, STAR_COUNT)
    star_tint = np.array([0.85, 0.9, 1.0]) + rng.normal(0, 0.06, (STAR_COUNT, 3))

    # --- Paths: every beam or pulse as (apex c, aim m, direction u, s-range, profile)
    def paths(t):
        """All glowing paths at time t: arrays for sampling and their glints."""
        c, m, u, lo, hi, level, peak, colour, far = ([] for _ in range(9))
        beams_on = 1 - float(
            smoothstep((t - BEAMS_OUT[0]) / (BEAMS_OUT[1] - BEAMS_OUT[0]))
        )
        if beams_on > 0:
            u_b = beam_state(t)
            for k in range(len(BEAMS)):
                front = S_START + SPEED * (t - launches[k])
                if front <= S_START:
                    continue
                # the beam, lit up to its front, with a pulse at the front
                c.append(np.zeros(3))
                m.append(beam_m[k])
                u.append(u_b[k])
                lo.append(S_START)
                hi.append(min(front, S_END))
                level.append(beams_on)
                peak.append(beams_on if front < S_END + 5 * TRAIL else 0.0)
                colour.append(beam_colour[k])
                far.append(False)
                # pulses riding the beam
                first = max(RIDE_FROM, launches[k] + 1.0) + 0.27 * k
                n_ride = int(np.floor((t - first) / RIDE_EVERY)) + 1
                for r in range(max(0, n_ride - 3), max(0, n_ride)):
                    head = S_START + SPEED * (t - first - r * RIDE_EVERY)
                    if head > S_END + 5 * TRAIL:
                        continue
                    c.append(np.zeros(3))
                    m.append(beam_m[k])
                    u.append(u_b[k])
                    lo.append(max(S_START, head - 6 * TRAIL))
                    hi.append(min(head, S_END))
                    level.append(0.0)
                    peak.append(beams_on)
                    colour.append(beam_colour[k])
                    far.append(False)
        cube_on = q_array(t)
        if cube_on > 0:
            head = PULSE_START + PULSE_SPEED * (t - pulse_launch)
            live = (head > PULSE_START) & (head < PULSE_END + 6 * PULSE_TRAIL)
            for p in np.flatnonzero(live):
                if cube[p] != 44 and cube_on < 1e-3:
                    continue
                c.append(apexes[cube[p]])
                m.append(pulse_m[p])
                u.append(pulse_u[p])
                lo.append(max(PULSE_START, head[p] - 6 * PULSE_TRAIL))
                hi.append(min(head[p], PULSE_END))
                level.append(0.0)
                peak.append(0.6 * (1.0 if cube[p] == 44 else cube_on))
                colour.append(beam_colour[0])
                far.append(True)
        if not c:
            return None
        return dict(
            c=np.array(c),
            m=np.array(m),
            u=np.array(u),
            lo=np.array(lo),
            hi=np.array(hi),
            level=np.array(level),
            peak=np.array(peak),
            colour=np.array(colour),
            far=np.array(far, bool),
        )

    def q_array(t):
        """How present the panel is: 1 in the wide views, 0 in the close-up."""
        leave = smoothstep((t - ZOOM_IN[0]) / (ZOOM_IN[1] - ZOOM_IN[0] - 0.3))
        back = smoothstep((t - ZOOM_OUT[0] - 0.3) / (ZOOM_OUT[1] - ZOOM_OUT[0] - 0.3))
        return float(1 - leave + back)

    def project(points, cam):
        pos, right, up, fwd, _ = cam
        v = points - pos
        z = v @ fwd
        return (
            CX + FOCAL * (v @ right) / np.maximum(z, 1e-6),
            CY - FOCAL * (v @ up) / np.maximum(z, 1e-6),
            z,
        )

    def sample_paths(P, cam, t):
        """Screen samples (x, y, rgb) of every path, and glints at the bounces."""
        far = P["far"]
        trail = np.where(far, PULSE_TRAIL, TRAIL)
        cross = crossings(P["m"], P["u"])
        start = np.where(far, PULSE_START, S_START)[:, None]
        end = np.where(far, PULSE_END, S_END)[:, None]
        breaks = np.concatenate([start, cross, end], 1)  # (N, 5)
        a = np.clip(breaks[:, :-1], P["lo"][:, None], P["hi"][:, None])
        b = np.clip(breaks[:, 1:], P["lo"][:, None], P["hi"][:, None])
        idx, seg = np.nonzero(b - a > 1e-6)
        sa, sb = a[idx, seg], b[idx, seg]

        def point(i, s):
            return P["c"][i] + np.abs(P["m"][i] - s[:, None] * P["u"][i])

        A, B = point(idx, sa), point(idx, sb)
        _, _, za = project(A, cam)
        _, _, zb = project(B, cam)
        keep = (za > NEAR) | (zb > NEAR)
        idx, sa, sb, A, B, za, zb = (x[keep] for x in (idx, sa, sb, A, B, za, zb))
        # clip to the near plane
        lam_a = np.where(za < NEAR, (NEAR - za) / (zb - za), 0.0)
        lam_b = np.where(zb < NEAR, (za - NEAR) / (za - zb), 1.0)
        sa, sb = sa + lam_a * (sb - sa), sa + lam_b * (sb - sa)
        A, B = point(idx, sa), point(idx, sb)
        xa, ya, za = project(A, cam)
        xb, yb, zb = project(B, cam)
        length = np.hypot(xb - xa, yb - ya)
        count = np.clip(np.ceil(length / 0.75), 1, 6000).astype(int)
        rep = np.repeat(np.arange(len(idx)), count)
        offset = np.arange(rep.size) - np.repeat(np.cumsum(count) - count, count)
        sigma = (offset + 0.5) / count[rep]
        x = xa[rep] + sigma * (xb - xa)[rep]
        y = ya[rep] + sigma * (yb - ya)[rep]
        lam = sigma / zb[rep] / ((1 - sigma) / za[rep] + sigma / zb[rep])
        s = sa[rep] + lam * (sb - sa)[rep]
        i = idx[rep]
        behind = P["hi"][i] - s
        w = BEAM_GAIN * P["level"][i] * (1 - smoothstep(-behind / 0.08 + 1))
        w = w + PULSE_GAIN * P["peak"][i] * np.exp(-behind / trail[i]) * (behind >= 0)
        rgb = P["colour"][i] * w[:, None]
        # glints where the light meets a mirror
        hit_s = cross
        since = (P["hi"][:, None] - hit_s) / np.where(far, PULSE_SPEED, SPEED)[:, None]
        reached = (P["hi"][:, None] >= hit_s) & (P["lo"][:, None] <= hit_s + 1e-9)
        glow = np.where(
            reached,
            P["peak"][:, None] * np.exp(-np.maximum(since, 0) / FLASH)
            + 0.04 * P["level"][:, None],
            0.0,
        )
        gi, gk = np.nonzero(glow > 1e-3)
        G = point(gi, hit_s[gi, gk])
        gx, gy, gz = project(G, cam)
        ok = gz > NEAR
        g_rgb = (0.55 + 0.45 * P["colour"][gi]) * (
            FLASH_GAIN * glow[gi, gk] / np.maximum(gz, 1) ** 0.5
        )[:, None]
        x = np.concatenate([x, gx[ok]])
        y = np.concatenate([y, gy[ok]])
        rgb = np.concatenate([rgb, g_rgb[ok]])
        return x, y, rgb

    # --- Text, built once ---------------------------------------------------------
    masks = {
        "top1": [
            latex_mask(r"$\mathrm{a\ corner\ cube{:}\ three\ mirrors}$", 60),
            latex_mask(r"$\mathrm{meeting\ at\ right\ angles}$", 60),
        ],
        "bottom1": [
            latex_mask(r"$\mathrm{each\ mirror\ flips\ one\ sign}$", 58),
            latex_mask(
                r"$(d_x,\ d_y,\ d_z)\ \longrightarrow\ (-d_x,\ -d_y,\ -d_z)$", 58
            ),
        ],
        "top2": [
            latex_mask(r"$\mathrm{Apollo\ 11\ left\ 100\ of\ them}$", 64),
            latex_mask(r"$\mathrm{on\ the\ Moon\ in\ 1969}$", 64),
        ],
        "bottom2": [
            latex_mask(r"$\mathrm{lasers\ still\ bounce\ off\ them{:}}$", 56),
            latex_mask(
                r"$\mathrm{the\ Moon\ drifts\ 3.8\ cm\ farther\ every\ year}$", 56
            ),
        ],
    }

    def text_block(layer, key, y, alpha):
        if alpha <= 0.002:
            return
        for mask in masks[key]:
            blit_mask(layer[..., None], mask, int(CX), int(y), (1.0,), alpha, "centre")
            y += int(mask.shape[0] * 1.3)

    def window(t, span, fade=0.45):
        return (
            float(smoothstep((t - span[0]) / fade))
            * (1 - float(smoothstep((t - (span[1] - fade)) / fade)))
            if span[1] < DURATION
            else float(smoothstep((t - span[0]) / fade))
        )

    # --- GPU state ------------------------------------------------------------------
    device = select_device()
    core_kernel = gaussian_kernel(1.0, device)
    gy_, gx_ = torch.meshgrid(
        torch.arange(HEIGHT, device=device, dtype=torch.float32),
        torch.arange(WIDTH, device=device, dtype=torch.float32),
        indexing="ij",
    )
    sx = (gx_ + 0.5 - CX) / FOCAL
    sy = (gy_ + 0.5 - CY) / FOCAL
    bg = torch.tensor(BG, dtype=torch.float32, device=device)
    glass_t = torch.tensor(GLASS, dtype=torch.float32, device=device)
    rim_t = torch.tensor(RIM, dtype=torch.float32, device=device)
    text_rgb = torch.tensor(TEXT, dtype=torch.float32, device=device)
    key = [float(k) for k in KEY]
    e1, e2, ax = (
        torch.tensor(v, dtype=torch.float32, device=device) for v in (E1, E2, AXIS)
    )

    def shade_cube(pos, d, dnorm, corner, t):
        """Glass of one cube per pixel: corner is 3 scalars or 3 (H, W) tensors."""
        out_body = torch.zeros_like(sx)
        out_rim = torch.zeros_like(sx)
        out_spec = torch.zeros_like(sx)
        glint = (t / 4.5) % 1.0 * 3.4 - 0.7
        for a in range(3):
            b, e = (a + 1) % 3, (a + 2) % 3
            da = d[a]
            safe = torch.where(da.abs() < 1e-6, torch.full_like(da, 1e-6), da)
            tt = (corner[a] - pos[a]) / safe
            qb = pos[b] + tt * d[b] - corner[b]
            qe = pos[e] + tt * d[e] - corner[e]
            de = torch.minimum(torch.minimum(qb, qe), torch.minimum(1 - qb, 1 - qe))
            pf = (tt * dnorm / FOCAL).clamp(min=1e-5)
            valid = (tt > 0).float()
            cover = (de / pf + 0.5).clamp(0, 1) * valid
            width = torch.clamp(pf * 1.1, min=0.022)
            rim = torch.exp(-((de.clamp(min=0) / width) ** 2)) * (de / pf + 1).clamp(
                0, 1
            )
            rim = rim * valid * (0.022 / width).clamp(max=1) ** 0.5
            cos = da.abs() / dnorm
            out_body += cover * (0.05 + 0.13 * (qb + qe) * 0.5 + 0.35 * (1 - cos) ** 3)
            out_rim += rim
            # first-surface reflection of a key light, and a moving glint band
            r = [d[0] / dnorm, d[1] / dnorm, d[2] / dnorm]
            r[a] = -r[a]
            dot = r[0] * key[0] + r[1] * key[1] + r[2] * key[2]
            band = torch.exp(
                -(((qb + qe) * 0.7 + (qb - qe) * 0.3 - glint) ** 2) / 0.012
            )
            out_spec += cover * (0.9 * torch.exp((dot - 1) / 0.05) + 0.35 * band)
        return out_body, out_rim, out_spec

    def render(frame: int):
        t = DURATION * frame / (FRAME_COUNT - 1)
        cam = camera(t)
        pos, right, up, fwd, q = cam
        arr = q_array(t)

        P = paths(t)
        with torch.no_grad():
            canvas = torch.zeros((HEIGHT, WIDTH, 3), device=device)
            # stars at infinity
            sz = stars @ fwd
            vis = sz > 0.1
            st_x = CX + FOCAL * (stars[vis] @ right) / sz[vis]
            st_y = CY - FOCAL * (stars[vis] @ up) / sz[vis]
            pts_x, pts_y, pts_c = (
                [st_x],
                [st_y],
                [star_tint[vis] * star_level[vis, None]],
            )
            if P is not None:
                x, y, rgb = sample_paths(P, cam, t)
                pts_x.append(x)
                pts_y.append(y)
                pts_c.append(rgb)
            px = torch.tensor(np.concatenate(pts_x), dtype=torch.float32, device=device)
            py = torch.tensor(np.concatenate(pts_y), dtype=torch.float32, device=device)
            pc = torch.tensor(np.concatenate(pts_c), dtype=torch.float32, device=device)
            splat(canvas, px, py, pc)
            light = blur(canvas, core_kernel) + 0.6 * wide_blur(canvas, 3.0, 1)

            # pixel rays
            d = [
                float(fwd[i]) + sx * float(right[i]) - sy * float(up[i])
                for i in range(3)
            ]
            dnorm = torch.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
            p = [float(v) for v in pos]
            body, rim, spec = shade_cube(p, d, dnorm, (0.0, 0.0, 0.0), t)
            occ = torch.zeros_like(sx)
            panel = torch.zeros_like(sx)
            if arr > 0:
                # the panel plane: AXIS . x = RIM_TOP
                dn = (
                    d[0] * float(AXIS[0])
                    + d[1] * float(AXIS[1])
                    + d[2] * float(AXIS[2])
                )
                tp = (RIM_TOP - float(pos @ AXIS)) / dn
                hit = [p[i] + tp * d[i] for i in range(3)]
                pa = (
                    hit[0] * float(E1[0])
                    + hit[1] * float(E1[1])
                    + hit[2] * float(E1[2])
                )
                pb = (
                    hit[0] * float(E2[0])
                    + hit[1] * float(E2[1])
                    + hit[2] * float(E2[2])
                )
                ci = torch.round(pa / GRID).clamp(-4, 5)
                cj = torch.round(pb / GRID).clamp(-4, 5)
                rho = torch.sqrt((pa - ci * GRID) ** 2 + (pb - cj * GRID) ** 2)
                pf = (tp * dnorm / FOCAL).clamp(min=1e-5)
                lo_e, hi_e = -4.5 * GRID - 0.2, 5.5 * GRID + 0.2
                edge = torch.minimum(
                    torch.minimum(pa - lo_e, hi_e - pa),
                    torch.minimum(pb - lo_e, hi_e - pb),
                )
                on_panel = (edge / pf + 0.5).clamp(0, 1) * (tp > 0).float()
                solid = ((rho - SOCKET) / pf + 0.5).clamp(0, 1) * on_panel
                occ = arr * solid
                ring_w = torch.clamp(pf * 1.2, min=0.03)
                ring = torch.exp(-(((rho - SOCKET) / ring_w) ** 2)) * on_panel
                ring = ring * (0.03 / ring_w).clamp(max=1) ** 0.5
                sheen = 0.5 + 0.5 * torch.cos((pa * 0.6 - pb * 0.4) * 0.35 - 0.8 * t)
                rim_edge = (
                    torch.exp(
                        -((edge.clamp(min=0) / torch.clamp(pf * 1.5, min=0.06)) ** 2)
                    )
                    * on_panel
                )
                panel = arr * (
                    solid * (0.035 + 0.03 * sheen) + 0.55 * ring + 0.8 * rim_edge
                )
                other = (
                    ((ci != 0) | (cj != 0)).float()
                    * ((SOCKET - rho) / pf + 0.5).clamp(0, 1)
                    * on_panel
                )
                corner = [
                    GRID * (ci * float(E1[k]) + cj * float(E2[k])) for k in range(3)
                ]
                b2, r2, s2 = shade_cube(p, d, dnorm, corner, t)
                body = body + arr * other * b2
                rim = rim + arr * other * r2
                spec = spec + arr * other * s2
            keep = (1 - 0.94 * occ)[..., None]
            glass = (
                body[..., None] * glass_t
                + (1.6 * rim)[..., None] * rim_t
                + (spec[..., None] * 0.9)
            ) * keep
            plate = panel[..., None] * torch.tensor([0.55, 0.65, 0.8], device=device)
            emissive = light + glass * 0.9 + plate
            bloom = (
                0.4 * wide_blur(emissive, 5.0, 2)
                + 0.3 * wide_blur(emissive, 22.0, 4)
                + 0.25 * wide_blur(emissive, 80.0, 8)
            )

            text = np.zeros((HEIGHT, WIDTH), np.float32)
            text_block(text, "top1", TOP_Y, window(t, PART_ONE))
            text_block(text, "bottom1", BOTTOM_Y, window(t, PART_ONE))
            text_block(text, "top2", TOP_Y, window(t, PART_TWO_TOP))
            text_block(text, "bottom2", BOTTOM_Y, window(t, PART_TWO_BOTTOM))
            image = bg + emissive + bloom
            if text.max() > 0:
                text_t = torch.tensor(text, device=device)[..., None]
                shadow = (
                    3.0 * wide_blur(text_t, 14.0, 4) + 2.2 * wide_blur(text_t, 46.0, 8)
                ).clamp(0, 1)
                image = image * (1 - SHADOW * shadow) + text_t * text_rgb * (
                    1 + 0.25 * wide_blur(text_t, 4.0, 2)
                )
            image = 1.0 - torch.exp(-image)
            fade = 1 - float(smoothstep((t - (DURATION - FADE_OUT)) / FADE_OUT))
            return 255.0 * image * fade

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
    track = soundtrack(
        beam_m, pulse_m, pulse_u, pulse_launch, cube, apexes, settings.audio_rng
    )
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(beam_m, pulse_m, pulse_u, pulse_launch, cube, apexes, rng):
    """
    D lydian, ambient: a slow pad bed (I, then the lydian II, then I with an added
    ninth and a soft choir as the panel appears) under sparse glass bells struck by
    the light. Close-up: each beam's switch-on pulse rings three rising bells at its
    three bounces (times from the same closed form, s = m_i / u_i); riding pulses ring
    one bell at their middle bounce, the pitch walking up a short per-beam figure.
    Moon panel: one pulse in every 24 rings a bell, panned by its cube's position, and
    echoes ECHO s later, quieter and darker. settings.audio_rng humanises touch and
    seeds the reverb. One-shot: circular=False, master(loop=False).
    """
    scale = Scale(ROOT, "lydian")
    track = audio.silence(DURATION)
    bells = audio.silence(DURATION)

    def bell(when, degree, velocity, position, octave=1):
        if when < 0 or when >= DURATION:
            return
        v = float(np.clip(velocity + rng.normal(0, 0.03), 0.05, 0.9))
        note = audio.bell(scale.hz(degree, octave), round(v, 2), 3.0)
        audio.add(bells, audio.pan(note, position), when, circular=False)

    # close-up beams (directions fixed until SWEEP starts, so the launch geometry holds)
    for k, (launch, *_rest) in enumerate(BEAMS):
        u = beam_state(max(launch, 0.0))[k]
        hits = np.sort(beam_m[k] / u)
        for i, s in enumerate(hits):
            when = launch + (s - S_START) / SPEED
            bell(when, (0, 2, 4)[i] + 2 * k, 0.42 - 0.05 * i, (-0.5, 0.0, 0.5)[k])
    figures = ((4, 6, 7, 6), (2, 4, 5, 4), (7, 9, 8, 6))
    for k, (launch, *_rest) in enumerate(BEAMS):
        first = max(RIDE_FROM, launch + 1.0) + 0.27 * k
        r = 0
        while True:
            t0 = first + r * RIDE_EVERY
            if t0 > BEAMS_OUT[0]:
                break
            u = beam_state(t0)[k]
            mid = np.sort(beam_m[k] / u)[1]
            when = t0 + (mid - S_START) / SPEED
            if r % 2 == k % 2:  # every other pulse, so it stays sparse
                bell(when, figures[k][r % 4], 0.26, (-0.5, 0.0, 0.5)[k])
            r += 1
    # the panel: a few pulses ring, and their echoes come back from the Moon
    hits = (
        pulse_launch + (np.sort(pulse_m / pulse_u, 1)[:, 1] - PULSE_START) / PULSE_SPEED
    )
    order = np.argsort(hits)
    picks = order[5::24]
    for n, p in enumerate(picks):
        x = float(apexes[cube[p]] @ E1) / (4.5 * GRID)
        degree = (0, 4, 2, 6, 4, 7, 9, 11, 7, 4, 9, 6, 11)[n % 13]
        bell(hits[p], degree, 0.3, 0.7 * x)
        bell(hits[p] + ECHO, degree, 0.13, -0.7 * x)

    # the bed
    def chord(start, length, degrees, velocity, voice="pad"):
        for i, deg in enumerate(degrees):
            hz = scale.hz(deg, -1)
            if voice == "pad":
                sound = audio.pad(
                    hz, length, velocity, attack=1.2, release=2.5, brightness=0.35
                )
            else:
                sound = audio.choir(
                    hz, length, velocity, attack=1.8, release=2.5, vowel="u"
                )
            audio.add(track, sound, start, circular=False)

    chord(0.0, 5.2, (0, 4, 7, 9), 0.3)
    chord(4.6, 5.0, (1, 5, 8, 10), 0.28)  # E major over D: the lydian II
    chord(9.2, 5.8, (0, 4, 8, 11), 0.32)  # D add9, as the panel opens
    chord(9.8, 5.2, (7, 11, 14), 0.22, voice="choir")
    track = audio.lowpass(track, 2600.0, circular=False)
    bells = audio.lowpass(bells, 6500.0, circular=False)
    bells = audio.delay(bells, 0.375, feedback=0.25, wet=0.14, circular=False)
    mix = track + bells
    mix = audio.reverb(mix, rng, rt60=4.5, wet=0.4, tone=3800.0, circular=False)
    logger.info(f"Soundtrack: D lydian, {len(picks)} Moon echoes")
    return audio.master(mix, loop=False)


if __name__ == "__main__":
    generate()
