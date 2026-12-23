"""
This Bottle Has No Inside

A Klein bottle is a surface with only one side. Follow the light: it starts outside,
climbs the neck, dives through the wall and returns to the same spot, now on the
inside. Its arrow flips from out to in, and it never crossed an edge: there is none.

The neck has to pass through the wall, because a one-sided closed surface can't sit in
3D without crossing itself. In 4D it can. Colour the glass by a fourth coordinate and
the two sheets at the crossing get different colours: they never meet.

Listen: soft chords over a drone, and a glassy bell whenever the light passes through
the wall.

Made with Python, NumPy, PyTorch & OpenCV. Sound synthesized in NumPy.
#kleinbottle #topology #fourthdimension #mathart #randomplots
"""

import gc

import numpy as np
import torch
from loguru import logger
from scipy.interpolate import CubicSpline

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
    palette_lut,
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, drawn by render_frames.
HOOK = "Outside or inside?\nFollow the light"
HOOK_Y = 240
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 11.79  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The bottle ---------------------------------------------------------------------
# A tube of circles: centre (cx, cy) in the xy plane, radius r. The circle at s lies in
# the plane spanned by e(phi) = (cos phi, sin phi, 0) and z. Neck on the left; the
# tube closes at s = 1 on the bulb's equator with phi = pi, glued to s = 0 by the
# reflection theta -> pi - theta: that gluing is what makes it a Klein bottle.
KEYS = (
    (0.00, 0.00, 1.00),  # s = 0: the bulb's equator
    (0.00, 0.70, 0.88),
    (0.00, 1.28, 0.55),
    (0.00, 1.72, 0.27),
    (0.00, 2.20, 0.20),  # the neck rises
    (-0.22, 2.73, 0.20),
    (-0.75, 2.95, 0.20),  # over the top
    (-1.28, 2.73, 0.20),
    (-1.50, 2.20, 0.20),
    (-1.50, 1.60, 0.20),  # and down
    (-1.32, 1.02, 0.21),
    (-0.88, 0.58, 0.21),  # through the bulb's wall
    (-0.36, 0.20, 0.21),
    (0.00, -0.25, 0.21),
    (0.00, -0.62, 0.22),  # down the middle, then the lip turns inside out
    (0.00, -0.98, 0.33),
    (0.00, -1.16, 0.60),
    (0.00, -1.08, 0.86),
    (0.00, -0.78, 0.97),
    (0.00, -0.38, 1.00),
)
U_KEY = 14  # from this key on the circles stay horizontal (phi = pi)
PATH_KEYS = (4, 9)  # the light's track turns from theta = 0 to pi between these keys
W_SCALE = 0.85  # size of the fourth coordinate, model units
TABLE = 8192  # samples of s for phi and the light's track
GLASS_POINTS = 2_400_000
MODEL_CENTRE = np.array([-0.32, 0.92, 0.0])

# --- Timeline (s) -------------------------------------------------------------------
LAP = 4.8  # the light goes once round, from frame 0
RING = (6.4, 3.0)  # the ring of light starts here and takes this long per lap
RING_OPEN = 0.8  # s for the light to open into a full ring
REVEAL = (9.6, 10.6)  # the glass takes the colours of the fourth coordinate
TURN = (10.2, 14.2)  # the 4D rotation
ALPHA_MAX = 0.95  # rad, angle of the rotation in the (z, w) plane
LABEL_A = (4.85, 8.6)
LABEL_B = 10.1
FADE_OUT = 0.35

# --- Camera -------------------------------------------------------------------------
SCALE = 230.0  # px per model unit at the centre's depth
CX, CY = WIDTH / 2 - 30, 1000.0
DISTANCE = 8.0  # camera distance, model units
YAW = (-0.55, 0.4)  # rad, over the whole video
PITCH = 0.17

# --- Look ---------------------------------------------------------------------------
BG = np.array([0.004, 0.008, 0.016])
HAZE = np.array([0.010, 0.022, 0.045])
GLASS = np.array([0.42, 0.78, 1.0])  # icy tint before the reveal
FOURTH = ("#2fd4ff", "#3d7bff", "#a35cff", "#ff5fa8", "#ffb347")  # w from -1 to 1
SPEC = np.array([1.0, 0.97, 0.92])
LIGHT = np.array([1.0, 0.82, 0.45])  # the travelling light, its arrow and the ring
GHOST = np.array([0.75, 0.92, 1.0])  # the arrow left at the start
GLASS_GAIN = 0.10
RIM = 1.5
SPEC_GAIN = 0.9
SHININESS = 40.0
TEXT = np.array([1.75, 1.68, 1.55])
SHADOW = 0.9
EXPOSURE = 1.0
GPU_WORKERS = 3

LABEL_Y = 236


# ======================================================================================
# Geometry
# ======================================================================================


def bottle():
    """
    The tube's splines and tables: returns a function frame(s) giving, for s in [0, 1),
    the centre c, c', radius r, r', angle phi, phi' (all arrays), plus the knots.
    """
    keys = np.array(KEYS + (KEYS[0],), float)
    steps = np.linalg.norm(np.diff(keys, axis=0), axis=1)
    knots = np.concatenate([[0], np.cumsum(steps)]) / steps.sum()
    spline = CubicSpline(knots, keys, bc_type="periodic")
    d_spline = spline.derivative()

    s = np.arange(TABLE) / TABLE
    tangent = d_spline(s)[:, :2]
    phi_t = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]) - np.pi / 2)
    phi_t -= 2 * np.pi * np.round(phi_t[0] / (2 * np.pi))
    blend = smoothstep((s - knots[U_KEY - 1]) / (knots[U_KEY] - knots[U_KEY - 1]))
    phi_table = (1 - blend) * phi_t + blend * np.pi
    s_ext = np.concatenate([s, [1.0]])
    phi_ext = np.concatenate([phi_table, [np.pi]])
    dphi_ext = np.gradient(phi_ext, s_ext)

    def frame(u):
        u = np.clip(np.asarray(u, float), 0.0, 1.0)  # s = 1 is the glued end
        c = spline(u)
        dc = d_spline(u)
        phi = np.interp(u, s_ext, phi_ext)
        dphi = np.interp(u, s_ext, dphi_ext)
        return c[:, :2], dc[:, :2], c[:, 2], dc[:, 2], phi, dphi

    return frame, knots


def surface(frame, s, theta):
    """Points X(s, theta) and the partial derivatives X_s, X_theta, each (n, 3)."""
    c, dc, r, dr, phi, dphi = frame(s)
    ct, st = np.cos(theta), np.sin(theta)
    cp, sp = np.cos(phi), np.sin(phi)
    x = np.stack([c[:, 0] + r * ct * cp, c[:, 1] + r * ct * sp, r * st], 1)
    xs = np.stack(
        [
            dc[:, 0] + dr * ct * cp - r * ct * sp * dphi,
            dc[:, 1] + dr * ct * sp + r * ct * cp * dphi,
            dr * st,
        ],
        1,
    )
    xt = np.stack([-r * st * cp, -r * st * sp, r * ct], 1)
    return x, xs, xt


def fourth(s, s_wall):
    """The fourth coordinate w(s) in [-1, 1] and dw/ds; depends on s only, so it
    respects the gluing (s = 1 is s = 0)."""
    a = 2 * np.pi * (s - s_wall)
    return np.cos(a), -2 * np.pi * np.sin(a)


def track_theta(s, knots):
    """The light's track: theta(s) from 0 to pi across the neck, and dtheta/ds."""
    a, b = knots[PATH_KEYS[0]], knots[PATH_KEYS[1]]
    x = np.clip((s - a) / (b - a), 0, 1)
    inside = (x > 0) & (x < 1)
    return np.pi * smoothstep(x), np.where(inside, np.pi * 6 * x * (1 - x) / (b - a), 0)


def light_s(t):
    """Where the light is along s at time t (one lap, eased out)."""
    return float(np.sin(0.5 * np.pi * np.clip(t / LAP, 0, 1)))


def ring_s(t):
    return ((t - RING[0]) / RING[1]) % 1.0


def wall_crossings(frame, knots):
    """
    s of the neck's centre where it passes through the bulb's wall, and s of the wall
    there: the neck centre's distance from the axis equals the bulb's radius at that
    height.
    """
    s = np.linspace(knots[9], knots[12], 4000)
    c = frame(s)[0]
    sb = np.linspace(0, knots[3], 4000)
    cb, _, rb = frame(sb)[:3]
    order = np.argsort(cb[:, 1])
    bulb_r = np.interp(c[:, 1], cb[order, 1], rb[order])
    gap = np.abs(c[:, 0]) - bulb_r
    i = int(np.argmax(gap < 0))
    s_neck = s[i]
    s_wall = float(np.interp(c[i, 1], cb[order, 1], sb[order]))
    return float(s_neck), s_wall


# ======================================================================================
# Picture
# ======================================================================================


def build_renderer(rng, device):
    """Everything t-independent, made once; returns render(frame) -> RGB tensor."""
    frame, knots = bottle()
    s_neck, s_wall = wall_crossings(frame, knots)

    # --- glass: points sampled by area -----------------------------------------------
    ns, nt = 4096, 384
    gs = (np.arange(ns) + 0.5) / ns
    gt = (np.arange(nt) + 0.5) / nt * 2 * np.pi
    S, T = np.meshgrid(gs, gt, indexing="ij")
    _, xs, xt = surface(frame, S.ravel(), T.ravel())
    area = np.linalg.norm(np.cross(xs, xt), axis=1)
    prob = area / area.sum()
    cells = rng.choice(area.size, size=GLASS_POINTS, p=prob)
    ps = (cells // nt + rng.random(GLASS_POINTS)) / ns
    pt = (cells % nt + rng.random(GLASS_POINTS)) / nt * 2 * np.pi
    x, xs, xt = surface(frame, ps, pt)
    w, dw = fourth(ps, s_wall)
    point_area = area.sum() * (1 / ns) * (2 * np.pi / nt) / GLASS_POINTS
    logger.info(
        f"Klein bottle: area {area.sum() / ns * 2 * np.pi / nt:.2f}, neck crosses "
        f"the wall at s = {s_neck:.3f} (w = {fourth(s_neck, s_wall)[0]:+.2f}), "
        f"wall s = {s_wall:.3f} (w = +1.00)"
    )

    def tensor(a):
        return torch.tensor(np.asarray(a, np.float32), device=device)

    def lift(x, xs, xt, w, dw):
        x4 = np.concatenate([x - MODEL_CENTRE, W_SCALE * w[:, None]], 1)
        s4 = np.concatenate([xs, W_SCALE * dw[:, None]], 1)
        t4 = np.concatenate([xt, np.zeros((len(x), 1))], 1)
        return tensor(x4), tensor(s4), tensor(t4)

    g_x, g_s, g_t = lift(x, xs, xt, w, dw)
    g_param = tensor(np.stack([ps, pt], 1))
    lut = palette_lut(FOURTH)
    g_colour = tensor(lut[np.clip(((w + 1) / 2 * 255).astype(int), 0, 255)])

    # --- the light's track (one lap, s from 0 to 1) --------------------------------------
    ts = np.arange(TABLE + 1) / TABLE
    th, dth = track_theta(ts, knots)
    px_, pxs, pxt = surface(frame, ts, th)
    pw, pdw = fourth(ts, s_wall)
    p_x, p_s, p_t = lift(px_, pxs, pxt, pw, pdw)
    theta_table = tensor(th)

    # --- camera, text, constants -----------------------------------------------------------
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    haze = np.exp(-(((cols - CX) / 700) ** 2) - ((rows - CY) / 900) ** 2)
    background = tensor(BG[None, None] + haze[..., None] * HAZE[None, None])
    core = gaussian_kernel(0.8, device)
    soft = gaussian_kernel(1.6, device)
    glass_rgb, spec_rgb, light_rgb, text_rgb, ghost_rgb = map(
        tensor, (GLASS, SPEC, LIGHT, TEXT, GHOST)
    )

    def label(lines):
        layer = np.zeros((HEIGHT, WIDTH, 1), np.float32)
        y = LABEL_Y
        for tex, size in lines:
            mask = latex_mask(tex, size)
            blit_mask(layer, mask, WIDTH // 2, y, (1.0,), 1.0, "centre")
            y += int(mask.shape[0] * 1.3)
        t = tensor(layer)
        shadow = (3.2 * wide_blur(t, 16.0, 4) + 2.2 * wide_blur(t, 50.0, 8)).clamp(0, 1)
        return t, shadow

    labels = {
        "a": label(
            [
                (r"$\mathrm{back\ where\ it\ started{,}}$", 64),
                (r"$\mathrm{but\ on\ the\ inside}$", 64),
            ]
        ),
        "b": label(
            [
                (r"$\mathrm{in\ 4D\ it\ never\ passes}$", 64),
                (r"$\mathrm{through\ itself}$", 64),
                (r"$\mathrm{colour\ =\ the\ fourth\ dimension}$", 54),
            ]
        ),
    }

    def camera(t):
        """3x4 map from lifted model coordinates to camera space at time t."""
        alpha = ALPHA_MAX * float(smoothstep((t - TURN[0]) / (TURN[1] - TURN[0])))
        yaw = YAW[0] + (YAW[1] - YAW[0]) * t / DURATION
        pitch = PITCH + 0.04 * np.sin(2 * np.pi * t / DURATION)
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        ca, sa = np.cos(alpha), np.sin(alpha)
        rot4 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, ca, -sa]])
        return tensor(rx @ ry @ rot4)

    def project(m, x4, s4=None, t4=None):
        p = x4 @ m.T
        scale = SCALE * DISTANCE / (DISTANCE - p[:, 2])
        sx = CX + p[:, 0] * scale
        sy = CY - p[:, 1] * scale
        if s4 is None:
            return p, scale, sx, sy, None
        n = torch.linalg.cross(s4 @ m.T, t4 @ m.T)
        n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-9)
        return p, scale, sx, sy, n

    key_light = np.array([-0.5, 0.75, 0.6])
    rim_light = np.array([0.8, 0.3, -0.4])
    halves = [tensor(h / np.linalg.norm(h)) for h in (key_light, rim_light)]
    halves = [h + tensor([0, 0, 1.0]) for h in halves]
    halves = [h / h.norm() for h in halves]

    def line(canvas, a, b, intensity, m, count=160, rgb=None):
        """A glowing 3D segment from a to b (lifted model coords), splatted."""
        k = torch.linspace(0, 1, count, device=device)[:, None]
        pts = a[None] + (b - a)[None] * k
        _, scale, sx, sy, _ = project(m, pts)
        length = float(torch.hypot(sx[-1] - sx[0], sy[-1] - sy[0]))
        col = (light_rgb if rgb is None else rgb)[None] * (
            intensity * max(length, 1.0) / count
        )
        splat(canvas, sx, sy, col.expand(count, 3).contiguous())

    def arrow(canvas, base, normal, m, intensity, size=0.45, rgb=None):
        """An arrow standing on the glass at `base`, along `normal` (3D, model)."""
        tip = base + size * normal
        line(canvas, base, tip, intensity, m, rgb=rgb)
        # head: two short strokes in the plane of the normal and the screen
        view = torch.tensor([0.0, 0.0, 1.0], device=device) @ m[:, :3]
        side = torch.linalg.cross(normal[:3], view)
        side = side / side.norm().clamp_min(1e-6)
        side4 = torch.cat([side, side.new_zeros(1)])
        for sgn in (-1, 1):
            line(
                canvas,
                tip,
                tip - 0.14 * normal + sgn * 0.09 * side4,
                intensity,
                m,
                60,
                rgb,
            )

    def track_normal(i, m):
        """Unit normal of the glass at track sample i, in lifted model coords."""
        n3 = torch.linalg.cross(p_s[i, :3], p_t[i, :3])
        n3 = n3 / n3.norm()
        return torch.cat([n3, n3.new_zeros(1)])

    def render(frame_index):
        t = DURATION * frame_index / (FRAME_COUNT - 1)
        m = camera(t)
        with torch.no_grad():
            # --- glass ------------------------------------------------------------------------
            p, scale, sx, sy, n = project(m, g_x, g_s, g_t)
            view = torch.stack([-p[:, 0], -p[:, 1], DISTANCE - p[:, 2]], 1)
            view = view / view.norm(dim=1, keepdim=True)
            facing = (n * view).sum(1).abs()
            spec = sum(((n * h).sum(1).abs() ** SHININESS) for h in halves)
            depth = (0.75 + 0.25 * p[:, 2]).clamp(0.4, 1.3)
            reveal = float(smoothstep((t - REVEAL[0]) / (REVEAL[1] - REVEAL[0])))
            tint = glass_rgb[None] * (1 - reveal) + g_colour * reveal * 1.1
            weight = GLASS_GAIN * point_area * scale**2 * depth
            body = 0.28 + RIM * (1 - facing) ** 3
            col = weight[:, None] * (
                tint * body[:, None] + SPEC_GAIN * spec[:, None] * spec_rgb
            )

            # --- the ring of light ----------------------------------------------------
            if t > RING[0]:
                sr = ring_s(t)
                d = (g_param[:, 0] - sr + 0.5) % 1.0 - 0.5
                opening = float(smoothstep((t - RING[0]) / RING_OPEN))
                half = 0.15 + (np.pi - 0.15) * opening
                # the angular window follows the light's track, so the ring opens
                # out of the light itself
                idx = (g_param[:, 0] * TABLE).long().clamp(0, TABLE)
                dt = (g_param[:, 1] - theta_table[idx] + np.pi) % (2 * np.pi) - np.pi
                window = torch.sigmoid((half - dt.abs()) * 10)
                ring = torch.exp(-0.5 * (d / 0.0075) ** 2) * window
                ring_gain = 0.6 + 2.0 * opening
                col = col + (weight * ring * ring_gain)[:, None] * light_rgb[None] * 6

            canvas = torch.zeros((HEIGHT, WIDTH, 3), device=device)
            splat(canvas, sx, sy, col)
            glass = blur(canvas, core)

            # --- the light, its trail and its arrow -----------------------------------------
            spark = torch.zeros((HEIGHT, WIDTH, 3), device=device)
            on = 1 - float(smoothstep((t - RING[0]) / 0.6))
            if on > 0:
                sl = light_s(t)
                i = int(round(sl * TABLE))
                memory = 1 - float(smoothstep((t - RING[0]) / 1.4))
                lo = 0
                pts_x = p_x[lo : i + 1]
                normals = torch.linalg.cross(p_s[lo : i + 1, :3], p_t[lo : i + 1, :3])
                normals = normals / normals.norm(dim=1, keepdim=True)
                offset = torch.cat([normals, normals.new_zeros(len(normals), 1)], 1)
                _, tsc, tx, ty, _ = project(m, pts_x + 0.02 * offset)
                age = (sl - torch.arange(lo, i + 1, device=device) / TABLE).clamp_min(0)
                fresh = torch.exp(-age / 0.12)
                glow = 0.9 * memory + 4.0 * fresh * on
                seg = torch.hypot(tx[1:] - tx[:-1], ty[1:] - ty[:-1])
                seg = torch.cat([seg[:1], seg]) if len(seg) else torch.ones_like(tx)
                splat(spark, tx, ty, (glow * seg)[:, None] * light_rgb[None])
                head = p_x[i]
                _, hs, hx, hy, _ = project(m, head[None])
                splat(spark, hx, hy, light_rgb[None] * 260 * on)
                arrow(spark, head, track_normal(i, m), m, 7.0 * on)
                # the arrow it started with, left behind at the start
                ghost = float(smoothstep((t - 0.6) / 0.6)) * on
                if ghost > 0:
                    arrow(
                        spark, p_x[0], track_normal(0, m), m, 3.0 * ghost, rgb=ghost_rgb
                    )
            spark = blur(spark, soft)

            light = glass + spark
            bloom = (
                0.5 * wide_blur(light, 4.0, 2)
                + 0.4 * wide_blur(light, 18.0, 4)
                + 0.35 * wide_blur(light, 70.0, 8)
            )
            image = background + light + bloom

            # --- text ---------------------------------------------------------------------
            a = float(smoothstep((t - LABEL_A[0]) / 0.35)) * (
                1 - float(smoothstep((t - LABEL_A[1]) / 0.4))
            )
            b = float(smoothstep((t - LABEL_B) / 0.45))
            for key, alpha in (("a", a), ("b", b)):
                if alpha > 0.002:
                    mask, shadow = labels[key]
                    image = image * (1 - SHADOW * alpha * shadow) + (
                        alpha * mask * text_rgb
                    )
            image = 1.0 - torch.exp(-EXPOSURE * image)
            fade = 1 - float(smoothstep((t - (DURATION - FADE_OUT)) / FADE_OUT))
            return 255.0 * image * fade

    events = {"s_neck": s_neck, "s_wall": s_wall}
    return render, events


# ======================================================================================
# Sound
# ======================================================================================


def crossing_times(events):
    """
    Times (s, w) at which the light, then the ring of light, passes the place where the
    neck goes through the wall: the light once on its lap (on the neck; its track meets
    the wall's circle on the far side, away from the crossing), then the ring on each
    lap, twice (once on the wall, once on the neck).
    """
    hits = []
    fine = np.linspace(0, LAP, 4000)
    sl = np.array([light_s(t) for t in fine])
    target = events["s_neck"]
    j = np.flatnonzero((sl[:-1] < target) & (sl[1:] >= target))
    hits += [(fine[k], target) for k in j]
    lap = 0
    while True:
        for target in (events["s_wall"], events["s_neck"]):
            when = RING[0] + (lap + target) * RING[1]
            if when < DURATION - 0.6:
                hits.append((when, target))
        lap += 1
        if RING[0] + lap * RING[1] > DURATION:
            break
    return sorted(hits)


def soundtrack(events, rng):
    """
    Ambient, a one-shot in D lydian. A low drone (D) and a glass-harmonica-like pad
    (pad voice, dark, slow attack) hold chords that move with the picture: I while the
    light makes its lap, the chord on the second degree (E major, lydian's bright II)
    as it arrives on the inside, vi under the ring of light, and I with a choir
    ("u") under the 4D reveal, ringing out over the rest. A glassy bell sounds each
    time the light, or the ring, passes the place where the neck goes through the
    wall, pitched by the fourth coordinate w there (high on the wall, w = +1, low on
    the neck); a bell octave marks the departure (softly) and the arrival. settings.audio_rng only humanises
    timing and seeds the reverb. One-shot: circular=False, master(loop=False).
    """
    scale = Scale(62, "lydian")  # D
    track = audio.silence(DURATION)

    def held(midis, start, end, velocity, voice="pad", brightness=0.25):
        for k, midi in enumerate(midis):
            hz = float(audio.midi_to_hz(midi))
            if voice == "pad":
                note = audio.pad(
                    hz,
                    end - start,
                    velocity,
                    attack=1.2,
                    release=2.2,
                    brightness=brightness,
                    detune=5.0,
                )
            else:
                note = audio.choir(
                    hz, end - start, velocity, attack=1.4, release=2.5, vowel="u"
                )
            audio.add(track, note, start + 0.03 * k, circular=False)

    drone = float(audio.midi_to_hz(38))
    audio.add(
        track,
        audio.pad(
            drone, DURATION, 0.3, attack=0.3, release=0.5, brightness=0.1, detune=3.0
        ),
        0.0,
        circular=False,
    )
    sections = (
        (0.0, LAP, 0),  # I
        (LAP, RING[0] + 0.3, 1),  # II: the other side
        (RING[0] + 0.3, REVEAL[0], 5),  # vi
        (REVEAL[0], DURATION, 0),  # I again, with the choir
    )
    for start, end, degree in sections:
        chord = scale.chord(degree, 3, octave=-1)
        held(chord, max(start - 0.2, 0.0), end, 0.42)
    held(scale.chord(0, 3), REVEAL[0], DURATION - 0.4, 0.3, voice="choir")

    for when, s in crossing_times(events):
        w = fourth(np.array([s]), events["s_wall"])[0][0]
        degree = 7 if w > 0 else 2  # wall: the octave; neck: the third
        when += float(rng.normal(0, 0.01))
        note = audio.bell(scale.hz(degree), 0.42, 4.0)
        audio.add(
            track, audio.pan(note, 0.35 if w > 0 else -0.35), when, circular=False
        )
    for k, degree in enumerate((0, 7)):  # the arrival: an octave
        note = audio.bell(scale.hz(degree), 0.5 - 0.1 * k, 5.0)
        audio.add(track, audio.pan(note, 0.15), LAP + 0.12 * k, circular=False)
    # the light sets off: the same octave, softly, from the first frame
    for k, degree in enumerate((7, 0)):
        note = audio.bell(scale.hz(degree), 0.32, 4.0)
        audio.add(track, audio.pan(note, 0.4), 0.05 + 0.25 * k, circular=False)

    track = audio.lowpass(track, 6000.0, circular=False)
    track = audio.delay(track, 0.375, feedback=0.3, wet=0.14, circular=False)
    track = audio.reverb(track, rng, rt60=5.0, wet=0.45, tone=4200.0, circular=False)
    logger.info(f"Soundtrack: D lydian, {len(crossing_times(events))} wall crossings")
    audio.fade(track, 0.0, 0.8)  # with the picture's fade to black
    return audio.master(track, loop=False)


def generate(settings: ImageProcessingSettings = None):
    """
    A Klein bottle in glass, a one-shot. Seed 0 is the posted render (the seed only
    places the glass's sample points; the picture is the same for any seed).

    The surface is a tube of circles X(s, θ) = c(s) + r(s)(cos θ e(φ(s)) + sin θ ẑ),
    with centre c and radius r a periodic cubic spline through hand-placed keyframes
    (bulb, neck rising, arching over and down, through the bulb's wall, down the axis,
    then a lip that turns inside out back to the bulb) and e(φ) = (cos φ, sin φ, 0)
    perpendicular to the centre line in the neck, fixed at φ = π from the lip on. At
    s = 1 the circle is the s = 0 circle reflected, θ -> π - θ: an orientation-
    reversing gluing, so the surface is a Klein bottle. It is lifted to R^4 by
    w = cos 2π(s - s_wall), which is +1 on the wall where the neck crosses and about
    -0.9 on the neck there, so the lift is an embedding.

    Glass: 2.4 M points sampled by area (once, from settings.rng), each splatted with
    weight area x projected scale^2, which makes an additive translucent sheet whose
    brightness grows as 1/cos at grazing angles; plus a Fresnel-like rim (1-|n.v|)^3,
    two-sided Blinn speculars from two lights and a depth falloff, then a three-scale
    bloom and an exponential tone map. Normals come from analytic tangents X_s, X_θ,
    carried through the 4D rotation.

    Time drives everything in closed form: the light runs one lap of the closed loop
    θ(s) (0 on the bulb, π after the neck), s = sin(πt/2LAP), carrying the normal
    X_s × X_θ, which comes back reversed (out at the start, in after the lap); at
    RING[0] it opens into the whole circle s = const, which sweeps the tube once every
    RING[1] s; from REVEAL the glass takes the colour of w, and over TURN the bottle
    turns by ALPHA_MAX in the (z, w) plane, so the crossing slides along the wall.
    The camera yaws slowly from frame 0. GPU (torch), frames on GPU_WORKERS threads.
    """
    settings = settings or ImageProcessingSettings(1)
    device = select_device()
    render, events = build_renderer(settings.rng, device)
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
    track = soundtrack(events, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


if __name__ == "__main__":
    generate()
