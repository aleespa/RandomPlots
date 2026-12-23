"""
A New Road That Makes Traffic Worse

4,000 drivers cross a small road network every morning. Two routes, each a fast road that
clogs up (T/100 minutes when T cars use it) and a slow road that never does (45 minutes).
The traffic splits evenly and every trip takes 20 + 45 = 65 minutes.

Now open a free shortcut between the two routes. Each driver who takes it saves time, so
everyone does, and both fast roads jam: every trip now takes 40 + 40 = 80 minutes.
Switching back would cost 40 + 45 = 85, so nobody does. Close the shortcut and everyone
is home 15 minutes sooner. This is Braess's paradox (1968): when every driver picks the
best route for themselves, adding a road to a network can slow all of them down.

Listen: a slow electric piano over a soft pad. A note rings for every 500 drivers who
switch, and the chord darkens while the roads jam and opens up when the shortcut closes.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#braessparadox #gametheory #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
from loguru import logger

from common import audio
from common.image_processing import ImageProcessingSettings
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
HOOK = "A free shortcut that makes everyone slower"
HOOK_Y = 250
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 5.36  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)
WORKERS = 6  # the machine is shared

# --- The network (the classic example) -------------------------------------------
DRIVERS = 4000
FIXED = 45.0  # minutes on a slow road, however many cars use it
PER_CAR = 100.0  # a fast road takes T / PER_CAR minutes with T cars on it

# --- Timeline (s) -----------------------------------------------------------------
BRIDGE_GROW = (1.5, 2.4)  # the shortcut is built from A to B
SWITCH = (2.5, 5.1)  # drivers move onto the shortcut: 0 -> 4000
RETURN = (9.2, 11.4)  # the shortcut closes, they spread back out
BRIDGE_FADE = (9.5, 11.7)
FADE_OUT = 0.4  # s to black at the very end
CAPTIONS_T = ((3.05, 5.55), (5.75, 8.95), (9.15, 11.35), (11.55, DURATION))
BADGE_T = (5.0, 9.1)  # the "+15" next to the clock

# --- Layout (px) ------------------------------------------------------------------
NODES = {
    "S": (540.0, 730.0),
    "A": (175.0, 1030.0),
    "B": (905.0, 1030.0),
    "E": (540.0, 1330.0),
}
EDGES = ("SA", "AE", "SB", "BE", "AB")  # AB is the shortcut
VARIABLE = ("SA", "BE")  # the fast roads that clog up
NODE_R = 44.0
TUBE_R = 20.0
LANE = 0.38  # lateral spread of the cars, as a fraction of the tube radius
CLOCK_Y = 450  # top of the big minutes readout
CLOCK_LABEL_Y = 585
CAPTION_Y = 262
LEGEND_Y = 1480

# --- Motion -----------------------------------------------------------------------
SECONDS_PER_MINUTE = 0.045  # screen seconds per simulated minute of driving
BRIDGE_TAU = 0.5  # screen seconds to cross the free shortcut
CARS_PER_SECOND = 10.0  # cars entering a road per screen second, per 1000 drivers
TRAIL = 0.035  # s of motion each car's light streak covers
GRID_DT = 1 / 1200  # s, the time grid of the traffic tables
WARMUP = 8.0  # s of traffic before frame 0, so the roads are already full

# --- Look: dark glass -------------------------------------------------------------
BG = np.array([0.008, 0.010, 0.020])
BG_GLOW = np.array([0.020, 0.026, 0.055])
GLASS_BODY = np.array([0.030, 0.040, 0.065])
RIM = np.array([0.50, 0.66, 1.00])
SPECULAR = np.array([0.95, 0.97, 1.00])
TOP_CAR = np.array([1.00, 0.72, 0.30])  # gold: start -> A -> end
BOTTOM_CAR = np.array([0.35, 0.85, 1.00])  # cyan: start -> B -> end
ZIG_CAR = np.array([1.00, 0.28, 0.48])  # rose: start -> A -> B -> end
CAR_GAIN = 2.4
JAM = np.array([1.00, 0.26, 0.10])  # core glow of a clogged fast road
TEXT = np.array([1.00, 0.95, 0.88]) * 3.2
LABEL = np.array([0.80, 0.86, 1.00]) * 2.0
COOL = np.array([0.80, 0.93, 1.00]) * 3.2  # clock at 65 min
HOT = np.array([1.00, 0.33, 0.26]) * 3.2  # clock at 80 min
EXPOSURE = 1.15

# --- Sound ------------------------------------------------------------------------
# Pad chords (start s, MIDI voicing, brightness): D minor 9 while traffic flows,
# B-flat as the shortcut fills, a suspended A while everyone is stuck at 80, G minor 9
# as it closes, D major 9 when everyone is home 15 minutes sooner.
CHORDS = (
    (0.0, (50, 57, 60, 64, 65), 0.30),
    (2.5, (46, 53, 57, 62, 65), 0.38),
    (5.1, (45, 52, 62, 64, 69), 0.55),
    (9.2, (43, 50, 58, 65, 69), 0.40),
    (11.4, (50, 57, 62, 66, 69), 0.32),
)
DORIAN = (62, 64, 65, 67, 69, 71, 72, 74, 76, 77, 79)  # D dorian from D4
SWITCH_STEP = 500  # a note for every 500 drivers who switch


def shortcut_drivers(t):
    """Drivers on start -> A -> B -> end at time t (s), 0 .. DRIVERS."""
    t = np.asarray(t, float)
    up = smoothstep((t - SWITCH[0]) / (SWITCH[1] - SWITCH[0]))
    down = smoothstep((t - RETURN[0]) / (RETURN[1] - RETURN[0]))
    return DRIVERS * (up - down)


def loads(s):
    """Cars on each road when s drivers take the shortcut and the rest split evenly."""
    side = (DRIVERS - s) / 2
    return {"SA": side + s, "AE": side, "SB": side, "BE": side + s, "AB": s}


def average_trip(s):
    """Mean trip in minutes: the two outer routes take T/100 + 45, the zigzag 2 T/100."""
    load = loads(s)
    outer = load["SA"] / PER_CAR + FIXED
    zigzag = (load["SA"] + load["BE"]) / PER_CAR
    return ((DRIVERS - s) * outer + s * zigzag) / DRIVERS


def bridge_opacity(t):
    grow = smoothstep((t - BRIDGE_GROW[0]) / (BRIDGE_GROW[1] - BRIDGE_GROW[0]))
    fade = smoothstep((t - BRIDGE_FADE[0]) / (BRIDGE_FADE[1] - BRIDGE_FADE[0]))
    return float(np.ceil(grow) * (1 - fade)), float(grow)


def edge_ends(name):
    """Start and end point (px) of a road, between the rims of its two nodes."""
    p, q = np.array(NODES[name[0]]), np.array(NODES[name[1]])
    d = (q - p) / np.linalg.norm(q - p)
    return p + NODE_R * d, q - NODE_R * d


def traffic_tables(rng):
    """
    Per road, on a fine time grid: cumulative cars entered N(t) and cumulative progress
    Psi(t) = integral of 1 / (crossing time). A car that entered at t0 is at fraction
    Psi(t) - Psi(t0) along the road, so every frame is a lookup, never a simulation.
    """
    grid = np.arange(-WARMUP, DURATION + 0.5, GRID_DT)
    s = shortcut_drivers(grid)
    load = loads(s)
    tables = {}
    for name in EDGES:
        rate = CARS_PER_SECOND * load[name] / 1000
        if name == "AB":
            tau = np.full_like(grid, BRIDGE_TAU)
        elif name in VARIABLE:
            tau = SECONDS_PER_MINUTE * load[name] / PER_CAR
        else:
            tau = np.full_like(grid, SECONDS_PER_MINUTE * FIXED)
        tau = np.maximum(tau, 0.2)  # an empty fast road still takes a moment
        n = np.concatenate([[0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * GRID_DT)])
        n += 1e-7 * np.arange(len(grid))  # strictly increasing, so it inverts
        psi = np.concatenate([[0], np.cumsum(0.5 * (1 / tau[1:] + 1 / tau[:-1]))])
        psi *= GRID_DT
        # route mix of the cars entering a shared fast road: the share that will zigzag
        if name in VARIABLE:
            zig = np.where(load[name] > 0, s / np.maximum(load[name], 1e-9), 0)
        else:
            zig = np.full_like(grid, 1.0 if name == "AB" else 0.0)
        count = int(n[-1]) + 4
        tables[name] = dict(
            n=n,
            psi=psi,
            zig=zig,
            hue=rng.random(count),  # a fixed draw per car: its route
            lane=rng.uniform(-1, 1, count),  # and its lane
        )
    return grid, tables


def cars_on(name, t, grid, table):
    """Fractions along the road (now and TRAIL s ago), lanes, colours of its cars."""
    psi, n = table["psi"], table["n"]
    psi_now = np.interp(t, grid, psi)
    t_first = np.interp(psi_now - 1, psi, grid)
    j0 = int(np.ceil(np.interp(t_first, grid, n)))
    j1 = int(np.floor(np.interp(t, grid, n)))
    if j1 < j0:
        return None
    j = np.arange(j0, j1 + 1)
    t0 = np.interp(j, n, grid)
    psi0 = np.interp(t0, grid, psi)
    p = np.clip(psi_now - psi0, 0, 1)
    p_prev = np.clip(np.interp(t - TRAIL, grid, psi) - psi0, 0, 1)
    zig = table["hue"][j] < np.interp(t0, grid, table["zig"])
    if name in ("SA", "AE"):
        base = TOP_CAR
    elif name in ("SB", "BE"):
        base = BOTTOM_CAR
    else:
        base = ZIG_CAR
    colour = np.where(zig[:, None], ZIG_CAR[None], base[None])
    return p, p_prev, table["lane"][j], colour


def tube(p, q, radius):
    """
    A glass tube from p to q: bounding box, and per pixel in it the signed distance
    across the axis in radii (u) and the fraction along it (a).
    """
    x0 = int(max(min(p[0], q[0]) - radius - 12, 0))
    x1 = int(min(max(p[0], q[0]) + radius + 12, WIDTH))
    y0 = int(max(min(p[1], q[1]) - radius - 12, 0))
    y1 = int(min(max(p[1], q[1]) + radius + 12, HEIGHT))
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    d = (q - p) / np.linalg.norm(q - p)
    normal = np.array([-d[1], d[0]])
    if normal[1] > 0 or (normal[1] == 0 and normal[0] > 0):
        normal = -normal  # u > 0 is the upper (lit) side
    rx, ry = xx - p[0], yy - p[1]
    length = np.linalg.norm(q - p)
    a = (rx * d[0] + ry * d[1]) / length
    u = (rx * normal[0] + ry * normal[1]) / radius
    return (y0, y1, x0, x1), u, a, normal


def glass_tube(u, a, radius):
    """Shaded glass (RGB) and the soft core (for the jam glow) of a tube."""
    along = np.clip(np.minimum(a, 1 - a) * 400, 0, 1)[..., None]
    inside = np.clip((1 - np.abs(u)) * radius / 1.2, 0, 1)[..., None] * along
    au = np.abs(u)[..., None]
    rim = inside * au**9 * RIM * 0.85
    halo = np.exp(-(((au - 1) * radius / 3.0) ** 2)) * RIM * 0.10 * along
    spec = inside * np.exp(-(((u[..., None] - 0.52) / 0.13) ** 2)) * SPECULAR * 0.42
    back = inside * np.exp(-(((u[..., None] + 0.72) / 0.10) ** 2)) * RIM * 0.10
    body = inside * GLASS_BODY
    core = (inside * np.exp(-((u[..., None] / 0.45) ** 2)))[..., 0]
    return body + rim + halo + spec + back, inside[..., 0], core


def glass_sphere(radius, tint):
    """A glass node (RGB) and its coverage, lit from the upper left."""
    size = int(radius * 2 + 40)
    c = size / 2
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    x, y = (xx - c) / radius, (yy - c) / radius
    r = np.sqrt(x * x + y * y)
    cover = np.clip((1 - r) * radius / 1.2, 0, 1)
    z = np.sqrt(np.clip(1 - r * r, 0, 1))
    light = np.array([-0.45, -0.6, 0.66])
    light /= np.linalg.norm(light)
    half = light + np.array([0, 0, 1.0])
    half /= np.linalg.norm(half)
    ndoth = np.clip(x * half[0] + y * half[1] + z * half[2], 0, 1)
    spec = ndoth**70 * 1.6
    fresnel = (1 - z) ** 3
    inner = tint * (0.10 + 0.25 * z**2)[..., None]
    colour = (
        GLASS_BODY[None, None] * 1.2
        + inner
        + fresnel[..., None] * RIM * 0.9
        + spec[..., None] * SPECULAR
    )
    glow = np.exp(-(((r - 1) * radius / 9.0) ** 2)) * (r > 0.9)
    colour = colour * cover[..., None] + glow[..., None] * tint * 0.25
    return colour.astype(np.float32), cover.astype(np.float32)


def text(tex, size):
    """A LaTeX mask and its soft dark halo (padded by 24 px on every side)."""
    mask = latex_mask(tex, size)
    halo = cv2.GaussianBlur(np.pad(mask, 24), (0, 0), 10)
    return mask, np.clip(halo * 2.6, 0, 1)


def put(image, entry, x, y, colour, alpha, anchor="centre"):
    """Composite a text entry (mask, halo) at top (x, y): darken under it, then ink."""
    if alpha <= 0.003:
        return
    mask, halo = entry
    if anchor == "right":
        x, anchor = x - mask.shape[1], "left"
    if anchor == "centre":
        blit_mask(image, halo, x, y - 24, (0, 0, 0), 0.85 * alpha, "centre")
    else:
        blit_mask(image, halo, x - 24, y - 24, (0, 0, 0), 0.85 * alpha)
    blit_mask(image, mask, x, y, colour, alpha, anchor)


def window(t, start, end, ramp=0.3):
    return float(
        smoothstep((t - start) / ramp) * (1 - smoothstep((t - end + ramp) / ramp))
    )


def generate(settings: ImageProcessingSettings = None):
    """
    Braess's paradox on the textbook network, as a one-shot. 4000 drivers go from S to
    E either S -> A -> E or S -> B -> E; S->A and B->E take T/100 min with T cars on
    them, A->E and S->B take 45 min. Without the A->B shortcut the equilibrium is
    2000/2000, 20 + 45 = 65 min each. With a 0-min A->B road the zigzag S->A->B->E is
    always strictly faster (40 + s/100 < 65 + s/200 for every s < 4000 on it), so all
    4000 take it: 40 + 0 + 40 = 80 min, and deviating costs 40 + 45 = 85, a Nash
    equilibrium 15 min worse for everyone.

    Time: s(t), the drivers on the shortcut, is DRIVERS * (smoothstep up over SWITCH -
    smoothstep down over RETURN); the clock shows the mean trip
    ((4000 - s)(65 + s/200) + s(40 + s/100)) / 4000, rounded (it dips to 64.7 at
    s = 500, then rises to 80). Cars: each road's entry rate is CARS_PER_SECOND per 1000
    cars on it and its crossing time SECONDS_PER_MINUTE x its minutes (the shortcut
    BRIDGE_TAU), so a clogged road is both slower and denser (Little's law). Tables of
    cumulative entries N(t) and progress Psi(t) = int dt / tau on a 1/1200 s grid from
    -WARMUP s make every frame a lookup: car j entered at N^-1(j) and sits at
    Psi(t) - Psi(t0). Each car's route (colour) and lane are fixed draws from
    settings.rng, compared with the zigzag share at its entry time, so nothing flickers.

    Render: a static base (background glow, glass tubes with fresnel rims, a specular
    stripe and a back reflection; glass spheres with Blinn-Phong highlights), the
    growing/fading shortcut tube, a jam glow in the fast roads' cores proportional to
    (T / 4000)^2, cars as light streaks over TRAIL s (cv2 anti-aliased lines, sub-pixel),
    a two-scale bloom from a quarter-size copy, LaTeX text over soft dark halos, and a
    1 - exp(-x) tone map; render_frames on WORKERS threads. The posted video is
    `--seed 0` (frames and soundtrack, default audio seed).
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng
    grid, tables = traffic_tables(rng)

    # --- Static base --------------------------------------------------------------
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    glow = np.exp(-(((xx - 540) / 520) ** 2) - ((yy - 1030) / 640) ** 2)
    base = (BG[None, None] + glow[..., None] * BG_GLOW[None, None]).astype(np.float32)
    del yy, xx, glow
    geometry = {}
    for name in EDGES:
        p, q = np.array(NODES[name[0]]), np.array(NODES[name[1]])
        box, u, a, normal = tube(p, q, TUBE_R)
        colour, inside, core = glass_tube(u, a, TUBE_R)
        rim = NODE_R / np.linalg.norm(q - p)  # keep the glow out of the glass nodes
        core = core * np.clip((np.minimum(a - rim, 1 - rim - a)) * 30, 0, 1)
        geometry[name] = dict(box=box, colour=colour, inside=inside, core=core, a=a)
        if name != "AB":
            y0, y1, x0, x1 = box
            base[y0:y1, x0:x1] = base[y0:y1, x0:x1] * (1 - 0.6 * inside[..., None])
            base[y0:y1, x0:x1] += colour
    node_art = {}
    for name, (x, y) in NODES.items():
        tint = (
            np.array([1.0, 0.92, 0.80]) if name in "SE" else np.array([0.6, 0.75, 1.0])
        )
        node_art[name] = glass_sphere(NODE_R, tint)

    def composite_nodes(image):
        for name, (x, y) in NODES.items():
            colour, cover = node_art[name]
            h = colour.shape[0]
            x0, y0 = int(x - h / 2), int(y - h / 2)
            region = image[y0 : y0 + h, x0 : x0 + h]
            region *= 1 - 0.85 * cover[..., None]
            region += colour

    # --- Text, built once ---------------------------------------------------------
    clock = {v: text(rf"${v}\ \mathrm{{min}}$", 128) for v in range(60, 90)}
    clock_label = text(r"$\mathrm{average\ trip}$", 54)
    badge = text(r"$+15$", 84)
    cost = {
        "fast": text(r"$T/100\ \mathrm{min}$", 56),
        "slow": text(r"$45\ \mathrm{min}$", 58),
        "free": text(r"$0\ \mathrm{min}$", 58),
    }
    legend = text(r"$T = \mathrm{cars\ on\ that\ road{,}\ 4000\ in\ all}$", 52)
    ends = {
        "S": text(r"$\mathrm{start}$", 58),
        "E": text(r"$\mathrm{end}$", 58),
    }
    captions = [
        [
            text(r"$\mathrm{a\ free\ shortcut\ opens{,}}$", 56),
            text(r"$\mathrm{so\ every\ driver\ takes\ it}$", 56),
        ],
        [
            text(r"$\mathrm{switch\ back?}\ \ 40 + 45 = 85$", 56),
            text(r"$\mathrm{so\ everyone\ is\ stuck\ at\ 80}$", 56),
        ],
        [text(r"$\mathrm{now\ close\ the\ shortcut}$", 56)],
        [
            text(r"$\mathrm{every\ trip\ is\ 15\ min\ faster}$", 56),
            text(r"$\mathrm{Braess\text{'}s\ paradox{,}\ 1968}$", 54),
        ],
    ]
    # cost labels beside their roads: (x, top, anchor), clear of the tubes and of
    # Instagram's buttons down the right edge
    label_at = {
        "SA": (400, 770, "right"),
        "SB": (680, 770, "left"),
        "AE": (400, 1250, "right"),
        "BE": (680, 1250, "left"),
    }

    def render(frame):
        t = DURATION * frame / (FRAME_COUNT - 1)
        s = float(shortcut_drivers(t))
        load = loads(s)
        bridge, grow = bridge_opacity(t)
        image = base.copy()
        emissive = np.zeros_like(image)

        # the shortcut, built from A towards B, later fading
        if bridge > 0:
            g = geometry["AB"]
            y0, y1, x0, x1 = g["box"]
            front = np.clip((grow * 1.02 - g["a"]) * 60, 0, 1)[..., None] * bridge
            region = image[y0:y1, x0:x1]
            region *= 1 - 0.6 * g["inside"][..., None] * front
            region += g["colour"] * front
            if grow < 1:  # a bright tip where it is being built
                tip = np.exp(-(((g["a"] - grow) * 730 / 14) ** 2))[..., None]
                emissive[y0:y1, x0:x1] += tip * g["inside"][..., None] * RIM * 1.5
        composite_nodes(image)  # the nodes go over the tubes

        # jam glow in the fast roads, a faint glow in the others
        for name in EDGES:
            g = geometry[name]
            y0, y1, x0, x1 = g["box"]
            share = load[name] / DRIVERS
            if name in VARIABLE:
                level = 0.15 * share + 0.85 * share**2
                tone = JAM
            else:
                level = 0.25 * share
                tone = TOP_CAR if name == "AE" else BOTTOM_CAR
                if name == "AB":
                    tone, level = ZIG_CAR, 0.3 * share * bridge
            if level > 0.002:
                emissive[y0:y1, x0:x1] += g["core"][..., None] * tone * (0.5 * level)

        # the cars: short light streaks along their roads
        for name in EDGES:
            cars = cars_on(name, t, grid, tables[name])
            if cars is None:
                continue
            p, p_prev, lane, colour = cars
            gain = bridge if name == "AB" else 1.0
            if gain <= 0:
                continue
            a, b = edge_ends(name)
            d = (b - a) / np.linalg.norm(b - a)
            normal = np.array([-d[1], d[0]])
            offset = (LANE * TUBE_R * lane)[:, None] * normal[None]
            head = a[None] + p[:, None] * (b - a)[None] + offset
            tail = a[None] + p_prev[:, None] * (b - a)[None] + offset
            fade = smoothstep(p / 0.05) * smoothstep((1 - p) / 0.05) * gain
            for k in range(len(p)):
                if fade[k] < 0.01:
                    continue
                c = tuple(float(v) for v in colour[k] * CAR_GAIN * fade[k])
                h0 = (int(head[k, 0] * 8), int(head[k, 1] * 8))
                t0 = (int(tail[k, 0] * 8), int(tail[k, 1] * 8))
                cv2.line(emissive, t0, h0, c, 5, cv2.LINE_AA, 3)
                core = tuple(min(v * 0.9 + 0.8 * fade[k], 3.0) for v in c)
                cv2.circle(emissive, h0, 16, core, -1, cv2.LINE_AA, 3)

        small = cv2.resize(
            emissive, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA
        )
        bloom = 0.9 * cv2.GaussianBlur(small, (0, 0), 2.0) + 0.6 * cv2.GaussianBlur(
            small, (0, 0), 9.0
        )
        image += emissive + cv2.resize(
            bloom, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR
        )

        # --- text -------------------------------------------------------------------
        avg = average_trip(s)
        heat = float(np.clip((avg - 65) / 15, 0, 1))
        put(
            image, clock[int(round(avg))], 540, CLOCK_Y, COOL + (HOT - COOL) * heat, 1.0
        )
        put(image, clock_label, 540, CLOCK_LABEL_Y, LABEL, 1.0)
        badge_alpha = window(t, *BADGE_T, ramp=0.25)
        put(image, badge, 800, CLOCK_Y + 4, HOT, badge_alpha, anchor="left")
        for name, kind in (
            ("SA", "fast"),
            ("BE", "fast"),
            ("AE", "slow"),
            ("SB", "slow"),
        ):
            x, y, anchor = label_at[name]
            put(image, cost[kind], x, y, LABEL, 1.0, anchor)
        if bridge > 0:
            put(image, cost["free"], 540, 950, ZIG_CAR * 2.6, bridge * grow)
        sx, sy = NODES["S"]
        put(image, ends["S"], int(sx) - 70, int(sy) - 30, LABEL, 1.0, "right")
        ex, ey = NODES["E"]
        put(image, ends["E"], int(ex), int(ey + NODE_R) + 14, LABEL, 1.0)
        put(image, legend, 540, LEGEND_Y, LABEL * 0.9, 1.0)
        for (start, end), lines in zip(CAPTIONS_T, captions):
            alpha = window(t, start, end + (0.0 if end < DURATION else 1.0))
            y = CAPTION_Y
            for entry in lines:
                put(image, entry, 540, y, TEXT, alpha)
                y += 78

        image = 1.0 - np.exp(-EXPOSURE * np.maximum(image, 0))
        fade = 1 - float(smoothstep((t - (DURATION - FADE_OUT)) / FADE_OUT))
        return 255.0 * image * fade

    logger.info(
        f"Braess: {average_trip(0):.0f} min without the shortcut, "
        f"{average_trip(DRIVERS):.0f} min with it"
    )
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
    track = soundtrack(settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(rng):
    """
    Lo-fi keys, ambient: a soft pad bed through CHORDS (brighter while the roads jam) and
    sparse Rhodes accents computed from s(t). Before the shortcut, a slow left/right
    pulse (one note per route). A rising D-dorian note each time another SWITCH_STEP
    drivers move onto the shortcut (panned along the zigzag), a low octave when the
    clock reaches 80, a falling line as they move back, and a rolled D major 9 when the
    clock is home at 65. settings.audio_rng humanises timing and touch and seeds the
    reverb. One-shot: circular=False everywhere, master(loop=False).
    """
    track = audio.silence(DURATION)

    def key(midi, when, velocity, position, length=3.0):
        when = max(when + float(rng.normal(0, 0.006)), 0.0)
        velocity = float(np.clip(velocity + rng.normal(0, 0.02), 0.05, 0.9))
        note = audio.rhodes(float(audio.midi_to_hz(midi)), round(velocity, 2), length)
        audio.add(track, audio.pan(note, position), when, circular=False)

    # the bed
    starts = [c[0] for c in CHORDS] + [DURATION + 1.0]
    for i, (start, voicing, bright) in enumerate(CHORDS):
        hold = starts[i + 1] - start + 0.6
        for k, midi in enumerate(voicing):
            note = audio.pad(
                float(audio.midi_to_hz(midi)),
                hold,
                velocity=0.30 if k else 0.36,
                attack=0.25 if i == 0 else 1.0,
                release=1.6,
                brightness=bright,
            )
            audio.add(track, note, max(start - 0.5, 0.0) if i else 0.0, circular=False)

    # before the shortcut: one note per route, left then right
    for when, midi, position in ((0.05, 62, -0.5), (0.85, 69, 0.5), (1.65, 65, -0.4)):
        key(midi, when, 0.34, position)
    key(74, BRIDGE_GROW[1] - 0.05, 0.3, 0.0, 4.0)  # the shortcut is open

    # every SWITCH_STEP drivers crossing over (onsets from s(t), sampled finely)
    times = np.linspace(0, DURATION, 60001)
    s = shortcut_drivers(times)
    steps = np.floor(s / SWITCH_STEP + 1e-9)
    change = np.flatnonzero(np.diff(steps) != 0)
    for i in change:
        level = int(max(steps[i], steps[i + 1]))
        rising = steps[i + 1] > steps[i]
        if level <= 0 or level * SWITCH_STEP >= DRIVERS + 1:
            continue
        degree = level - 1 if rising else level - 2
        position = -0.6 + 1.2 * (level / (DRIVERS / SWITCH_STEP))
        key(DORIAN[max(degree, 0) + 1], times[i], 0.30 if rising else 0.26, position)
    key(45, SWITCH[1], 0.42, 0.0, 5.0)  # stuck at 80: a low A
    key(57, SWITCH[1] + 0.02, 0.3, 0.0, 5.0)
    key(69, 5.85, 0.24, 0.3, 3.0)  # "switch back? 85"
    key(67, 6.45, 0.22, -0.3, 3.0)
    for i, midi in enumerate((50, 57, 62, 66, 69, 76)):  # home: rolled D major 9
        key(midi, RETURN[1] + 0.07 * i, 0.34 - 0.02 * i, -0.3 + 0.12 * i, 5.0)

    track = audio.lowpass(track, 4200.0, circular=False)
    track = audio.delay(track, 0.42, feedback=0.3, wet=0.14, circular=False)
    track = audio.reverb(track, rng, rt60=3.6, wet=0.38, tone=3200.0, circular=False)
    logger.info("Soundtrack: Rhodes over a pad, D dorian -> D major")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
