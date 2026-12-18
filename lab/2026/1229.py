"""
Six Degrees of Separation

A glass globe of 1,600 people, each holding hands with the six people next to them.
One person starts a handshake chain and it spreads like fire, one handshake at a
time. Neighbours only, it takes 33 handshakes to reach everyone. Then 120 random
long-distance friendships are added, fewer than 1 link in 40, and the same wave
leaps across the globe and reaches all 1,600 in about 12.

This is the small-world network of Watts and Strogatz (1998), and it explains the
six degrees of separation. If you only knew your neighbours, the distance between
two people would grow like √N: about 40,000 handshakes across 8 billion people.
A few random long links make it grow like ln N instead, and the whole planet
shrinks to about six, as Stanley Milgram's chain letters found in 1967.

Listen: a warm pad holds the room; a felt piano climbs four notes as the wave
reaches a quarter, half, three quarters and all of the people. Slow at first,
then the same four notes in a rush.

Made with Python, NumPy, SciPy & PyTorch. Sound synthesized in NumPy.
#sixdegreesofseparation #networkscience #mathart #generativeart #randomplots
"""

import gc

import numpy as np
import torch
from loguru import logger
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import ConvexHull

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
HOOK = "Why is everyone six handshakes away?"
HOOK_Y = 236
HOOK_COLOUR = "#f7e6c4"

DURATION = 15.0  # seconds, one-shot
FRAME_COUNT = frame_count(DURATION)

# --- The network --------------------------------------------------------------------
N_PEOPLE = 1600  # nodes on the unit sphere (Fibonacci lattice)
N_LINKS = 120  # random long-range links added (Newman-Watts small world)
MIN_ANGLE = 0.35  # rad: a long link joins people at least this far apart

# --- Timeline (s) -------------------------------------------------------------------
HOP = 0.1  # one handshake: the wave crosses one link in this long
WAVE_STARTS = (-0.05, 4.15, 6.85, 8.95, 11.05)  # wave 0: neighbours only; then +links
FADE_OUT_LIT = (3.45, 3.95)  # the first wave's light dies down
LINKS_GROW = (3.5, 4.15)  # the long links are drawn, from both ends
ROW_B_IN = (3.55, 4.05)  # "+ 120 random links" counter
COUNTERS_OUT = (6.3, 6.7)  # the counters fade out ...
LAWS_IN = (6.75, 7.25)  # ... and the two scaling laws fade in
EARTH_IN = (9.9, 10.5)  # the planet-sized numbers
FADE = 0.35  # s: fade to the background at the end

# --- Camera -------------------------------------------------------------------------
CX, CY = WIDTH / 2, 1075.0  # globe centre on screen
R_PX = 400.0  # silhouette radius of the globe, px
DISTANCE = 4.2  # camera distance in globe radii (mild perspective)
YAW_RATE = 15.0  # degrees per second about the globe's axis
PITCH = (24.0, -12.0)  # degrees: the view tilts from above to below the equator
LIFT = 1.004  # the network floats this far above the glass
MIRROR_Y = 1560  # px: the dark mirror's surface, below the globe
MIRROR_GAIN = 0.22

# --- Look: amber light in dark glass ------------------------------------------------
BG_CENTRE, BG_EDGE = (0.030, 0.019, 0.011), (0.004, 0.003, 0.002)  # linear RGB
EMBER = np.array([0.55, 0.20, 0.06])  # dormant links and people
AMBER = np.array([1.00, 0.56, 0.17])  # reached
GOLD = np.array([1.00, 0.78, 0.38])  # the long links
FLASH = np.array([1.00, 0.90, 0.72])  # the wave front
RIM = np.array([1.00, 0.55, 0.18])  # Fresnel rim of the glass
TEXT = np.array([1.55, 1.30, 0.98])  # linear, tone-mapped to warm white
TEXT_DIM = np.array([0.80, 0.62, 0.42])
EXPOSURE = 1.15
LINE_GAIN = 0.55  # brightness per px of link
NODE_GAIN = 2.2
BACK_GAIN = 0.28  # what shows through the glass from the far side

# --- Text (px) ----------------------------------------------------------------------
ROW_A_Y, ROW_B_Y = 410, 482  # the two counters (and later the two laws)
EARTH_Y = 250  # where the hook was
TEXT_SIZE = 48
GAP, NUMBER_HALF = 22, 40  # px: around the counters' numbers (half a number's box)

# --- Sound --------------------------------------------------------------------------
ROOTS = (48, 50, 52)  # C3, D3, E3: low-mid, warm
MOTIF = (0, 2, 4, 7)  # piano: a quarter, half, three quarters, everyone


def sphere_points(n):
    """n nearly evenly spaced unit vectors (the Fibonacci / golden-angle lattice)."""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    theta = np.pi * (1 + 5**0.5) * i
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(theta), r * np.sin(theta), z], 1)


def neighbour_links(points):
    """The geodesic triangulation of points on the sphere (its convex hull): every
    person linked to their ~6 nearest neighbours, as sorted index pairs."""
    links = set()
    for a, b, c in ConvexHull(points).simplices:
        for u, v in ((a, b), (b, c), (a, c)):
            links.add((min(u, v), max(u, v)))
    return np.array(sorted(links))


def long_links(points, existing, rng):
    """N_LINKS random pairs of people at least MIN_ANGLE apart, not already linked."""
    taken = {tuple(e) for e in existing}
    out = []
    while len(out) < N_LINKS:
        a, b = (int(v) for v in rng.integers(0, len(points), 2))
        pair = (min(a, b), max(a, b))
        angle = np.arccos(np.clip(points[a] @ points[b], -1, 1))
        if a != b and angle >= MIN_ANGLE and pair not in taken:
            taken.add(pair)
            out.append(pair)
    return np.array(out)


def hops(n, links, source):
    """Handshakes from `source` to everyone (breadth-first search)."""
    graph = coo_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])), shape=(n, n))
    return shortest_path(graph, directed=False, unweighted=True, indices=source)


def rotation(s):
    """Globe -> camera rotation at time s: spin about the globe's axis, then tilt.
    Camera coordinates: x right, y up, z towards the viewer."""
    yaw = np.radians(-90.0 + YAW_RATE * s)
    pitch = np.radians(PITCH[0] + (PITCH[1] - PITCH[0]) * smoothstep(s / DURATION))
    spin = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    )
    # globe z (axis) -> camera y (up), then tilt the top towards the viewer
    upright = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    c, s_ = np.cos(pitch), np.sin(pitch)
    tilt = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
    return tilt @ upright @ spin


def facing(points, s):
    """How directly each point faces the camera at time s (cosine)."""
    return (points @ rotation(s).T)[:, 2]


def paths(points, pairs, arc):
    """
    Sample points along links, densely enough for splatting (<= ~0.75 px apart at
    the front of the globe). Neighbour links follow the sphere (great-circle arcs a
    hair above the glass); long links rise off it like flight paths, higher the
    farther they go. Returns (positions, tangents * spacing, link index, u in 0..1).
    """
    a, b = points[pairs[:, 0]], points[pairs[:, 1]]
    omega = np.arccos(np.clip((a * b).sum(1), -1, 1))
    height = 0.05 + 0.17 * omega / np.pi if arc else np.zeros_like(omega)
    scale = R_PX * np.sqrt(DISTANCE**2 - 1) / (DISTANCE - 1)  # px per unit, front
    length = omega * (1 + 2.2 * height)
    count = np.maximum(4, np.ceil(length * scale / 0.7)).astype(int)
    link = np.repeat(np.arange(len(pairs)), count)
    first = np.repeat(np.cumsum(count) - count, count)
    u = (np.arange(len(link)) - first + 0.5) / count[link]

    def at(u):
        w = omega[link]
        sin_w = np.sin(w)
        p = (
            np.sin((1 - u) * w)[:, None] * a[link] + np.sin(u * w)[:, None] * b[link]
        ) / sin_w[:, None]
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        return p * (LIFT + height[link] * np.sin(np.pi * u))[:, None]

    step = 1.0 / count[link]
    pos = at(u)
    tangent = at(np.clip(u + 0.5 * step, 0, 1)) - at(np.clip(u - 0.5 * step, 0, 1))
    return pos, tangent, link, u


def coverage_times(arrival, fractions):
    """When a wave has reached each fraction of the people."""
    t = np.sort(arrival)
    return [float(t[min(len(t) - 1, int(np.ceil(f * len(t))) - 1)]) for f in fractions]


def generate(settings: ImageProcessingSettings = None):
    """
    A Newman-Watts small-world network on a glass globe, as a one-shot (15 s).

    Network: N_PEOPLE points on the unit sphere (Fibonacci lattice) joined by their
    convex-hull triangulation (each to its ~6 nearest neighbours, 4,794 links), plus
    N_LINKS random long-range links between people at least MIN_ANGLE apart (the only
    use of settings.rng, with the choice of the later waves' sources). Hop distances
    d_i from a source come from breadth-first search (scipy shortest_path, unweighted).

    Waves: wave 0 runs on the neighbour links only, from a person facing the camera
    at t = 0; waves 1-4 run on the full network (wave 1 from the same person, then
    from three people facing the camera when each starts). Person i is reached at
    T_i = start + HOP d_i. A point at fraction u along link (i, j) is reached at
    min(T_i + u HOP, T_j + (1 - u) HOP): light runs along each link from whichever end
    lights first, meeting in the middle when both do, so a long link is crossed in
    one HOP like any other handshake. Brightness is a flash exp(-(t - T)/0.22) plus a
    settled glow; wave 0's glow fades out before the long links are drawn (from
    both ends, LINKS_GROW) and wave 1 relaunches. Everything is a closed form in t.

    Camera: the globe spins YAW_RATE deg/s about its axis while the view tilts from
    24 deg above to 12 deg below the equator, perspective from DISTANCE radii.

    Look: link and node samples are splatted (bilinear, common.gpu.splat) with a
    per-sample weight proportional to their projected spacing, so lines keep a
    constant brightness per px however foreshortened. Points hidden behind the globe
    (ray-sphere test with a soft edge) go to a separate layer that is blurred and
    dimmed, the far side seen through dark glass; the glass itself is a precomputed
    Fresnel rim, faint body tint, specular highlight and outer haze. Two-scale bloom,
    tone mapping 1 - exp(-EXPOSURE x). Text: LaTeX masks (latex_mask), counters
    composed from per-number masks, emissive so it glows.

    Render: torch on CUDA, render_frames(parallel=False), ~0.3 M samples per frame.

    Sound (`soundtrack`): a pad bed whose chords follow the story (vi while the
    first wave crawls, IV sus as the links appear, I when the second wave has reached
    everyone) and whose low-pass opens with each wave's coverage; a felt piano plays
    MOTIF at the moments each wave reaches 1/4, 1/2, 3/4 and all of the people, so
    the first wave's notes are slow and the second's a rush. The posted soundtrack
    is `--seed 0` with the default audio seed.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    points = sphere_points(N_PEOPLE)
    near = neighbour_links(points)
    far = long_links(points, near, rng)
    every = np.concatenate([near, far])

    # Sources: wave 0 and 1 from the person facing the camera at t = 0, slightly
    # above centre; waves 2+ from people facing the camera when they start.
    first = int(
        np.argmax(facing(points, 0.0) + 0.25 * (points @ rotation(0.0).T)[:, 1])
    )
    sources = [first, first]
    for start in WAVE_STARTS[2:]:
        front = np.flatnonzero(facing(points, start) > 0.8)
        sources.append(int(rng.choice(front)))
    arrivals, eccentric = [], []
    for w, (start, source) in enumerate(zip(WAVE_STARTS, sources)):
        d = hops(N_PEOPLE, near if w == 0 else every, source)
        arrivals.append(start + HOP * d)
        eccentric.append(int(d.max()))
    logger.info(
        f"{len(near)} neighbour links + {len(far)} long links; handshakes to reach "
        f"everyone per wave: {eccentric}"
    )

    # Samples along every link (neighbour links, then long links).
    pos_n, tan_n, link_n, u_n = paths(points, near, arc=False)
    pos_f, tan_f, link_f, u_f = paths(points, far, arc=True)
    is_far = np.concatenate([np.zeros(len(u_n), bool), np.ones(len(u_f), bool)])
    pos = np.concatenate([pos_n, pos_f])
    tan = np.concatenate([tan_n, tan_f])
    pairs = np.concatenate([near[link_n], far[link_f]])
    u = np.concatenate([u_n, u_f])
    reach = []  # per wave: when each sample lights up
    for w, arrival in enumerate(arrivals):
        r = np.minimum(
            arrival[pairs[:, 0]] + u * HOP, arrival[pairs[:, 1]] + (1 - u) * HOP
        )
        if w == 0:
            r[is_far] = np.inf
        reach.append(r)
    logger.info(f"{len(u)} link samples per frame")

    device = select_device()

    def gpu(a, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)

    pos_t, tan_t = gpu(pos), gpu(tan)
    far_t = gpu(is_far).bool()
    edge_mid = gpu(np.minimum(u, 1 - u))  # for drawing the long links from both ends
    reach_t = gpu(np.stack(reach))
    nodes_t = gpu(points * LIFT)
    node_reach = gpu(np.stack(arrivals))
    ember, amber, gold, flash = (gpu(c) for c in (EMBER, AMBER, GOLD, FLASH))
    focal = R_PX * np.sqrt(DISTANCE**2 - 1)
    source_t = gpu(points[sources] * LIFT)
    grid_x = torch.arange(WIDTH, device=device, dtype=torch.float32)[None, :]
    grid_y = torch.arange(HEIGHT, device=device, dtype=torch.float32)[:, None]

    # Static layers: background, and the glass globe (it looks the same from any angle).
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    rr = np.hypot(cols - CX, (rows - CY) * 0.85) / (0.75 * HEIGHT)
    mix = np.clip(rr, 0, 1)[..., None] ** 1.3
    background = np.array(BG_CENTRE) * (1 - mix) + np.array(BG_EDGE) * mix
    gx, gy = (cols - CX) / R_PX, (rows - CY) / R_PX
    r = np.hypot(gx, gy)
    inside = (r < 1).astype(np.float32)
    nz = np.sqrt(np.clip(1 - r * r, 0, 1))
    fresnel = (1 - nz) ** 3.5 * inside
    # A soft crescent reflection inside the rim, towards the light (top left).
    towards = (-0.6 * gx - 0.8 * gy) / np.maximum(r, 1e-6)
    window = np.clip((towards - 0.55) / 0.45, 0, 1) ** 2
    spec = 0.14 * np.exp(-(((r - 0.89) / 0.05) ** 2)) * window
    edge_line = np.exp(-(((r - 1) * R_PX / 1.4) ** 2))
    haze = np.exp(-np.clip(r - 1, 0, None) * R_PX / 38.0) * (r >= 1)
    glass = RIM * (0.012 * inside + 0.42 * fresnel + 0.10 * edge_line + 0.05 * haze)[
        ..., None
    ] + (spec * inside)[..., None] * np.array([1.0, 0.92, 0.8])
    background_t, glass_t = gpu(background), gpu(glass)
    body_shade = gpu(1 - 0.35 * inside * nz)[
        ..., None
    ]  # the glass darkens what's behind

    below = np.arange(HEIGHT - MIRROR_Y, dtype=np.float32)
    mirror_fade = gpu(MIRROR_GAIN * np.exp(-below / 160.0))[:, None, None]

    k_node = gaussian_kernel(1.2, device)
    k_back = gaussian_kernel(2.4, device)
    k_halo = gaussian_kernel(1.6, device)

    # Text, typeset once: counter rows built from per-number masks.
    numbers = {n: latex_mask(rf"${n}$", TEXT_SIZE + 6) for n in range(0, 61)}
    row_a = latex_mask(r"$\mathrm{neighbours\ only}\text{:}$", TEXT_SIZE)
    row_b = latex_mask(
        rf"$+\,{N_LINKS}\ \mathrm{{random\ links}}\text{{:}}$", TEXT_SIZE
    )
    unit = latex_mask(r"$\mathrm{handshakes}$", TEXT_SIZE)
    unit_one = latex_mask(r"$\mathrm{handshake}$", TEXT_SIZE)
    law_a = latex_mask(
        r"$\mathrm{neighbours\ only}\text{:}\ \ \mathrm{distance} \propto \sqrt{N}$",
        TEXT_SIZE,
    )
    law_b = latex_mask(
        r"$\mathrm{random\ links}\text{:}\ \ \mathrm{distance} \propto \ln N$",
        TEXT_SIZE,
    )
    earth = [
        latex_mask(r"$\mathrm{8\ billion\ people}\text{:}$", TEXT_SIZE + 8),
        latex_mask(
            r"$\mathrm{40{,}000\ handshakes}\ \rightarrow\ \mathrm{about\ 6}$",
            TEXT_SIZE + 8,
        ),
    ]

    # The counters' numbers sit in one column, placed so the wider row is centred.
    widest = row_b.shape[1] + 2 * GAP + 2 * NUMBER_HALF + unit.shape[1]
    number_x = (WIDTH - widest) // 2 + row_b.shape[1] + GAP + NUMBER_HALF

    def counter_row(layer, label, n, y, colour, alpha):
        """'label  n  handshakes' with the number centred on number_x."""
        num = numbers[n]
        top = y + (unit.shape[0] - num.shape[0]) // 2 - 2
        blit_mask(layer, num, number_x, top, colour, alpha, "centre")
        blit_mask(
            layer,
            label,
            number_x - NUMBER_HALF - GAP - label.shape[1],
            y + unit.shape[0] - label.shape[0],
            colour,
            alpha,
        )
        blit_mask(
            layer,
            unit if n != 1 else unit_one,
            number_x + NUMBER_HALF + GAP,
            y,
            colour,
            alpha,
        )

    def handshakes(w, s):
        return int(np.clip(np.ceil((s - WAVE_STARTS[w]) / HOP - 1e-6), 0, eccentric[w]))

    def text_layer(s):
        layer = np.zeros((HEIGHT, WIDTH, 3), np.float32)
        laws = float(smoothstep((s - LAWS_IN[0]) / (LAWS_IN[1] - LAWS_IN[0])))
        keep = 1 - float(
            smoothstep((s - COUNTERS_OUT[0]) / (COUNTERS_OUT[1] - COUNTERS_OUT[0]))
        )
        if keep > 0:
            counter_row(layer, row_a, handshakes(0, s), ROW_A_Y, TEXT, keep)
            b = float(smoothstep((s - ROW_B_IN[0]) / (ROW_B_IN[1] - ROW_B_IN[0])))
            if b > 0:
                n_b = handshakes(1, s)
                counter_row(layer, row_b, n_b, ROW_B_Y, TEXT, b * keep)
        if laws > 0:
            blit_mask(layer, law_a, WIDTH // 2, ROW_A_Y, TEXT_DIM * 1.4, laws, "centre")
            blit_mask(layer, law_b, WIDTH // 2, ROW_B_Y, TEXT, laws, "centre")
        e = float(smoothstep((s - EARTH_IN[0]) / (EARTH_IN[1] - EARTH_IN[0])))
        if e > 0:
            for i, mask in enumerate(earth):
                blit_mask(layer, mask, WIDTH // 2, EARTH_Y + 72 * i, TEXT, e, "centre")
        return layer

    def project(p, rot):
        q = p @ rot.T
        depth = DISTANCE - q[:, 2]
        return CX + focal * q[:, 0] / depth, CY - focal * q[:, 1] / depth, q

    def hidden(q):
        """Soft 0..1: how much the globe stands between each point and the camera."""
        cam = torch.tensor([0.0, 0.0, DISTANCE], device=device)
        d = cam - q
        d = d / d.norm(dim=1, keepdim=True)
        b = (q * d).sum(1)
        closest = torch.sqrt(((q * q).sum(1) - b * b).clamp_min(0))
        return ((1 - closest) / 0.012).clamp(0, 1) * (b < 0).float()

    def light(s, reach_w, far_mask=None):
        """Settled glow and flash intensity of samples reached at times reach_w."""
        tau = s - reach_w  # (waves, n)
        on = (tau >= 0).float()
        tau = tau.clamp_min(0)
        settle = on * (1 - torch.exp(-tau / 0.08))
        keep0 = 1 - float(
            smoothstep((s - FADE_OUT_LIT[0]) / (FADE_OUT_LIT[1] - FADE_OUT_LIT[0]))
        )
        glow = torch.maximum(settle[0] * keep0, settle[1:].max(0).values)
        spark = on * (torch.exp(-tau / 0.22) + 1.5 * torch.exp(-tau / 0.045))
        gains = torch.tensor([1.0, 1.1, 0.8, 0.8, 0.8], device=device)[:, None]
        return glow, (spark * gains).sum(0)

    def render(frame):
        s = DURATION * frame / (FRAME_COUNT - 1)
        rot = gpu(rotation(s))
        with torch.no_grad():
            front = torch.zeros(HEIGHT, WIDTH, 3, device=device)
            back = torch.zeros(HEIGHT, WIDTH, 3, device=device)
            dots = torch.zeros(HEIGHT, WIDTH, 3, device=device)
            back_dots = torch.zeros(HEIGHT, WIDTH, 3, device=device)

            # Links.
            px, py, q = project(pos_t, rot)
            ax, ay, _ = project(pos_t + 0.5 * tan_t, rot)
            bx, by, _ = project(pos_t - 0.5 * tan_t, rot)
            spacing = torch.sqrt((ax - bx) ** 2 + (ay - by) ** 2).clamp(0, 1.6)
            glow, spark = light(s, reach_t)
            grow = float(
                smoothstep((s - LINKS_GROW[0]) / (LINKS_GROW[1] - LINKS_GROW[0]))
            )
            drawn = torch.where(far_t, (edge_mid < 0.5 * grow + 1e-6).float(), 1.0)
            base = torch.where(far_t, 0.16 * drawn, torch.full_like(glow, 0.3))
            far_c = far_t[:, None].float()
            dormant = ember * (1 - far_c) + gold * far_c
            lit = amber * (1 - far_c) + gold * far_c
            colour = (
                dormant * base[:, None]
                + lit * (0.55 * glow * drawn)[:, None]
                + flash * (1.7 * spark * drawn)[:, None]
            )
            colour = colour * (LINE_GAIN * spacing)[:, None]
            occ = hidden(q)[:, None]
            splat(front, px, py, colour * (1 - occ))
            splat(back, px, py, colour * occ)

            # People.
            nx, ny, nq = project(nodes_t, rot)
            n_glow, n_spark = light(s, node_reach)
            node_colour = (
                ember * 0.45
                + amber * (0.75 * n_glow)[:, None]
                + flash * (1.6 * n_spark)[:, None]
            ) * NODE_GAIN
            n_occ = hidden(nq)[:, None]
            splat(dots, nx, ny, node_colour * (1 - n_occ))
            splat(back_dots, nx, ny, node_colour * n_occ)

            # Each wave's first person: a ring of light spreading from them.
            sx, sy, sq = project(source_t, rot)
            s_occ = hidden(sq)
            for w, start in enumerate(WAVE_STARTS):
                tau = s - start
                if not -0.05 <= tau < 1.6 or (w == 1 and tau < 0):
                    continue
                radius = 10 + 120 * (1 - np.exp(-max(tau, 0) / 0.4))
                fade_ring = np.exp(-max(tau, 0) / 0.45) * (1 - float(s_occ[w]))
                d = torch.sqrt((grid_x - sx[w]) ** 2 + (grid_y - sy[w]) ** 2)
                ring = torch.exp(-(((d - radius) / 2.5) ** 2)) * 0.9 * fade_ring
                core = torch.exp(-((d / 7.0) ** 2)) * 2.0 * min(1.0, 2.5 * fade_ring)
                dots += (ring + core)[..., None] * flash * 0.11

            network = front + blur(dots, k_node) * 9.0
            far_side = blur(back + blur(back_dots, k_node) * 9.0, k_back) * BACK_GAIN
            text = gpu(text_layer(s))
            emission = network + text * 1.0
            image = (background_t + far_side) * body_shade + glass_t + emission
            image = image + (
                0.30 * blur(emission, k_halo)
                + 0.55 * wide_blur(emission, 9.0, 3)
                + 0.45 * wide_blur(emission + 0.4 * far_side, 34.0, 8)
            )
            # A dark mirror under the globe: the picture above, flipped and dimmed.
            mirror = image[MIRROR_Y - (HEIGHT - MIRROR_Y) : MIRROR_Y].flip(0)
            image[MIRROR_Y:] += wide_blur(mirror, 3.0, 2) * mirror_fade
            out = 1.0 - torch.exp(-EXPOSURE * image)
            fade = float(smoothstep((DURATION - s) / FADE))
            return 255.0 * out * fade

    render_frames(
        settings,
        render,
        FRAME_COUNT,
        parallel=False,
        rgb=True,
        hook=HOOK,
        hook_y=HOOK_Y,
        hook_colour=HOOK_COLOUR,
    )
    track = soundtrack(arrivals, eccentric, sources, points, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(arrivals, eccentric, sources, points, rng):
    """
    Felt piano over a warm pad, on the picture's own timeline (one-shot).

    Pad: vi while wave 0 crawls, IV with a suspended 4th while the long links are
    drawn, then I from the moment wave 1 has reached everyone, ringing to the end;
    a low root an octave down throughout. Each section's low-pass opens with the
    fraction of people the current wave has reached. Piano: MOTIF (root, third,
    fifth, octave) struck when each wave reaches 1/4, 1/2, 3/4 and all of the people:
    slow and low for wave 0, the same four notes in a rush for wave 1, quieter and an
    octave up for the later waves, panned to where each wave started. A soft home
    chord on the piano at the very end. Delay + long reverb. circular=False, master
    (loop=False).
    """
    root = int(rng.choice(ROOTS))
    scale = Scale(root, "major")
    sr = audio.SAMPLE_RATE
    track = audio.silence(DURATION)
    s = np.arange(len(track)) / sr
    fractions = (0.25, 0.5, 0.75, 1.0)
    times = [coverage_times(a, fractions) for a in arrivals]
    done0, done1 = times[0][-1], times[1][-1]

    def coverage(arrival):
        t = np.sort(arrival)
        return np.searchsorted(t, s, side="right") / len(t)

    cov0, cov1 = coverage(arrivals[0]), coverage(arrivals[1])
    sections = [  # (degree, start, end, opening 0..1 over the section)
        (5, 0.0, LINKS_GROW[0] + 0.3, cov0),
        (3, LINKS_GROW[0] - 0.2, done1 + 0.3, np.clip(0.5 * cov1, 0, 1)),
        (0, done1 - 0.15, DURATION, 0.5 + 0.5 * smoothstep((s - done1) / 3.0)),
    ]
    for i, (degree, start, end, opening) in enumerate(sections):
        layer = audio.silence(DURATION)
        notes = scale.chord(degree, 3)
        if degree == 3:
            notes = [
                scale.note(3),
                scale.note(6),
                scale.note(7),
            ]  # IV add #4 -> tension
        if degree == 0:
            notes.append(scale.note(8))  # home, with a ninth
        attack = 0.6 if start == 0.0 else 1.2
        for j, midi in enumerate(notes):
            held = audio.pad(
                float(audio.midi_to_hz(midi)), end - start, 0.30, attack, 2.8, 0.4
            )
            audio.add(
                layer, audio.pan(held[:, 0], 0.45 * (j - 1)), start, circular=False
            )
        low = audio.pad(
            float(audio.midi_to_hz(notes[0] - 12)), end - start, 0.30, attack, 2.8, 0.25
        )
        audio.add(layer, low, start, circular=False)
        dark = audio.lowpass(layer, 380.0, circular=False)
        bright = audio.lowpass(layer, 2000.0, circular=False)
        o = np.clip(opening, 0, 1)[:, None]
        track += dark * (1 - o) + bright * o

    def strike(degree, when, velocity, position, octave=0):
        note = audio.piano(scale.hz(degree, octave), velocity, length=5.0)
        audio.add(track, audio.pan(note, position), when, circular=False)

    for w, when in enumerate(times):
        x = float((points[sources[w]] @ rotation(max(WAVE_STARTS[w], 0.0)).T)[0])
        position = 0.35 * x
        for k, (t, degree) in enumerate(zip(when, MOTIF)):
            if w == 0:
                strike(degree, t, 0.30 + 0.05 * k, position - 0.2 + 0.13 * k)
            elif w == 1:
                strike(degree, t, 0.36 + 0.05 * k, position - 0.2 + 0.13 * k)
            else:
                strike(degree, t, 0.20, position, octave=1 if k < 3 else 0)
    # the arrival of wave 1 at everyone: the octave below too
    strike(0, done1, 0.42, 0.0, octave=-1)
    # the close: a soft home chord as the picture rests
    for j, degree in enumerate((0, 4, 7, 9)):
        strike(degree, 13.0 + 0.16 * j, 0.26, 0.25 * (j - 1.5) / 1.5, octave=0)
    strike(0, 13.0, 0.34, 0.0, octave=-1)

    track = audio.highpass(track, 50.0, circular=False)
    track = audio.delay(track, 0.45, feedback=0.36, wet=0.18, circular=False)
    track = audio.reverb(track, rng, rt60=5.0, wet=0.42, tone=3600.0, circular=False)
    logger.info(
        f"Soundtrack: root {root}; wave 0 coverage {[round(t, 2) for t in times[0]]}, "
        f"wave 1 {[round(t, 2) for t in times[1]]}"
    )
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
