"""
Four Colours Are Enough for Any Map

The four colour theorem: colour any map so that countries sharing a border never
match, and four colours always suffice. Suspected in 1852, it went unproved for
124 years.

In 1976 Kenneth Appel and Wolfgang Haken proved it with about 1,200 hours of
computer time, the first major theorem proved using a computer. A 1997 proof
cut the cases to 633, each still checked by machine, and in 2005 the whole proof
was re-checked in the Coq proof assistant.

The glowing chains are Kempe chains (1879): swap their two colours and the map
stays correct.

Listen: bowed strings hold a chord, and each glass colour is one of its notes.

Made with Python, NumPy, PyTorch & OpenCV. Sound synthesized in NumPy.
#fourcolortheorem #graphtheory #mathart #generativeart #randomplots
"""

import gc

import cv2
import numpy as np
from loguru import logger
from scipy.ndimage import find_objects
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

from common import audio
from common.gpu import blur, gaussian_kernel, select_device, wide_blur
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
HOOK = "Can any map be coloured with only four colours?"
HOOK_Y = 250
HOOK_COLOUR = "#fff4e6"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 4.29  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)
WORKERS = 4  # threads: CPU text/links overlap the GPU; modest, the machine is shared

# --- The map (world raster, px) -----------------------------------------------------
WORLD_W, WORLD_H = 2800, 4960
SPACING = 205.0  # seed spacing of the countries, world px
JITTER = 0.42  # of SPACING
WARP = ((30.0, 330.0), (10.0, 105.0))  # (amplitude, wavelength) of the border wiggle
LEAD = 2.6  # half-width of the dark lead between panes, world px
BEVEL = 30.0  # world px over which a pane's surface rounds off at its edge
SLOPE = 0.9  # how steep the bevel looks to the light

# --- Camera -------------------------------------------------------------------------
ZOOM_END = 2.2  # world px per screen px at the end (1 at the start)
ZOOM_TIME = 14.0  # s, an ease-out from frame 0, at rest for the last second
START_OFFSET = (130.0, -260.0)  # world px from the raster centre at frame 0
TURN = np.radians(9.0)  # camera roll at frame 0, unwinding to 0

# --- Colouring wave and Kempe swaps --------------------------------------------------
WAVE = (-0.8, 3.3)  # s: the colour spreads from the view centre over the first view
WAVE_RADIUS = 1150.0  # world px reached at WAVE[1]
REVEAL = 0.35  # s of each pane's colour fade-in
KEMPE_TIMES = (4.7, 6.8, 8.9, 10.9, 12.5)  # s: a chain lights up and swaps
KEMPE_SIZES = ((5, 14), (7, 20), (9, 28), (12, 40), (14, 60))  # chain sizes allowed
KEMPE_TRAVEL = 0.7  # s for the glow to run along the chain
KEMPE_SWAP = (0.85, 1.3)  # s after the start: colours cross-fade
KEMPE_GLOW_END = 1.75  # s after the start: the glow has faded

# --- Look: stained glass, lit from behind --------------------------------------------
GLASS = np.array(  # RGB, display space: ruby, amber, emerald, sapphire
    [[0.95, 0.10, 0.17], [1.0, 0.56, 0.08], [0.08, 0.78, 0.45], [0.18, 0.40, 1.0]],
    np.float32,
)
CLEAR = np.array([0.07, 0.09, 0.12], np.float32)  # uncoloured, smoky glass
BACK_BASE, BACK_SPOT = 0.15, 0.85  # backlight: everywhere, and the drifting bright spot
RIM = 2.6  # Fresnel-like glow of the bevel
SPECULAR = 1.3
GLOW_GAIN = 1.2  # a Kempe chain's panes brighten by this
LEAD_COLOUR = np.array([0.012, 0.010, 0.012], np.float32)
EXPOSURE = 1.2
FADE_OUT = 0.4  # s to black at the very end

# --- Text ---------------------------------------------------------------------------
TEXT_X = 490  # centre of every text line: clear of Instagram's buttons on the right
TOP_Y, BOTTOM_Y = 262, 1312  # top of the upper and lower text bands
TEXT_FADE = 0.35
TEXT_RGB = np.array([1.0, 0.96, 0.9], np.float32)
MAX_TEXT_W = 880
# (start, end, band, lines as (tex, size px))
CAPTIONS = (
    (
        3.75,
        6.8,
        "bottom",
        (
            (r"$\mathrm{Four\ colours\ always\ suffice}$", 64),
            (r"$\mathrm{no\ two\ neighbours\ match}$", 54),
        ),
    ),
    (
        4.6,
        7.75,
        "top",
        (
            (r"$\mathrm{Swap\ the\ colours\ of\ a\ Kempe\ chain}$", 54),
            (r"$\mathrm{and\ the\ map\ is\ still\ correct}$", 54),
        ),
    ),
    (
        8.5,
        10.45,
        "bottom",
        (
            (r"$\mathrm{1976{,}\ Appel\ and\ Haken}$", 60),
            (r"$\mathrm{1{,}200\ hours\ of\ computer\ time}$", 54),
        ),
    ),
    (
        9.0,
        11.0,
        "top",
        (
            (r"$\mathrm{1997{,}\ 633\ configurations{,}}$", 60),
            (r"$\mathrm{every\ one\ checked\ by\ computer}$", 54),
        ),
    ),
    (
        10.85,
        12.75,
        "bottom",
        (
            (r"$\mathrm{2005{,}\ the\ whole\ proof}$", 60),
            (r"$\mathrm{re\text{-}checked\ by\ Coq}$", 54),
        ),
    ),
    (
        11.5,
        15.0,
        "top",
        (
            (r"$\mathrm{The\ first\ major\ theorem}$", 60),
            (r"$\mathrm{proved\ using\ a\ computer}$", 60),
        ),
    ),
)

# --- Sound --------------------------------------------------------------------------
# Each glass colour is one note of the chord the strings hold: D, A, F#, E (Dadd9).
COLOUR_NOTES = (62, 69, 66, 64)
BED = (  # (start s, MIDI chord) bowed strings, one chord per section
    (0.0, (50, 57, 64)),  # Dsus2 while the colour spreads
    (3.7, (50, 57, 62, 66)),  # D major as four colours suffice
    (KEMPE_TIMES[1] - 0.2, (47, 54, 62, 66)),  # Bm
    (KEMPE_TIMES[2] - 0.2, (43, 55, 62, 66)),  # Gmaj7
    (KEMPE_TIMES[3] - 0.2, (45, 52, 61, 64)),  # A
    (KEMPE_TIMES[4] + 0.9, (38, 50, 57, 62, 66)),  # D, ringing to the end
)


def pane_seeds(rng):
    """Country seeds: a jittered hexagonal grid covering the raster."""
    dy = SPACING * np.sqrt(3) / 2
    ys = np.arange(-SPACING, WORLD_H + SPACING, dy)
    pts = []
    for i, y in enumerate(ys):
        xs = np.arange(-SPACING, WORLD_W + SPACING, SPACING) + (i % 2) * SPACING / 2
        pts.append(np.stack([xs, np.full_like(xs, y)], 1))
    pts = np.concatenate(pts)
    return pts + rng.uniform(-JITTER, JITTER, pts.shape) * SPACING


def build_map(rng):
    """Label raster (int32) of the countries, with wiggly borders from a domain warp."""
    seeds = pane_seeds(rng)
    waves = []
    for amp, wavelength in WARP:
        for _ in range(3):
            angle = rng.uniform(0, 2 * np.pi)
            k = 2 * np.pi / wavelength * rng.uniform(0.8, 1.25)
            waves.append(
                (
                    amp / np.sqrt(3),
                    k * np.cos(angle),
                    k * np.sin(angle),
                    rng.uniform(0, 2 * np.pi, 2),
                )
            )
    tree = cKDTree(seeds)
    label = np.empty((WORLD_H, WORLD_W), np.int32)
    xs = np.arange(WORLD_W, dtype=np.float32)
    band = 320
    for y0 in range(0, WORLD_H, band):
        y = np.arange(y0, min(y0 + band, WORLD_H), dtype=np.float32)
        X, Y = np.meshgrid(xs, y)
        wx, wy = X.copy(), Y.copy()
        for amp, kx, ky, (p, q) in waves:
            phase = kx * X + ky * Y
            wx += amp * np.sin(phase + p)
            wy += amp * np.sin(phase + q)
        _, idx = tree.query(np.stack([wx.ravel(), wy.ravel()], 1), workers=WORKERS)
        label[y0 : y0 + len(y)] = idx.reshape(len(y), WORLD_W)
    # keep only seeds that own pixels, renumbered 0..n-1
    used, label = np.unique(label, return_inverse=True)
    label = label.reshape(WORLD_H, WORLD_W).astype(np.int32)
    return clean_fragments(label, len(used))


def clean_fragments(label, n):
    """Give every disconnected scrap of a country to the neighbour around it."""
    for _ in range(3):
        moved = 0
        for i, box in enumerate(find_objects(label + 1, n)):
            if box is None:
                continue
            y0 = max(box[0].start - 1, 0)
            y1 = min(box[0].stop + 1, label.shape[0])
            x0 = max(box[1].start - 1, 0)
            x1 = min(box[1].stop + 1, label.shape[1])
            sub = label[y0:y1, x0:x1]
            count, comp, stats, _ = cv2.connectedComponentsWithStats(
                (sub == i).astype(np.uint8), connectivity=4
            )
            if count <= 2:
                continue
            keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            for c in range(1, count):
                if c == keep:
                    continue
                mask = comp == c
                ring = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                around = sub[ring & ~mask]
                around = around[around != i]
                if len(around):
                    sub[mask] = np.bincount(around).argmax()
                    moved += 1
        if not moved:
            break
    used, label = np.unique(label, return_inverse=True)
    return label.reshape(WORLD_H, WORLD_W).astype(np.int32), len(used)


def adjacency(label, n):
    """Neighbouring pairs (sharing a border, not just a corner) and a point on each border."""
    a = np.concatenate([label[:, :-1].ravel(), label[:-1, :].ravel()])
    b = np.concatenate([label[:, 1:].ravel(), label[1:, :].ravel()])
    ys, xs = np.mgrid[0:WORLD_H, 0:WORLD_W].astype(np.float32)
    px = np.concatenate([xs[:, :-1].ravel() + 0.5, xs[:-1, :].ravel()])
    py = np.concatenate([ys[:, :-1].ravel(), ys[:-1, :].ravel() + 0.5])
    diff = a != b
    a, b, px, py = a[diff], b[diff], px[diff], py[diff]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo.astype(np.int64) * n + hi
    keys, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    # border midpoint: the border pixel nearest the mean of the border's pixels
    mx = np.bincount(inverse, px) / counts
    my = np.bincount(inverse, py) / counts
    order = np.argsort(inverse, kind="stable")
    starts = np.concatenate([[0], np.cumsum(counts)])
    mid = np.empty((len(keys), 2))
    for e in range(len(keys)):
        idx = order[starts[e] : starts[e + 1]]
        j = idx[np.argmin((px[idx] - mx[e]) ** 2 + (py[idx] - my[e]) ** 2)]
        mid[e] = (px[j], py[j])
    edges = np.stack([keys // n, keys % n], 1)
    keep = counts >= 3  # ignore single-pixel touches: those are corners
    return edges[keep], mid[keep]


def four_colour(n, edges, rng):
    """A proper 4-colouring by DSATUR with backtracking (the map is planar, so one exists)."""
    nbrs = [[] for _ in range(n)]
    for u, v in edges:
        nbrs[u].append(int(v))
        nbrs[v].append(int(u))
    tie = rng.permutation(n)
    colour = -np.ones(n, np.int64)
    budget = [200000]

    def pick():
        best, key = -1, None
        for v in range(n):
            if colour[v] >= 0:
                continue
            sat = len({colour[u] for u in nbrs[v] if colour[u] >= 0})
            k = (sat, len(nbrs[v]), tie[v])
            if key is None or k > key:
                best, key = v, k
        return best

    def solve(left):
        if left == 0:
            return True
        budget[0] -= 1
        if budget[0] < 0:
            raise RuntimeError("four_colour: search budget exhausted")
        v = pick()
        taken = {colour[u] for u in nbrs[v]}
        for c in rng.permutation(4):
            if c not in taken:
                colour[v] = c
                if solve(left - 1):
                    return True
        colour[v] = -1
        return False

    import sys

    sys.setrecursionlimit(max(10000, 4 * n))
    if not solve(n):
        raise RuntimeError("no 4-colouring found")
    return colour, nbrs


def kempe_chain(colour, nbrs, start, a, b):
    """The connected {a, b}-coloured region through `start`, with BFS depth."""
    depth = {start: 0}
    queue = [start]
    for v in queue:
        for u in nbrs[v]:
            if u not in depth and colour[u] in (a, b):
                depth[u] = depth[v] + 1
                queue.append(u)
    return depth


def camera(s):
    """World px per screen px, the view centre (world) and the roll at time s."""
    x = np.clip(s / ZOOM_TIME, 0, 1)
    u = 1 - (1 - x) ** 2.2  # fastest at frame 0, at rest from ZOOM_TIME
    scale = ZOOM_END**u
    centre = np.array([WORLD_W / 2, WORLD_H / 2]) + (1 - u) * np.array(START_OFFSET)
    roll = TURN * (1 - u) ** 1.3
    return scale, centre, roll


def view_matrix(s):
    """2x3 affine from screen px to world px."""
    scale, centre, roll = camera(s)
    c, sn = np.cos(roll), np.sin(roll)
    rot = scale * np.array([[c, -sn], [sn, c]])
    offset = centre - rot @ np.array([WIDTH / 2, HEIGHT / 2])
    return np.hstack([rot, offset[:, None]]).astype(np.float64)


def to_screen(s, pts):
    """World points (N, 2) to screen px."""
    m = view_matrix(s)
    inv = np.linalg.inv(np.vstack([m, [0, 0, 1]]))[:2]
    return pts @ inv[:, :2].T + inv[:, 2]


def generate(settings: ImageProcessingSettings = None):
    """
    The four colour theorem as a stained-glass window. Seed 0 is the posted render.

    Map: a jittered hexagonal grid of seeds (431 countries at seed 0) on a 2800x4960
    world raster, labelled by nearest seed after a sinusoidal domain warp (wiggly
    borders); scraps of a country cut off by the warp go to the neighbour around them.
    Countries are adjacent when they share at least 3 px of border (corner touches
    don't count). A proper 4-colouring comes from DSATUR with backtracking, and every
    Kempe swap is re-checked to keep it proper.

    Glass: a distance transform of the borders gives each pane a rounded bevel
    (height 1 - (1 - d/BEVEL)^2); its gradient is the surface normal. A pane's light
    is its colour times a slowly drifting backlight, plus a Fresnel-like rim near the
    edges and a specular highlight from a light circling at a fixed rate; the lead
    between panes is a dark band 2 LEAD px wide. Bloom is two wide blurs of the bright
    part; tone map 1 - exp(-EXPOSURE x).

    Time: one-shot, t in [0, 15] s. The camera eases out from frame 0 (zoom x2.2,
    roll 9 degrees to 0, centre drift), at rest after 14 s. Colour spreads from the
    first view's centre (it started 0.8 s before frame 0, so a few panes are already
    lit): each pane fades from smoky clear glass to its colour at a time set by its
    distance (the first view done by 3.3 s, everything by ~4.6 s). At KEMPE_TIMES a
    Kempe chain (a connected two-colour region of the right size, inside the view)
    lights up along its BFS order, with glowing links through the shared borders,
    and its two colours swap. The per-event colourings are precomputed, so each frame
    is a pure function of t, rendered in order on the GPU (torch grid_sample of the
    world rasters through the camera's affine map). Text is LaTeX (latex_mask) over a
    soft dark halo; the last 0.4 s fades to black.

    Sound: bowed strings hold one chord per section (Dsus2, D, Bm, Gmaj7, A, D) with
    a soft "u" choir an octave up; a marimba note sounds for panes revealed in view
    (thinned), each colour one chord tone; each Kempe chain plays its two colours'
    notes along the BFS order and a dyad at the swap. One-shot audio.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    # --- The map, its graph and its colourings ------------------------------------
    label, n = build_map(rng)
    edges, mids = adjacency(label, n)
    colour0, nbrs = four_colour(n, edges, rng)
    assert all(colour0[u] != colour0[v] for u, v in edges)
    edge_mid = {(int(u), int(v)): m for (u, v), m in zip(edges, mids)}
    edge_mid.update({(v, u): m for (u, v), m in edge_mid.items()})
    area = np.bincount(label.ravel(), minlength=n)
    ys, xs = np.mgrid[0:WORLD_H, 0:WORLD_W]
    centroid = np.stack(
        [
            np.bincount(label.ravel(), xs.ravel(), n) / area,
            np.bincount(label.ravel(), ys.ravel(), n) / area,
        ],
        1,
    )
    del ys, xs
    logger.info(f"Map: {n} countries, {len(edges)} borders")

    # reveal time of each pane: distance from the first view's centre
    origin = camera(0.0)[1]
    dist = np.hypot(*(centroid - origin).T)
    reveal = np.where(
        dist <= WAVE_RADIUS,
        WAVE[0] + (WAVE[1] - WAVE[0]) * (dist / WAVE_RADIUS) ** 0.9,
        WAVE[1] + 0.6 * (dist - WAVE_RADIUS) / WAVE_RADIUS,
    )

    # Kempe events: chains of the right size, wholly inside the view at their time
    events = []  # (start, a, b, {country: depth}, links)
    colours = [colour0.copy()]
    used = set()
    for when, (lo, hi) in zip(KEMPE_TIMES, KEMPE_SIZES):
        current = colours[-1]
        scr = to_screen(when + 0.8, centroid)
        inside = (
            (scr[:, 0] > 40)
            & (scr[:, 0] < WIDTH - 130)
            & (scr[:, 1] > 330)
            & (scr[:, 1] < 1560)
        )
        options = []
        seen = set()
        for start in np.flatnonzero(inside):
            for b in range(4):
                if b == current[start]:
                    continue
                chain = kempe_chain(current, nbrs, int(start), int(current[start]), b)
                key = frozenset(chain)
                if key in used or key in seen or len(chain) < 4:
                    continue
                seen.add(key)
                members = np.array(list(chain))
                if inside[members].mean() < 0.9:
                    continue
                miss = max(lo - len(chain), len(chain) - hi, 0)
                centre_d = np.hypot(*(scr[members].mean(0) - (490, 900)))
                score = (-miss, max(chain.values()), -centre_d + rng.uniform(0, 60))
                options.append((score, int(start), int(current[start]), b, chain))
        if not options:
            raise RuntimeError(f"no Kempe chain for the swap at {when} s")
        options.sort(key=lambda o: o[0])
        _, start, a, b, chain = options[-1]
        used.add(frozenset(chain))
        nxt = current.copy()
        for v in chain:
            nxt[v] = b if current[v] == a else a
        assert all(nxt[u] != nxt[v] for u, v in edges), "Kempe swap broke the colouring"
        links = []
        for v, d in chain.items():
            for u in nbrs[v]:
                if u in chain and chain[u] == d + 1:
                    links.append((v, u, d))
        events.append((when, a, b, chain, links))
        colours.append(nxt)
        logger.info(f"Kempe chain at {when} s: {len(chain)} panes, colours {a}/{b}")

    # --- Glass rasters (world), on the GPU ------------------------------------------
    border = np.zeros(label.shape, bool)
    border[:, :-1] |= label[:, :-1] != label[:, 1:]
    border[:-1, :] |= label[:-1, :] != label[1:, :]
    d = cv2.distanceTransform((~border).astype(np.uint8), cv2.DIST_L2, 5)
    h = 1 - (1 - np.clip(d / BEVEL, 0, 1)) ** 2
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3) / 8 * BEVEL * SLOPE
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3) / 8 * BEVEL * SLOPE
    device = select_device()
    surface_t = torch.tensor(np.stack([d, gx, gy])[None], device=device)
    label_t = torch.tensor(label[None, None].astype(np.float32), device=device)
    del border, h, gx, gy, d
    jitter = rng.uniform(0.82, 1.12, n).astype(np.float32)  # pane thickness
    tint = rng.normal(0, 0.03, (n, 3)).astype(np.float32)

    # screen pixel grid, homogeneous (H, W, 3)
    sy, sx = torch.meshgrid(
        torch.arange(HEIGHT, device=device, dtype=torch.float32),
        torch.arange(WIDTH, device=device, dtype=torch.float32),
        indexing="ij",
    )
    screen = torch.stack([sx, sy, torch.ones_like(sx)], -1)
    to_unit = torch.tensor(
        [[2 / (WORLD_W - 1), 0, -1], [0, 2 / (WORLD_H - 1), -1]],
        device=device,
        dtype=torch.float64,
    )
    lead_rgb = torch.tensor(LEAD_COLOUR, device=device)
    link_rgb = torch.tensor([1.0, 0.93, 0.8], device=device)
    text_rgb = torch.tensor(TEXT_RGB, device=device)

    # --- Text, built once -------------------------------------------------------
    captions = []
    for start, end, band, lines in CAPTIONS:
        masks = []
        for tex, size in lines:
            m = latex_mask(tex, size)
            if m.shape[1] > MAX_TEXT_W:
                raise ValueError(f"text too wide ({m.shape[1]} px): {tex}")
            masks.append(m)
        captions.append((start, end, TOP_Y if band == "top" else BOTTOM_Y, masks))

    def pane_colours(s):
        """Per-pane RGB (n, 3) and glow (n,) at time s."""
        k = sum(1 for e in events if s >= e[0] + KEMPE_SWAP[0])
        base = GLASS[colours[k]]
        glow = np.zeros(n, np.float32)
        if k and s < events[k - 1][0] + KEMPE_SWAP[1]:
            when = events[k - 1][0]
            f = float(
                smoothstep((s - when - KEMPE_SWAP[0]) / (KEMPE_SWAP[1] - KEMPE_SWAP[0]))
            )
            base = GLASS[colours[k - 1]] * (1 - f) + GLASS[colours[k]] * f
        for when, a, b, chain, _ in events:
            if not when <= s <= when + KEMPE_GLOW_END:
                continue
            deepest = max(chain.values()) or 1
            fall = 1 - float(
                smoothstep(
                    (s - when - KEMPE_SWAP[1]) / (KEMPE_GLOW_END - KEMPE_SWAP[1])
                )
            )
            for v, dep in chain.items():
                on = when + KEMPE_TRAVEL * dep / deepest
                rise = float(smoothstep((s - on) / 0.18))
                glow[v] = max(glow[v], rise * fall)
        a = smoothstep((s - reveal) / REVEAL).astype(np.float32)[:, None]
        flash = (4 * a * (1 - a)) * 0.8
        rgb = CLEAR * (1 - a) + (base + tint) * a * (1 + flash)
        rgb *= (1 + GLOW_GAIN * glow[:, None]) * jitter[:, None]
        return np.clip(rgb, 0, None).astype(np.float32)

    def links_layer(s):
        """Glowing Kempe links through the shared borders (H, W) on the CPU, or None."""
        layer = None
        for when, a, b, chain, links in events:
            if not when <= s <= when + KEMPE_GLOW_END:
                continue
            if layer is None:
                layer = np.zeros((HEIGHT, WIDTH), np.float32)
            deepest = max(chain.values()) or 1
            fall = 1 - float(
                smoothstep(
                    (s - when - KEMPE_SWAP[1]) / (KEMPE_GLOW_END - KEMPE_SWAP[1])
                )
            )
            for v, u, dep in links:
                on = when + KEMPE_TRAVEL * (dep + 0.5) / deepest
                level = float(smoothstep((s - on) / 0.15)) * fall
                if level <= 0:
                    continue
                pts = to_screen(
                    s, np.array([centroid[v], edge_mid[(v, u)], centroid[u]])
                )
                cv2.polylines(
                    layer,
                    [np.round(pts * 4).astype(np.int32)],
                    False,
                    level,
                    3,
                    cv2.LINE_AA,
                    shift=2,
                )
        return layer

    def text_layer(s):
        """Caption alpha (H, W) on the CPU, or None."""
        text = None
        for start, end, top, masks in captions:
            alpha = float(smoothstep((s - start) / TEXT_FADE))
            if end < DURATION:
                alpha *= 1 - float(smoothstep((s - (end - TEXT_FADE)) / TEXT_FADE))
            if alpha <= 0.002:
                continue
            if text is None:
                text = np.zeros((HEIGHT, WIDTH, 1), np.float32)
            y = top
            for mask in masks:
                blit_mask(text, mask, TEXT_X, y, (1.0,), alpha, "centre")
                y += int(mask.shape[0] * 1.3)
        return text

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)
        scale, _, roll = camera(s)
        rgb = torch.tensor(pane_colours(s), device=device)
        links = links_layer(s)
        text = text_layer(s)
        with torch.no_grad():
            m = torch.tensor(view_matrix(s), device=device)
            unit = to_unit @ torch.vstack([m, m.new_tensor([[0, 0, 1]])])
            grid = (screen @ unit.float().T)[None]  # (1, H, W, 2) in [-1, 1]
            lab = F.grid_sample(
                label_t, grid, mode="nearest", padding_mode="border", align_corners=True
            )[0, 0].long()
            surf = F.grid_sample(
                surface_t,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            )[0]
            dd, gx, gy = surf[0], surf[1], surf[2]
            c, sn = float(np.cos(roll)), float(np.sin(roll))
            nx, ny = c * gx + sn * gy, -sn * gx + c * gy
            nz = torch.rsqrt(1 + nx * nx + ny * ny)
            nx, ny = -nx * nz, -ny * nz
            pane = rgb[lab]
            # backlight: a broad glow drifting behind the window
            bx = 520 + 300 * np.sin(0.31 * s + 0.6)
            by = 900 + 430 * np.sin(0.23 * s + 2.0)
            back = BACK_BASE + BACK_SPOT * torch.exp(
                -((sx - bx) ** 2 + (sy - by) ** 2) / (2 * 560.0**2)
            )
            # a light circling overhead: rim and specular
            phi = 0.55 * s + 2.2
            lx, ly, lz = np.cos(phi) * 0.62, np.sin(phi) * 0.62, 0.78
            hx, hy, hz = lx, ly, lz + 1
            hn = np.sqrt(hx * hx + hy * hy + hz * hz)
            ndh = ((nx * hx + ny * hy + nz * hz) / hn).clamp(0, 1)
            spec = SPECULAR * ndh**60 + 0.08 * ndh**8
            fres = (1 - nz).clamp(0, 1)
            side = (nx * lx + ny * ly).clamp(0, 1)
            body = (back * (0.3 + 0.7 * nz))[..., None] * pane
            rim = (RIM * fres * (0.35 + side))[..., None] * pane
            light = body + rim + spec[..., None]
            lead = ((dd - LEAD) / scale + 0.5).clamp(0, 1)[..., None]
            image = light * lead + lead_rgb * (1 - lead)
            halo = None
            if text is not None:
                tt = torch.tensor(text, device=device)
                halo = (
                    3.5 * wide_blur(tt, 14.0, 2) + 2.6 * wide_blur(tt, 46.0, 4)
                ).clamp(0, 1)
            if links is not None:
                lk = torch.tensor(links, device=device)[..., None]
                glow = 1.2 * lk + 2.2 * blur(lk, link_kernel)
                if halo is not None:  # keep the links from glaring through the text
                    glow = glow * (1 - halo)
                image = image + glow * link_rgb
            bright = (image - 0.7).clamp(min=0)
            image = (
                image
                + 0.5 * wide_blur(bright, 10.0, 4)
                + 0.45 * wide_blur(bright, 48.0, 8)
            )
            image = 1 - torch.exp(-EXPOSURE * image)
            if halo is not None:
                image = image * (1 - 0.9 * halo)
                image = image * (1 - tt) + tt * text_rgb
            fade = 1 - float(smoothstep((s - (DURATION - FADE_OUT)) / FADE_OUT))
            return 255.0 * image * fade

    link_kernel = gaussian_kernel(7.0, device)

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
    track = soundtrack(events, colours, reveal, centroid, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


def soundtrack(events, colours, reveal, centroid, rng):
    """
    Ambient: bowed strings hold one chord per section (BED), a soft "u" choir doubles
    the top an octave up. Marimba accents from the same maths: panes revealed inside
    the view ring their colour's note (COLOUR_NOTES), thinned to at most one every
    0.22 s; a Kempe chain plays its two colours' notes along its BFS depth, then a
    dyad at the swap. settings.audio_rng humanises touch and seeds the reverb.
    One-shot: circular=False everywhere, master(loop=False).
    """
    track = audio.silence(DURATION)

    def note(midi, when, velocity, position, length=2.5):
        velocity = float(np.clip(velocity + rng.normal(0, 0.02), 0.05, 0.9))
        sound = audio.marimba(float(audio.midi_to_hz(midi)), round(velocity, 2), length)
        audio.add(track, audio.pan(sound, position), max(when, 0.0), circular=False)

    # the bed
    for i, (start, chord) in enumerate(BED):
        end = BED[i + 1][0] if i + 1 < len(BED) else DURATION
        hold = end - start + 0.6
        last = i == len(BED) - 1
        for midi in chord:
            hz = float(audio.midi_to_hz(midi))
            vel = 0.2 if midi < 48 else 0.15
            sound = audio.strings(
                hz, hold, vel, attack=1.2 if i else 0.4, release=1.6, brightness=0.35
            )
            audio.add(track, sound, start, circular=False)
        top = float(audio.midi_to_hz(chord[-1] + 12))
        if i:
            sound = audio.choir(
                top, hold, 0.07 if not last else 0.1, attack=1.4, release=2.0, vowel="u"
            )
            audio.add(track, sound, start, circular=False)

    # reveals inside the first view
    scr = to_screen(0.0, centroid)
    visible = (
        (scr[:, 0] > 0) & (scr[:, 0] < WIDTH) & (scr[:, 1] > 0) & (scr[:, 1] < HEIGHT)
    )
    last = -1.0
    for v in np.argsort(reveal):
        if not visible[v] or reveal[v] - last < 0.22:
            continue
        last = reveal[v]
        midi = COLOUR_NOTES[colours[0][v]] + (12 if scr[v, 1] < HEIGHT / 2 else 0)
        note(midi, reveal[v] + 0.1, 0.32, float(scr[v, 0] / WIDTH * 1.4 - 0.7))

    # Kempe chains
    for k, (when, a, b, chain, _) in enumerate(events):
        deepest = max(chain.values()) or 1
        steps = min(deepest, 6)
        for j in range(steps + 1):
            dep = round(j * deepest / steps)
            midi = COLOUR_NOTES[a if j % 2 == 0 else b] + 12
            note(
                midi,
                when + KEMPE_TRAVEL * dep / deepest,
                0.26,
                -0.4 + 0.8 * j / steps,
                1.8,
            )
        swap = when + KEMPE_SWAP[0]
        note(COLOUR_NOTES[a], swap, 0.36, -0.2, 3.0)
        note(COLOUR_NOTES[b], swap + 0.05, 0.36, 0.2, 3.0)

    track = audio.highpass(track, 45.0, circular=False)
    track = audio.lowpass(track, 6000.0, circular=False)
    track = audio.reverb(track, rng, rt60=5.0, wet=0.45, tone=3200.0, circular=False)
    logger.info("Soundtrack: strings bed in D, marimba accents per colour")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
