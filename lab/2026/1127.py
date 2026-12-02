"""
A Graph That Untangles Itself

A random graph of 1,700 dots and 5,000 links, thrown down as a hairball with nearly
three million crossings. Two rules untangle it. Pin the outer ring of dots to a
convex outline, and let every other dot slide to the average position of its
neighbours. As the crossings melt away, each triangle that comes free lights
up like a pane of stained glass, until the whole window glows.

This always works. Tutte's spring theorem (1963): make every link a rubber
band, nail the outer face to a convex shape, and any well-connected graph
that can be drawn without crossings settles into exactly such a drawing. Then
slide the frame's dots around and the glass bends like a lens, but it can
never tangle again. It is how computers lay out networks and flatten 3D meshes.

Each time the number of crossings halves, a harp string is plucked one
step higher, over a chord that only resolves when the last crossing goes.

Made with Python, NumPy, SciPy, Numba & OpenCV. Sound synthesized in NumPy.
#planargraph #graphtheory #mathart #generativeart #randomplots
"""

import gc
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from loguru import logger
from numba import njit
from scipy.interpolate import PchipInterpolator
from scipy.spatial import Delaunay

from common import audio
from common.image_processing import ImageProcessingSettings
from common.music import STYLES, Scale
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    blit_mask,
    draw_hook,
    hook_alpha,
    hook_frames,
    hook_masks,
    frame_count,
    hex_to_bgr,
    latex_mask,
    palette_lut,
    render_frames,
    smoothstep,
)

# Opening line over the first 3 s, from frame 1 (frame 0 stays clean for the loop).
HOOK = "2.9 million crossings.\nWatch them turn to glass."
HOOK_Y = 262
HOOK_COLOUR = "#f4f0e7"

DURATION = 17.0  # seconds, one loop: the last frame is identical to the first
FRAME_COUNT = frame_count(DURATION)
FADE = 0.4  # s of sound fade at the loop point

# The window: a superellipse |x|^P + |y/ASPECT|^P = 1 (convex, rounded rectangle).
P = 4.0
ASPECT = 1.38
RIM = 150  # nodes pinned to the outline, evenly spaced by arc length
INTERIOR = 1550  # free nodes
SPACING = 0.042  # minimum distance between nodes (model units)
INNER = 0.965  # interior nodes lie within this scaled outline

# Timeline (s).
DOTS_ONLY = 0.5  # s of bare dots before the links appear
WEAVE_SPREAD, WEAVE_GROW = 0.6, 0.45  # links start over 0.6 s, each grows in 0.45 s
PIN_START, PIN_END = 1.3, 3.1  # the rim nodes glide to the outline, one after another
PIN_GLIDE = 0.7  # each rim node's glide
RELAX_START = 2.7  # the springs let go
ZERO_AT = 8.0  # the last crossing disappears (the relaxation is paced around it)
RELAX_END = 10.0  # the drawing has (visibly) converged
TAU_START, TAU_END = 0.006, 220.0  # spring time at RELAX_START / RELAX_END
LIGHT_UP = 0.35  # s for a pane to glow on once it is free
# The lens: after RELAX_END the rim dots slide along the outline in a travelling
# compression wave; the glass (the Tutte drawing of the moving rim) follows exactly.
LENS_WAVES = 3
LENS_DEPTH = 0.62  # < 1 keeps the rim in order, so the drawing stays planar
LENS_SPEED = 0.16  # waves per second round the outline
SHEEN_START, SHEEN_TIME = 11.6, 2.4  # a band of light sweeping across the glass
GLINT_START, GLINT_TIME = 0.7, 2.2  # and one across the tangle
IRIDESCENCE = 0.22  # tangle colour shift with a link's direction
# Back to the start, so the loop closes: the glass goes dark, the links retract into
# their dots, and the dots fly home to where they were scattered at t = 0.
SHATTER = 14.8  # panes and lead fade out over 0.4 s
UNWEAVE_START = 15.0  # links retract (reverse of the weave), done by ~16.05 s
RETURN_START, RETURN_TIME = 15.1, 1.3  # the dots' flight home

# Layout (output px).
CENTRE = (540.0, 1138.0)
SCALE = 500.0  # px per model unit
COUNTER_Y = 250  # top of the counter digits
SS = 2  # supersampling
SHIFT = 4  # cv2 sub-pixel bits

BACKGROUND = "#07060b"
HALO = "#151022"  # faint light behind the window
CALM = "#e9f6ff"  # a crossing-free edge before its panes light
LEAD = "#0d0a12"  # the lead between lit panes
RIM_COLOUR = "#f3cf86"
BEAD = "#eef6d8"
# The glass, a cyclic gradient flowing outward from the centre.
GLASS = [
    "#123a8f",
    "#1b8fa6",
    "#4fd6b5",
    "#f2d36b",
    "#f08a4b",
    "#d92f6b",
    "#7a2aa0",
    "#123a8f",
]
GLASS_FLOW = 0.11  # gradient cycles per second
TEXT_COLOUR = "#f4f0e7"

# common.music.STYLES; an --audio-only tag naming one overrides it
STYLE = "harp"


# --- The graph -------------------------------------------------------------------


def outline(u):
    """Points of the superellipse at arc-length fractions u (any real, period 1)."""
    theta = np.linspace(0.0, 2 * np.pi, 4097)
    c, s = np.cos(theta), np.sin(theta)
    x = np.sign(c) * np.abs(c) ** (2 / P)
    y = ASPECT * np.sign(s) * np.abs(s) ** (2 / P)
    arc = np.r_[0.0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    arc /= arc[-1]
    u = np.mod(u, 1.0)
    return np.c_[np.interp(u, arc, x), np.interp(u, arc, y)]


def inside(p, scale=1.0):
    return (
        np.abs(p[..., 0] / scale) ** P + np.abs(p[..., 1] / (ASPECT * scale)) ** P < 1
    )


def build_graph(rng):
    """Nodes (rim first) of a triangulated window, edges, triangles, start tangle."""
    rim_u = np.arange(RIM) / RIM
    rim = outline(rim_u)
    points = np.empty((INTERIOR, 2))
    count = 0
    while count < INTERIOR:
        batch = rng.uniform((-1, -ASPECT), (1, ASPECT), (256, 2))
        for p in batch[inside(batch, INNER)]:
            near = np.sum((points[:count] - p) ** 2, 1).min() if count else np.inf
            if near < SPACING**2 or np.sum((rim - p) ** 2, 1).min() < SPACING**2:
                continue
            points[count] = p
            count += 1
            if count == INTERIOR:
                break
    nodes = np.vstack([rim, points])
    triangles = Delaunay(nodes).simplices.astype(np.int64)
    # Orient every triangle counter-clockwise in the final drawing (model y is up).
    a, b, c = (nodes[triangles[:, k]] for k in range(3))
    flip = np.cross(b - a, c - a) < 0
    triangles[flip] = triangles[flip][:, [0, 2, 1]]
    edges = set()
    for a, b, c in triangles:
        for u, v in ((a, b), (b, c), (c, a)):
            edges.add((min(u, v), max(u, v)))
    edges = np.array(sorted(edges), dtype=np.int64)
    # The tangle: every node (rim included) dropped uniformly in the window.
    n = len(nodes)
    start = np.empty((n, 2))
    count = 0
    while count < n:
        batch = rng.uniform((-1, -ASPECT), (1, ASPECT), (4096, 2))
        batch = 0.97 * batch[inside(batch)]
        take = min(len(batch), n - count)
        start[count : count + take] = batch[:take]
        count += take
    return rim_u, edges, triangles, start


class Springs:
    """
    The spring flow of the interior with the rim held at `b`:
    dx/dτ = -(L_II x + L_IB b), solved in closed form from the eigenvectors of L_II.
    """

    def __init__(self, n, edges):
        weights = np.zeros((n, n))
        weights[edges[:, 0], edges[:, 1]] = 1.0
        weights[edges[:, 1], edges[:, 0]] = 1.0
        laplacian = np.diag(weights.sum(1)) - weights
        inner = np.arange(RIM, n)
        l_ii = laplacian[np.ix_(inner, inner)]
        l_ib = laplacian[np.ix_(inner, np.arange(RIM))]
        self.harmonic = -np.linalg.solve(l_ii, l_ib)  # Tutte: x_I = H b
        self.lam, self.modes = np.linalg.eigh(l_ii)

    def interior(self, start_inner, rim, tau):
        rest = self.harmonic @ rim
        offset = self.modes.T @ (start_inner - rest)
        return rest + self.modes @ (np.exp(-self.lam * tau)[:, None] * offset)


@njit(nogil=True, cache=True)
def crossings(x, edges):
    """Per edge, how many other edges it properly crosses (shared ends don't count)."""
    m = len(edges)
    count = np.zeros(m, np.int32)
    for i in range(m):
        a, b = edges[i, 0], edges[i, 1]
        ax, ay, bx, by = x[a, 0], x[a, 1], x[b, 0], x[b, 1]
        lox, hix = min(ax, bx), max(ax, bx)
        loy, hiy = min(ay, by), max(ay, by)
        for j in range(i + 1, m):
            c, d = edges[j, 0], edges[j, 1]
            if c == a or c == b or d == a or d == b:
                continue
            cx, cy, dx, dy = x[c, 0], x[c, 1], x[d, 0], x[d, 1]
            if max(cx, dx) < lox or min(cx, dx) > hix:
                continue
            if max(cy, dy) < loy or min(cy, dy) > hiy:
                continue
            d1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            d2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
            if d1 * d2 >= 0:
                continue
            d3 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx)
            d4 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx)
            if d3 * d4 >= 0:
                continue
            count[i] += 1
            count[j] += 1
    return count


def graph_distance(n, edges, source):
    """Breadth-first hop count from `source` to every node."""
    neighbours = [[] for _ in range(n)]
    for a, b in edges:
        neighbours[a].append(b)
        neighbours[b].append(a)
    dist = np.full(n, -1)
    dist[source] = 0
    frontier = [source]
    while frontier:
        nxt = []
        for u in frontier:
            for v in neighbours[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + 1
                    nxt.append(v)
        frontier = nxt
    return dist


class Motion:
    """Positions of every node as a pure function of the time in seconds."""

    def __init__(self, rim_u, edges, start):
        self.rim_u, self.edges, self.start = rim_u, edges, start
        self.rim = outline(rim_u)
        self.n = len(start)
        self.springs = Springs(self.n, edges)
        self.final = np.vstack([self.rim, self.springs.harmonic @ self.rim])
        # Each rim node glides to its place on the outline, in order round it.
        order = np.arange(RIM)
        span = PIN_END - PIN_START - PIN_GLIDE
        self.pin_at = PIN_START + span * order / (RIM - 1)
        self.log_tau = None

    def lens(self, seconds):
        """The rim after RELAX_END: dots sliding along the outline, order kept."""
        depth = LENS_DEPTH * smoothstep((seconds - RELAX_END) / 2.0)
        phase = (
            2 * np.pi * (LENS_WAVES * self.rim_u - LENS_SPEED * (seconds - RELAX_END))
        )
        shift = depth / (2 * np.pi * LENS_WAVES) * np.sin(phase)
        return outline(self.rim_u + shift)

    def rim_at(self, seconds):
        if seconds > RELAX_END:
            return self.lens(seconds)
        u = smoothstep((seconds - self.pin_at) / PIN_GLIDE)[:, None]
        return (1 - u) * self.start[:RIM] + u * self.rim

    def tau(self, seconds):
        if seconds <= RELAX_START:
            return 0.0
        if seconds >= RELAX_END:
            return np.inf
        # Eased in from exactly 0 with zero speed, so the springs let go without a jump.
        ease = smoothstep((seconds - RELAX_START) / 0.8)
        return ease * 10.0 ** float(self.log_tau(seconds))

    def at(self, seconds):
        rim = self.rim_at(seconds)
        tau = self.tau(seconds)
        if np.isinf(tau):
            inner = self.springs.harmonic @ rim
        else:
            inner = self.springs.interior(self.start[RIM:], rim, tau)
            # Land exactly on the drawing at RELAX_END (the leftover is far below a pixel).
            land = smoothstep((seconds - (RELAX_END - 0.6)) / 0.6)
            inner = (1 - land) * inner + land * self.final[RIM:]
        x = np.vstack([rim, inner])
        home = smoothstep((seconds - RETURN_START) / RETURN_TIME)
        return x + home * (self.start - x)

    def pace(self):
        """
        Spring time τ(s): log-paced from TAU_START to TAU_END, with the spring time at
        which this graph's last crossing disappears placed exactly at ZERO_AT.
        """
        rim = self.rim
        lo, hi = np.log10(0.05), np.log10(50.0)
        for _ in range(40):  # bisection on the (eventually monotone) crossing count
            mid = 0.5 * (lo + hi)
            inner = self.springs.interior(self.start[RIM:], rim, 10.0**mid)
            if crossings(np.vstack([rim, inner]), self.edges).sum() == 0:
                hi = mid
            else:
                lo = mid
        tau_zero = hi + 0.01
        logger.info(f"Last crossing goes at spring time τ = {10 ** tau_zero:.3f}")
        knots = [RELAX_START, RELAX_START + 0.9, ZERO_AT, RELAX_END]
        values = [
            np.log10(TAU_START),
            np.log10(TAU_START) + 1.0,
            tau_zero,
            np.log10(TAU_END),
        ]
        self.log_tau = PchipInterpolator(knots, values)


def light_times(motion, edges, triangles, rate=60):
    """
    The time each pane lights: just after the last moment (sampled at `rate` Hz) when
    it was folded over or any of its sides was crossed. Panes never go dark again.
    """
    index = {(int(a), int(b)): i for i, (a, b) in enumerate(edges)}
    sides = np.array(
        [
            [index[min(u, v), max(u, v)] for u, v in ((a, b), (b, c), (c, a))]
            for a, b, c in triangles
        ]
    )
    seconds = np.arange(int(RELAX_END * rate) + 2) / rate

    def dark(s):
        x = motion.at(s)
        free = crossings(x, edges) == 0
        a, b, c = (x[triangles[:, k]] for k in range(3))
        upright = np.cross(b - a, c - a) > 0
        return ~(upright & free[sides].all(1))

    with ThreadPoolExecutor(max_workers=16) as pool:
        darks = np.array(list(pool.map(dark, seconds)))
    last = np.where(darks.any(0), len(seconds) - 1 - np.argmax(darks[::-1], 0), -1)
    return np.where(last >= 0, seconds[np.maximum(last, 0)] + 1.0 / rate, 0.0), sides


# --- Text ------------------------------------------------------------------------


class Counter:
    """The crossing counter in Computer Modern, composed from cached digit masks."""

    def __init__(self, size=104):
        masks = {d: latex_mask(rf"$\mathrm{{{d}}}$", size) for d in "0123456789"}
        height = max(m.shape[0] for m in masks.values())
        self.cell = int(round(0.5 * size)) + 4
        self.digits = {}
        for d, m in masks.items():
            cell = np.zeros((height, self.cell), np.float32)
            left = (self.cell - m.shape[1]) // 2
            cell[height - m.shape[0] :, left : left + m.shape[1]] = m
            self.digits[d] = cell
        self.gap = np.zeros((height, int(0.22 * size)), np.float32)
        self.label = latex_mask(r"$\mathrm{c\,r\,o\,s\,s\,i\,n\,g\,s}$", 40)
        self.height = height

    def number(self, value):
        text = f"{value:,}"
        return np.hstack([self.gap if ch == "," else self.digits[ch] for ch in text])


def generate(settings: ImageProcessingSettings = None):
    """
    Tutte's spring embedding as a stained-glass window, a closed-form gradient flow.

    The graph is the Delaunay triangulation of RIM points evenly spaced (arc length)
    on a superellipse |x|^P + |y/ASPECT|^P = 1 plus INTERIOR Poisson-disc points
    inside it: planar, 3-connected, rim = outer face. Every node starts at a uniform
    random point of the window, shown as bare dots for DOTS_ONLY s; each link then
    grows in from both ends (start times spread over WEAVE_SPREAD s). From PIN_START to PIN_END the rim nodes glide
    (smoothstep, staggered round the outline) to their places b. Then the interior
    follows the spring flow dx_I/dτ = -(L_II x_I + L_IB b), whose solution is
    x_I(τ) = H b + V e^{-Λτ} Vᵀ (x_I(0) - H b) with H = -L_II⁻¹ L_IB (the Tutte /
    barycentric drawing) and L_II = V Λ Vᵀ, so a frame is a pure function of t. The
    spring time τ(s) is a monotone PCHIP in log τ from TAU_START at RELAX_START to
    TAU_END at RELAX_END (times a 0.8 s smoothstep, so τ starts at 0), with the τ at which the crossing count first reaches 0
    (bisection, up front) pinned to ZERO_AT; the last 0.6 s blend onto H b.

    After RELAX_END the rim nodes slide along the outline, u_j -> u_j + depth/(2πK)
    sin(2π(K u_j - ν t)), a travelling compression wave that keeps their cyclic order
    (depth < 1), and the interior is H b(t) exactly: still a Tutte drawing of a convex
    polygon, so it bends like a lens and never crosses.

    Each frame counts, per edge, the proper crossings with every other edge (numba,
    O(E²) with bounding-box rejection). Tangled edges take their final glass colour
    shifted by IRIDESCENCE cos(2 angle), brighter the more they cross; the bare dots
    twinkle (random frequencies and phases drawn up front) and a glint sweeps the
    tangle from GLINT_START, under a stronger bloom that settles as the glass forms. A triangle (pane) lights LIGHT_UP s after the last 60 Hz sample in
    which it was folded over or had a crossed side (computed up front), filled from
    the cyclic GLASS gradient by graph distance from the centre node, flowing outward
    at GLASS_FLOW; its sides turn to dark lead. At ZERO_AT a brightness ripple runs out
    by graph distance; from SHEEN_START a band of light sweeps diagonally across.
    Panes and lines are drawn with cv2 at 2x and downsampled, plus a Gaussian bloom;
    frames render on the thread pool. Counter, hook and the closing rule are LaTeX.

    It loops (t = frame / (FRAME_COUNT - 1); the last frame equals frame 0, which
    carries no hook text, drawn here from frame 1 instead of by render_frames): from SHATTER the panes and lead fade, the
    links retract last-in-first-out, and from RETURN_START every node eases straight
    back to its scattered start position; the dots' twinkle runs whole cycles per
    loop, so the last frame flows into frame 0.

    The soundtrack (STYLE, key from settings.audio_rng) is computed from the same
    crossing counts sampled at 60 Hz; see `soundtrack`. Posted with seed 0.
    """
    settings = settings or ImageProcessingSettings(1)
    rng = settings.rng

    rim_u, edges, triangles, start = build_graph(rng)
    motion = Motion(rim_u, edges, start)
    n = motion.n
    crossings(start, edges)  # compile before the thread pool starts
    start_count = crossings(start, edges)
    reference = start_count.max()
    logger.info(
        f"{n} nodes, {len(edges)} edges, {len(triangles)} panes, "
        f"{start_count.sum() // 2} crossings at the start"
    )
    motion.pace()
    lit_at, sides = light_times(motion, edges, triangles)
    logger.info(f"Panes light between {lit_at.min():.2f} s and {lit_at.max():.2f} s")

    rim_edge = (edges[:, 0] < RIM) & (edges[:, 1] < RIM)
    centre_node = RIM + int(np.argmin(np.sum(motion.final[RIM:] ** 2, 1)))
    hops = graph_distance(n, edges, centre_node).astype(np.float64)
    edge_hops = 0.5 * (hops[edges[:, 0]] + hops[edges[:, 1]])
    pane_hops = hops[triangles].mean(1)
    pane_phase = pane_hops / pane_hops.max()
    pane_gain = 0.74 + 0.26 * rng.uniform(0.0, 1.0, len(triangles))  # glass texture
    weave_at = DOTS_ONLY + WEAVE_SPREAD * rng.uniform(0.0, 1.0, len(edges))
    unweave_at = (
        UNWEAVE_START + WEAVE_SPREAD - (weave_at - DOTS_ONLY)
    )  # last in, first out
    twinkle_hz = rng.integers(12, 33, n) / DURATION  # whole cycles per loop
    twinkle_phase = rng.uniform(0.0, 2 * np.pi, n)
    edge_phase = edge_hops / edge_hops.max()
    # Which panes each edge borders, to turn it to lead as they light.
    edge_panes = [[] for _ in range(len(edges))]
    for t_i, s in enumerate(sides):
        for e in s:
            edge_panes[e].append(t_i)
    edge_lit_at = np.array([min(lit_at[p]) for p in edge_panes])

    glass_lut = palette_lut(GLASS, 512)[:, ::-1] * 255.0
    calm = np.array(hex_to_bgr(CALM), np.float32)
    lead = np.array(hex_to_bgr(LEAD), np.float32)
    rim_colour = np.array(hex_to_bgr(RIM_COLOUR), np.float32)
    bead = np.array(hex_to_bgr(BEAD), np.float32)
    text_colour = np.array(hex_to_bgr(TEXT_COLOUR), np.float32)

    # Background: near black with a faint halo behind the window.
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    rr = np.hypot((xx - CENTRE[0]) / SCALE, (yy - CENTRE[1]) / (ASPECT * SCALE)) / 1.2
    halo = np.exp(-(rr**2))[..., None]
    background = np.asarray(hex_to_bgr(BACKGROUND), np.float32)
    background = background + halo * (
        np.asarray(hex_to_bgr(HALO), np.float32) - background
    )

    counter = Counter()
    hook = None if os.environ.get("RP_NO_HOOK") else hook_masks(HOOK)
    rule = latex_mask(r"$x_i \;=\; \frac{1}{\deg\,i}\ \sum_{j\,\sim\,i}\ x_j$", 66)
    rule_note = latex_mask(
        r"$\mathrm{every\ dot\ at\ the\ average\ of\ its\ neighbours}$", 36
    )
    sheen_dir = np.array([0.55, 0.835])

    def to_px(x):
        px = CENTRE[0] + SCALE * x[:, 0]
        py = CENTRE[1] - SCALE * x[:, 1]
        return np.round(np.c_[px, py] * SS * (1 << SHIFT)).astype(np.int32)

    def render(frame):
        t = frame / (FRAME_COUNT - 1)  # t = 1 lands exactly on the t = 0 state
        seconds = t * DURATION
        dark = 1.0 - smoothstep((seconds - SHATTER) / 0.4)
        x = motion.at(seconds)
        count = crossings(x, edges)
        total = int(count.sum()) // 2
        free = count == 0

        # Panes.
        glow_on = smoothstep((seconds - lit_at) / LIGHT_UP) * dark
        lit = np.flatnonzero(glow_on > 0.004)
        phase = np.mod(pane_phase[lit] - GLASS_FLOW * seconds, 1.0)
        pane = glass_lut[(phase * 511).astype(int)]
        level = glow_on[lit] * pane_gain[lit]
        centroid = x[triangles[lit]].mean(1)
        ripple = np.exp(-(((seconds - ZERO_AT - 0.05 * pane_hops[lit]) / 0.2) ** 2))
        sweep = -2.2 + 4.4 * (seconds - SHEEN_START) / SHEEN_TIME
        sheen = np.exp(-(((centroid @ sheen_dir - sweep) / 0.22) ** 2))
        pane = pane * (0.82 * level)[:, None]
        boost = np.clip(0.75 * ripple + 0.55 * sheen, 0, 1)[:, None]
        pane = pane + boost * (255.0 - pane) * 0.8

        # Edges: scrambled glass while crossed (their own pane colour, shifted by
        # direction like oil on water), calm when free, lead once their panes light.
        p = x[edges]
        d = p[:, 1] - p[:, 0]
        length = np.hypot(d[:, 0], d[:, 1])
        angle = np.arctan2(d[:, 1], d[:, 0])
        hue = edge_phase - GLASS_FLOW * seconds + IRIDESCENCE * np.cos(2 * angle)
        colours = glass_lut[(np.mod(hue, 1.0) * 511).astype(int)]
        heat = np.log1p(count) / np.log1p(reference)
        dim = np.clip(0.06 / np.maximum(length, 1e-6), 0.35, 1.0) ** 0.8
        colours = colours * (dim * (0.75 + 0.35 * heat))[:, None]
        sweep = -2.4 + 4.8 * (seconds - GLINT_START) / GLINT_TIME
        middle = 0.5 * (p[:, 0] + p[:, 1])
        glint = np.exp(-(((middle @ sheen_dir - sweep) / 0.25) ** 2))
        colours = colours + 0.7 * glint[:, None] * (255.0 - colours)
        colours[free] = calm * 0.85
        leaded = smoothstep((seconds - edge_lit_at) / LIGHT_UP) * dark
        colours = colours + leaded[:, None] * (lead - colours)
        pinned = smoothstep((seconds - motion.pin_at.max() - PIN_GLIDE) / 0.4) * dark
        colours[rim_edge] += pinned * (rim_colour - colours[rim_edge])

        canvas = np.zeros((HEIGHT * SS, WIDTH * SS, 3), np.uint8)
        px = to_px(x)
        tri_px = px[triangles[lit]]
        for k in range(len(lit)):
            cv2.fillConvexPoly(
                canvas, tri_px[k], tuple(float(c) for c in pane[k]), cv2.LINE_AA, SHIFT
            )
        order = np.argsort(count, kind="stable")  # the most crossed on top
        # Each link grows from both of its dots until the halves meet.
        grown = smoothstep((seconds - weave_at) / WEAVE_GROW) * (
            1 - smoothstep((seconds - unweave_at) / WEAVE_GROW)
        )
        for e in order:
            g = grown[e]
            if g <= 0:
                continue
            a, b = edges[e]
            thick = 5 if rim_edge[e] else (3 if free[e] else 2)
            colour = tuple(float(c) for c in colours[e])
            if g >= 1:
                segments = ((px[a], px[b]),)
            else:
                step = (0.5 * g * (px[b] - px[a])).astype(np.int32)
                segments = ((px[a], px[a] + step), (px[b], px[b] - step))
            for p0, p1 in segments:
                cv2.line(
                    canvas, tuple(p0), tuple(p1), colour, thick, cv2.LINE_AA, SHIFT
                )
        # Beads in the tangle, fading as the glass takes over.
        beads = 1.0 - smoothstep((seconds - RELAX_START) / 4.0)
        beads += smoothstep((seconds - RETURN_START) / 0.8)
        if beads > 0:
            dot_sweep = -2.4 + 4.8 * (seconds - GLINT_START) / GLINT_TIME
            dot_glint = np.exp(-(((x @ sheen_dir - dot_sweep) / 0.25) ** 2))
            wave = 0.5 + 0.5 * np.sin(2 * np.pi * twinkle_hz * seconds + twinkle_phase)
            shine = np.clip(beads * (0.4 + 0.6 * wave**3 + 0.8 * dot_glint), 0, 1.4)
            # Larger while they are alone, settling as the links weave in.
            size = 3.0 + 2.0 * (1 - smoothstep((seconds - DOTS_ONLY) / 1.0))
            size += 2.0 * smoothstep((seconds - RETURN_START - 0.6) / 0.8)
            radius = int(size * (1 << SHIFT))
            for i in range(n):
                colour = tuple(float(c) for c in np.minimum(shine[i] * bead, 255))
                cv2.circle(canvas, tuple(px[i]), radius, colour, -1, cv2.LINE_AA, SHIFT)
        image = cv2.resize(canvas, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        image = image.astype(np.float32)
        glow = cv2.GaussianBlur(image, (0, 0), 9.0)
        bloom = 0.45 + 0.5 * (1 - smoothstep((seconds - RELAX_START) / 3.0))
        bloom += 0.5 * smoothstep((seconds - RETURN_START) / 1.0)
        image = background + image + bloom * glow

        # The counter (after the hook), then the rule.
        show = smoothstep((seconds - 3.0) / 0.4) * (
            1 - smoothstep((seconds - ZERO_AT - 1.3) / 0.5)
        )
        if show > 0:
            digits = counter.number(total)
            blit_mask(image, digits, WIDTH // 2, COUNTER_Y, text_colour, show, "centre")
            label_y = COUNTER_Y + counter.height + 18
            blit_mask(
                image,
                counter.label,
                WIDTH // 2,
                label_y,
                text_colour,
                0.7 * show,
                "centre",
            )
        rule_show = smoothstep((seconds - ZERO_AT - 1.7) / 0.7) * (
            1 - smoothstep((seconds - SHATTER + 0.6) / 0.5)
        )
        if rule_show > 0:
            blit_mask(image, rule, WIDTH // 2, 222, text_colour, rule_show, "centre")
            note_y = 222 + rule.shape[0] + 12
            blit_mask(
                image,
                rule_note,
                WIDTH // 2,
                note_y,
                text_colour,
                0.75 * rule_show,
                "centre",
            )

        image = np.clip(image, 0, 255).astype(np.uint8)
        # The hook, from the second frame on, so the first and last frames match.
        if hook and 1 <= frame < hook_frames():
            image = draw_hook(image, hook, hook_alpha(frame), HOOK_Y, HOOK_COLOUR)
        return image

    render_frames(settings, render, FRAME_COUNT)

    style_name = settings.audio_tag if settings.audio_tag in STYLES else STYLE
    totals = crossing_curve(motion, edges)
    track = soundtrack(totals, motion, edges, style_name, settings.audio_rng)
    settings.save_video(fps=FPS, crf=18, audio=track)
    gc.collect()


# --- Sound -----------------------------------------------------------------------


def crossing_curve(motion, edges, rate=60):
    """(seconds, total crossings) sampled at `rate` Hz, the same counts the frames show."""
    seconds = np.arange(int(DURATION * rate) + 1) / rate

    def total(s):
        return int(crossings(motion.at(s), edges).sum()) // 2

    with ThreadPoolExecutor(max_workers=16) as pool:
        totals = np.array(list(pool.map(total, seconds)))
    return seconds, totals


def halvings(curve, motion, edges):
    """
    (seconds, x) each time the crossing count first falls below start / 2^k, k = 1, 2,
    ..., and finally to 0; x (-1..1) is where the remaining crossings are, on average.
    """
    seconds, totals = curve
    start = totals[0]
    events, k = [], 1
    for s, total in zip(seconds, totals):
        if s < RELAX_START:
            continue
        while k <= np.log2(start) + 1 and total < start / 2**k:
            x = motion.at(s)
            count = crossings(x, edges)
            if count.sum():
                mid = 0.5 * (x[edges[:, 0], 0] + x[edges[:, 1], 0])
                where = float(np.average(mid, weights=count))
            else:
                where = 0.0
            events.append((s, where))
            k += 1
        if total == 0:
            break
    return events


def soundtrack(curve, motion, edges, style_name, rng):
    """
    Rise & resolve, computed from the crossing counts the frames show; the chord
    is released as the dots fly home, the voice falling back down it.

    While the rim nodes are pinned to the circle, every eighth one lands with a soft
    note of the style's voice, rising round the ring and panned to where it lands.
    Then each halving of the crossing count strikes the voice one scale step higher
    (from two steps under the root to two octaves above it), louder as it climbs,
    panned to where the remaining crossings are. Under it all an augmented
    (whole-tone) pad, fading as the crossings go, and a riser into ZERO_AT. When the
    last crossing goes, the home chord lands (strings and a sung "o" over the bass)
    and the voice rolls up the chord in time with the ripple; it rings to the end.
    """
    style = STYLES[style_name]
    root = int(rng.choice(style.roots))
    scale = Scale(root, style.mode)
    home = Scale(root, "major")
    kw = dict(circular=False)
    track = audio.silence(DURATION)
    hz = lambda midi: float(audio.midi_to_hz(midi))
    video = (FRAME_COUNT - 1) / FPS / DURATION  # model seconds -> video seconds
    zero = ZERO_AT * video

    # Pinning the rim.
    for j in range(0, RIM, 8):
        when = (motion.pin_at[j] + 0.8 * PIN_GLIDE) * video
        note = style.voice(scale.hz(j // 8 - 3), 0.32)
        audio.add(track, audio.pan(note, 0.75 * motion.rim[j, 0]), when, **kw)
    audio.add(track, style.bass(scale.hz(0, octave=-1), 0.35), 0.05, **kw)

    # The tension, thinning out as the crossings go.
    tension = Scale(root, "whole_tone").chord(0, 3)
    for i, (begin, end) in enumerate(
        ((0.0, zero), (0.0, 0.7 * zero), (0.0, 0.45 * zero))
    ):
        for note in tension:
            voice = audio.pad(
                hz(note + 12 * (i == 2)), end - begin, 0.09, 1.2, 1.4, 0.35
            )
            audio.add(track, voice, begin, **kw)
    audio.add(track, audio.riser(2.2, rng, 180.0, 1600.0, 0.22), zero - 2.2, **kw)

    # Every halving, one step up.
    events = halvings(curve, motion, edges)[:-1]  # the last (zero) gets the chord
    last = -np.inf
    for k, (when, x) in enumerate(events):
        when *= video
        if when - last < 0.1 or zero - when < 0.12:
            continue
        degree = int(round(-2 + 12 * k / max(1, len(events) - 1)))
        velocity = 0.5 + 0.4 * k / max(1, len(events) - 1)
        audio.add(
            track,
            audio.pan(style.voice(scale.hz(degree), velocity), 0.7 * x),
            when,
            **kw,
        )
        if k % 6 == 0:
            audio.add(track, style.bass(scale.hz(0, octave=-1), 0.3), when, **kw)
        last = when

    # Zero crossings: the home chord, and the voice rolling up it with the ripple.
    ring = RETURN_START + 1.0 - zero  # released as the dots fly home
    for note in home.chord(0, 3):
        audio.add(
            track,
            audio.strings(hz(note), ring - 1.2, 0.35, 0.05, 1.6, 0.45),
            zero,
            **kw,
        )
        audio.add(
            track,
            audio.choir(hz(note + 12), ring - 1.2, 0.25, 0.3, 1.6, "o"),
            zero,
            **kw,
        )
    audio.add(
        track, audio.pad(hz(root - 12), ring - 1.5, 0.15, 0.05, 1.8, 0.3), zero, **kw
    )
    audio.add(track, style.bass(home.hz(0, octave=-1), 0.6), zero, **kw)
    for i, note in enumerate(home.chord(0, 3, octave=1) + [home.note(0, 2)]):
        roll = style.voice(hz(note), 0.55 - 0.06 * i)
        audio.add(track, audio.pan(roll, 0.3 * (-1) ** i), zero + 0.14 * (i + 1), **kw)

    # The flight home: the voice falls back down the chord, quickly.
    for i, note in enumerate(reversed(home.chord(0, 3, octave=1) + [home.note(0, 2)])):
        fall = style.voice(hz(note), 0.42 - 0.05 * i)
        audio.add(track, audio.pan(fall, 0.3 * (-1) ** i), RETURN_START + 0.1 * i, **kw)

    logger.info(f"Soundtrack: {style_name}, root MIDI {root}, {len(events)} halvings")
    track = style.room(track, rng, circular=False)
    audio.fade(track, 0.0, FADE)
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
