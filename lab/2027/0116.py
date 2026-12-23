"""
Every Rubik's Cube Is 20 Moves From Solved

A Rubik's Cube can be scrambled into 43,252,003,274,489,856,000 different positions. In 2010
Tomas Rokicki, Herbert Kociemba, Morley Davidson and John Dethridge proved that every single
one of them can be solved in 20 moves or fewer, counting any twist of a face as one move. The
number is called God's number, and it took about 35 CPU-years of computer time, donated by
Google.

The cube in the video starts in the superflip: every corner home, every edge flipped. In 1995
Michael Reid showed that no solution of the superflip is shorter than 20 moves, so 20 is also
the least God's number could be. Here it is solved by a 20-move sequence, one glowing twist at
a time.

Listen: each twist plucks a string, its pitch set by the face that turns, over a hazy chord
that resolves the moment the cube is solved.

Made with Python, NumPy & OpenCV. Sound synthesized in NumPy.
#rubikscube #godsnumber #mathart #generativeart #randomplots
"""

import gc
from math import factorial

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
HOOK = "No Rubik's Cube needs\nmore than 20 moves"
HOOK_Y = 246
HOOK_COLOUR = "#f4f0e7"

DURATION = 15.0  # seconds, a one-shot
COVER_SECONDS = 6.43  # the frame shown on the profile grid
FRAME_COUNT = frame_count(DURATION)

# --- The maths -------------------------------------------------------------------------
# A 20-move (half-turn metric) solution of the superflip (Winter 1992; minimal, Reid 1995).
# The superflip is its own inverse, so the same sequence also makes it from a solved cube.
SEQUENCE = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2".split()
POSITIONS = 43_252_003_274_489_856_000  # checked in cube_states()
FACES = {  # face -> (axis, layer)
    "R": (0, 1),
    "L": (0, -1),
    "U": (1, 1),
    "D": (1, -1),
    "F": (2, 1),
    "B": (2, -1),
}

# --- Timeline (s) ---------------------------------------------------------------------
SOLVE0 = 0.25  # the first twist starts here
MOVE_T = 0.255  # s per twist (the last ends at 5.35 s)
SOLVED_AT = SOLVE0 + len(SEQUENCE) * MOVE_T
YAW0, YAW_RATE = -0.72, 0.30  # rad, rad/s: the cube turns from frame 0
PITCH = 0.52  # rad: we look down on it
TUMBLE = (6.0, 10.6)  # one full somersault, showing every face solved
PUSH = (10.4, 14.6, 0.06)  # a slow push-in at the end
NUMBER_IN = 2.95
TEXT_A = (-1.0, 5.55)  # the move list under the cube
TEXT_B = (5.65, 9.85)  # "every one ...", God's number
TEXT_C = (10.0, 14.45)  # proved 2010, 35 CPU-years
FADE_OUT = 0.4

# --- Layout (px) ------------------------------------------------------------------------
CX, CY = WIDTH // 2, 850  # cube centre on screen
FOCAL, DIST = 1320.0, 10.0  # camera
HALF = 540  # half-size of the cube's render window at 1x
SS = 2  # supersampling
NUMBER_Y, POS_Y = 252, 330
BAND_Y = 1300  # first line under the cube
SEQ_Y, SEQ_DY, SEQ_CELL = 1376, 68, 98

# --- Look: dark glass, glowing stickers (linear RGB) ----------------------------------
STICKER = {
    (1, 1): (0.80, 0.84, 0.92),  # U white
    (1, -1): (1.0, 0.70, 0.04),  # D yellow
    (2, 1): (0.08, 0.95, 0.38),  # F green
    (2, -1): (0.10, 0.36, 1.10),  # B blue
    (0, 1): (1.10, 0.10, 0.12),  # R red
    (0, -1): (1.10, 0.42, 0.04),  # L orange
}
BODY = np.array([0.012, 0.016, 0.03])
RIM = np.array([0.55, 0.75, 1.1])
BG_TOP = np.array([0.006, 0.008, 0.022])
BG_GLOW = np.array([0.03, 0.035, 0.07])
EXPOSURE = 1.45
TEXT_WHITE = np.array([0.96, 0.95, 0.92])
TEXT_GOLD = np.array([1.0, 0.80, 0.38])
TEXT_DIM = np.array([0.45, 0.47, 0.55])
WORKERS = 6  # two other renders share this machine

# --- Sound --------------------------------------------------------------------------
ROOT = 50  # D3, D major
STYLE = "harp over a resolving pad"
FACE_DEGREE = {"D": 0, "L": 1, "B": 2, "F": 4, "R": 5, "U": 7}


def rotation(axis: int, quarter_turns: float) -> np.ndarray:
    """Rotation by quarter_turns * 90 degrees about a coordinate axis (right-handed)."""
    a = 0.5 * np.pi * quarter_turns
    c, s = np.cos(a), np.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    r = np.eye(3)
    r[i, i], r[i, j], r[j, i], r[j, j] = c, -s, s, c
    return r


def twist(move: str) -> tuple[int, int, float]:
    """(axis, layer, quarter turns about the +axis) of a move in Singmaster notation.
    A plain move is clockwise seen from outside the face, i.e. -90 degrees about its
    outward normal."""
    axis, layer = FACES[move[0]]
    amount = 2 if move.endswith("2") else (-1 if move.endswith("'") else 1)
    return axis, layer, -amount * layer


def cube_states():
    """
    Cubie positions and orientations before each twist of SEQUENCE, starting from the
    superflip. Checks the facts on screen: the start is the superflip (all corners home
    and unturned, all edges home and flipped), the sequence solves it, and the number of
    positions is 8! 3^7 12! 2^11 / 2.
    """
    assert factorial(8) * 3**7 * factorial(12) * 2**11 // 2 == POSITIONS
    homes = [np.array(p) for p in np.ndindex(3, 3, 3) if p != (1, 1, 1)]
    homes = [h - 1 for h in homes]

    def apply(state, move):
        axis, layer, q = twist(move)
        r = np.rint(rotation(axis, q)).astype(int)
        pos, rot = state
        pos, rot = pos.copy(), rot.copy()
        for k in range(len(pos)):
            if pos[k][axis] == layer:
                pos[k] = r @ pos[k]
                rot[k] = r @ rot[k]
        return pos, rot

    solved = (np.array(homes), np.array([np.eye(3, dtype=int)] * len(homes)))
    state = solved
    for move in SEQUENCE:  # solved -> superflip (the superflip is its own inverse)
        state = apply(state, move)
    pos, rot = state
    for k, h in enumerate(homes):
        assert (pos[k] == h).all()
        nonzero = np.count_nonzero(h)
        if nonzero == 3:
            assert (rot[k] == np.eye(3)).all()
        if nonzero == 2:
            d1, d2 = [np.eye(3, dtype=int)[a] * h[a] for a in np.flatnonzero(h)]
            assert (rot[k] @ d1 == d2).all() and (rot[k] @ d2 == d1).all()
    states = [state]
    for move in SEQUENCE:
        states.append(apply(states[-1], move))
    shown = [k for k, h in enumerate(homes) if np.count_nonzero(h) > 1]  # centres turn
    assert (states[-1][0] == solved[0]).all()
    assert (states[-1][1][shown] == solved[1][shown]).all()
    logger.info(
        f"Superflip checked; {len(SEQUENCE)} moves solve it; {POSITIONS:,} positions"
    )
    return homes, states


def rounded_square(n_side: int = 6, radius: float = 0.32) -> np.ndarray:
    """A rounded square in [-1, 1]^2 as a closed polygon (counter-clockwise)."""
    pts = []
    for cx, cy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for a in np.linspace(a0, a0 + 90, n_side):
            r = np.radians(a)
            pts.append(
                (
                    cx * (1 - radius) + radius * np.cos(r),
                    cy * (1 - radius) + radius * np.sin(r),
                )
            )
    return np.array(pts)


def fit_mask(mask: np.ndarray, max_width: int) -> np.ndarray:
    if mask.shape[1] <= max_width:
        return mask
    scale = max_width / mask.shape[1]
    size = (max_width, int(round(mask.shape[0] * scale)))
    return cv2.resize(mask, size, interpolation=cv2.INTER_AREA)


def text(tex: str, size: float, max_width: int = 1000) -> np.ndarray:
    return fit_mask(latex_mask(tex, size), max_width)


def generate(settings: ImageProcessingSettings = None):
    """
    God's number: every Rubik's Cube position is at most 20 face turns from solved
    (Rokicki, Kociemba, Davidson, Dethridge 2010). One-shot: a glass cube starts in the
    superflip and is solved by the 20-move half-turn-metric sequence
    U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2 (its own inverse, since the
    superflip is central in the cube group).

    Data: cube_states() tracks the 26 cubies (integer position and 3x3 integer rotation)
    before each twist, asserting that the start is the superflip, that the sequence
    solves it and that 8! 3^7 12! 2^11 / 2 = 43,252,003,274,489,856,000.

    Time: twist k runs over [SOLVE0 + k MOVE_T, + MOVE_T] with a smoothstep over 85% of
    the slot, so the frame is a pure function of t: state k plus the moving layer
    rotated by the eased fraction. The cube yaws at YAW_RATE from frame 0, does one
    eased somersault (TUMBLE) after the solve, and the camera pushes in at the end.

    Pixels (NumPy + cv2 on a thread pool, WORKERS threads): perspective projection;
    cubies sorted far to near, front faces only. Each cubie is a dark glass block (face
    shade from Lambert + Blinn specular, edges outlined with a fresnel rim light); each
    sticker a rounded square of emissive glass with three insets shifted toward the
    light (a domed gradient) and a small glint whose strength follows the specular.
    Drawn at 2x in a window around the cube, downsampled with INTER_AREA, then a
    three-scale bloom of everything above a threshold, a flash when the cube is solved,
    1 - exp(-x) tone mapping. Text: LaTeX masks (common.video.latex_mask) over a soft
    dark halo. The posted video is `--seed 0` (nothing in the picture is random; the
    soundtrack's humanising and reverb use settings.audio_rng).

    Sound: `soundtrack`, one plucked note per twist (pitch from the face, an octave
    doubled for half turns, pan from the face's side) over a whole-tone pad that
    resolves to D major with strings and choir at the solve.
    """
    settings = settings or ImageProcessingSettings(1)
    homes, states = cube_states()

    # --- geometry, built once ---------------------------------------------------------
    a_body, a_stick = 0.47, 0.475  # half-size of a cubie, sticker plane offset
    corner = np.array(list(np.ndindex(2, 2, 2)), float) * 2 - 1
    face_quads = []  # (normal, 4 local vertices), counter-clockwise from outside
    for axis in range(3):
        for sign in (1, -1):
            e1 = np.eye(3)[(axis + 1) % 3]
            e2 = np.eye(3)[(axis + 2) % 3]
            n = np.eye(3)[axis] * sign
            quad = [
                n * a_body + (u * e1 + v * e2) * a_body
                for u, v in ((1, 1), (-1, 1), (-1, -1), (1, -1))
            ]
            face_quads.append((axis, sign, n, e1, e2, np.array(quad)))
    del corner
    shape = rounded_square()
    stickers = []  # per cubie: list of (face index, colour)
    for h in homes:
        own = []
        for f, (axis, sign, *_rest) in enumerate(face_quads):
            if h[axis] == sign:
                own.append((f, np.array(STICKER[(axis, sign)])))
        stickers.append(own)

    # --- background, built once ----------------------------------------------------
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float32)
    glow = np.exp(-(((xx - CX) / 620) ** 2) - ((yy - (CY + 60)) / 700) ** 2)
    floor = np.exp(-(((xx - CX) / 360) ** 2) - ((yy - (CY + 430)) / 70) ** 2)
    background = (
        BG_TOP[None, None, :]
        + glow[..., None] * BG_GLOW
        + floor[..., None] * np.array([0.03, 0.04, 0.08])
    ).astype(np.float32)
    del yy, xx, glow, floor

    # --- text, built once -----------------------------------------------------------
    number = text(r"$43{,}252{,}003{,}274{,}489{,}856{,}000$", 84, 1000)
    positions = text(r"$\mathrm{positions\ of\ a\ Rubik\text{'}s\ Cube}$", 56)
    label_a = text(r"$\mathrm{the\ superflip\ needs\ all\ 20\ moves}$", 52)
    line_b1 = text(r"$\mathrm{all\ solvable\ in\ 20\ moves\ or\ fewer}$", 56)
    line_b2 = text(r"$\mathrm{God\text{'}s\ number} = 20$", 88)
    line_c1 = text(r"$\mathrm{proved\ by\ computer\ in\ 2010}$", 56)
    line_c2 = text(r"$\mathrm{35\ CPU\ years{,}\ donated\ by\ Google}$", 56)

    def token_tex(move):
        face = move[0]
        if move.endswith("2"):
            return rf"$\mathrm{{{face}2}}$"
        if move.endswith("'"):
            return rf"$\mathrm{{{face}}}\text{{'}}$"
        return rf"$\mathrm{{{face}}}$"

    tokens = [latex_mask(token_tex(m), 60) for m in SEQUENCE]
    for name, m in (("number", number), ("positions", positions), ("god", line_b2)):
        logger.info(f"text {name}: {m.shape[1]} x {m.shape[0]} px")

    # --- per-frame helpers --------------------------------------------------------------
    def layer_angle(s):
        """State index and the moving layer's partial rotation at time s."""
        u = (s - SOLVE0) / MOVE_T
        if u <= 0:
            return 0, None
        if u >= len(SEQUENCE):
            return len(SEQUENCE), None
        k = int(u)
        f = float(smoothstep((u - k) / 0.85))
        axis, layer, q = twist(SEQUENCE[k])
        return k, (axis, layer, rotation(axis, q * f))

    def view(s):
        yaw = YAW0 + YAW_RATE * s
        tumble = (
            2 * np.pi * float(smoothstep((s - TUMBLE[0]) / (TUMBLE[1] - TUMBLE[0])))
        )
        cy, sy = np.cos(yaw), np.sin(yaw)
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        p = PITCH + tumble
        cp, sp = np.cos(p), np.sin(p)
        rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        return rx @ ry

    def light(s):
        phi = 2.2 + 0.25 * s
        v = np.array([0.55 * np.cos(phi), 0.75, 0.55 + 0.25 * np.sin(phi)])
        return v / np.linalg.norm(v)

    def draw_cube(s):
        """The cube, linear RGB float32, in the (2 HALF)^2 window around (CX, CY)."""
        size = 2 * HALF * SS
        img = np.zeros((size, size, 3), np.float32)
        k, moving = layer_angle(s)
        pos, rot = states[k]
        V = view(s)
        L = light(s)
        Hv = L + np.array([0, 0, 1.0])
        Hv /= np.linalg.norm(Hv)
        push = 1 + PUSH[2] * float(smoothstep((s - PUSH[0]) / (PUSH[1] - PUSH[0])))
        f = FOCAL * push * SS

        def project(P):  # camera-space points (N, 3) -> window pixels (N, 2)
            z = DIST - P[:, 2]
            return np.stack(
                [size / 2 + f * P[:, 0] / z, size / 2 - f * P[:, 1] / z], axis=1
            )

        cubies = []
        for c in range(len(homes)):
            M = rot[c].astype(float)
            t = pos[c].astype(float)
            if moving is not None and pos[c][moving[0]] == moving[1]:
                M = moving[2] @ M
                t = moving[2] @ t
            M = V @ M
            t = V @ t
            cubies.append((t[2], c, M, t))
        cubies.sort(key=lambda e: e[0])  # far (low z) first

        for _, c, M, t in cubies:
            for f_i, (axis, sign, n, e1, e2, quad) in enumerate(face_quads):
                nc = M @ n
                centre = t + nc * a_body
                to_cam = np.array([0, 0, DIST]) - centre
                if nc @ to_cam <= 0:
                    continue
                pts = project(quad @ M.T + t)
                lam = max(float(nc @ L), 0.0)
                spec = max(float(nc @ Hv), 0.0) ** 40
                fres = (1 - max(float(nc @ to_cam / np.linalg.norm(to_cam)), 0)) ** 2
                own = [col for fi, col in stickers[c] if fi == f_i]
                body = BODY * (1 + 2.5 * lam) + 0.12 * spec
                if own:
                    body = body + 0.03 * own[0]
                poly = np.round(pts * 4).astype(
                    np.int32
                )  # 2 bits of sub-pixel precision
                cv2.fillPoly(img, [poly], body.tolist(), cv2.LINE_8, 2)
                rim = RIM * (0.18 + 1.4 * fres + 0.6 * spec)
                cv2.polylines(img, [poly], True, rim.tolist(), 2 * SS, cv2.LINE_8, 2)
                if not own:
                    continue
                colour = own[0]
                Ll = M.T @ L  # the light in the cubie's frame
                off = np.array([Ll @ e1, Ll @ e2])
                base = colour * (0.42 + 0.34 * lam) + 0.25 * spec
                for level, (scale, shift, gain) in enumerate(
                    (
                        (0.80, 0.0, 1.0),
                        (0.66, 0.06, 1.18),
                        (0.52, 0.10, 1.36),
                        (0.36, 0.13, 1.45),
                    )
                ):
                    uv = shape * scale + off * shift
                    P = (
                        n * a_stick + uv[:, :1] * e1 * a_body + uv[:, 1:] * e2 * a_body
                    ) @ M.T + t
                    col = base * gain if level else base
                    sp = np.round(project(P) * 4).astype(np.int32)
                    cv2.fillPoly(img, [sp], col.tolist(), cv2.LINE_8, 2)
                # the glint: a small bright spot toward the light, strong at the specular
                g = 0.25 + 2.2 * max(float(nc @ Hv), 0.0) ** 10
                uv = shape * 0.14 + off * 0.42 + np.array([-0.1, 0.1])
                P = (
                    n * a_stick + uv[:, :1] * e1 * a_body + uv[:, 1:] * e2 * a_body
                ) @ M.T + t
                sp = np.round(project(P) * 4).astype(np.int32)
                cv2.fillPoly(img, [sp], (colour * 0.4 + g).tolist(), cv2.LINE_8, 2)
        return cv2.resize(img, (2 * HALF, 2 * HALF), interpolation=cv2.INTER_AREA)

    def bloom(img):
        bright = np.maximum(img - 0.35, 0)
        small = cv2.resize(
            bright, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA
        )
        b = (
            0.5 * cv2.GaussianBlur(small, (0, 0), 2.0)
            + 0.35 * cv2.GaussianBlur(small, (0, 0), 7.0)
            + 0.25 * cv2.GaussianBlur(small, (0, 0), 22.0)
        )
        return cv2.resize(b, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)

    def fade(s, a, b, ramp=0.4):
        return float(smoothstep((s - a) / ramp) * (1 - smoothstep((s - b) / ramp)))

    def render(frame: int):
        s = DURATION * frame / (FRAME_COUNT - 1)
        img = background.copy()
        cube = draw_cube(s)
        img[CY - HALF : CY + HALF, CX - HALF : CX + HALF] += cube
        flash = 0.0
        if s > SOLVED_AT - 0.05:
            flash = 0.9 * np.exp(-(s - SOLVED_AT) / 0.45)
        img += (0.9 + flash) * bloom(img)
        img = 1 - np.exp(-EXPOSURE * img)

        # --- text layer, in display space ---------------------------------------------
        white = np.zeros((HEIGHT, WIDTH), np.float32)
        gold = np.zeros_like(white)
        dim = np.zeros_like(white)

        def put(layer, mask, x, y, alpha, anchor="centre"):
            if alpha > 0.002:
                blit_mask(layer[..., None], mask, int(x), int(y), (1.0,), alpha, anchor)

        a_num = float(smoothstep((s - NUMBER_IN) / 0.4))
        put(gold, number, CX, NUMBER_Y, a_num)
        put(
            white, positions, CX, POS_Y, float(smoothstep((s - NUMBER_IN - 0.15) / 0.4))
        )
        a_seq = fade(s, *TEXT_A)
        put(white, label_a, CX, BAND_Y, a_seq)
        k_now = (s - SOLVE0) / MOVE_T
        for i, m in enumerate(tokens):
            row, col = divmod(i, 10)
            x = CX + (col - 4.5) * SEQ_CELL
            y = SEQ_Y + row * SEQ_DY
            if k_now >= i + 1:
                layer, a = dim, 1.0
            elif k_now >= i:
                layer, a = gold, 1.0
            else:
                layer, a = white, 0.85
            put(layer, m, x, y, a_seq * a)
        a_b = fade(s, *TEXT_B)
        put(white, line_b1, CX, BAND_Y, a_b)
        put(gold, line_b2, CX, BAND_Y + 76, a_b)
        a_c = fade(s, *TEXT_C)
        put(white, line_c1, CX, BAND_Y, a_c)
        put(white, line_c2, CX, BAND_Y + 76, a_c)

        ink = white + gold + dim
        small = cv2.resize(ink, (WIDTH // 4, HEIGHT // 4), interpolation=cv2.INTER_AREA)
        halo = 3.0 * cv2.GaussianBlur(small, (0, 0), 3.5) + 2.0 * cv2.GaussianBlur(
            small, (0, 0), 10.0
        )
        halo = np.clip(cv2.resize(halo, (WIDTH, HEIGHT)), 0, 1)
        img *= 1 - 0.9 * halo[..., None]
        img += (
            white[..., None] * TEXT_WHITE
            + gold[..., None] * TEXT_GOLD
            + dim[..., None] * TEXT_DIM
        )
        out = 1 - float(smoothstep((s - (DURATION - FADE_OUT)) / FADE_OUT))
        return np.clip(255.0 * img * out, 0, 255).astype(np.uint8)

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
    Ambient, one-shot, from the solve itself. A soft pad holds a whole-tone chord (no
    home) while the cube is scrambled; each twist plucks a harp string at its start time
    (SOLVE0 + k MOVE_T), the pitch set by the turning face (D low ... U high, D major),
    half turns doubled an octave up, panned by the face's side. At SOLVED_AT the pad
    resolves to D major with strings and a low choir, and a rolled harp chord rings out.
    A few sparse plucks echo the opening moves during the somersault and the closing text.
    One-shot: circular=False everywhere, master(loop=False).
    """
    kw = dict(circular=False)
    track = audio.silence(DURATION)
    scale = Scale(ROOT, "major")
    hz = lambda m: float(audio.midi_to_hz(m))  # noqa: E731

    # the bed: a whole-tone haze, then home
    for m in (ROOT, ROOT + 4, ROOT + 8, ROOT + 14):
        audio.add(
            track, audio.pad(hz(m), SOLVED_AT + 0.3, 0.17, 0.4, 1.2, 0.35), 0.0, **kw
        )
    home_len = DURATION - SOLVED_AT
    for m in (ROOT - 12, ROOT, ROOT + 7, ROOT + 16):
        audio.add(
            track, audio.pad(hz(m), home_len, 0.2, 0.6, 2.5, 0.3), SOLVED_AT, **kw
        )
    for m in (ROOT, ROOT + 4, ROOT + 7):
        audio.add(
            track,
            audio.strings(hz(m), home_len - 1.0, 0.16, 1.2, 2.0, 0.35),
            SOLVED_AT,
            **kw,
        )
    audio.add(
        track,
        audio.choir(hz(ROOT - 12), home_len - 0.8, 0.2, 1.4, 2.0, "o"),
        SOLVED_AT,
        **kw,
    )

    # one pluck per twist
    pans = {"R": 0.5, "L": -0.5, "U": 0.0, "D": 0.0, "F": -0.2, "B": 0.2}
    for k, move in enumerate(SEQUENCE):
        when = SOLVE0 + k * MOVE_T + rng.normal(0, 0.004)
        degree = FACE_DEGREE[move[0]]
        v = 0.42 if move.endswith("2") else (0.32 if move.endswith("'") else 0.38)
        note = audio.pluck(scale.hz(degree, 0), v, 3.0)
        audio.add(track, audio.pan(note, pans[move[0]]), max(when, 0.0), **kw)
        if move.endswith("2"):
            high = audio.pluck(scale.hz(degree, 1), 0.2, 2.5)
            audio.add(
                track, audio.pan(high, -pans[move[0]]), max(when, 0.0) + 0.02, **kw
            )
    # solved: a rolled D major chord
    for i, degree in enumerate((0, 2, 4, 7, 9)):
        note = audio.pluck(
            scale.hz(degree, 0 if degree < 7 else 0), 0.5 - 0.04 * i, 5.0
        )
        audio.add(track, audio.pan(note, -0.4 + 0.2 * i), SOLVED_AT + 0.07 * i, **kw)
    # sparse echoes under the somersault and the closing text
    for t, degree in ((7.0, 7), (8.3, 4), (9.6, 9), (11.2, 5), (12.6, 7), (13.6, 4)):
        note = audio.pluck(scale.hz(degree, 0), 0.26, 3.5)
        audio.add(
            track,
            audio.pan(note, 0.3 if degree % 2 else -0.3),
            t + rng.normal(0, 0.01),
            **kw,
        )

    track = audio.highpass(track, 60.0, circular=False)
    track = audio.lowpass(track, 7000.0, circular=False)
    track = audio.delay(track, 0.51, feedback=0.3, wet=0.14, circular=False)
    track = audio.reverb(track, rng, rt60=4.0, wet=0.42, tone=4200.0, circular=False)
    logger.info(f"Soundtrack: {STYLE}, {len(SEQUENCE)} twists")
    return audio.master(track, loop=False)


if __name__ == "__main__":
    generate()
