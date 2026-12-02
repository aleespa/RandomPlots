"""
193,000 Theorems a Computer Has Checked

Every dot is a theorem in Mathlib, the open-source library of mathematics written in the
proof language Lean, where a computer checks every step of every proof.

At the centre is Lean itself: its logic and its three axioms (propositional
extensionality, the axiom of choice, quotient soundness). Everything else is built on top.
The further out a dot sits, the longer the chain of files beneath it, more than 150
imports deep at the edge. Each direction is one field: algebra, analysis, topology, number theory, category
theory and more.

The map grows from the first files in 2014 to today, each dot appearing in the year its
file was begun. Gold pins mark famous theorems as they arrive: quadratic reciprocity, the
fundamental theorem of algebra, the central limit theorem, Dirichlet's theorem on primes,
with the year each arrived and the people who formalised it. The faint threads are
imports: one file building on another.

Today: 193,000 theorems, 70,000 definitions and 2.4 million lines, written by more than
650 people. Dates come from each file's copyright line, so they are good to about a year.

Listen: a slow piano piece in A minor, written after Rachmaninoff's Étude-tableau Op. 39
No. 2. The left hand rocks like the sea and reaches wider as the library grows, under the
old Dies irae chant, and it turns to A major as the year becomes today.

Send this to someone who thinks maths is already finished.

Made with Python & PyTorch, from Mathlib's own source files. Sound synthesized in NumPy.
#leanprover #mathlib #formalproof #mathart #randomplots
"""

import os
import re
import subprocess
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np
import torch
from loguru import logger
from scipy.interpolate import PchipInterpolator

from common import audio
from common.gpu import select_device, splat, wide_blur
from common.image_processing import ImageProcessingSettings
from common.video import (
    FPS,
    HEIGHT,
    WIDTH,
    blit_mask,
    frame_count,
    hex_to_bgr,
    latex_mask,
    palette_lut,
    render_frames,
    smoothstep,
)

DURATION = 36.0  # seconds
FRAME_COUNT = frame_count(DURATION)

HOOK = "Every dot is a theorem a computer has checked"
HOOK_Y = 470
HOOK_COLOUR = "#f4f0e7"

# Mathlib's master branch, cloned next to this repository (see generate()).
MATHLIB = Path(__file__).resolve().parents[3] / "mathlib4"
CACHE_DIR = Path("outputs") / "_cache"

BACKGROUND = "#04050a"
INK = "#f4f0e7"
GOLD = "#ffd37a"
PALETTE = [  # around the flower, petal by petal
    "#5fc9c9",
    "#4f8fe8",
    "#7a6cf0",
    "#b46ee0",
    "#e0699f",
    "#f0805c",
    "#e8b45a",
    "#a8d46a",
    "#5fc9c9",
]

# Petals around the flower, related fields next to each other. Folders not listed
# (Tactic, Lean, Util, Control, ...) form an unlabelled petal of their own.
AREAS = [
    ("Logic", "Logic"),
    ("SetTheory", r"Set\ theory"),
    ("Order", "Order"),
    ("Data", "Data"),
    ("Combinatorics", "Combinatorics"),
    ("Computability", None),
    ("ModelTheory", None),
    ("CategoryTheory", r"Category\ theory"),
    ("AlgebraicTopology", None),
    ("AlgebraicGeometry", r"Algebraic\ geometry"),
    ("RingTheory", r"Ring\ theory"),
    ("FieldTheory", None),
    ("NumberTheory", r"Number\ theory"),
    ("RepresentationTheory", None),
    ("GroupTheory", r"Group\ theory"),
    ("Algebra", "Algebra"),
    ("LinearAlgebra", r"Linear\ algebra"),
    ("Geometry", "Geometry"),
    ("Topology", "Topology"),
    ("Analysis", "Analysis"),
    ("MeasureTheory", r"Measure\ theory"),
    ("Probability", "Probability"),
    ("Dynamics", None),
    ("InformationTheory", None),
]
OTHER = len(AREAS)  # index of the catch-all petal
PETAL_GAP = 0.012  # radians of empty space between neighbouring petals

# Famous theorems (titles and declarations from Mathlib's docs/100.yaml and 1000.yaml,
# formalisers from their `authors` fields), pinned when their file appears.
LANDMARKS = [
    (r"Infinitude\ of\ primes", "Nat.exists_infinite_primes", "Jeremy Avigad"),
    (
        r"Schr\ddot{o}der{-}Bernstein\ theorem",
        "Function.Embedding.schroeder_bernstein",
        "Mario Carneiro",
    ),
    (r"Tychonoff\text{'}s\ theorem", "isCompact_pi_infinite", None),
    (
        r"Quadratic\ reciprocity",
        "legendreSym.quadratic_reciprocity",
        "Chris Hughes",
    ),
    (r"Sylow\ theorems", "Sylow.exists_subgroup_card_pow_prime", "Chris Hughes"),
    (r"Fundamental\ theorem\ of\ algebra", "Complex.exists_root", "Chris Hughes"),
    (
        r"Banach\ fixed{-}point\ theorem",
        "ContractingWith.exists_fixedPoint",
        None,
    ),
    (
        r"Fundamental\ theorem\ of\ calculus",
        "intervalIntegral.integral_eq_sub_of_hasDeriv_right_of_le",
        "Yury Kudryashov",
    ),
    (r"Cayley{-}Hamilton\ theorem", "Matrix.aeval_self_charpoly", "Kim Morrison"),
    (
        r"Hall\text{'}s\ marriage\ theorem",
        "Finset.all_card_le_biUnion_card_iff_exists_injective",
        None,
    ),
    (
        r"Hilbert\text{'}s\ Nullstellensatz",
        "MvPolynomial.vanishingIdeal_zeroLocus_eq_radical",
        None,
    ),
    (
        r"Strong\ law\ of\ large\ numbers",
        "ProbabilityTheory.strong_law_ae",
        r"S\acute{e}bastien Gou\ddot{e}zel",
    ),
    (r"Stirling\text{'}s\ formula", "Stirling.tendsto_stirlingSeq_sqrt_pi", None),
    (
        r"Central\ limit\ theorem",
        "ProbabilityTheory.tendstoInDistribution_inv_sqrt_mul_sum_sub",
        None,
    ),
    (
        r"Dirichlet\text{'}s\ theorem\ on\ primes",
        "Nat.infinite_setOfPred_prime_and_eq_mod",
        "David Loeffler, Michael Stoll",
    ),
    (
        r"Descartes\text{'}\ rule\ of\ signs",
        "Polynomial.roots_countP_pos_le_signVariations",
        "Alex Meiburg",
    ),
    (
        r"Picard{-}Lindel\ddot{o}f\ theorem",
        "IsPicardLindelof.exists_eq_forall_mem_Icc_hasDerivWithinAt",
        None,
    ),
]

# Story time: the library's date T(t) at video second t.
GROW_T = (0.0, 3.0, 16.0, 28.5)
GROW_Y = (2014.6, 2017.0, 2021.9, 2026.9)
GROW_END = GROW_T[-1]
FLASH = 0.35  # years for a new dot to cool from white to its petal's colour
SLIDE = 0.07  # a new dot slides outward this share of its radius as it cools
LABEL_HOLD = 3.0  # seconds a landmark's label stays up
LABEL_OUT = 130  # px from a pin to its label, away from the centre
AXIOMS_INTRO = (0.5, 4.4)  # the centre is named
FINALE = 29.2  # petal names, depth rings, the closing panel
CREDIT_IN = 31.8

TITLE = "The growth of Mathlib"
TITLE_Y = 222
YEAR_Y = 318
CENTRE = (WIDTH / 2, 1250.0)
RADIUS = 450.0  # screen radius of the deepest file at zoom 1
R_IN = 0.035  # radius of import depth 0 (the axioms sit at the centre)
DEPTH_POWER = 0.9  # radius = R_IN + (1 - R_IN) (depth / max depth)^DEPTH_POWER
RINGS = (50, 100, 150, 200)  # import depths marked at the end
ZOOM_MAX = 6.0
PAN = 0.4  # the camera leans this share of the way towards where the map grows
PAN_SMOOTH = 1.3  # seconds
SPIN = np.deg2rad(14.0)  # the flower turns slowly over the whole video
EXPOSURE = 1.0
BLOOM = (0.55, 0.35)
DOT_GAIN = 0.38
THREAD_GAIN = 0.1
THREAD_PX = 1.6  # thread sample spacing in screen px at its closest view
META = {"Tactic", "Lean", "Util", "Testing", "Control", "Init", "Deprecated"}


# --- the library, parsed from source ---
YEAR = re.compile(r"Copyright \(c\) (\d{4})")
AUTHORS = re.compile(r"^Authors?:(.*)$", re.M)
IMPORT = re.compile(r"^(?:(?:public|private|meta)\s+)*import\s+(Mathlib[\w.']*)", re.M)
DECL = re.compile(
    r"^(?:@\[.*\]\s*)?(?:(?:public|private|protected|noncomputable|nonrec|unsafe|partial)\s+)*"
    r"(theorem|lemma|def|abbrev|instance|structure|class|inductive)\b\s*([^\s:({\[]*)"
)
SCOPE = re.compile(r"^(namespace|section|end|noncomputable section)\b\s*([\w.']*)")


def _commit(root: Path) -> tuple[str, str]:
    out = subprocess.run(
        ["git", "-C", str(root), "log", "-1", "--format=%h %cs"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return out[0], out[1]


def _header(text: str) -> str:
    """The import block: everything before the first line that is not a comment,
    blank, `module`, `prelude` or an import (imports in docstrings don't count)."""
    out = []
    in_comment = False
    for line in text.splitlines():
        bare = line.strip()
        if in_comment:
            in_comment = "-/" not in bare
            continue
        if bare.startswith("/-") and not bare.startswith("/-!"):
            in_comment = "-/" not in bare[2:]
            continue
        if not bare or bare.startswith("--") or bare in ("module", "prelude"):
            continue
        if IMPORT.match(bare):
            out.append(bare)
            continue
        break
    return "\n".join(out)


def _scan(path: Path):
    """Year, author line, imports, line count and declarations of one file."""
    text = path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
    head = text[:1500]
    year = YEAR.search(head)
    authors = AUTHORS.search(head)
    names, kinds = [], []
    scopes = []  # (kind, name) of open namespaces and sections
    for line in text.split("\n"):
        scope = SCOPE.match(line)
        if scope:
            word, name = scope.groups()
            if word == "end":
                if scopes:
                    scopes.pop()
            else:
                scopes.append((word, name))
            continue
        m = DECL.match(line)
        if not m:
            continue
        kind, name = m.groups()
        if kind in ("theorem", "lemma"):
            prefix = ".".join(
                n for w, n in scopes for n in [n] if w == "namespace" and n
            )
            if name.startswith("_root_."):
                full = name[7:]
            else:
                full = f"{prefix}.{name}" if prefix else name
            names.append(full)
            kinds.append(0)
        else:
            kinds.append(1)
    return (
        int(year.group(1)) if year else 0,
        authors.group(1).strip() if authors else "",
        IMPORT.findall(_header(text)),
        text.count("\n") + 1,
        names,
        len(kinds) - len(names),
    )


def build_library(root: Path = MATHLIB) -> dict:
    """Parse every Mathlib file once; cached per commit in outputs/_cache."""
    commit, date = _commit(root)
    cache = CACHE_DIR / f"mathlib_v2_{commit}.npz"
    if cache.exists():
        data = dict(np.load(cache, allow_pickle=False))
        data["commit"], data["date"] = commit, date
        return data
    start = time.time()
    paths = sorted((root / "Mathlib").rglob("*.lean"))
    modules = [".".join(p.relative_to(root).with_suffix("").parts) for p in paths]
    index = {m: i for i, m in enumerate(modules)}
    years, authors, lines, n_def = [], [], [], []
    src, dst = [], []
    thm_file, thm_name = [], []
    for i, path in enumerate(paths):
        year, who, imports, n_lines, names, defs = _scan(path)
        years.append(year)
        authors.append(who)
        lines.append(n_lines)
        n_def.append(defs)
        for m in imports:
            j = index.get(m)
            if j is not None:
                src.append(i)
                dst.append(j)
        thm_file.extend([i] * len(names))
        thm_name.extend(names)
    data = {
        "module": np.array(modules),
        "year": np.array(years, np.int32),
        "authors": np.array(authors),
        "lines": np.array(lines, np.int64),
        "n_def": np.array(n_def, np.int64),
        "src": np.array(src, np.int32),
        "dst": np.array(dst, np.int32),
        "thm_file": np.array(thm_file, np.int32),
        "thm_name": np.array(thm_name),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **data)
    logger.info(
        f"Mathlib {commit} ({date}): {len(paths)} files, {len(thm_name)} theorems, "
        f"{sum(n_def)} other declarations, {len(src)} imports ({time.time() - start:.1f}s)"
    )
    data["commit"], data["date"] = commit, date
    return data


def people_key(name: str) -> str:
    """'Yury G. Kudryashov' and 'Yury Kudryashov' -> one key."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    words = re.findall(r"[a-z]+", plain.lower())
    if not words or words[0] in ("mathlib", "the", "lean"):
        return ""
    return words[0] + " " + words[-1]


def split_authors(line: str) -> list[str]:
    line = re.sub(r"\(.*?\)", "", line)
    return [a.strip() for a in re.split(r",|\band\b|&", line) if a.strip()]


# --- text helpers ---
def number_masks(size: float) -> tuple[list[np.ndarray], int]:
    """One LaTeX mask per digit, plus the fixed advance width that aligns them."""
    digits = [latex_mask(rf"$\mathrm{{{d}}}$", size) for d in range(10)]
    return digits, max(m.shape[1] for m in digits) + 1


def blit_number(image, value, digits, advance, x_right, y, colour, alpha, group=True):
    """Draw `value` right-aligned at x_right, with thin gaps between groups of three."""
    x = x_right
    for ch in reversed(f"{value:,}" if group else str(value)):
        if ch == ",":
            x -= advance // 2
            continue
        mask = digits[int(ch)]
        x -= advance
        blit_mask(image, mask, x + (advance - mask.shape[1]) // 2, y, colour, alpha)


def halo(mask, sigma=6, gain=2.0):
    """A soft dark backing for a text mask, padded by 2 sigma on every side."""
    pad = int(2 * sigma)
    return np.clip(cv2.GaussianBlur(np.pad(mask, pad), (0, 0), sigma) * gain, 0, 1)


def window(seconds, start, end, fade=0.35):
    """1 inside [start, end], easing in and out over `fade` seconds at each end."""
    rise = smoothstep(np.clip((seconds - start) / fade, 0, 1))
    fall = 1 - smoothstep(np.clip((seconds - end + fade) / fade, 0, 1))
    return float(rise * fall)


def tex_words(text: str) -> str:
    return r"$\mathrm{" + text.replace(" ", r"\ ") + "}$"


# --- dates, shared by the picture and the soundtrack ---
_GROW = PchipInterpolator(GROW_T, GROW_Y)


def file_dates(lib: dict, rng: np.random.Generator):
    """Each file's copyright year (the few without one: the median), its date (the
    year plus a random fraction, 2026 spread up to today) and today, as years."""
    year = lib["year"].astype(np.float64)
    missing = year < 2000
    year[missing] = np.median(year[~missing])
    start_of_year = np.datetime64(lib["date"][:4] + "-01-01")
    today = float(lib["date"][:4]) + (
        (np.datetime64(lib["date"]) - start_of_year).astype(int) / 365.0
    )
    frac = rng.random(year.size)
    date = year + frac * np.where(year >= int(today), today - int(today), 1.0)
    return year, np.minimum(date, today), today


def story_date(seconds: float, today: float) -> float:
    """The library's date T at video second `seconds`."""
    if seconds >= GROW_END:
        return today + 0.02 * (seconds - GROW_END)
    return float(_GROW(max(seconds, GROW_T[0])))


def music_events(lib: dict, date: np.ndarray, today: float) -> dict:
    """What the soundtrack follows: the library's size (share of today's theorems)
    at each video second."""
    n_thm = np.bincount(lib["thm_file"], minlength=date.size)
    order = np.argsort(date)
    cum = np.cumsum(n_thm[order]) / n_thm.sum()
    return dict(
        size=lambda s: float(
            np.interp(story_date(s, today), date[order], cum, left=0.0)
        )
    )


# --- soundtrack: a slow piano etude in A minor, after Rachmaninoff's Op. 39 No. 2 ---
MUSIC = "etude"  # default; `--audio-only etude_strings` adds a soft string bed
BARS = 6  # bars of 12/8 before "today": FINALE falls on a downbeat
EIGHTH = FINALE / (BARS * 12)  # ~0.41 s: Lento assai
A = 57  # A3
# one chord a bar, as semitones above A: (bass, chord tones for the rocking wave)
HARMONY = [
    (0, (0, 7, 12, 15)),  # A minor
    (-4, (-4, 3, 8, 12)),  # F major
    (-7, (-7, 0, 5, 8)),  # D minor
    (-5, (-5, 2, 7, 11)),  # E major
    (0, (0, 7, 12, 15)),  # A minor
    (-5, (-5, 2, 5, 11)),  # E7
]
HOME = (0, (0, 7, 12, 16))  # A major: the Picardy third on "today"
# the melody as (bar, eighth, semitones above A3, length in eighths): the Dies irae
# figure (C B C A B G A A) over F and D minor, an answer over E, the figure again,
# then rising over E7 towards the major chord
MELODY = [
    (1, 0, 15, 3), (1, 3, 14, 3), (1, 6, 15, 3), (1, 9, 12, 3),
    (2, 0, 14, 3), (2, 3, 10, 3), (2, 6, 12, 6),
    (3, 0, 11, 3), (3, 3, 14, 3), (3, 6, 19, 4), (3, 10, 17, 2),
    (4, 0, 15, 3), (4, 3, 14, 3), (4, 6, 15, 3), (4, 9, 12, 3),
    (5, 0, 14, 3), (5, 3, 11, 3), (5, 6, 14, 3), (5, 9, 17, 3),
]  # fmt: skip
WAVE = (0, 1, 2, 3, 2, 1)  # the left hand rocks up and down its chord, twice a bar


def soundtrack(variant: str, rng: np.random.Generator, events: dict) -> np.ndarray:
    """
    One-shot solo piano (with variant "etude_strings", a soft string bed under it),
    an original piece in the manner of Rachmaninoff's Etude-tableau Op. 39 No. 2:
    A minor, Lento in 12/8, BARS bars timed so that FINALE ("today") is a downbeat.
    The left hand rocks through each bar's chord (WAVE) two octaves down, its
    loudness and reach growing with the library's size (music_events); the right
    hand sings a Dies irae figure (MELODY) from bar 2. Timing is humanised by a few
    milliseconds (rng). On "today" the harmony turns to A major, rolled from the bass
    up, and rings to the end.
    """
    track = audio.silence(DURATION)

    def hit(midi, when, velocity, length=4.5, position=0.0):
        when += float(rng.normal(0.0, 0.012))
        note = audio.piano(float(audio.midi_to_hz(midi)), float(velocity), length)
        audio.add(track, audio.pan(note, position), max(when, 0.0), circular=False)

    for bar, (bass, tones) in enumerate(HARMONY):
        start = bar * 12 * EIGHTH
        size = events["size"](start)
        loud = 0.2 + 0.18 * size**0.7
        low = A - 24 + bass if bass >= -4 else A - 12 + bass  # above ~40 Hz
        hit(low, start, loud + 0.08, 6.0, -0.2)  # the bass note, held
        reach = 3 if size < 0.25 else 4  # the wave widens as the library grows
        for k in range(12):
            if k == 0:
                continue
            tone = tones[WAVE[k % 6] % reach] - 12
            accent = 0.06 if k == 6 else 0.0
            hit(
                A + tone, start + k * EIGHTH, loud + accent - 0.03 * (k % 3), 3.5, -0.25
            )
        if variant == "etude_strings":
            for i, tone in enumerate((bass - 12,) + tones[1:3]):
                sound = audio.strings(
                    float(audio.midi_to_hz(A + tone)),
                    12 * EIGHTH + 0.3,
                    0.12 + 0.1 * size,
                    1.2,
                    1.6,
                    brightness=0.3,
                )
                audio.add(track, sound, max(start - 0.15, 0.0), circular=False)
    for bar, eighth, tone, length in MELODY:
        when = (bar * 12 + eighth) * EIGHTH
        velocity = 0.42 + 0.08 * events["size"](when)
        hit(A + tone, when, velocity, max(length * EIGHTH + 1.5, 3.0), 0.2)
    # today: A major, rolled up from a low A, the melody landing on C sharp
    bass, tones = HOME
    roll = [A - 24, A - 12 + tones[1], A + tones[0], A + tones[1], A + tones[2]]
    for k, midi in enumerate(roll):
        hit(midi, FINALE + 0.07 * k, 0.5 - 0.03 * k, 7.0, -0.3 + 0.12 * k)
    hit(A + 16, FINALE + 0.45, 0.48, 7.0, 0.2)  # C sharp 5
    hit(A + 19, FINALE + 3.0, 0.3, 4.0, 0.25)  # a last, quiet E above
    if variant == "etude_strings":
        for tone in (bass - 12, 7, 16):
            sound = audio.strings(
                float(audio.midi_to_hz(A + tone)), DURATION - FINALE, 0.24, 0.8, 2.0
            )
            audio.add(track, sound, FINALE - 0.1, circular=False)
    track = audio.lowpass(track, 6000.0, circular=False)
    track = audio.reverb(track, rng, rt60=2.4, wet=0.28, tone=4000.0, circular=False)
    audio.fade(track, 0.01, 1.2)  # out with the picture's fade
    return audio.master(track, loop=False)


def generate(settings: ImageProcessingSettings = None):
    """
    Mathlib from 2014 to today around Lean's axioms: one dot per theorem, 36 s, 1080x1920.

    Data: every Mathlib/*.lean file of the master branch cloned at ../mathlib4 (commit
    and date logged), parsed by regex (cached per commit in outputs/_cache): the year on
    its copyright line, its Authors line, its `import Mathlib.*` lines, its line count,
    and its declarations (theorem/lemma as theorems, def/abbrev/instance/structure/
    class/inductive as definitions), with namespaces tracked to qualify theorem names.

    Layout: radius is import depth, the longest chain of Mathlib imports from the file
    down to Mathlib's root file (0 to ~210): r = R_IN + (1 - R_IN)(d / d_max)^DEPTH_POWER,
    with d jittered inside [depth, depth + 1). Below depth 0 is Lean itself (its logic
    and the axioms propext, Classical.choice, Quot.sound), drawn as the gold centre.
    Angle is the field: each top-level folder in AREAS is a petal (the rest share one)
    of angular width ∝ sqrt(theorems), Algebra pointing down; inside it files take
    consecutive angle intervals by module path and each theorem is uniform in its
    file's interval. Imports (excluding META folders) are quadratic Béziers bent towards
    the centre, sampled every THREAD_PX at the zoom they are first seen at.

    Time: a file's date is its copyright year plus a random fraction (2026 spread to
    today); the library date T(t) runs through GROW_T/GROW_Y (monotone cubic). A dot
    lights once T ≥ its date, flashing white, cooling over FLASH years and sliding
    outward by SLIDE of its radius. Camera: the zoom keeps the deepest lit file near a
    planned screen radius (never zooming back in); the centre leans PAN of the way
    towards the centroid of the dots lit over the last 0.8 years (Gaussian-smoothed over
    PAN_SMOOTH s), returning to the middle for the finale. Counters sum theorems,
    definitions and lines over lit files, and people over the first date each
    normalised author name appears. Landmarks (LANDMARKS, located by qualified name)
    get a gold pin and a label for LABEL_HOLD s, then stay as gold dots. The centre is
    named in AXIOMS_INTRO; from FINALE: petal names, depth rings (RINGS) and totals.

    Rendering: dots and thread samples are splatted on the GPU (common.gpu.splat), with
    a two-scale bloom and tone map 1 - exp(-x); text is composited on the CPU. Frames
    are pure functions of t, rendered in order on the GPU (~1 min at 60 fps).

    Needs ../mathlib4: `git clone --depth 1
    https://github.com/leanprover-community/mathlib4.git` next to this repository.
    """
    settings = settings or ImageProcessingSettings(1)
    if (
        settings.audio_only
    ):  # the soundtrack needs only the dates, drawn as the picture's
        lib = build_library()
        _, date, today = file_dates(lib, settings.rng)
        events = music_events(lib, date, today)
        track = soundtrack(settings.audio_tag or MUSIC, settings.audio_rng, events)
        settings.save_video(fps=FPS, crf=18, audio=track)
        return
    rng = settings.rng
    device = select_device()

    lib = build_library()
    module = lib["module"]
    n_files = module.size
    top = np.array([m.split(".")[1] for m in module])
    area_index = {a: k for k, (a, _) in enumerate(AREAS)}
    area = np.array([area_index.get(t, OTHER) for t in top])
    thm_file = lib["thm_file"]
    n_thm_file = np.bincount(thm_file, minlength=n_files)

    # file dates: copyright year + a random fraction (the first settings.rng draw)
    year, date, today = file_dates(lib, rng)

    # import depth: the longest chain of imports down to Mathlib's root file
    deps = [[] for _ in range(n_files)]
    for s_, d_ in zip(lib["src"], lib["dst"]):
        deps[s_].append(d_)
    depth = -np.ones(n_files, np.int64)

    users = [[] for _ in range(n_files)]  # Kahn's order: a file after all it imports
    for s_, d_ in zip(lib["src"], lib["dst"]):
        users[d_].append(s_)
    waiting = np.array([len(set(d)) for d in deps])
    deps = [set(d) for d in deps]
    ready = [i for i in range(n_files) if waiting[i] == 0]
    depth[ready] = 0
    while ready:
        j = ready.pop()
        for k in set(users[j]):
            depth[k] = max(depth[k], depth[j] + 1)
            waiting[k] -= 1
            if waiting[k] == 0:
                ready.append(k)
    assert (depth >= 0).all(), "import cycle"
    d_max = depth.max() + 1.0
    logger.info(f"import depth: 0..{depth.max()}, {np.sum(depth == 0)} root file(s)")

    def radius_of(d):
        return R_IN + (1 - R_IN) * (np.asarray(d) / d_max) ** DEPTH_POWER

    # --- petals: angle by field, by path inside a field ---
    n_areas = OTHER + 1
    per_area = np.bincount(area, weights=n_thm_file, minlength=n_areas)
    width = np.sqrt(per_area)
    width *= (2 * np.pi - n_areas * PETAL_GAP) / width.sum()
    centre_angle = np.cumsum(width + PETAL_GAP) - 0.5 * width - PETAL_GAP
    centre_angle -= centre_angle[area_index["Algebra"]] - np.pi / 2  # Algebra down
    u0 = np.zeros(n_files)
    u1 = np.zeros(n_files)
    for k in range(n_areas):
        members = np.flatnonzero(area == k)  # in path order
        if members.size == 0:
            continue
        share = np.maximum(n_thm_file[members], 0.5) / max(per_area[k], 1)
        cum = np.cumsum(share) / share.sum()
        u1[members] = cum
        u0[members] = cum - share / share.sum()

    def angle_of(k, u):
        return centre_angle[k] + (0.04 + 0.92 * u - 0.5) * width[k]

    f_thm = thm_file
    t_u = u0[f_thm] + (u1 - u0)[f_thm] * rng.random(f_thm.size)
    t_r = radius_of(depth[f_thm] + rng.random(f_thm.size))
    t_a = angle_of(area[f_thm], t_u)
    tx, ty = t_r * np.cos(t_a), t_r * np.sin(t_a)
    t_date = date[f_thm]
    f_r = radius_of(depth + 0.5)
    f_a = angle_of(area, 0.5 * (u0 + u1))
    file_x, file_y = f_r * np.cos(f_a), f_r * np.sin(f_a)

    lut = palette_lut(PALETTE, 512)
    area_colour = lut[np.minimum((np.arange(n_areas) / n_areas * 511).astype(int), 511)]
    area_colour[OTHER] = np.array([0.55, 0.57, 0.62])
    t_colour = area_colour[area[f_thm]]
    t_colour = t_colour * (0.85 + 0.3 * rng.random((f_thm.size, 1)))

    # --- camera ---
    def library_date(seconds):
        return story_date(seconds, today)

    grid_t = np.linspace(0, DURATION, 1201)
    dt = grid_t[1] - grid_t[0]
    grid_date = np.array([library_date(s) for s in grid_t])
    by_date = np.argsort(date)
    sorted_date = date[by_date]
    deepest = np.maximum.accumulate(radius_of(depth[by_date] + 1.0))
    lit_files = np.searchsorted(sorted_date, grid_date, side="right")
    extent = np.where(lit_files > 0, deepest[np.maximum(lit_files - 1, 0)], R_IN)
    settle = smoothstep(np.clip((grid_t - (GROW_END - 1.5)) / 2.2, 0, 1))
    target = 1.12 - 0.12 * settle
    zoom_grid = np.minimum.accumulate(
        np.clip(target / np.maximum(extent, 1e-3), 1.0, ZOOM_MAX)
    )
    # lean towards the dots lit over the last 0.8 years
    t_order = np.argsort(t_date)
    t_sorted = t_date[t_order]
    cum_x = np.concatenate([[0], np.cumsum(tx[t_order])])
    cum_y = np.concatenate([[0], np.cumsum(ty[t_order])])
    hi = np.searchsorted(t_sorted, grid_date, side="right")
    lo = np.searchsorted(t_sorted, grid_date - 0.8, side="right")
    count = np.maximum(hi - lo, 1)
    pan = (
        np.stack([(cum_x[hi] - cum_x[lo]) / count, (cum_y[hi] - cum_y[lo]) / count], 1)
        * (hi - lo > 50)[:, None]
    )
    kernel = np.exp(-0.5 * (np.arange(-300, 301) * dt / PAN_SMOOTH) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(pan, ((300, 300), (0, 0)), mode="edge")
    pan = np.stack([np.convolve(padded[:, j], kernel, "valid") for j in (0, 1)], 1)
    pan *= (
        PAN
        * (1 - smoothstep(np.clip((grid_t - (GROW_END - 1.0)) / 2.5, 0, 1)))[:, None]
    )

    def camera(seconds):
        zoom = float(np.interp(seconds, grid_t, zoom_grid))
        cx = float(np.interp(seconds, grid_t, pan[:, 0]))
        cy = float(np.interp(seconds, grid_t, pan[:, 1]))
        return zoom, SPIN * (seconds / DURATION - 0.5), cx, cy

    def to_screen(x, y, cam):
        zoom, spin, cx, cy = cam
        c, s = np.cos(spin), np.sin(spin)
        scale = zoom * RADIUS
        x, y = np.asarray(x) - cx, np.asarray(y) - cy
        return (
            CENTRE[0] + scale * (c * x - s * y),
            CENTRE[1] + scale * (s * x + c * y),
        )

    # --- import threads ---
    src, dst = lib["src"], lib["dst"]
    keep = ~np.isin(top[src], list(META)) & ~np.isin(top[dst], list(META))
    src, dst = src[keep], dst[keep]
    x0, y0 = file_x[dst], file_y[dst]
    x1, y1 = file_x[src], file_y[src]
    bend = 0.35  # control point pulled towards the centre
    mx, my = 0.5 * (x0 + x1) * bend, 0.5 * (y0 + y1) * bend
    span = np.hypot(x1 - x0, y1 - y0)
    e_date = np.maximum(date[src], date[dst])
    zoom_seen = np.interp(np.interp(e_date, grid_date, grid_t), grid_t, zoom_grid)
    samples = np.clip(
        np.ceil(span * 1.2 * RADIUS * zoom_seen / THREAD_PX), 2, 400
    ).astype(np.int64)
    edge_of = np.repeat(np.arange(src.size), samples)
    offsets = np.arange(edge_of.size) - np.repeat(np.cumsum(samples) - samples, samples)
    v = (offsets + 0.5) / samples[edge_of]
    a, b, c = (1 - v) ** 2, 2 * v * (1 - v), v**2
    ex = a * x0[edge_of] + b * mx[edge_of] + c * x1[edge_of]
    ey = a * y0[edge_of] + b * my[edge_of] + c * y1[edge_of]
    e_colour = 0.5 * (area_colour[area[src]] + area_colour[area[dst]])[edge_of]
    e_colour = 0.5 * e_colour + 0.25  # threads are paler than dots
    e_weight = (span * 1.2 / samples)[edge_of] * RADIUS / (1 + 3.0 * span[edge_of])
    logger.info(
        f"{f_thm.size} theorems, {src.size} imports drawn, {edge_of.size} thread samples"
    )

    def t_(x, dtype=torch.float32):
        return torch.tensor(np.ascontiguousarray(x), dtype=dtype, device=device)

    n_dots = f_thm.size
    pt_x = t_(np.concatenate([tx, ex]))
    pt_y = t_(np.concatenate([ty, ey]))
    pt_date = t_(np.concatenate([t_date, e_date[edge_of]]))
    pt_colour = t_(np.concatenate([t_colour, e_colour]))
    pt_weight = t_(np.concatenate([np.full(n_dots, DOT_GAIN), THREAD_GAIN * e_weight]))
    is_dot = t_(np.concatenate([np.ones(n_dots), np.zeros(ex.size)])) > 0
    del ex, ey, e_colour, e_weight, edge_of, offsets, v, a, b, c
    canvas = torch.zeros(HEIGHT, WIDTH, 3, device=device)
    background = torch.tensor(
        np.array(hex_to_bgr(BACKGROUND)[::-1], np.float32) / 255, device=device
    )

    # --- counters over lit files, by date ---
    def cumulative(values):
        return np.concatenate([[0], np.cumsum(values[by_date])])

    thm_cum = cumulative(n_thm_file)
    def_cum = cumulative(lib["n_def"])
    line_cum = cumulative(lib["lines"])
    first_seen = {}
    for i in by_date:
        for name in split_authors(str(lib["authors"][i])):
            key = people_key(name)
            if key and key not in first_seen:
                first_seen[key] = date[i]
    people_dates = np.sort(np.array(list(first_seen.values())))
    totals = dict(
        theorems=int(thm_cum[-1]),
        definitions=int(def_cum[-1]),
        lines=int(line_cum[-1]),
        people=people_dates.size,
        files=n_files,
    )
    logger.info(f"Mathlib {lib['commit']} ({lib['date']}): {totals}")

    # --- landmarks ---
    names = lib["thm_name"]
    lookup = {}
    for i, name in enumerate(names):
        lookup.setdefault(str(name), i)
    landmarks = []
    for tex, decl, who in LANDMARKS:
        i = lookup.get(decl)
        if i is None:
            logger.warning(f"landmark not found: {decl}")
            continue
        f = thm_file[i]
        title = latex_mask(r"$\mathrm{" + tex + "}$", 36)
        note = f"{int(year[f])}" + ("{,}\\ " + who.replace(" ", "\\ ") if who else "")
        sub = latex_mask(r"$\mathrm{" + note + "}$", 27)
        landmarks.append(
            dict(
                date=date[f],
                x=tx[i],
                y=ty[i],
                title=title,
                sub=sub,
                halo_t=halo(title, 6),
                halo_s=halo(sub, 5),
            )
        )
        logger.info(f"landmark {decl}: {module[f]} ({int(year[f])}, depth {depth[f]})")
    landmarks.sort(key=lambda d: d["date"])
    for d in landmarks:  # when the label shows, and on which side of its pin
        d["t"] = float(np.interp(d["date"], grid_date, grid_t))

    def label_anchor(d, cam):
        """Pin on screen, and where its label goes: LABEL_OUT px further from the
        centre along the line through the pin, text on the outer side."""
        sx, sy = to_screen(d["x"], d["y"], cam)
        ox, oy = to_screen(0.0, 0.0, cam)
        norm = max(float(np.hypot(sx - ox, sy - oy)), 1e-6)
        ux, uy = (sx - ox) / norm, (sy - oy) / norm
        return sx, sy, sx + LABEL_OUT * ux, sy + LABEL_OUT * uy, ux >= 0

    for j, d in enumerate(landmarks):
        cam = camera(d["t"] + 1.0)
        _, _, ax, ay, right = label_anchor(d, cam)
        d["dy"] = 0
        for e in landmarks[:j]:  # step clear of labels still showing
            if d["t"] - e["t"] < LABEL_HOLD:
                _, _, bx, by, e_right = label_anchor(e, cam)
                if e_right == right and abs(by + e["dy"] - ay - d["dy"]) < 105:
                    d["dy"] += 110 if ay + d["dy"] >= by + e["dy"] else -110

    # --- text, built once ---
    ink = np.array(hex_to_bgr(INK), np.float32)[::-1]  # RGB canvas
    gold = np.array(hex_to_bgr(GOLD), np.float32)[::-1]
    title_mask = latex_mask(tex_words(TITLE), 58)
    title_halo = halo(title_mask, 7)
    year_digits, year_advance = number_masks(104)
    digits, advance = number_masks(44)
    word = {
        k: latex_mask(tex_words(v), 34)
        for k, v in dict(
            theorems="theorems",
            definitions="definitions",
            lines="lines of Lean",
            people="people",
        ).items()
    }
    today_mask = latex_mask(tex_words("today"), 92)
    axiom_title = latex_mask(
        r"$\mathrm{Lean\text{'}s\ logic\ and\ its\ 3\ axioms}$", 38
    )
    axiom_sub = latex_mask(
        tex_words("further out: a longer chain of imports beneath"), 28
    )
    axiom_short = latex_mask(tex_words("3 axioms"), 32)
    axiom_masks = [(m, halo(m, 6)) for m in (axiom_title, axiom_sub, axiom_short)]
    blob = cv2.GaussianBlur(np.pad(np.ones((1, 1), np.float32), 40), (0, 0), 12)
    blob /= blob.max()
    end_cam = camera(DURATION - 0.5)
    petal_labels = []  # (world x, world y, mask, halo), clear of each other at the end
    boxes = []
    for k in np.argsort(-per_area):
        tex = AREAS[k][1] if k < OTHER else None
        if tex is None:
            continue
        mask = latex_mask(r"$\mathrm{" + tex + "}$", 30)
        h, w = mask.shape
        r = 1.07  # around the rim, outside the deepest ring
        while True:
            x, y = r * np.cos(centre_angle[k]), r * np.sin(centre_angle[k])
            sx, sy = to_screen(x, y, end_cam)
            box = (sx - w / 2 - 8, sy - h / 2 - 6, sx + w / 2 + 8, sy + h / 2 + 6)
            if not any(
                box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3]
                for b in boxes
            ):
                break
            r += 0.03
        boxes.append(box)
        petal_labels.append((x, y, mask, halo(mask)))
    rings = [d for d in RINGS if d < d_max]
    ring_labels = []
    for j, d in enumerate(rings):
        text = f"{d} imports deep" if j == len(rings) - 1 else f"{d}"
        mask = latex_mask(tex_words(text), 26)
        ring_labels.append((radius_of(d), mask, halo(mask, 5)))
    # ring numbers go along the emptiest direction (fewest dots beyond the core)
    outer = t_r > 0.3
    bins = np.bincount(
        ((t_a[outer] % (2 * np.pi)) / (2 * np.pi) * 180).astype(int) % 180,
        minlength=180,
    ).astype(float)
    bins = np.convolve(np.tile(bins, 3), np.ones(7) / 7, "same")[180:360]
    for k in range(180):  # keep clear of the panel above and the credit below
        screen_angle = (k + 0.5) / 180 * 2 * np.pi + end_cam[1]
        if abs(np.sin(screen_angle)) > 0.75:
            bins[k] = np.inf
    ring_angle = (np.argmin(bins) + 0.5) / 180 * 2 * np.pi
    credit = latex_mask(r"$\mathrm{@random\_plot}$", 40)
    credit_halo = halo(credit, 6)
    CREDIT_Y = 1840
    rows_y = np.arange(820, dtype=np.float32)
    band = (1 - smoothstep(np.clip((rows_y - 640) / 170, 0, 1)))[:, None, None]

    def draw_rows(image, rows, y, alpha):
        for value, label in rows:
            blit_number(image, value, digits, advance, 560, y, ink, alpha)
            base = y + digits[0].shape[0] - 4
            blit_mask(image, label, 586, base - int(0.694 * 34) - 2, ink, 0.8 * alpha)
            y += 56
        return y

    def label(image, mask, g, x, y, colour, alpha, anchor="left"):
        pad = (g.shape[0] - mask.shape[0]) // 2
        gx = x - pad if anchor == "left" else x
        blit_mask(image, g, gx, y - pad, (0, 0, 0), 0.8 * alpha, anchor)
        blit_mask(image, mask, x, y, colour, alpha, anchor)

    def render(frame, clean=False):
        seconds = frame / (FRAME_COUNT - 1) * DURATION
        T = library_date(seconds)
        cam = camera(seconds)
        zoom, spin, cam_x, cam_y = cam
        scale = zoom * RADIUS
        cs, sn = float(np.cos(spin)), float(np.sin(spin))

        idx = torch.nonzero(pt_date <= T).squeeze(1)
        age = T - pt_date[idx]
        flash = torch.exp(-age / FLASH)
        slide = 1 - SLIDE * flash
        x = pt_x[idx] * slide - cam_x
        y = pt_y[idx] * slide - cam_y
        px = CENTRE[0] + scale * (cs * x - sn * y)
        py = CENTRE[1] + scale * (sn * x + cs * y)
        dot = is_dot[idx]
        w = pt_weight[idx] * torch.where(dot, zoom**0.6, zoom) * (1 + 2.5 * flash)
        c = pt_colour[idx]
        c = c * (1 - 0.6 * flash[:, None]) + 0.6 * flash[:, None]
        canvas.zero_()
        splat(canvas, px, py, c * w[:, None])
        glow = (
            canvas
            + BLOOM[0] * wide_blur(canvas, 6.0, 2)
            + BLOOM[1] * wide_blur(canvas, 36.0, 8)
        )
        image = 1 - torch.exp(-EXPOSURE * glow)
        image = background * (1 - image) + image
        fade = 1 - smoothstep(np.clip((seconds - (DURATION - 0.5)) / 0.5, 0, 1))
        image = (image * fade * 255).cpu().numpy()
        if not clean:
            image[: band.shape[0]] *= 1 - 0.8 * band  # keep the panel legible

        # the centre: Lean's logic and its axioms
        ox, oy = to_screen(0.0, 0.0, cam)
        ox, oy = int(round(ox)), int(round(oy))
        h = blob.shape[0] // 2
        if 0 <= ox - h and ox + h < WIDTH and 0 <= oy - h and oy + h < HEIGHT:
            region = image[oy - h : oy + h + 1, ox - h : ox + h + 1]
            region += 0.9 * fade * blob[..., None] * gold
        cv2.circle(
            image, (ox, oy), 6, tuple(float(v) * fade for v in gold), -1, cv2.LINE_AA
        )
        a_intro = window(seconds, *AXIOMS_INTRO, 0.4) * fade
        if a_intro > 0:
            (m1, g1), (m2, g2) = axiom_masks[0], axiom_masks[1]
            cv2.line(
                image,
                (ox, oy + 12),
                (ox, oy + 70),
                tuple(float(v) * a_intro for v in gold),
                1,
                cv2.LINE_AA,
            )
            label(image, m1, g1, ox, oy + 78, gold, a_intro, "centre")
            label(
                image, m2, g2, ox, oy + 84 + m1.shape[0], ink, 0.9 * a_intro, "centre"
            )

        # landmarks: gold pins, labels while new
        for d in landmarks:
            if T < d["date"]:
                continue
            sx, sy = to_screen(d["x"], d["y"], cam)
            sx, sy = int(round(sx)), int(round(sy))
            a_label = (
                window(seconds, d["t"], min(d["t"] + LABEL_HOLD, FINALE + 0.2), 0.3)
                * fade
            )
            pin = (1 + 1.5 * a_label) * fade
            cv2.circle(
                image,
                (sx, sy),
                int(3 + 4 * a_label),
                tuple(float(v) * pin for v in gold),
                -1,
                cv2.LINE_AA,
            )
            if a_label <= 0:
                continue
            cv2.circle(
                image,
                (sx, sy),
                11,
                tuple(float(v) * a_label for v in gold),
                2,
                cv2.LINE_AA,
            )
            _, _, ax, ay, right = label_anchor(d, cam)
            lx = int(np.clip(ax, 40, WIDTH - 40))
            ly = int(np.clip(ay + d["dy"], 760, 1740))
            vx, vy = lx - sx, ly - sy
            norm = max(float(np.hypot(vx, vy)), 1e-6)
            cv2.line(
                image,
                (int(sx + 12 * vx / norm), int(sy + 12 * vy / norm)),
                (lx, ly),
                tuple(0.8 * float(v) * a_label for v in gold),
                1,
                cv2.LINE_AA,
            )
            title, sub = d["title"], d["sub"]
            x_title = lx + 8 if right else lx - 8 - title.shape[1]
            x_sub = lx + 8 if right else lx - 8 - sub.shape[1]
            x_title = int(np.clip(x_title, 20, WIDTH - 20 - title.shape[1]))
            x_sub = int(np.clip(x_sub, 20, WIDTH - 20 - sub.shape[1]))
            label(
                image,
                title,
                d["halo_t"],
                x_title,
                ly - title.shape[0] + 4,
                gold,
                a_label,
            )
            label(image, sub, d["halo_s"], x_sub, ly + 12, ink, 0.85 * a_label)

        if clean:  # the picture and its field names: no other text, rings or panel
            for rx, ry, mask, g in petal_labels:
                x, y = to_screen(rx, ry, cam)
                half = mask.shape[1] // 2 + 14
                x = int(np.clip(x, half, WIDTH - half))
                label(image, mask, g, x, int(y - mask.shape[0] / 2), ink, 1.0, "centre")
            return image

        # the finale: depth rings, petal names, the centre named again
        a_end = window(seconds, FINALE + 0.3, 99, 0.7) * fade
        if a_end > 0:
            layer = np.zeros(image.shape[:2], np.float32)
            for r, _, _ in ring_labels:
                cv2.circle(layer, (ox, oy), int(round(r * scale)), 1.0, 1, cv2.LINE_AA)
            image += (0.35 * a_end * layer)[..., None] * (ink - image)
            phi = ring_angle + spin
            for r, mask, g in ring_labels:
                x = int(ox + r * scale * np.cos(phi))
                y = int(oy + r * scale * np.sin(phi)) - mask.shape[0] // 2
                label(image, mask, g, x, y, ink, 0.85 * a_end, "centre")
            for rx, ry, mask, g in petal_labels:
                x, y = to_screen(rx, ry, cam)
                half = mask.shape[1] // 2 + 14
                label(
                    image,
                    mask,
                    g,
                    int(np.clip(x, half, WIDTH - half)),
                    int(y - mask.shape[0] / 2),
                    ink,
                    a_end,
                    "centre",
                )
            m3, g3 = axiom_masks[2]
            label(image, m3, g3, ox, oy + 16, gold, a_end, "centre")

        # the title, the year and the counters
        label(image, title_mask, title_halo, WIDTH // 2, TITLE_Y, ink, fade, "centre")
        a_panel = window(seconds, 2.7, 99, 0.5) * fade
        a_today = window(seconds, FINALE, 99, 0.6)
        if a_panel > 0:
            n = int(np.searchsorted(sorted_date, T, side="right"))
            shown_year = min(int(T), int(today))
            blit_number(
                image,
                shown_year,
                year_digits,
                year_advance,
                (WIDTH + 4 * year_advance) // 2,
                YEAR_Y,
                ink,
                a_panel * (1 - a_today),
                group=False,
            )
            blit_mask(
                image,
                today_mask,
                WIDTH // 2,
                YEAR_Y + year_digits[0].shape[0] - int(0.78 * today_mask.shape[0]),
                ink,
                a_panel * a_today,
                "centre",
            )
            rows = [
                (int(thm_cum[n]), word["theorems"]),
                (int(def_cum[n]), word["definitions"]),
                (int(line_cum[n]), word["lines"]),
                (int(np.searchsorted(people_dates, T, side="right")), word["people"]),
            ]
            draw_rows(image, rows, YEAR_Y + year_digits[0].shape[0] + 30, a_panel)

        a_credit = window(seconds, CREDIT_IN, 99, 0.6) * fade
        if a_credit > 0:
            label(
                image,
                credit,
                credit_halo,
                WIDTH // 2,
                CREDIT_Y,
                ink,
                0.8 * a_credit,
                "centre",
            )
        return image

    still = os.environ.get("RP_STILL")  # a clean frame at that second, e.g. a cover
    if still:
        frame = int(round(float(still) / DURATION * (FRAME_COUNT - 1)))
        image = np.clip(render(frame, clean=True), 0, 255).astype(np.uint8)
        path = settings.output_path / settings.filename / f"still_{float(still):g}s.png"
        cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        logger.success(f"Still frame {frame}: {path}")
        return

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
    track = soundtrack(MUSIC, settings.audio_rng, music_events(lib, date, today))
    settings.save_video(fps=FPS, crf=18, audio=track)


if __name__ == "__main__":
    generate()
