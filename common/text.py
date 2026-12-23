r"""
On-screen text for videos: a LaTeX line on a soft dark halo, and a number that counts.

    title = Text(r"$\mathrm{one\ rule}$", 60)          # once, outside the frame function
    count = Counter(72, longest=1_000_000)
    ...
    title.draw(image, WIDTH // 2, 300, BONE, alpha)    # per frame
    count.draw(image, 1_234, WIDTH // 2, 420, GOLD)    # 1,234

`image` is a float (H, W, 3) array; `colour` is in its channel order and range (0..1 or
0..255). Everything is typeset in the constructors because mathtext isn't thread-safe;
`draw` is safe inside parallel frames. Keep text in y 230-1250, see the doc's house style.
"""

from __future__ import annotations

import cv2
import numpy as np

from common.video import WIDTH, blit_mask, latex_mask

HALO_SIGMA = 13.0  # px of blur
HALO_GAIN = 2.6
HALO_OPACITY = 0.6
MARGIN = 30  # px a line must leave free on each side


def halo_of(mask: np.ndarray, sigma: float = HALO_SIGMA) -> tuple[np.ndarray, int]:
    """(halo, pad): the blurred mask, larger than `mask` by `pad` px on every side."""
    pad = int(3 * sigma)
    halo = cv2.GaussianBlur(np.pad(mask, pad), (0, 0), sigma)
    return np.clip(halo * HALO_GAIN, 0, 1), pad


def _draw(image, mask, halo, pad, x, y, colour, alpha, anchor, halo_opacity):
    if alpha <= 0.003:
        return
    x, y = int(round(x)), int(round(y))
    if anchor == "centre":
        x -= mask.shape[1] // 2
    elif anchor == "right":
        x -= mask.shape[1]
    elif anchor != "left":
        raise ValueError(f"anchor is 'left', 'centre' or 'right', not {anchor!r}")
    blit_mask(image, halo, x - pad, y - pad, (0.0, 0.0, 0.0), halo_opacity * alpha)
    blit_mask(image, mask, x, y, colour, alpha)


def _check_width(width: int, what: str):
    if width > WIDTH - 2 * MARGIN:
        raise ValueError(
            f"{what} is {width} px wide, the frame has {WIDTH - 2 * MARGIN}"
        )


class Text:
    """A LaTeX line and its halo. Raises if it is too wide for the frame."""

    def __init__(self, tex: str, size: float, halo_opacity: float = HALO_OPACITY):
        self.mask = latex_mask(tex, size)
        self.height, self.width = self.mask.shape
        self.halo, self.pad = halo_of(self.mask)
        self.halo_opacity = halo_opacity
        _check_width(self.width, tex)

    def draw(self, image, x, y, colour, alpha=1.0, anchor="centre"):
        """In place, with its top at y and x its left edge, centre or right edge."""
        _draw(image, self.mask, self.halo, self.pad, x, y, colour, alpha, anchor,
              self.halo_opacity)  # fmt: skip


class Counter:
    """
    Whole numbers with thousands separators, typeset from per-digit masks so the value can
    change every frame. Digits have equal widths, so the number doesn't jitter as it runs.
    `longest` is the largest value it will show, checked against the frame's width.
    """

    def __init__(self, size: float, longest: int, halo_opacity: float = HALO_OPACITY):
        # One line for a shared baseline, cut into glyphs at the gaps between ink.
        row = latex_mask(r"$0\ 1\ 2\ 3\ 4\ 5\ 6\ 7\ 8\ 9\ {,}$", size)
        ink = np.concatenate([[False], row.max(0) > 0.02, [False]])
        edges = np.flatnonzero(ink[1:] != ink[:-1])
        glyphs = [row[:, a:b] for a, b in zip(edges[::2], edges[1::2])]
        if len(glyphs) != 11:
            raise ValueError(f"digits at size {size} split into {len(glyphs)} glyphs")
        gap = max(2, round(0.06 * size))
        cell = max(g.shape[1] for g in glyphs[:10]) + gap
        self.glyphs = {}
        for char, glyph in zip("0123456789,", glyphs):
            space = (cell if char != "," else glyph.shape[1] + 2 * gap) - glyph.shape[1]
            sides = (space // 2, space - space // 2)
            self.glyphs[char] = np.pad(glyph, ((0, 0), sides))
        self.halo_opacity = halo_opacity
        self.height = row.shape[0]
        _check_width(self.mask(longest).shape[1], f"{longest:,}")

    def mask(self, value: int) -> np.ndarray:
        """The number as an alpha mask, e.g. to put a label beside it with np.hstack."""
        if value < 0:
            raise ValueError("Counter shows whole numbers from 0 up")
        return np.hstack([self.glyphs[c] for c in f"{int(value):,}"])

    def draw(self, image, value: int, x, y, colour, alpha=1.0, anchor="centre"):
        """Like `Text.draw`, for the number `value`."""
        if alpha <= 0.003:
            return
        mask = self.mask(value)
        halo, pad = halo_of(mask)
        _draw(image, mask, halo, pad, x, y, colour, alpha, anchor, self.halo_opacity)
