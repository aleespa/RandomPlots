"""
Fibonacci Day: one Instagram Story card.

November 23, written 11/23, starts the Fibonacci sequence: 1, 1, 2, 3. The card is the
classic tiling by Fibonacci squares (1 to 34) with the spiral of quarter circles through
them, in the palette of the day's post (lab/2026/1123_fibonacci.py), and points to it.
"""

import gc

import numpy as np
from loguru import logger
from matplotlib import patches
from matplotlib import pyplot as plt

from common.image_processing import ImageProcessingSettings

BACKGROUND = "#0b0d14"
INK = "#f4f0e7"
MUTED = "#8a8fa3"
SIZES = [1, 1, 2, 3, 5, 8, 13, 21, 34]
PALETTE = {  # the rose window's glass: teal, violet, rose, coral, gold
    1: "#0f6b78",
    2: "#2a8f95",
    3: "#5a3b86",
    5: "#8a3a7c",
    8: "#b23a6a",
    13: "#e8673f",
    21: "#f6b545",
    34: "#ec6a46",
}
WIDTH, HEIGHT = 1080, 1920  # px; content stays between y = 270 and 1640


def tiling():
    """
    [(x, y, s, centre, start angle)]: square k is placed right, up, left, down of the
    bounding box in turn; its quarter circle is centred on the corner that keeps the
    spiral continuous.
    """
    squares = [(0, 0, 1, (1, 1), 180)]
    x0, y0, x1, y1 = 0, 0, 1, 1
    for k, s in enumerate(SIZES[1:]):
        side = k % 4
        if side == 0:  # right
            x, y, centre, angle = x1, y0, (x1, y0 + s), 270
            x1 += s
        elif side == 1:  # up
            x, y, centre, angle = x0, y1, (x0, y1), 0
            y1 += s
        elif side == 2:  # left
            x, y, centre, angle = x0 - s, y0, (x0, y0), 90
            x0 -= s
        else:  # down
            x, y, centre, angle = x0, y0 - s, (x0 + s, y0), 180
            y0 -= s
        squares.append((x, y, s, centre, angle))
    return squares, (x0, y0, x1, y1)


def generate(settings: ImageProcessingSettings = None):
    """
    A 1080x1920 Story card: the Fibonacci square tiling (34 x 55 units, drawn transposed
    so it lies landscape),
    squares filled with the post's palette and separated by thin gaps, numbers in the
    squares of side 3 and up, the spiral of quarter circles in ink; above, "Fibonacci
    Day" and 11/23 -> 1, 1, 2, 3; below, the rule and a pointer to the post.
    Matplotlib, Computer Modern mathtext.
    """
    settings = settings or ImageProcessingSettings(1)
    plt.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100, facecolor=BACKGROUND)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(HEIGHT, 0)  # y down, like pixels
    ax.axis("off")

    squares, (bx0, by0, bx1, by1) = tiling()
    # the tiling is 34 wide x 55 tall; it is drawn transposed (55 across, 34 down)
    unit = 980 / (by1 - by0)
    left = (WIDTH - unit * (by1 - by0)) / 2
    top = 650

    def to_px(x, y):  # tiling units -> pixels, transposed: y across, x down
        return left + unit * (y - by0), top + unit * (x - bx0)

    gap = 3.0
    for x, y, s, _, _ in squares:
        px, py = to_px(x, y)
        ax.add_patch(
            patches.Rectangle(
                (px + gap, py + gap),
                unit * s - 2 * gap,
                unit * s - 2 * gap,
                facecolor=PALETTE[s],
                edgecolor="none",
                alpha=0.88,
            )
        )
        if s >= 3:
            cx, cy = to_px(x + s / 2, y + s / 2)
            ax.text(
                cx,
                cy,
                rf"${s}$",
                color=BACKGROUND,
                ha="center",
                va="center",
                fontsize=min(14 + 2.6 * s, 80),
                alpha=0.75,
            )
    for x, y, s, centre, angle in squares:
        theta = np.radians(np.linspace(angle, angle + 90, 60))
        xs = centre[0] + s * np.cos(theta)
        ys = centre[1] + s * np.sin(theta)
        px, py = to_px(xs, ys)
        ax.plot(px, py, color=INK, lw=3.2, solid_capstyle="round")

    def line(y, tex, size, colour):
        ax.text(
            WIDTH / 2, y, tex, color=colour, ha="center", va="center", fontsize=size
        )

    line(330, r"$\mathrm{November\ 23}$", 30, MUTED)
    line(420, r"$\mathrm{Fibonacci\ Day}$", 72, INK)
    line(
        535,
        r"$11/23\ \ \to\ \ 1{,}\ 1{,}\ 2{,}\ 3{,}\ \ldots$",
        44,
        PALETTE[21],
    )
    bottom = top + unit * (bx1 - bx0)
    line(
        bottom + 95,
        r"$\mathrm{each\ number\ is\ the\ sum\ of\ the\ two\ before\ it}$",
        30,
        INK,
    )
    line(
        bottom + 160,
        r"$1{,}\ 1{,}\ 2{,}\ 3{,}\ 5{,}\ 8{,}\ 13{,}\ 21{,}\ 34{,}\ 55{,}\ 89{,}\ \ldots$",
        32,
        MUTED,
    )
    line(
        bottom + 300,
        r"$\mathrm{New\ post\ on\ the\ profile}$",
        30,
        PALETTE[21],
    )

    settings.save_to_png(fig, BACKGROUND)
    logger.info(
        f"Story card: tiling {bx1 - bx0} x {by1 - by0} units, bottom at {bottom:.0f} px"
    )
    plt.close()
    gc.collect()


if __name__ == "__main__":
    generate()
