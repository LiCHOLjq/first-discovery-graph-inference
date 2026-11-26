"""Generate the paper's first-discovery and shared-prefix schematics.

Run from any directory with Python and Matplotlib. PDF retains vector paths and
embedded text. PNG is a 420 dpi counterpart for the Word manuscript.
"""

from math import hypot
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


OUTPUT = Path(__file__).resolve().parent
INK = "#1d303e"
MUTED = "#4c626e"
BLUE = "#1c6686"
PALE = "#e7f2f5"
ACCENT = "#9a5422"
WARM = "#fbf0e5"
FAINT = "#b5c0c6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 9,
    "pdf.fonttype": 42,
    "text.color": INK,
})


def canvas(width, height):
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(0, height), aspect="equal")
    ax.axis("off")
    return fig, ax


def txt(ax, x, y, label, **style):
    ax.text(x, y, label, va="center", **style)


def arrow(ax, start, end, color=BLUE, dashed=False):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=8, linewidth=1.1,
        color=color, linestyle=(0, (2, 2)) if dashed else "-",
        shrinkA=0, shrinkB=0, joinstyle="round",
    ))


def graph_edge(ax, start, end, selected):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = hypot(dx, dy)
    unit = (dx / length, dy / length)
    p = (start[0] + 0.155 * unit[0], start[1] + 0.155 * unit[1])
    q = (end[0] - 0.168 * unit[0], end[1] - 0.168 * unit[1])
    arrow(ax, p, q, BLUE if selected else FAINT, dashed=not selected)


def vertex(ax, position, symbol, seed):
    ax.add_patch(Circle(position, 0.13, edgecolor=INK, facecolor=PALE, lw=1))
    if seed:
        ax.add_patch(Circle(position, 0.16, edgecolor=INK, fill=False, lw=1))
    txt(ax, *position, f"${symbol}$", ha="center", fontsize=10)


def save(fig, stem):
    fig.savefig(OUTPUT / f"{stem}.pdf")
    fig.savefig(OUTPUT / f"{stem}.png", dpi=420)
    plt.close(fig)


def first_discovery():
    fig, ax = canvas(6.4, 2.20)
    panels = [
        ("a", "Singleton", (True, True), r"$P=1$", r"$Y_r=0$"),
        ("b", "Merged", (True, False), r"$P=1/2$", r"$Y_r=0$"),
        ("c", "Merged", (False, True), r"$P=1/2$", r"$Y_r=1$"),
    ]
    for i, (letter, title, selected, chance, result) in enumerate(panels):
        left = i * 2.14
        txt(ax, left + 0.06, 2.02, f"({letter})  {title}", weight="bold", fontsize=10)
        txt(ax, left + 1.97, 2.02, chance, ha="right", fontsize=8.5)
        role = r"Neighbor $u$ at depth 1" if i == 0 else r"Co-seed $u$ at depth 0"
        txt(ax, left + 0.06, 1.74, role, fontsize=8.5, color=MUTED)
        a, b = (left + 0.59, 1.37), (left + 0.59, 0.83)
        u, r = (left + 1.17, 1.10), (left + 1.81, 1.10)
        graph_edge(ax, a, u, selected[0])
        graph_edge(ax, b, u, selected[1])
        graph_edge(ax, u, r, True)
        for position, symbol, seed in [
            (a, "a", False), (b, "b", False), (u, "u", i > 0), (r, "r", True)
        ]:
            vertex(ax, position, symbol, seed)
        txt(ax, left + 0.36, a[1], "−1", ha="right")
        txt(ax, left + 0.36, b[1], "+1", ha="right")
        sample = r"$m_u=2$" if i == 0 else r"$m_u=1$"
        txt(ax, left + 1.05, 0.50, sample + "    " + result,
            ha="center", fontsize=9.5, color=INK)
    for x in [2.10, 4.24]:
        ax.plot([x, x], [0.36, 2.10], color=FAINT, lw=0.6)
    txt(ax, 3.20, 0.15, "Double ring = seed     •     Solid edge = sampled     •     Dashed edge = omitted",
        fontsize=8.1, color=MUTED, ha="center")
    save(fig, "first_discovery")


def state_box(ax, cx, cy, key):
    ax.add_patch(FancyBboxPatch(
        (cx - 0.32, cy - 0.15), 0.64, 0.30,
        boxstyle="round,pad=0.012,rounding_size=0.055",
        edgecolor=ACCENT, facecolor=WARM, lw=1,
    ))
    txt(ax, cx, cy, key, color=INK, ha="center", fontsize=9.5)


def shared_prefix():
    fig, ax = canvas(6.4, 1.96)
    # Use one realization of a uniform order, shown left to right. Only the
    # length of the prefix changes between the two roles in a singleton plan.
    for i, degree in enumerate((2, 1)):
        left = 3.25 * i
        title = "(a)  Two incoming neighbors" if degree == 2 else "(b)  One incoming neighbor"
        txt(ax, left + 0.06, 1.78, title, weight="bold", fontsize=10)
        for x, label in [(0.07, "Role of $v$"), (1.03, "Prefix used"), (2.37, "State key")]:
            txt(ax, left + x, 1.43, label, fontsize=8.2, color=MUTED)
        for row, (role, fanout) in enumerate([("Root", 1), ("Neighbor", 2)]):
            y = 1.06 - 0.47 * row
            txt(ax, left + 0.07, y, role)
            m = min(fanout, degree)
            for j, neighbor in enumerate(("a", "b")[:degree]):
                x = left + 1.04 + 0.35 * j
                active = j < m
                ax.add_patch(Rectangle((x, y - 0.14), 0.31, 0.28,
                                       facecolor=PALE if active else "white",
                                       edgecolor=BLUE if active else FAINT,
                                       linestyle="-" if active else (0, (2, 2)),
                                       linewidth=1))
                txt(ax, x + 0.155, y, f"${neighbor}$", ha="center",
                    color=INK if active else MUTED, fontsize=9.5)
            end_y = y if degree == 2 else 0.825
            arrow(ax, (left + 1.77, y), (left + 2.31, end_y), MUTED)
            if degree == 2 or row == 0:
                state_box(ax, left + 2.66, end_y, rf"$(v,{m})$")
        summary = "Distinct prefixes require two keys." if degree == 2 else "Degree clipping gives one key."
        txt(ax, left + 0.07, 0.18, summary, fontsize=8.4)
    ax.plot([3.15, 3.15], [0.11, 1.88], color=FAINT, lw=0.6)
    save(fig, "shared_prefix")


if __name__ == "__main__":
    first_discovery()
    shared_prefix()
