"""One look for every report figure: thin marks, hairline grid, a fixed categorical order.

Colors follow the dataviz reference palette (validated for color-vision deficiency in the
order used here). Identity never rests on color alone: every figure has its numbers in the
report's tables.md.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
CONTEXT = "#b8b8b8"  # de-emphasized series
CONTEXT_DARK = "#8a8a8a"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ACCENT = SERIES[0]
BLUE_LIGHT = "#84b9f3"
BLUE_DARK = "#1757ac"
BAND = "#e9f2fc"  # a wash of the accent, for reference intervals

SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f5f9fe", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
DIV = LinearSegmentedColormap.from_list(
    "div_red_blue", ["#b3282a", "#ec8a8b", "#efefef", "#84b9f3", "#1757ac"]
)

# the families of the SEER lineage, in the palette's fixed order (for the few overlays)
FAMILY_COLORS = {
    "seer": SERIES[0],
    "seer_v2": SERIES[1],
    "seer_fb": SERIES[2],
    "seer_eb": SERIES[3],
}


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "text.color": INK,
        "lines.linewidth": 1.8,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "figure.dpi": 100,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })


def save(fig, out_dir: str, name: str) -> str:
    """Save as PNG without version or date metadata, so re-running changes no unchanged figure."""
    os.makedirs(os.path.join(out_dir, "figs"), exist_ok=True)
    path = os.path.join(out_dir, "figs", f"{name}.png")
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)
    return path


def pct(ax, axis="y"):
    from matplotlib.ticker import FuncFormatter

    fmt = FuncFormatter(lambda v, _: f"{v:.0%}" if abs(v) < 10 else f"{v:.0f}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def heatmap(ax, values, rows, cols, cmap=SEQ, vmin=0.0, vmax=1.0, fmt="{:.2f}", counts=None,
            text_threshold=0.55):
    """A grid of cells with the value printed in each (white on dark cells)."""
    import numpy as np

    arr = np.array(values, dtype=float)
    ax.imshow(np.ma.masked_invalid(arr), cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(cols))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(rows))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    norm = (arr - vmin) / (vmax - vmin)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            if np.isnan(arr[i, j]):
                continue
            dark = norm[i, j] > text_threshold if cmap is SEQ else abs(norm[i, j] - 0.5) > 0.32
            label = fmt.format(arr[i, j])
            if counts is not None and counts[i][j] is not None:
                label += f"\n({counts[i][j]})"
            ax.text(j, i, label, ha="center", va="center", fontsize=7.5,
                    color="white" if dark else INK)


def md_table(header, lines) -> str:
    """A Markdown table; columns whose cells all start like a number are right-aligned."""
    import re

    def numeric(j):
        cells = [str(line[j]) for line in lines if str(line[j]).strip()]
        return bool(cells) and all(re.match(r"^[+\-−]?[\d.]", c) for c in cells)

    out = ["| " + " | ".join(header) + " |", "|" + "|".join(
        " ---: " if numeric(j) else " --- " for j in range(len(header))) + "|"]
    out += ["| " + " | ".join(str(c) for c in line) + " |" for line in lines]
    return "\n".join(out)
