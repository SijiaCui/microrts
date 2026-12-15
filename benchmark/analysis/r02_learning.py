"""Report 02, learning curves: how each SEER run's score moves over its 10 batches."""
import matplotlib.pyplot as plt
import numpy as np

from benchmark.analysis import style
from benchmark.analysis.common import (
    BOTS5, SEER_METHODS, main_llm_games, maps_present, reference_kind, zero_experience,
)
from benchmark.analysis.data import BOT_SHORT, bootstrap_diff, by, mean_score, permutation_trend, summary
from benchmark.analysis.r01_overview import MAP_TITLES

LINEAGE = ["seer", "seer_v2", "seer_fb", "seer_eb"]
VARIANTS = [("8x8", "seer_w_tips"), ("8x8", "seer_fb_w_tips"), ("8x8", "seer_opp"),
            ("8x8", "seer_opp_fb"), ("8x8", "seer_fb+think"), ("16x16", "seer_opp_eb")]


def runs_of(all_games):
    """{(map, method): games} of the SEER runs that played in batches."""
    gs = [g for g in main_llm_games(all_games) if g["batch"] is not None]
    return by(gs, "map", "method")


def curve(gs):
    batches = sorted({g["batch"] for g in gs})
    per = by(gs, "batch")
    return batches, [mean_score(per[b]) for b in batches], [len(per[b]) for b in batches]


def rolling(ys, k=3):
    ys = np.asarray(ys, float)
    out = np.full(len(ys), np.nan)
    for i in range(k // 2, len(ys) - k // 2):
        out[i] = ys[i - k // 2:i + k // 2 + 1].mean()
    return out


def panel(ax, all_games, m, method, gs, show_ref_label=False):
    base, ref = zero_experience(all_games, m, reference_kind(method))
    rs = summary(ref)
    ax.axhspan(rs["lo"], rs["hi"], color="#f0f0f0", lw=0, zorder=0)
    ax.axhline(rs["score"], color=style.CONTEXT_DARK, lw=1, zorder=1)
    xs, ys, ns = curve(gs)
    ax.plot(xs, ys, "o", ms=4.5, color=style.BLUE_LIGHT, mec="white", mew=1, zorder=3)
    ax.plot(xs, rolling(ys), color=style.ACCENT, lw=2, zorder=4)
    s = summary(gs)
    ax.text(0.98, 0.04, f"overall {s['score']:.2f}", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=8, color=style.INK)
    if show_ref_label:
        ax.text(1.2, rs["score"] + 0.03, "zero-exp. ref.", fontsize=7, color=style.INK2, va="bottom")
    ax.set_xticks([1, 5, 10])
    ax.set_xlim(0.5, 10.5)


def lineage_grid(all_games, out_dir):
    runs = runs_of(all_games)
    maps = maps_present(all_games)
    fig, axes = plt.subplots(len(LINEAGE), len(maps), figsize=(10, 8.2), sharex=True)
    for i, method in enumerate(LINEAGE):
        for j, m in enumerate(maps):
            ax = axes[i][j]
            gs = runs.get((m, method))
            ylim = (0.6, 1.0) if m == "4x4" else (0, 1)
            ax.set_ylim(*ylim)
            style.pct(ax)
            if not gs:
                ax.text(0.5, 0.5, "not run", ha="center", va="center", transform=ax.transAxes,
                        color=style.INK2, fontsize=8)
                ax.grid(False)
                ax.set_yticks([])
            else:
                panel(ax, all_games, m, method, gs, show_ref_label=(i == 0 and j == 0))
            if i == 0:
                ax.set_title(MAP_TITLES[m] + ("  (y from 60%)" if m == "4x4" else ""), fontsize=9)
            if j == 0:
                ax.set_ylabel(method, color=style.INK, fontsize=9.5, fontweight="semibold")
            if i == len(LINEAGE) - 1:
                ax.set_xlabel("batch")
    fig.suptitle("Score per batch (dots, 20 games each) and its 3-batch mean (line); gray: zero-experience "
                 "reference and its 95% interval", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    style.save(fig, out_dir, "01_lineage_curves")


def variants_grid(all_games, out_dir):
    runs = runs_of(all_games)
    present = [(m, method) for m, method in VARIANTS if (m, method) in runs]
    cols = 3
    rows = (len(present) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(10, 2.5 * rows + 0.6), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, (m, method) in zip(axes, present):
        panel(ax, all_games, m, method, runs[(m, method)])
        ax.set_ylim(0, 1)
        style.pct(ax)
        base, _ = zero_experience(all_games, m, reference_kind(method))
        ax.set_title(f"{method} · {MAP_TITLES[m]}", fontsize=9)
        ax.text(0.02, 0.96, f"ref: {base} + B1", transform=ax.transAxes, fontsize=7,
                color=style.INK2, va="top")
    for ax in axes[len(present):]:
        ax.set_visible(False)
    for ax in axes[-cols:]:
        ax.set_xlabel("batch")
    fig.suptitle("Variants: tips, opponent-filtered pools and thinking", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    style.save(fig, out_dir, "02_variant_curves")


def early_late(all_games, out_dir, tables):
    runs = runs_of(all_games)
    maps = maps_present(all_games)
    order = [(m, method) for m in maps for method in
             ["seer", "seer_w_tips", "seer_opp", "seer_v2", "seer_fb", "seer_fb_w_tips", "seer_opp_fb",
              "seer_fb+think", "seer_eb", "seer_opp_eb"] if (m, method) in runs]
    lines = []
    fig, ax = plt.subplots(figsize=(8.6, 0.33 * len(order) + 1.2))
    labels = []
    for k, (m, method) in enumerate(order):
        gs = runs[(m, method)]
        early = [g["score"] for g in gs if g["batch"] <= 3]
        late = [g["score"] for g in gs if g["batch"] >= 8]
        d, lo, hi = bootstrap_diff(early, late)
        xs, ys, _ = curve(gs)
        slope, p = permutation_trend([g["batch"] for g in gs], [g["score"] for g in gs])
        y = len(order) - 1 - k
        e, l_ = np.mean(early), np.mean(late)
        ax.plot([e, l_], [y, y], color=style.AXIS, lw=1.6, zorder=1)
        ax.plot(e, y, "o", ms=6, color=style.BLUE_LIGHT, mec="white", mew=1.2, zorder=2,
                label="batches 1–3" if k == 0 else None)
        ax.plot(l_, y, "o", ms=6, color=style.BLUE_DARK, mec="white", mew=1.2, zorder=3,
                label="batches 8–10" if k == 0 else None)
        sig = lo > 0 or hi < 0
        ax.text(1.02, y, f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]" + (" *" if sig else ""), va="center",
                fontsize=7.5, color=style.INK if sig else style.INK2, transform=ax.get_yaxis_transform())
        labels.append(f"{method} · {m}")
        lines.append([m, method, len(early), f"{e:.3f}", len(late), f"{l_:.3f}", f"{d:+.3f}",
                      f"{lo:+.3f} … {hi:+.3f}", f"{slope * 9:+.3f}", f"{p:.3f}"])
    ax.set_yticks(range(len(order)), labels[::-1])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1)
    style.pct(ax, "x")
    ax.set_xlabel("Score (60 games per end; 30 for seer_fb+think)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title("Early vs late: Δ late − early with 95% bootstrap interval (right; * excludes 0)",
                 fontsize=9.5, pad=22)
    for i, (m, method) in enumerate(order[::-1]):
        if i and order[::-1][i - 1][0] != m:
            ax.axhline(i - 0.5, color=style.GRID, lw=1)
    fig.tight_layout()
    style.save(fig, out_dir, "03_early_vs_late")
    tables.append(("Early vs late batches and linear trend (figure 03_early_vs_late)", style.md_table(
        ["Map", "Method", "N B1–3", "Score B1–3", "N B8–10", "Score B8–10", "Δ", "95% CI (bootstrap)",
         "Trend B1→B10 (slope × 9)", "Permutation p"], lines)))


def batch_table(all_games, tables):
    runs = runs_of(all_games)
    lines = []
    for (m, method), gs in sorted(runs.items(), key=lambda kv: (style_order(kv[0][0]),
                                                                  SEER_METHODS.index(kv[0][1]))):
        xs, ys, ns = curve(gs)
        lines.append([m, method] + [f"{y:.2f}" for y in ys] + [f"{summary(gs)['score']:.3f}"])
    tables.append(("Score per batch (figures 01 and 02; 20 games per batch, 10 for seer_fb+think)",
                   style.md_table(["Map", "Method"] + [f"B{b}" for b in range(1, 11)] + ["Overall"], lines)))


def style_order(m):
    return ["8x8", "16x16", "melee6", "4x4"].index(m)


SHOWCASE = [("8x8", "seer"), ("8x8", "seer_v2"), ("8x8", "seer_fb"), ("8x8", "seer_opp_fb"),
            ("8x8", "seer_eb"), ("16x16", "seer_v2"), ("16x16", "seer_fb"), ("16x16", "seer_eb"),
            ("melee6", "seer_fb"), ("melee6", "seer_eb")]


def opponent_batches(all_games, out_dir, tables):
    runs = runs_of(all_games)
    present = [k for k in SHOWCASE if k in runs]
    cols = 2
    rows = (len(present) + 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(10, 1.6 * rows + 0.8), sharex=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    lines = []
    for ax, (m, method) in zip(axes, present):
        gs = runs[(m, method)]
        grid = by(gs, "opponent", "batch")
        values = [[mean_score(grid.get((o, b), [])) if grid.get((o, b)) else np.nan for b in range(1, 11)]
                  for o in BOTS5]
        ax.imshow(np.ma.masked_invalid(values), cmap=style.SEQ, vmin=0, vmax=1, aspect="auto")
        ax.set_yticks(range(len(BOTS5)), [BOT_SHORT[o] for o in BOTS5])
        ax.set_xticks(range(10), [str(b) for b in range(1, 11)])
        ax.set_xticks([x + 0.5 for x in range(9)], minor=True)
        ax.set_yticks([y + 0.5 for y in range(4)], minor=True)
        ax.grid(False)
        ax.grid(which="minor", color="white", lw=1.5)
        ax.tick_params(which="minor", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{method} · {MAP_TITLES[m]}", fontsize=9)
        for o, row in zip(BOTS5, values):
            lines.append([m, method, o] + ["" if np.isnan(v) else f"{v:.2f}" for v in row])
    for ax in axes[len(present):]:
        ax.set_visible(False)
    for ax in axes[-cols:]:
        ax.set_xlabel("batch")
    sm = plt.cm.ScalarMappable(cmap=style.SEQ, norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, ax=axes.tolist(), fraction=0.025, pad=0.01, aspect=30)
    cbar.outline.set_visible(False)
    cbar.set_label("score (4 games per cell)", color=style.INK2)
    fig.suptitle("Where learning happens: score per opponent and batch", x=0.01, ha="left", fontsize=10)
    style.save(fig, out_dir, "04_opponent_by_batch")
    tables.append(("Score per opponent and batch (figure 04_opponent_by_batch; 4 games per cell)",
                   style.md_table(["Map", "Method", "Opponent"] + [f"B{b}" for b in range(1, 11)], lines)))


def build(all_games, out_dir):
    style.setup()
    tables = []
    lineage_grid(all_games, out_dir)
    variants_grid(all_games, out_dir)
    early_late(all_games, out_dir, tables)
    opponent_batches(all_games, out_dir, tables)
    batch_table(all_games, tables)
    return tables
