"""Report 05, recall mechanisms: what SEER recalled, whether the LLM copied it, and why some
variants learn and others collapse. Reads every plan call from the SEER run logs (cached)."""
import os
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from benchmark.analysis import style
from benchmark.analysis.common import BOTS5, SEER_METHODS, main_llm_games, maps_present
from benchmark.analysis.data import (
    BOT_SHORT, MAP_SHORT, by, mean_score, plan_calls, plan_lookup, pool_records,
)
from benchmark.analysis.r01_overview import MAP_TITLES

NEEDS_LOGS = True
FAMILIES = ["seer", "seer_v2", "seer_fb", "seer_eb"]
FEEDBACK = ["seer_fb", "seer_eb"]
MAP_FULL = {v: k for k, v in MAP_SHORT.items()}
RUSH_DIST = 0.30


def source_opponent(src: str) -> str:
    if src.startswith("seed:"):
        return "seed"
    match = src.split("/")[-2] if "/" in src else ""
    return match.split("_vs_", 1)[1] if "_vs_" in match else "?"


class Calls:
    """Every plan call of the batched SEER runs, joined with its game."""

    def __init__(self, all_games, runs, refresh):
        self.runs = runs
        self.games = {}
        for g in main_llm_games(all_games):
            if g["batch"] is not None and g["method"].startswith("seer"):
                self.games[g["run_dir"]] = g
        self.experiments = sorted({g["experiment"] for g in self.games.values()})
        cache = os.path.join(runs, ".cache")
        self.logs = {}
        for e in self.experiments:
            self.logs.update(plan_calls(runs, e, cache, refresh=refresh))
        self._lookups = {}

    def lookup(self, src):
        """The normalized plan of a recalled experience (game path, plan index)."""
        if src[0].startswith("seed:"):
            m = src[0].split(":")[1]
            key = ("seed", m)
            if key not in self._lookups:
                self._lookups[key] = plan_lookup(self.runs, "__none__", m)
            return self._lookups[key].get((src[0], None))
        exp = src[0].split("/")[1]
        if exp not in self._lookups:
            m = next(g["map"] for g in self.games.values() if g["experiment"] == exp)
            self._lookups[exp] = plan_lookup(self.runs, exp, MAP_FULL[m])
        return self._lookups[exp].get(src)

    def rows(self):
        """One dict per plan call with its game's fields."""
        for run_dir, log in self.logs.items():
            g = self.games.get(run_dir)
            if g is None:
                continue
            for i, call in enumerate(log["calls"]):
                rec = call["recalled"]
                plans = [self.lookup((r[5], r[6])) for r in rec]
                keys = [p if p else f"{r[5]}#{r[6]}" for p, r in zip(plans, rec)]
                yield {
                    **{k: g[k] for k in ("experiment", "map", "method", "opponent", "batch", "score",
                                         "end_step", "run_dir")},
                    "call": i,
                    "step": call["step"],
                    "n_recalled": len(rec),
                    "distinct": len(set(keys)),
                    "copy_any": bool(call["plan"]) and call["plan"] in [p for p in plans if p],
                    "copy_top1": bool(call["plan"]) and bool(plans) and call["plan"] == plans[0],
                    "has_plan": bool(call["plan"]),
                    "top1_src": source_opponent(rec[0][5]) if rec else None,
                    "top1_full": f"{rec[0][5]}#{rec[0][6]}" if rec else None,
                    "top1_u": rec[0][4] if rec else None,
                    "recalled_u": [r[4] for r in rec if r[4] is not None],
                    "top1_s": rec[0][1:4] if rec else None,
                    "enemy_dist": call["enemy_dist"],
                    "intent_spatial": call["intent_spatial"],
                    "enemy_workers": call["enemy_workers"],
                    "pool": log["pool"],
                }


def per_batch(rows, key, keep=lambda r: True):
    groups = defaultdict(list)
    for r in rows:
        if keep(r):
            groups[r["batch"]].append(r[key])
    xs = sorted(groups)
    return xs, [float(np.mean(groups[x])) for x in xs], [len(groups[x]) for x in xs]


def family_lines(ax, rows_by_method, key, keep=lambda r: True, ylim=(0, 1), pct=True):
    """One line per lineage family (fixed colors), direct-labeled at the right end."""
    ends = []
    for method in FAMILIES:
        rows = rows_by_method.get(method)
        if not rows:
            continue
        xs, ys, _ = per_batch(rows, key, keep)
        color = style.FAMILY_COLORS[method]
        ax.plot(xs, ys, color=color, lw=1.8, marker="o", ms=3.5, mec="white", mew=0.8)
        ends.append((ys[-1], method, color))
    ax.set_xticks([1, 5, 10])
    ax.set_xlim(0.5, 12.2)
    ax.set_ylim(*ylim)
    if pct:
        style.pct(ax)
    # direct labels at the line ends, nudged apart only when they would overlap
    span = ylim[1] - ylim[0]
    merged = []
    for y, method, color in sorted(ends):
        if merged and abs(merged[-1][0] - y) < 0.004 * span:
            merged[-1][1].append(method)
        else:
            merged.append([y, [method]])
    placed = []
    for y, methods in merged:
        y_text = max([y] + [p + 0.075 * span for p in placed[-1:]])
        placed.append(y_text)
        ax.text(10.25, y_text, " / ".join(methods), fontsize=7, color=style.INK2, va="center")


def legend_families(fig):
    handles = [Line2D([], [], color=style.FAMILY_COLORS[m], lw=2, marker="o", ms=4, label=m) for m in FAMILIES]
    fig.legend(handles=handles, loc="outside upper right", ncol=4)


def diversity(calls_rows, out_dir, tables, maps):
    fig, axes = plt.subplots(1, len(maps), figsize=(11, 3.0), sharey=True, constrained_layout=True)
    lines = []
    for ax, m in zip(axes, maps):
        rows = by([r for r in calls_rows if r["map"] == m and r["n_recalled"] == 4], "method")
        family_lines(ax, rows, "distinct", ylim=(1, 4.3), pct=False)
        ax.set_title(MAP_TITLES[m], fontsize=9)
        ax.set_xlabel("batch")
        for method, rs in sorted(rows.items(), key=lambda kv: SEER_METHODS.index(kv[0])):
            b10 = [r for r in rs if r["batch"] == 10]
            if b10:
                lines.append([m, method, len(b10), f"{np.mean([r['distinct'] for r in b10]):.2f}",
                              f"{np.mean([r['distinct'] == 4 for r in b10]):.1%}",
                              f"{np.mean([r['distinct'] == 1 for r in b10]):.1%}"])
    axes[0].set_ylabel("distinct plans among the 4 recalled")
    legend_families(fig)
    fig.suptitle("Recall diversity per batch", x=0.01, ha="left", fontsize=10, fontweight="semibold")
    style.save(fig, out_dir, "01_recall_diversity")
    tables.append(("Recall diversity in batch 10 (figure 01_recall_diversity; plan calls with 4 recalled)",
                   style.md_table(["Map", "Method", "Calls", "Mean distinct", "All 4 distinct", "All 4 identical"],
                                  lines)))


def copying(calls_rows, out_dir, tables, maps):
    fig, axes = plt.subplots(1, len(maps), figsize=(11, 3.0), sharey=True, constrained_layout=True)
    lines = []
    for ax, m in zip(axes, maps):
        rows = by([r for r in calls_rows if r["map"] == m and r["n_recalled"] and r["has_plan"]], "method")
        family_lines(ax, rows, "copy_any")
        ax.set_title(MAP_TITLES[m], fontsize=9)
        ax.set_xlabel("batch")
        for method, rs in sorted(rows.items(), key=lambda kv: SEER_METHODS.index(kv[0])):
            later = [r for r in rs if r["batch"] >= 2]
            if later:
                lines.append([m, method, len(later), f"{np.mean([r['copy_any'] for r in later]):.1%}",
                              f"{np.mean([r['copy_top1'] for r in later]):.1%}"])
    axes[0].set_ylabel("replies identical to a recalled plan")
    legend_families(fig)
    fig.suptitle("How often the LLM copies a recalled plan verbatim", x=0.01, ha="left", fontsize=10,
                 fontweight="semibold")
    style.save(fig, out_dir, "02_copy_rate")
    tables.append(("Verbatim copying, batches 2–10 (figure 02_copy_rate; plan calls with a recall and a valid reply)",
                   style.md_table(["Map", "Method", "Calls", "Copies any recalled", "Copies the top-1"], lines)))


def workerrush_deaths(all_games, out_dir, tables):
    llm = [g for g in main_llm_games(all_games) if g["map"] == "8x8" and g["opponent"] == "workerRushAI"
           and g["batch"] is not None]
    methods = [m for m in ["seer", "seer_v2", "seer_fb", "seer_eb", "seer_opp", "seer_w_tips"]
               if any(g["method"] == m for g in llm)]
    fig, axes = plt.subplots(len(methods), 1, figsize=(8, 1.05 * len(methods) + 0.9), sharex=True,
                             constrained_layout=True)
    lines = []
    bins = np.arange(0, 2050, 25)
    for ax, method in zip(axes, methods):
        gs = [g for g in llm if g["method"] == method]
        lost = [g["end_step"] for g in gs if g["score"] == 0]
        won = [g["end_step"] for g in gs if g["score"] == 1]
        ax.hist(lost, bins=bins, color=style.CONTEXT_DARK, rwidth=0.85, label="lost")
        ax.hist(won, bins=bins, color=style.ACCENT, rwidth=0.85, label="won")
        ax.set_yticks([])
        ax.grid(axis="y", visible=False)
        ax.text(-0.01, 0.5, method, transform=ax.transAxes, ha="right", va="center", fontsize=8.5)
        mode, count = Counter(lost).most_common(1)[0] if lost else (None, 0)
        for steps, word, yfrac in ((lost, "losses", 0.8), (won, "wins", 0.45)):
            if steps:
                at, n = Counter(steps).most_common(1)[0]
                if n >= 5:
                    ax.annotate(f"{n} {word} end at step {at}", (at, yfrac), xycoords=("data", "axes fraction"),
                                xytext=(at + 120, yfrac), fontsize=7.5, color=style.INK, va="center",
                                arrowprops=dict(arrowstyle="-", color=style.INK2, lw=0.8))
        late = [g for g in gs if g["batch"] >= 2]
        same = Counter(g["end_step"] for g in late if g["score"] == 0).most_common(1)
        lines.append([method, len(gs), f"{len(won)}/{len(gs)}", mode if lost else "", count,
                      f"{same[0][1]}/{len(late)} at step {same[0][0]}" if same else ""])
    axes[0].legend(loc="upper right", ncol=2)
    axes[-1].set_xlabel("end step")
    fig.suptitle("basesWorkers8x8 vs workerRushAI: when each game ended (25-step bins)", x=0.01, ha="left",
                 fontsize=10, fontweight="semibold")
    style.save(fig, out_dir, "03_workerrush_end_steps")
    tables.append(("End steps vs workerRushAI on 8x8 (figure 03_workerrush_end_steps)", style.md_table(
        ["Method", "Games", "Wins", "Most common losing step", "Losses at it", "B2–10 losses at one step"],
        lines)))


def rush_detection(calls_rows, out_dir, tables):
    """Left: distance of the nearest enemy unit to our base at the second plan on 8x8. Right: the
    share of all plan calls whose spatial intent is "rush", per opponent and map."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.2), constrained_layout=True,
                                  gridspec_kw={"width_ratios": [1.25, 1]})
    rng = np.random.default_rng(0)
    lines = []
    rows = [r for r in calls_rows if r["map"] == "8x8" and r["call"] == 1 and r["enemy_workers"] > 0]
    for i, o in enumerate(BOTS5):
        d = np.array([r["enemy_dist"] for r in rows if r["opponent"] == o])
        if not len(d):
            continue
        ax.scatter(i + rng.uniform(-0.22, 0.22, len(d)), d, s=6, color=style.ACCENT, alpha=0.3, lw=0)
        med = np.median(d)
        ax.plot([i - 0.28, i + 0.28], [med, med], color=style.INK, lw=1.6)
        share = np.mean(d <= RUSH_DIST)
        ax.text(i, 1.02, f"{share:.0%} rush", ha="center", fontsize=7.5, color=style.INK2,
                transform=ax.get_xaxis_transform())
        lines.append(["8x8", o, len(d), f"{med:.3f}", f"{share:.1%}"])
    ax.axhline(RUSH_DIST, color=style.SERIES[1], lw=1.2)
    ax.text(4.42, RUSH_DIST, "rush\nthreshold", fontsize=7, color=style.INK2, va="center")
    ax.set_xticks(range(len(BOTS5)), [BOT_SHORT[o] for o in BOTS5])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1)
    ax.set_ylabel("enemy distance to our base\n(normalized)")
    ax.set_title("basesWorkers8x8, at the 2nd plan (step 100)", fontsize=9, pad=14)

    share_lines = []
    maps = [m for m in ("8x8", "16x16") if any(r["map"] == m for r in calls_rows)]
    width = 0.36
    for k, m in enumerate(maps):
        ys = []
        for o in BOTS5:
            rs = [r for r in calls_rows if r["map"] == m and r["opponent"] == o]
            ys.append(np.mean([r["intent_spatial"].endswith("|rush") for r in rs]) if rs else 0)
            share_lines.append([m, o, len(rs), f"{ys[-1]:.1%}"])
        pos = np.arange(len(BOTS5)) + (k - 0.5) * width
        ax2.bar(pos, ys, width=width * 0.9, color=style.SERIES[k], label=MAP_TITLES[m])
    ax2.set_xticks(range(len(BOTS5)), [BOT_SHORT[o] for o in BOTS5])
    ax2.grid(axis="x", visible=False)
    ax2.set_ylim(0, 1)
    style.pct(ax2)
    ax2.legend(loc="upper left")
    ax2.set_title("share of all plan calls with intent \"rush\"", fontsize=9, pad=14)
    fig.suptitle("Spatial rush detection without the opponent's name (spatial SEER runs)", x=0.01,
                 ha="left", fontsize=10, fontweight="semibold")
    style.save(fig, out_dir, "04_rush_detection")
    tables.append(("Enemy distance at the second plan call on 8x8 (figure 04_rush_detection, left)",
                   style.md_table(["Map", "Opponent", "Calls", "Median distance", "Classified as rush (≤ 0.30)"],
                                  lines)))
    tables.append(("Share of all plan calls with rush intent (figure 04_rush_detection, right)",
                   style.md_table(["Map", "Opponent", "Calls", "Rush"], share_lines)))


def opening_recall(calls_rows, tables):
    """At the first plan every game looks the same (s1 = 1, s2 = 0, s3 = 1 for all candidates), so
    the top-1 recall is decided by the tie-break (recency, end step) or by u: count how many
    different top-1 sources the 20 games of a batch opened with."""
    lines = []
    for (m, method), rs in sorted(by([r for r in calls_rows if r["call"] == 0 and r["n_recalled"]],
                                     "map", "method").items(),
                                  key=lambda kv: (["8x8", "16x16", "melee6", "4x4"].index(kv[0][0]),
                                                  SEER_METHODS.index(kv[0][1]))):
        per = by(rs, "batch")
        distinct = [len({r["top1_full"] for r in per[b]}) for b in sorted(per)]
        lines.append([m, method, " ".join(str(d) for d in distinct)])
    tables.append(("Opening recall: distinct top-1 recalled experiences among a batch's games at the "
                   "first plan (per batch; 1 = every game opened with the same recalled plan)",
                   style.md_table(["Map", "Method", "B1 … B10"], lines)))


def utility_calibration(all_games, calls_rows, out_dir, tables):
    """u of the recalled experiences against the win rate the pool had actually seen."""
    llm = [g for g in main_llm_games(all_games) if g["batch"] is not None]
    keys = [(m, method) for m in ("8x8", "16x16", "melee6") for method in FEEDBACK
            if any(r["map"] == m and r["method"] == method for r in calls_rows)]
    fig, axes = plt.subplots(len(FEEDBACK), 3, figsize=(10, 5.2), sharex=True, sharey=True,
                             constrained_layout=True)
    lines = []
    for (m, method) in keys:
        ax = axes[FEEDBACK.index(method)][["8x8", "16x16", "melee6"].index(m)]
        rows = [r for r in calls_rows if r["map"] == m and r["method"] == method and r["recalled_u"]]
        xs, mean_u, _ = per_batch(rows, "top1_u")
        games = [g for g in llm if g["map"] == m and g["method"] == method]
        per = by(games, "batch")
        seen = []
        for b in xs:
            prev = [g["score"] for g in games if g["batch"] < b]
            seen.append(float(np.mean(prev)) if prev else np.nan)
        now = [mean_score(per[b]) for b in xs]
        ax.plot(xs, mean_u, color=style.ACCENT, lw=1.8, marker="o", ms=3.5, mec="white", mew=0.8)
        ax.plot(xs, seen, color=style.CONTEXT_DARK, lw=1.6)
        ax.plot(xs, now, "o", ms=3.5, color=style.CONTEXT, mec="white", mew=0.6)
        ax.set_title(f"{method} · {MAP_TITLES[m]}", fontsize=9)
        for b, u, s_, n in zip(xs, mean_u, seen, now):
            lines.append([m, method, b, f"{u:.3f}", "" if np.isnan(s_) else f"{s_:.3f}", f"{n:.3f}"])
    for ax in axes.ravel():
        ax.set_ylim(0, 1)
        style.pct(ax)
        ax.set_xticks([1, 5, 10])
    for ax in axes[-1]:
        ax.set_xlabel("batch")
    for ax, method in zip(axes[:, 0], FEEDBACK):
        ax.set_ylabel("rate")
    fig.legend(handles=[
        Line2D([], [], color=style.ACCENT, lw=2, marker="o", ms=4, label="u of the top-1 recalled plan (mean)"),
        Line2D([], [], color=style.CONTEXT_DARK, lw=2, label="win rate of all earlier batches"),
        Line2D([], [], color=style.CONTEXT, ls="", marker="o", ms=4, label="win rate of this batch"),
    ], loc="outside upper right", ncol=3)
    fig.suptitle("Is the feedback term calibrated?", x=0.01, ha="left", fontsize=10, fontweight="semibold")
    style.save(fig, out_dir, "05_utility_calibration")
    summary_lines = []
    for method in ["seer_fb", "seer_opp_fb", "seer_fb_w_tips", "seer_fb+think", "seer_eb", "seer_opp_eb"]:
        for m in ("8x8", "16x16", "melee6"):
            rows = [r for r in calls_rows if r["map"] == m and r["method"] == method and r["batch"] >= 2
                    and r["top1_u"] is not None]
            if not rows:
                continue
            u = np.mean([r["top1_u"] for r in rows])
            won = np.mean([r["score"] for r in rows])
            summary_lines.append([m, method, len(rows), f"{u:.3f}", f"{won:.3f}", f"{u - won:+.3f}"])
    tables.append(("Calibration of u, batches 2–10: mean u of the top-1 recall vs the score of the games "
                   "that used it (per plan call)", style.md_table(
                       ["Map", "Method", "Plan calls", "Mean u (top-1)", "Score of those games", "Gap"],
                       summary_lines)))
    tables.append(("u of the top-1 recall vs realized win rates (figure 05_utility_calibration)",
                   style.md_table(["Map", "Method", "Batch", "Mean u (top-1)", "Win rate, earlier batches",
                                   "Win rate, this batch"], lines)))


def transfer(calls_rows, out_dir, tables):
    """Which opponent's game the top-1 recalled plan came from, for opponent-agnostic pools."""
    keys = [k for k in (("8x8", "seer_fb"), ("melee6", "seer_fb"), ("16x16", "seer_fb"), ("16x16", "seer_v2"))
            if any(r["map"] == k[0] and r["method"] == k[1] for r in calls_rows)]
    sources = BOTS5 + ["seed"]
    fig, axes = plt.subplots(1, len(keys), figsize=(11, 2.9), constrained_layout=True)
    lines = []
    for ax, (m, method) in zip(np.atleast_1d(axes), keys):
        rows = [r for r in calls_rows if r["map"] == m and r["method"] == method and r["batch"] >= 2
                and r["top1_src"]]
        values = []
        for o in BOTS5:
            rs = [r for r in rows if r["opponent"] == o]
            c = Counter(r["top1_src"] for r in rs)
            values.append([c[s] / len(rs) if rs else np.nan for s in sources])
            same = [r for r in rs if r["top1_src"] == o]
            other = [r for r in rs if r["top1_src"] not in (o, "seed")]
            lines.append([m, method, o, len(rs), f"{c[o] / len(rs):.1%}" if rs else "",
                          f"{np.mean([r['score'] for r in same]):.2f} ({len(same)})" if same else "",
                          f"{np.mean([r['score'] for r in other]):.2f} ({len(other)})" if other else ""])
        style.heatmap(ax, values, [BOT_SHORT[o] for o in BOTS5], [BOT_SHORT.get(s, s) for s in sources],
                      fmt="{:.0%}")
        ax.set_title(f"{method} · {MAP_TITLES[m]}", fontsize=9)
        ax.set_xlabel("top-1 recalled plan came from a game vs", fontsize=8)
    np.atleast_1d(axes)[0].set_ylabel("current opponent")
    fig.suptitle("Cross-opponent recall (batches 2–10; share of plan calls per row)", x=0.01, ha="left",
                 fontsize=10, fontweight="semibold")
    style.save(fig, out_dir, "06_cross_opponent_recall")
    tables.append(("Cross-opponent recall (figure 06_cross_opponent_recall). Score columns: mean score of "
                   "the games' plan calls, by where the top-1 came from (calls)", style.md_table(
                       ["Map", "Method", "Opponent", "Calls", "Top-1 from same opponent",
                        "Score when same", "Score when another bot"], lines)))


def workerrush_sources(all_games, calls_rows, out_dir, tables):
    """seer_fb 8x8 vs workerRushAI: the score per batch and where its top-1 recalls came from."""
    rows = [r for r in calls_rows if r["map"] == "8x8" and r["method"] == "seer_fb"
            and r["opponent"] == "workerRushAI" and r["top1_src"]]
    if not rows:
        return
    games = [g for g in main_llm_games(all_games) if g["map"] == "8x8" and g["method"] == "seer_fb"
             and g["opponent"] == "workerRushAI"]
    per = by(games, "batch")
    xs = sorted(per)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 4.4), sharex=True, constrained_layout=True,
                                   gridspec_kw={"height_ratios": [1, 1.3]})
    ax1.plot(xs, [mean_score(per[b]) for b in xs], color=style.ACCENT, marker="o", ms=4.5, mec="white")
    ax1.set_ylim(-0.05, 1.05)
    style.pct(ax1)
    ax1.set_ylabel("score vs workR\n(4 games)")
    groups = ["workerRushAI", "lightRushAI", "naiveMCTSAI", "randomBiasedAI", "coacAI", "seed"]
    colors = [style.SERIES[0], style.SERIES[1], style.SERIES[2], style.SERIES[3], style.SERIES[4], style.CONTEXT]
    bottom = np.zeros(len(xs))
    lines = []
    for src, color in zip(groups, colors):
        share = []
        for b in xs:
            rs = [r for r in rows if r["batch"] == b]
            share.append(np.mean([r["top1_src"] == src for r in rs]) if rs else 0)
        ax2.bar(xs, share, bottom=bottom, color=color, width=0.7, edgecolor="white", linewidth=1,
                label=BOT_SHORT.get(src, src))
        bottom += np.array(share)
        lines.append([src] + [f"{s:.0%}" for s in share])
    ax2.set_ylim(0, 1)
    style.pct(ax2)
    ax2.set_ylabel("top-1 recall from a\ngame vs …")
    ax2.set_xticks(xs)
    ax2.set_xlabel("batch")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=7.5)
    fig.suptitle("seer_fb on basesWorkers8x8 against workerRushAI", x=0.01, ha="left", fontsize=10,
                 fontweight="semibold")
    style.save(fig, out_dir, "07_workerrush_recall_sources")
    tables.append(("seer_fb 8x8 vs workerRushAI: source of the top-1 recall per batch (figure "
                   "07_workerrush_recall_sources)", style.md_table(["Source"] + [f"B{b}" for b in xs], lines)))


def pool_growth(all_games, runs, out_dir, tables, maps):
    exps = sorted({g["experiment"] for g in main_llm_games(all_games)
                   if g["batch"] is not None and g["method"].startswith("seer")})
    info = {}
    lines = []
    for e in exps:
        recs = pool_records(runs, e)
        exp_recs = [r for r in recs if r.get("type") != "outcome"]
        outs = [r for r in recs if r.get("type") == "outcome"]
        g = next(g for g in all_games if g["experiment"] == e)
        unique_plans, unique_pairs, total = [], [], []
        for b in range(1, 11):
            sel = [r for r in exp_recs if (r.get("batch") or 0) <= b]
            total.append(len(sel))
            unique_plans.append(len({r["plan"] for r in sel}))
            unique_pairs.append(len({(r["situation"], r["plan"]) for r in sel}))
        info[(g["map"], g["method"])] = unique_plans
        wins = sum(1 for r in outs if r.get("won"))
        lines.append([g["map"], g["method"], total[-1], unique_pairs[-1], unique_plans[-1],
                      f"{len(outs)} ({wins} won)" if outs else "—"])
    fig, axes = plt.subplots(1, len(maps), figsize=(11, 3.0), constrained_layout=True)
    for ax, m in zip(axes, maps):
        rows = {method: v for (mp, method), v in info.items() if mp == m}
        ends = []
        for method in FAMILIES:
            if method in rows:
                ax.plot(range(1, 11), rows[method], color=style.FAMILY_COLORS[method], marker="o", ms=3.5,
                        mec="white", mew=0.8)
                ends.append(method)
        ax.set_title(MAP_TITLES[m], fontsize=9)
        ax.set_xticks([1, 5, 10])
        ax.set_xlabel("after batch")
        ax.set_ylim(0, None)
    axes[0].set_ylabel("distinct plans in the pool")
    legend_families(fig)
    fig.suptitle("Pool growth: distinct plans stored", x=0.01, ha="left", fontsize=10, fontweight="semibold")
    style.save(fig, out_dir, "08_pool_growth")
    tables.append(("Experience pools after batch 10 (figure 08_pool_growth)", style.md_table(
        ["Map", "Method", "Stored plans", "Distinct (situation, plan)", "Distinct plans", "Outcomes"],
        sorted(lines, key=lambda l: (["8x8", "16x16", "melee6", "4x4"].index(l[0]),
                                     SEER_METHODS.index(l[1]))))))


def build(all_games, out_dir, runs="runs", refresh=False):
    style.setup()
    tables = []
    calls = Calls(all_games, runs, refresh)
    rows = list(calls.rows())
    maps = maps_present(all_games)
    diversity(rows, out_dir, tables, maps)
    copying(rows, out_dir, tables, maps)
    workerrush_deaths(all_games, out_dir, tables)
    rush_detection([r for r in rows if r["method"] not in ("seer", "seer_w_tips", "seer_opp")],
                   out_dir, tables)
    utility_calibration(all_games, rows, out_dir, tables)
    opening_recall(rows, tables)
    transfer(rows, out_dir, tables)
    workerrush_sources(all_games, rows, out_dir, tables)
    pool_growth(all_games, runs, out_dir, tables, maps)
    return tables
