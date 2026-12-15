"""Report 01, overview: every method on every map, against the zero-experience reference and
the rule-bot ladder."""
import matplotlib.pyplot as plt

from benchmark.analysis import style
from benchmark.analysis.common import (
    BOTS5, SEER_METHODS, entries, main_llm_games, maps_present, reference_kind, zero_experience,
)
from benchmark.analysis.data import BOT_SHORT, bootstrap_diff, by, summary

MAP_TITLES = {
    "8x8": "basesWorkers8x8",
    "16x16": "basesWorkers16x16",
    "melee6": "melee8x8Mixed6",
    "4x4": "basesWorkers4x4",
}


def fmt_ci(s):
    return f"{s['lo']:.2f}–{s['hi']:.2f}"


def forest(all_games, out_dir, tables):
    maps = maps_present(all_games)
    per_map = {m: entries(all_games, m) for m in maps}
    heights = [len(per_map[m]) + 1.2 for m in maps]
    fig, axes = plt.subplots(len(maps), 1, figsize=(7.2, 0.26 * sum(heights) + 0.6),
                             gridspec_kw={"height_ratios": heights}, sharex=True)
    lines = []
    for ax, m in zip(axes, maps):
        rows = per_map[m]
        base, ref = zero_experience(all_games, m)
        rs = summary(ref)
        ax.axvspan(rs["lo"], rs["hi"], color=style.BAND, zorder=0, lw=0)
        ax.axvline(rs["score"], color=style.BLUE_LIGHT, lw=1, zorder=1)
        best = max(range(len(rows)), key=lambda i: summary(rows[i][2])["score"])
        for i, (method, kind, gs) in enumerate(rows):
            s = summary(gs)
            y = len(rows) - 1 - i
            color = style.CONTEXT_DARK if kind == "prompt" else style.ACCENT
            if i == best:
                color = style.BLUE_DARK
            ax.plot([s["lo"], s["hi"]], [y, y], color=color, lw=1.4, solid_capstyle="round")
            ax.plot(s["score"], y, "o", ms=5.5, color=color, mec="white", mew=1.2, zorder=3)
            ax.text(1.02, y, f"{s['score']:.2f}  (n={s['n']})", va="center", fontsize=7.5,
                    color=style.INK if i == best else style.INK2, transform=ax.get_yaxis_transform())
            lines.append([m, method, kind, s["n"], f"{s['w']}-{s['d']}-{s['l']}", f"{s['score']:.3f}", fmt_ci(s)])
        ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_title(f"{MAP_TITLES[m]}  ·  band: zero-experience reference "
                     f"{rs['score']:.2f} (n={rs['n']})", fontsize=8.5, color=style.INK2,
                     fontweight="normal")
        ax.grid(axis="y", visible=False)
        for label in ax.get_yticklabels():
            if label.get_text() in SEER_METHODS:
                label.set_color(style.INK)
            else:
                label.set_color(style.INK2)
    axes[-1].set_xlim(0, 1)
    style.pct(axes[-1], "x")
    axes[-1].set_xlabel("Score vs the 5 rule bots (win 1, draw ½), 95% Wilson interval")
    fig.suptitle("Every method on every map", x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    style.save(fig, out_dir, "01_forest_all_methods")
    tables.append(("Score of every method (figure 01_forest_all_methods)",
                   style.md_table(["Map", "Method", "Kind", "N", "W-D-L", "Score", "95% CI"], lines)))


def delta_heatmap(all_games, out_dir, tables):
    """Experienced batches (2–10) of each SEER method minus the zero-experience reference."""
    maps = maps_present(all_games)
    methods = [m for m in SEER_METHODS
               if any(m == e[0] for mp in maps for e in entries(all_games, mp))]
    values, labels, lines = [], [], []
    for method in methods:
        row, lab = [], []
        for m in maps:
            gs = [g for g in main_llm_games(all_games)
                  if g["map"] == m and g["method"] == method and g["batch"] and g["batch"] >= 2]
            if not gs:
                row.append(float("nan"))
                lab.append(None)
                continue
            base, ref = zero_experience(all_games, m, reference_kind(method))
            d, lo, hi = bootstrap_diff([g["score"] for g in ref], [g["score"] for g in gs])
            row.append(d)
            sig = lo > 0 or hi < 0
            lab.append(f"{lo:+.2f}…{hi:+.2f}" + (" *" if sig else ""))
            lines.append([method, m, len(gs), f"{summary(gs)['score']:.3f}",
                          f"{base} + B1 (n={len(ref)})", f"{summary(ref)['score']:.3f}",
                          f"{d:+.3f}", f"{lo:+.3f} … {hi:+.3f}", "yes" if sig else "no"])
        values.append(row)
        labels.append(lab)
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(methods) + 1.3))
    style.heatmap(ax, values, methods, [MAP_TITLES[m] for m in maps], cmap=style.DIV,
                  vmin=-0.4, vmax=0.4, fmt="{:+.2f}", counts=labels)
    ax.set_title("Gain from experience: batches 2–10 minus the zero-experience reference\n"
                 "(cell: Δ score, 95% bootstrap interval; * = excludes 0)",
                 fontsize=9.5)
    ax.xaxis.tick_top()
    fig.tight_layout()
    style.save(fig, out_dir, "02_gain_from_experience")
    tables.append(("Gain from experience (figure 02_gain_from_experience)", style.md_table(
        ["Method", "Map", "N (B2–10)", "Score B2–10", "Reference", "Ref score", "Δ", "95% CI", "Excludes 0"],
        lines)))


def bot_ladder(all_games, out_dir, tables):
    """Rule bots against the same five bots (both sides) next to the LLM methods (blue side)."""
    bots = [g for g in all_games if g["experiment"] == "bot_baselines" and g["opponent"] in BOTS5]
    maps = [m for m in ("8x8", "16x16") if any(g["map"] == m for g in bots)]
    show = ["zero_shot", "few_shot", "few_shot_w_tips", "few_shot_w_tips+think", "zero_shot_w_tips",
            "seer", "seer_v2", "seer_fb", "seer_eb", "seer_opp_fb", "seer_opp_eb"]
    fig, axes = plt.subplots(1, len(maps), figsize=(9.6, 4.6), sharex=True)
    lines = []
    for ax, m in zip(axes, maps):
        items = []
        for bot, gs in by([g for g in bots if g["map"] == m], "method").items():
            items.append((bot, "bot", summary(gs)))
        for method, kind, gs in entries(all_games, m):
            if method in show:
                items.append((method, "llm", summary(gs)))
        items.sort(key=lambda it: it[2]["score"])
        for y, (name, kind, s) in enumerate(items):
            color = style.ACCENT if kind == "llm" else style.CONTEXT_DARK
            ax.plot([s["lo"], s["hi"]], [y, y], color=color, lw=1.4)
            ax.plot(s["score"], y, "o" if kind == "llm" else "s", ms=5.5, color=color, mec="white", mew=1.2)
            lines.append([m, name, "LLM (blue side)" if kind == "llm" else "rule bot (both sides)",
                          s["n"], f"{s['score']:.3f}", fmt_ci(s)])
        ax.set_yticks(range(len(items)), [it[0] for it in items])
        for label, it in zip(ax.get_yticklabels(), items):
            label.set_color(style.INK if it[1] == "llm" else style.INK2)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 1)
        style.pct(ax, "x")
        ax.set_title(MAP_TITLES[m])
        ax.set_xlabel("Score vs " + ", ".join(BOT_SHORT[b] for b in BOTS5))
    fig.suptitle("Where the LLM methods sit on the rule-bot ladder  (squares: rule bots, both sides; "
                 "dots: LLM methods, blue side)",
                 x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    style.save(fig, out_dir, "03_bot_ladder")
    tables.append(("Rule-bot ladder and LLM methods (figure 03_bot_ladder)", style.md_table(
        ["Map", "Player", "Kind", "N", "Score", "95% CI"], lines)))


def prompt_factors(all_games, out_dir, tables):
    """The 2×2×2 prompt grid on 8x8 (examples × tips × thinking) and the 16x16 prompt grid."""
    llm = main_llm_games(all_games)
    cols = ["zero_shot", "zero_shot_w_tips", "few_shot", "few_shot_w_tips"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
    lines = []
    for ax, m in zip(axes, ("8x8", "16x16")):
        for k, (suffix, color, label, dx) in enumerate(
            (("", style.CONTEXT_DARK, "thinking off", -0.09), ("+think", style.ACCENT, "thinking on", 0.09))
        ):
            xs, ys = [], []
            for i, c in enumerate(cols):
                gs = [g for g in llm if g["map"] == m and g["method"] == c + suffix]
                if not gs:
                    continue
                s = summary(gs)
                ax.plot([i + dx, i + dx], [s["lo"], s["hi"]], color=color, lw=1.4)
                ax.plot(i + dx, s["score"], "o", ms=6, color=color, mec="white", mew=1.2,
                        label=label if not xs else None)
                xs.append(i + dx)
                ys.append(s["score"])
                lines.append([m, c + suffix, s["n"], f"{s['score']:.3f}", fmt_ci(s)])
        ax.set_xticks(range(len(cols)), [c.replace("_w_tips", "\n+tips") for c in cols])
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 1)
        style.pct(ax)
        ax.set_title(MAP_TITLES[m] + ("" if m == "8x8" else "  (thinking not run)"))
        if m == "8x8":
            ax.legend(loc="upper left")
            ax.set_ylabel("Score vs the 5 rule bots")
    fig.tight_layout()
    style.save(fig, out_dir, "04_prompt_factors")

    effects = []
    for name, pairs in (
        ("tips (w_tips − without), 8x8, all four prompt pairs",
         [(a, a.replace("shot", "shot_w_tips", 1)) for a in ("zero_shot", "few_shot", "zero_shot+think", "few_shot+think")]),
        ("examples (few_shot − zero_shot), 8x8, all four pairs",
         [(a, a.replace("zero", "few", 1)) for a in ("zero_shot", "zero_shot_w_tips", "zero_shot+think", "zero_shot_w_tips+think")]),
        ("thinking (+think − off), 8x8, all four pairs",
         [(a, a + "+think") for a in cols]),
    ):
        a = [g["score"] for x, _ in pairs for g in llm if g["map"] == "8x8" and g["method"] == x]
        b = [g["score"] for _, y in pairs for g in llm if g["map"] == "8x8" and g["method"] == y]
        d, lo, hi = bootstrap_diff(a, b)
        effects.append([name, len(a), len(b), f"{d:+.3f}", f"{lo:+.3f} … {hi:+.3f}"])
    tables.append(("Prompt baselines (figure 04_prompt_factors)", style.md_table(
        ["Map", "Method", "N", "Score", "95% CI"], lines)))
    tables.append(("Pooled prompt-factor effects on 8x8 (bootstrap)", style.md_table(
        ["Factor", "N without", "N with", "Δ score", "95% CI"], effects)))


def reference_table(all_games, tables):
    lines = []
    for m in maps_present(all_games):
        for kind in ("plain", "tips", "think"):
            base, ref = zero_experience(all_games, m, kind)
            if not ref:
                continue
            s = summary(ref)
            parts = by(ref, "experiment")
            lines.append([m, kind, f"{base} + B1 of " + ", ".join(
                f"{e} ({len(v)})" for e, v in sorted(parts.items())), s["n"], f"{s['score']:.3f}", fmt_ci(s)])
    tables.append(("Zero-experience references", style.md_table(
        ["Map", "Prompt", "Games", "N", "Score", "95% CI"], lines)))


def build(all_games, out_dir):
    style.setup()
    tables = []
    forest(all_games, out_dir, tables)
    delta_heatmap(all_games, out_dir, tables)
    bot_ladder(all_games, out_dir, tables)
    prompt_factors(all_games, out_dir, tables)
    reference_table(all_games, tables)
    return tables
