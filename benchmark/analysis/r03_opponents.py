"""Report 03, opponents and play: who beats whom, and what the games look like."""
import matplotlib.pyplot as plt
import numpy as np

from benchmark.analysis import style
from benchmark.analysis.common import BOTS5, entries, main_llm_games, maps_present
from benchmark.analysis.data import BOT_SHORT, by, mean_score, summary
from benchmark.analysis.r01_overview import MAP_TITLES


def method_by_opponent(all_games, out_dir, tables):
    maps = maps_present(all_games)
    per_map = {m: entries(all_games, m) for m in maps}
    heights = [len(per_map[m]) + 1.5 for m in maps]
    fig, axes = plt.subplots(len(maps), 1, figsize=(6.8, 0.3 * sum(heights) + 0.4),
                             gridspec_kw={"height_ratios": heights})
    lines = []
    for ax, m in zip(axes, maps):
        rows = per_map[m]
        values = []
        for method, kind, gs in rows:
            grid = by(gs, "opponent")
            values.append([mean_score(grid[o]) if grid.get(o) else np.nan for o in BOTS5] +
                          [mean_score(gs)])
            lines.append([m, method] + [f"{mean_score(grid[o]):.2f} ({len(grid[o])})" if grid.get(o) else ""
                                        for o in BOTS5] + [f"{mean_score(gs):.3f}"])
        style.heatmap(ax, values, [r[0] for r in rows], [BOT_SHORT[o] for o in BOTS5] + ["all"],
                      fmt="{:.2f}")
        ax.xaxis.tick_top()
        ax.set_title(MAP_TITLES[m], fontsize=9.5, pad=18)
        ax.axvline(len(BOTS5) - 0.5, color="white", lw=4)
        for label, (method, kind, _) in zip(ax.get_yticklabels(), rows):
            label.set_color(style.INK if kind == "seer" else style.INK2)
    fig.suptitle("Score against each rule bot", x=0.01, ha="left", fontsize=11, fontweight="semibold")
    fig.tight_layout()
    style.save(fig, out_dir, "01_method_by_opponent")
    tables.append(("Score against each bot (figure 01_method_by_opponent; games in parentheses)",
                   style.md_table(["Map", "Method"] + BOTS5 + ["All"], lines)))


def game_length(all_games, out_dir, tables):
    """When games end, by opponent and outcome, over all LLM games of a map."""
    llm = main_llm_games(all_games)
    maps = maps_present(all_games)
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(maps), 1, figsize=(9, 2.3 * len(maps) + 0.4))
    lines = []
    for ax, m in zip(axes, maps):
        for i, o in enumerate(BOTS5):
            gs = [g for g in llm if g["map"] == m and g["opponent"] == o]
            for outcome, color, dx, label in ((1, style.ACCENT, -0.17, "LLM won"),
                                              (0, style.CONTEXT_DARK, 0.17, "LLM lost")):
                steps = np.array([g["end_step"] for g in gs if g["score"] == outcome])
                if len(steps):
                    ax.scatter(i + dx + rng.uniform(-0.12, 0.12, len(steps)), steps, s=5,
                               color=color, alpha=0.35, lw=0)
                    q1, med, q3 = np.percentile(steps, [25, 50, 75])
                    ax.plot([i + dx - 0.15, i + dx + 0.15], [med, med], color=style.INK, lw=1.6)
                    lines.append([m, o, "win" if outcome else "loss", len(steps), f"{med:.0f}",
                                  f"{q1:.0f}–{q3:.0f}"])
            draws = [g for g in gs if g["score"] == 0.5]
            if draws:
                ax.text(i, 0.97, f"{len(draws)} draws", transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=7.5, color=style.INK2)
                lines.append([m, o, "draw", len(draws), f"{np.median([g['end_step'] for g in draws]):.0f}", ""])
        ax.set_xticks(range(len(BOTS5)), BOTS5)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, None)
        ax.set_ylabel("end step")
        ax.set_title(MAP_TITLES[m] + "  (all LLM games; black bar: median)", fontsize=9)
        if m == maps[0]:
            from matplotlib.lines import Line2D
            ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=5, color=c, label=l)
                               for c, l in ((style.ACCENT, "LLM won"), (style.CONTEXT_DARK, "LLM lost"))],
                      loc="upper left", bbox_to_anchor=(0, 1.0), ncol=2)
    fig.tight_layout()
    style.save(fig, out_dir, "02_game_length")
    tables.append(("When games end (figure 02_game_length)", style.md_table(
        ["Map", "Opponent", "Outcome", "Games", "Median end step", "IQR"], lines)))


def play_stats(all_games, out_dir, tables):
    """Per method: game length, own production and harvest, kills and losses (means with 95% CI)."""
    maps = [m for m in ("8x8", "16x16", "melee6") if m in maps_present(all_games)]
    stats = [("end_step", "end step"), ("unit_production", "units produced"),
             ("resources_harvested", "resources harvested"), ("unit_kills", "enemy units killed"),
             ("unit_losses", "own units lost")]
    lines = []
    for m in maps:
        rows = entries(all_games, m)
        fig, axes = plt.subplots(1, len(stats), figsize=(11, 0.3 * len(rows) + 1.3), sharey=True)
        for ax, (key, title) in zip(axes, stats):
            for i, (method, kind, gs) in enumerate(rows):
                y = len(rows) - 1 - i
                v = np.array([g[key] for g in gs], float)
                mu, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
                color = style.ACCENT if kind == "seer" else style.CONTEXT_DARK
                ax.plot([mu - 1.96 * se, mu + 1.96 * se], [y, y], color=color, lw=1.3)
                ax.plot(mu, y, "o", ms=4.5, color=color, mec="white", mew=1)
            ax.set_title(title, fontsize=8.5, fontweight="normal", color=style.INK2)
            ax.grid(axis="y", visible=False)
            if key == "resources_harvested" and m == "melee6":
                ax.text(0.5, 0.5, "no minerals", transform=ax.transAxes, ha="center", color=style.INK2)
        axes[0].set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
        for label, (method, kind, _) in zip(axes[0].get_yticklabels(), rows[::-1]):
            label.set_color(style.INK if kind == "seer" else style.INK2)
        fig.suptitle(f"{MAP_TITLES[m]}: what the games look like (mean per game, 95% CI)", x=0.01,
                     ha="left", fontsize=10, fontweight="semibold")
        fig.tight_layout()
        style.save(fig, out_dir, f"03_play_stats_{m}")
        for method, kind, gs in rows:
            lines.append([m, method, len(gs)] + [f"{np.mean([g[k] for g in gs]):.1f}" for k, _ in stats])
    tables.append(("Game statistics per method (figures 03_play_stats_*)", style.md_table(
        ["Map", "Method", "N", "End step", "Produced", "Harvested", "Kills", "Losses"], lines)))


def melee_exchange(all_games, out_dir, tables):
    """melee6 is pure combat: kills against losses per method and opponent."""
    rows = entries(all_games, "melee6")
    if not rows:
        return
    fig, axes = plt.subplots(1, len(BOTS5), figsize=(11, 0.45 * len(rows) + 1.4), sharey=True, sharex=True,
                             constrained_layout=True)
    lines = []
    for ax, o in zip(axes, BOTS5):
        for i, (method, kind, gs) in enumerate(rows):
            sel = [g for g in gs if g["opponent"] == o]
            y = len(rows) - 1 - i
            k = np.mean([g["unit_kills"] for g in sel])
            loss = np.mean([g["unit_losses"] for g in sel])
            ax.plot([loss, k], [y, y], color=style.AXIS, lw=1.6, zorder=1)
            ax.plot(loss, y, "o", ms=6, color=style.CONTEXT_DARK, mec="white", mew=1.2, zorder=2,
                    label="own units lost" if i == 0 else None)
            ax.plot(k, y, "o", ms=6, color=style.ACCENT, mec="white", mew=1.2, zorder=3,
                    label="enemy units killed" if i == 0 else None)
            lines.append([o, method, len(sel), f"{k:.2f}", f"{loss:.2f}", f"{mean_score(sel):.2f}"])
        ax.set_title(BOT_SHORT[o], fontsize=9)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 6.5)
    axes[0].set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncol=2)
    fig.suptitle("melee8x8Mixed6 (6 units a side): kills vs losses per game", x=0.01, ha="left",
                 fontsize=10, fontweight="semibold")
    style.save(fig, out_dir, "04_melee_exchange")
    tables.append(("melee6 kills and losses per opponent (figure 04_melee_exchange)", style.md_table(
        ["Opponent", "Method", "N", "Kills", "Losses", "Score"], lines)))


def hardest(all_games, tables):
    """The best any LLM method did against each bot on each map."""
    lines = []
    for m in maps_present(all_games):
        for o in BOTS5:
            best = None
            for method, kind, gs in entries(all_games, m):
                sel = [g for g in gs if g["opponent"] == o]
                if sel and (best is None or mean_score(sel) > best[1]):
                    best = (method, mean_score(sel), len(sel), sum(g["score"] == 1 for g in sel))
            allg = [g for g in main_llm_games(all_games) if g["map"] == m and g["opponent"] == o]
            s = summary(allg)
            lines.append([m, o, f"{s['score']:.3f} ({s['n']})", best[0], f"{best[1]:.3f}", f"{best[3]}/{best[2]}"])
    tables.append(("Each bot: all LLM games pooled, and the best method", style.md_table(
        ["Map", "Opponent", "All LLM games", "Best method", "Its score", "Its wins"], lines)))


def build(all_games, out_dir):
    style.setup()
    tables = []
    method_by_opponent(all_games, out_dir, tables)
    game_length(all_games, out_dir, tables)
    play_stats(all_games, out_dir, tables)
    melee_exchange(all_games, out_dir, tables)
    hardest(all_games, tables)
    return tables
