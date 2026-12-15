"""Report 04, generalization: the frozen seer_fb 8x8 pool against unseen opponents."""
import matplotlib.pyplot as plt
import numpy as np

from benchmark.analysis import style
from benchmark.analysis.common import BOTS5, main_llm_games
from benchmark.analysis.data import by, llm_games, summary

FROZEN = "frozen_seer_fb_8x8"
LLM_VS_LLM = "llm_vs_llm_8x8"
TRAIN = ("8x8", "seer_fb")


def fmt(s):
    return f"{s['score']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}] (n={s['n']})"


def frozen_vs_training(all_games, out_dir, tables):
    train = [g for g in main_llm_games(all_games) if (g["map"], g["method"]) == TRAIN]
    frozen = [g for g in llm_games(all_games) if g["experiment"] == FROZEN]
    if not frozen:
        return
    opponents = BOTS5 + sorted({g["opponent"] for g in frozen} - set(BOTS5))
    series = [
        ("training, all batches", style.BLUE_LIGHT, [g for g in train]),
        ("training, batches 8–10", style.ACCENT, [g for g in train if g["batch"] >= 8]),
        ("frozen final pool", style.BLUE_DARK, frozen),
    ]
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    lines = []
    for k, (label, color, gs) in enumerate(series):
        grid = by(gs, "opponent")
        dx = (k - 1) * 0.22
        for i, o in enumerate(opponents):
            sel = grid.get(o)
            if not sel:
                continue
            s = summary(sel)
            ax.plot([i + dx] * 2, [s["lo"], s["hi"]], color=color, lw=1.4)
            ax.plot(i + dx, s["score"], "o", ms=6, color=color, mec="white", mew=1.2,
                    label=label if i == 0 else None)
            lines.append([o, label, fmt(s)])
    ax.axvline(len(BOTS5) - 0.5, color=style.AXIS, lw=1)
    ax.text(len(BOTS5) - 0.4, 0.97, "unseen in training", fontsize=8, color=style.INK2, va="top")
    ax.set_xticks(range(len(opponents)), opponents)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 1.02)
    style.pct(ax)
    ax.set_ylabel("seer_fb score")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    ax.set_title("seer_fb on basesWorkers8x8: learning run vs its frozen final pool", pad=24)
    fig.tight_layout()
    style.save(fig, out_dir, "01_frozen_vs_training")
    tables.append(("Frozen pool vs training (figure 01_frozen_vs_training; score [95% Wilson] (n))",
                   style.md_table(["Opponent", "Games", "Score"], lines)))


def llm_opponents(all_games, out_dir, tables):
    """seer_fb (frozen) against three prompt baselines, next to how those baselines do against bots."""
    duels = [g for g in llm_games(all_games) if g["experiment"] == LLM_VS_LLM and "seer_fb" in g["method"]]
    if not duels:
        return
    rivals = sorted({g["opponent"] for g in duels}, key=lambda r: ["zero_shot", "few_shot", "few_shot_w_tips"].index(r)
                    if r in ("zero_shot", "few_shot", "few_shot_w_tips") else 9)
    vs_bots = by([g for g in main_llm_games(all_games) if g["map"] == "8x8"], "method")
    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    lines = []
    for i, r in enumerate(rivals):
        y = len(rivals) - 1 - i
        s = summary([g for g in duels if g["opponent"] == r])
        ax.plot([s["lo"], s["hi"]], [y + 0.12] * 2, color=style.BLUE_DARK, lw=1.4)
        ax.plot(s["score"], y + 0.12, "o", ms=6.5, color=style.BLUE_DARK, mec="white", mew=1.2,
                label="frozen seer_fb vs this rival" if i == 0 else None)
        b = summary(vs_bots[r])
        ax.plot([b["lo"], b["hi"]], [y - 0.12] * 2, color=style.CONTEXT_DARK, lw=1.4)
        ax.plot(b["score"], y - 0.12, "s", ms=5.5, color=style.CONTEXT_DARK, mec="white", mew=1.2,
                label="the rival vs the 5 rule bots" if i == 0 else None)
        steps = np.median([g["end_step"] for g in duels if g["opponent"] == r])
        lines.append([r, fmt(s), f"{steps:.0f}", fmt(b)])
    allduel = summary(duels)
    lines.append(["all three", fmt(allduel), f"{np.median([g['end_step'] for g in duels]):.0f}", ""])
    ax.set_yticks(range(len(rivals)), rivals[::-1])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1.02)
    style.pct(ax, "x")
    ax.set_xlabel("Score")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    ax.set_title(f"LLM vs LLM on basesWorkers8x8 (seer_fb blue, rivals red): overall "
                 f"{allduel['score']:.2f}", pad=24)
    fig.tight_layout()
    style.save(fig, out_dir, "02_llm_vs_llm")
    tables.append(("LLM vs LLM (figure 02_llm_vs_llm)", style.md_table(
        ["Rival (red)", "Frozen seer_fb score", "Median end step", "Rival's own score vs bots (8x8)"], lines)))


def mayari_context(all_games, tables):
    """How the rule bots themselves fare against mayari, for scale."""
    bots = [g for g in all_games if g["experiment"] == "bot_baselines" and g["map"] == "8x8"
            and g["opponent"] == "mayari"]
    lines = []
    for bot, gs in sorted(by(bots, "method").items(), key=lambda kv: -summary(kv[1])["score"]):
        lines.append([bot, fmt(summary(gs))])
    frozen = [g for g in llm_games(all_games) if g["experiment"] == FROZEN and g["opponent"] == "mayari"]
    if frozen:
        lines.append(["frozen seer_fb (blue side)", fmt(summary(frozen))])
    tables.append(("Score against mayari on 8x8 (rule bots: both sides, bot_baselines)",
                   style.md_table(["Player", "Score vs mayari"], lines)))


def build(all_games, out_dir):
    style.setup()
    tables = []
    frozen_vs_training(all_games, out_dir, tables)
    llm_opponents(all_games, out_dir, tables)
    mayari_context(all_games, tables)
    return tables
