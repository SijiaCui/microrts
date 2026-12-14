"""Plot self-improvement: the score of each LLM player per sweep batch.

python -m benchmark.plot_batches runs/<exp> [runs/<exp2> ...] [--baselines runs/<exp3> ...] [--players P ...] [--out FILE]

Each LLM player of the runs folders that played in sweep batches gets its score per batch (win 1,
draw 0.5, loss 0, from its own side) and a centered 3-point moving average. The LLM players
of the baseline folders become flat lines at their mean score against the same opponents on
the same maps. --players keeps only these baseline players. Needs matplotlib
(uv sync --extra plot). The numbers are also printed.
"""
import argparse
import os
from collections import defaultdict

from benchmark.evaluate import mean, outcomes
from benchmark.extract_results import extract_results


def collect(runs_dirs):
    rows = []
    for runs_dir in runs_dirs:
        rows += extract_results(runs_dir, write=False)[0]
    return [game for game in outcomes(rows) if "@" in game["player"]]  # LLM players only


def curves(games):
    """{label: {batch: [games]}} of the games played in batches.

    Prefix with the experiment name if the same player appears in multiple experiments.
    """
    batched = [game for game in games if game["batch"] is not None]
    exps_by_player = defaultdict(set)
    for game in batched:
        exps_by_player[game["player"]].add(game.get("experiment"))
    by_batch = defaultdict(lambda: defaultdict(list))
    for game in batched:
        player = game["player"]
        label = f"{game['experiment']}: {player}" if len(exps_by_player[player]) > 1 else player
        by_batch[label][game["batch"]].append(game)
    return by_batch


def smooth(xs, ys):
    """Centered 3-point moving average, for inner points with contiguous batches: [(x, value)]."""
    return [
        (xs[i], sum(ys[i - 1:i + 2]) / 3)
        for i in range(1, len(xs) - 1)
        if xs[i - 1] + 1 == xs[i] == xs[i + 1] - 1
    ]


def main():
    parser = argparse.ArgumentParser(description="Plot the score per sweep batch.")
    parser.add_argument("runs_dirs", nargs="+", help="runs/<exp> folders of sweeps with batches")
    parser.add_argument("--baselines", nargs="*", default=[], help="runs/<exp> folders whose LLM players are flat lines")
    parser.add_argument("--players", nargs="*", help="only these baseline players, e.g. Qwen/Qwen3-8B@few_shot")
    parser.add_argument("--title", default=None)
    parser.add_argument("--out", help="default: <first runs_dir>/self_improvement.png")
    opts = parser.parse_args()
    for runs_dir in opts.runs_dirs + opts.baselines:
        if not os.path.isdir(runs_dir):
            parser.error(f"no such folder: {runs_dir}")

    by_batch = curves(collect(opts.runs_dirs))
    if not by_batch:
        parser.error(f"no LLM games with a sweep batch in {', '.join(opts.runs_dirs)}")
    opponents = {g["opponent"] for batches in by_batch.values() for gs in batches.values() for g in gs}
    maps = {g["map"] for batches in by_batch.values() for gs in batches.values() for g in gs}
    batch_ids = sorted({b for batches in by_batch.values() for b in batches})

    baselines = defaultdict(list)
    keep = {p.replace("/", "-") for p in opts.players} if opts.players else None
    for game in collect(opts.baselines):
        if game["opponent"] in opponents and game["map"] in maps and (keep is None or game["player"] in keep):
            baselines[game["player"]].append(game)

    print(f"Opponents: {', '.join(sorted(opponents))}; maps: {', '.join(sorted(maps))}")
    for player, batches in sorted(by_batch.items()):
        cells = [f"{mean(batches[b]):.2f} ({len(batches[b])})" if b in batches else "-" for b in batch_ids]
        print(f"{player} by batch: " + "  ".join(cells))
        all_games = [g for gs in batches.values() for g in gs]
        print(f"{player} overall: {mean(all_games):.3f} ({len(all_games)} games)")
    for player, games in sorted(baselines.items(), key=lambda item: -mean(item[1])):
        print(f"baseline {player}: {mean(games):.3f} ({len(games)} games)")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 4.8))
    colors = ["#d9654b", "#1565c0", "#2a9d8f", "#e9a23b", "#8e44ad", "#16a085", "#c0392b", "#2c3e50"]
    for i, (player, batches) in enumerate(sorted(by_batch.items())):
        color = colors[i % len(colors)]
        xs = [b for b in batch_ids if b in batches]
        ys = [100 * mean(batches[b]) for b in xs]
        ax.plot(xs, ys, "-o", color=color, linewidth=2, label=player)
        points = smooth(xs, ys)
        if points:
            ax.plot([x for x, _ in points], [v for _, v in points], "--s", color="#3a7dbf"
                    if len(by_batch) == 1 else color, alpha=1 if len(by_batch) == 1 else 0.6,
                    linewidth=2, label=f"{player} (smoothed)")
    markers = ["v", "s", "x", "o", "D", "^", "P", "*"]
    flat = ["#4caf50", "#f5a623", "#9b59b6", "#78909c", "#8d6e63", "#e57373", "#607d8b", "#c0ca33"]
    ranked = sorted(baselines.items(), key=lambda item: -mean(item[1]))
    for i, (player, games) in enumerate(ranked):
        y = 100 * mean(games)
        ax.plot(batch_ids, [y] * len(batch_ids), marker=markers[i % len(markers)],
                color=flat[i % len(flat)], linewidth=1.5, label=player)
    ax.set_xlabel("Batch")
    ax.set_ylabel("Score (%; win 1, draw ½)")
    ax.set_xticks(batch_ids)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    ax.set_title(opts.title or ", ".join(os.path.basename(os.path.normpath(d)) for d in opts.runs_dirs) + ": vs "
                 + ", ".join(sorted(opponents)) + f" on {', '.join(sorted(maps))}", fontsize=10)
    fig.tight_layout()
    out = opts.out or os.path.join(opts.runs_dirs[0], "self_improvement.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
