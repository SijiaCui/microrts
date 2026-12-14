"""Evaluate the games of one or more experiments: who beats whom, on which map, how surely.

python -m benchmark.evaluate runs/<exp> [runs/<exp2> ...] [--out FILE]

Each player is scored from its own side: a win counts 1, a draw 0.5 and a loss 0, and its
score is the mean over its games, with a 95% Wilson interval. Mirror games (a player
against itself) are left out of the player tables. Several folders are merged into one
report. See docs/evaluation.md.
"""
import argparse
import math
import os
from collections import Counter, defaultdict

from benchmark.extract_results import extract_results
from benchmark.metric import METRICS


def outcomes(rows):
    """Each non-mirror game from both players' sides: player, opponent, map, score, stats."""
    for row in rows:
        if row["blue"] == row["red"]:
            continue
        blue_score = (row["point"] + 1) / 2  # 1 win, 0.5 draw, 0 loss
        for side, enemy, score in (("blue", "red", blue_score), ("red", "blue", 1 - blue_score)):
            yield {
                "experiment": row.get("experiment"),
                "player": row[side],
                "opponent": row[enemy],
                "map": row["map"],
                "batch": row.get("batch"),
                "score": score,
                "end_step": row["end_step"],
                **{name: row[f"{side}_{name}"] for name in METRICS},
            }


def n_games(n):
    return f"{n} game" + ("" if n == 1 else "s")


def mean(games, key="score"):
    return sum(game[key] for game in games) / len(games)


def wilson(score, n, z=1.96):
    """95% Wilson interval of a score (a win rate, draws counting half) over n games."""
    center = (score + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(score * (1 - score) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - half), min(1.0, center + half)


def table(header, lines):
    out = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    out += ["| " + " | ".join(str(cell) for cell in line) + " |" for line in lines]
    return "\n".join(out)


def summarize(rows, no_result):
    """The Markdown report of the results.csv rows (extract_results) and the unfinished runs."""
    experiments = sorted({row["experiment"] for row in rows})
    maps = sorted({row["map"] for row in rows})
    sides = Counter(row["winner"] for row in rows)
    report = [f"# Evaluation: {', '.join(experiments) or 'no games'}", ""]
    report.append(
        f"{n_games(len(rows))} on {', '.join(maps) or 'no map'}: blue won {sides['blue']}, "
        f"red won {sides['red']}, {sides['draw']} draws."
    )
    failed = [row for row in rows if row["llm_errors"]]
    if failed:
        per_match = Counter(row["match"] for row in failed)
        report.append(
            f"\n**{n_games(len(failed))} with LLM API errors** "
            f"({sum(row['llm_errors'] for row in failed)} plans without tasks; `llm_errors` in "
            "results.csv): " + ", ".join(f"{m} ({n_games(n)})" for m, n in sorted(per_match.items()))
        )
    if no_result:
        report.append(f"\n**{n_games(len(no_result))} without a result** (crashed or still running), not counted:")
        report += [f"- {run_dir}" for run_dir in no_result]

    games = defaultdict(list)
    for game in outcomes(rows):
        games[game["player"]].append(game)
    if not games:
        return "\n".join(report) + "\n"
    players = sorted(games, key=lambda p: (-mean(games[p]), -len(games[p]), p))

    def cell(selected):
        return f"{mean(selected):.2f} ({len(selected)})" if selected else ""

    report += ["", "## Leaderboard", "",
               "Score: win 1, draw 0.5, loss 0, averaged over the player's games against all "
               "opponents, on both sides and all maps. Mirror games are left out.", ""]
    lines = []
    for p in players:
        scores = Counter(game["score"] for game in games[p])
        low, high = wilson(mean(games[p]), len(games[p]))
        lines.append([p, len(games[p]), scores[1], scores[0.5], scores[0],
                      f"{mean(games[p]):.2f}", f"{low:.2f}–{high:.2f}"])
    report.append(table(["Player", "Games", "W", "D", "L", "Score", "95% CI"], lines))

    report += ["", "## Head to head", "", "Score of the row player against the column player (games).", ""]
    lines = [[p] + [cell([g for g in games[p] if g["opponent"] == q]) for q in players] for p in players]
    report.append(table(["Player"] + players, lines))

    if len(maps) > 1:
        report += ["", "## By map", "", "Score of the player on each map (games).", ""]
        lines = [[p] + [cell([g for g in games[p] if g["map"] == m]) for m in maps] for p in players]
        report.append(table(["Player"] + maps, lines))

    batches = sorted({g["batch"] for p in players for g in games[p] if g["batch"] is not None})
    if batches:
        batched = [p for p in players if any(g["batch"] is not None for g in games[p])]
        report += ["", "## By batch", "",
                   "Score of the player in each sweep batch (games). SEER players recall the "
                   "experience of earlier batches, so a rising row is self-improvement. "
                   "Plot it with `python -m benchmark.plot_batches`.", ""]
        lines = [[p] + [cell([g for g in games[p] if g["batch"] == b]) for b in batches] for p in batched]
        report.append(table(["Player"] + [f"batch {b}" for b in batches], lines))

    report += ["", "## Game statistics", "",
               "Mean per game, for the player's own side (benchmark/metric.py).", ""]
    lines = [[p, len(games[p])] + [f"{mean(games[p], key):.1f}" for key in ["end_step", *METRICS]]
             for p in players]
    report.append(table(["Player", "Games", "end_step", *METRICS], lines))
    return "\n".join(report) + "\n"


def evaluate(runs_dirs, out=None):
    """Refresh results.log / results.csv in each folder; return the report, also written to out."""
    rows, no_result = [], []
    for runs_dir in runs_dirs:
        folder_rows, folder_no_result = extract_results(runs_dir)
        rows += folder_rows
        no_result += folder_no_result
    report = summarize(rows, no_result)
    if out:
        with open(out, "w") as f:
            f.write(report)
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate the games in runs/<exp> folders.")
    parser.add_argument("runs_dirs", nargs="+", help="runs/<exp> folders; several are merged")
    parser.add_argument("--out", help="also write the report here (default: <dir>/summary.md for one folder)")
    opts = parser.parse_args()
    for runs_dir in opts.runs_dirs:
        if not os.path.isdir(runs_dir):
            parser.error(f"no such folder: {runs_dir}")
    out = opts.out or (os.path.join(opts.runs_dirs[0], "summary.md") if len(opts.runs_dirs) == 1 else None)
    print(evaluate(opts.runs_dirs, out))
    if out:
        print(f"-> {out}")


if __name__ == "__main__":
    main()
