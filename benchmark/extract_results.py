"""Results of the games in a runs folder: python -m benchmark.extract_results runs/<exp>

Writes runs/<exp>/results.log (a readable report) and runs/<exp>/results.csv (one row per game).
"""
import csv
import os
import sys

from benchmark.metric import METRICS


def get_result(run_dir, blue, red):
    """(winner, point, detail) of one game, None if it has no result (e.g. it crashed).

    point is +1 for a blue win, -1 for a red win and 0 for a draw.
    """
    log_path = os.path.join(run_dir, "run.log")
    if not os.path.exists(log_path):
        return None
    with open(log_path) as f:
        text = f.read()
    if "Game over" not in text:
        return None
    detail = "Game over" + text.split("Game over")[-1]
    if "The winner is " not in detail:
        return "draw", 0, detail
    winner = detail.split("The winner is ")[-1].split("\n")[0]
    if winner.startswith("blue "):
        return winner, 1, detail
    if winner.startswith("red "):
        return winner, -1, detail
    # older logs name the winner without its side
    return winner, 1 if blue in winner else -1 if red in winner else 0, detail


def round_index(run: str) -> int:
    index = run.split("_")[-1]
    return int(index) if index.isdigit() else 0


def csv_row(experiment, match, blue, red, run, point, detail) -> dict:
    """One results.csv row, from the game's "Game over" line and metric table."""
    map_name, _, round_ = run.rpartition("_")
    row = {
        "experiment": experiment,
        "match": match,
        "blue": blue,
        "red": red,
        "map": map_name,
        "round": round_,
        "winner": {1: "blue", -1: "red", 0: "draw"}[point],
        "point": point,
        "end_step": int(detail.split("Game over at ")[-1].split(" step")[0]),
    }
    for side in ("Blue", "Red"):
        values = detail.split(f"\n{side} ")[-1].split("\n")[0].split()
        row.update({f"{side.lower()}_{name}": int(v) for name, v in zip(METRICS, values)})
    return row


def extract_results(runs_dir):
    """Write results.log and results.csv for every <blue>_vs_<red>/<map>_<i> game in runs_dir."""
    experiment = os.path.basename(os.path.normpath(runs_dir))
    matches, rows = {}, []
    for match in sorted(os.listdir(runs_dir)):
        match_dir = os.path.join(runs_dir, match)
        if not os.path.isdir(match_dir) or "_vs_" not in match:
            continue
        blue, red = match.split("_vs_", 1)
        rounds = []
        for run in sorted(os.listdir(match_dir), key=round_index):
            result = get_result(os.path.join(match_dir, run), blue, red)
            if result:
                rounds.append((run, *result))
                rows.append(csv_row(experiment, match, blue, red, run, result[1], result[2]))
        matches[match.replace("_vs_", " vs ", 1)] = rounds

    with open(os.path.join(runs_dir, "results.log"), "w") as f:
        f.write("=" * 80 + "\n")
        f.write(" " * 32 + "Matches Overview\n")
        f.write("=" * 80 + "\n\n")
        for match, rounds in matches.items():
            f.write(f"{match} -> {sum(point for _, _, point, _ in rounds)}\n")
            for run, winner, _, _ in rounds:
                f.write(f"{run} winner: {winner}\n")
            f.write("\n")
        f.write("\n" + "=" * 80 + "\n")
        f.write(" " * 32 + "Matches Details\n")
        f.write("=" * 80 + "\n\n")
        for match, rounds in matches.items():
            f.write(match + "\n")
            for run, _, _, detail in rounds:
                f.write(f"{run} detail: \n{detail}\n")

    with open(os.path.join(runs_dir, "results.csv"), "w", newline="") as f:
        fields = ["experiment", "match", "blue", "red", "map", "round", "winner", "point", "end_step"]
        fields += [f"{side}_{name}" for side in ("blue", "red") for name in METRICS]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    runs_dir = sys.argv[1]
    games = extract_results(runs_dir)
    with open(os.path.join(runs_dir, "results.log")) as f:
        print(f.read())
    print(f"{games} games -> {os.path.join(runs_dir, 'results.csv')}")
