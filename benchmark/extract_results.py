"""Results report from run logs: python -m benchmark.extract_results RUNS_DIR [RESULTS_FILE]"""
import os
import sys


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


def extract_results(runs_dir, filename):
    """Write each <blue>_vs_<red> match's rounds and total points to filename."""
    matches = {}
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
        matches[match.replace("_vs_", " vs ", 1)] = rounds

    with open(filename, "w") as f:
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


if __name__ == "__main__":
    runs_dir = sys.argv[1]
    filename = sys.argv[2] if len(sys.argv) > 2 else os.path.join(runs_dir, "results.log")
    extract_results(runs_dir, filename)
    with open(filename) as f:
        print(f.read())
