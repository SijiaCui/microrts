"""Results of the games in a runs folder: python -m benchmark.extract_results runs/<exp>

Writes runs/<exp>/results.log (a readable report) and runs/<exp>/results.csv (one row per game).
"""
import csv
import os
import sys

import yaml

from benchmark.metric import METRICS
from benchmark.pack_runs import LOGS_ARCHIVE, decode_log_record_text, iter_packed_logs


def get_result_from_text(text: str, blue: str, red: str):
    """(winner, point, detail, llm_errors) parsed from run.log text, None if incomplete."""
    if "Game over" not in text:
        return None
    detail = "Game over" + text.split("Game over")[-1]
    errors = text.count("LLM response error")
    if "The winner is " not in detail:
        return "draw", 0, detail, errors
    winner = detail.split("The winner is ")[-1].split("\n")[0]
    if winner.startswith("blue "):
        return winner, 1, detail, errors
    if winner.startswith("red "):
        return winner, -1, detail, errors
    # older logs name the winner without its side
    return winner, 1 if blue in winner else -1 if red in winner else 0, detail, errors


def get_result(run_dir, blue, red):
    """(winner, point, detail, llm_errors) of one game, None if it has no result (e.g. it crashed).

    point is +1 for a blue win, -1 for a red win and 0 for a draw. llm_errors counts the
    plans whose LLM call failed.
    """
    log_path = os.path.join(run_dir, "run.log")
    if not os.path.exists(log_path):
        return None
    with open(log_path) as f:
        text = f.read()
    return get_result_from_text(text, blue, red)


def parse_batch_text(configs_text):
    """The sweep batch from configs.yaml text, None if absent."""
    if not configs_text:
        return None
    try:
        data = yaml.safe_load(configs_text)
        return data.get("batch") if isinstance(data, dict) else None
    except yaml.YAMLError:
        return None


def run_batch(run_dir):
    """The sweep batch of a game (--batch in its configs.yaml), None if it has none."""
    try:
        with open(os.path.join(run_dir, "configs.yaml")) as f:
            data = yaml.safe_load(f)
            return data.get("batch") if isinstance(data, dict) else None
    except (OSError, yaml.YAMLError):
        return None


def round_index(run: str) -> int:
    index = run.split("_")[-1]
    return int(index) if index.isdigit() else 0


def csv_row(experiment, match, blue, red, run, point, detail, llm_errors, batch=None) -> dict:
    """One results.csv row, from the game's "Game over" line and metric table."""
    map_name, _, round_ = run.rpartition("_")
    row = {
        "experiment": experiment,
        "match": match,
        "blue": blue,
        "red": red,
        "map": map_name,
        "round": round_,
        "batch": batch,
        "winner": {1: "blue", -1: "red", 0: "draw"}[point],
        "point": point,
        "end_step": int(detail.split("Game over at ")[-1].split(" step")[0]),
        "llm_errors": llm_errors,
    }
    for side in ("Blue", "Red"):
        values = detail.split(f"\n{side} ")[-1].split("\n")[0].split()
        row.update({f"{side.lower()}_{name}": int(v) for name, v in zip(METRICS, values)})
    return row


def extract_results(runs_dir, write: bool = True):
    """Read every <blue>_vs_<red>/<map>_<i> game in runs_dir (from packed logs.jsonl.xz
    and/or unpacked folders), and optionally write results.log and results.csv (when write=True).

    Returns (rows, no_result): the results.csv rows, and the run folders without a result.
    """
    experiment = os.path.basename(os.path.normpath(runs_dir))
    # Collect games per match from packed archive first, then let unpacked folders override/extend
    by_match = {}  # match -> {run: (result_tuple, batch, run_dir)}

    if os.path.exists(os.path.join(runs_dir, LOGS_ARCHIVE)):
        for rec in iter_packed_logs(runs_dir):
            match = rec["match"]
            run = rec["run"]
            if "_vs_" not in match:
                continue
            blue, red = match.split("_vs_", 1)
            text = decode_log_record_text(rec)
            result = get_result_from_text(text, blue, red)
            meta = rec.get("meta")
            batch = meta["batch"] if isinstance(meta, dict) and "batch" in meta else parse_batch_text(rec.get("configs"))
            by_match.setdefault(match, {})[run] = (result, batch, os.path.join(runs_dir, match, run))

    for match in sorted(os.listdir(runs_dir)):
        match_dir = os.path.join(runs_dir, match)
        if not os.path.isdir(match_dir) or "_vs_" not in match:
            continue
        blue, red = match.split("_vs_", 1)
        by_match.setdefault(match, {})
        for run in sorted(os.listdir(match_dir)):
            run_dir = os.path.join(match_dir, run)
            if not os.path.isdir(run_dir):
                continue
            result = get_result(run_dir, blue, red)
            by_match[match][run] = (result, run_batch(run_dir), run_dir)

    matches, rows, no_result = {}, [], []
    for match in sorted(by_match):
        blue, red = match.split("_vs_", 1)
        rounds = []
        for run in sorted(by_match[match], key=lambda r: (round_index(r), r)):
            result, batch, run_dir = by_match[match][run]
            if not result:
                no_result.append(run_dir)
                continue
            winner, point, detail, errors = result
            rounds.append((run, winner, point, detail))
            rows.append(csv_row(experiment, match, blue, red, run, point, detail, errors, batch))
        matches[match.replace("_vs_", " vs ", 1)] = rounds

    if write:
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
            fields = ["experiment", "match", "blue", "red", "map", "round", "batch", "winner", "point",
                      "end_step", "llm_errors"]
            fields += [f"{side}_{name}" for side in ("blue", "red") for name in METRICS]
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return rows, no_result


if __name__ == "__main__":
    runs_dir = sys.argv[1]
    rows, no_result = extract_results(runs_dir)
    with open(os.path.join(runs_dir, "results.log")) as f:
        print(f.read())
    print(f"{len(rows)} games -> {os.path.join(runs_dir, 'results.csv')}")
    if no_result:
        print("Without a result (crashed or still running):")
        print("\n".join(no_result))
