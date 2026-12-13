"""Run an experiment: every blue x red x map combination, `rounds` times.

python -m benchmark.sweep experiments/<name>.yaml [--dry_run]

Games go to runs/<name>/; results.log and results.csv are written there at the end.
Running an experiment again adds rounds. A player is an AI bot name or model@method.
See experiments/*.yaml for the format.
"""
import argparse
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

from benchmark.extract_results import extract_results
from benchmark.utils import AI_MAPPING, MAPS
from llm_agents import METHODS, make_llm


def player_flags(side: str, player: str) -> list:
    if player in AI_MAPPING:
        return [f"--{side}", player]
    model, _, method = player.partition("@")
    if method not in METHODS:
        raise ValueError(
            f"{player}: give an AI bot ({', '.join(AI_MAPPING)}) "
            f"or model@method ({', '.join(METHODS)})"
        )
    return [f"--{side}", model, f"--{side}_method", method]


def runner(blue: str, red: str) -> str:
    if blue in AI_MAPPING and red in AI_MAPPING:
        return "aibot_vs_aibot"
    if red in AI_MAPPING:
        return "llm_vs_aibot"
    if blue in AI_MAPPING:
        raise ValueError(f"{blue} vs {red}: an AI bot can't play blue against an LLM; swap the sides")
    return "llm_vs_llm"


def arg_flags(args: dict) -> list:
    """{"max_steps": 500, "save_replay": True} -> ["--max_steps", "500", "--save_replay"]"""
    flags = []
    for key, value in args.items():
        if value is True:
            flags.append(f"--{key}")
        elif value is not False:
            flags += [f"--{key}", str(value)]
    return flags


def make_games(config: dict, exp: str) -> list:
    """(name, command) of every game in the experiment."""
    unknown = [m for m in config["maps"] if m not in MAPS]
    if unknown:
        raise ValueError(f"unknown maps {unknown}; see MAPS in benchmark/utils.py")
    games = []
    for blue in config["blue"]:
        for red in config["red"]:
            for map_name in config["maps"]:
                command = [
                    sys.executable, "-m", f"benchmark.{runner(blue, red)}",
                    "--exp", exp, "--map", map_name,
                    *player_flags("blue", blue), *player_flags("red", red),
                    *arg_flags(config.get("args", {})),
                ]
                games += [(f"{blue} vs {red} on {map_name}", command)] * config.get("rounds", 1)
    return games


def play(command: list) -> tuple:
    """Run one game; (ok, its last output line)."""
    result = subprocess.run(command, capture_output=True, text=True)
    lines = (result.stdout if result.returncode == 0 else result.stderr).strip().splitlines()
    return result.returncode == 0, lines[-1] if lines else ""


def main():
    parser = argparse.ArgumentParser(description="Run an experiment YAML from experiments/.")
    parser.add_argument("experiment", help="path to experiments/<name>.yaml")
    parser.add_argument("--dry_run", action="store_true", help="print the games, don't run them")
    opts = parser.parse_args()
    with open(opts.experiment) as f:
        config = yaml.safe_load(f)
    exp = os.path.splitext(os.path.basename(opts.experiment))[0]
    try:
        games = make_games(config, exp)
    except ValueError as e:
        sys.exit(f"sweep: {e}")

    if opts.dry_run:
        for _, command in games:
            print(shlex.join(command))
        print(f"{len(games)} games -> runs/{exp}/")
        return

    models = {p.partition("@")[0] for p in config["blue"] + config["red"] if p not in AI_MAPPING}
    for model in sorted(models):  # fail now, not in every game, if an API key is missing
        try:
            make_llm(model, 0.7, 1)
        except Exception as e:
            sys.exit(f"sweep: {model}: {e}")

    failures = 0
    with ThreadPoolExecutor(config.get("jobs", 1)) as pool:
        futures = {pool.submit(play, command): name for name, command in games}
        for k, future in enumerate(as_completed(futures), 1):
            ok, line = future.result()
            failures += not ok
            print(f"[{k}/{len(games)}] {futures[future]}: {line if ok else 'FAILED ' + line}", flush=True)

    runs_dir = os.path.join("runs", exp)
    if os.path.isdir(runs_dir):
        print(f"{extract_results(runs_dir)} games -> {runs_dir}/results.log, results.csv")
    if failures:
        sys.exit(f"{failures} of {len(games)} games failed")


if __name__ == "__main__":
    main()
