"""Run an experiment: every blue x red x map combination, `rounds` times.

python -m benchmark.sweep experiments/<name>.yaml [--dry_run]

Games go to runs/<name>/; at the end the evaluation (benchmark/evaluate.py) is printed
and written there as summary.md, next to results.log and results.csv.
Running an experiment again adds rounds. A player is an AI bot name or model@method.
With `batches: B`, all of that is played B times in a row, each batch starting when the
previous one is over; games get --batch 1..B, so SEER players recall only experience from
earlier batches. See experiments/*.yaml for the format.
"""
import argparse
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

from benchmark.evaluate import evaluate
from benchmark.pack_runs import pack_experiment
from benchmark.utils import AI_MAPPING, MAPS, experience_path
from llm_agents import METHODS, make_agent
from llm_agents.experience import ExperiencePool
from llm_agents.methods import SeerAgent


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
    """{"max_steps": 500, "save_replay": False} -> ["--max_steps", "500", "--no-save_replay"]"""
    flags = []
    for key, value in args.items():
        if value is True:
            flags.append(f"--{key}")
        elif value is False:
            flags.append(f"--no-{key}")
        else:
            flags += [f"--{key}", str(value)]
    return flags


def game_args(config: dict, map_name: str) -> dict:
    """The runner flags of the games on map_name: args, with that map's map_args on top."""
    return {**config.get("args", {}), **config.get("map_args", {}).get(map_name, {})}


def make_batches(config: dict, exp: str) -> list:
    """The games of each batch, played one batch after another: [[(name, command)]]."""
    games = make_games(config, exp)
    if "batches" not in config or config["batches"] is None:
        return [games]
    batches = config["batches"]
    if isinstance(batches, bool) or not isinstance(batches, int) or batches < 1:
        raise ValueError(f"batches must be a positive integer, got {batches!r}")
    if "batch" in config.get("args", {}) or any("batch" in m for m in config.get("map_args", {}).values()):
        raise ValueError("cannot set both batches and args.batch")
    if any(game_args(config, m).get("freeze_experience") for m in config["maps"]):
        # --batch b would hide the frozen pool's records of batch b and later
        raise ValueError("cannot set both batches and freeze_experience")
    return [
        [(f"{name} (batch {b})", [*command, "--batch", str(b)]) for name, command in games]
        for b in range(1, batches + 1)
    ]


def make_games(config: dict, exp: str) -> list:
    """(name, command) of every game in the experiment."""
    unknown = [m for m in config["maps"] if m not in MAPS]
    if unknown:
        raise ValueError(f"unknown maps {unknown}; see MAPS in benchmark/utils.py")
    unknown_map_args = [m for m in config.get("map_args", {}) if m not in MAPS]
    if unknown_map_args:
        raise ValueError(f"unknown maps in map_args {unknown_map_args}; see MAPS in benchmark/utils.py")
    games = []
    for blue in config["blue"]:
        for red in config["red"]:
            for map_name in config["maps"]:
                command = [
                    sys.executable, "-m", f"benchmark.{runner(blue, red)}",
                    "--exp", exp, "--map", map_name,
                    *player_flags("blue", blue), *player_flags("red", red),
                    *arg_flags(game_args(config, map_name)),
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
    parser.add_argument("--no-pack", action="store_true", help="keep unpacked per-game run.log/replay.html folders")
    opts = parser.parse_args()
    with open(opts.experiment) as f:
        config = yaml.safe_load(f)
    exp = os.path.splitext(os.path.basename(opts.experiment))[0]
    try:
        batches = make_batches(config, exp)
    except ValueError as e:
        sys.exit(f"sweep: {e}")
    total = sum(len(games) for games in batches)

    if opts.dry_run:
        for games in batches:
            for _, command in games:
                print(shlex.join(command))
        print(f"{total} games" + (f" in {len(batches)} batches" if len(batches) > 1 else "") + f" -> runs/{exp}/")
        return

    # fail now, not in every game, on a missing API key, few-shot file, or frozen pool
    for player in sorted({p for p in config["blue"] + config["red"] if p not in AI_MAPPING}):
        model, _, method = player.partition("@")
        for map_name in config["maps"]:
            try:
                make_agent(model, method, 0.7, 1, map_name)
            except Exception as e:
                sys.exit(f"sweep: {player} on {map_name}: {e}")
            args = game_args(config, map_name)
            if args.get("freeze_experience") and METHODS[method] is SeerAgent:
                # a missing or misnamed pool would silently leave the seeds alone to recall
                path = experience_path(exp, player, args.get("experience_dir"), args.get("experience_file"))
                if not ExperiencePool(path, batch=args.get("batch")).load(map_name):
                    sys.exit(f"sweep: {player} on {map_name}: frozen pool {path} is missing or has no plans of this map")

    failures = done = 0
    with ThreadPoolExecutor(config.get("jobs", 1)) as pool:
        for games in batches:  # a batch starts when the previous one is over
            futures = {pool.submit(play, command): name for name, command in games}
            for future in as_completed(futures):
                ok, line = future.result()
                failures += not ok
                done += 1
                print(f"[{done}/{total}] {futures[future]}: {line if ok else 'FAILED ' + line}", flush=True)

    runs_dir = os.path.join("runs", exp)
    if os.path.isdir(runs_dir):
        print("\n" + evaluate([runs_dir], os.path.join(runs_dir, "summary.md")))
        print(f"-> {runs_dir}/summary.md, results.csv, results.log")
        if not opts.no_pack and failures == 0:
            stats = pack_experiment(runs_dir, compress_pools=True, remove_raw=True, verify=True)
            packed_mb = (stats["logs_xz_bytes"] + stats["replays_xz_bytes"] + stats["pools_xz_bytes"]) / 1e6
            raw_mb = stats["raw_bytes"] / 1e6
            print(
                f"-> packed {stats['games_packed']} games + {stats['pools_packed']} pools "
                f"({raw_mb:.1f} MB -> {packed_mb:.2f} MB) in {runs_dir}/"
            )
        elif not opts.no_pack and failures:
            print(
                f"-> skipped auto-pack due to {failures} failed game(s); "
                f"run `python -m benchmark.pack_runs pack {runs_dir}` after inspection."
            )
    if failures:
        sys.exit(f"{failures} of {total} games failed")


if __name__ == "__main__":
    main()
