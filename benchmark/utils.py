import argparse
import contextlib
import itertools
import os

import numpy as np
import yaml

from benchmark.metric import Metric
from benchmark.replay import ReplayRecorder
from gym_microrts import microrts_ai
from llm_agents import METHODS
from llm_interface import (
    get_json,
    obs_2_text,
    parse_task,
    check_task,
    script_mapping,
    switch_fight_for,
    update_situation,
    update_tasks,
)

# map name -> map file under gym_microrts/microrts/
MAPS = {
    # 4x4 only blue
    "baseOneWorkerMaxResources4x4": "maps/4x4/baseOneWorkerMaxResources4x4.xml",  # Only blue: 1 base, 1 worker; MaxResources
    # 4x4 not balance
    "base4x4": "maps/4x4/base4x4.xml",  # Blue: 1 base, 1 worker; Red: 1 base; not balance
    # standard
    "basesWorkers4x4": "maps/4x4/basesWorkers4x4.xml",  # Blue/Red: 1 base, 1 worker
    "basesWorkers8x8": "maps/8x8/basesWorkers8x8.xml",  # Blue/Red: 1 base, 1 worker ✅
    "basesWorkers16x16": "maps/16x16/basesWorkers16x16.xml",  # Blue/Red: 1 base, 1 worker ✅
    # standard multi-bases
    "TwoBasesWorkers8x8": "maps/8x8/TwoBasesWorkers8x8.xml",  # Blue/Red: 2 base, 2 worker ✅
    "ThreeBasesWorkers8x8": "maps/8x8/ThreeBasesWorkers8x8.xml",  # Blue/Red: 3 base, 3 worker
    "FourBasesWorkers8x8": "maps/8x8/FourBasesWorkers8x8.xml",  # Blue/Red: 4 base, 4 worker ✅
    "SixBasesWorkers12x12": "maps/12x12/SixBasesWorkers12x12.xml",  # Blue/Red: 6 base, 6 worker
    "EightBasesWorkers16x16": "maps/16x16/EightBasesWorkers16x16.xml",  # Blue/Red: 8 base, 8 worker ✅
    "EightBasesWorkers16x12": "maps/EightBasesWorkers16x12.xml",  # Blue/Red: 8 base, 8 worker
    # 8x8 Obstacle
    "basesWorkers8x8Obstacle": "maps/8x8/basesWorkers8x8Obstacle.xml",  # Blue/Red: 1 base, 1 worker; Obstacle
    # melee
    "melee4x4light2": "maps/melee4x4light2.xml",  # Blue/Red: 2 light
    "melee4x4Mixed2": "maps/melee4x4Mixed2.xml",  # Blue/Red: 1 light, 1 heavy
    "melee8x8light4": "maps/8x8/melee8x8light4.xml",  # Blue/Red: 4 light
    "melee8x8Mixed4": "maps/8x8/melee8x8Mixed4.xml",  # Blue/Red: 2 light, 2 heavy
    "melee8x8Mixed6": "maps/8x8/melee8x8Mixed6.xml",  # Blue/Red: 2 light, 2 heavy, 2 ranged
    "melee12x12Mixed12": "maps/12x12/melee12x12Mixed12.xml",  # Blue/Red: 4 light, 4 heavy, 4 ranged
    "melee14x12Mixed18": "maps/melee14x12Mixed18.xml",  # Blue/Red: 6 light, 6 heavy, 6 ranged
}

AI_MAPPING = {
    "randomBiasedAI": microrts_ai.randomBiasedAI,
    "randomAI": microrts_ai.randomAI,
    "passiveAI": microrts_ai.passiveAI,
    "workerRushAI": microrts_ai.workerRushAI,
    "lightRushAI": microrts_ai.lightRushAI,
    "coacAI": microrts_ai.coacAI,
    "naiveMCTSAI": microrts_ai.naiveMCTSAI,
    "mayari": microrts_ai.mayari,
}


def load_args():
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "configs.yaml"
    )
    with open(config_path) as f:
        config = yaml.safe_load(f)

    parser = argparse.ArgumentParser()

    # game parameters
    parser.add_argument("--max_steps", type=int, default=int(config["max_steps"]))
    parser.add_argument(
        "--tasks_update_interval", type=int, default=int(config["tasks_update_interval"])
    )
    parser.add_argument("--map", type=str, default=config["map"], choices=MAPS)

    # players: an AI bot name, or an LLM model name with its method
    parser.add_argument("--blue", type=str, default=config["blue"])
    parser.add_argument("--red", type=str, default=config["red"])
    parser.add_argument(
        "--blue_method", type=str, default=config["blue_method"], choices=METHODS
    )
    parser.add_argument("--red_method", type=str, default=config["red_method"], choices=METHODS)
    parser.add_argument(
        "--temperature", type=float, default=float(config["llm_engine_temperature"])
    )
    parser.add_argument("--max_tokens", type=int, default=int(config["llm_engine_max_tokens"]))

    # video / replay parameters
    parser.add_argument("--record_video", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--video_fps", type=int, default=int(config["video_fps"]))
    parser.add_argument("--video_length", type=int, default=int(config["video_length"]))
    parser.add_argument(
        "--save_replay",
        action=argparse.BooleanOptionalAction,
        default=bool(config.get("save_replay", True)),
    )

    # output: runs/<exp>/
    parser.add_argument("--exp", type=str, default=config["exp"])

    # experience pool of SEER methods: <experience_dir>/<player>.jsonl (or explicit --experience_file)
    parser.add_argument("--experience_dir", type=str, default=None,
                        help="default runs/<exp>/experience; point it at another pool to reuse it")
    parser.add_argument("--experience_file", type=str, default=None,
                        help="explicit JSONL pool file path (overrides experience_dir/<player>.jsonl)")
    parser.add_argument("--freeze_experience", action=argparse.BooleanOptionalAction, default=False,
                        help="recall from the pool but never add to it")
    parser.add_argument("--batch", type=int, default=None,
                        help="set by sweep batches: recall only experience from earlier batches")

    return parser.parse_args()


def player_label(name: str, method: str = None) -> str:
    """How a player is named in run folders, logs and sweeps: a bot name, or model@method."""
    return name if method is None else f"{name}@{method}"


def experience_path(exp: str, label: str, experience_dir: str = None, experience_file: str = None) -> str:
    """The pool file of player `label`: experience_file if given, else <experience_dir>/<label>.jsonl."""
    if experience_file:
        return experience_file
    directory = experience_dir or os.path.join("runs", exp.replace("/", "-"), "experience")
    return os.path.join(directory, label.replace("/", "-") + ".jsonl")


def agent_options(args, label: str, opponent: str) -> dict:
    """make_agent options from the CLI for player `label` against player `opponent`:
    its experience pool (SEER methods) and the opponent's label."""
    return {
        "experience_path": experience_path(args.exp, label, args.experience_dir, args.experience_file),
        "batch": args.batch,
        "freeze": args.freeze_experience,
        "opponent": opponent,
    }


def make_run_dir(args, blue: str, red: str) -> str:
    """Create a new runs/<exp>/<blue>_vs_<red>/<map>_<i>/ holding the run's configs.yaml.

    Slashes in the names (e.g. Qwen/Qwen3-8B) become dashes. Skips round numbers already
    stored in packed archives (logs.jsonl.xz / results.csv) so reruns never collide.
    """
    from benchmark.pack_runs import list_packed_rounds

    exp_clean = args.exp.replace("/", "-")
    match_clean = f"{blue}_vs_{red}".replace("/", "-")
    map_clean = args.map.replace("/", "-")
    exp_dir = os.path.join("runs", exp_clean)
    packed_rounds = list_packed_rounds(exp_dir, match_clean, map_clean) if os.path.isdir(exp_dir) else []
    start = max(packed_rounds, default=0) + 1
    base = os.path.join(exp_dir, match_clean, map_clean)
    for i in itertools.count(start):
        run_dir = f"{base}_{i}"
        try:
            os.makedirs(run_dir)
            break
        except FileExistsError:
            continue
    with open(os.path.join(run_dir, "configs.yaml"), "w") as f:
        yaml.dump(vars(args), f, default_flow_style=False, allow_unicode=True)
    return run_dir


def run_game(env, agents: dict, args, run_dir: str, blue: str, red: str, map_path: str) -> str:
    """Play one game and write run_dir/run.log. Returns the winner.

    agents maps "blue" / "red" to the agent (llm_agents.make_agent) playing that side;
    the other sides are AI bots inside env. blue / red name the players in the log and
    the replay.
    """
    if args.record_video:
        from gym_microrts.envs.plap_vec_video_recorder import PLAPVecVideoRecorder

        env.metadata = {**env.metadata, "video.frames_per_second": args.video_fps}
        env = PLAPVecVideoRecorder(
            env, run_dir, record_video_trigger=lambda x: True, video_length=args.video_length
        )
    replay = ReplayRecorder(blue, red, map_path) if args.save_replay else None

    with open(os.path.join(run_dir, "run.log"), "w") as log, contextlib.redirect_stdout(log):
        obs = env.reset()
        obs_dict = get_json(obs[0])
        metric = Metric(obs_dict)
        if replay:
            replay.record_step(0, obs_dict)
        tasks = {side: [] for side in agents}
        situation = {side: None for side in agents}  # unit counts, per side

        for step in range(args.max_steps):
            actions = []
            if agents:
                print(f"{'-'*20} step-{step} {'-'*20}")
            for side, agent in agents.items():
                switch_fight_for(side)
                obs_text, side_obs = obs_2_text(obs[0])
                if step % args.tasks_update_interval == 0:  # new plan
                    try:
                        response = agent.run(obs_text)
                    except Exception as e:  # the game goes on without new tasks
                        response = f"LLM response error: {e!r}"
                        reasoning = ""
                    else:
                        reasoning = getattr(getattr(agent, "llm", None), "last_reasoning", "")
                    print(response)
                    situation[side], _ = update_situation(situation[side], side_obs)
                    tasks[side] = check_task(parse_task(response), side_obs, situation[side])
                    if replay:
                        replay_reply = (
                            f"<think>\n{reasoning}\n</think>\n\n{response}"
                            if reasoning
                            else response
                        )
                        replay.record_llm(step, side, replay_reply, tasks[side])
                else:  # drop finished tasks
                    tasks[side], situation[side] = update_tasks(
                        tasks[side], situation[side], side_obs
                    )
                actions.append(script_mapping(env, tasks[side], side_obs))

            obs, reward, done, _ = env.step(np.array(actions))
            new_obs_dict = get_json(obs[0])
            metric.update(new_obs_dict, obs_dict)
            obs_dict = new_obs_dict
            if replay:
                replay.record_step(step + 1, obs_dict)
            if done[0]:
                break

        env.close()
        # microRTS also gives blue -1 when both sides lose their last units on the same step
        red_alive = any(isinstance(unit, dict) for unit in obs_dict["red"].values())
        winner = (
            f"blue {blue}" if reward[0] > 0
            else f"red {red}" if reward[0] < 0 and red_alive
            else "draw"
        )
        for side, agent in agents.items():  # e.g. SEER adds a won game to its experience
            if hasattr(agent, "end_game"):
                try:
                    agent.end_game(won=winner.split()[0] == side, game=run_dir, end_step=step)
                except Exception as e:
                    print(f"end_game error ({side}): {e!r}")
        # extract_results reads the "Game over" line and the metric table after it
        print("\n")
        result = f"Draw! Between {blue} and {red}" if winner == "draw" else f"The winner is {winner}"
        print(f"Game over at {step} step! {result}")
        metric.display()

    if replay:
        replay.save(run_dir, winner=winner)
    print(f"{winner} | {run_dir}")
    return winner
