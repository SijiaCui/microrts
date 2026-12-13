import argparse
import contextlib
import itertools
import os

import numpy as np
import yaml

from benchmark.metric import Metric
from benchmark.replay import ReplayRecorder
from gym_microrts import microrts_ai
from llm_agents.prompts import PROMPT_TEMPLATES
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

CHOSEN_MAPS = {
    # 4x4 only blue
    "0": "maps/4x4/baseOneWorkerMaxResources4x4.xml",  # Only blue: 1 base, 1 worker; MaxResources
    # 4x4 not balance
    "1": "maps/4x4/base4x4.xml",  # Blue: 1 base, 1 worker; Red: 1 base; not balance
    # standard
    "2": "maps/4x4/basesWorkers4x4.xml",  # Blue/Red: 1 base, 1 worker
    "3": "maps/8x8/basesWorkers8x8.xml",  # Blue/Red: 1 base, 1 worker ✅
    "4": "maps/16x16/basesWorkers16x16.xml",  # Blue/Red: 1 base, 1 worker ✅
    # standard multi-bases
    "5": "maps/8x8/TwoBasesWorkers8x8.xml",  # Blue/Red: 2 base, 2 worker ✅
    "6": "maps/8x8/ThreeBasesWorkers8x8.xml",  # Blue/Red: 3 base, 3 worker
    "7": "maps/8x8/FourBasesWorkers8x8.xml",  # Blue/Red: 4 base, 4 worker ✅
    "8": "maps/12x12/SixBasesWorkers12x12.xml",  # Blue/Red: 6 base, 6 worker
    "9": "maps/16x16/EightBasesWorkers16x16.xml",  # Blue/Red: 8 base, 8 worker ✅
    "10": "maps/EightBasesWorkers16x12.xml",  # Blue/Red: 8 base, 8 worker
    # 8x8 Obstacle
    "11": "maps/8x8/basesWorkers8x8Obstacle.xml",  # Blue/Red: 1 base, 1 worker; Obstacle
    # melee
    "12": "maps/melee4x4light2.xml",  # Blue/Red: 2 light
    "13": "maps/melee4x4Mixed2.xml",  # Blue/Red: 1 light, 1 heavy
    "14": "maps/8x8/melee8x8light4.xml",  # Blue/Red: 4 light
    "15": "maps/8x8/melee8x8Mixed4.xml",  # Blue/Red: 2 light, 2 heavy
    "16": "maps/8x8/melee8x8Mixed6.xml",  # Blue/Red: 2 light, 2 heavy, 2 ranged
    "17": "maps/12x12/melee12x12Mixed12.xml",  # Blue/Red: 4 light, 4 heavy, 4 ranged
    "18": "maps/melee14x12Mixed18.xml",  # Blue/Red: 6 light, 6 heavy, 6 ranged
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
    parser.add_argument(
        "--map_index", type=str, default=str(config["map_index"]), choices=CHOSEN_MAPS
    )

    # players: an AI bot name, or an LLM model name with its prompt
    parser.add_argument("--blue", type=str, default=config["blue"])
    parser.add_argument("--red", type=str, default=config["red"])
    parser.add_argument(
        "--blue_prompt", type=str, default=config["blue_prompt"], choices=PROMPT_TEMPLATES
    )
    parser.add_argument(
        "--red_prompt", type=str, default=config["red_prompt"], choices=PROMPT_TEMPLATES
    )
    parser.add_argument(
        "--temperature", type=float, default=float(config["llm_engine_temperature"])
    )
    parser.add_argument("--max_tokens", type=int, default=int(config["llm_engine_max_tokens"]))

    # video / replay parameters
    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--video_fps", type=int, default=int(config["video_fps"]))
    parser.add_argument("--video_length", type=int, default=int(config["video_length"]))
    parser.add_argument("--save_replay", action="store_true")

    return parser.parse_args()


def make_run_dir(args, runs_dir: str, match: str, map_path: str) -> str:
    """Create a new <runs_dir>/<match>/<map>_<i>/ holding the run's configs.yaml.

    Slashes in the names (e.g. Qwen/Qwen3-8B) become dashes.
    """
    map_name = map_path.split("maps/")[-1].split(".xml")[0]
    base = os.path.join(*(name.replace("/", "-") for name in (runs_dir, match, map_name)))
    for i in itertools.count(1):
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

    agents maps "blue" / "red" to the LLMAgent playing that side; the other sides are
    AI bots inside env. blue / red name the players in the log and the replay.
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
                    response = agent.run(obs_text)
                    situation[side], _ = update_situation(situation[side], side_obs)
                    tasks[side] = check_task(parse_task(response), side_obs, situation[side])
                    if replay:
                        replay.record_llm(step, side, response, tasks[side])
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
        # extract_results reads the "Game over" line and the metric table after it
        print("\n")
        # microRTS also gives blue -1 when both sides lose their last units on the same step
        red_alive = any(isinstance(unit, dict) for unit in obs_dict["red"].values())
        winner = (
            f"blue {blue}" if reward[0] > 0
            else f"red {red}" if reward[0] < 0 and red_alive
            else "draw"
        )
        result = f"Draw! Between {blue} and {red}" if winner == "draw" else f"The winner is {winner}"
        print(f"Game over at {step} step! {result}")
        metric.display()

    if replay:
        replay.save(run_dir, winner=winner)
    print(f"{winner} | {run_dir}")
    return winner
