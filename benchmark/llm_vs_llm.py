import sys
import os
import yaml
import numpy as np
from llm_interface import obs_2_text, script_mapping
from llm_interface import (
    parse_task,
    update_tasks,
    check_task,
    update_situation,
    switch_fight_for,
)
from benchmark.utils import CHOSEN_MAPS, load_args
from benchmark.replay import ReplayRecorder
from llm_agents import LLMAgent
from benchmark.metric import Metric
from gym_microrts.envs.plap_vec_env import MicroRTSGridModePLAPVecEnv
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)


# ====================
#        Utils
# ====================
def get_run_log_dir(args, map_path):
    """Get the directory to save the run logs."""
    safe_blue = args.blue.replace("/", "-")
    safe_red = args.red.replace("/", "-")
    run_dir = "runs_llm_vs_llm/"
    run_dir += f"{safe_blue}_vs_{safe_red}/"
    run_dir += map_path.split("maps/")[-1].split(".xml")[0].replace("/", "-")
    for i in range(1, int(1e9)):
        if not os.path.exists(f"{run_dir}_{i}"):
            run_dir += f"_{i}/"
            os.makedirs(run_dir, exist_ok=True)
            break
    args_dict = vars(args)
    with open(f"{run_dir}/configs.yaml", "w") as f:
        yaml.dump(args_dict, f, default_flow_style=False, allow_unicode=True)
    return run_dir


def init_environment(args, map_path, run_dir):
    """Initialize the environment and video recorder."""
    env = MicroRTSGridModePLAPVecEnv(
        num_selfplay_envs=2,
        num_bot_envs=0,
        max_steps=args.max_steps,
        map_paths=[map_path],
        reward_weight=np.array([10, 0, 0, 0, 0, 0]),
        autobuild=False,
    )
    if args.record_video:
        from gym_microrts.envs.plap_vec_video_recorder import PLAPVecVideoRecorder

        env.metadata["video.frames_per_second"] = args.video_fps
        env = PLAPVecVideoRecorder(
            env,
            run_dir,
            record_video_trigger=lambda x: True,
            video_length=args.video_length,
        )
    return env


def init_logging(run_dir):
    """Initialize logging to a file."""
    log_file = open(run_dir + "run.log", "w")
    sys.stdout = log_file
    return log_file


def end_game(env, reward, args, end_step):
    """Handle the end of the game."""
    env.close()
    print("\n")
    if reward[0] > 0:
        print(f"Game over at {end_step} step! The winner is blue {args.blue} with {args.blue_prompt}")
    elif reward[0] < 0:
        print(f"Game over at {end_step} step! The winner is red {args.red} with {args.red_prompt}")
    else:
        print(f"Game over at {end_step} step! Draw! Between {args.blue} with {args.blue_prompt} and {args.red} with {args.red_prompt}")


def main():
    # ====================
    #        Init
    # ====================
    args = load_args()
    map_path = CHOSEN_MAPS[str(args.map_index)]
    run_dir = get_run_log_dir(args, map_path)
    map_name = map_path.split("/")[-1].split(".xml")[0]
    llm_agents = {
        "blue": LLMAgent(args.blue, args.temperature, args.max_tokens, map_name, args.blue_prompt),
        "red": LLMAgent(args.red, args.temperature, args.max_tokens, map_name, args.red_prompt),
    }
    log_file = init_logging(run_dir)
    env = init_environment(args, map_path, run_dir)

    obs = env.reset()
    obs_text = {}
    obs_dict = {}
    situation = None
    tasks = {}

    obs = env.reset()
    sides = ["blue", "red"]

    for side in sides:
        switch_fight_for(side)
        obs_text[side], obs_dict[side] = obs_2_text(obs[0])
        tasks[side] = []

    situation = None
    metric = Metric(obs_dict["blue"])
    old_obs = obs_dict["blue"]
    replay = (
        ReplayRecorder(
            f"{args.blue} ({args.blue_prompt})",
            f"{args.red} ({args.red_prompt})",
            map_path,
        )
        if args.save_replay
        else None
    )
    if replay:
        replay.record_step(0, obs_dict["blue"])
    winner = "draw"

    # ====================
    #        Playing
    # ====================
    for i in range(args.max_steps):
        print(f"{'-'*20} step-{i} {'-'*20}")

        if i % args.tasks_update_interval == 0:
            for side in sides:
                switch_fight_for(side)
                situation, _ = update_situation(situation, obs_dict[side])
                response = llm_agents[side].run(obs_text[side])
                try:
                    tasks[side] = parse_task(response)
                except Exception as e:  # unusable plan: no tasks until the next plan
                    print(f"Failed to parse tasks from LLM's response: {e!r}")
                    tasks[side] = []
                tasks[side] = check_task(tasks[side], obs_dict[side], situation)
                if replay:
                    replay.record_llm(i, side, response, tasks[side])
        else:
            for side in sides:
                switch_fight_for(side)
                tasks[side], situation = update_tasks(
                    tasks[side], situation, obs_dict[side]
                )

        actions = []
        for side in sides:
            switch_fight_for(side)
            action = script_mapping(env, tasks[side], obs_dict[side])
            actions.append(action)

        obs, reward, done, info = env.step(np.array(actions))
        for side in sides:
            switch_fight_for(side)
            obs_text[side], obs_dict[side] = obs_2_text(obs[0])

        # Because it is perfect information, the metric already includes both sides
        metric.update(obs_dict["blue"], old_obs)
        old_obs = obs_dict["blue"]
        if replay:
            replay.record_step(i + 1, obs_dict["blue"])

        if done[0]:
            winner = (
                f"blue {args.blue} ({args.blue_prompt})"
                if reward[0] > 0
                else (f"red {args.red} ({args.red_prompt})" if reward[0] < 0 else "draw")
            )
            end_game(env, reward, args, i)
            break

    if replay:
        replay.save(run_dir, winner=winner)
    metric.display(obs_dict["blue"])
    log_file.close()


if __name__ == "__main__":
    main()
