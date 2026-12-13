"""LLM (blue) vs LLM (red), e.g. --blue gpt-4o --blue_method zero_shot --red deepseek-chat --red_method few_shot"""
import numpy as np

from benchmark.utils import MAPS, load_args, make_run_dir, player_label, run_game
from gym_microrts.envs.plap_vec_env import MicroRTSGridModePLAPVecEnv
from llm_agents import make_agent


def main():
    args = load_args()
    map_path = MAPS[args.map]

    agents = {
        "blue": make_agent(args.blue, args.blue_method, args.temperature, args.max_tokens, args.map),
        "red": make_agent(args.red, args.red_method, args.temperature, args.max_tokens, args.map),
    }
    env = MicroRTSGridModePLAPVecEnv(
        num_selfplay_envs=2,
        num_bot_envs=0,
        max_steps=args.max_steps,
        map_paths=[map_path],
        reward_weight=np.array([10, 0, 0, 0, 0, 0]),
    )
    blue = player_label(args.blue, args.blue_method)
    red = player_label(args.red, args.red_method)
    run_dir = make_run_dir(args, blue, red)
    run_game(env, agents, args, run_dir, blue, red, map_path)


if __name__ == "__main__":
    main()
