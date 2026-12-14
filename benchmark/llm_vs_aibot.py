"""LLM (blue) vs AI bot (red), e.g. --blue Qwen/Qwen3-8B --blue_method zero_shot --red coacAI"""
import sys

import numpy as np

from benchmark.utils import (
    AI_MAPPING, MAPS, agent_options, load_args, make_run_dir, player_label, run_game,
)
from gym_microrts.envs.plap_vec_env import MicroRTSGridModePLAPVecEnv
from llm_agents import make_agent


def main():
    args = load_args()
    if args.blue in AI_MAPPING or args.red not in AI_MAPPING:
        sys.exit(
            "llm_vs_aibot: the LLM plays blue and the AI bot plays red, "
            "e.g. --blue Qwen/Qwen3-8B --blue_method zero_shot --red coacAI"
        )
    map_path = MAPS[args.map]

    blue = player_label(args.blue, args.blue_method)
    agent = make_agent(
        args.blue, args.blue_method, args.temperature, args.max_tokens, args.map,
        **agent_options(args, blue, args.red),
    )
    env = MicroRTSGridModePLAPVecEnv(
        num_selfplay_envs=0,
        num_bot_envs=1,
        max_steps=args.max_steps,
        ai2s=[AI_MAPPING[args.red]],
        map_paths=[map_path],
        reward_weight=np.array([10, 0, 0, 0, 0, 0]),
    )
    run_dir = make_run_dir(args, blue, args.red)
    run_game(env, {"blue": agent}, args, run_dir, blue, args.red, map_path)


if __name__ == "__main__":
    main()
