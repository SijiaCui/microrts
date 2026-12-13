"""LLM (blue) vs AI bot (red), e.g. --blue Qwen/Qwen3-8B --blue_prompt zero_shot --red coacAI"""
import sys

import numpy as np

from benchmark.utils import AI_MAPPING, CHOSEN_MAPS, load_args, make_run_dir, run_game
from gym_microrts.envs.plap_vec_env import MicroRTSGridModePLAPVecEnv
from llm_agents import LLMAgent


def main():
    args = load_args()
    if args.blue in AI_MAPPING or args.red not in AI_MAPPING:
        sys.exit(
            "llm_vs_aibot: the LLM plays blue and the AI bot plays red, "
            "e.g. --blue Qwen/Qwen3-8B --blue_prompt zero_shot --red coacAI"
        )
    map_path = CHOSEN_MAPS[args.map_index]
    map_name = map_path.split("/")[-1].split(".xml")[0]

    agent = LLMAgent(args.blue, args.temperature, args.max_tokens, map_name, args.blue_prompt)
    env = MicroRTSGridModePLAPVecEnv(
        num_selfplay_envs=0,
        num_bot_envs=1,
        max_steps=args.max_steps,
        ai2s=[AI_MAPPING[args.red]],
        map_paths=[map_path],
        reward_weight=np.array([10, 0, 0, 0, 0, 0]),
    )
    run_dir = make_run_dir(
        args, f"runs_{args.blue}_vs_rule", f"{args.blue_prompt}_vs_{args.red}", map_path
    )
    blue = f"{args.blue} ({args.blue_prompt})"
    run_game(env, {"blue": agent}, args, run_dir, blue, args.red, map_path)


if __name__ == "__main__":
    main()
