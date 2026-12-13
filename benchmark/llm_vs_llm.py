"""LLM (blue) vs LLM (red), e.g. --blue gpt-4o --blue_prompt zero_shot --red deepseek-chat --red_prompt few_shot"""
import numpy as np

from benchmark.utils import CHOSEN_MAPS, load_args, make_run_dir, run_game
from gym_microrts.envs.plap_vec_env import MicroRTSGridModePLAPVecEnv
from llm_agents import LLMAgent


def main():
    args = load_args()
    map_path = CHOSEN_MAPS[args.map_index]
    map_name = map_path.split("/")[-1].split(".xml")[0]

    agents = {
        "blue": LLMAgent(args.blue, args.temperature, args.max_tokens, map_name, args.blue_prompt),
        "red": LLMAgent(args.red, args.temperature, args.max_tokens, map_name, args.red_prompt),
    }
    env = MicroRTSGridModePLAPVecEnv(
        num_selfplay_envs=2,
        num_bot_envs=0,
        max_steps=args.max_steps,
        map_paths=[map_path],
        reward_weight=np.array([10, 0, 0, 0, 0, 0]),
    )
    blue = f"{args.blue} ({args.blue_prompt})"
    red = f"{args.red} ({args.red_prompt})"
    match = f"{args.blue}-{args.blue_prompt}_vs_{args.red}-{args.red_prompt}"
    run_dir = make_run_dir(args, "runs_llm_vs_llm", match, map_path)
    run_game(env, agents, args, run_dir, blue, red, map_path)


if __name__ == "__main__":
    main()
