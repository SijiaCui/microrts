"""AI bot (blue) vs AI bot (red), e.g. --blue coacAI --red workerRushAI"""
import sys

import numpy as np

from benchmark.utils import AI_MAPPING, CHOSEN_MAPS, load_args, make_run_dir, run_game
from gym_microrts.envs.plap_vec_env import MicroRTSBotPLAPVecEnv


def main():
    args = load_args()
    if args.blue not in AI_MAPPING or args.red not in AI_MAPPING:
        sys.exit(f"aibot_vs_aibot: --blue and --red must be AI bots: {', '.join(AI_MAPPING)}")
    map_path = CHOSEN_MAPS[args.map_index]

    env = MicroRTSBotPLAPVecEnv(
        ai1s=[AI_MAPPING[args.blue]],
        ai2s=[AI_MAPPING[args.red]],
        max_steps=args.max_steps,
        map_paths=[map_path],
        reward_weight=np.array([10, 0, 0, 0, 0, 0]),
    )
    run_dir = make_run_dir(args, "runs_rule_vs_rule", f"{args.blue}_vs_{args.red}", map_path)
    run_game(env, {}, args, run_dir, args.blue, args.red, map_path)


if __name__ == "__main__":
    main()
