import os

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


def load_args():
    import yaml
    import argparse

    parser = argparse.ArgumentParser()

    # load config file to add default arguments
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "configs.yaml"
    )
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # game parameters
    parser.add_argument("--max_steps", type=int, default=int(config["max_steps"]))
    parser.add_argument(
        "--tasks_update_interval",
        type=int,
        default=int(config["tasks_update_interval"]),
    )
    parser.add_argument("--map_index", type=str, default=str(config["map_index"]))

    # llm parameters
    parser.add_argument("--blue", type=str, default=config["blue"])
    parser.add_argument("--red", type=str, default=config["red"])
    parser.add_argument(
        "--temperature", type=float, default=float(config["llm_engine_temperature"])
    )
    parser.add_argument(
        "--max_tokens", type=int, default=int(config["llm_engine_max_tokens"])
    )
    parser.add_argument("--blue_prompt", type=str, default=config["blue_prompt"])
    parser.add_argument("--red_prompt", type=str, default=config["red_prompt"])

    # video / replay parameters
    parser.add_argument("--record_video", action="store_true")
    parser.add_argument("--video_fps", type=int, default=int(config["video_fps"]))
    parser.add_argument("--video_length", type=int, default=int(config["video_length"]))
    parser.add_argument("--save_replay", action="store_true")

    # other parameters
    parser.add_argument("--debug", action="store_true")

    return parser.parse_args()
