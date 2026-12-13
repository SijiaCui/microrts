import numpy as np
from typing import Tuple
from . import utils

__all__ = ["get_json", "obs_2_text"]


def get_json(obs: Tuple[np.ndarray, np.ndarray]) -> dict:
    """Observation (planes of shape [6, height, width], resources of both players) -> dict.

    Locations are (row, col). obs_dict["blue"] / obs_dict["red"] map unit ids to units,
    plus the "resources" key; obs_dict["units"] maps every cell to its unit or {}.
    """
    UNIT_ID_INDEX = 0
    HP_INDEX = 1
    RESOURCE_INDEX = 2
    OWNER_INDEX = 3
    UNIT_TYPE_INDEX = 4
    CUR_ACTION_INDEX = 5

    ACTION_MAP = {
        "0": "noop",
        "1": "move",
        "2": "harvest",
        "3": "return",
        "4": "produce",
        "5": "attack",
    }

    UNIT_TYPE_MAP = {
        "1": "resource",
        "2": "base",
        "3": "barrack",
        "4": "worker",
        "5": "light",
        "6": "heavy",
        "7": "ranged",
    }

    OWNER_MAP = {"blue": 1, "red": 2}

    obs_json = {}

    obs, resources = obs[0], obs[1]
    obs = np.squeeze(obs)
    resources = np.squeeze(resources)
    obs_json["env"] = {}
    obs_json["env"]["height"] = obs.shape[1]
    obs_json["env"]["width"] = obs.shape[2]
    obs_json["units"] = {}
    for i in range(obs_json["env"]["height"]):
        for j in range(obs_json["env"]["width"]):
            obs_json["units"][(i, j)] = {}

    # env
    locations = np.where(obs[UNIT_TYPE_INDEX] == 1)
    locations = np.array(locations).T
    obs_json["env"]["resource"] = []
    for location in locations:
        location = tuple(location.tolist())
        d = {
            "owner": "env",
            "type": "resource",
            "location": location,
            "resource_num": int(obs[RESOURCE_INDEX][location]),
            "id": int(obs[UNIT_ID_INDEX][location]),
        }
        obs_json["env"]["resource"].append(d)
        obs_json["units"][location] = d

    # units
    for owner in OWNER_MAP.keys():
        obs_json[owner] = {}
        obs_json[owner]["resources"] = resources[OWNER_MAP[owner] - 1]
        locations = np.where(obs[OWNER_INDEX] == OWNER_MAP[owner])
        locations = np.array(locations).T
        for location in locations:
            location = tuple(location.tolist())
            unit_id = int(obs[UNIT_ID_INDEX][location])
            d = {
                "owner": owner,
                "type": UNIT_TYPE_MAP[str(obs[UNIT_TYPE_INDEX][location])],
                "location": location,
                "hp": int(obs[HP_INDEX][location]),
                "action": ACTION_MAP[str(obs[CUR_ACTION_INDEX][location])],
                "id": unit_id,
                "resource_num": int(obs[RESOURCE_INDEX][location]),
                "task_type": "[noop]",
                "task_params": (),
            }
            obs_json[owner][unit_id] = d
            obs_json["units"][location] = d
    return obs_json


CONST_MINERAL = "Mineral Fields"


def get_env_text(env_data: dict) -> str:
    text = f"The Game map is a {env_data['height']}x{env_data['width']} grid.\n"
    resources = env_data["resource"]
    text += f"Available {CONST_MINERAL}: {len(resources)}\n"
    for resource in resources:
        text += f"- {CONST_MINERAL}{resource['location']} resource: {resource['resource_num']}\n"
    text += f"You are in the **{utils.FIGHT_FOR}** side.\n"
    return text


def get_player_text(player_data: dict, player: str) -> str:
    data = {}
    data["base"] = []
    data["barrack"] = []
    data["worker"] = []
    data["light"] = []
    data["heavy"] = []
    data["ranged"] = []
    for unit in player_data.values():
        if isinstance(unit, dict):
            data[unit["type"]].append(unit)

    text = f"{player.capitalize()}'s Resource: {player_data['resources']}\n"
    text += f"{player.capitalize()}'s Units:\n"
    for unit_type, units in data.items():
        text += f"{unit_type}: {len(units)}\n"
        for unit in units:
            text += f"- {unit['location']}, action: {unit['action']}\n"
    return text


def obs_2_text(obs: Tuple[np.ndarray, np.ndarray]) -> Tuple[str, dict]:
    data = get_json(obs)
    text_env = get_env_text(data["env"])
    text_ENEMY = get_player_text(data[utils.ENEMY], utils.ENEMY)
    text_FIGHT_FOR = get_player_text(data[utils.FIGHT_FOR], utils.FIGHT_FOR)
    return text_env + "\n" + text_ENEMY + "\n" + text_FIGHT_FOR, data

