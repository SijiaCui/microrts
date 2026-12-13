import numpy as np

from .utils import (
    path_planning,
    get_direction,
    manhattan_distance,
    DIRECTION_INDEX_MAPPING,
)

__all__ = [
    "TASK_DEPLOY_UNIT",
    "TASK_HARVEST_MINERAL",
    "TASK_BUILD_BUILDING",
    "TASK_PRODUCE_UNIT",
    "TASK_ATTACK_ENEMY",
    "TASK_SPACE",
    "TASK_ACTION_MAPPING",
]


TASK_DEPLOY_UNIT = "[Deploy Unit]"
TASK_HARVEST_MINERAL = "[Harvest Mineral]"
TASK_BUILD_BUILDING = "[Build Building]"
TASK_PRODUCE_UNIT = "[Produce Unit]"
TASK_ATTACK_ENEMY = "[Attack Enemy]"

TASK_SPACE = [
    TASK_DEPLOY_UNIT,
    TASK_HARVEST_MINERAL,
    TASK_BUILD_BUILDING,
    TASK_PRODUCE_UNIT,
    TASK_ATTACK_ENEMY,
]

# ====================
#        Tasks
# ====================


def task_deploy_unit(
    unit: dict,
    unit_type: str,
    tgt_loc: tuple,
    path_planner: path_planning,
    action_mask: np.ndarray,
) -> np.ndarray:
    """
    Task for moving to a location

    Args:
        unit (dict): who to do the task
        unit_type (str): type of unit to deploy
        tgt_loc (tuple): where to move
        path_planner (path_planning): to plan the path
        action_mask (np.ndarray): to indicate which actions are available, of shape [action types + params]
    """
    return move_to_loc(unit, tgt_loc, path_planner, action_mask)


def task_harvest_mineral(
    unit: dict,
    mineral_loc: tuple,
    tgt_loc: tuple,
    base_loc: tuple,
    return_loc: tuple,
    path_planner: path_planning,
    action_mask: np.ndarray,
) -> np.ndarray:
    """
    Task for harvesting minerals

    Args:
        unit (dict): who to do the task
        mineral_loc (tuple): where mineral
        tgt_loc (tuple): where to mine
        base_loc (tuple): where base
        return_loc (tuple) : where to return
        path_planner (path_planning): plans the direction of movement
        action_mask (np.ndarray): to indicate which actions are available, of shape [action types + params]
    """
    location = tuple(unit["location"])
    if tgt_loc == base_loc == return_loc:
        return noop(unit)
    if unit["resource_num"] == 0 and location != tgt_loc:
        return move_to_loc(unit, tgt_loc, path_planner, action_mask)
    if unit["resource_num"] == 0 and location == tgt_loc:
        return harvest(unit, get_direction(unit["location"], mineral_loc), action_mask)
    if unit["resource_num"] > 0 and location != return_loc:
        return move_to_loc(unit, return_loc, path_planner, action_mask)
    if unit["resource_num"] > 0 and location == return_loc:
        return deliver(unit, get_direction(unit["location"], base_loc), action_mask)


def task_build_building(
    unit: dict,
    building_type: str,
    building_loc: tuple,
    tgt_loc: tuple,
    path_planner: path_planning,
    action_mask: np.ndarray,
) -> np.ndarray:
    """
    Args:
        unit (dict): who to do the task
        building_type (str): what to build
        building_loc (tuple): where building
        tgt_loc (tuple): where to build
        path_planner (path_planning): plans the direction of movement
        action_mask (np.ndarray): to indicate which actions are available, of shape [action types + params]
    """
    location = tuple(unit["location"])
    if location != tgt_loc:
        return move_to_loc(unit, tgt_loc, path_planner, action_mask)
    if manhattan_distance(location, building_loc) != 1:
        return noop(unit)  # no free cell next to the building site
    return produce(
        unit, get_direction(location, building_loc), building_type, action_mask
    )


def task_produce_unit(
    unit: dict, produce_type: str, direction: str, action_mask: np.ndarray, **kwargs
) -> np.ndarray:
    """
    Task for producing a worker

    Args:
        unit (dict): who to do the task
        produce_type (str): what to produce, ("worker", "light", "heavy" or "ranged")
        direction (str): where to produce
        action_mask (np.ndarray): to indicate which actions are available, of shape [action types + params]
    """
    return produce(unit, direction, produce_type, action_mask)


def task_attack_enemy(
    unit: dict,
    unit_type: str,
    enemy_type: str,
    enemy_loc: tuple,
    tgt_loc: tuple,
    path_planner: path_planning,
    action_mask: np.ndarray,
) -> np.ndarray:
    """
    Task for attacking a enemy unit

    Args:
        unit (dict): who to do the task
        unit_type (str): what type of unit
        enemy_type (str): what type of enemy
        enemy_loc (tuple): where enemy
        tgt_loc (tuple): where to attack
        path_planner (path_planning): plans the direction of movement
        action_mask (np.ndarray): to indicate which actions are available, of shape [action types + params]
    """
    location = unit["location"]
    if location != tgt_loc:
        return move_to_loc(unit, tgt_loc, path_planner, action_mask)
    return attack(unit, enemy_loc, action_mask)


# ====================
#      Subtasks
# ====================


def move_to_loc(
    unit: dict, tgt_loc: tuple, path_planner: path_planning, action_mask: np.ndarray
) -> np.ndarray:
    _, direction = path_planner.get_shortest_path(tuple(unit["location"]), tgt_loc)
    if direction is None:  # already there or unreachable
        return noop(unit)
    return move(unit, direction, action_mask)


# ====================
#       Actions
# ====================

# Start of each part of a unit's action mask (78 values in all):
# action type (6), move (4), harvest (4), return (4), produce direction (4),
# produce type (7), attack target relative to the unit in a 7x7 square (49).
ACTION_TYPE_1 = 0
MOVE_DIRECT_1 = 6
HARVEST_DIRECT_1 = 10
RETURN_DIRECT_1 = 14
PRODUCE_DIRECT_1 = 18
PRODUCE_UNIT_1 = 22
ATTACK_PARAM_1 = 29

ACTION_INDEX_MAPPING = {
    "noop": 0,
    "move": 1,
    "harvest": 2,
    "return": 3,
    "produce": 4,
    "attack": 5,
}

PRODUCE_UNIT_INDEX_MAPPING = {
    "resource": 0,
    "base": 1,
    "barrack": 2,
    "worker": 3,
    "light": 4,
    "heavy": 5,
    "ranged": 6,
}


def noop(unit: dict) -> np.ndarray:
    """Return a zero vector length of 7."""
    print_action_info(unit, "noop")
    return np.zeros((7), dtype=int)


def move(unit: dict, direction: str, action_mask: np.ndarray) -> np.ndarray:
    """
    Atom action: Move

    Args:
        unit: unit to execute the action
        direction: moving direction
        action_mask: mask for **unit** action types and action parameters, of shape [action types + params]

    Return: action vector, shape of [7]
    """
    if (
        action_mask[ACTION_TYPE_1 + ACTION_INDEX_MAPPING["move"]] == 0
        or action_mask[MOVE_DIRECT_1 + DIRECTION_INDEX_MAPPING[direction]] == 0
    ):
        return noop(unit)
    action = np.zeros((7), dtype=int)
    action[0] = ACTION_INDEX_MAPPING["move"]
    action[1] = DIRECTION_INDEX_MAPPING[direction]
    print_action_info(unit, "move")
    return action


def harvest(unit: dict, direction: str, action_mask: np.ndarray) -> np.ndarray:
    """
    Atom action: Harvest

    Args:
        unit: unit to execute the action
        direction: harvesting direction
        action_mask: mask for **unit** action types and action parameters, of shape [action types + params]

    Return: action vector, shape of [7]
    """
    if (
        action_mask[ACTION_TYPE_1 + ACTION_INDEX_MAPPING["harvest"]] == 0
        or action_mask[HARVEST_DIRECT_1 + DIRECTION_INDEX_MAPPING[direction]] == 0
    ):
        return noop(unit)
    action = np.zeros((7), dtype=int)
    action[0] = ACTION_INDEX_MAPPING["harvest"]
    action[2] = DIRECTION_INDEX_MAPPING[direction]
    print_action_info(unit, "harvest")
    return action


def deliver(unit: dict, direction: str, action_mask: np.ndarray) -> np.ndarray:
    """
    Atom action: Return

    Args:
        unit: unit to execute the action
        direction: delivering direction
        action_mask: mask for **unit** action types and action parameters, of shape [action types + params]

    Return: action vector, shape of [7]
    """
    if (
        action_mask[ACTION_TYPE_1 + ACTION_INDEX_MAPPING["return"]] == 0
        or action_mask[RETURN_DIRECT_1 + DIRECTION_INDEX_MAPPING[direction]] == 0
    ):
        return noop(unit)
    action = np.zeros((7), dtype=int)
    action[0] = ACTION_INDEX_MAPPING["return"]
    action[3] = DIRECTION_INDEX_MAPPING[direction]
    print_action_info(unit, "return")
    return action


def produce(
    unit: dict, direction: str, produce_type: str, action_mask: np.ndarray
) -> np.ndarray:
    """
    Atom action: Produce

    Args:
        unit: unit to execute the action
        direction: production direction
        produce_type: type of unit to produce, 'resource', 'base', 'barrack', 'worker', 'light', 'heavy', 'ranged'
        action_mask: mask for **unit** action types and action parameters, of shape [action types + params]

    Return: action vector, shape of [7]
    """
    if (
        action_mask[ACTION_TYPE_1 + ACTION_INDEX_MAPPING["produce"]] == 0
        or action_mask[PRODUCE_DIRECT_1 + DIRECTION_INDEX_MAPPING[direction]] == 0
        or action_mask[PRODUCE_UNIT_1 + PRODUCE_UNIT_INDEX_MAPPING[produce_type]] == 0
    ):
        return noop(unit)
    action = np.zeros((7), dtype=int)
    action[0] = ACTION_INDEX_MAPPING["produce"]
    action[4] = DIRECTION_INDEX_MAPPING[direction]
    action[5] = PRODUCE_UNIT_INDEX_MAPPING[produce_type]
    print_action_info(unit, f"produce {produce_type}")
    return action


def attack(unit: dict, tgt_loc: tuple, action_mask: np.ndarray) -> np.ndarray:
    """
    Atom action: Attack

    Args:
        unit: unit to execute the action
        tgt_loc: target location for attack
        action_mask: mask for **unit** action types and action parameters, of shape [action types + params]

    Return: action vector, shape of [7]
    """
    if tgt_loc is None:
        return noop(unit)
    d_row = tgt_loc[0] - unit["location"][0]
    d_col = tgt_loc[1] - unit["location"][1]
    if max(abs(d_row), abs(d_col)) > 3:  # outside the 7x7 attack square
        return noop(unit)
    tgt_relative_loc = (d_row + 3) * 7 + (d_col + 3)
    if (
        action_mask[ACTION_TYPE_1 + ACTION_INDEX_MAPPING["attack"]] == 0
        or action_mask[ATTACK_PARAM_1 + tgt_relative_loc] == 0
    ):
        return noop(unit)
    action = np.zeros((7), dtype=int)
    action[0] = ACTION_INDEX_MAPPING["attack"]
    action[6] = tgt_relative_loc
    print_action_info(unit, f"attack {tgt_loc}")
    return action


def print_action_info(unit, action):
    if unit["action"] != "noop":
        action = unit["action"]
    print(f"{unit['type']}{tuple(unit['location'])}: {unit['task_type']}{unit['task_params']}/{action}")


# ====================
#     Func. Mapping
# ====================

TASK_ACTION_MAPPING = {
    TASK_DEPLOY_UNIT: task_deploy_unit,
    TASK_HARVEST_MINERAL: task_harvest_mineral,
    TASK_BUILD_BUILDING: task_build_building,
    TASK_PRODUCE_UNIT: task_produce_unit,
    TASK_ATTACK_ENEMY: task_attack_enemy,
}
