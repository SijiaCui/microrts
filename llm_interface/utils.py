import ast
import re
from collections import deque
from typing import List, Optional, Tuple


# The side the interface currently plays. Read it as `utils.FIGHT_FOR` at call time.
FIGHT_FOR = "blue"
ENEMY = "red"


def switch_fight_for(fight_for):
    global FIGHT_FOR, ENEMY
    FIGHT_FOR, ENEMY = ("blue", "red") if fight_for == "blue" else ("red", "blue")


DIRECTION_INDEX_MAPPING = {"north": 0, "east": 1, "south": 2, "west": 3}

UNIT_DAMAGE_MAPPING = {"worker": 1, "light": 2, "heavy": 4, "ranged": 1}

UNIT_RANGE_MAPPING = {"worker": 1, "light": 1, "heavy": 1, "ranged": 3}

BUILDING_SPACE = ["base", "barrack"]
ALL_UNIT_SPACE = ["worker", "light", "heavy", "ranged", "base", "barrack"]


def manhattan_distance(l1, l2) -> int:
    return abs(l1[0] - l2[0]) + abs(l1[1] - l2[1])


def get_direction(location, tgt_loc) -> str:
    """Direction from location towards tgt_loc; rows (north/south) take precedence."""
    if tgt_loc[0] > location[0]:
        return "south"
    if tgt_loc[0] < location[0]:
        return "north"
    if tgt_loc[1] > location[1]:
        return "east"
    if tgt_loc[1] < location[1]:
        return "west"
    return "stay"


class path_planning:
    """BFS on the map; valid_map[row][col] == 1 means the cell is free."""

    def __init__(self, valid_map: List[List[int]]) -> None:
        self.height = len(valid_map)
        self.width = len(valid_map[0])
        self.valid_map = valid_map

    def _get_neighbors_with_directions(
        self, pos: Tuple[int, int]
    ) -> List[Tuple[str, Tuple[int, int]]]:
        neighbors = []
        for dir_name, (dr, dc) in (
            ("north", (-1, 0)),
            ("east", (0, 1)),
            ("south", (1, 0)),
            ("west", (0, -1)),
        ):
            row, col = pos[0] + dr, pos[1] + dc
            if 0 <= row < self.height and 0 <= col < self.width:
                neighbors.append((dir_name, (row, col)))
        return neighbors

    def get_shortest_path(
        self, location: Tuple[int, int], tg_location: Tuple[int, int]
    ) -> Tuple[Optional[int], Optional[str]]:
        """
        Returns:
            int: path length, None if unreachable (the target cell itself may be occupied)
            str: direction of the first step, None if unreachable or already there
        """
        if location == tg_location:
            return 0, None

        visited = {location}
        queue = deque([(location, 0, None)])  # position, path_length, first_direction
        while queue:
            pos, dist, first_dir = queue.popleft()
            for dir_name, neighbor in self._get_neighbors_with_directions(pos):
                if neighbor == tg_location:
                    return dist + 1, first_dir or dir_name
                if neighbor not in visited and self.valid_map[neighbor[0]][neighbor[1]] == 1:
                    visited.add(neighbor)
                    queue.append((neighbor, dist + 1, first_dir or dir_name))
        return None, None

    def get_path_nearest(
        self, location: Tuple[int, int], targets: List[Tuple[int, int]]
    ) -> Optional[Tuple[int, int]]:
        """The target reachable with the shortest path, None if none is reachable."""
        target_set = set(targets)
        visited = {location}
        queue = deque([location])
        while queue:
            pos = queue.popleft()
            if pos in target_set:
                return pos
            for _, neighbor in self._get_neighbors_with_directions(pos):
                if neighbor not in visited and (
                    self.valid_map[neighbor[0]][neighbor[1]] == 1 or neighbor in target_set
                ):
                    visited.add(neighbor)
                    queue.append(neighbor)
        return None

    def get_manhattan_nearest(self, location: tuple, targets: List[tuple]) -> tuple:
        return min(targets, key=lambda target: manhattan_distance(location, target))

    def get_locs_with_dist_to_tgt(self, tgt_loc: tuple, dist: int) -> List[tuple]:
        return [
            (i, j)
            for i in range(self.height)
            for j in range(self.width)
            if manhattan_distance(tgt_loc, (i, j)) <= dist
        ]


# ====================
#   Task Bookkeeping
# ====================


def parse_task(text: str, verbose: bool = True) -> list:
    """Extract the valid (task, params) pairs between START OF TASK and END OF TASK.

    Lines that are not a valid task are skipped. Returns [] if there is no task list.
    verbose prints the parsed tasks (to run.log).
    """
    from .task2actions import TASK_SPACE

    tasks = []
    if isinstance(text, str) and "START OF TASK" in text:
        text = text.split("START OF TASK")[1].split("END OF TASK")[0]
        for line in text.splitlines():
            task = line[line.find("[") : line.find("]") + 1]
            param_beg, param_end = line.find("("), line.rfind(")")
            if task not in TASK_SPACE or param_beg == -1 or param_end < param_beg:
                continue
            params = re.sub(r"[\"']", "", line[param_beg : param_end + 1])
            params = re.sub(r"\b([a-zA-Z_]+)\b", r"'\1'", params)  # quote the words
            try:
                params = ast.literal_eval(params)
                valid = params_valid(task, params)
            except Exception:  # not a Python literal, or e.g. a list where a name belongs
                continue
            if valid:
                tasks.append((task, params))
    if verbose:
        print("Parsed Tasks from LLM's Respond:")
        for task, params in tasks:
            print(task, params)
    return tasks


def _is_loc(value) -> bool:
    return (
        isinstance(value, tuple)
        and len(value) == 2
        and all(type(v) is int for v in value)
    )


def params_valid(task, params) -> bool:
    from .task2actions import (
        TASK_DEPLOY_UNIT,
        TASK_HARVEST_MINERAL,
        TASK_BUILD_BUILDING,
        TASK_PRODUCE_UNIT,
        TASK_ATTACK_ENEMY,
    )

    if not (isinstance(params, tuple) and len(params) == 2):
        return False
    first, second = params
    if task == TASK_HARVEST_MINERAL:
        return _is_loc(params)
    if task == TASK_DEPLOY_UNIT:
        return first in UNIT_DAMAGE_MAPPING and _is_loc(second)
    if task == TASK_BUILD_BUILDING:
        return first in BUILDING_SPACE and _is_loc(second)
    if task == TASK_PRODUCE_UNIT:
        return first in UNIT_DAMAGE_MAPPING and second in DIRECTION_INDEX_MAPPING
    if task == TASK_ATTACK_ENEMY:
        return first in UNIT_DAMAGE_MAPPING and second in ALL_UNIT_SPACE
    return False


def update_situation(situation, obs_dict):
    """Count each side's units by type.

    Returns (new_situation, old_situation); old is the given situation, or new if None.
    """
    new_situation = {
        side: {
            unit_type: sum(
                isinstance(unit, dict) and unit["type"] == unit_type
                for unit in obs_dict[side].values()
            )
            for unit_type in ALL_UNIT_SPACE
        }
        for side in ("blue", "red")
    }
    return new_situation, situation if situation is not None else new_situation


def update_tasks(tasks: List[Tuple], situation, obs_dict):
    """Drop finished tasks, then check the rest. Returns (tasks, new_situation).

    A produce/build task is finished when we have one more unit of its type, and an
    attack task when the enemy has one fewer unit of the target type.
    """
    from .task2actions import TASK_BUILD_BUILDING, TASK_PRODUCE_UNIT, TASK_ATTACK_ENEMY

    new, old = update_situation(situation, obs_dict)
    tasks = list(tasks)
    for unit_type in ALL_UNIT_SPACE:
        for task_types, param_index, finished in (
            (
                (TASK_PRODUCE_UNIT, TASK_BUILD_BUILDING),
                0,
                new[FIGHT_FOR][unit_type] - old[FIGHT_FOR][unit_type],
            ),
            ((TASK_ATTACK_ENEMY,), 1, old[ENEMY][unit_type] - new[ENEMY][unit_type]),
        ):
            for task in tasks[:]:
                if finished <= 0:
                    break
                if task[0] in task_types and task[1][param_index] == unit_type:
                    print(f"Completed task: {task[0]}{task[1]}")
                    tasks.remove(task)
                    finished -= 1
    return check_task(tasks, obs_dict, old), new


def check_task(tasks, obs_dict, situation):
    """Drop tasks that can't be done and move attacks on buildings the enemy lacks to the end."""
    from .task2actions import (
        TASK_HARVEST_MINERAL,
        TASK_ATTACK_ENEMY,
        TASK_DEPLOY_UNIT,
        TASK_BUILD_BUILDING,
    )

    num_worker_with_resource = sum(
        isinstance(unit, dict) and unit["type"] == "worker" and unit["resource_num"] > 0
        for unit in obs_dict[FIGHT_FOR].values()
    )
    has_base = situation[FIGHT_FOR]["base"] > 0

    checked, deferred = [], []
    for task in tasks:
        name, params = task
        if name == TASK_HARVEST_MINERAL:
            loc = params
        elif name in (TASK_DEPLOY_UNIT, TASK_BUILD_BUILDING):
            loc = params[1]
        else:
            loc = None
        if loc is not None and loc not in obs_dict["units"]:
            continue  # off the map
        if name == TASK_HARVEST_MINERAL:
            target = obs_dict["units"][loc]
            is_mine = bool(target) and target["type"] == "resource"
            if not has_base or not (num_worker_with_resource > 0 or is_mine):
                continue
            num_worker_with_resource -= 1
        if (
            name == TASK_ATTACK_ENEMY
            and params[1] in BUILDING_SPACE
            and situation[ENEMY][params[1]] <= 0
        ):
            deferred.append(task)
            continue
        checked.append(task)
    return checked + deferred
