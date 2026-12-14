"""Experience pool for SEER methods (Stepwise ExperiencE Recall, arXiv:2508.15214) in microRTS.

An experience is one plan from a won game: the situation text the LLM saw, the plan it
made (its valid tasks), and the task signatures its game had used up to and including
that plan. Before every plan, a SEER agent scores the experiences of the same map against
the current situation and puts the top k into the prompt as examples:

    score = w1 * s1 + w2 * s2 + w3 * s3
    s1  state similarity: 1 - the normalized distance between state vectors (resources,
        unit counts of both sides, minerals left), in [0, 1]
    s2  task coverage (SEER's toolchain coverage): the share of the task signatures this
        game has used so far that the experience's game had also used, in [0, 1]
    s3  intent match: same side and same enemy posture (workers only, barrack, or the
        main army unit type), 0 or 1

At most one experience is recalled per game. After a won game, its plans are appended to
the player's pool, a JSONL file with one plan per line. The pool starts from the map's
few-shot examples, if any.
"""
import json
import math
import os
import re

UNIT_TYPES = ["base", "barrack", "worker", "light", "heavy", "ranged"]
# values at or above the cap count as the cap in the state vector
CAPS = {"resources": 20, "base": 2, "barrack": 2, "worker": 10, "light": 6, "heavy": 6, "ranged": 6}
MINERALS_CAP = 100
MAX_PLAN_TASKS = 20  # longer plans are cut when stored (some replies repeat a task 100+ times)


def parse_situation(text: str) -> dict:
    """The numbers in an observation text (llm_interface.obs2text, or a few-shot example):
    {"side", "minerals", "own": {"resources", <unit type>: count}, "enemy": {...}}."""
    side = re.search(r"You are in the \*\*(\w+)\*\* side", text)
    side = side.group(1).lower() if side else ""
    minerals = re.findall(r"Mineral Fields\s*\(\s*\d+\s*,\s*\d+\s*\)\s*resource:\s*(\d+)", text)
    players = {}
    parts = re.split(r"(Blue|Red)'s Resource:\s*(\d+)", text)
    for name, resources, block in zip(parts[1::3], parts[2::3], parts[3::3]):
        counts = dict(re.findall(r"^(\w+):\s*(\d+)\s*$", block, re.M))
        players[name.lower()] = {
            "resources": int(resources),
            **{unit: int(counts.get(unit, 0)) for unit in UNIT_TYPES},
        }
    empty = {"resources": 0, **{unit: 0 for unit in UNIT_TYPES}}
    enemy = "red" if side == "blue" else "blue"
    return {
        "side": side,
        "minerals": sum(int(n) for n in minerals),
        "own": players.get(side, empty),
        "enemy": players.get(enemy, empty),
    }


def state_vector(situation: dict) -> list:
    vector = [min(situation[who][key], cap) / cap for who in ("own", "enemy") for key, cap in CAPS.items()]
    return vector + [min(situation["minerals"], MINERALS_CAP) / MINERALS_CAP]


def intent(situation: dict) -> str:
    """The side and the enemy's posture, e.g. "blue|workers" or "blue|army:ranged"."""
    enemy = situation["enemy"]
    army = {unit: enemy[unit] for unit in ("light", "heavy", "ranged") if enemy[unit]}
    if army:
        posture = "army:" + max(sorted(army), key=army.get)
    elif enemy["barrack"]:
        posture = "barrack"
    elif enemy["worker"]:
        posture = "workers"
    else:
        posture = "none"
    return f"{situation['side']}|{posture}"


def signature(task: str, params) -> str:
    """What a task does, without its locations: "harvest", "produce worker", "attack worker->base"."""
    name = task.strip("[]")
    if name == "Harvest Mineral":
        return "harvest"
    if name == "Attack Enemy":
        return f"attack {params[0]}->{params[1]}"
    return f"{name.split()[0].lower()} {params[0]}"  # produce / build / deploy <type>


def signatures(tasks: list) -> set:
    return {signature(task, params) for task, params in tasks}


def _own_buildings(obs_text: str, side: str) -> set:
    """Locations of `side`'s existing buildings (base, barrack) parsed from obs_text."""
    if not side:
        return set()
    parts = re.split(r"(Blue|Red)'s Resource:\s*\d+", obs_text)
    block = next((b for name, b in zip(parts[1::2], parts[2::2]) if name.lower() == side), "")
    locations, section = set(), ""
    for line in block.splitlines():
        head = re.match(r"^(\w+):\s*\d+\s*$", line)
        if head:
            section = head.group(1)
        elif section in ("base", "barrack"):
            loc = re.match(r"^\s*-\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", line)
            if loc:
                locations.add((int(loc.group(1)), int(loc.group(2))))
    return locations


def filter_tasks(tasks: list, obs_text: str) -> list:
    """Drop tasks that are invalid in obs_text (off-map coords, non-mineral or no-base harvest,
    or building on a mineral/own building), without reordering the rest."""
    size = re.search(r"The Game map is a (\d+)x(\d+) grid", obs_text)
    bounds = (int(size.group(1)), int(size.group(2))) if size else None
    minerals = {
        (int(r), int(c))
        for r, c in re.findall(r"Mineral Fields\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", obs_text)
    }
    situation = parse_situation(obs_text)
    has_base = situation["own"]["base"] > 0
    blocked = minerals | _own_buildings(obs_text, situation["side"])

    kept = []
    for task, params in tasks:
        if task == "[Harvest Mineral]":
            loc = params
        elif task in ("[Deploy Unit]", "[Build Building]"):
            loc = params[1]
        else:
            loc = None
        if loc is not None and bounds is not None and not (0 <= loc[0] < bounds[0] and 0 <= loc[1] < bounds[1]):
            continue
        if task == "[Harvest Mineral]" and (not has_base or loc not in minerals):
            continue
        if task == "[Build Building]" and loc in blocked:
            continue
        kept.append((task, params))
    return kept


def format_plan(tasks: list, max_tasks: int = MAX_PLAN_TASKS) -> str:
    """A task list (llm_interface.parse_task) as plan text, cut to max_tasks if set."""
    def param(p):
        return f"({p[0]}, {p[1]})" if isinstance(p, tuple) else str(p)

    selected = tasks if max_tasks is None else tasks[:max_tasks]
    lines = [f"{task}({', '.join(param(p) for p in params)})" for task, params in selected]
    return "\n".join(["START OF TASK", *lines, "END OF TASK"])


def format_example(experience: dict) -> str:
    """An experience in the format of the few-shot examples."""
    return f"The Situation: \n{experience['situation'].strip()}\n\nGaming Plan:\n{experience['plan']}\n"


def with_keys(record: dict) -> dict:
    """A pool record with its recall keys: state vector, intent and signature set."""
    situation = parse_situation(record["situation"])
    return {
        **record,
        "state": state_vector(situation),
        "intent": intent(situation),
        "signature_set": set(record.get("signatures", [])),
    }


def query(obs_text: str, used: set) -> dict:
    """The recall keys of the current situation; used: the signatures this game has used."""
    return with_keys({"situation": obs_text, "signatures": sorted(used)})


def seed_records(examples: str, map_name: str) -> list:
    """The pool records of a few-shot EXAMPLES text (configs/prompts/<map>_few_shot.yaml)."""
    from llm_interface.utils import parse_task

    records = []
    for i, chunk in enumerate(examples.split("The Situation:")[1:], 1):
        before, marker, after = chunk.partition("START OF TASK")
        tasks = parse_task(marker + after, verbose=False) if marker else []
        if not tasks:
            raise ValueError(f"seed {i} of {map_name} has no valid tasks")
        lines = before.rstrip().splitlines()
        if lines and lines[-1].strip().endswith(":"):
            lines.pop()  # drop the heading before the task list, e.g. "Gaming Plan:"
        records.append({
            "game": f"seed:{map_name}:{i}",
            "map": map_name,
            "batch": 0,
            "plan_index": None,
            "situation": "\n".join(lines).strip(),
            "plan": format_plan(tasks, max_tasks=None),
            "signatures": sorted(signatures(tasks)),
        })
    return records


def recall(experiences: list, current: dict, weights, k: int) -> list:
    """The top k experiences for the current keys, at most one per game, best first:
    [(score, s1, s2, s3, experience)]."""
    if k <= 0:
        return []
    w1, w2, w3 = weights
    dims = len(current["state"])
    scored = []
    for index, exp in enumerate(experiences):
        s1 = 1 - math.dist(current["state"], exp["state"]) / math.sqrt(dims)
        used = current["signature_set"]
        s2 = len(used & exp["signature_set"]) / len(used) if used else 0.0
        s3 = float(current["intent"] == exp["intent"])
        scored.append((w1 * s1 + w2 * s2 + w3 * s3, index, s1, s2, s3, exp))
    scored.sort(key=lambda item: (-item[0], -item[1]))  # ties: the newer experience
    chosen, games = [], set()
    for score, _, s1, s2, s3, exp in scored:
        if exp["game"] in games:
            continue
        games.add(exp["game"])
        chosen.append((score, s1, s2, s3, exp))
        if len(chosen) == k:
            break
    return chosen


def _lock(f, exclusive: bool) -> None:
    try:
        import fcntl
    except ImportError:  # Windows: no lock
        return
    fcntl.flock(f, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)


class ExperiencePool:
    """One player's experiences, in a JSONL file shared by its parallel games.

    batch: the sweep batch of this game; only records from earlier batches (or without a
    batch) are loaded, so every game of a batch sees the same pool. freeze: never write.
    opponent: if given, only records of games against this opponent are loaded.
    """

    def __init__(self, path: str = None, batch: int = None, freeze: bool = False, max_size: int = 1000,
                 opponent: str = None):
        self.path, self.batch, self.freeze, self.max_size = path, batch, freeze, max_size
        self.opponent = opponent

    def load(self, map_name: str) -> list:
        """The usable records of map_name, oldest first: the newest max_size of them."""
        if not self.path or self.max_size <= 0 or not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            _lock(f, exclusive=False)
            lines = f.readlines()
        records = []
        for line in lines:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get("map") != map_name:
                continue
            if self.opponent is not None and record.get("opponent") != self.opponent:
                continue
            if self.batch is not None and record.get("batch") is not None and record["batch"] >= self.batch:
                continue
            records.append(record)
        return records[-self.max_size:]

    def add(self, records: list) -> bool:
        """Append records; False if nothing was written (frozen, no file, nothing to add)."""
        if self.freeze or not self.path or not records:
            return False
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            _lock(f, exclusive=True)
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        return True
