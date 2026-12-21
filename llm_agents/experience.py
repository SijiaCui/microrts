"""Experience pool for SEER methods (Stepwise ExperiencE Recall, arXiv:2508.15214) in microRTS.

An experience is one plan from a won game: the situation text the LLM saw, the plan it
made (its valid tasks), and the task signatures its game had used up to and including
that plan. Before every plan, a SEER agent scores the experiences of the same map against
the current situation and puts the top k into the prompt as examples:

    score = w1 * s1 + w2 * s2 + w3 * s3 [+ w4 * u]
    s1  state similarity: 1 - the normalized distance between state vectors (resources,
        unit counts of both sides, minerals left; v2 adds spatial distances), in [0, 1]
    s2  task coverage (SEER's toolchain coverage): the share of the task signatures this
        game has used so far that the experience's game had also used, in [0, 1]
    s3  intent match: same side and same enemy posture (workers, rush in v2, barrack,
        or the main army unit type), 0 or 1
    u   empirical win rate (feedback methods only): smoothed win rate of past games
        that executed the same (intent, plan) / (intent, plan signatures), in (0, 1)

At most one experience is recalled per game (and per unique plan in v2/fb). After a won
game, its plans are appended to the player's pool, a JSONL file with one record per line.
Feedback methods also append one outcome record per game (wins and losses) with the
situation and plan of each step. The pool starts from the map's few-shot examples, if any.

Records keep raw text, and the keys of s1, s3 and u are recomputed from it on load, so
changing parse_situation, state_vector or intent (e.g. RUSH_DIST) needs no pool migration.
Two things are stored as computed: an experience's `signatures` (its game's task
signatures so far, used by s2), and the keys of outcome steps written before steps kept
their text. Changing signature() makes those stale.
"""
import gzip
import hashlib
import json
import lzma
import math
import os
import re
from collections import defaultdict

UNIT_TYPES = ["base", "barrack", "worker", "light", "heavy", "ranged"]
MOBILE_TYPES = ("worker", "light", "heavy", "ranged")
# values at or above the cap count as the cap in the state vector
CAPS = {"resources": 20, "base": 2, "barrack": 2, "worker": 10, "light": 6, "heavy": 6, "ranged": 6}
MINERALS_CAP = 100
RUSH_DIST = 0.30  # normalized Manhattan distance to own base below which enemy workers count as a rush
MAX_PLAN_TASKS = 20  # longer plans are cut when stored (some replies repeat a task 100+ times)


def _parse_locs(block: str) -> dict:
    """Unit locations grouped by unit type inside one player's obs_text block."""
    locs = {unit: [] for unit in UNIT_TYPES}
    section = ""
    for line in block.splitlines():
        head = re.match(r"^(\w+):\s*\d+\s*$", line)
        if head:
            section = head.group(1)
        elif section in locs:
            loc = re.match(r"^\s*-\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", line)
            if loc:
                locs[section].append((int(loc.group(1)), int(loc.group(2))))
    return locs


def _min_dist(sources: list, targets: list, scale: int) -> float:
    if not sources or not targets or scale <= 0:
        return 1.0
    best = min(abs(r1 - r2) + abs(c1 - c2) for r1, c1 in sources for r2, c2 in targets)
    return min(best / scale, 1.0)


def _max_dist(sources: list, targets: list, scale: int) -> float:
    """Maximum over sources of distance to the nearest target, normalized by scale."""
    if not sources or not targets or scale <= 0:
        return 0.0
    best = max(min(abs(r1 - r2) + abs(c1 - c2) for r2, c2 in targets) for r1, c1 in sources)
    return min(best / scale, 1.0)


def parse_situation(text: str) -> dict:
    """The numbers in an observation text (llm_interface.obs2text, or a few-shot example):
    {"side", "minerals", "own", "enemy", "enemy_dist", "own_dist", "enemy_advance"}."""
    size = re.search(r"The Game map is a (\d+)x(\d+) grid", text)
    scale = int(size.group(1)) + int(size.group(2)) if size else 16
    side = re.search(r"You are in the \*\*(\w+)\*\* side", text)
    side = side.group(1).lower() if side else ""
    minerals = re.findall(r"Mineral Fields\s*\(\s*\d+\s*,\s*\d+\s*\)\s*resource:\s*(\d+)", text)
    players, player_locs = {}, {}
    parts = re.split(r"(Blue|Red)'s Resource:\s*(\d+)", text)
    for name, resources, block in zip(parts[1::3], parts[2::3], parts[3::3]):
        counts = dict(re.findall(r"^(\w+):\s*(\d+)\s*$", block, re.M))
        key = name.lower()
        players[key] = {
            "resources": int(resources),
            **{unit: int(counts.get(unit, 0)) for unit in UNIT_TYPES},
        }
        player_locs[key] = _parse_locs(block)
    empty = {"resources": 0, **{unit: 0 for unit in UNIT_TYPES}}
    empty_locs = {unit: [] for unit in UNIT_TYPES}
    enemy = "red" if side == "blue" else "blue"
    own_l = player_locs.get(side, empty_locs)
    enemy_l = player_locs.get(enemy, empty_locs)
    own_all = [loc for unit in UNIT_TYPES for loc in own_l[unit]]
    enemy_all = [loc for unit in UNIT_TYPES for loc in enemy_l[unit]]
    own_mobile = [loc for unit in MOBILE_TYPES for loc in own_l[unit]] or own_all
    enemy_mobile = [loc for unit in MOBILE_TYPES for loc in enemy_l[unit]] or enemy_all
    return {
        "side": side,
        "minerals": sum(int(n) for n in minerals),
        "own": players.get(side, empty),
        "enemy": players.get(enemy, empty),
        "enemy_dist": _min_dist(enemy_mobile, own_l["base"] or own_all, scale),
        "own_dist": _min_dist(own_mobile, enemy_l["base"] or enemy_all, scale),
        "enemy_advance": _max_dist(enemy_mobile, enemy_l["base"], scale),
    }


def state_vector(situation: dict, spatial: bool = False, advance: bool = False) -> list:
    vector = [min(situation[who][key], cap) / cap for who in ("own", "enemy") for key, cap in CAPS.items()]
    vector.append(min(situation["minerals"], MINERALS_CAP) / MINERALS_CAP)
    if spatial:
        vector += [situation["enemy_dist"], situation["own_dist"]]
    if advance:
        vector.append(situation["enemy_advance"])
    return vector


def intent(situation: dict, spatial: bool = False, advance: bool = False) -> str:
    """The side and the enemy's posture, e.g. "blue|workers", "blue|rush" (spatial), or "blue|army:ranged"."""
    enemy = situation["enemy"]
    army = {unit: enemy[unit] for unit in ("light", "heavy", "ranged") if enemy[unit]}
    if army:
        posture = "army:" + max(sorted(army), key=army.get)
    elif enemy["barrack"]:
        posture = "barrack"
    elif enemy["worker"]:
        is_rush = spatial and (
            situation["enemy_dist"] <= RUSH_DIST
            or (advance and situation["enemy_dist"] <= 0.45 and situation["enemy_advance"] >= 0.30)
        )
        posture = "rush" if is_rush else "workers"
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
    locs = _parse_locs(block)
    return set(locs["base"]) | set(locs["barrack"])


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


def plan_hash(plan: str) -> str:
    """Short stable identifier of a canonical plan string."""
    return hashlib.sha1(plan.encode("utf-8")).hexdigest()[:12]


def plan_signatures(plan: str) -> tuple:
    """Sorted unique task signatures contained in a single plan."""
    from llm_interface.utils import parse_task

    return tuple(sorted(signatures(parse_task(plan, verbose=False))))


def with_keys(record: dict, spatial: bool = False, advance: bool = False) -> dict:
    """A pool record with its recall keys: side, state vector, intent and signature set."""
    situation = parse_situation(record["situation"])
    keyed = {
        **record,
        "side": situation["side"],
        "state": state_vector(situation, spatial=spatial, advance=advance),
        "intent": intent(situation, spatial=spatial, advance=advance),
        "signature_set": set(record.get("signatures", [])),
    }
    if "plan" in record:
        keyed["plan_hash"] = plan_hash(record["plan"])
        keyed["plan_sigs"] = plan_signatures(record["plan"])
    return keyed


def query(obs_text: str, used: set, spatial: bool = False, advance: bool = False) -> dict:
    """The recall keys of the current situation; used: the signatures this game has used."""
    return with_keys({"situation": obs_text, "signatures": sorted(used)}, spatial=spatial, advance=advance)


def step_keys(step: dict, spatial: bool = False, advance: bool = False) -> tuple:
    """(intent, plan_hash, plan_sigs) of an outcome step, keyed as with_keys keys an experience.

    A step holds the situation and plan text, so its keys are recomputed with the current code
    and always agree with the experiences'. Steps written before that hold only the keys of
    their time (intent, plan_hash, sigs), which are used as stored.
    """
    if "situation" in step and "plan" in step:
        situation = parse_situation(step["situation"])
        return intent(situation, spatial=spatial, advance=advance), plan_hash(step["plan"]), plan_signatures(step["plan"])
    return step["intent"], step["plan_hash"], tuple(step["sigs"])


def apply_utility(experiences: list, outcomes: list, spatial: bool = False,
                  empirical_prior: bool = False, lcb: bool = False, advance: bool = False,
                  phase_scoped: bool = False) -> None:
    """Attach smoothed empirical win-rate `utility` in [0, 1) to each experience from past outcomes.

    Each outcome game contributes at most once per (intent, [is_opening,] plan_hash) and per
    (intent, plan_sigs).
    - Default (`seer_fb`): hierarchical Beta smoothing with p0=0.5, m=2.
    - `empirical_prior=True` (`seer_eb`): base-rate prior p0=(W+1)/(N+2), m=10.
    - `lcb=True` (`seer_v3`): exact-plan Empirical-Bayes Lower Confidence Bound (p0, m=3,
      u = max(0, mu - sqrt(mu*(1-mu)/(n+m+1)))), preventing winner's-curse selection bias and
      signature-backoff hijacking while preserving fast adaptation on multi-win discoveries.
    - `phase_scoped=True` (`seer_v4` / `seer_hybrid_v2`): separates step-0 opening utility from
      mid-game utility so plans successful in mid-game cannot inflate step-0 opening scores.
    """
    plan_stats = defaultdict(lambda: [0, 0])  # (intent, [is_opening,] plan_hash) -> [wins, games]
    sig_stats = defaultdict(lambda: [0, 0])   # (intent, plan_sigs) -> [wins, games]
    total_wins = 0
    for outcome in outcomes:
        won = 1 if outcome.get("won") else 0
        total_wins += won
        seen_plans, seen_sigs = set(), set()
        for step_idx, step in enumerate(outcome.get("steps", [])):
            step_intent, step_hash, step_sigs = step_keys(step, spatial=spatial, advance=advance)
            key_p = (step_intent, step_idx == 0, step_hash) if phase_scoped else (step_intent, step_hash)
            key_s = (step_intent, step_sigs)
            if key_p not in seen_plans:
                seen_plans.add(key_p)
                plan_stats[key_p][0] += won
                plan_stats[key_p][1] += 1
            if key_s not in seen_sigs:
                seen_sigs.add(key_s)
                sig_stats[key_s][0] += won
                sig_stats[key_s][1] += 1
    p0 = (total_wins + 1.0) / (len(outcomes) + 2.0) if (empirical_prior or lcb) else 0.5
    if lcb:
        prior_m = 3.0
        for exp in experiences:
            key_p = (
                (exp["intent"], exp.get("plan_index") == 0, exp.get("plan_hash", ""))
                if phase_scoped
                else (exp["intent"], exp.get("plan_hash", ""))
            )
            w_p, n_p = plan_stats.get(key_p, (0, 0))
            mu = (w_p + prior_m * p0) / (n_p + prior_m)
            std = math.sqrt(mu * (1.0 - mu) / (n_p + prior_m + 1.0))
            exp["utility"] = max(0.0, mu - std)
            exp["utility_n"] = n_p
        return
    prior_m = 10.0 if empirical_prior else 2.0
    for exp in experiences:
        key_p = (
            (exp["intent"], exp.get("plan_index") == 0, exp.get("plan_hash", ""))
            if phase_scoped
            else (exp["intent"], exp.get("plan_hash", ""))
        )
        w_p, n_p = plan_stats.get(key_p, (0, 0))
        w_s, n_s = sig_stats.get((exp["intent"], exp.get("plan_sigs", ())), (0, 0))
        # leave-one-plan-out signature prior so plan's own games are not double-counted
        other_w, other_n = max(w_s - w_p, 0), max(n_s - n_p, 0)
        p_sig = (other_w + prior_m * p0) / (other_n + prior_m)
        exp["utility"] = (w_p + prior_m * p_sig) / (n_p + prior_m)
        exp["utility_n"] = n_p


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


def recall(experiences: list, current: dict, weights, k: int,
           dedup_plan: bool = False, filter_side: bool = False, prefer_fast: bool = False,
           gate_utility: bool = False, diverse_opening: bool = False,
           phase_scoped: bool = False) -> list:
    """The top k experiences for the current keys, at most one per game, best first:
    [(score, s1, s2, s3, experience)].

    weights may be (w1, w2, w3) or (w1, w2, w3, w4) where w4 weights experience["utility"].
    dedup_plan keeps at most one experience per unique plan string.
    filter_side restricts non-seed experiences to current["side"].
    prefer_fast breaks score ties by shorter end_step before recency.
    gate_utility multiplies the utility term by s1^2 so mismatched states cannot hijack top-1.
    diverse_opening ensures the opening-step (empty signature_set) menu prioritizes distinct plan_sigs.
    phase_scoped requires opening/midgame phase alignment in s3 for non-seed experiences.
    """
    if k <= 0:
        return []
    if len(weights) == 4:
        w1, w2, w3, w4 = weights
    else:
        w1, w2, w3 = weights
        w4 = 0.0
    dims = len(current["state"])
    current_opening = not current["signature_set"]
    scored = []
    for index, exp in enumerate(experiences):
        is_seed = exp["game"].startswith("seed:")
        if filter_side and not is_seed and exp["side"] != current["side"]:
            continue
        s1 = 1 - math.dist(current["state"], exp["state"]) / math.sqrt(dims)
        used = current["signature_set"]
        s2 = len(used & exp["signature_set"]) / len(used) if used else 0.0
        phase_ok = (not phase_scoped) or is_seed or ((exp.get("plan_index") == 0) == current_opening)
        s3 = float(current["intent"] == exp["intent"] and phase_ok)
        u = exp.get("utility", 0.5)
        u_term = (s1 * s1 * u) if gate_utility else u
        score = w1 * s1 + w2 * s2 + w3 * s3 + w4 * u_term
        scored.append((score, index, s1, s2, s3, exp))
    if prefer_fast:
        scored.sort(key=lambda item: (
            -round(item[0], 9),
            item[5]["end_step"] if item[5].get("end_step") is not None else 10**9,
            -item[1],
        ))
    else:
        scored.sort(key=lambda item: (-item[0], -item[1]))  # ties: the newer experience
    chosen, games, plans, seen_sigs = [], set(), set(), set()
    opening = diverse_opening and not current["signature_set"]
    passes = (True, False) if opening else (False,)
    for require_new_sig in passes:
        for score, _, s1, s2, s3, exp in scored:
            if exp["game"] in games:
                continue
            if dedup_plan and exp["plan"] in plans:
                continue
            if require_new_sig and exp.get("plan_sigs") in seen_sigs:
                continue
            games.add(exp["game"])
            if dedup_plan:
                plans.add(exp["plan"])
            if require_new_sig:
                seen_sigs.add(exp.get("plan_sigs"))
            chosen.append((score, s1, s2, s3, exp))
            if len(chosen) == k:
                return chosen
    return chosen


def _lock(f, exclusive: bool) -> None:
    try:
        import fcntl
    except ImportError:  # Windows: no lock
        return
    fcntl.flock(f, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)


def _resolve_pool_read_path(path: str):
    """Resolve an experience pool path transparently across .jsonl, .jsonl.xz, and .jsonl.gz."""
    if not path:
        return None
    if os.path.exists(path):
        return path
    for ext in (".xz", ".gz"):
        if not path.endswith(ext) and os.path.exists(path + ext):
            return path + ext
    for ext in (".xz", ".gz"):
        if path.endswith(ext) and os.path.exists(path[: -len(ext)]):
            return path[: -len(ext)]
    return None


def _read_pool_lines(resolved_path: str) -> list:
    """Read lines from a plain, .xz, or .gz experience pool file under a shared lock."""
    if resolved_path.endswith(".xz"):
        with open(resolved_path, "rb") as raw_f:
            _lock(raw_f, exclusive=False)
            with lzma.open(raw_f, "rt", encoding="utf-8") as f:
                return f.readlines()
    if resolved_path.endswith(".gz"):
        with open(resolved_path, "rb") as raw_f:
            _lock(raw_f, exclusive=False)
            with gzip.open(raw_f, "rt", encoding="utf-8") as f:
                return f.readlines()
    with open(resolved_path, encoding="utf-8") as f:
        _lock(f, exclusive=False)
        return f.readlines()


class ExperiencePool:
    """One player's experiences, in a JSONL (or packed JSONL.XZ) file shared by parallel games.

    batch: the sweep batch of this game; only records from earlier batches (or without a
    batch) are loaded, so every game of a batch sees the same pool. freeze: never write.
    opponent: if given, only records of games against this opponent are loaded.
    """

    def __init__(self, path: str = None, batch: int = None, freeze: bool = False, max_size: int = 1000,
                 opponent: str = None):
        self.path, self.batch, self.freeze, self.max_size = path, batch, freeze, max_size
        self.opponent = opponent

    def _read_matching(self, map_name: str) -> list:
        resolved = _resolve_pool_read_path(self.path)
        if not resolved:
            return []
        lines = _read_pool_lines(resolved)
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
        return records

    def load(self, map_name: str, dedup: bool = False) -> list:
        """The usable experience records of map_name, oldest first: the newest max_size of them.

        dedup collapses identical (situation, plan) pairs to the fastest (then newest) copy
        before capping to max_size, preventing duplicate weak-opponent wins from crowding out the pool.
        """
        if self.max_size <= 0:
            return []
        records = [r for r in self._read_matching(map_name) if r.get("type") != "outcome"]
        if dedup:
            best = {}
            for idx, r in enumerate(records):
                key = (r.get("situation", ""), r.get("plan", ""))
                step = r["end_step"] if r.get("end_step") is not None else 10**9
                prev = best.get(key)
                if prev is None or step <= prev[0]:
                    best[key] = (step, idx, r)
            records = [r for _, _, r in sorted(best.values(), key=lambda item: item[1])]
        return records[-self.max_size:]

    def load_outcomes(self, map_name: str) -> list:
        """The usable per-game outcome feedback records of map_name."""
        return [r for r in self._read_matching(map_name) if r.get("type") == "outcome"]

    def add(self, records: list) -> bool:
        """Append records; False if nothing was written (frozen, no file, nothing to add).

        If the pool was previously packed to .jsonl.xz/.jsonl.gz, transparently materializes
        the uncompressed .jsonl under a lock before appending so parallel sweeps stay O(1).
        """
        if self.freeze or not self.path or not records:
            return False
        target = self.path
        for ext in (".xz", ".gz"):
            if target.endswith(ext):
                target = target[: -len(ext)]
                break
        os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
        # Materialize packed archive if appending to an already-packed experiment
        if not os.path.exists(target):
            for ext, opener in ((".xz", lzma.open), (".gz", gzip.open)):
                packed = target + ext
                if os.path.exists(packed):
                    lock_path = target + ".unpack.lock"
                    with open(lock_path, "a") as lf:
                        _lock(lf, exclusive=True)
                        if not os.path.exists(target) and os.path.exists(packed):
                            with opener(packed, "rb") as src:
                                data = src.read()
                            tmp = f"{target}.tmp.{os.getpid()}"
                            with open(tmp, "wb") as dst:
                                dst.write(data)
                            os.replace(tmp, target)
                            os.remove(packed)
                    try:
                        os.remove(lock_path)
                    except OSError:
                        pass
                    break
        with open(target, "a", encoding="utf-8") as f:
            _lock(f, exclusive=True)
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        return True
