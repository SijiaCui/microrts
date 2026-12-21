"""The data behind the experiment reports.

games(runs):   every game of the formal experiments (a runs/<exp> folder with an
               experiments/<exp>.yaml), from each side's point of view, read from results.csv.
plan_calls(runs, exp): every LLM plan call of the SEER games of one experiment, parsed from
               run.log (what was recalled, the situation, the reply), cached under
               <out>/.cache because the logs are large.
"""
import csv
import gzip
import json
import lzma
import math
import os
import re
from bisect import bisect_right
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from benchmark.metric import METRICS
from benchmark.pack_runs import LOGS_ARCHIVE, decode_log_record_text, iter_packed_logs

MAP_SHORT = {
    "basesWorkers8x8": "8x8",
    "basesWorkers16x16": "16x16",
    "melee8x8Mixed6": "melee6",
    "basesWorkers4x4": "4x4",
}
MAP_ORDER = ["8x8", "16x16", "melee6", "4x4"]
BOTS5 = ["randomBiasedAI", "lightRushAI", "naiveMCTSAI", "workerRushAI", "coacAI"]
BOT_SHORT = {
    "randomBiasedAI": "randB",
    "lightRushAI": "light",
    "naiveMCTSAI": "naive",
    "workerRushAI": "workR",
    "coacAI": "coac",
    "mayari": "mayari",
}
PROMPT_METHODS = [
    "zero_shot", "zero_shot_w_tips", "few_shot", "few_shot_w_tips",
    "zero_shot+think", "zero_shot_w_tips+think", "few_shot+think", "few_shot_w_tips+think",
]
SEER_METHODS = [
    "seer", "seer_w_tips", "seer_opp", "seer_v2", "seer_fb", "seer_fb_w_tips", "seer_opp_fb",
    "seer_fb+think", "seer_eb", "seer_opp_eb",
]
METHOD_ORDER = PROMPT_METHODS + SEER_METHODS
# experiments that test a frozen pool instead of growing one
GENERALIZATION = ["frozen_seer_fb_8x8", "llm_vs_llm_8x8"]


def method_of(player: str) -> str:
    """"Qwen-Qwen3-8B+think@seer_fb" -> "seer_fb+think"; a bot keeps its name."""
    if "@" not in player:
        return player
    model, method = player.split("@", 1)
    return method + ("+think" if "+think" in model else "")


def formal_experiments(runs: str, root: str = ".") -> list:
    """The runs/<exp> folders that have a results.csv and an experiments/<exp>.yaml config."""
    names = []
    for name in sorted(os.listdir(runs)):
        if os.path.exists(os.path.join(runs, name, "results.csv")) and os.path.exists(
            os.path.join(root, "experiments", f"{name}.yaml")
        ):
            names.append(name)
    return names


def read_rows(runs: str, experiment: str) -> list:
    """The results.csv rows of one experiment, with numbers as numbers."""
    rows = []
    with open(os.path.join(runs, experiment, "results.csv")) as f:
        for row in csv.DictReader(f):
            for key, value in row.items():
                if key in ("point", "end_step", "llm_errors") or key.startswith(("blue_", "red_")):
                    row[key] = int(value)
            batch = row.get("batch")
            row["batch"] = int(batch) if batch not in (None, "", "None") else None
            row["round"] = int(row["round"])
            row["run_dir"] = os.path.join(runs, experiment, row["match"], f"{row['map']}_{row['round']}")
            rows.append(row)
    return rows


def games(runs: str = "runs", root: str = ".") -> list:
    """Each formal game from both sides (mirror games left out): one dict per side."""
    out = []
    for experiment in formal_experiments(runs, root):
        for row in read_rows(runs, experiment):
            if row["blue"] == row["red"]:
                continue
            blue_score = (row["point"] + 1) / 2
            for side, enemy, score in (("blue", "red", blue_score), ("red", "blue", 1 - blue_score)):
                out.append({
                    "experiment": experiment,
                    "player": row[side],
                    "method": method_of(row[side]),
                    "opponent": method_of(row[enemy]),
                    "side": side,
                    "map": MAP_SHORT.get(row["map"], row["map"]),
                    "batch": row["batch"],
                    "round": row["round"],
                    "run_dir": row["run_dir"],
                    "score": score,
                    "end_step": row["end_step"],
                    "llm_errors": row["llm_errors"],
                    **{name: row[f"{side}_{name}"] for name in METRICS},
                    **{f"enemy_{name}": row[f"{enemy}_{name}"] for name in METRICS},
                })
    return out


def llm_games(all_games: list) -> list:
    return [g for g in all_games if "@" in g["player"]]


# ---------------------------------------------------------------- statistics


def mean_score(gs) -> float:
    return sum(g["score"] for g in gs) / len(gs) if gs else float("nan")


def wilson(score: float, n: int, z: float = 1.96) -> tuple:
    """95% Wilson interval of a score (draws count half) over n games."""
    if n == 0:
        return float("nan"), float("nan")
    center = (score + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(score * (1 - score) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - half), min(1.0, center + half)


def summary(gs) -> dict:
    """n, W/D/L, score and its Wilson interval."""
    n = len(gs)
    s = mean_score(gs)
    lo, hi = wilson(s, n)
    return {
        "n": n,
        "w": sum(g["score"] == 1 for g in gs),
        "d": sum(g["score"] == 0.5 for g in gs),
        "l": sum(g["score"] == 0 for g in gs),
        "score": s,
        "lo": lo,
        "hi": hi,
    }


def bootstrap_diff(a, b, reps: int = 10000, seed: int = 0) -> tuple:
    """mean(b) - mean(a) of two score lists and its 95% bootstrap interval."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    da = rng.choice(a, (reps, len(a))).mean(1)
    db = rng.choice(b, (reps, len(b))).mean(1)
    diff = db - da
    return b.mean() - a.mean(), float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


def permutation_trend(batches, scores, reps: int = 10000, seed: int = 0) -> tuple:
    """Least-squares slope of score on batch (per batch) and its two-sided permutation p-value."""
    rng = np.random.default_rng(seed)
    x = np.asarray(batches, float)
    y = np.asarray(scores, float)
    xc = x - x.mean()
    slope = float(xc @ (y - y.mean()) / (xc @ xc))
    perm = np.array([xc @ (p - p.mean()) for p in (rng.permutation(y) for _ in range(reps))]) / (xc @ xc)
    p = float((np.abs(perm) >= abs(slope) - 1e-12).mean())
    return slope, p


# ---------------------------------------------------------------- SEER plan calls (run.log)

STEP_RE = re.compile(r"^-{20} step-(\d+) -{20}$", re.M)
RECALLED_RE = re.compile(r"^Recalled (\d+) experiences[^\n]*\n", re.M)
RECALL_LINE_RE = re.compile(
    r"^- ([\d.]+) = ([\d.]+) [/+] ([\d.]+) [/+] (\d)(?: / ([\d.]+))? \| (.+) plan (\S+)$"
)
POOL_RE = re.compile(r"^Experience pool: (\d+) seed \+ (\d+) stored plans(?: \+ (\d+) outcomes)?", re.M)
SITUATION_MARK = "Here is the description of the **current situation**:"
SITUATION_END = "\nIf you have zero resources"
REPLY_MARK = "without including any additional content."
REPLY_END = "Parsed Tasks from LLM's Respond:"


def normalized_plan(text: str, situation: str = None) -> str:
    """A plan as the SEER pool stores it: valid tasks (filtered by the situation if given), at
    most 20, one per line. "" if it has no task."""
    from llm_agents import experience as exp
    from llm_interface.utils import parse_task

    tasks = parse_task(text, verbose=False)
    if situation is not None:
        tasks = exp.filter_tasks(tasks, situation)
    tasks = tasks[: exp.MAX_PLAN_TASKS]
    return exp.format_plan(tasks, max_tasks=None) if tasks else ""


def parse_log_text(text: str) -> dict:
    """The plan calls parsed from one SEER game's run.log text."""
    from llm_agents import experience as exp
    from llm_interface.utils import parse_task

    steps = [(m.start(), int(m.group(1))) for m in STEP_RE.finditer(text)]
    step_pos = [p for p, _ in steps]
    pool = POOL_RE.search(text)
    calls = []
    for rm in RECALLED_RE.finditer(text):
        i = rm.end()
        recalled = []
        while text.startswith("- ", i):
            j = text.find("\n", i)
            m = RECALL_LINE_RE.match(text[i:j])
            if m:
                score, s1, s2, s3, u, src, plan = m.groups()
                recalled.append([float(score), float(s1), float(s2), int(s3),
                                 float(u) if u is not None else None, src,
                                 None if plan == "None" else int(plan)])
            i = j + 1
        sit_start = text.find(SITUATION_MARK, i)
        sit_end = text.find(SITUATION_END, sit_start)
        situation = text[sit_start + len(SITUATION_MARK):sit_end].strip() if sit_start != -1 else ""
        reply_start = text.find(REPLY_MARK, sit_end)
        reply_end = text.find(REPLY_END, reply_start)
        reply = text[reply_start + len(REPLY_MARK):reply_end] if reply_start != -1 and reply_end != -1 else ""
        k = bisect_right(step_pos, rm.start()) - 1
        sit = exp.parse_situation(situation)
        plan = normalized_plan(reply, situation)
        calls.append({
            "step": steps[k][1] if k >= 0 else 0,
            "recalled": recalled,
            "side": sit["side"],
            "enemy_dist": sit["enemy_dist"],
            "own_dist": sit["own_dist"],
            "intent": exp.intent(sit, spatial=False),
            "intent_spatial": exp.intent(sit, spatial=True),
            "enemy_workers": sit["enemy"]["worker"],
            "plan": plan,
            "plan_sigs": sorted(exp.signatures(parse_task(plan, verbose=False))) if plan else [],
            "llm_error": "LLM response error" in reply,
        })
    return {
        "pool": [int(g) if g is not None else None for g in pool.groups()] if pool else None,
        "calls": calls,
    }


def parse_log(path: str) -> dict:
    """The plan calls of one SEER game's run.log."""
    with open(path, errors="replace") as f:
        text = f.read()
    return parse_log_text(text)


def _parse_one(path):
    return path, parse_log(path)


def _parse_packed_item(item):
    run_dir, enc, payload = item
    return run_dir, parse_log_text(decode_log_record_text({"enc": enc, "log": payload}))


def plan_calls(runs: str, experiment: str, cache_dir: str, refresh: bool = False, jobs: int = 8) -> dict:
    """{run_dir: {"pool": [seed, stored, outcomes], "calls": [...]}} of one experiment."""
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, f"calls_{experiment}.json.gz")
    if os.path.exists(cache) and not refresh:
        with gzip.open(cache, "rt") as f:
            return json.load(f)
    exp_dir = os.path.join(runs, experiment)
    out = {}
    # 1) Read packed logs.jsonl.xz if present
    if os.path.exists(os.path.join(exp_dir, LOGS_ARCHIVE)):
        items = [
            (os.path.join(runs, experiment, rec["match"], rec["run"]), rec.get("enc", "rle1"), rec["log"])
            for rec in iter_packed_logs(exp_dir)
        ]
        if jobs > 1 and len(items) > 1:
            with Pool(jobs) as pool:
                out.update(dict(pool.map(_parse_packed_item, items, chunksize=4)))
        else:
            out.update(dict(map(_parse_packed_item, items)))
    # 2) Read any unpacked run.log files (overriding/extending packed entries)
    paths = sorted(
        os.path.join(exp_dir, match, run, "run.log")
        for match in os.listdir(exp_dir)
        if "_vs_" in match and os.path.isdir(os.path.join(exp_dir, match))
        for run in os.listdir(os.path.join(exp_dir, match))
        if os.path.exists(os.path.join(exp_dir, match, run, "run.log"))
    )
    if paths:
        if jobs > 1 and len(paths) > 1:
            with Pool(jobs) as pool:
                parsed = dict(pool.map(_parse_one, paths, chunksize=4))
        else:
            parsed = dict(map(_parse_one, paths))
        out.update({os.path.dirname(path): value for path, value in parsed.items()})
    with gzip.open(cache, "wt") as f:
        json.dump(out, f)
    return out


def pool_records(runs: str, experiment: str) -> list:
    """The records of an experiment's experience pool(s), experiences and outcomes."""
    records = []
    folder = os.path.join(runs, experiment, "experience")
    if not os.path.isdir(folder):
        return records
    # Deduplicate by stem so foo.jsonl and foo.jsonl.xz are never double-counted
    chosen = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith(".jsonl"):
            chosen[name] = os.path.join(folder, name)
        elif name.endswith(".jsonl.xz"):
            chosen.setdefault(name[:-3], os.path.join(folder, name))
        elif name.endswith(".jsonl.gz"):
            chosen.setdefault(name[:-3], os.path.join(folder, name))
    for _, path in sorted(chosen.items()):
        opener = (
            lzma.open if path.endswith(".xz")
            else gzip.open if path.endswith(".gz")
            else open
        )
        with opener(path, "rt", encoding="utf-8") as f:
            records += [json.loads(line) for line in f if line.strip()]
    return records


def plan_lookup(runs: str, experiment: str, map_name: str) -> dict:
    """{(game, plan_index): normalized plan} of an experiment's pool plus the map's seeds."""
    from llm_agents import experience as exp
    from llm_agents.methods import few_shot_path, load_few_shot

    lookup = {}
    for record in pool_records(runs, experiment):
        if record.get("type") != "outcome" and "plan" in record:
            lookup[(record["game"], record.get("plan_index"))] = normalized_plan(record["plan"])
    if os.path.exists(few_shot_path(map_name)):
        examples = load_few_shot(map_name).get("EXAMPLES")
        if examples:
            for record in exp.seed_records(examples, map_name):
                lookup[(record["game"], None)] = normalized_plan(record["plan"])
    return lookup


def by(gs, *keys) -> dict:
    """Group games by one or more keys."""
    out = defaultdict(list)
    for g in gs:
        out[tuple(g[k] for k in keys) if len(keys) > 1 else g[keys[0]]].append(g)
    return out
