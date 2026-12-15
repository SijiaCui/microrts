"""Selections shared by the reports: the methods of each map and their reference baselines."""
from benchmark.analysis.data import (
    BOTS5, GENERALIZATION, MAP_ORDER, METHOD_ORDER, PROMPT_METHODS, SEER_METHODS, by, llm_games,
)


def main_llm_games(all_games):
    """LLM games of the growing-pool and prompt experiments (not the generalization tests)."""
    return [g for g in llm_games(all_games) if g["experiment"] not in GENERALIZATION]


def entries(all_games, map_name):
    """[(method, kind, games)] of one map in METHOD_ORDER; kind is "prompt" or "seer"."""
    groups = by([g for g in main_llm_games(all_games) if g["map"] == map_name], "method")
    out = []
    for method in METHOD_ORDER:
        if method in groups:
            out.append((method, "seer" if method in SEER_METHODS else "prompt", groups[method]))
    return out


def maps_present(all_games):
    present = {g["map"] for g in main_llm_games(all_games)}
    return [m for m in MAP_ORDER if m in present]


def reference_kind(method):
    """Which zero-experience prompt a SEER method starts from (an empty pool means only the seeds)."""
    if method.endswith("+think"):
        return "think"
    if "w_tips" in method:
        return "tips"
    return "plain"


def zero_experience(all_games, map_name, kind="plain"):
    """Games played with no experience on a map: the matching prompt baseline plus batch 1 of
    the SEER runs whose pool then held only the map's seeds (or nothing, on seedless maps)."""
    seeded = map_name in ("8x8", "16x16")
    base = {
        "plain": "few_shot" if seeded else "zero_shot",
        "tips": "few_shot_w_tips",
        "think": "few_shot+think" if seeded else "zero_shot+think",
    }[kind]
    out = []
    for g in main_llm_games(all_games):
        if g["map"] != map_name:
            continue
        if g["method"] == base:
            out.append(g)
        elif g["method"] in SEER_METHODS and g["batch"] == 1 and reference_kind(g["method"]) == kind:
            out.append(g)
    return base, out


__all__ = ["entries", "maps_present", "zero_experience", "reference_kind", "main_llm_games",
           "BOTS5", "PROMPT_METHODS", "SEER_METHODS"]
