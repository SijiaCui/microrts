"""LLM agent methods, registered by name in METHODS.

A method is a class built as Method(llm, map_name, method). The game calls
run(obs_text) every tasks_update_interval steps; it returns the LLM's reply, which
should hold a task list between START OF TASK and END OF TASK. One agent object
plays the whole game, so a method can keep memory in self. Exceptions raised by
run() are caught by the game loop. Print the prompts you send: they go to run.log.
If the agent has end_game(won, game), the game loop calls it once the game is over.

To add a method: write a class here (or subclass PromptAgent) and add it to METHODS.
"""
import math
import os
import random

import yaml

import llm_interface.utils as utils
from llm_interface.utils import parse_task
from . import experience as exp
from .llm import make_llm
from .prompts import PROMPT_TEMPLATES, PROMPTS_DIR, REFLECT_TEMPLATE


def few_shot_path(map_name: str) -> str:
    return os.path.join(PROMPTS_DIR, f"{map_name}_few_shot.yaml")


def load_few_shot(map_name: str) -> dict:
    """EXAMPLES and TIPS of configs/prompts/<map_name>_few_shot.yaml."""
    with open(few_shot_path(map_name)) as f:
        return yaml.safe_load(f)


class PromptAgent:
    """One LLM call per plan, with the method's template from prompts.py.

    options are runner settings that some methods use (see SeerAgent); others ignore them.
    """

    def __init__(self, llm, map_name: str, method: str, **options) -> None:
        self.llm = llm
        self.template = PROMPT_TEMPLATES[method]
        self.examples = self.tips = ""
        if method != "zero_shot":
            content = load_few_shot(map_name)
            self.examples, self.tips = content["EXAMPLES"], content["TIPS"]

    def run(self, obs_text: str) -> str:
        prompt = self.template.format(
            examples=self.examples,
            tips=self.choose_tips(obs_text),
            observation=obs_text,
            fight_for=utils.FIGHT_FOR,
        )
        print(prompt)
        return self.llm(prompt)

    def choose_tips(self, obs_text: str) -> str:
        return self.tips


class ReflectAgent(PromptAgent):
    """few_shot_w_tips, with the tips the LLM first picks for the current situation."""

    def choose_tips(self, obs_text: str) -> str:
        prompt = REFLECT_TEMPLATE.format(
            examples=self.tips, observation=obs_text, fight_for=utils.FIGHT_FOR
        )
        response = self.llm(prompt)
        return response.split("START OF TIPS")[-1].split("END OF TIPS")[0]


class SeerAgent:
    """SEER: before every plan, recall the top_k most relevant plans of past won games
    from the player's experience pool and use them as the examples (llm_agents/experience.py).

    The pool starts from the map's few-shot examples, if any, and grows by the plans of
    every won game. With no experience yet, the prompt has no examples (as zero_shot).
    Variants:
    - seer / seer_w_tips / seer_opp: baseline 3-term SEER (recency tie-break).
    - seer_v2: adds plan deduplication, faster-win tie-break, same-side filter,
      pool deduplication, and spatial state/rush-aware intent.
    - seer_fb / seer_opp_fb: seer_v2 plus per-game outcome feedback (wins and losses)
      weighted as a 4th score term `u` (hierarchical smoothed empirical win rate).
    - seer_eb / seer_opp_eb: seer_fb with Empirical-Bayes base-rate prior `p0` and
      tighter feedback weight (0.35, 0.25, 0.25, 0.15) to avoid churn on low-win-rate maps.
    - seer_v3 / seer_opp_v3: exact-plan Empirical-Bayes LCB utility (p0, m=3, mu - std),
      similarity-gated utility (s1^2 * u), opening-menu signature diversity, and enemy_advance
      spatial rush feature.
    - seer_v3_k1 / seer_v3_copy: seer_v3 with top_k=1 (isolates single-example focus) or
      direct top-1 copy (0 LLM calls) using the same EB-LCB scoring.
    - seer_hybrid: seer_v3_k1 plus confidence-gated direct top-1 execution (0 LLM calls when
      non-seed s1>=0.90, s3=1, n>=2, u>=max(0.25, p0-0.05), with 25% online exploration rate
      and 100% direct exploitation when frozen).
    - seer_v4 / seer_hybrid_v2: phase-scoped (opening vs midgame) utility and s3 alignment
      eliminating mid-game credit contamination of step-0 openings; seer_hybrid_v2 also adds
      an anti-stall guard that falls back to the LLM if a direct-copied plan repeats without
      advancing game state (s1_prev >= 0.95).
    - seer_fb_k1 / seer_fb_copy: causal ablation variants of seer_fb (top_k=1 menu size, or
      direct top-1 plan copy without calling the LLM when recalled is non-empty).
    options: experience_path (the pool's JSONL file; None keeps nothing), batch (recall
    only experience of earlier sweep batches), freeze (never add to the pool), opponent
    (the opponent's player label).
    """

    top_k = 4
    weights = (1 / 3, 1 / 3, 1 / 3)  # s1 state similarity, s2 task coverage, s3 intent match
    fb_weights = (0.30, 0.25, 0.25, 0.20)  # s1, s2, s3, u (empirical win rate)
    eb_weights = (0.35, 0.25, 0.25, 0.15)  # s1, s2, s3, u (Empirical-Bayes calibrated)

    def __init__(self, llm, map_name: str, method: str, experience_path: str = None,
                 batch: int = None, freeze: bool = False, opponent: str = None, **options) -> None:
        self.llm = llm
        self.map_name = map_name
        self.opponent = opponent
        same_opponent = method.startswith("seer_opp")
        with_tips = method.endswith("_w_tips")
        base = method[:-7] if with_tips else method
        self.copy_top1 = base in ("seer_fb_copy", "seer_v3_copy")
        self.hybrid = base in ("seer_hybrid", "seer_hybrid_v2")
        self.phase_scoped = base in ("seer_v4", "seer_hybrid_v2")
        self.anti_stall = base == "seer_hybrid_v2"
        self.top_k = 1 if base in ("seer_fb_k1", "seer_v3_k1", "seer_v3_copy", "seer_hybrid", "seer_hybrid_v2") else self.top_k
        self.eb = base.endswith("_eb")
        self.lcb = base in ("seer_v3", "seer_opp_v3", "seer_v3_k1", "seer_v3_copy", "seer_hybrid", "seer_v4", "seer_hybrid_v2")
        self.v2 = base in (
            "seer_v2", "seer_fb", "seer_opp_fb", "seer_eb", "seer_opp_eb",
            "seer_v3", "seer_opp_v3", "seer_v3_k1", "seer_v3_copy", "seer_hybrid",
            "seer_v4", "seer_hybrid_v2", "seer_fb_k1", "seer_fb_copy",
        )
        self.use_feedback = base.endswith(("_fb", "_eb", "_v3", "_v4")) or base in (
            "seer_fb_k1", "seer_fb_copy", "seer_v3_k1", "seer_v3_copy", "seer_hybrid", "seer_hybrid_v2",
        )
        self.weights = self.eb_weights if self.eb else self.fb_weights if self.use_feedback else self.weights
        self.template = PROMPT_TEMPLATES["few_shot_w_tips" if with_tips else "few_shot"]
        self.empty_template = PROMPT_TEMPLATES["zero_shot_w_tips" if with_tips else "zero_shot"]
        few_shot = load_few_shot(map_name) if with_tips or os.path.exists(few_shot_path(map_name)) else {}
        self.tips = few_shot.get("TIPS", "")
        self.pool = exp.ExperiencePool(experience_path, batch, freeze, opponent=opponent if same_opponent else None)
        seeds = exp.seed_records(few_shot["EXAMPLES"], map_name) if few_shot.get("EXAMPLES") else []
        stored = self.pool.load(map_name, dedup=self.v2)
        self.experiences = [exp.with_keys(record, spatial=self.v2, advance=self.lcb) for record in seeds + stored]
        outcomes = self.pool.load_outcomes(map_name) if self.use_feedback else []
        self.p0 = (sum(1 for o in outcomes if o.get("won")) + 1.0) / (len(outcomes) + 2.0)
        if self.use_feedback:
            exp.apply_utility(
                self.experiences, outcomes, spatial=self.v2,
                empirical_prior=self.eb, lcb=self.lcb, advance=self.lcb,
                phase_scoped=self.phase_scoped,
            )
        self.pool_info = (
            f"Experience pool: {len(seeds)} seed + {len(stored)} stored plans"
            + (f" + {len(outcomes)} outcomes" if self.use_feedback else "")
            + f" of {map_name}"
            + (f" against {opponent}" if same_opponent else "")
            + (f" from batches before {batch}" if batch is not None else "")
            + f" ({experience_path or 'not saved'})"
        )
        self.plans = 0  # plans made in this game
        self.history = []  # this game's plans with tasks, as pool records
        self.step_outcomes = []  # situation and plan of each plan with tasks (feedback methods)
        self.used = set()  # the task signatures this game has used
        self._last_direct_plan = None
        self._last_state = None

    def run(self, obs_text: str) -> str:
        plan_index = self.plans
        self.plans += 1
        if not plan_index:
            print(self.pool_info)
        current = exp.query(obs_text, self.used, spatial=self.v2, advance=self.lcb)
        recalled = exp.recall(
            self.experiences,
            current,
            self.weights,
            self.top_k,
            dedup_plan=self.v2,
            filter_side=self.v2,
            prefer_fast=self.v2,
            gate_utility=self.lcb,
            diverse_opening=self.lcb,
            phase_scoped=self.phase_scoped,
        )
        if self.use_feedback:
            w1, w2, w3, w4 = self.weights
            u_label = "s1^2*u" if self.lcb else "u"
            print(f"Recalled {len(recalled)} experiences (score = {w1:.2f}*s1 + {w2:.2f}*s2 + {w3:.2f}*s3 + {w4:.2f}*{u_label}):")
            for score, s1, s2, s3, e in recalled:
                print(f"- {score:.3f} = {s1:.2f} / {s2:.2f} / {s3:.0f} / {e.get('utility', 0.5):.2f} | {e['game']} plan {e['plan_index']}")
        else:
            print(f"Recalled {len(recalled)} experiences (score = s1 state + s2 tasks + s3 intent, / 3):")
            for score, s1, s2, s3, e in recalled:
                print(f"- {score:.3f} = {s1:.2f} + {s2:.2f} + {s3:.0f} | {e['game']} plan {e['plan_index']}")
        template = self.template if recalled else self.empty_template
        prompt = template.format(
            examples="\n".join(exp.format_example(e) for *_, e in recalled),
            tips=self.tips,
            observation=obs_text,
            fight_for=utils.FIGHT_FOR,
        )
        direct_copy = self.copy_top1 and bool(recalled)
        if self.hybrid and recalled:
            _, top_s1, _, top_s3, top_e = recalled[0]
            confident = (
                not top_e["game"].startswith("seed:")
                and top_s1 >= 0.90
                and top_s3 >= 1.0
                and top_e.get("utility_n", 0) >= 2
                and top_e.get("utility", 0.0) >= max(0.25, self.p0 - 0.05)
            )
            if (
                confident
                and self.anti_stall
                and self._last_direct_plan == top_e.get("plan_hash")
                and self._last_state is not None
            ):
                s1_prev = 1.0 - math.dist(current["state"], self._last_state) / math.sqrt(len(current["state"]))
                if s1_prev >= 0.95:
                    confident = False
                    print(f"Hybrid gate: anti-stall fallback to LLM (s1_prev={s1_prev:.2f})")
            if confident and (self.pool.freeze or random.random() >= 0.25):
                direct_copy = True
                print(
                    f"Hybrid gate: direct copy (s1={top_s1:.2f}, u={top_e.get('utility', 0.0):.2f}, "
                    f"n={top_e.get('utility_n', 0)}, p0={self.p0:.2f})"
                )
        print(prompt)
        if direct_copy:
            self._last_direct_plan = recalled[0][4].get("plan_hash")
            self._last_state = current["state"]
            response = recalled[0][4]["plan"]
        else:
            self._last_direct_plan = None
            self._last_state = None
            response = self.llm(prompt)
        tasks = exp.filter_tasks(parse_task(response, verbose=False), obs_text)[: exp.MAX_PLAN_TASKS]
        plan_sigs = exp.signatures(tasks)
        self.used |= plan_sigs
        if tasks:
            plan_text = exp.format_plan(tasks, max_tasks=None)
            self.history.append({
                "map": self.map_name,
                "opponent": self.opponent,
                "batch": self.pool.batch,
                "plan_index": plan_index,
                "situation": obs_text,
                "plan": plan_text,
                "signatures": sorted(self.used),
            })
            if self.use_feedback:  # raw text: apply_utility recomputes the keys and counts each once per game
                self.step_outcomes.append({"situation": obs_text, "plan": plan_text})
        return response

    def end_game(self, won: bool, game: str, end_step: int = None) -> None:
        """Add this game's plans (if won) and outcome feedback (for *_fb methods) to the pool."""
        exp_records = (
            [{"game": game, **({"end_step": end_step} if end_step is not None else {}), **r} for r in self.history]
            if won
            else []
        )
        outcome_records = (
            [{
                "type": "outcome",
                "game": game,
                "map": self.map_name,
                "opponent": self.opponent,
                "batch": self.pool.batch,
                "won": won,
                "end_step": end_step,
                "steps": self.step_outcomes,
            }]
            if self.use_feedback and self.step_outcomes
            else []
        )
        to_add = exp_records + outcome_records
        if to_add and self.pool.add(to_add):
            if exp_records:
                suffix = " + 1 outcome" if outcome_records else ""
                print(f"Experience: added {len(exp_records)} plans{suffix} of this won game to {self.pool.path}")
            else:
                print(f"Experience: recorded loss outcome ({len(self.step_outcomes)} plans) to {self.pool.path}")
        else:
            reason = "pool frozen or not saved" if to_add else "not won" if not won else "no plans"
            print(f"Experience: pool unchanged ({reason})")


METHODS = {name: PromptAgent for name in PROMPT_TEMPLATES}
METHODS["few_shot_w_reflect"] = ReflectAgent
for _name in (
    "seer", "seer_w_tips", "seer_opp", "seer_v2",
    "seer_fb", "seer_fb_w_tips", "seer_opp_fb",
    "seer_eb", "seer_opp_eb",
    "seer_v3", "seer_opp_v3", "seer_v3_k1", "seer_v3_copy", "seer_hybrid",
    "seer_v4", "seer_hybrid_v2",
    "seer_fb_k1", "seer_fb_copy",
):
    METHODS[_name] = SeerAgent


def make_agent(model: str, method: str, temperature: float, max_tokens: int, map_name: str, **options):
    """The agent playing with `model` and `method` on map `map_name`.

    options: runner settings for the method, e.g. the experience pool of SEER methods.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    return METHODS[method](make_llm(model, temperature, max_tokens), map_name, method, **options)
