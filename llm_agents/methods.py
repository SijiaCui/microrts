"""LLM agent methods, registered by name in METHODS.

A method is a class built as Method(llm, map_name, method). The game calls
run(obs_text) every tasks_update_interval steps; it returns the LLM's reply, which
should hold a task list between START OF TASK and END OF TASK. One agent object
plays the whole game, so a method can keep memory in self. Exceptions raised by
run() are caught by the game loop. Print the prompts you send: they go to run.log.
If the agent has end_game(won, game), the game loop calls it once the game is over.

To add a method: write a class here (or subclass PromptAgent) and add it to METHODS.
"""
import os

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
    seer_w_tips also adds the map's tips. seer_opp recalls only the plans of games against
    the current opponent (and the seeds). options: experience_path (the pool's JSONL file;
    None keeps nothing), batch (recall only experience of earlier sweep batches), freeze
    (never add to the pool), opponent (the opponent's player label).
    """

    top_k = 4
    weights = (1 / 3, 1 / 3, 1 / 3)  # s1 state similarity, s2 task coverage, s3 intent match

    def __init__(self, llm, map_name: str, method: str, experience_path: str = None,
                 batch: int = None, freeze: bool = False, opponent: str = None, **options) -> None:
        self.llm = llm
        self.map_name = map_name
        self.opponent = opponent
        same_opponent = method.startswith("seer_opp")
        with_tips = method.endswith("_w_tips")
        self.template = PROMPT_TEMPLATES["few_shot_w_tips" if with_tips else "few_shot"]
        self.empty_template = PROMPT_TEMPLATES["zero_shot_w_tips" if with_tips else "zero_shot"]
        few_shot = load_few_shot(map_name) if with_tips or os.path.exists(few_shot_path(map_name)) else {}
        self.tips = few_shot.get("TIPS", "")
        self.pool = exp.ExperiencePool(experience_path, batch, freeze, opponent=opponent if same_opponent else None)
        seeds = exp.seed_records(few_shot["EXAMPLES"], map_name) if few_shot.get("EXAMPLES") else []
        stored = self.pool.load(map_name)
        self.experiences = [exp.with_keys(record) for record in seeds + stored]
        self.pool_info = (
            f"Experience pool: {len(seeds)} seed + {len(stored)} stored plans of {map_name}"
            + (f" against {opponent}" if same_opponent else "")
            + (f" from batches before {batch}" if batch is not None else "")
            + f" ({experience_path or 'not saved'})"
        )
        self.plans = 0  # plans made in this game
        self.history = []  # this game's plans with tasks, as pool records
        self.used = set()  # the task signatures this game has used

    def run(self, obs_text: str) -> str:
        plan_index = self.plans
        self.plans += 1
        if not plan_index:
            print(self.pool_info)
        recalled = exp.recall(self.experiences, exp.query(obs_text, self.used), self.weights, self.top_k)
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
        print(prompt)
        response = self.llm(prompt)
        tasks = exp.filter_tasks(parse_task(response, verbose=False), obs_text)[: exp.MAX_PLAN_TASKS]
        self.used |= exp.signatures(tasks)
        if tasks:
            self.history.append({
                "map": self.map_name,
                "opponent": self.opponent,
                "batch": self.pool.batch,
                "plan_index": plan_index,
                "situation": obs_text,
                "plan": exp.format_plan(tasks, max_tasks=None),
                "signatures": sorted(self.used),
            })
        return response

    def end_game(self, won: bool, game: str) -> None:
        """Add this game's plans to the pool if it was won."""
        records = [{"game": game, **record} for record in self.history]
        if won and self.pool.add(records):
            print(f"Experience: added {len(records)} plans of this won game to {self.pool.path}")
        else:
            reason = "not won" if not won else "pool frozen or not saved" if records else "no plans"
            print(f"Experience: pool unchanged ({reason})")


METHODS = {name: PromptAgent for name in PROMPT_TEMPLATES}
METHODS["few_shot_w_reflect"] = ReflectAgent
METHODS["seer"] = METHODS["seer_w_tips"] = METHODS["seer_opp"] = SeerAgent


def make_agent(model: str, method: str, temperature: float, max_tokens: int, map_name: str, **options):
    """The agent playing with `model` and `method` on map `map_name`.

    options: runner settings for the method, e.g. the experience pool of SEER methods.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    return METHODS[method](make_llm(model, temperature, max_tokens), map_name, method, **options)
