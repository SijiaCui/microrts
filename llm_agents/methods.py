"""LLM agent methods, registered by name in METHODS.

A method is a class built as Method(llm, map_name, method). The game calls
run(obs_text) every tasks_update_interval steps; it returns the LLM's reply, which
should hold a task list between START OF TASK and END OF TASK. One agent object
plays the whole game, so a method can keep memory in self. Exceptions raised by
run() are caught by the game loop. Print the prompts you send: they go to run.log.

To add a method: write a class here (or subclass PromptAgent) and add it to METHODS.
"""
import os

import yaml

import llm_interface.utils as utils
from .llm import make_llm
from .prompts import PROMPT_TEMPLATES, PROMPTS_DIR, REFLECT_TEMPLATE


class PromptAgent:
    """One LLM call per plan, with the method's template from prompts.py."""

    def __init__(self, llm, map_name: str, method: str) -> None:
        self.llm = llm
        self.template = PROMPT_TEMPLATES[method]
        self.examples = self.tips = ""
        if method != "zero_shot":
            with open(os.path.join(PROMPTS_DIR, f"{map_name}_few_shot.yaml")) as f:
                content = yaml.safe_load(f)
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


METHODS = {name: PromptAgent for name in PROMPT_TEMPLATES}
METHODS["few_shot_w_reflect"] = ReflectAgent


def make_agent(model: str, method: str, temperature: float, max_tokens: int, map_name: str):
    """The agent playing with `model` and `method` on map `map_name`."""
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    return METHODS[method](make_llm(model, temperature, max_tokens), map_name, method)
