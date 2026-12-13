import os

import yaml

PROMPTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "prompts"
)


def _load(name: str) -> dict:
    with open(os.path.join(PROMPTS_DIR, name)) as f:
        return yaml.safe_load(f)


_base = _load("base_template.yaml")
_head = _base["INSTRUCTION"] + _base["INTRODUCTION"]

# str.format templates with {examples}, {tips}, {observation} and {fight_for};
# unused arguments are ignored.
PROMPT_TEMPLATES = {
    "zero_shot": _head + _base["START"],
    "few_shot": _head + _base["EXAMPLES"] + _base["START"],
    "zero_shot_w_tips": _head + _base["START"] + _base["TIPS"],
    "few_shot_w_tips": _head + _base["EXAMPLES"] + _base["START"] + _base["TIPS"],
    # same as few_shot_w_tips, with tips the LLM picks first (see methods.ReflectAgent)
    "few_shot_w_reflect": _head + _base["EXAMPLES"] + _base["START"] + _base["TIPS"],
}

# {examples} here is the list of tips to choose from
REFLECT_TEMPLATE = _load("reflect_template.yaml")["REFLECT_TEMPLATE"]
