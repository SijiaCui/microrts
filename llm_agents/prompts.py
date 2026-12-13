import os
import yaml


class PromptTemplate:
    def __init__(self, input_variables, template: str) -> None:
        self.input_variables = input_variables
        self.template = template

    def format(self, **kwargs) -> str:
        return self.template.format(**kwargs)

PROMPTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs", "prompts"
)

with open(os.path.join(PROMPTS_DIR, "base_template.yaml")) as f:
    base_template = yaml.safe_load(f)

INSTRUCTION = base_template["INSTRUCTION"]
INTRODUCTION = base_template["INTRODUCTION"]
EXAMPLES = base_template["EXAMPLES"]
TIPS = base_template["TIPS"]
OPPONENT = base_template["OPPONENT"]
START = base_template["START"]

zero_shot_prompt = PromptTemplate(
    input_variables=["observation", "fight_for"],
    template=INSTRUCTION + INTRODUCTION + START,
)

few_shot_prompt = PromptTemplate(
    input_variables=["examples", "observation", "fight_for"],
    template=INSTRUCTION + INTRODUCTION + EXAMPLES + START,
)

zero_shot_w_tips = PromptTemplate(
    input_variables=["tips", "observation", "fight_for"],
    template=INSTRUCTION + INTRODUCTION + START + TIPS,
)

few_shot_w_tips = PromptTemplate(
    input_variables=["examples", "tips", "observation", "fight_for"],
    template=INSTRUCTION + INTRODUCTION + EXAMPLES + START + TIPS,
)

prompt_w_opponent = PromptTemplate(
    input_variables=["examples", "opponent", "observation", "fight_for"],
    template=INSTRUCTION + INTRODUCTION + EXAMPLES + OPPONENT + START,
)

with open(os.path.join(PROMPTS_DIR, "reflect_template.yaml")) as f:
    reflect_template = yaml.safe_load(f)

REFLECT_TEMPLATE = reflect_template["REFLECT_TEMPLATE"]
reflect_prompt = PromptTemplate(
    input_variables=["examples", "observation", "fight_for"], template=REFLECT_TEMPLATE
)
