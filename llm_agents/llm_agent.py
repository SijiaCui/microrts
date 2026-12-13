import os

import yaml
from openai import OpenAI

import llm_interface.utils as utils
from .prompts import PROMPT_TEMPLATES, REFLECT_TEMPLATE, PROMPTS_DIR


class LLMAgent:
    def __init__(self, engine, temperature, max_tokens, map_name, prompt_config) -> None:
        if prompt_config not in PROMPT_TEMPLATES:
            raise ValueError(f"Unknown prompt: {prompt_config}")
        self.llm = make_llm(engine, temperature, max_tokens)
        self.prompt_config = prompt_config
        self.examples = self.tips = ""
        if prompt_config != "zero_shot":
            with open(os.path.join(PROMPTS_DIR, f"{map_name}_few_shot.yaml")) as f:
                content = yaml.safe_load(f)
            self.examples, self.tips = content["EXAMPLES"], content["TIPS"]

    def run(self, obs: str) -> str:
        """Ask for a task plan. Errors are returned as text, so the game goes on."""
        try:
            tips = self.reflect(obs) if self.prompt_config == "few_shot_w_reflect" else self.tips
            prompt = PROMPT_TEMPLATES[self.prompt_config].format(
                examples=self.examples,
                tips=tips,
                observation=obs,
                fight_for=utils.FIGHT_FOR,
            )
            print(prompt)
            response = self.llm(prompt)
        except Exception as e:
            response = f"LLM response error: {e!r}"
        print(response)
        return response

    def reflect(self, obs: str) -> str:
        """Ask the LLM to pick the tips that fit the current situation."""
        prompt = REFLECT_TEMPLATE.format(
            examples=self.tips, observation=obs, fight_for=utils.FIGHT_FOR
        )
        response = self.llm(prompt)
        return response.split("START OF TIPS")[-1].split("END OF TIPS")[0]


class ChatLLM:
    """A model behind an OpenAI-compatible chat completions API."""

    def __init__(self, client: OpenAI, **request) -> None:
        self.client = client
        self.request = request

    def __call__(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}], **self.request
        )
        return response.choices[0].message.content


class Claude:
    def __init__(self, engine, temperature, max_tokens) -> None:
        import anthropic

        self.client = anthropic.Anthropic(
            base_url="https://api.openai-proxy.org/anthropic",
            api_key=os.getenv("OPENAI_API_KEY"),
        )
        self.request = {"model": engine, "temperature": temperature, "max_tokens": max_tokens}

    def __call__(self, prompt: str) -> str:
        response = self.client.messages.create(
            messages=[{"role": "user", "content": prompt}], **self.request
        )
        return response.content[0].text


class Gemini:
    def __init__(self, engine, temperature, max_tokens) -> None:
        import google.generativeai as genai

        genai.configure(
            api_key=os.getenv("OPENAI_API_KEY"),
            transport="rest",
            client_options={"api_endpoint": "https://api.openai-proxy.org/google"},
        )
        self.model = genai.GenerativeModel(engine)
        self.config = genai.GenerationConfig(
            max_output_tokens=max_tokens, temperature=temperature
        )

    def __call__(self, prompt: str) -> str:
        return self.model.generate_content(prompt, generation_config=self.config).text


def _key(*names: str) -> str:
    """The first of these environment variables that is set.

    Raises if none is: OpenAI(api_key=None) would send OPENAI_API_KEY to this provider.
    """
    for name in names:
        if os.getenv(name):
            return os.getenv(name)
    raise ValueError(f"Set {' or '.join(names)}")


def make_llm(engine: str, temperature: float, max_tokens: int):
    """Pick the client by the model name."""
    name = engine.lower()
    request = {"model": engine, "temperature": temperature, "max_tokens": max_tokens}
    if "qwen" in name:
        if engine == "Qwen2-72B-Instruct" and os.getenv("QWEN2_BASE"):
            client = OpenAI(base_url=os.getenv("QWEN2_BASE"), api_key=_key("QWEN2_KEY"))
        else:  # SiliconFlow
            client = OpenAI(
                base_url=os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"),
                api_key=_key("FLOW_API_KEY", "QWEN2_KEY"),
                timeout=30.0,
                max_retries=2,
            )
        if "qwen3" in name:
            request["extra_body"] = {"enable_thinking": False}
        return ChatLLM(client, **request)
    if "gpt" in name or "o1" in name:
        client = OpenAI(base_url=os.getenv("OPENAI_API_BASE"), api_key=os.getenv("OPENAI_API_KEY"))
        if "gpt" not in name:  # o1 reasoning models
            request = {"model": engine, "temperature": 1, "max_completion_tokens": 65536}
        return ChatLLM(client, **request)
    if "deepseek" in name:
        client = OpenAI(base_url="https://api.deepseek.com", api_key=_key("DEEPSEEK_API_KEY"))
        return ChatLLM(client, **request)
    if "claude" in name:
        return Claude(engine, temperature, max_tokens)
    if "gemini" in name:
        return Gemini(engine, temperature, max_tokens)
    raise ValueError(f"Unknown model: {engine}")


if __name__ == "__main__":
    # Check an API connection: python -m llm_agents.llm_agent [model]
    import sys

    model = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-8B"
    print(make_llm(model, 0.7, 256)("who are you"))
