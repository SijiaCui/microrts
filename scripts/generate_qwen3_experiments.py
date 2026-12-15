#!/usr/bin/env python3
"""Generate standardized 8x8 experiment YAMLs for the Qwen3 scaling series."""
from pathlib import Path

MODELS = [
    ("Qwen3-0.6B", "qwen3_0.6b"),
    ("Qwen3-1.7B", "qwen3_1.7b"),
    ("Qwen3-4B", "qwen3_4b"),
    ("Qwen3-8B", "qwen3_8b"),
    ("Qwen3-14B", "qwen3_14b"),
    ("Qwen3-32B", "qwen3_32b"),
]

BOTS_5 = "[randomBiasedAI, lightRushAI, naiveMCTSAI, workerRushAI, coacAI]"
BOTS_6 = "[randomBiasedAI, lightRushAI, naiveMCTSAI, workerRushAI, coacAI, mayari]"

EXP_DIR = Path(__file__).resolve().parent.parent / "experiments"


def main() -> None:
    created = 0
    for model_name, tag in MODELS:
        model_id = f"Qwen/{model_name}"

        files = {
            f"{tag}_baselines_8x8.yaml": f"""# Prompt baselines ({model_name}) on basesWorkers8x8 against 5 core AI bots (100 games).
# Run via vLLM: SILICONFLOW_BASE_URL=http://127.0.0.1:18000/v1 FLOW_API_KEY=vllm python -m benchmark.sweep experiments/{tag}_baselines_8x8.yaml

blue:
  - {model_id}@zero_shot
  - {model_id}@few_shot
  - {model_id}@few_shot_w_tips
  - {model_id}@few_shot_w_reflect
red: {BOTS_5}
maps: [basesWorkers8x8]
rounds: 5
jobs: 5

args:
  max_steps: 2000
  tasks_update_interval: 100
  temperature: 0.7
  max_tokens: 256
""",
            f"{tag}_seer_v3_8x8.yaml": f"""# SEER v3 ({model_name}) online learning on basesWorkers8x8 (10 batches x 20 games = 200 games).

blue: [{model_id}@seer_v3]
red: {BOTS_5}
maps: [basesWorkers8x8]
rounds: 4
batches: 10
jobs: 5

args:
  max_steps: 2000
  tasks_update_interval: 100
  temperature: 0.7
  max_tokens: 256
""",
            f"{tag}_seer_hybrid_8x8.yaml": f"""# Confidence-Gated Hybrid SEER ({model_name}) online learning on basesWorkers8x8 (10 batches x 20 games = 200 games).

blue: [{model_id}@seer_hybrid]
red: {BOTS_5}
maps: [basesWorkers8x8]
rounds: 4
batches: 10
jobs: 5

args:
  max_steps: 2000
  tasks_update_interval: 100
  temperature: 0.7
  max_tokens: 256
""",
            f"{tag}_frozen_seer_v3_8x8.yaml": f"""# Frozen B10 evaluation of SEER v3 ({model_name}) on basesWorkers8x8 against 5 training bots + unseen mayari (120 games).

blue: [{model_id}@seer_v3]
red: {BOTS_6}
maps: [basesWorkers8x8]
rounds: 20
jobs: 5

args:
  max_steps: 2000
  tasks_update_interval: 100
  temperature: 0.7
  max_tokens: 256
  freeze_experience: true
  experience_dir: runs/{tag}_seer_v3_8x8/experience
""",
            f"{tag}_frozen_seer_hybrid_8x8.yaml": f"""# Frozen B10 evaluation of SEER Hybrid ({model_name}) on basesWorkers8x8 against 5 training bots + unseen mayari (120 games).

blue: [{model_id}@seer_hybrid]
red: {BOTS_6}
maps: [basesWorkers8x8]
rounds: 20
jobs: 5

args:
  max_steps: 2000
  tasks_update_interval: 100
  temperature: 0.7
  max_tokens: 256
  freeze_experience: true
  experience_dir: runs/{tag}_seer_hybrid_8x8/experience
""",
        }

        for filename, content in files.items():
            (EXP_DIR / filename).write_text(content, encoding="utf-8")
            created += 1

    print(f"Generated {created} experiment configs in {EXP_DIR}")


if __name__ == "__main__":
    main()
