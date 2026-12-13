# microRTS

The basic microRTS environment from [play-urts](https://github.com/SijiaCui/play-urts) (PLAP), used as the base for an LLM-agent RTS benchmark.

This repository is based on [microRTS](https://github.com/Farama-Foundation/MicroRTS) and [microRTS-Py v0.6.1](https://github.com/Farama-Foundation/MicroRTS-Py/tree/v0.6.1).

## 🕹️ Get Started

Prerequisites:

- Python 3.9+
- [uv](https://docs.astral.sh/uv/) (or `pip`)
- Java 8+ (e.g. on macOS: `brew install openjdk@17`)
- FFmpeg (optional, only for `--record_video`)

```bash
# Create a virtual environment and install minimal core dependencies
# (numpy, JPype1, gymnasium, PyYAML, openai).
uv sync

# Optional extras for Anthropic / Gemini SDKs or video recording:
# uv sync --extra all-llm
# uv sync --extra video

# Compile Java microRTS into gym_microrts/microrts/microrts.jar.
# The environments also auto-build this when `microrts.jar` is missing.
bash build.sh
```

### 🤖 AI bot vs AI bot

```python
import numpy as np
from gym_microrts import microrts_ai
from gym_microrts.envs.plap_vec_env import MicroRTSBotPLAPVecEnv

env = MicroRTSBotPLAPVecEnv(
    ai1s=[microrts_ai.coacAI],  # blue
    ai2s=[microrts_ai.workerRushAI],  # red
    max_steps=2000,
    map_paths=["maps/16x16/basesWorkers16x16.xml"],
    reward_weight=np.array([10, 0, 0, 0, 0, 0]),
)
obs = env.reset()
for step in range(2000):
    obs, reward, done, info = env.step(np.zeros((16 * 16, 7)))  # bots ignore these actions
    if done[0]:
        break
env.close()
```

To control a player yourself (e.g. with an LLM agent), use `MicroRTSGridModePLAPVecEnv` with `num_selfplay_envs=0, num_bot_envs=1`, and pass one action per map cell to `env.step`; `env.get_action_mask()` gives the valid actions.

Rendering (`env.render()`) and video recording need a display; set `DISPLAY` (or use `xvfb-run` on a headless server).

## 🗣️ LLM Interface

`llm_interface/` connects an LLM to the environment through text (the grounding layer of PLAP):

- **Observation → text**: `obs_2_text(obs[0])` returns a text description of the map, resources and units of both sides, plus a structured `obs_dict`.
- **Text → tasks**: the LLM answers with a task plan, and `parse_task(response)` extracts the valid tasks from it.
- **Tasks → actions**: `script_mapping(env, tasks, obs_dict)` assigns each task to a unit and turns it into low-level action vectors with parameterized skills and path planning.

The LLM must write its plan between `START OF TASK` and `END OF TASK`, one task per line. Tasks are executed in order, and each task is given to one unit. Lines that are not a valid task are skipped, and so are tasks at locations off the map:

```plain text
START OF TASK
[Harvest Mineral](0, 0)
[Produce Unit](worker, east)
[Attack Enemy](worker, worker)
END OF TASK
```

| Task | Parameters |
| --- | --- |
| `[Harvest Mineral](row, col)` | a worker harvests the mineral field at (row, col) |
| `[Produce Unit](unit_type, direction)` | `worker`, `light`, `heavy` or `ranged`; `north`, `east`, `south` or `west` |
| `[Build Building](building_type, (row, col))` | `base` or `barrack` at (row, col) |
| `[Deploy Unit](unit_type, (row, col))` | move a unit of that type to (row, col) |
| `[Attack Enemy](unit_type, enemy_type)` | a unit of that type attacks an enemy `worker`, `light`, `heavy`, `ranged`, `base` or `barrack` |

Locations are `(row, col)`, as in the observation text: row 0 is the north edge and column 0 the west edge.

### 🔁 Game Loop

```python
import numpy as np
from gym_microrts import microrts_ai
from gym_microrts.envs.plap_vec_env import MicroRTSGridModePLAPVecEnv
from llm_interface import obs_2_text, parse_task, script_mapping, update_situation, update_tasks, check_task


def llm(obs_text: str) -> str:
    """Your LLM agent: build a prompt around obs_text and return a task plan in the format above."""
    ...


env = MicroRTSGridModePLAPVecEnv(
    num_selfplay_envs=0,
    num_bot_envs=1,
    max_steps=2000,
    ai2s=[microrts_ai.coacAI],  # red
    map_paths=["maps/8x8/basesWorkers8x8.xml"],
    reward_weight=np.array([10, 0, 0, 0, 0, 0]),
)
obs = env.reset()
obs_text, obs_dict = obs_2_text(obs[0])  # the LLM plays blue
situation, tasks = None, []
for step in range(2000):
    if step % 100 == 0:  # ask the LLM for a new plan
        tasks = parse_task(llm(obs_text))
        situation, _ = update_situation(situation, obs_dict)
        tasks = check_task(tasks, obs_dict, situation)
    else:  # drop finished tasks
        tasks, situation = update_tasks(tasks, situation, obs_dict)
    obs, reward, done, info = env.step(script_mapping(env, tasks, obs_dict))
    obs_text, obs_dict = obs_2_text(obs[0])
    if done[0]:
        break
env.close()
```

For LLM vs LLM, use `num_selfplay_envs=2, num_bot_envs=0`, call `switch_fight_for("blue")` or `switch_fight_for("red")` before the interface calls for each side (both sides read `obs[0]`), keep a separate `situation` and task list for each side, and pass `np.array([blue_actions, red_actions])` to `env.step`. The interface prints each unit's task and action to stdout.

## 🏁 Run Matches

Run the scripts from the repository root. Defaults come from `configs/configs.yaml`, and `--map_index` picks a map from `CHOSEN_MAPS` in `benchmark/utils.py` (e.g. `3` is `basesWorkers8x8`, `4` is `basesWorkers16x16`).

```bash
# AI bot vs AI bot
python -m benchmark.aibot_vs_aibot --blue coacAI --red workerRushAI --map_index 3

# LLM (blue) vs AI bot (red)
python -m benchmark.llm_vs_aibot --blue Qwen/Qwen3-8B --blue_prompt zero_shot --red coacAI --map_index 3

# LLM vs LLM
python -m benchmark.llm_vs_llm --blue gpt-4o --blue_prompt zero_shot --red deepseek-chat --red_prompt zero_shot --map_index 3

# Batch runs (edit the model and opponent lists first)
bash benchmark/run.sh

# Check an API key and endpoint
python -m llm_agents.llm_agent Qwen/Qwen3-8B
```

- **AI bots**: `randomBiasedAI`, `randomAI`, `passiveAI`, `workerRushAI`, `lightRushAI`, `coacAI`, `naiveMCTSAI`, `mayari`.
- **Prompts**: `zero_shot`, `few_shot`, `zero_shot_w_tips`, `few_shot_w_tips`, `few_shot_w_reflect`. All but `zero_shot` read `configs/prompts/<map>_few_shot.yaml`, which exists for `basesWorkers8x8` and `basesWorkers16x16`.
- **LLMs**: the model name picks the client in `llm_agents/llm_agent.py`:

  | Model name contains | API settings |
  | --- | --- |
  | `qwen` | [SiliconFlow](https://siliconflow.cn): `FLOW_API_KEY` (or `QWEN2_KEY`), `SILICONFLOW_BASE_URL` (optional). Qwen3 models run with thinking off. `Qwen2-72B-Instruct` uses `QWEN2_BASE`, `QWEN2_KEY` instead when `QWEN2_BASE` is set |
  | `gpt`, `o1` | `OPENAI_API_KEY`, `OPENAI_API_BASE` |
  | `deepseek` | `DEEPSEEK_API_KEY` |
  | `claude`, `gemini` | `OPENAI_API_KEY`, sent through `api.openai-proxy.org` (needs `uv sync --extra all-llm`) |

  The default (`configs/configs.yaml`) is `Qwen/Qwen3-8B` against `coacAI`.

- The LLM asks for a new plan every `--tasks_update_interval` steps (default 100). If the API call fails or the reply has no usable task list, its units get no new tasks until the next plan; the error is in `run.log`.
- A game ends when one side is destroyed or after `--max_steps` steps (a draw).

Each game writes a new folder and prints its path: `runs_rule_vs_rule/<blue>_vs_<red>/`, `runs_<model>_vs_rule/<prompt>_vs_<bot>/` or `runs_llm_vs_llm/<blue>-<prompt>_vs_<red>-<prompt>/`, then `<map>_<i>/`, with `configs.yaml` (the arguments) and `run.log` (prompts, LLM replies, per-step unit actions, the winner and the game statistics). Add `--save_replay` to save a self-contained browser-viewable `replay.html` (synced with LLM plans, works on macOS without a display or FFmpeg). Add `--record_video` to also save a video of the game (needs a display and FFmpeg).

## 📊 Evaluate

```bash
python -m benchmark.extract_results runs_gpt-4o_vs_rule
```

This reads every `run.log` in the folder and writes `runs_gpt-4o_vs_rule/results.log` (or a file given as the second argument):

- **Matches Overview**: for each match (`<blue> vs <red>`), the winner of each game and the total points, counting +1 for a blue win, -1 for a red win and 0 for a draw.
- **Matches Details**: for each game, the end step and both sides' statistics from `benchmark/metric.py`: unit production, unit kills, unit losses, damage dealt, damage taken, resources spent and resources harvested.

Games that crashed have no result line in `run.log` and are not counted.

## 📁 Directory Structure Description

```plain text
- gym_microrts/  # microRTS environment
  - envs/
    - plap_vec_env.py  # MicroRTSGridModePLAPVecEnv (agent vs bot / self-play), MicroRTSBotPLAPVecEnv (bot vs bot)
    - plap_vec_video_recorder.py  # video recording wrapper
    - vec_env.py  # original microRTS-Py vector envs
  - microrts/  # Java microRTS (source, maps, bots)
  - microrts_ai.py  # built-in AI bots
- llm_interface/  # grounding LLM to the environment
  - obs2text.py  # convert observation tensor to structured text
  - script_mapping.py  # mapping LLM tasks to action tensors
  - task2actions.py  # parameterized skills
  - utils.py  # path planning, task parsing and task bookkeeping
- llm_agents/  # wrapping LLM
  - llm_agent.py  # LLM clients and prompting strategies
  - prompts.py  # prompt templates
- configs/
  - configs.yaml  # default run arguments
  - prompts/  # prompt templates, few-shot examples and tips
- benchmark/  # running and evaluating matches
  - aibot_vs_aibot.py  # rule-based AI bot vs rule-based AI bot
  - llm_vs_aibot.py  # LLM vs rule-based AI bot
  - llm_vs_llm.py  # LLM vs LLM
  - run.sh  # batch runs
  - replay.py  # self-contained HTML replay (--save_replay)
  - metric.py  # per-game statistics
  - extract_results.py  # results report from run logs
  - utils.py  # map and bot lists, command-line arguments, the game loop shared by the scripts
- build.sh  # Compiling Java microRTS
- pyproject.toml
- uv.lock
- README.md
```
