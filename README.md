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

# Optional extras for Anthropic / Gemini SDKs, video recording, or batch plotting:
# uv sync --extra all-llm
# uv sync --extra video
# uv sync --extra plot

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

Run the scripts from the repository root. Defaults come from `configs/configs.yaml`, and `--map` takes a map name from `MAPS` in `benchmark/utils.py` (e.g. `basesWorkers8x8`, `basesWorkers16x16`).

```bash
# AI bot vs AI bot
python -m benchmark.aibot_vs_aibot --blue coacAI --red workerRushAI --map basesWorkers8x8

# LLM (blue) vs AI bot (red)
python -m benchmark.llm_vs_aibot --blue Qwen/Qwen3-8B --blue_method zero_shot --red coacAI --map basesWorkers8x8

# LLM vs LLM
python -m benchmark.llm_vs_llm --blue gpt-4o --blue_method zero_shot --red deepseek-chat --red_method few_shot --map basesWorkers8x8

# Check an API key and endpoint
python -m llm_agents.llm Qwen/Qwen3-8B
```

- **AI bots**: `randomBiasedAI`, `randomAI`, `passiveAI`, `workerRushAI`, `lightRushAI`, `coacAI`, `naiveMCTSAI`, `mayari`.
- **Methods** (`llm_agents/methods.py`): `zero_shot`, `few_shot`, `zero_shot_w_tips`, `few_shot_w_tips`, `few_shot_w_reflect`, and SEER variants `seer` / `seer_w_tips` / `seer_opp` / `seer_v2` / `seer_fb` / `seer_fb_w_tips` / `seer_opp_fb` / `seer_eb` / `seer_opp_eb` / `seer_v3` / `seer_opp_v3` / `seer_v3_k1` / `seer_hybrid` / `seer_fb_k1` / `seer_fb_copy`, which recall plans from the player's own won games (see [docs/evaluation.md](docs/evaluation.md)). Only `few_shot*`, `zero_shot_w_tips`, `seer_w_tips`, and `seer_fb_w_tips` require `configs/prompts/<map>_few_shot.yaml`, which exists for `basesWorkers8x8` and `basesWorkers16x16`.
- **LLMs**: the model name picks the client in `llm_agents/llm.py`. A missing key stops the run before the game starts:

  | Model name contains | API settings |
  | --- | --- |
  | `qwen` | [SiliconFlow](https://siliconflow.cn): `FLOW_API_KEY` (or `QWEN2_KEY`), `SILICONFLOW_BASE_URL` (optional). Qwen3 models run with thinking off; append `+think` (or `+think<budget>`, default 1024 tokens) to turn it on, e.g. `Qwen/Qwen3-8B+think`. `Qwen2-72B-Instruct` uses `QWEN2_BASE`, `QWEN2_KEY` instead when `QWEN2_BASE` is set |
  | `gpt`, `o1` | `OPENAI_API_KEY`, `OPENAI_API_BASE` |
  | `deepseek` | `DEEPSEEK_API_KEY` |
  | `claude`, `gemini` | `OPENAI_API_KEY`, sent through `api.openai-proxy.org` (needs `uv sync --extra all-llm`) |

  The default (`configs/configs.yaml`) is `Qwen/Qwen3-8B` against `coacAI`.

- The LLM asks for a new plan every `--tasks_update_interval` steps (default 100). If the API call fails or the reply has no usable task list, its units get no new tasks until the next plan; the error is in `run.log`.
- A game ends when one side is destroyed or after `--max_steps` steps (a draw).

Each game writes a new folder `runs/<exp>/<blue>_vs_<red>/<map>_<i>/` and prints its path; `--exp` defaults to `adhoc`. Players are named by their bot name or `model@method`, with slashes turned into dashes, e.g. `runs/adhoc/Qwen-Qwen3-8B@zero_shot_vs_coacAI/basesWorkers8x8_1/`. The folder holds `configs.yaml` (the arguments), `run.log` (prompts, LLM replies, per-step unit actions, the winner and the game statistics), and by default a self-contained browser-viewable `replay.html` (synced with LLM plans, works on macOS without a display or FFmpeg; pass `--no-save_replay` or `save_replay: false` to skip it). Add `--record_video` to also save a video of the game (needs a display, FFmpeg and `uv sync --extra video`).

## 🧪 Experiments

An experiment is a YAML file in `experiments/`. Every blue × red × map combination is played `rounds` times:

```yaml
# experiments/<name>.yaml, e.g. experiments/qwen3_8b_prompts.yaml
blue:                         # players: an AI bot, or model@method
  - Qwen/Qwen3-8B@zero_shot
  - Qwen/Qwen3-8B@few_shot
red: [workerRushAI, coacAI]
maps: [basesWorkers8x8, basesWorkers16x16]
rounds: 5                     # games per combination
jobs: 4                       # games run in parallel
args:                         # any other runner flags; false becomes --no-<flag>
  max_steps: 2000
map_args:                     # per-map overrides of args
  basesWorkers16x16:
    max_steps: 4000
# batches: 10                 # play it all 10 times in a row (SEER self-improvement)
```

```bash
python -m benchmark.sweep experiments/qwen3_8b_prompts.yaml --dry_run  # list the games
python -m benchmark.sweep experiments/qwen3_8b_prompts.yaml            # play them
```

- Each pair is played by its runner: bot vs bot, LLM vs bot or LLM vs LLM. An AI bot can't play blue against an LLM.
- Maps, methods, bots, API keys and few-shot files are checked before any game starts.
- Games go to `runs/<experiment>/` (the file name without `.yaml`). At the end the evaluation report is printed and written there as `summary.md`, with `results.csv` and `results.log`. Running an experiment again adds rounds.
- `experiments/bot_baselines.yaml` plays every AI bot against every AI bot.
- To add a method, write a class with `run(obs_text) -> reply` in `llm_agents/methods.py` and add it to `METHODS`.

## 📊 Evaluate

```bash
python -m benchmark.evaluate runs/qwen3_8b_prompts                       # -> runs/qwen3_8b_prompts/summary.md
python -m benchmark.evaluate runs/qwen3_8b_prompts runs/bot_baselines    # merge experiments into one report
```

This reads every `run.log` in the folders and writes:

- **summary.md**: the report.
  - a leaderboard: each player's wins, draws, losses and score (win 1, draw 0.5) on either side, with a 95% interval
  - a head-to-head table
  - scores by map
  - scores by batch (for sweeps with `batches:`; plot with `python -m benchmark.plot_batches`)
  - mean game statistics
  - games with LLM API errors and games without a result, which are not counted
- **results.csv**: one row per game, with the players, map, round, batch, winner, end step, failed LLM calls and both sides' statistics, ready for e.g. pandas.
- **results.log**: the points of each `<blue> vs <red>` match from blue's side (+1 win, -1 loss, 0 draw) and each game's final statistics. `python -m benchmark.extract_results runs/<exp>` writes only this and the CSV.

**[docs/evaluation.md](docs/evaluation.md)** is the evaluation guide:
- the bots, methods, models and maps you can pit against each other
- ready-to-copy experiment recipes
- how to read the report
- pitfalls for fair comparisons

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
- llm_agents/  # LLM agents
  - experience.py  # SEER experience pool and stepwise recall
  - llm.py  # LLM API clients
  - methods.py  # agent methods (prompting strategies), registered in METHODS
  - prompts.py  # prompt templates
- configs/
  - configs.yaml  # default run arguments
  - prompts/  # prompt templates, few-shot examples and tips
- benchmark/  # running and evaluating games
  - aibot_vs_aibot.py  # rule-based AI bot vs rule-based AI bot
  - llm_vs_aibot.py  # LLM vs rule-based AI bot
  - llm_vs_llm.py  # LLM vs LLM
  - sweep.py  # run an experiment YAML
  - replay.py  # self-contained HTML replay (--save_replay)
  - metric.py  # per-game statistics
  - evaluate.py  # evaluation report (summary.md): leaderboard, head to head, by map, by batch
  - extract_results.py  # results.log and results.csv from run logs
  - plot_batches.py  # plot per-batch scores against baselines (--extra plot)
  - utils.py  # maps and bots, command-line arguments, the game loop shared by the scripts
- experiments/  # experiment definitions (YAML)
- docs/evaluation.md  # evaluation guide
- runs/  # game outputs, not tracked by git
- build.sh  # Compiling Java microRTS
- pyproject.toml
- uv.lock
- README.md
```
