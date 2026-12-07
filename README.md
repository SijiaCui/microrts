# microRTS

The basic microRTS environment from [play-urts](https://github.com/SijiaCui/play-urts) (PLAP), used as the base for an LLM-agent RTS benchmark.

This repository is based on [microRTS](https://github.com/Farama-Foundation/MicroRTS) and [microRTS-Py v0.6.1](https://github.com/Farama-Foundation/MicroRTS-Py/tree/v0.6.1).

## 🕹️ Get Started

Prerequisites:

- Python 3.9
- [Poetry](https://python-poetry.org/)
- Java 8.0+
- FFmpeg (for video recording utilities)

```bash
# Create a virtual environment and install all dependencies.
poetry install
poetry shell

# Compile the Java microRTS into gym_microrts/microrts/microrts.jar.
# The environments also do this on start-up when `autobuild=True`.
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

The LLM must write its plan between `START OF TASK` and `END OF TASK`, one task per line. Tasks are executed in order, and each task is given to one unit:

```plain text
START OF TASK
[Harvest Mineral](0, 0)
[Produce Unit](worker, east)
[Attack Enemy](worker, worker)
END OF TASK
```

| Task | Parameters |
| --- | --- |
| `[Harvest Mineral](x, y)` | a worker harvests the mineral field at (x, y) |
| `[Produce Unit](unit_type, direction)` | `worker`, `light`, `heavy` or `ranged`; `north`, `east`, `south` or `west` |
| `[Build Building](building_type, (x, y))` | `base` or `barrack` at (x, y) |
| `[Deploy Unit](unit_type, (x, y))` | move a unit of that type to (x, y) |
| `[Attack Enemy](unit_type, enemy_type)` | a unit of that type attacks an enemy `worker`, `light`, `heavy`, `ranged`, `base` or `barrack` |

### 🎮 LLM vs AI bot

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

For LLM vs LLM, use `num_selfplay_envs=2, num_bot_envs=0`, call `switch_fight_for("blue")` or `switch_fight_for("red")` before the interface calls for each side (both sides read `obs[0]`), and pass `np.array([blue_actions, red_actions])` to `env.step`. The interface prints each unit's task and action to stdout.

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
- build.sh  # Compiling Java microRTS
- poetry.lock
- pyproject.toml
- README.md
```
