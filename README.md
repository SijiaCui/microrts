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

## 📁 Directory Structure Description

```plain text
- gym_microrts/  # microRTS environment
  - envs/
    - plap_vec_env.py  # MicroRTSGridModePLAPVecEnv (agent vs bot / self-play), MicroRTSBotPLAPVecEnv (bot vs bot)
    - plap_vec_video_recorder.py  # video recording wrapper
    - vec_env.py  # original microRTS-Py vector envs
  - microrts/  # Java microRTS (source, maps, bots)
  - microrts_ai.py  # built-in AI bots
- build.sh  # Compiling Java microRTS
- poetry.lock
- pyproject.toml
- README.md
```
