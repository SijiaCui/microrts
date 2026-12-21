# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Purpose

A microRTS environment for researching and benchmarking LLM agents in real-time strategy games (the base of PLAP / play-urts). Python drives the Java microRTS engine through JPype. An LLM plays by reading a text description of the game and writing a text task plan, which is then turned into per-unit actions by scripted skills.

## Setup and commands

```bash
uv sync                      # core deps; extras: --extra all-llm (anthropic, gemini), --extra video, --extra plot
bash build.sh                # compile Java microRTS -> gym_microrts/microrts/microrts.jar (needs a JDK; on macOS it falls back to Homebrew openjdk)
```

Always run scripts as modules from the repo root (`python -m benchmark.<script>`); outputs go to `runs/` under the current directory. Defaults come from `configs/configs.yaml`, and `--map` takes a map name from `MAPS` in `benchmark/utils.py`.

```bash
# Quick smoke test, no API key needed
python -m benchmark.aibot_vs_aibot --blue coacAI --red workerRushAI --map basesWorkers8x8 --max_steps 300

python -m benchmark.llm_vs_aibot --blue Qwen/Qwen3-8B --blue_method zero_shot --red coacAI --map basesWorkers8x8 [--no-save_replay]
python -m benchmark.llm_vs_llm --blue <model> --blue_method zero_shot --red <model> --red_method few_shot
python -m benchmark.sweep experiments/<name>.yaml [--dry_run] [--no-pack]  # an experiment: many games, in parallel, auto-packed on completion
python -m benchmark.evaluate runs/<exp> [runs/<exp2> ...]       # report: leaderboard, head to head, by map (summary.md)
python -m benchmark.extract_results runs/<exp>                  # writes results.log and results.csv there
python -m benchmark.pack_runs pack runs/<exp> [...] [--all]     # losslessly pack run.log/configs.yaml/replay.html/experience into *.jsonl.xz
python -m benchmark.pack_runs unpack runs/<exp> [--match M]     # restore bit-exact run.log, configs.yaml, replay.html
python -m benchmark.pack_runs cat runs/<exp> <match>/<run>      # print a game's run.log from a packed experiment
python -m benchmark.replay runs/<exp> [<match>/<run>] [--list] [--open]  # list or extract bit-exact replay.html on demand
python -m benchmark.analysis [--only 01 05] [--refresh]          # report figures and tables -> runs/reports (needs the plot extra)
python -m llm_agents.llm Qwen/Qwen3-8B                          # check an API key and endpoint
```

There is no Python test suite and no linter config. The Java tests under `gym_microrts/microrts/test` are not wired into any workflow. To check a change, run a short match and read its `run.log`. To exercise the LLM path without an API key, either replace `make_agent` in the runner module with a function returning a stub whose `run(obs_text)` returns a fixed plan, or replace `llm_agents.methods.make_llm` to keep the real method with a fake client; then call the runner's `main()`. Run such tests from a scratch directory so their `runs/` doesn't land in the repo.

## Architecture

### Per-step pipeline (`run_game` in `benchmark/utils.py`)

```
for each LLM side:
  switch_fight_for(side); obs_2_text(obs[0]) -> (obs_text, obs_dict)
  every tasks_update_interval steps: agent.run(obs_text) -> parse_task -> check_task
  other steps:                       update_tasks (drop finished tasks)
  script_mapping(env, tasks, obs_dict) -> action array (H*W, 7)
env.step(np.array(actions_of_all_llm_sides))
```

- All three runners call `run_game`. `agents` maps `"blue"`/`"red"` to an agent from `llm_agents.make_agent`. Sides without an agent are AI bots inside the env, so bot vs bot passes `{}`.
- `run_game` catches any exception from `agent.run` and uses `"LLM response error: ..."` as the reply. That parses to no tasks, so a bad key or endpoint shows up only in `run.log`; the game goes on.
- Tasks persist between LLM calls. Each task is given to one unit.
- Any unit that is idle and has an enemy in range attacks it, even if it has a task (`auto_choose_target` in `script_mapping.py`).

### Environment (`gym_microrts/envs/plap_vec_env.py`)

- `MicroRTSGridModePLAPVecEnv`: Python-controlled players, either against bots (`num_selfplay_envs=0, num_bot_envs=1, ai2s=[...]`) or in self-play (`num_selfplay_envs=2, num_bot_envs=0`). `MicroRTSBotPLAPVecEnv`: bot vs bot, ignores its actions.
- An observation is `(planes [6, H, W], resources of both players)`. The planes are unit id, hp, resources, owner, type and current action.
- Call `get_action_mask()` before every `step()`, because `step_async` uses the source-unit mask it stores.
- `_start_jvm` starts the JVM once per process, with `microrts.jar` and the bot jars from `microrts/lib/bots/` on the classpath. JPype cannot restart it.
- `_start_jvm` builds the jar only if it is missing or `autobuild=True`. After editing Java under `gym_microrts/microrts/src`, run `bash build.sh` again.
- `vec_env.py` is the original microRTS-Py RL env (one-hot observations). Nothing in this repo uses it.

### Grounding layer (`llm_interface/`)

- **Which side is playing** is module-global state: `llm_interface.utils.FIGHT_FOR` / `ENEMY`, set by `switch_fight_for()`. All interface code reads it at call time as `utils.FIGHT_FOR`. Never use `from .utils import FIGHT_FOR`: that copies the value once and it won't change. Both sides read `obs[0]`. `script_mapping` picks action-mask index 0 or 1 based on `FIGHT_FOR`.
- **Per-side state.** Each side needs its own task list and its own `situation` (the unit counts from `update_situation`). If two sides share one `situation`, the second side never detects its finished tasks.
- **`obs_dict` shape**:
  - `{"env": {height, width, resource: [...]}, "blue": {"resources": int, <unit_id>: unit, ...}, "red": {...}, "units": {(row, col): unit or {}}}`
  - Player dicts mix the `"resources"` int with unit dicts, which is why the code filters with `isinstance(unit, dict)` everywhere.
  - `script_mapping` writes `task_type` / `task_params` into the unit dicts. `obs_dict` is rebuilt every step.
- **Coordinates** are `(row, col)` everywhere: in the observation text, in the prompts and in task parameters. North and south change the row. The flat action index is `row * width + col`.
- **Tasks**:
  - `task2actions.py` defines `TASK_SPACE`, the parameterized skills, and the low-level action encoders. The encoders return a noop whenever the action mask disallows the action.
  - `script_mapping.py` assigns tasks to units (`ASSIGN_TASK_MAPPING`) and adapts parameters to the current map (`ADAPT_TASK_PARAMS_MAPPING`).
  - `utils.py` has BFS `path_planning`, `parse_task`/`params_valid`, and the bookkeeping:
    - `parse_task` skips any line that is not a valid task.
    - `check_task` drops off-map and infeasible harvest tasks, and moves attacks on buildings the enemy lacks to the end.
    - `update_tasks` drops produce/build tasks when our unit count of that type rises, and attack tasks when the enemy's count drops.
  - A new task type has to be added to all of these, and to the prompts.

### LLM layer (`llm_agents/`)

- **Methods** (`methods.py`): `METHODS` maps a method name to a class built as `Method(llm, map_name, method, **options)` with `run(obs_text) -> reply`. One agent plays the whole game, so a method can keep memory in `self`. `PromptAgent` makes one call per plan with the method's template; `ReflectAgent` overrides `choose_tips` to ask the LLM for tips first. To add a method, add a class and register it in `METHODS`; the CLI choices and the sweep pick it up from there.
  - `options` come from `agent_options` in `benchmark/utils.py` (the runners pass them; the sweep's pre-check passes none). Methods that don't use them ignore them.
  - If an agent has `end_game(won, game, end_step=...)`, `run_game` calls it after the game, before the `Game over` line.
- **SEER** (`seer`, `seer_w_tips`, `seer_opp`, `seer_v2`, `seer_fb`, `seer_fb_w_tips`, `seer_opp_fb`, `seer_eb`, `seer_opp_eb`, `seer_v3`, `seer_opp_v3`, `seer_v3_k1`, `seer_v3_copy`, `seer_hybrid`, `seer_v4`, `seer_hybrid_v2`, `seer_fb_k1`, `seer_fb_copy`; `SeerAgent` and `experience.py`) learns across games:
  - The plans of each won game are appended to the player's pool, `<experience_dir>/<player>.jsonl` (default `runs/<exp>/experience/`, or an explicit `--experience_file`), under a file lock.
  - Before each plan it recalls the top 4 plans (or top 1 in `*_k1` / `seer_v3_copy` / `seer_hybrid` / `seer_hybrid_v2`) of the same map, at most one per game, by the mean of state similarity, task-signature coverage and intent match (side + enemy posture; `*_fb` / `*_eb` / `*_v3` / `*_v4` / `seer_hybrid*` use a weighted sum with a 4th term, below), and uses them as the few-shot examples.
  - `seer_opp*` load only records whose `opponent` (the opponent's player label, from `agent_options`) is the current one.
  - `seer_v2` adds plan-level deduplication, faster-win (`end_step`) tie-breaking, same-side filtering for stored records, pool deduplication, and spatial distances / rush posture in `s1` and `s3`.
  - `seer_fb` / `seer_fb_w_tips` / `seer_opp_fb` build on `seer_v2` by appending one `type: "outcome"` record per game (wins and losses, with the situation and plan of each step) and adding hierarchical smoothed empirical win rate `u` as a 4th term (`0.30*s1 + 0.25*s2 + 0.25*s3 + 0.20*u`).
  - `seer_eb` / `seer_opp_eb` calibrate the Beta prior mean of `u` to the pool's empirical base win rate `p0` with prior strength `m = 10` and tighter weights (`0.35*s1 + 0.25*s2 + 0.25*s3 + 0.15*u`).
  - `seer_v3` / `seer_opp_v3` / `seer_v3_k1` use exact-plan Empirical-Bayes LCB (`p0`, `m = 3`, `max(0, mu - std)`), `s1^2 * u` similarity gating, opening-step signature diversity, and `enemy_advance` (18-dim state vector + rush trigger).
  - `seer_hybrid` builds on `seer_v3_k1` by directly executing top-1 with 0 LLM calls when confident (non-seed, `s1 >= 0.90`, `s3 == 1`, `n >= 2`, `u >= max(0.25, p0 - 0.05)`), keeping 25% LLM exploration online and 100% direct exploitation when frozen. `seer_v4` / `seer_hybrid_v2` add phase-scoped (opening vs midgame) EB-LCB utility and `s3` alignment to prevent mid-game credit contamination of step-0 openings; `seer_hybrid_v2` also adds an anti-stall guard that falls back to the LLM when repeating the previous direct-copied plan with `s1_prev >= 0.95`. `seer_v3_copy` (0 LLM calls, EB-LCB) and `seer_fb_k1` / `seer_fb_copy` are causal ablation variants.
  - Recall keys are recomputed on load from the stored situation and plan text (`parse_situation` reads the `obs2text` format), for experiences and outcome steps alike, so changing `parse_situation`, `state_vector` or `intent` (e.g. `RUSH_DIST`) needs no pool migration. Two things are stored as computed, and changing `signature()` makes them stale: the cumulative `signatures` of experiences (used by `s2`), and the `intent` / `plan_hash` / `sigs` of outcome steps written before steps kept their text (e.g. `runs/seer_fb_8x8`).
  - The pool is read once, when the agent is created. With `--batch b` it loads only records of earlier batches; `--freeze_experience` never writes. Seeds are the map's few-shot examples, kept in memory and never written.
- **Clients** (`llm.py`): `make_llm` picks a client by substring of the model name, checked in order:
  - `qwen` and `llama` go to `SILICONFLOW_BASE_URL` (default SiliconFlow, override for local vLLM), keyed by `FLOW_API_KEY` (or `QWEN2_KEY` / `VLLM_API_KEY`). `Qwen2-72B-Instruct` uses `QWEN2_BASE` instead when that is set. Qwen3 models default to `enable_thinking=False`; append `+think` (or `+think<budget>`, default 1024) to enable thinking with `max_tokens >= budget + 1024` and `timeout=120s`.
  - `gpt` / `o1` use `OPENAI_API_BASE` / `OPENAI_API_KEY`.
  - `deepseek` uses `DEEPSEEK_API_KEY`.
  - `claude` / `gemini` go through `api.openai-proxy.org` with `OPENAI_API_KEY` and need the `all-llm` extra.
  - Any other name raises `ValueError`.
- A missing provider key raises at startup: `make_llm` never passes `api_key=None`, which would make the OpenAI SDK send `OPENAI_API_KEY` to that provider.
- Prompts:
  - `PROMPT_TEMPLATES` in `llm_agents/prompts.py` are `str.format` strings built from sections of `configs/prompts/base_template.yaml`. Literal braces in the templates must be written as `{{ }}`.
  - Every method except `zero_shot` and non-tips SEER methods (`seer`, `seer_opp`, `seer_v2`, `seer_fb`, `seer_opp_fb`, `seer_eb`, `seer_opp_eb`, `seer_v3`, `seer_opp_v3`, `seer_v3_k1`, `seer_v3_copy`, `seer_hybrid`, `seer_v4`, `seer_hybrid_v2`, `seer_fb_k1`, `seer_fb_copy`) requires `configs/prompts/<map_name>_few_shot.yaml` (`EXAMPLES`, `TIPS`) when the agent is created; those SEER methods use it as seeds if it exists. That file exists only for `basesWorkers8x8` and `basesWorkers16x16`.
  - `few_shot_w_reflect` makes an extra LLM call for every plan, to pick tips.
- Changing the prompt YAML changes the benchmark. Results from before and after a change are not comparable.

### Runs, experiments, evaluation (`benchmark/`)

- A player is named by its bot name or `model@method` (`player_label`). `make_run_dir` creates `runs/<exp>/<blue>_vs_<red>/<map>_<i>/` with `configs.yaml`, numbering `<i>` safely when games run in parallel. Slashes in model names become dashes. `--exp` defaults to `adhoc`.
- `run_game` redirects stdout to `run.log` in that folder, so any `print` inside the game goes to the log, not the terminal. At the end it prints `<winner> | <run_dir>` to the terminal.
- `sweep.py` plays an experiment YAML from `experiments/`. Every blue × red × map combination is played `rounds` times, with `jobs` games in parallel. `args` become runner flags (`false` → `--no-<flag>`), and `map_args` overrides them per map. With `batches: B` the whole grid is played B times in a row, each batch waiting for the previous one, and its games get `--batch b`. Each game is a subprocess, because there is one JVM per process. The pair decides the runner (bot vs bot, LLM vs bot, or LLM vs LLM); an AI bot can't play blue against an LLM. Names, API keys and few-shot files are checked before any game starts, by building each LLM player's agent on each map; with `freeze_experience`, so is each SEER player's pool file, which must hold plans of each map. `batches` with `freeze_experience` is refused, because `--batch b` would hide the frozen pool's records of batch b and later. The experiment's name is its file name, and its games go to `runs/<name>/`. At the end the sweep runs `evaluate` there.
- `extract_results.py` reads every game in a folder and (by default, `write=True`) writes `results.log` and `results.csv` (one row per game: both sides' metrics, `llm_errors`, the count of `LLM response error` plans, and `batch`, read from the run's `configs.yaml`). It returns the rows and the run folders without a result.
- `evaluate.py` runs `extract_results` on one or more folders and writes a Markdown report (`summary.md`). It scores each player from its own side (win 1, draw 0.5, loss 0, with a Wilson interval) and leaves mirror games out. With batches it adds a "By batch" table; `plot_batches.py` plots it for one or more experiments (reading with `write=False`), with other experiments' LLM players as flat baselines (needs the `plot` extra). `docs/evaluation.md` is the user guide for experiments and reading the report.
- `extract_results.py` parses the tail of each `run.log`, so keep these formats stable:
  - the last `Game over at N step! The winner is blue|red <name>` (or `Draw!`) line
  - the `Metric.display()` table printed after it
  - the `LLM response error` prefix of failed plans, counted anywhere in the log as `llm_errors`
  - It still scores older logs whose winner line has no side, by matching the `<blue>_vs_<red>` folder name.
- `benchmark/analysis` builds the figures (`figs/*.png`) and `tables.md` of the reports in `runs/reports/<NN_name>/`; each report's `README.md` is prose written by hand from them, so check its numbers after a rebuild. It reads the formal experiments (a `runs/<exp>` folder with an `experiments/<exp>.yaml`) from their `results.csv`, and parses the SEER `run.log`s (recalls, situations, replies) into `runs/.cache/` once; `--refresh` parses again. It depends on the `run.log` formats of `SeerAgent.run` (the `Experience pool:` and `Recalled` lines) and of the prompt template's situation and reply markers.
- `replay.py` (`--save_replay`, enabled by default in `configs/configs.yaml`; disable with `--no-save_replay`) embeds the JSON of the frames and the LLM plans into one HTML template string, replacing `__REPLAY_DATA__`. It needs no display or FFmpeg. `--record_video` needs both. On packed experiments, `python -m benchmark.replay runs/<exp> <match>/<run> [--open]` reconstructs the bit-exact `replay.html` on demand.
- **Lossless packed storage (`benchmark/pack_runs.py`)**: Raw per-game `run.log`, `configs.yaml`, and `replay.html` files are written during active games for zero lock contention and easy debugging, then automatically packed at the end of a clean `sweep` (unless `--no-pack`) into per-experiment deterministic XZ archives: `logs.jsonl.xz` (step-RLE + line-delta lossless `run.log` + `configs.yaml`), `replays.jsonl.xz` (unit-delta lossless `replay.html`), and `experience/*.jsonl.xz`. Every archive is verified byte-for-byte before removing raw folders. `extract_results`, `evaluate`, `plot_batches`, `benchmark.analysis`, `make_run_dir` (for reruns), and `ExperiencePool` (for `.jsonl` / `.jsonl.xz` pools) all read packed archives transparently. `runs/.gitignore` ignores raw `run.log`/`replay.html`/`configs.yaml` and `runs/.gitattributes` disables git xdelta on `*.xz`/`*.png`.
- `tmp/` is gitignored. `runs/` is a git submodule, the private repo `SijiaCui/microrts-runs` (`ignore = dirty`, so new games don't show in the parent's `git status`). `runs/README.md` is the living log of all formal experiments (setting, key results, conclusions) — update it whenever new formal runs finish, then commit and push inside `runs/`, and optionally `git add runs` in the parent to record the pointer. Don't commit while a sweep is running: it would catch unfinished games and experience pools being appended. Elsewhere, `git submodule update --init runs` fetches it, and `--remote` fetches the latest results.
