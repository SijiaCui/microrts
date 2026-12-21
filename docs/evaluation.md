# Evaluating AI-vs-AI games

This guide covers comparing AIs, both LLM agents and built-in bots, by playing many games and reading one report. You can compare models, agent methods, opponents and maps.

## Workflow

1. **Describe the experiment** in `experiments/<name>.yaml`: who plays blue, who plays red, on which maps, and how many rounds.
2. **Check it** without playing:

   ```bash
   python -m benchmark.sweep experiments/<name>.yaml --dry_run
   ```

3. **Play it.** LLM players need their API key; see [Models](#models).

   ```bash
   python -m benchmark.sweep experiments/<name>.yaml
   ```

4. **Read the report.** At the end the sweep prints it and writes it to `runs/<name>/summary.md`, next to `results.csv` and `results.log`, and losslessly packs per-game logs, replays, and experience pools into `logs.jsonl.xz`, `replays.jsonl.xz`, and `experience/*.jsonl.xz` (pass `--no-pack` to keep raw folders).
5. **Look at single games.**
   - Unpacked (single-game runs or `--no-pack`): each `runs/<name>/<blue>_vs_<red>/<map>_<i>/` folder holds `run.log`, `configs.yaml`, and `replay.html`.
   - Packed sweeps: inspect or restore any game byte-for-byte on demand:

     ```bash
     python -m benchmark.pack_runs cat runs/<name> <match>/<run>                # print exact run.log
     python -m benchmark.replay runs/<name> --list                              # list replays
     python -m benchmark.replay runs/<name> <match>/<run> [--open]              # extract exact replay.html
     python -m benchmark.pack_runs unpack runs/<name> [--match M] [--run R]     # restore raw folders
     ```
6. **Merge experiments.** You can evaluate several experiments together, e.g. an LLM run with the bot baselines:

   ```bash
   python -m benchmark.evaluate runs/<name> runs/bot_baselines --out runs/<name>/vs_baselines.md
   ```

`python -m benchmark.evaluate runs/<name>` recomputes the report at any time, e.g. while a sweep is still running or after you delete broken games. With a single folder, it writes `runs/<name>/summary.md`.

## Players

A player is a bot name, or `model@method` for an LLM agent, e.g. `Qwen/Qwen3-8B@few_shot`. In folder names and reports, slashes become dashes: `Qwen-Qwen3-8B@few_shot`.

### Bots

`AI_MAPPING` in `benchmark/utils.py`:

| Bot | Strategy |
| --- | --- |
| `passiveAI` | Does nothing. A sanity check: any working agent should beat it. |
| `randomAI` | Random actions, one unit at a time. |
| `randomBiasedAI` | Random actions, biased toward attacking and harvesting. |
| `workerRushAI` | Trains workers and attacks with them. |
| `lightRushAI` | Builds a barracks, then attacks with light units. |
| `coacAI` | Scripted competition bot, winner of the 2020 microRTS competition. |
| `mayari` | Scripted competition bot, winner of the 2021 microRTS competition. |
| `naiveMCTSAI` | NaiveMCTS: Monte Carlo tree search, not a script. |

`gym_microrts/microrts_ai.py` defines more bots, and adding one to `AI_MAPPING` makes it playable. They are:
- the partially observable rushes `POWorkerRush`, `POLightRush`, `POHeavyRush`, `PORangedRush`
- competition bots: `mixedBot`, `rojo`, `izanagi`, `tiamat`, `droplet`, `guidedRojoA3N`

### LLM methods

`METHODS` in `llm_agents/methods.py`. Every method gets the game rules, the task space and the current observation.

| Method | Adds to the prompt | LLM calls per plan |
| --- | --- | --- |
| `zero_shot` | nothing | 1 |
| `few_shot` | example plans | 1 |
| `zero_shot_w_tips` | strategy tips | 1 |
| `few_shot_w_tips` | examples and tips | 1 |
| `few_shot_w_reflect` | examples, plus tips the LLM first picks for the current situation | 2 |
| `seer` | the top 4 plans recalled from the player's own won games (SEER) | 1 |
| `seer_w_tips` | recalled plans and tips | 1 |
| `seer_opp` | like `seer`, but recalls only plans of games against the current opponent, whose name it is given | 1 |
| `seer_v2` | `seer` with plan deduplication, faster-win tie-break, same-side filter, and spatial/rush recall keys | 1 |
| `seer_fb` | `seer_v2` plus empirical win-rate feedback `u` from past wins and losses (no opponent oracle) | 1 |
| `seer_fb_w_tips` | `seer_fb` with strategy tips | 1 |
| `seer_opp_fb` | `seer_fb` with same-opponent recall | 1 |
| `seer_eb` | `seer_fb` with Empirical-Bayes base-rate prior `p0` (`m=10`) and tighter feedback weight (`0.15`) | 1 |
| `seer_opp_eb` | `seer_eb` with same-opponent recall | 1 |
| `seer_v3` | exact-plan Empirical-Bayes LCB (`p0`, `m=3`, `mu - std`), `s1^2 * u` gate, opening diversity, and `enemy_advance` rush feature | 1 |
| `seer_opp_v3` | `seer_v3` with same-opponent recall | 1 |
| `seer_v3_k1` | `seer_v3` with `top_k = 1` (single recalled example) | 1 |
| `seer_hybrid` | `seer_v3_k1` with confidence-gated direct top-1 execution (0 LLM calls on high-confidence matches; 25% online exploration, 100% direct when frozen) | 0 or 1 |
| `seer_fb_k1` | causal ablation: `seer_fb` with `top_k = 1` | 1 |
| `seer_fb_copy` | causal ablation: pure top-1 plan copy (0 LLM calls when pool is non-empty) | 0 |

`few_shot`, `zero_shot_w_tips`, `few_shot_w_tips`, `few_shot_w_reflect`, `seer_w_tips`, and `seer_fb_w_tips` read their examples or tips from `configs/prompts/<map>_few_shot.yaml`. That file exists only for `basesWorkers8x8` and `basesWorkers16x16`, so on any other map use `zero_shot` or a non-tips SEER method (`seer`, `seer_opp`, `seer_v2`, `seer_fb`, `seer_opp_fb`, `seer_eb`, `seer_opp_eb`, `seer_v3`, `seer_opp_v3`, `seer_v3_k1`, `seer_hybrid`, `seer_fb_k1`, `seer_fb_copy`). The sweep refuses an experiment that breaks this rule, before playing any game.

**SEER** (`llm_agents/experience.py`) learns across games: the plans of every won game go into the player's experience pool, `runs/<exp>/experience/<player>.jsonl`. Before each plan, it scores every plan of the pool on the same map and puts the top 4 (or top 1 in `*_k1` / `seer_hybrid`) into the prompt as examples. The score is `(s1 + s2 + s3) / 3` of the first three parts below, `0.30*s1 + 0.25*s2 + 0.25*s3 + 0.20*u` in `*_fb`, `0.35*s1 + 0.25*s2 + 0.25*s3 + 0.15*u` in `*_eb`, or `0.30*s1 + 0.25*s2 + 0.25*s3 + 0.20*(s1^2)*u` in `*_v3` / `seer_hybrid`:
- **state similarity:** both sides' resources and unit counts, and the minerals left (`seer_v2` / `*_fb` / `*_eb` add normalized enemy-to-base and own-to-enemy-base distances; `*_v3` / `seer_hybrid` also add `enemy_advance`, the farthest enemy mobile unit's distance from the enemy base)
- **task coverage:** how many of the task kinds this game has used so far (e.g. `produce worker`, `attack worker->base`) the recalled plan's game had also used
- **intent match:** the same side, and the same enemy posture (workers only, `rush` in `seer_v2`/`*_fb`/`*_eb`/`*_v3`/`seer_hybrid`, a barrack, or the main army unit type)
- **empirical win rate (`*_fb` / `*_eb` / `*_v3` / `seer_hybrid`):** smoothed win rate of past games (wins and losses, logged as one `type: "outcome"` record per game with the situation and plan of each step); `*_fb` and `*_eb` use hierarchical Beta smoothing backed off to `(intent, plan signatures)` (`*_eb` calibrates to base win rate `p0` with `m = 10`), while `*_v3` / `seer_hybrid` use exact-plan Empirical-Bayes LCB (`p0`, `m = 3`, `max(0, mu - std)`)

At most one plan is recalled from each game (and per unique plan in `seer_v2` / `*_fb` / `*_eb` / `*_v3` / `seer_hybrid`, which also break score ties by shorter `end_step` and keep stored recall on the same side). `seer_opp*` keep one pool too, but recall only records of games against the current opponent (plus the seeds); every stored record records its `opponent` (older pools without an `opponent` field are skipped). The pool starts from the map's few-shot examples, if there are any, otherwise empty. A game's `run.log` shows the pool size and the recalled plans with their scores. `--experience_dir` points at another pool directory to reuse it (it looks up `<player>.jsonl`, so the player's model and method must match the file name), `--experience_file` points directly at a specific `.jsonl` file (e.g. to evaluate ablation variants against an existing pool), and `--freeze_experience` recalls without adding to it.

The agent replans every `tasks_update_interval` steps, so with the defaults (`max_steps: 2000`, interval 100) a full game makes 20 plans per LLM side.

### Models

`make_llm` in `llm_agents/llm.py` picks the API by a substring of the model name:

| Name contains | API | Key |
| --- | --- | --- |
| `qwen` | SiliconFlow (`SILICONFLOW_BASE_URL`) | `FLOW_API_KEY` |
| `gpt`, `o1` | OpenAI (`OPENAI_API_BASE`) | `OPENAI_API_KEY` |
| `deepseek` | DeepSeek | `DEEPSEEK_API_KEY` |
| `claude`, `gemini` | api.openai-proxy.org, needs `uv sync --extra all-llm` | `OPENAI_API_KEY` |

Check a key and endpoint with `python -m llm_agents.llm <model>`. The sweep checks every model's key before it starts.

### Maps

`MAPS` in `benchmark/utils.py`; the files are under `gym_microrts/microrts/maps/`.

| Group | Maps | Each side starts with |
| --- | --- | --- |
| Standard | `basesWorkers4x4`, `basesWorkers8x8`, `basesWorkers16x16` | 1 base, 1 worker |
| Multi-base | `TwoBasesWorkers8x8`, `ThreeBasesWorkers8x8`, `FourBasesWorkers8x8`, `SixBasesWorkers12x12`, `EightBasesWorkers16x16`, `EightBasesWorkers16x12` | N bases, N workers |
| Obstacles | `basesWorkers8x8Obstacle` | 1 base, 1 worker |
| Melee | `melee4x4light2`, `melee4x4Mixed2`, `melee8x8light4`, `melee8x8Mixed4`, `melee8x8Mixed6`, `melee12x12Mixed12`, `melee14x12Mixed18` | 2 to 18 combat units, no base |
| Unbalanced | `base4x4` (red has no worker), `baseOneWorkerMaxResources4x4` (no red units) | not for matches |

On `basesWorkers8x8Obstacle` and the multi-base maps, the grounding layer has known problems; see [Pitfalls](#fair-comparisons-and-pitfalls).

## Recipes

Copy one into `experiments/<name>.yaml`. The experiment's name is its file name. These keys are the same in every recipe:
- **`rounds`:** games per blue × red × map combination
- **`jobs`:** games played in parallel
- **`args`:** any other flag of the single-game runners. The defaults are in `configs/configs.yaml`. `true` passes `--<flag>`, `false` passes `--no-<flag>`.
- **`map_args`** (optional): per-map overrides of `args`, e.g. `{basesWorkers16x16: {max_steps: 4000}}`. `experiments/bot_baselines.yaml` uses it.
- **`batches`** (optional): play the whole grid this many times in a row, each batch starting when the previous one is over. SEER players recall only the experience of earlier batches, so every game of a batch sees the same pool.

**Compare methods** (one model, same opponents and map). `experiments/qwen3_8b_prompts.yaml` is a full example.

```yaml
blue: [Qwen/Qwen3-8B@zero_shot, Qwen/Qwen3-8B@few_shot, Qwen/Qwen3-8B@few_shot_w_tips, Qwen/Qwen3-8B@few_shot_w_reflect]
red: [workerRushAI, lightRushAI, coacAI]
maps: [basesWorkers8x8]
rounds: 20
jobs: 4
args: {max_steps: 2000, tasks_update_interval: 100, temperature: 0.7}
```

**Compare models** (one method):

```yaml
blue: [Qwen/Qwen3-8B@few_shot, deepseek-chat@few_shot, gpt-4o@few_shot]
red: [workerRushAI, lightRushAI, coacAI]
maps: [basesWorkers8x8]
rounds: 20
```

**Opponent ladder**, one agent against every bot, from weak to strong:

```yaml
blue: [Qwen/Qwen3-8B@few_shot]
red: [passiveAI, randomAI, randomBiasedAI, workerRushAI, lightRushAI, naiveMCTSAI, coacAI, mayari]
maps: [basesWorkers8x8]
rounds: 20
```

**Map generalization.** Use `zero_shot` or a non-tips SEER method (`seer`, `seer_opp`, `seer_v2`, `seer_fb`, `seer_opp_fb`, `seer_eb`, `seer_opp_eb`), which run on every map without a `_few_shot.yaml`:

```yaml
blue: [Qwen/Qwen3-8B@zero_shot]
red: [workerRushAI, coacAI]
maps: [basesWorkers8x8, basesWorkers16x16, TwoBasesWorkers8x8, melee8x8Mixed4]
rounds: 10
```

**LLM vs LLM.**
- A grid with the same players on both sides plays every pairing in both seatings. It also plays the mirror games, A vs A. The report leaves those out of the player scores, but their blue/red results show the side bias.
- To skip the mirror games, write one file with `blue: [A]`, `red: [B]` and another with `blue: [B]`, `red: [A]`, then evaluate both folders together.

```yaml
blue: [Qwen/Qwen3-8B@few_shot, deepseek-chat@few_shot]
red: [Qwen/Qwen3-8B@few_shot, deepseek-chat@few_shot]
maps: [basesWorkers8x8]
rounds: 10
```

**Self-improvement (SEER).** `experiments/seer_8x8.yaml` (and `seer_opp_8x8.yaml`, `seer_v2_8x8.yaml`, `seer_fb_8x8.yaml`, `seer_opp_fb_8x8.yaml`) plays SEER in 10 batches of 20 games against the same bots and with the same arguments as `experiments/qwen3_8b_thinking_cmp.yaml`. The report gets a "By batch" table. To plot the score per batch, with the other experiment's methods as flat baselines:

```bash
uv sync --extra plot   # matplotlib
python -m benchmark.plot_batches runs/seer_8x8 [runs/seer_opp_8x8] --baselines runs/qwen3_8b_thinking_cmp \
  --players Qwen/Qwen3-8B@zero_shot Qwen/Qwen3-8B@few_shot Qwen/Qwen3-8B@few_shot_w_tips
# -> runs/seer_8x8/self_improvement.png
```

- A batch of 20 games scores within about ±0.2, so read the 3-point moving average and the overall score, not single batches.
- To measure the learned pool without changing it, play more games with `args: {freeze_experience: true, experience_dir: runs/seer_8x8/experience}` in a new experiment without `batches`, using the same `model@method` player name (whose pool file is `<player>.jsonl`). The sweep stops before any game if that file is missing or has no plans of a map, instead of letting the games recall from the seeds alone.

**Bot baselines.** `experiments/bot_baselines.yaml` plays every bot against every bot. It needs no API key.
- Merge its folder with an LLM experiment (`python -m benchmark.evaluate runs/<llm_exp> runs/bot_baselines`).
- The head-to-head table then compares the agent with the bots against the same opponents, e.g. both "Qwen3 vs coacAI" and "workerRushAI vs coacAI".

## Reading the report

`summary.md` (`benchmark/evaluate.py`) has up to six parts.

**Header:**
- the experiments and the number of games
- how many games blue won, red won or drew. This is the side bias: a map or bot pairing that favors one side shows up here.
- **games with LLM API errors:** the API call failed for some plans, so the agent had no tasks until its next plan and played weaker than it should. The report lists the matches affected.
- **runs without a result:** the game crashed, was killed or is still running. These runs are listed and not counted.

**Leaderboard.** Each player is scored from its own side over all its games, on either side, against any opponent and on any map:
- a win counts 1, a draw 0.5 and a loss 0
- score = (wins + draws / 2) / games
- **95% CI:** the 95% Wilson interval of the score, i.e. how much the score could move with more games. If two players' intervals overlap a lot, you can't tell them apart yet.
- **Mirror games**, a player against itself, are left out.

**Head to head.** Each cell is the row player's score against the column player, with the number of games. It's empty when the two never met. Read this table, not the leaderboard, when players had different opponents.

**By map.** Each player's score on each map. It appears only when there is more than one map.

**By batch.** Each player's score in each sweep batch. It appears only for sweeps run with `batches:`. Plot it with `python -m benchmark.plot_batches`.

**Game statistics.** The means per game for the player's own side:

| Column | Meaning |
| --- | --- |
| `end_step` | step the game ended. A game that reached `max_steps` ends at `max_steps - 1` and is a draw. |
| `unit_production` | units and buildings the side made |
| `unit_kills` / `unit_losses` | enemy units destroyed / own units lost |
| `damage_dealt` / `damage_taken` | HP the enemy lost / HP the side lost; a destroyed unit's remaining HP counts too |
| `resources_spent` | cost of what was made: worker 1, light, heavy and ranged 2, barracks 5, base 10 |
| `resources_harvested` | resources at the end + spent − resources at the start |

**`results.csv`** has one row per game, for your own analysis (pandas, a spreadsheet):
- `experiment`, `match`, `blue`, `red`, `map`, `round`, `batch` (blank if not a batched sweep)
- `winner` (blue / red / draw), `point` (+1 / −1 / 0 from blue's side)
- `end_step`, `llm_errors` (plans whose LLM call failed)
- `blue_*` and `red_*`, the statistics above for each side

**`results.log`** is the older text report: the points of each match from blue's side, and the final statistics of each game.

## Fair comparisons and pitfalls

- **Compare like with like.** A score depends on the opponents and maps. Inside one experiment, every blue player meets the same reds on the same maps the same number of times. Across merged experiments that may not hold, so use the head-to-head table.
- **Play enough games.**
  - For a score near 0.5, the 95% interval is about ±0.33 with 5 games, ±0.20 with 20 and ±0.10 with 100.
  - Plan for 20 or more games per pairing before calling one method better than another.
  - Some bot pairings may play the same game every round; more rounds add nothing there.
- **Sides.** Against a bot, the LLM always plays blue, because the environment only lets Python control blue against a bot. Bot vs bot and LLM vs LLM can be played in both seatings: list the players on both sides and check the side bias in the header.
- **Draws.** Draws mostly come from reaching `max_steps`. If many games are draws, raise `max_steps` instead of reading the draws as skill.
- **API errors.** Games with `llm_errors > 0` measure the API, not the agent.
  - If the provider rate-limits, lower `jobs`.
  - To redo the affected games, delete their run folders and replay them with the single-game runner and `--exp <name>`. The sweep's `--dry_run` prints the exact commands.
- **Reruns add rounds.** Running an experiment again adds games to the same folder.
  - With `batches`, a rerun numbers its batches from 1 again and adds to the same experience pool: its batch b recalls the batches before b of both runs. Use a new file name instead.
  - When you change settings (`max_steps`, the interval, temperature, a prompt), use a new file name, so the folder holds one setting.
  - Each run's `configs.yaml` records its arguments.
- **Prompts.** Editing `configs/prompts/*.yaml` or `llm_agents/prompts.py` changes the benchmark. Results from before and after are not comparable.
- **Known grounding problems.** These hurt LLM players only.
  - On `basesWorkers8x8Obstacle` the walls are not in the observation text.
  - On multi-base maps, a worker carrying resources can get stuck or go to the wrong base.

## Extending

- **A bot:** add its function from `gym_microrts/microrts_ai.py` to `AI_MAPPING` in `benchmark/utils.py`. A bot from a new jar also needs the jar in `gym_microrts/microrts/lib/bots/` and a function in `microrts_ai.py`.
- **A method:** write a class with `run(obs_text) -> reply` in `llm_agents/methods.py` and add it to `METHODS`; see the module's docstring for the contract. It is then a valid `--blue_method` and can be used in experiments.
- **A map:** put the map XML under `gym_microrts/microrts/maps/` and add it to `MAPS`. For methods other than `zero_shot`, `seer`, and `seer_opp`, also write `configs/prompts/<map>_few_shot.yaml` with `EXAMPLES` and `TIPS`.
- **A model provider:** add a branch to `make_llm` in `llm_agents/llm.py`.
