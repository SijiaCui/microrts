#!/bin/bash
# Batch runs. Edit the lists below, then: bash benchmark/run.sh
# Summarize afterwards with: python -m benchmark.extract_results runs_<model>_vs_rule

models=("Qwen/Qwen3-8B")
prompts=("zero_shot" "zero_shot_w_tips" "few_shot" "few_shot_w_tips")
bots=("randomBiasedAI" "lightRushAI" "naiveMCTSAI" "workerRushAI" "coacAI")
rounds=5
map_index=3  # see CHOSEN_MAPS in benchmark/utils.py

# LLM vs AI bot
for model in "${models[@]}"; do
    for i in $(seq 1 $rounds); do
        for prompt in "${prompts[@]}"; do
            for bot in "${bots[@]}"; do
                echo "[$model ($prompt) vs $bot] round $i"
                python -m benchmark.llm_vs_aibot --blue "$model" --blue_prompt "$prompt" --red "$bot" --map_index $map_index
            done
        done
    done
done

# AI bot vs AI bot
# for blue in "${bots[@]}"; do
#     for red in "${bots[@]}"; do
#         for i in $(seq 1 $rounds); do
#             echo "[$blue vs $red] round $i"
#             python -m benchmark.aibot_vs_aibot --blue "$blue" --red "$red" --map_index $map_index
#         done
#     done
# done

# LLM vs LLM (every model and prompt against every other)
# for i in $(seq 1 $rounds); do
#     for blue in "${models[@]}"; do
#         for red in "${models[@]}"; do
#             for blue_prompt in "${prompts[@]}"; do
#                 for red_prompt in "${prompts[@]}"; do
#                     echo "[$blue ($blue_prompt) vs $red ($red_prompt)] round $i"
#                     python -m benchmark.llm_vs_llm --blue "$blue" --blue_prompt "$blue_prompt" --red "$red" --red_prompt "$red_prompt" --map_index $map_index
#                 done
#             done
#         done
#     done
# done
