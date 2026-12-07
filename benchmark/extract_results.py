import os
import sys

NORM_MODEL_NAME_MAP = {
    "Qwen2-72B-Instruct": "Qwen2-72B-Instruct",
    "deepseek-chat": "DeepSeek V2.5",
    "gpt-4o-mini": "GPT-4o mini",
    "gpt-4o": "GPT-4o",
    "gemini-1.5-flash-002": "Gemini 1.5 Flash",
    "gpt-3.5-turbo": "GPT-3.5 Turbo",
    "claude-3-5-sonnet-20240620": "Claude 3.5 Sonnet",
    "claude-3-haiku-20240307": "Claude 3 Haiku",
}

UNIT_PRODUCTION = 0
UNIT_KILLS = 1
UNIT_LOSSES = 2
DAMAGE_DEALT = 3
DAMAGE_TAKEN = 4
RESOURCES_SPENT = 5
RESOURCES_HARVESTED = 6


def extract_results(runs_dir, filename=None):
    """
    {
        'few_shot vs workerRushAI': {
            'point': -5
            'round 1': {
                'winner': ...,
                'detail': ...,
                'game_time': ...,
                'point': ...,
                'metrics': ...
            }
            'round 2': ...
        }
        'few_shot vs coacAI': ...
    }
    """
    results_list = {}
    matches = os.listdir(runs_dir)
    for match in matches:
        if not os.path.isdir(os.path.join(runs_dir, match)):
            continue
        match_name = match.replace("_vs_", " vs ")
        results_list[match_name] = {}
        point = 0  # total point of one match
        metrics = []  # avg metrics of all rounds in one match
        for run in os.listdir(os.path.join(runs_dir, match)):
            result = get_result(os.path.join(runs_dir, match, run))
            if result:
                results_list[match_name].update(result)
                point += (
                    list(result.values())[0]["point"]
                    if list(result.values())[0]["point"] is not None
                    else 0
                )
                results_list[match_name]["point"] = point
    if filename is not None:
        write_results(results_list, filename)
    return results_list


def write_results(results_list, filename):
    with open(filename, "w") as f:
        f.write("=" * 80 + "\n")
        f.write(" " * 32 + "Matches Overview\n")
        f.write("=" * 80 + "\n\n")
        for match, results in sorted(results_list.items()):
            f.write(f"{match} -> {results.get('point', '')}\n")
            for round_index, result in sorted(results.items()):
                if "round" in round_index:
                    f.write(f"{round_index} winner: {result['winner']}\n")
            f.write("\n")
        f.write("\n" + "=" * 80 + "\n")
        f.write(" " * 32 + "Matches Details\n")
        f.write("=" * 80 + "\n\n")
        for match, results in sorted(results_list.items()):
            f.write(match + "\n")
            for round_index, result in sorted(results.items()):
                if "round" in round_index:
                    f.write(f"{round_index} detail: \n{result['detail']}\n")


def get_result(run_dir):
    """
    {
        'round 2':
        {
            'winner': 'workerRushAI',
            'detail': 'Game over at 1334 step! The winner is workerRushAI...'},
            'game_time': 1334,
            'point': -1,
            'metrics': [17, 24, 19, 32, 31, 21, 19]
        }
    }
    """
    round_index = run_dir.split("_")[-1]
    result = {}
    log_path = os.path.join(run_dir, "run.log")
    if not os.path.exists(log_path):
        return result
    with open(log_path, "r") as f:
        text = f.read()
    if "Game over" in text:
        detail = "Game over" + text.split("Game over")[-1]
        winner = (
            detail.split("The winner is ")[-1].split("\n")[0]
            if "The winner is" in detail
            else "draw"
        )
        result[f"round {round_index}"] = {"winner": winner, "detail": detail}
        blue_metrics = filter(None, detail.split("Blue")[-1].split("\n")[0].split(" "))
        blue_metrics = [int(x) for x in blue_metrics]
        red_metrics = filter(None, detail.split("Red")[-1].split("\n")[0].split(" "))
        red_metrics = [int(x) for x in red_metrics]
        game_time = int(detail.split("Game over at ")[-1].split(" step")[0])
        point = None
        if winner == "draw":
            point = 0
        else:
            blue, red = run_dir.split("/")[-2].split("_vs_")
            if "blue" in winner or blue in winner:
                point = 1
            elif "red" in winner or red in winner:
                point = -1
        result[f"round {round_index}"]["game_time"] = game_time
        result[f"round {round_index}"]["point"] = point
        result[f"round {round_index}"]["metrics"] = {}
        result[f"round {round_index}"]["metrics"]["blue"] = blue_metrics
        result[f"round {round_index}"]["metrics"]["red"] = red_metrics
    return result


if __name__ == "__main__":
    # python -m benchmark.extract_results RUNS_DIR [RESULTS_FILE]
    runs_dir = sys.argv[1]
    filename = sys.argv[2] if len(sys.argv) > 2 else os.path.join(runs_dir, "results.log")
    extract_results(runs_dir, filename)
    print(open(filename).read())
