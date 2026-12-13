RESOURCES_COST_MAP = {
    "worker": 1,
    "light": 2,
    "heavy": 2,
    "ranged": 2,
    "base": 10,
    "barrack": 5,
}

METRICS = [
    "unit_production",
    "unit_kills",
    "unit_losses",
    "damage_dealt",
    "damage_taken",
    "resources_spent",
    "resources_harvested",
]


class Metric:
    """Per-game statistics of both sides, updated from consecutive obs_dicts."""

    def __init__(self, obs_dict):
        self.metric = {side: dict.fromkeys(METRICS, 0) for side in ("blue", "red")}
        self.init_resources = {side: obs_dict[side]["resources"] for side in ("blue", "red")}

    def update(self, new_obs: dict, old_obs: dict):
        for side in ("blue", "red"):
            new_units = {k: u for k, u in new_obs[side].items() if k != "resources"}
            old_units = {k: u for k, u in old_obs[side].items() if k != "resources"}
            m = self.metric[side]
            for unit_id, unit in new_units.items():
                if unit_id in old_units:
                    m["damage_taken"] += old_units[unit_id]["hp"] - unit["hp"]
                else:  # new unit
                    m["unit_production"] += 1
                    m["resources_spent"] += RESOURCES_COST_MAP[unit["type"]]
            lost = [u for k, u in old_units.items() if k not in new_units]
            m["damage_taken"] += sum(u["hp"] for u in lost)
            m["unit_losses"] += len(lost)
            m["resources_harvested"] = (
                new_obs[side]["resources"] + m["resources_spent"] - self.init_resources[side]
            )
        for side, enemy in (("blue", "red"), ("red", "blue")):
            self.metric[side]["damage_dealt"] = self.metric[enemy]["damage_taken"]
            self.metric[side]["unit_kills"] = self.metric[enemy]["unit_losses"]

    def display(self):
        """Print the table; extract_results reads its Blue and Red rows."""
        output = (f"{'Team':<12} {'Unit Production':<16} {'Unit Kills':<12} {'Unit Losses':<12} "
                f"{'Damage Dealt':<14} {'Damage Taken':<14} {'Resources Spent':<16} {'Resources Harvested':<18}\n")
        output += "-" * 115 + "\n"
        for team, stats in self.metric.items():
            output += (f"{team.capitalize():<12} {stats['unit_production']:<16} {stats['unit_kills']:<12} {stats['unit_losses']:<12} "
                    f"{stats['damage_dealt']:<14} {stats['damage_taken']:<14} {stats['resources_spent']:<16} {stats['resources_harvested']:<18}\n")
        print(output)
