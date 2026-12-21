#!/usr/bin/env python3
"""Generate formal experiment YAMLs for the 2026-12-16 overnight B200 campaign.

Covers 3 pillars:
1. Qwen3 3-seed scaling completion (s2, s3 on 8x8 for 0.6B-32B), cross-model experience
   transfer (8B champion pool -> all 6 sizes; 1.7B -> 32B), and seer_hybrid_v2 validation
   (32B zero-retraining rescue + 3-seed online/frozen on 8B & 32B).
2. Cross-map scaling: melee8x8Mixed6 (1.7B, 4B, 14B, 32B), basesWorkers16x16 (4B, 8B, 14B,
   32B + 4-way copy-vs-adapt causal ablation on 32B), and multi-base TwoBasesWorkers8x8
   (bot ladder + 8B + 32B).
3. Cross-family & frontier generalization: Meta-Llama-3.1-8B-Instruct (incl. cross-family
   transfer from Qwen3-8B pool + melee6), Qwen2.5-7B-Instruct, Qwen2.5-32B-Instruct, and
   Qwen2.5-72B-Instruct (8x8 + 16x16).
"""
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent.parent / "experiments"

BOTS_5 = "[randomBiasedAI, lightRushAI, naiveMCTSAI, workerRushAI, coacAI]"
BOTS_6 = "[randomBiasedAI, lightRushAI, naiveMCTSAI, workerRushAI, coacAI, mayari]"
BOTS_ALL = "[randomBiasedAI, randomAI, passiveAI, workerRushAI, lightRushAI, coacAI, naiveMCTSAI, mayari]"

QWEN3_MODELS = [
    ("Qwen/Qwen3-0.6B", "qwen3_0.6b"),
    ("Qwen/Qwen3-1.7B", "qwen3_1.7b"),
    ("Qwen/Qwen3-4B", "qwen3_4b"),
    ("Qwen/Qwen3-8B", "qwen3_8b"),
    ("Qwen/Qwen3-14B", "qwen3_14b"),
    ("Qwen/Qwen3-32B", "qwen3_32b"),
]

POOL_8B_CHAMP = "runs/seer_hybrid_8x8/experience/Qwen-Qwen3-8B@seer_hybrid.jsonl"
POOL_32B_S1_COLLAPSED = "runs/qwen3_32b_seer_hybrid_8x8/experience/Qwen-Qwen3-32B@seer_hybrid.jsonl"
POOL_1P7B_V3 = "runs/qwen3_1.7b_seer_v3_8x8/experience/Qwen-Qwen3-1.7B@seer_v3.jsonl"
POOL_8B_V3_16X16 = "runs/seer_v3_16x16_s2/experience/Qwen-Qwen3-8B@seer_v3.jsonl"


def pfile(model_id: str, method: str) -> str:
    return f"{model_id.replace('/', '-')}@{method}.jsonl"


def map_cfg(map_name: str) -> dict:
    if map_name == "basesWorkers8x8":
        return {"max_steps": 2000, "tasks_update_interval": 100, "max_tokens": 256}
    if map_name == "basesWorkers16x16":
        return {"max_steps": 4000, "tasks_update_interval": 100, "max_tokens": 512}
    if map_name == "melee8x8Mixed6":
        return {"max_steps": 1000, "tasks_update_interval": 50, "max_tokens": 256}
    if map_name == "TwoBasesWorkers8x8":
        return {"max_steps": 2500, "tasks_update_interval": 100, "max_tokens": 256}
    raise ValueError(map_name)


def yaml_baselines(model_id: str, map_name: str, methods: list[str], rounds: int, jobs: int, comment: str) -> str:
    mc = map_cfg(map_name)
    blue_lines = "\n".join(f"  - {model_id}@{m}" for m in methods)
    return f"""# {comment}

blue:
{blue_lines}
red: {BOTS_5}
maps: [{map_name}]
rounds: {rounds}
jobs: {jobs}

args:
  max_steps: {mc['max_steps']}
  tasks_update_interval: {mc['tasks_update_interval']}
  temperature: 0.7
  max_tokens: {mc['max_tokens']}
"""


def yaml_online(model_id: str, method: str, map_name: str, jobs: int, comment: str) -> str:
    mc = map_cfg(map_name)
    return f"""# {comment}

blue: [{model_id}@{method}]
red: {BOTS_5}
maps: [{map_name}]
rounds: 4
batches: 10
jobs: {jobs}

args:
  max_steps: {mc['max_steps']}
  tasks_update_interval: {mc['tasks_update_interval']}
  temperature: 0.7
  max_tokens: {mc['max_tokens']}
"""


def yaml_frozen(model_id: str, method: str, map_name: str, jobs: int, comment: str,
                experience_dir: str = None, experience_file: str = None,
                bots: str = BOTS_6, rounds: int = 20) -> str:
    mc = map_cfg(map_name)
    pool_line = (
        f"  experience_file: {experience_file}"
        if experience_file
        else f"  experience_dir: {experience_dir}"
    )
    return f"""# {comment}

blue: [{model_id}@{method}]
red: {bots}
maps: [{map_name}]
rounds: {rounds}
jobs: {jobs}

args:
  max_steps: {mc['max_steps']}
  tasks_update_interval: {mc['tasks_update_interval']}
  temperature: 0.7
  max_tokens: {mc['max_tokens']}
  freeze_experience: true
{pool_line}
"""


def build_all() -> dict[str, str]:
    files: dict[str, str] = {}

    # -------------------------------------------------------------------------
    # Bot ladder on new multi-base map TwoBasesWorkers8x8
    # -------------------------------------------------------------------------
    files["bot_baselines_twobases.yaml"] = f"""# Rule-based bot round-robin on TwoBasesWorkers8x8 (8 bots x 8 bots x 3 rounds = 192 games).

blue: {BOTS_ALL}
red: {BOTS_ALL}
maps: [TwoBasesWorkers8x8]
rounds: 3
jobs: 8

args:
  max_steps: 2500
  save_replay: false
"""

    # -------------------------------------------------------------------------
    # Pillar 1: Qwen3 3-seed completion (s2, s3) + Cross-model transfer (8x8)
    # -------------------------------------------------------------------------
    for model_id, tag in QWEN3_MODELS:
        for seed in ("s2", "s3"):
            for method in ("seer_v3", "seer_hybrid"):
                on_name = f"{tag}_{method}_8x8_{seed}"
                frz_name = f"{tag}_frozen_{method}_8x8_{seed}"
                files[f"{on_name}.yaml"] = yaml_online(
                    model_id, method, "basesWorkers8x8", jobs=4,
                    comment=f"{method} ({model_id}) online 8x8 replicate {seed} (10 batches x 20 games).",
                )
                files[f"{frz_name}.yaml"] = yaml_frozen(
                    model_id, method, "basesWorkers8x8", jobs=4,
                    experience_dir=f"runs/{on_name}/experience",
                    comment=f"Frozen B10 eval of {on_name} vs 5 training bots + unseen mayari (120 games).",
                )

        # Cross-model transfer: champion 8B seer_hybrid_8x8 pool -> all 6 scales
        for method, mtag in (("seer_v3", "v3"), ("seer_hybrid", "hybrid")):
            tname = f"{tag}_transfer8b_{mtag}_8x8"
            files[f"{tname}.yaml"] = yaml_frozen(
                model_id, method, "basesWorkers8x8", jobs=4,
                experience_file=POOL_8B_CHAMP,
                comment=f"Cross-model transfer: {model_id}@{method} using frozen 8B champion pool (120 games, incl. mayari).",
            )

    # Reverse weak-to-strong transfer: 1.7B's 0.808 pool -> 32B
    files["qwen3_32b_transfer1.7b_hybrid_v2_8x8.yaml"] = yaml_frozen(
        "Qwen/Qwen3-32B", "seer_hybrid_v2", "basesWorkers8x8", jobs=4,
        experience_file=POOL_1P7B_V3,
        comment="Weak-to-strong transfer: Qwen3-32B@seer_hybrid_v2 using Qwen3-1.7B's 0.808 seer_v3 pool (120 games).",
    )

    # Zero-retraining frozen rescue of collapsed 32B s1 pool via seer_hybrid_v2
    files["qwen3_32b_rescue_hybrid_v2_8x8.yaml"] = yaml_frozen(
        "Qwen/Qwen3-32B", "seer_hybrid_v2", "basesWorkers8x8", jobs=4,
        experience_file=POOL_32B_S1_COLLAPSED,
        comment="Causal rescue test: seer_hybrid_v2 (phase-scoped + anti-stall) on exact collapsed 32B s1 pool (0.167 under seer_hybrid).",
    )

    # 3-seed online + frozen validation of seer_hybrid_v2 on 8B and 32B (basesWorkers8x8)
    for model_id, tag in (("Qwen/Qwen3-8B", "qwen3_8b"), ("Qwen/Qwen3-32B", "qwen3_32b")):
        for suffix in ("", "_s2", "_s3"):
            on_name = f"{tag}_seer_hybrid_v2_8x8{suffix}"
            frz_name = f"{tag}_frozen_seer_hybrid_v2_8x8{suffix}"
            files[f"{on_name}.yaml"] = yaml_online(
                model_id, "seer_hybrid_v2", "basesWorkers8x8", jobs=4,
                comment=f"seer_hybrid_v2 ({model_id}) online 8x8{suffix} (phase-scoped EB-LCB + anti-stall).",
            )
            files[f"{frz_name}.yaml"] = yaml_frozen(
                model_id, "seer_hybrid_v2", "basesWorkers8x8", jobs=4,
                experience_dir=f"runs/{on_name}/experience",
                comment=f"Frozen B10 eval of {on_name} vs 6 bots incl. mayari (120 games).",
            )

    # -------------------------------------------------------------------------
    # Pillar 2A: melee8x8Mixed6 zero-seed tactical scaling (1.7B, 4B, 14B, 32B)
    # -------------------------------------------------------------------------
    for model_id, tag in (
        ("Qwen/Qwen3-1.7B", "qwen3_1.7b"),
        ("Qwen/Qwen3-4B", "qwen3_4b"),
        ("Qwen/Qwen3-14B", "qwen3_14b"),
        ("Qwen/Qwen3-32B", "qwen3_32b"),
    ):
        files[f"{tag}_baselines_melee6.yaml"] = yaml_baselines(
            model_id, "melee8x8Mixed6", ["zero_shot"], rounds=10, jobs=5,
            comment=f"Zero-shot baseline ({model_id}) on melee8x8Mixed6 (50 games).",
        )
        for method in ("seer_v3", "seer_hybrid_v2"):
            on_name = f"{tag}_{method}_melee6"
            frz_name = f"{tag}_frozen_{method}_melee6"
            files[f"{on_name}.yaml"] = yaml_online(
                model_id, method, "melee8x8Mixed6", jobs=5,
                comment=f"{method} ({model_id}) zero-seed online learning on melee8x8Mixed6 (200 games).",
            )
            files[f"{frz_name}.yaml"] = yaml_frozen(
                model_id, method, "melee8x8Mixed6", jobs=5,
                experience_dir=f"runs/{on_name}/experience",
                comment=f"Frozen B10 eval of {on_name} vs 6 bots incl. mayari (120 games).",
            )

    # -------------------------------------------------------------------------
    # Pillar 2B: basesWorkers16x16 scaling (4B, 8B, 14B, 32B) + 32B 4-way ablation
    # -------------------------------------------------------------------------
    for model_id, tag in (
        ("Qwen/Qwen3-4B", "qwen3_4b"),
        ("Qwen/Qwen3-14B", "qwen3_14b"),
        ("Qwen/Qwen3-32B", "qwen3_32b"),
    ):
        files[f"{tag}_baselines_16x16.yaml"] = yaml_baselines(
            model_id, "basesWorkers16x16",
            ["zero_shot", "few_shot", "few_shot_w_tips", "few_shot_w_reflect"],
            rounds=5, jobs=4,
            comment=f"Prompt baselines ({model_id}) on basesWorkers16x16 (100 games).",
        )
        v3_name = f"{tag}_seer_v3_16x16"
        hyb_name = f"{tag}_seer_hybrid_v2_16x16"
        files[f"{v3_name}.yaml"] = yaml_online(
            model_id, "seer_v3", "basesWorkers16x16", jobs=4,
            comment=f"seer_v3 ({model_id}) online 16x16 pool builder (200 games).",
        )
        files[f"{hyb_name}.yaml"] = yaml_online(
            model_id, "seer_hybrid_v2", "basesWorkers16x16", jobs=4,
            comment=f"seer_hybrid_v2 ({model_id}) online 16x16 (200 games).",
        )
        v3_pool = f"runs/{v3_name}/experience/{pfile(model_id, 'seer_v3')}"
        files[f"{tag}_frozen_seer_hybrid_v2_from_v3_16x16.yaml"] = yaml_frozen(
            model_id, "seer_hybrid_v2", "basesWorkers16x16", jobs=4,
            experience_file=v3_pool,
            comment=f"Two-stage 16x16 deployment: {model_id}@seer_hybrid_v2 on {v3_name} pool vs 6 bots incl. mayari.",
        )

    # 32B 4-way Copy-vs-Adapt causal ablation on 32B's 16x16 seer_v3 pool
    pool_32b_16 = f"runs/qwen3_32b_seer_v3_16x16/experience/{pfile('Qwen/Qwen3-32B', 'seer_v3')}"
    files["qwen3_32b_frozen_seer_v3_16x16.yaml"] = yaml_frozen(
        "Qwen/Qwen3-32B", "seer_v3", "basesWorkers16x16", jobs=4,
        experience_file=pool_32b_16,
        comment="32B 16x16 Copy-vs-Adapt ablation: top_k=4 + 32B LLM (seer_v3) on 32B v3 pool (120 games).",
    )
    files["qwen3_32b_ablate_topk1_16x16.yaml"] = yaml_frozen(
        "Qwen/Qwen3-32B", "seer_v3_k1", "basesWorkers16x16", jobs=4,
        experience_file=pool_32b_16,
        comment="32B 16x16 Copy-vs-Adapt ablation: top_k=1 + 32B LLM (seer_v3_k1) on 32B v3 pool (120 games).",
    )
    files["qwen3_32b_ablate_copy_top1_16x16.yaml"] = yaml_frozen(
        "Qwen/Qwen3-32B", "seer_v3_copy", "basesWorkers16x16", jobs=6,
        experience_file=pool_32b_16,
        comment="32B 16x16 Copy-vs-Adapt ablation: 0-LLM pure top-1 copy (seer_v3_copy) on 32B v3 pool (120 games).",
    )

    # 8B 16x16 seer_hybrid_v2 (online + two-stage frozen on existing seer_v3_16x16_s2 pool)
    files["qwen3_8b_seer_hybrid_v2_16x16.yaml"] = yaml_online(
        "Qwen/Qwen3-8B", "seer_hybrid_v2", "basesWorkers16x16", jobs=4,
        comment="seer_hybrid_v2 (Qwen3-8B) online 16x16 (200 games).",
    )
    files["qwen3_8b_frozen_seer_hybrid_v2_from_v3_16x16.yaml"] = yaml_frozen(
        "Qwen/Qwen3-8B", "seer_hybrid_v2", "basesWorkers16x16", jobs=4,
        experience_file=POOL_8B_V3_16X16,
        comment="Two-stage 16x16: Qwen3-8B@seer_hybrid_v2 on seer_v3_16x16_s2 pool vs 6 bots incl. mayari (120 games).",
    )

    # -------------------------------------------------------------------------
    # Pillar 2C: Multi-base zero-seed map TwoBasesWorkers8x8 (8B & 32B)
    # -------------------------------------------------------------------------
    for model_id, tag in (("Qwen/Qwen3-8B", "qwen3_8b"), ("Qwen/Qwen3-32B", "qwen3_32b")):
        files[f"{tag}_baselines_twobases.yaml"] = yaml_baselines(
            model_id, "TwoBasesWorkers8x8", ["zero_shot"], rounds=10, jobs=5,
            comment=f"Zero-shot baseline ({model_id}) on multi-base TwoBasesWorkers8x8 (50 games).",
        )
        for method in ("seer_v3", "seer_hybrid_v2"):
            on_name = f"{tag}_{method}_twobases"
            frz_name = f"{tag}_frozen_{method}_twobases"
            files[f"{on_name}.yaml"] = yaml_online(
                model_id, method, "TwoBasesWorkers8x8", jobs=4,
                comment=f"{method} ({model_id}) zero-seed online learning on TwoBasesWorkers8x8 (200 games).",
            )
            files[f"{frz_name}.yaml"] = yaml_frozen(
                model_id, method, "TwoBasesWorkers8x8", jobs=4,
                experience_dir=f"runs/{on_name}/experience",
                comment=f"Frozen B10 eval of {on_name} vs 6 bots incl. mayari (120 games).",
            )

    # -------------------------------------------------------------------------
    # Pillar 3: Cross-Family & Frontier Models (Llama-3.1-8B, Qwen2.5-7B/32B/72B)
    # -------------------------------------------------------------------------
    cross_family_8x8 = [
        ("LLM-Research/Meta-Llama-3.1-8B-Instruct", "llama3.1_8b", 5),
        ("Qwen/Qwen2.5-7B-Instruct", "qwen2.5_7b", 5),
        ("Qwen/Qwen2.5-32B-Instruct", "qwen2.5_32b", 4),
        ("Qwen/Qwen2.5-72B-Instruct", "qwen2.5_72b", 4),
    ]
    for model_id, tag, jobs in cross_family_8x8:
        files[f"{tag}_baselines_8x8.yaml"] = yaml_baselines(
            model_id, "basesWorkers8x8",
            ["zero_shot", "few_shot", "few_shot_w_tips", "few_shot_w_reflect"],
            rounds=5, jobs=jobs,
            comment=f"Prompt baselines ({model_id}) on basesWorkers8x8 (100 games).",
        )
        for method in ("seer_v3", "seer_hybrid_v2"):
            on_name = f"{tag}_{method}_8x8"
            frz_name = f"{tag}_frozen_{method}_8x8"
            files[f"{on_name}.yaml"] = yaml_online(
                model_id, method, "basesWorkers8x8", jobs=jobs,
                comment=f"{method} ({model_id}) online learning on basesWorkers8x8 (200 games).",
            )
            files[f"{frz_name}.yaml"] = yaml_frozen(
                model_id, method, "basesWorkers8x8", jobs=jobs,
                experience_dir=f"runs/{on_name}/experience",
                comment=f"Frozen B10 eval of {on_name} vs 6 bots incl. mayari (120 games).",
            )

    # Cross-family transfer: Qwen3-8B champion pool -> Meta-Llama-3.1-8B-Instruct!
    for method, mtag in (("seer_v3", "v3"), ("seer_hybrid_v2", "hybrid_v2")):
        files[f"llama3.1_8b_transfer_qwen8b_{mtag}_8x8.yaml"] = yaml_frozen(
            "LLM-Research/Meta-Llama-3.1-8B-Instruct", method, "basesWorkers8x8", jobs=5,
            experience_file=POOL_8B_CHAMP,
            comment=f"Cross-family experience transfer: Llama-3.1-8B@{method} using Qwen3-8B champion pool (120 games).",
        )

    # Llama-3.1-8B on melee8x8Mixed6 (zero-seed non-Qwen tactical verification)
    files["llama3.1_8b_baselines_melee6.yaml"] = yaml_baselines(
        "LLM-Research/Meta-Llama-3.1-8B-Instruct", "melee8x8Mixed6", ["zero_shot"], rounds=10, jobs=5,
        comment="Zero-shot baseline (Meta-Llama-3.1-8B-Instruct) on melee8x8Mixed6 (50 games).",
    )
    for method in ("seer_v3", "seer_hybrid_v2"):
        on_name = f"llama3.1_8b_{method}_melee6"
        files[f"{on_name}.yaml"] = yaml_online(
            "LLM-Research/Meta-Llama-3.1-8B-Instruct", method, "melee8x8Mixed6", jobs=5,
            comment=f"{method} (Llama-3.1-8B) zero-seed online learning on melee8x8Mixed6 (200 games).",
        )
        files[f"llama3.1_8b_frozen_{method}_melee6.yaml"] = yaml_frozen(
            "LLM-Research/Meta-Llama-3.1-8B-Instruct", method, "melee8x8Mixed6", jobs=5,
            experience_dir=f"runs/{on_name}/experience",
            comment=f"Frozen B10 eval of {on_name} vs 6 bots incl. mayari (120 games).",
        )

    # Qwen2.5-72B-Instruct on basesWorkers16x16 (frontier 72B macro test + copy-vs-adapt!)
    files["qwen2.5_72b_baselines_16x16.yaml"] = yaml_baselines(
        "Qwen/Qwen2.5-72B-Instruct", "basesWorkers16x16",
        ["zero_shot", "few_shot", "few_shot_w_tips", "few_shot_w_reflect"],
        rounds=5, jobs=4,
        comment="Prompt baselines (Qwen2.5-72B-Instruct) on basesWorkers16x16 (100 games).",
    )
    files["qwen2.5_72b_seer_v3_16x16.yaml"] = yaml_online(
        "Qwen/Qwen2.5-72B-Instruct", "seer_v3", "basesWorkers16x16", jobs=4,
        comment="seer_v3 (Qwen2.5-72B-Instruct) online 16x16 pool builder (200 games).",
    )
    pool_72b_16 = f"runs/qwen2.5_72b_seer_v3_16x16/experience/{pfile('Qwen/Qwen2.5-72B-Instruct', 'seer_v3')}"
    files["qwen2.5_72b_frozen_seer_hybrid_v2_from_v3_16x16.yaml"] = yaml_frozen(
        "Qwen/Qwen2.5-72B-Instruct", "seer_hybrid_v2", "basesWorkers16x16", jobs=4,
        experience_file=pool_72b_16,
        comment="Two-stage 16x16: Qwen2.5-72B@seer_hybrid_v2 on 72B seer_v3 pool vs 6 bots incl. mayari.",
    )
    files["qwen2.5_72b_ablate_copy_top1_16x16.yaml"] = yaml_frozen(
        "Qwen/Qwen2.5-72B-Instruct", "seer_v3_copy", "basesWorkers16x16", jobs=6,
        experience_file=pool_72b_16,
        comment="72B 16x16 Copy-vs-Adapt ablation: 0-LLM pure top-1 copy on 72B seer_v3 pool (120 games).",
    )

    return files


def main() -> None:
    files = build_all()
    for name, content in sorted(files.items()):
        (EXP_DIR / name).write_text(content, encoding="utf-8")
    print(f"Generated {len(files)} overnight experiment configs in {EXP_DIR}")


if __name__ == "__main__":
    main()
