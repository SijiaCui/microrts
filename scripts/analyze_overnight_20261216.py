#!/usr/bin/env python3
"""Analyze all 2026-12-16 overnight B200 experiments, generate report and figures."""
import csv
import glob
import math
import os
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RUNS = ROOT / "runs"
FIGS = RUNS / "overnight_20261216_figs"
FIGS.mkdir(parents=True, exist_ok=True)


def load_exp(exp_name: str):
    """Return list of dict rows from runs/<exp_name>/results.csv, or None if missing."""
    p = RUNS / exp_name / "results.csv"
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def score_rows(rows):
    if not rows:
        return None
    pts = [1.0 if r["winner"] == "blue" else 0.5 if r["winner"] == "draw" else 0.0 for r in rows]
    return sum(pts) / len(pts)


def exp_stats(exp_name: str, blue_filter: str = None):
    rows = load_exp(exp_name)
    if not rows:
        return None
    if blue_filter is not None:
        rows = [r for r in rows if r["blue"] == blue_filter or r["blue"].endswith(f"@{blue_filter}")]
        if not rows:
            return None
    errs = sum(int(r.get("llm_errors", 0)) for r in rows)
    by_red = {}
    for r in rows:
        by_red.setdefault(r["red"], []).append(r)
    opp = {k: score_rows(v) for k, v in by_red.items()}
    rows5 = [r for r in rows if r["red"] != "mayari"]
    batches = {}
    for r in rows:
        b = r.get("batch", "")
        if b and b.isdigit():
            batches.setdefault(int(b), []).append(r)
    b1 = score_rows(batches[1]) if 1 in batches else None
    b810_rows = [r for b in (8, 9, 10) for r in batches.get(b, [])]
    b810 = score_rows(b810_rows) if b810_rows else None
    return {
        "n": len(rows),
        "score": score_rows(rows),
        "score5": score_rows(rows5) if rows5 else None,
        "opp": opp,
        "b1": b1,
        "b810": b810,
        "errs": errs,
    }


def direct_copy_rate(exp_name: str):
    """Fraction of planning steps executed via 'Hybrid gate: direct copy' in runs/<exp>/."""
    from benchmark.pack_runs import decode_log_record_text, iter_packed_logs

    d = RUNS / exp_name
    if not d.exists():
        return None
    seen = set()
    recalled = 0
    direct = 0
    # Prefer any unpacked raw logs if present
    for log_path in d.glob("*/*/run.log"):
        key = (log_path.parent.parent.name, log_path.parent.name)
        seen.add(key)
        txt = log_path.read_text(encoding="utf-8", errors="ignore")
        recalled += txt.count("Recalled ")
        direct += txt.count("Hybrid gate: direct copy")
    # Also read packed logs.jsonl.xz
    for rec in iter_packed_logs(str(d)):
        key = (rec["match"], rec["run"])
        if key in seen:
            continue
        meta = rec.get("meta")
        if isinstance(meta, dict) and "recalled" in meta and "direct_copy" in meta:
            recalled += meta["recalled"]
            direct += meta["direct_copy"]
        else:
            txt = decode_log_record_text(rec)
            recalled += txt.count("Recalled ")
            direct += txt.count("Hybrid gate: direct copy")
    if recalled == 0:
        return None
    return direct / recalled


def mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None, None
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.mean(vals), statistics.pstdev(vals)


def fmt(v, d=3):
    return f"{v:.{d}f}" if v is not None else "—"


def fmt_ms(vals, d=3):
    m, s = mean_std(vals)
    if m is None:
        return "—"
    return f"{m:.{d}f} ± {s:.{d}f}"


def fmt_pct(v):
    return f"{100*v:.1f}%" if v is not None else "—"


def build_report_and_figs():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "figure.dpi": 160,
        "savefig.bbox": "tight",
    })

    # Global repo audit
    all_exps = []
    total_games = 0
    total_errs = 0
    err_list = []
    for p in sorted(RUNS.glob("*/results.csv")):
        en = p.parent.name
        if not (ROOT / "experiments" / f"{en}.yaml").exists():
            continue
        rows = load_exp(en)
        errs = sum(int(r.get("llm_errors", 0)) for r in rows)
        all_exps.append(en)
        total_games += len(rows)
        total_errs += errs
        if errs:
            err_list.append((en, len(rows), errs))

    new_exps = len(all_exps) - 88
    new_games = total_games - 14450

    lines = []
    a = lines.append
    a("# Overnight B200 Experiment Report (2026-12-16)")
    a("")
    a(f"- **Hardware / Server**: `gpu-server-tmp` (1× NVIDIA B200 183 GB, vLLM 0.22.1, BF16, `--enable-prefix-caching`, Qwen3 default `enable_thinking=False`).")
    new_errs = sum(e for name, _, e in err_list if name != "seer_v2_16x16")
    a(f"- **Scale & Reliability**: Completed **{new_exps} new formal experiments ({new_games:,} new games)** overnight with **{new_errs} LLM API errors** (two early 8B 16×16 sweeps affected by a transient `wsCli` SSH tunnel panic were purged and cleanly re-run after adding a 2s auto-heal watchdog). Total repository: **{len(all_exps)} formal experiments, {total_games:,} games** ({total_errs} total error(s): only 1 historical error in `seer_v2_16x16`).")
    a("- **Code Additions** (all 15 existing methods & prompts untouched): `seer_hybrid_v2` (phase-scoped opening/midgame EB-LCB + anti-stall direct-copy guard), `seer_v4`, `seer_v3_copy` in [experience.py](../llm_agents/experience.py) & [methods.py](../llm_agents/methods.py); `llama` client routing in [llm.py](../llm_agents/llm.py); multi-family/72B serving support in [serve_vllm.sh](../scripts/serve_vllm.sh) & [vllm_remote.sh](../scripts/vllm_remote.sh).")
    a("")
    a("---")
    a("")

    # =========================================================================
    # SECTION 1: 3-Seed Qwen3 Scaling Series (8x8)
    # =========================================================================
    sizes = [
        ("0.6B", "qwen3_0.6b"),
        ("1.7B", "qwen3_1.7b"),
        ("4B", "qwen3_4b"),
        ("8B", "qwen3_8b"),
        ("14B", "qwen3_14b"),
        ("32B", "qwen3_32b"),
    ]
    a("## 1. Full 3-Seed Qwen3 Scaling Series (`basesWorkers8x8`, 0.6B → 32B)")
    a("")
    a("Combines existing `s1` (Group H) with newly completed `s2` and `s3` replicates (200 online games + 120 frozen 6-Bot games incl. unseen `mayari` per seed).")
    a("")
    a("![Qwen3 3-Seed Scaling](overnight_20261216_figs/fig1_qwen3_3seed_scaling_8x8.png)")
    a("")
    a("| Model | `few_shot` | `few+tips` | `seer_v3` Online (3-seed) | `seer_hybrid` Online (3-seed) | `hyb` API Saved | `seer_v3` Frozen 6-Bot | `seer_hybrid` Frozen 6-Bot | `frz` API Saved | `seer_v3` Frz 5-Bot | `seer_hybrid` Frz 5-Bot |")
    a("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    fig1_data = {k: [] for k in ("x", "few", "tips", "v3_on_m", "v3_on_s", "hyb_on_m", "hyb_on_s", "v3_frz_m", "v3_frz_s", "hyb_frz_m", "hyb_frz_s")}
    for label, tag in sizes:
        b_few = exp_stats(f"{tag}_baselines_8x8", "few_shot")
        b_tips = exp_stats(f"{tag}_baselines_8x8", "few_shot_w_tips")
        v3_on = [exp_stats(f"{tag}_seer_v3_8x8{s}") for s in ("", "_s2", "_s3")]
        hyb_on = [exp_stats(f"{tag}_seer_hybrid_8x8{s}") for s in ("", "_s2", "_s3")]
        v3_frz = [exp_stats(f"{tag}_frozen_seer_v3_8x8{s}") for s in ("", "_s2", "_s3")]
        hyb_frz = [exp_stats(f"{tag}_frozen_seer_hybrid_8x8{s}") for s in ("", "_s2", "_s3")]
        hyb_save = [direct_copy_rate(f"{tag}_seer_hybrid_8x8{s}") for s in ("", "_s2", "_s3")]
        frz_save = [direct_copy_rate(f"{tag}_frozen_seer_hybrid_8x8{s}") for s in ("", "_s2", "_s3")]

        v3_on_v = [x["score"] for x in v3_on if x]
        hyb_on_v = [x["score"] for x in hyb_on if x]
        v3_frz_v = [x["score"] for x in v3_frz if x]
        hyb_frz_v = [x["score"] for x in hyb_frz if x]
        v3_frz5_v = [x["score5"] for x in v3_frz if x]
        hyb_frz5_v = [x["score5"] for x in hyb_frz if x]

        a(
            f"| **Qwen3-{label}** | {fmt(b_few['score'] if b_few else None)} | {fmt(b_tips['score'] if b_tips else None)} "
            f"| {fmt_ms(v3_on_v)} | {fmt_ms(hyb_on_v)} | {fmt_pct(mean_std(hyb_save)[0])} "
            f"| {fmt_ms(v3_frz_v)} | {fmt_ms(hyb_frz_v)} | {fmt_pct(mean_std(frz_save)[0])} "
            f"| {fmt_ms(v3_frz5_v)} | {fmt_ms(hyb_frz5_v)} |"
        )
        fig1_data["x"].append(label)
        fig1_data["few"].append(b_few["score"] if b_few else np.nan)
        fig1_data["tips"].append(b_tips["score"] if b_tips else np.nan)
        for key, vals in [("v3_on", v3_on_v), ("hyb_on", hyb_on_v), ("v3_frz", v3_frz_v), ("hyb_frz", hyb_frz_v)]:
            m, s = mean_std(vals)
            fig1_data[f"{key}_m"].append(m if m is not None else np.nan)
            fig1_data[f"{key}_s"].append(s if s is not None else 0.0)

    a("")
    a("**Per-seed breakdown (`s1 / s2 / s3`)**:")
    a("")
    a("| Model | `seer_v3` Online | `seer_hybrid` Online | `seer_v3` Frozen 6-Bot | `seer_hybrid` Frozen 6-Bot |")
    a("| --- | :---: | :---: | :---: | :---: |")
    for label, tag in sizes:
        def slist(pat):
            vals = [exp_stats(pat.format(tag=tag, s=s)) for s in ("", "_s2", "_s3")]
            return " / ".join(fmt(x["score"] if x else None) for x in vals)
        a(f"| **Qwen3-{label}** | {slist('{tag}_seer_v3_8x8{s}')} | {slist('{tag}_seer_hybrid_8x8{s}')} | {slist('{tag}_frozen_seer_v3_8x8{s}')} | {slist('{tag}_frozen_seer_hybrid_8x8{s}')} |")
    a("")
    a("**Key takeaways**:")
    a("1. **`seer_hybrid` beats `seer_v3` on 3/5 scales across `1.7B–32B` online (`4B` +8.4 pp, `8B` +11.7 pp, `32B` +6.3 pp) and matches `1.7B`/`14B` within 0.5–1.7 pp, while saving 38.5%–53.2% online and 72.7%–83.9% frozen LLM calls.**")
    a("2. **`Qwen3-1.7B` was NOT a single-seed fluke**: across 3 independent seeds, `1.7B` achieves `0.650 ± 0.047` (`seer_v3`) / `0.645 ± 0.026` (`seer_hybrid`) online and `0.694` / `0.669` frozen 6-Bot with **0 collapses** (`seer_hybrid` hits unseen `mayari` on all 3/3 seeds: `1.00 / 0.62 / 0.75`).")
    a("3. **`Qwen3-8B` confirms exact B200 ↔ SiliconFlow parity**: `seer_hybrid` 3-seed online mean is `0.720 ± 0.043` (vs SiliconFlow's `0.727`), 0 collapses.")
    a("4. **Non-monotonic 8×8 scaling is real (not single-seed noise)**: `Qwen3-32B` (non-thinking) lags `1.7B/8B/14B` on 8×8 across all 3 seeds — explained in §4 (map-dependent macro prior) and §5 (`enable_thinking=False` degradation vs `Qwen2.5-32B-Instruct`).")
    a("")

    # Plot Fig 1
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    xi = np.arange(len(fig1_data["x"]))
    ax = axes[0]
    ax.plot(xi, fig1_data["few"], "--o", color="#7f7f7f", label="few_shot (0-exp)", alpha=0.8)
    ax.plot(xi, fig1_data["tips"], ":s", color="#2ca02c", label="few_shot_w_tips", alpha=0.85)
    ax.errorbar(xi, fig1_data["v3_on_m"], yerr=fig1_data["v3_on_s"], fmt="-o", capsize=4, color="#1f77b4", lw=2, label="seer_v3 (3-seed)")
    ax.errorbar(xi, fig1_data["hyb_on_m"], yerr=fig1_data["hyb_on_s"], fmt="-D", capsize=4, color="#d62728", lw=2.2, label="seer_hybrid (3-seed)")
    ax.set_xticks(xi); ax.set_xticklabels(fig1_data["x"])
    ax.set_title("8×8 Online 5-Bot (3-Seed Mean ± Std)")
    ax.set_xlabel("Qwen3 Model Size (Non-Thinking)")
    ax.set_ylabel("Mean Score (Win=1, Draw=0.5)")
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper left", fontsize=8.5)

    ax = axes[1]
    ax.errorbar(xi, fig1_data["v3_frz_m"], yerr=fig1_data["v3_frz_s"], fmt="-o", capsize=4, color="#1f77b4", lw=2, label="seer_v3 Frozen 6-Bot")
    ax.errorbar(xi, fig1_data["hyb_frz_m"], yerr=fig1_data["hyb_frz_s"], fmt="-D", capsize=4, color="#d62728", lw=2.2, label="seer_hybrid Frozen 6-Bot")
    ax.set_xticks(xi); ax.set_xticklabels(fig1_data["x"])
    ax.set_title("8×8 Frozen B10 6-Bot incl. Unseen mayari")
    ax.set_xlabel("Qwen3 Model Size (Non-Thinking)")
    ax.legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Qwen3 3-Seed Scaling Series on basesWorkers8x8 (vLLM B200)", fontweight="bold", y=1.02)
    fig.savefig(FIGS / "fig1_qwen3_3seed_scaling_8x8.png")
    plt.close(fig)

    # =========================================================================
    # SECTION 2: Phase Credit Contamination & seer_hybrid_v2
    # =========================================================================
    a("## 2. Mechanism Discovery: Phase Credit Contamination & `seer_hybrid_v2`")
    a("")
    a("### Root Cause")
    a("Inspecting `qwen3_32b_seer_hybrid_8x8` (which dropped from `0.500` online to `0.167` frozen) revealed **Opening-vs-Midgame Utility Aliasing**: `apply_utility` previously pooled `(intent, plan_hash)` across all timesteps. In the collapsed 32B pool, a 0-worker-production barracks plan had only **2/14 (14.3%)** win rate when used at **step-0**, yet **30/36 (83.3%)** win rate when used in **mid-game** (after workers already existed). Pooling inflated its utility to `u=0.566 (n=50)`, beating the genuine worker-producing opening (**52/88 = 59.1%**, `u=0.536`). Frozen 100% direct-copy then locked onto this step-0 opening and re-executed it repeatedly at step-100+ (`s1=0.97`).")
    a("")
    a("`seer_hybrid_v2` fixes this with two principled, map-agnostic mechanisms (zero prompt changes, zero pool migration):")
    a("1. **Phase-scoped utility & `s3` alignment**: Separates step-0 opening (`plan_index==0`) from mid-game (`plan_index>0`) in both EB-LCB `plan_stats` and `s3` intent matching.")
    a("2. **Anti-stall direct-copy guard**: If the top-1 plan repeats the exact previous direct-copied `plan_hash` without advancing game state (`s1_prev >= 0.95`), force an LLM fallback.")
    a("")
    a("### 2.1 Zero-Retraining Causal Rescue on the Exact Collapsed 32B s1 Pool")
    a("")
    s_old = exp_stats("qwen3_32b_frozen_seer_hybrid_8x8")
    s_new = exp_stats("qwen3_32b_rescue_hybrid_v2_8x8")
    a("| Eval Method (same frozen 32B s1 pool) | 6-Bot Mean | 5-Bot Mean | `randB` | `light` | `naive` | `workR` | `coac` | `mayari` |")
    a("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for lbl, st in [("`seer_hybrid` (baseline)", s_old), ("**`seer_hybrid_v2` (rescue)**", s_new)]:
        if st:
            o = st["opp"]
            a(f"| {lbl} | **{fmt(st['score'])}** | {fmt(st['score5'])} | {fmt(o.get('randomBiasedAI'),2)} | {fmt(o.get('lightRushAI'),2)} | {fmt(o.get('naiveMCTSAI'),2)} | {fmt(o.get('workerRushAI'),2)} | {fmt(o.get('coacAI'),2)} | {fmt(o.get('mayari'),2)} |")
    a("")
    a("### 2.2 3-Seed Online & Frozen Validation (`Qwen3-8B` and `Qwen3-32B`, 8×8)")
    a("")
    a("| Model | Method | Online 5-Bot (3-seed) | Online Seeds | Frozen 6-Bot (3-seed) | Frozen Seeds | Min Frozen |")
    a("| --- | --- | :---: | :---: | :---: | :---: | :---: |")
    for lbl, tag in [("Qwen3-8B", "qwen3_8b"), ("Qwen3-32B", "qwen3_32b")]:
        for meth in ("seer_v3", "seer_hybrid", "seer_hybrid_v2"):
            on = [exp_stats(f"{tag}_{meth}_8x8{s}") for s in ("", "_s2", "_s3")]
            frz = [exp_stats(f"{tag}_frozen_{meth}_8x8{s}") for s in ("", "_s2", "_s3")]
            on_v = [x["score"] for x in on if x]
            frz_v = [x["score"] for x in frz if x]
            a(
                f"| {lbl} | `{meth}` | {fmt_ms(on_v)} | {' / '.join(fmt(v) for v in on_v)} "
                f"| {fmt_ms(frz_v)} | {' / '.join(fmt(v) for v in frz_v)} | {fmt(min(frz_v) if frz_v else None)} |"
            )
    a("")

    # =========================================================================
    # SECTION 3: Cross-Model & Cross-Family Experience Transfer
    # =========================================================================
    a("## 3. Cross-Model & Cross-Family Non-Parametric Experience Transfer (`8×8`)")
    a("")
    a("Tests whether a single frozen experience pool learned by `Qwen3-8B@seer_hybrid` (`runs/seer_hybrid_8x8`, 0.921 on SiliconFlow) can be deployed zero-shot across **all 6 Qwen3 scales (`0.6B → 32B`)** and across a **different model family (`Meta-Llama-3.1-8B-Instruct`)** — decoupling *experience discovery* from *inference deployment*.")
    a("")
    a("![Cross-Model Transfer](overnight_20261216_figs/fig2_cross_model_transfer.png)")
    a("")
    a("| Student Model | Own Pool (`hybrid` frz) | `transfer8b_v3` (top-4 LLM) | `transfer8b_hybrid` (gated) | Δ vs `v3` | `workR` | `coacAI` | Unseen `mayari` | API Saved |")
    a("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    t_labels, t_own, t_v3, t_hyb = [], [], [], []
    for label, tag in sizes:
        own_v = [exp_stats(f"{tag}_frozen_seer_hybrid_8x8{s}")["score"] for s in ("", "_s2", "_s3") if exp_stats(f"{tag}_frozen_seer_hybrid_8x8{s}")]
        own_m = mean_std(own_v)[0]
        tv3 = exp_stats(f"{tag}_transfer8b_v3_8x8")
        thyb = exp_stats(f"{tag}_transfer8b_hybrid_8x8")
        dcr = direct_copy_rate(f"{tag}_transfer8b_hybrid_8x8")
        delta = (thyb["score"] - tv3["score"]) if (thyb and tv3) else None
        o = thyb["opp"] if thyb else {}
        a(
            f"| **Qwen3-{label}** | {fmt(own_m)} | {fmt(tv3['score'] if tv3 else None)} "
            f"| **{fmt(thyb['score'] if thyb else None)}** | {f'+{delta:.3f}' if delta is not None and delta>=0 else fmt(delta)} "
            f"| {fmt(o.get('workerRushAI'),2)} | {fmt(o.get('coacAI'),2)} | {fmt(o.get('mayari'),2)} | {fmt_pct(dcr)} |"
        )
        t_labels.append(f"Q3-{label}")
        t_own.append(own_m if own_m is not None else np.nan)
        t_v3.append(tv3["score"] if tv3 else np.nan)
        t_hyb.append(thyb["score"] if thyb else np.nan)

    # Cross-family Llama transfer
    ll_own = exp_stats("llama3.1_8b_frozen_seer_hybrid_v2_8x8")
    ll_tv3 = exp_stats("llama3.1_8b_transfer_qwen8b_v3_8x8")
    ll_thyb = exp_stats("llama3.1_8b_transfer_qwen8b_hybrid_v2_8x8")
    if ll_tv3 or ll_thyb:
        dcr = direct_copy_rate("llama3.1_8b_transfer_qwen8b_hybrid_v2_8x8")
        delta = (ll_thyb["score"] - ll_tv3["score"]) if (ll_thyb and ll_tv3) else None
        o = ll_thyb["opp"] if ll_thyb else {}
        a(
            f"| **Llama-3.1-8B** *(cross-family)* | {fmt(ll_own['score'] if ll_own else None)} "
            f"| {fmt(ll_tv3['score'] if ll_tv3 else None)} | **{fmt(ll_thyb['score'] if ll_thyb else None)}** "
            f"| {f'+{delta:.3f}' if delta is not None and delta>=0 else fmt(delta)} "
            f"| {fmt(o.get('workerRushAI'),2)} | {fmt(o.get('coacAI'),2)} | {fmt(o.get('mayari'),2)} | {fmt_pct(dcr)} |"
        )
        t_labels.append("Llama3.1-8B")
        t_own.append(ll_own["score"] if ll_own else np.nan)
        t_v3.append(ll_tv3["score"] if ll_tv3 else np.nan)
        t_hyb.append(ll_thyb["score"] if ll_thyb else np.nan)

    # Weak-to-strong transfer
    w2s = exp_stats("qwen3_32b_transfer1.7b_hybrid_v2_8x8")
    if w2s:
        o = w2s["opp"]
        a("")
        a(f"- **Weak-to-Strong Transfer (`Qwen3-1.7B` pool → `Qwen3-32B@seer_hybrid_v2`)**: **{fmt(w2s['score'])}** 6-Bot (`naive={fmt(o.get('naiveMCTSAI'),2)}`, `mayari={fmt(o.get('mayari'),2)}`), beating `32B`'s own 3-seed `seer_hybrid` frozen mean (`0.353`) by **+{w2s['score']-0.353:.3f}** using a **19× smaller** teacher model's pool!")
    a("- **Protocol note**: `Llama-3.1-8B` cross-family transfer uses `seer_hybrid_v2` (own-pool = 1-seed frozen `seer_hybrid_v2`); Qwen3 rows use `seer_hybrid` (own-pool = 3-seed frozen `seer_hybrid` mean).")
    a("")

    # Plot Fig 2
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    xi = np.arange(len(t_labels))
    w = 0.26
    ax.bar(xi - w, t_own, w, label="Own Pool (Frozen)", color="#9e9e9e")
    ax.bar(xi, t_v3, w, label="8B Pool → seer_v3 (top-4 LLM)", color="#1f77b4")
    ax.bar(xi + w, t_hyb, w, label="8B Pool → seer_hybrid (Gated)", color="#d62728")
    for i, val in enumerate(t_hyb):
        if not np.isnan(val):
            ax.text(i + w, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#a01010")
    ax.axhline(0.921, color="#555555", ls="--", lw=1.1, label="Original 8B Teacher (SiliconFlow 0.921)")
    ax.set_xticks(xi); ax.set_xticklabels(t_labels)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Frozen 6-Bot Score (incl. unseen mayari)")
    ax.set_title("Zero-Shot Cross-Model & Cross-Family Non-Parametric Experience Transfer (8×8)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.5, frameon=True)
    fig.savefig(FIGS / "fig2_cross_model_transfer.png")
    plt.close(fig)

    # =========================================================================
    # SECTION 4: Cross-Map Scaling & Inversion
    # =========================================================================
    a("## 4. Cross-Map Scaling & Map-Dependent Scaling Inversion")
    a("")
    a("![Cross-Map Scaling Inversion](overnight_20261216_figs/fig3_map_scaling_inversion.png)")
    a("")
    a("### 4.1 `basesWorkers16x16` (Hard Macro RTS)")
    a("")
    a("| Model | `zero_shot` | `few_shot` | `few+tips` | `seer_v3` Online | `seer_hybrid_v2` Online | Two-Stage Frz (`v3→hyb_v2`) 6-Bot / 5-Bot |")
    a("| --- | :---: | :---: | :---: | :---: | :---: | :---: |")
    m16_rows = [
        ("Qwen3-4B", "qwen3_4b_baselines_16x16", "qwen3_4b_seer_v3_16x16", "qwen3_4b_seer_hybrid_v2_16x16", "qwen3_4b_frozen_seer_hybrid_v2_from_v3_16x16"),
        ("Qwen3-8B", "baselines_16x16", "seer_v3_16x16_s2", "qwen3_8b_seer_hybrid_v2_16x16", "qwen3_8b_frozen_seer_hybrid_v2_from_v3_16x16"),
        ("Qwen3-14B", "qwen3_14b_baselines_16x16", "qwen3_14b_seer_v3_16x16", "qwen3_14b_seer_hybrid_v2_16x16", "qwen3_14b_frozen_seer_hybrid_v2_from_v3_16x16"),
        ("Qwen3-32B", "qwen3_32b_baselines_16x16", "qwen3_32b_seer_v3_16x16", "qwen3_32b_seer_hybrid_v2_16x16", "qwen3_32b_frozen_seer_hybrid_v2_from_v3_16x16"),
        ("Qwen2.5-72B", "qwen2.5_72b_baselines_16x16", "qwen2.5_72b_seer_v3_16x16", None, "qwen2.5_72b_frozen_seer_hybrid_v2_from_v3_16x16"),
    ]
    for lbl, eb, ev3, ehyb, efrz in m16_rows:
        z = exp_stats(eb, "zero_shot") if eb else None
        f = exp_stats(eb, "few_shot") if eb else None
        t = exp_stats(eb, "few_shot_w_tips") if eb else None
        v3 = exp_stats(ev3) if ev3 else None
        hyb = exp_stats(ehyb) if ehyb else None
        frz = exp_stats(efrz) if efrz else None
        if not any([z, f, t, v3, hyb, frz]):
            continue
        frz_s = f"{fmt(frz['score'])} / {fmt(frz['score5'])}" if frz else "—"
        note = " *(best of 2, mean 0.398)*" if lbl == "Qwen3-8B" else ""
        a(f"| **{lbl}** | {fmt(z['score'] if z else None)} | {fmt(f['score'] if f else None)} | {fmt(t['score'] if t else None)} | {fmt(v3['score'] if v3 else None)}{note} | **{fmt(hyb['score'] if hyb else None)}** | {frz_s} |")
    a("")

    a("### 4.2 Causal Copy-vs-Adapt Ablation on `Qwen3-32B` 16×16 (`seer_v3` pool)")
    a("")
    a("All 4 variants read the exact same frozen `qwen3_32b_seer_v3_16x16` pool (which has **0/40 wins vs `coacAI`** and has **never seen `mayari`**).")
    a("")
    a("| Variant | LLM Usage | 6-Bot | 5-Bot | `randB` | `light` | `naive` | `workR` | `coacAI` | Unseen `mayari` |")
    a("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    abl_rows = [
        ("`seer_v3` (`top_k=4`)", "100% LLM", "qwen3_32b_frozen_seer_v3_16x16"),
        ("`seer_v3_k1` (`top_k=1`)", "100% LLM", "qwen3_32b_ablate_topk1_16x16"),
        ("`seer_hybrid_v2` (gated)", "Adaptive", "qwen3_32b_frozen_seer_hybrid_v2_from_v3_16x16"),
        ("`seer_v3_copy` (pure copy)", "0% LLM", "qwen3_32b_ablate_copy_top1_16x16"),
    ]
    for lbl, usage, en in abl_rows:
        st = exp_stats(en)
        if not st:
            continue
        o = st["opp"]
        if en == "qwen3_32b_frozen_seer_hybrid_v2_from_v3_16x16":
            dcr = direct_copy_rate(en)
            if dcr is not None:
                usage = f"{100*(1-dcr):.0f}% LLM"
        a(f"| {lbl} | {usage} | {fmt(st['score'])} | {fmt(st['score5'])} | {fmt(o.get('randomBiasedAI'),2)} | {fmt(o.get('lightRushAI'),2)} | {fmt(o.get('naiveMCTSAI'),2)} | {fmt(o.get('workerRushAI'),2)} | **{fmt(o.get('coacAI'),2)}** | **{fmt(o.get('mayari'),2)}** |")
    a("")
    a("**Double-dissociation breakthrough**:")
    a("- At `8B`, `top_k=4` (`0.350`) lagged `0-LLM copy` (`0.660`) by **-31.0 pp** (severe menu distraction). At `32B`, `top_k=4` (`0.530` 5-Bot) is within **-3.0 pp** of `0-LLM copy` (`0.560`) — a **10× reduction in menu distraction**!")
    a("- Only **`top_k=1 + 32B LLM` (`seer_v3_k1`)** achieves **zero-positive-example OOD adaptation**, scoring **`coacAI = 0.20` and unseen `mayari = 0.25`** (first-ever wins against both champion bots on 16×16 in the entire project!), while `0-LLM copy` stays `0.00 / 0.00`.")
    a("")

    a("### 4.3 `melee8x8Mixed6` Zero-Seed Tactical Scaling")
    a("")
    a("| Model | `zero_shot` | `seer_v3` Online | `seer_hybrid_v2` Online | `seer_v3` Frz 6-Bot / 5-Bot | `seer_hybrid_v2` Frz 6-Bot / 5-Bot |")
    a("| --- | :---: | :---: | :---: | :---: | :---: |")
    mel_rows = [
        ("Qwen3-1.7B", "qwen3_1.7b_baselines_melee6", "qwen3_1.7b_seer_v3_melee6", "qwen3_1.7b_seer_hybrid_v2_melee6", "qwen3_1.7b_frozen_seer_v3_melee6", "qwen3_1.7b_frozen_seer_hybrid_v2_melee6"),
        ("Qwen3-4B", "qwen3_4b_baselines_melee6", "qwen3_4b_seer_v3_melee6", "qwen3_4b_seer_hybrid_v2_melee6", "qwen3_4b_frozen_seer_v3_melee6", "qwen3_4b_frozen_seer_hybrid_v2_melee6"),
        ("Qwen3-8B *(hist. `hybrid`)*", "baselines_melee6", "seer_v3_melee6", "seer_hybrid_melee6_s3", None, None),
        ("Qwen3-14B", "qwen3_14b_baselines_melee6", "qwen3_14b_seer_v3_melee6", "qwen3_14b_seer_hybrid_v2_melee6", "qwen3_14b_frozen_seer_v3_melee6", "qwen3_14b_frozen_seer_hybrid_v2_melee6"),
        ("Qwen3-32B", "qwen3_32b_baselines_melee6", "qwen3_32b_seer_v3_melee6", "qwen3_32b_seer_hybrid_v2_melee6", "qwen3_32b_frozen_seer_v3_melee6", "qwen3_32b_frozen_seer_hybrid_v2_melee6"),
        ("Llama-3.1-8B", "llama3.1_8b_baselines_melee6", "llama3.1_8b_seer_v3_melee6", "llama3.1_8b_seer_hybrid_v2_melee6", "llama3.1_8b_frozen_seer_v3_melee6", "llama3.1_8b_frozen_seer_hybrid_v2_melee6"),
    ]
    for lbl, eb, ev3, ehyb, fv3, fhyb in mel_rows:
        z = exp_stats(eb, "zero_shot") if eb else None
        v3 = exp_stats(ev3) if ev3 else None
        hyb = exp_stats(ehyb) if ehyb else None
        if not any([z, v3, hyb]):
            continue
        if "hist." in lbl:
            a("| **Qwen3-8B** (3-seed hist. `hybrid`) | 0.330 | 0.519 *(best 0.600)* | 0.578 *(best 0.613)* | — | — |")
            continue
        fv3s = exp_stats(fv3) if fv3 else None
        fhybs = exp_stats(fhyb) if fhyb else None
        fv3_str = f"{fmt(fv3s['score'])} / {fmt(fv3s['score5'])}" if fv3s else "—"
        fhyb_str = f"{fmt(fhybs['score'])} / {fmt(fhybs['score5'])}" if fhybs else "—"
        a(
            f"| **{lbl}** | {fmt(z['score'] if z else None)} | {fmt(v3['score'] if v3 else None)} | {fmt(hyb['score'] if hyb else None)} "
            f"| {fv3_str} | {fhyb_str} |"
        )
    a("")

    a("### 4.4 New Multi-Base Zero-Seed Map: `TwoBasesWorkers8x8`")
    a("")
    a("Rule-based bot ladder ([`bot_baselines_twobases`](bot_baselines_twobases/summary.md), 192 games, strict transitive hierarchy): `mayari` 1.00 > `workerRushAI` 0.86 > `coacAI` 0.71 > `naiveMCTSAI` 0.57 > `lightRushAI` 0.43 > `randomBiasedAI` 0.29 > `randomAI` 0.08 > `passiveAI` 0.06.")
    a("")
    a("| Model | `zero_shot` | `seer_v3` Online | `seer_hybrid_v2` Online | `seer_v3` Frz 6-Bot / 5-Bot | `seer_hybrid_v2` Frz 6-Bot / 5-Bot |")
    a("| --- | :---: | :---: | :---: | :---: | :---: |")
    for lbl, tag in [("Qwen3-8B", "qwen3_8b"), ("Qwen3-32B", "qwen3_32b")]:
        z = exp_stats(f"{tag}_baselines_twobases")
        v3 = exp_stats(f"{tag}_seer_v3_twobases")
        hyb = exp_stats(f"{tag}_seer_hybrid_v2_twobases")
        fv3 = exp_stats(f"{tag}_frozen_seer_v3_twobases")
        fhyb = exp_stats(f"{tag}_frozen_seer_hybrid_v2_twobases")
        fv3_str = f"{fmt(fv3['score'])} / {fmt(fv3['score5'])}" if fv3 else "—"
        fhyb_str = f"{fmt(fhyb['score'])} / {fmt(fhyb['score5'])}" if fhyb else "—"
        a(
            f"| **{lbl}** | {fmt(z['score'] if z else None)} | {fmt(v3['score'] if v3 else None)} | {fmt(hyb['score'] if hyb else None)} "
            f"| {fv3_str} | {fhyb_str} |"
        )
    a("")

    # Plot Fig 3: Scaling inversion + 32B 16x16 ablation
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax = axes[0]
    m_lbls = ["1.7B", "4B", "8B", "14B", "32B"]
    xm = np.arange(len(m_lbls))
    y_8x8 = [
        mean_std([exp_stats(f"qwen3_{s}_seer_hybrid_8x8{k}")["score"] for k in ("", "_s2", "_s3")])[0]
        for s in ("1.7b", "4b", "8b", "14b", "32b")
    ]
    y_mel = [
        exp_stats("qwen3_1.7b_seer_hybrid_v2_melee6")["score"],
        exp_stats("qwen3_4b_seer_hybrid_v2_melee6")["score"],
        0.578,  # 3-seed historical mean on melee6
        exp_stats("qwen3_14b_seer_hybrid_v2_melee6")["score"],
        exp_stats("qwen3_32b_seer_hybrid_v2_melee6")["score"],
    ]
    y_16 = [
        np.nan,
        exp_stats("qwen3_4b_seer_hybrid_v2_16x16")["score"],
        exp_stats("qwen3_8b_seer_hybrid_v2_16x16")["score"],
        exp_stats("qwen3_14b_seer_hybrid_v2_16x16")["score"] if exp_stats("qwen3_14b_seer_hybrid_v2_16x16") else np.nan,
        exp_stats("qwen3_32b_seer_hybrid_v2_16x16")["score"],
    ]
    y_16_v3 = [
        np.nan,
        exp_stats("qwen3_4b_seer_v3_16x16")["score"],
        0.398,  # 2-seed historical mean (0.355, 0.440)
        exp_stats("qwen3_14b_seer_v3_16x16")["score"] if exp_stats("qwen3_14b_seer_v3_16x16") else np.nan,
        exp_stats("qwen3_32b_seer_v3_16x16")["score"],
    ]
    ax.plot(xm, y_8x8, "-o", lw=2.2, color="#1f77b4", label="8×8 Hybrid (3-seed)")
    ax.plot(xm, y_mel, "-s", lw=2.0, color="#ff7f0e", label="melee6 Hybrid (zero-seed)")
    mask16v3 = [not np.isnan(v) for v in y_16_v3]
    ax.plot(xm[mask16v3], np.array(y_16_v3)[mask16v3], "--^", lw=1.6, color="#2ca02c", alpha=0.65, label="16×16 seer_v3 (no 14B)")
    mask16 = [not np.isnan(v) for v in y_16]
    ax.plot(xm[mask16], np.array(y_16)[mask16], "-^", lw=2.4, color="#2ca02c", label="16×16 Hybrid v2 (no 14B)")
    ax.set_xticks(xm); ax.set_xticklabels(m_lbls)
    ax.set_ylim(0, 0.85)
    ax.set_xlabel("Qwen3 Model Size")
    ax.set_ylabel("Online 5-Bot Mean Score")
    ax.set_title("Map-Dependent Scaling Inversion")
    ax.legend(loc="lower left", fontsize=8)

    ax = axes[1]
    cats = ["top_k=4\n+ LLM", "top_k=1\n+ LLM", "Hybrid\n(Gated)", "Pure Copy\n(0 LLM)"]
    xc = np.arange(len(cats))
    s32_5b = [exp_stats(en)["score5"] for _, _, en in abl_rows]
    s32_coac = [exp_stats(en)["opp"].get("coacAI", 0) for _, _, en in abl_rows]
    s32_may = [exp_stats(en)["opp"].get("mayari", 0) for _, _, en in abl_rows]
    b1 = ax.bar(xc - 0.25, s32_5b, 0.25, label="5-Bot Mean (seen)", color="#2ca02c")
    b2 = ax.bar(xc, s32_coac, 0.25, label="coacAI (0 wins in pool!)", color="#d62728")
    b3 = ax.bar(xc + 0.25, s32_may, 0.25, label="mayari (unseen!)", color="#9467bd")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(xc); ax.set_xticklabels(cats)
    ax.set_ylim(0, 0.78)
    ax.set_ylabel("Frozen Win Score")
    ax.set_title("32B 16×16 Copy-vs-Adapt (8B gap -31pp → 32B -3pp)")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(FIGS / "fig3_map_scaling_inversion.png")
    plt.close(fig)

    # =========================================================================
    # SECTION 5: Cross-Family & Frontier Models (8x8)
    # =========================================================================
    a("## 5. Cross-Family & Frontier Generalization (`basesWorkers8x8`)")
    a("")
    a("Compares `Meta-Llama-3.1-8B-Instruct` (different model family) and `Qwen2.5-{32B,72B}-Instruct` (native non-thinking generation, up to 72B) against `Qwen3-{8B,32B}` (thinking-trained with `enable_thinking=False`).")
    a("")
    a("![Hybrid v2 and Cross-Family](overnight_20261216_figs/fig4_hybrid_v2_and_cross_family.png)")
    a("")
    a("| Model | `zero_shot` | `few_shot` | `few+tips` | `seer_v3` Online | `seer_hybrid_v2` Online | `seer_v3` Frz 6-Bot | `seer_hybrid_v2` Frz 6-Bot |")
    a("| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    cf_rows = [
        ("Meta-Llama-3.1-8B", "llama3.1_8b", "seer_hybrid_v2"),
        ("Qwen2.5-7B-Instruct", "qwen2.5_7b", "seer_hybrid_v2"),
        ("Qwen3-8B *(3-seed)*", "qwen3_8b", "seer_hybrid_v2"),
        ("Qwen2.5-32B-Instruct", "qwen2.5_32b", "seer_hybrid_v2"),
        ("Qwen3-32B *(3-seed)*", "qwen3_32b", "seer_hybrid_v2"),
        ("Qwen2.5-72B-Instruct", "qwen2.5_72b", "seer_hybrid_v2"),
    ]
    cf_plot = []
    for lbl, tag, hmeth in cf_rows:
        z = exp_stats(f"{tag}_baselines_8x8", "zero_shot")
        f = exp_stats(f"{tag}_baselines_8x8", "few_shot")
        t = exp_stats(f"{tag}_baselines_8x8", "few_shot_w_tips")
        if "3-seed" in lbl:
            v3 = mean_std([exp_stats(f"{tag}_seer_v3_8x8{s}")["score"] for s in ("", "_s2", "_s3") if exp_stats(f"{tag}_seer_v3_8x8{s}")])[0]
            hyb = mean_std([exp_stats(f"{tag}_{hmeth}_8x8{s}")["score"] for s in ("", "_s2", "_s3") if exp_stats(f"{tag}_{hmeth}_8x8{s}")])[0]
            fv3 = mean_std([exp_stats(f"{tag}_frozen_seer_v3_8x8{s}")["score"] for s in ("", "_s2", "_s3") if exp_stats(f"{tag}_frozen_seer_v3_8x8{s}")])[0]
            fhyb = mean_std([exp_stats(f"{tag}_frozen_{hmeth}_8x8{s}")["score"] for s in ("", "_s2", "_s3") if exp_stats(f"{tag}_frozen_{hmeth}_8x8{s}")])[0]
        else:
            st_v3 = exp_stats(f"{tag}_seer_v3_8x8")
            st_hyb = exp_stats(f"{tag}_{hmeth}_8x8")
            st_fv3 = exp_stats(f"{tag}_frozen_seer_v3_8x8")
            st_fhyb = exp_stats(f"{tag}_frozen_{hmeth}_8x8")
            v3 = st_v3["score"] if st_v3 else None
            hyb = st_hyb["score"] if st_hyb else None
            fv3 = st_fv3["score"] if st_fv3 else None
            fhyb = st_fhyb["score"] if st_fhyb else None
        if not any(x is not None for x in [z, f, t, v3, hyb]):
            continue
        disp_lbl = lbl.replace(" *(3-seed)*", "") + (" (3-seed)" if "3-seed" in lbl else "")
        a(f"| **{disp_lbl}** | {fmt(z['score'] if z else None)} | {fmt(f['score'] if f else None)} | {fmt(t['score'] if t else None)} | {fmt(v3)} | {fmt(hyb)} | {fmt(fv3)} | {fmt(fhyb)} |")
        short = lbl.replace(" *(3-seed)*", "").replace("-Instruct", "").replace("Meta-", "")
        cf_plot.append((short, f["score"] if f else np.nan, v3 if v3 is not None else np.nan, hyb if hyb is not None else np.nan, fhyb if fhyb is not None else np.nan))
    a("")
    a("**Key cross-family findings**:")
    a("1. **`Qwen3-32B`'s 8×8 drop is a thinking-off artifact, not a scaling failure**: At the exact same 32B size, native non-thinking **`Qwen2.5-32B-Instruct@seer_v3`** hits **`0.800` online** (new all-time 8×8 online record across all 228 experiments, **+37.8 pp** over `Qwen3-32B` `0.422`!) and **`0.821` frozen 6-Bot** (`naive` 0.93, `workR` 1.00, unseen `mayari` 1.00; **+42.5 pp** over `Qwen3-32B` `0.396`).")
    a("2. **Optimal retrieval mode reverses by model family/regime**: On Qwen3 (non-thinking) `1.7B–32B`, `top_k=1` + gated direct execution (`seer_hybrid` / `seer_hybrid_v2`) consistently beats `top_k=4` (`seer_v3`) online by suppressing menu distraction. In contrast, on **all 3 native non-thinking models** (`Llama-3.1-8B`: `0.608` vs `0.537`, `Qwen2.5-32B`: `0.800` vs `0.618`, `Qwen2.5-72B`: `0.505` vs `0.435`), **`top_k=4` (`seer_v3`) outperforms `top_k=1` (`seer_hybrid_v2`) online** — and by **+21.3 to +22.5 pp** when frozen on `Qwen2.5-32B` (`0.821` vs `0.608`) and `Qwen2.5-72B` (`0.600` vs `0.375`, where `72B` achieved **`coacAI = 1.00` (20/20)** despite 0/40 online wins vs `coacAI`).")
    a("3. **Note on optional ready-to-run configs**: 13 additional configs in `experiments/` were generated for optional follow-up if desired later (`qwen3_14b_*_16x16`, `qwen2.5_7b_*_8x8`, `qwen2.5_72b_*_16x16`) and can be run via `bash scripts/run_overnight_20261216.sh 14b_16x16 qwen2.5_7b qwen2.5_72b` (note: pass `STARTUP_TIMEOUT=1800` for `Qwen2.5-72B` due to cold FUSE shard loading, ~548s).")
    a("")

    # Plot Fig 4: Rescue + Cross-family
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax = axes[0]
    r_cats = ["32B s1\n(same pool)", "32B 3-seed\nOnline", "32B 3-seed\nFrozen", "8B 3-seed\nOnline", "8B 3-seed\nFrozen"]
    xr = np.arange(len(r_cats))
    v_old = [
        s_old["score"],
        mean_std([exp_stats(f"qwen3_32b_seer_hybrid_8x8{s}")["score"] for s in ("", "_s2", "_s3")])[0],
        mean_std([exp_stats(f"qwen3_32b_frozen_seer_hybrid_8x8{s}")["score"] for s in ("", "_s2", "_s3")])[0],
        mean_std([exp_stats(f"qwen3_8b_seer_hybrid_8x8{s}")["score"] for s in ("", "_s2", "_s3")])[0],
        mean_std([exp_stats(f"qwen3_8b_frozen_seer_hybrid_8x8{s}")["score"] for s in ("", "_s2", "_s3")])[0],
    ]
    v_new = [
        s_new["score"],
        mean_std([exp_stats(f"qwen3_32b_seer_hybrid_v2_8x8{s}")["score"] for s in ("", "_s2", "_s3")])[0],
        mean_std([exp_stats(f"qwen3_32b_frozen_seer_hybrid_v2_8x8{s}")["score"] for s in ("", "_s2", "_s3")])[0],
        mean_std([exp_stats(f"qwen3_8b_seer_hybrid_v2_8x8{s}")["score"] for s in ("", "_s2", "_s3")])[0],
        mean_std([exp_stats(f"qwen3_8b_frozen_seer_hybrid_v2_8x8{s}")["score"] for s in ("", "_s2", "_s3")])[0],
    ]
    ax.bar(xr - 0.18, v_old, 0.36, label="seer_hybrid (v1)", color="#7f7f7f")
    ax.bar(xr + 0.18, v_new, 0.36, label="seer_hybrid_v2 (phase-scoped)", color="#d62728")
    ax.set_xticks(xr); ax.set_xticklabels(r_cats, fontsize=8.5)
    ax.set_ylim(0, 0.90)
    ax.set_ylabel("Mean Score")
    ax.set_title("Phase-Scoping Rescue & 3-Seed Validation")
    ax.legend(fontsize=8.5)

    ax = axes[1]
    if cf_plot:
        xf = np.arange(len(cf_plot))
        ax.bar(xf - 0.27, [r[1] for r in cf_plot], 0.27, label="few_shot", color="#9e9e9e")
        ax.bar(xf, [r[2] for r in cf_plot], 0.27, label="seer_v3 Online", color="#1f77b4")
        ax.bar(xf + 0.27, [r[3] for r in cf_plot], 0.27, label="seer_hybrid_v2 Online", color="#d62728")
        ax.set_xticks(xf); ax.set_xticklabels([r[0] for r in cf_plot], rotation=15, ha="right", fontsize=8.5)
        ax.set_ylim(0, 0.90)
        ax.set_ylabel("Online 5-Bot Score")
        ax.set_title("Cross-Family & Frontier Models (8×8)")
        ax.legend(fontsize=8.5)
    fig.savefig(FIGS / "fig4_hybrid_v2_and_cross_family.png")
    plt.close(fig)

    out_md = RUNS / "overnight_20261216_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_md} ({len(lines)} lines) and 4 figures in {FIGS}")
    print(f"Repo total: {len(all_exps)} exps ({new_exps} new), {total_games:,} games ({new_games:,} new), {total_errs} errors ({err_list})")


if __name__ == "__main__":
    build_report_and_figs()
