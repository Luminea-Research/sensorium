"""Reproducible CLI Runner for Phase I of Project Sensorium (V3):
Individualized Imperfect Perception, Forward World-Model Calibration,
Held & Hein (1963) Active-vs.-Passive Yoked Experiment, and Mirror Self-Contingency Assay.

Strictly uses `PILOT_WORLD_SEEDS` (`10_001..10_020`) and never touches `CONFIRMATORY_WORLD_SEEDS`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from sensorium.assays import run_phase1_quadruplet_experiment
from sensorium.config import PILOT_WORLD_SEEDS, detect_compute_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase-I Sensorium Pilot Study on local GPU/CPU.")
    parser.add_argument("--num-seeds", type=int, default=10, help="Number of PILOT_WORLD_SEEDS to run (max 20).")
    parser.add_argument("--batch-size", type=int, default=32, help="Organisms per world and condition.")
    parser.add_argument("--steps", type=int, default=260, help="Lifetime developmental macro-steps.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "phase1_pilot_summary.json",
        help="Output JSON path.",
    )
    args = parser.parse_args()

    if not (1 <= args.num_seeds <= len(PILOT_WORLD_SEEDS)):
        raise ValueError(f"--num-seeds must be in 1..{len(PILOT_WORLD_SEEDS)}")

    info = detect_compute_device(prefer_cuda=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    seeds = list(PILOT_WORLD_SEEDS[: args.num_seeds])
    conditions = [
        "untrained_innate",
        "active_closed_loop",
        "passive_yoked_gondola",
        "passive_alien_sensor",
    ]
    agg: dict[str, dict[str, list[float]]] = {
        c: {"mse": [], "val": [], "mir": [], "prec": [], "net": []} for c in conditions
    }

    t0 = time.perf_counter()
    for s in seeds:
        res = run_phase1_quadruplet_experiment(
            seed=s,
            batch_size=args.batch_size,
            dev_macro_steps=args.steps,
        )
        for c in conditions:
            m = res[c]
            agg[c]["mse"].append(m.intervention_action_mse)
            agg[c]["val"].append(m.valence_prediction_corr)
            agg[c]["mir"].append(m.mirror_self_accuracy)
            agg[c]["prec"].append(m.foraging_food_precision)
            agg[c]["net"].append(m.foraging_net_intake)

    elapsed = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0

    summary_by_cond: dict[str, dict[str, float]] = {}
    for c in conditions:
        d = agg[c]
        summary_by_cond[c] = {
            "cf_mse_mean": round(float(np.mean(d["mse"])), 6),
            "cf_mse_std": round(float(np.std(d["mse"])), 6),
            "valence_corr_mean": round(float(np.mean(d["val"])), 4),
            "mirror_self_acc_mean": round(float(np.mean(d["mir"])), 4),
            "foraging_precision_mean": round(float(np.mean(d["prec"])), 4),
            "foraging_net_intake_mean": round(float(np.mean(d["net"])), 4),
        }

    wilcoxon_tests: dict[str, float] = {}
    if args.num_seeds >= 5:
        comparisons = [
            ("cf_mse_active_vs_yoked", "mse", "passive_yoked_gondola"),
            ("cf_mse_active_vs_alien", "mse", "passive_alien_sensor"),
            ("mirror_active_vs_yoked", "mir", "passive_yoked_gondola"),
            ("mirror_active_vs_alien", "mir", "passive_alien_sensor"),
            ("valence_active_vs_alien", "val", "passive_alien_sensor"),
            ("precision_active_vs_yoked", "prec", "passive_yoked_gondola"),
            ("net_intake_active_vs_yoked", "net", "passive_yoked_gondola"),
            ("net_intake_active_vs_alien", "net", "passive_alien_sensor"),
        ]
        for name, key, ctrl in comparisons:
            p_val = float(stats.wilcoxon(agg["active_closed_loop"][key], agg[ctrl][key]).pvalue)
            wilcoxon_tests[name] = round(p_val, 6)

    payload = {
        "phase": "Phase I — Imperfect Perception, Forward World Model, Held & Hein & Mirror Reafference",
        "seed_partition": "PILOT_WORLD_SEEDS",
        "seeds": seeds,
        "batch_size_per_world": args.batch_size,
        "total_organisms_per_condition": args.num_seeds * args.batch_size,
        "dev_macro_steps": args.steps,
        "device": {
            "name": info["name"],
            "backend": info["backend"],
            "cuda_version": info["cuda_version"],
            "peak_vram_mb": peak_vram_mb,
        },
        "elapsed_seconds": elapsed,
        "summary": summary_by_cond,
        "paired_wilcoxon_two_sided_p": wilcoxon_tests,
        "per_seed_series": agg,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
    print("Paired Wilcoxon p-values:", json.dumps(wilcoxon_tests, indent=2))
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
