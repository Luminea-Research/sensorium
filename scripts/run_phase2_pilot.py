"""Reproducible CLI Runner for Phase II of Project Sensorium (V3):
Level-1 Lifetime Plasticity vs. Level-2 Evolutionary Weight Recombination
(`evo_no_plasticity`, `A2_asexual`, `A3_modular`, `A3_aligned` Activation Git Re-Basin, `A4_naive`),
Dual Checkpoint Capability Lineage (`birth_t0` vs. `mature_tT`), and Pilot Statistical Power Analysis.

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

from sensorium.assays import PHASE2_ARM_SPECS, compute_paired_power_sample_size, run_phase2_evolution_experiment
from sensorium.config import PILOT_WORLD_SEEDS, detect_compute_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase-II Sensorium Evolution Pilot Study on local GPU/CPU.")
    parser.add_argument("--num-seeds", type=int, default=10, help="Number of PILOT_WORLD_SEEDS to run (max 20).")
    parser.add_argument("--batch-size", type=int, default=32, help="Organisms per generation cohort.")
    parser.add_argument("--generations", type=int, default=10, help="Number of evolutionary generations.")
    parser.add_argument("--life-steps", type=int, default=110, help="Lifetime macro-steps per generation.")
    parser.add_argument("--cal-steps", type=int, default=150, help="Standardized calibration macro-steps for t=T assay.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "phase2_pilot_summary.json",
        help="Output JSON path.",
    )
    args = parser.parse_args()

    if not (1 <= args.num_seeds <= len(PILOT_WORLD_SEEDS)):
        raise ValueError(f"--num-seeds must be in 1..{len(PILOT_WORLD_SEEDS)}")

    info = detect_compute_device(prefer_cuda=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    seeds = list(PILOT_WORLD_SEEDS[: args.num_seeds])
    arms = list(PHASE2_ARM_SPECS.keys())

    series: dict[str, dict[str, list[float]]] = {
        a: {
            "g0_birth_net": [],
            "g0_mature_net": [],
            "gf_birth_mse": [],
            "gf_birth_mir": [],
            "gf_birth_prec": [],
            "gf_birth_net": [],
            "gf_mature_mse": [],
            "gf_mature_val": [],
            "gf_mature_mir": [],
            "gf_mature_prec": [],
            "gf_mature_net": [],
        }
        for a in arms
    }

    t0 = time.perf_counter()
    for idx, s in enumerate(seeds, start=1):
        s_t0 = time.perf_counter()
        res = run_phase2_evolution_experiment(
            seed=s,
            batch_size=args.batch_size,
            num_generations=args.generations,
            life_macro_steps=args.life_steps,
            cal_macro_steps=args.cal_steps,
        )
        for a in arms:
            r = res[a]
            b0, m0 = r.g0_eval.birth_t0, r.g0_eval.mature_tT
            bf, mf = r.g_final_eval.birth_t0, r.g_final_eval.mature_tT
            d = series[a]
            d["g0_birth_net"].append(b0.foraging_net_intake)
            d["g0_mature_net"].append(m0.foraging_net_intake)
            d["gf_birth_mse"].append(bf.intervention_action_mse)
            d["gf_birth_mir"].append(bf.mirror_self_accuracy)
            d["gf_birth_prec"].append(bf.foraging_food_precision)
            d["gf_birth_net"].append(bf.foraging_net_intake)
            d["gf_mature_mse"].append(mf.intervention_action_mse)
            d["gf_mature_val"].append(mf.valence_prediction_corr)
            d["gf_mature_mir"].append(mf.mirror_self_accuracy)
            d["gf_mature_prec"].append(mf.foraging_food_precision)
            d["gf_mature_net"].append(mf.foraging_net_intake)
        print(
            f"[{idx}/{len(seeds)}] Seed {s} done in {time.perf_counter()-s_t0:.1f}s | "
            f"A3_aligned(t0/tT)={res['A3_aligned'].g_final_eval.birth_t0.foraging_net_intake:+.3f}/"
            f"{res['A3_aligned'].g_final_eval.mature_tT.foraging_net_intake:+.3f} | "
            f"A4_naive(tT)={res['A4_naive'].g_final_eval.mature_tT.foraging_net_intake:+.3f} | "
            f"NoPlast(tT)={res['evo_no_plasticity'].g_final_eval.mature_tT.foraging_net_intake:+.3f}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0

    summary_by_arm: dict[str, dict[str, float]] = {}
    for a in arms:
        d = series[a]
        summary_by_arm[a] = {k: round(float(np.mean(vals)), 5) for k, vals in d.items()}
        summary_by_arm[a]["gf_mature_net_std"] = round(float(np.std(d["gf_mature_net"], ddof=1 if len(seeds) > 1 else 0)), 5)

    wilcoxon_tests: dict[str, float] = {}
    power_analyses: dict[str, dict[str, float | int]] = {}
    if args.num_seeds >= 5:
        contrasts = [
            ("genetic_assimilation_A3_birth_gf_vs_g0", series["A3_aligned"]["gf_birth_net"], series["A3_aligned"]["g0_birth_net"]),
            ("cumulative_lineage_A3_mature_gf_vs_g0", series["A3_aligned"]["gf_mature_net"], series["A3_aligned"]["g0_mature_net"]),
            ("lifetime_plasticity_gain_A3_mature_vs_birth", series["A3_aligned"]["gf_mature_net"], series["A3_aligned"]["gf_birth_net"]),
            ("two_timescale_A3_vs_evo_no_plasticity", series["A3_aligned"]["gf_mature_net"], series["evo_no_plasticity"]["gf_mature_net"]),
            ("rebasin_A3_aligned_vs_A4_naive_mature", series["A3_aligned"]["gf_mature_net"], series["A4_naive"]["gf_mature_net"]),
            ("rebasin_A3_aligned_vs_A4_naive_birth", series["A3_aligned"]["gf_birth_net"], series["A4_naive"]["gf_birth_net"]),
            ("rebasin_A3_aligned_vs_A3_modular_mature", series["A3_aligned"]["gf_mature_net"], series["A3_modular"]["gf_mature_net"]),
            ("rebasin_A3_aligned_vs_A2_asexual_mature", series["A3_aligned"]["gf_mature_net"], series["A2_asexual"]["gf_mature_net"]),
        ]
        for label, vec_a, vec_b in contrasts:
            diffs = np.asarray(vec_a) - np.asarray(vec_b)
            if np.any(np.abs(diffs) > 1e-9):
                wilcoxon_tests[label] = round(float(stats.wilcoxon(vec_a, vec_b).pvalue), 6)
            else:
                wilcoxon_tests[label] = 1.0
            power_analyses[label] = compute_paired_power_sample_size(diffs)

    payload = {
        "phase": "Phase II — Level-1 Plasticity vs. Level-2 Multigenerational Weight Recombination",
        "seed_partition": "PILOT_WORLD_SEEDS",
        "seeds": seeds,
        "batch_size_per_generation": args.batch_size,
        "num_generations": args.generations,
        "life_macro_steps": args.life_steps,
        "cal_macro_steps": args.cal_steps,
        "device": {
            "name": info["name"],
            "backend": info["backend"],
            "cuda_version": info["cuda_version"],
            "peak_vram_mb": peak_vram_mb,
        },
        "elapsed_seconds": elapsed,
        "summary_by_arm": summary_by_arm,
        "paired_wilcoxon_two_sided_p": wilcoxon_tests,
        "pilot_power_analysis_80pct_alpha05": power_analyses,
        "per_seed_series": series,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== PHASE II PILOT SUMMARY ===")
    print(json.dumps(summary_by_arm, indent=2))
    print("\nPaired Wilcoxon p-values:", json.dumps(wilcoxon_tests, indent=2))
    print("\nPilot Power Analysis (alpha=0.05, power>=0.80):", json.dumps(power_analyses, indent=2))
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
