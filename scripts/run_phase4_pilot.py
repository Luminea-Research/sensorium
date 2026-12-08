"""Reproducible Multi-World Vectorized CUDA CLI Runner for Phase IV of Project Sensorium (V3):
  1. Orthogonal Single-Factor Ablation of Episodic Spectral Regime Shocks (`A6_no_shock` vs. Shock)
  2. Orthogonal Single-Factor Ablation of Red-Queen Pathogens (`A5_no_pathogen` vs. Pathogen)
  3. Formal 2x2 Factorial Neuro-Symbolic Interaction Experiment (`A0`, `A8_symbolic`, `Path2_neural`,
     `A9_hybrid`) testing interaction term beta_12 = Y_11 - Y_10 - Y_01 + Y_00.

Strictly uses `PILOT_WORLD_SEEDS` (`10_001..10_020`) and never touches `CONFIRMATORY_WORLD_SEEDS`.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from sensorium.assays import (
    run_2x2_neuro_symbolic_experiment,
    run_red_queen_pathogen_single_factor_ablation,
    run_regime_shock_single_factor_ablation,
)
from sensorium.config import PILOT_WORLD_SEEDS, detect_compute_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Run vectorized Phase-IV Pilot Study on local GPU.")
    parser.add_argument("--num-seeds", type=int, default=10, help="Number of PILOT_WORLD_SEEDS to run simultaneously.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "phase4_pilot_summary.json",
        help="Output JSON path.",
    )
    args = parser.parse_args()

    if not (3 <= args.num_seeds <= len(PILOT_WORLD_SEEDS)):
        raise ValueError(f"--num-seeds must be in 3..{len(PILOT_WORLD_SEEDS)}")

    info = detect_compute_device(prefer_cuda=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    seeds = list(PILOT_WORLD_SEEDS[: args.num_seeds])
    t0 = time.perf_counter()

    # 1. Orthogonal Single-Factor Ablation: Regime Shocks (`A6_no_shock` vs Shock)
    t_sh = time.perf_counter()
    shock_ablation = run_regime_shock_single_factor_ablation(
        world_seeds=seeds,
        batch_per_world=24,
        evolve_generations=6,
        test_macro_steps=200,
    )
    t_sh_el = round(time.perf_counter() - t_sh, 2)
    print(f"\n=== 1. REGIME SHOCK SINGLE-FACTOR ABLATION ({t_sh_el}s across {len(seeds)} parallel worlds) ===")
    for k, v in shock_ablation.items():
        print(
            f"  {k:20s}: Innate={v['innate_only_post_shock_mean']:+.4f} | "
            f"Plastic={v['plastic_post_shock_mean']:+.4f} | "
            f"Diff={v['plasticity_advantage_mean']:+.4f} (p={v['wilcoxon_two_sided_p']})"
        )

    # 2. Orthogonal Single-Factor Ablation: Red-Queen Pathogens (`A5_no_pathogen` vs Pathogen)
    t_rq = time.perf_counter()
    pathogen_ablation = run_red_queen_pathogen_single_factor_ablation(
        world_seeds=seeds,
        batch_per_world=24,
        num_generations=9,
        life_macro_steps=90,
    )
    t_rq_el = round(time.perf_counter() - t_rq, 2)
    print(f"\n=== 2. RED-QUEEN PATHOGEN SINGLE-FACTOR ABLATION ({t_rq_el}s across {len(seeds)} parallel worlds) ===")
    for k, v in pathogen_ablation.items():
        a2 = v["arms"]["A2_asexual"]
        a3 = v["arms"]["A3_aligned"]
        print(
            f"  {k:24s}: A2_asexual E={a2['final_mean_energy']:.4f} (div={a2['final_phenotypic_diversity']:.4f}) | "
            f"A3_aligned E={a3['final_mean_energy']:.4f} (div={a3['final_phenotypic_diversity']:.4f}) | "
            f"Sex-Asex={v['sexual_vs_asexual_energy_diff_mean']:+.4f} (p={v['wilcoxon_two_sided_p']})"
        )

    # 3. Formal 2x2 Factorial Neuro-Symbolic Interaction Experiment
    t_ns = time.perf_counter()
    ns_2x2 = run_2x2_neuro_symbolic_experiment(
        world_seeds=seeds,
        batch_per_world=32,
        total_macro_steps=240,
        shock_macro_step=120,
        enable_shock=True,
    )
    t_ns_el = round(time.perf_counter() - t_ns, 2)
    print(f"\n=== 3. 2x2 NEURO-SYMBOLIC FACTORIAL EXPERIMENT ({t_ns_el}s across {len(seeds)} parallel worlds) ===")
    cells_serializable = {}
    for cname, cm in ns_2x2["cells"].items():
        cells_serializable[cname] = asdict(cm)
        print(
            f"  {cname:22s}: Total={cm.mean_total_intake:+.4f} | "
            f"PreShock={cm.mean_pre_shock_intake:+.4f} | "
            f"PostShock={cm.mean_post_shock_intake:+.4f} (Prec={100*cm.mean_post_shock_precision:4.1f}%, Revs={cm.mean_accepted_rule_revisions})"
        )

    eff_tot = ns_2x2["factorial_effects_total_intake"]
    eff_post = ns_2x2["factorial_effects_post_shock_intake"]
    print("  Factorial Main Effect (Neural)   :", eff_tot["main_effect_neural"])
    print("  Factorial Main Effect (Symbolic) :", eff_tot["main_effect_symbolic"])
    print("  2x2 Interaction beta_12 (Total)  :", eff_tot["interaction_beta12"])
    print("  2x2 Interaction beta_12 (PostShk):", eff_post["interaction_beta12_post_shock"])

    total_elapsed = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0

    payload = {
        "phase": "Phase IV — Orthogonal Ecological Amplifier Ablations & 2x2 Neuro-Symbolic Interaction",
        "seed_partition": "PILOT_WORLD_SEEDS",
        "seeds": seeds,
        "device": {
            "name": info["name"],
            "backend": info["backend"],
            "cuda_version": info["cuda_version"],
            "peak_vram_mb": peak_vram_mb,
        },
        "total_elapsed_seconds": total_elapsed,
        "regime_shock_single_factor_ablation": shock_ablation,
        "red_queen_pathogen_single_factor_ablation": pathogen_ablation,
        "neuro_symbolic_2x2_factorial": {
            "cells": cells_serializable,
            "factorial_effects_total_intake": eff_tot,
            "factorial_effects_post_shock_intake": eff_post,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nTotal Phase-IV 10-World Vectorized Pilot Elapsed: {total_elapsed}s | Peak VRAM: {peak_vram_mb} MB")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
