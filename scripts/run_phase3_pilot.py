"""Reproducible Multi-World Vectorized CUDA CLI Runner for Phase III of Project Sensorium (V3):
Social Epistemic Vigilance, Voluntary Complementary Foraging (Zero Forced Locks), and
Tripartite (`A-D-C`) vs. Consequence-Only (`C`-only) Attribution Ablation.

Executes all `W` pilot worlds simultaneously in parallel on CUDA across two ecological regimes:
  1. `high_deception_5h_5d_2b`       : 5 honest imperfect peers, 5 deceptive lure bluffers, 2 babblers
                                       (58% adversarial/noisy signal pollution — tests bluff immunity).
  2. `complementary_coop_7h_1d_2b`   : 7 honest imperfect peers, 1 deceptive bluffer, 2 babblers
                                       (tests voluntary social foraging synergy over `no_social` solo
                                       foraging without artificial 2-agent door locks).

Strictly uses `PILOT_WORLD_SEEDS` (`10_001..10_020`) and never touches `CONFIRMATORY_WORLD_SEEDS`.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from sensorium.assays import compute_paired_power_sample_size, run_phase3_multiworld_experiment
from sensorium.config import PILOT_WORLD_SEEDS, detect_compute_device


def _analyze_regime(res_dict: dict[str, object]) -> tuple[dict[str, float], dict[str, dict[str, float | int]]]:
    solo = res_dict["no_social"]
    cred = res_dict["credulous"]
    conseq = res_dict["consequence_only"]
    adc = res_dict["tripartite_adc"]

    contrasts = [
        ("adc_vs_consequence_only_net", adc.per_world_net_intake, conseq.per_world_net_intake),
        ("adc_vs_credulous_net", adc.per_world_net_intake, cred.per_world_net_intake),
        ("adc_vs_no_social_net", adc.per_world_net_intake, solo.per_world_net_intake),
        ("credulous_vs_no_social_net", cred.per_world_net_intake, solo.per_world_net_intake),
        ("adc_vs_consequence_only_trust_gap", adc.per_world_trust_gap, conseq.per_world_trust_gap),
        ("adc_vs_consequence_only_toxin_hits", conseq.per_world_toxin_hits, adc.per_world_toxin_hits),
    ]
    wilcoxon_p: dict[str, float] = {}
    power_out: dict[str, dict[str, float | int]] = {}
    for name, va, vb in contrasts:
        diffs = np.asarray(va, dtype=np.float64) - np.asarray(vb, dtype=np.float64)
        if np.any(np.abs(diffs) > 1e-9):
            wilcoxon_p[name] = round(float(stats.wilcoxon(va, vb).pvalue), 6)
        else:
            wilcoxon_p[name] = 1.0
        power_out[name] = compute_paired_power_sample_size(diffs)
    return wilcoxon_p, power_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run vectorized Phase-III Social Pilot Study on local GPU.")
    parser.add_argument("--num-seeds", type=int, default=10, help="Number of PILOT_WORLD_SEEDS to run simultaneously.")
    parser.add_argument("--num-focal", type=int, default=16, help="Focal organisms per shared world.")
    parser.add_argument("--cal-steps", type=int, default=200, help="Pre-social individual sensorimotor calibration steps.")
    parser.add_argument("--social-steps", type=int, default=160, help="Shared social ecology macro-steps.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "phase3_pilot_summary.json",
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

    regimes_cfg = {
        "high_deception_5h_5d_2b": {"honest": 5, "deceptive": 5, "babbler": 2},
        "complementary_coop_7h_1d_2b": {"honest": 7, "deceptive": 1, "babbler": 2},
    }

    regimes_out: dict[str, object] = {}
    for reg_name, rcfg in regimes_cfg.items():
        rt0 = time.perf_counter()
        res = run_phase3_multiworld_experiment(
            world_seeds=seeds,
            num_focal=args.num_focal,
            num_honest_peers=rcfg["honest"],
            num_deceptive_peers=rcfg["deceptive"],
            num_babbler_peers=rcfg["babbler"],
            cal_macro_steps=args.cal_steps,
            social_macro_steps=args.social_steps,
        )
        r_elapsed = round(time.perf_counter() - rt0, 2)
        wp, pwr = _analyze_regime(res)

        compact_summary = {
            m_name: {
                "mean_net_intake": m.mean_net_intake,
                "std_net_intake": m.std_net_intake,
                "mean_food_precision": m.mean_food_precision,
                "mean_toxin_hits_per_agent": m.mean_toxin_hits_per_agent,
                "mean_trust_honest": m.mean_trust_honest,
                "mean_trust_deceptive": m.mean_trust_deceptive,
                "mean_trust_gap": m.mean_trust_gap,
            }
            for m_name, m in res.items()
        }
        regimes_out[reg_name] = {
            "peer_composition": rcfg,
            "elapsed_seconds": r_elapsed,
            "summary": compact_summary,
            "paired_wilcoxon_two_sided_p": wp,
            "pilot_power_analysis_80pct_alpha05": pwr,
            "full_arm_metrics": {k: asdict(v) for k, v in res.items()},
        }
        print(f"\n=== REGIME: {reg_name} ({r_elapsed}s across {len(seeds)} parallel worlds!) ===")
        print(json.dumps(compact_summary, indent=2))
        print("Paired Wilcoxon p-values:", json.dumps(wp, indent=2))

    total_elapsed = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0

    payload = {
        "phase": "Phase III — Multi-World Social Epistemic Vigilance & Tripartite (A-D-C) Attribution",
        "seed_partition": "PILOT_WORLD_SEEDS",
        "seeds": seeds,
        "num_focal_per_world": args.num_focal,
        "cal_macro_steps": args.cal_steps,
        "social_macro_steps": args.social_steps,
        "device": {
            "name": info["name"],
            "backend": info["backend"],
            "cuda_version": info["cuda_version"],
            "peak_vram_mb": peak_vram_mb,
        },
        "total_elapsed_seconds": total_elapsed,
        "regimes": regimes_out,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nTotal Phase-III 10-World Vectorized Pilot Elapsed: {total_elapsed}s | Peak VRAM: {peak_vram_mb} MB")
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
