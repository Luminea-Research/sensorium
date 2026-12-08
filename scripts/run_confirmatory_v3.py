"""Locked Pre-Registered Confirmatory Campaign Runner (k = 30 Disjoint Worlds)
for Project Sensorium (V3).

Executes Phases I–IV across the strictly untouched `CONFIRMATORY_WORLD_SEEDS` (`90_001..90_030`)
with ZERO hyperparameter or architectural modifications to `v3/sensorium/` (frozen at Commit 9e360c5).

Outputs:
  - `v3/results/phase1_confirmatory_k30.json`
  - `v3/results/phase2_confirmatory_k30.json`
  - `v3/results/phase3_confirmatory_k30.json`
  - `v3/results/phase4_confirmatory_k30.json`
  - `v3/results/confirmatory_v3_manifest.json` (cryptographic SHA-256 freeze manifest + master results)
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

V3_ROOT = Path(__file__).resolve().parent.parent
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

import numpy as np
import torch
from scipy import stats

from sensorium.assays import (
    PHASE2_ARM_SPECS,
    compute_paired_power_sample_size,
    run_2x2_neuro_symbolic_experiment,
    run_phase1_quadruplet_experiment,
    run_phase2_evolution_experiment,
    run_phase3_multiworld_experiment,
    run_red_queen_pathogen_single_factor_ablation,
    run_regime_shock_single_factor_ablation,
)
from sensorium.config import CONFIRMATORY_WORLD_SEEDS, detect_compute_device


RESULTS_DIR = V3_ROOT / "results"


# ==============================================================================
# Statistical & Cryptographic Freeze Helpers
# ==============================================================================


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def collect_frozen_codebase_hashes() -> dict[str, str]:
    pkg_dir = V3_ROOT / "sensorium"
    hashes: dict[str, str] = {}
    for py_file in sorted(pkg_dir.rglob("*.py")):
        rel = py_file.relative_to(V3_ROOT).as_posix()
        hashes[rel] = sha256_file(py_file)
    return hashes


def get_git_head_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(V3_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def paired_contrast_stats(
    vec_a: list[float] | np.ndarray,
    vec_b: list[float] | np.ndarray,
    bootstrap_seed: int = 20261208,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    diffs = a - b
    n = int(diffs.size)
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if n > 1 else 0.0
    dz = abs(mean_diff) / max(std_diff, 1e-12) if std_diff > 1e-12 else 0.0

    if np.any(np.abs(diffs) > 1e-12):
        w_p = float(stats.wilcoxon(a, b, alternative="two-sided").pvalue)
        t_p = float(stats.ttest_rel(a, b).pvalue)
    else:
        w_p = 1.0
        t_p = 1.0

    rng = np.random.default_rng(bootstrap_seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])

    wins_a = int(np.sum(diffs > 1e-12))
    losses_a = int(np.sum(diffs < -1e-12))
    ties = n - wins_a - losses_a

    return {
        "n_worlds": n,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "mean_diff": round(mean_diff, 6),
        "std_diff": round(std_diff, 6),
        "ci95_boot_low": round(float(ci_low), 6),
        "ci95_boot_high": round(float(ci_high), 6),
        "cohens_dz": round(float(dz), 4),
        "wins_a": wins_a,
        "losses_a": losses_a,
        "ties": ties,
        "wilcoxon_two_sided_p": float(f"{w_p:.8g}"),
        "ttest_two_sided_p": float(f"{t_p:.8g}"),
        "achieved_power_info": compute_paired_power_sample_size(diffs),
    }


def apply_holm_bonferroni(contrasts: dict[str, dict[str, Any]], p_key: str = "wilcoxon_two_sided_p") -> None:
    """Adds `holm_bonferroni_p` in-place across a family of paired hypothesis tests."""
    items = [(name, d[p_key]) for name, d in contrasts.items()]
    items_sorted = sorted(items, key=lambda kv: kv[1])
    m = len(items_sorted)
    running_max = 0.0
    for rank_idx, (name, raw_p) in enumerate(items_sorted):
        adj = min(1.0, raw_p * (m - rank_idx))
        running_max = max(running_max, adj)
        contrasts[name]["holm_bonferroni_p"] = float(f"{running_max:.8g}")


# ==============================================================================
# Top-Level Picklable Workers for Phase I & Phase II Per-World Execution
# ==============================================================================


def _phase1_worker(seed: int) -> tuple[int, dict[str, dict[str, float]]]:
    res = run_phase1_quadruplet_experiment(seed=seed, batch_size=32, dev_macro_steps=260)
    out: dict[str, dict[str, float]] = {}
    for cond, m in res.items():
        out[cond] = {
            "mse": m.intervention_action_mse,
            "val": m.valence_prediction_corr,
            "mir": m.mirror_self_accuracy,
            "prec": m.foraging_food_precision,
            "net": m.foraging_net_intake,
        }
    return seed, out


def _phase2_worker(seed: int) -> tuple[int, dict[str, dict[str, float]]]:
    res = run_phase2_evolution_experiment(
        seed=seed,
        batch_size=32,
        num_generations=10,
        life_macro_steps=110,
        cal_macro_steps=150,
    )
    out: dict[str, dict[str, float]] = {}
    for arm, r in res.items():
        b0, m0 = r.g0_eval.birth_t0, r.g0_eval.mature_tT
        bf, mf = r.g_final_eval.birth_t0, r.g_final_eval.mature_tT
        out[arm] = {
            "g0_birth_net": b0.foraging_net_intake,
            "g0_mature_net": m0.foraging_net_intake,
            "gf_birth_mse": bf.intervention_action_mse,
            "gf_birth_mir": bf.mirror_self_accuracy,
            "gf_birth_prec": bf.foraging_food_precision,
            "gf_birth_net": bf.foraging_net_intake,
            "gf_mature_mse": mf.intervention_action_mse,
            "gf_mature_val": mf.valence_prediction_corr,
            "gf_mature_mir": mf.mirror_self_accuracy,
            "gf_mature_prec": mf.foraging_food_precision,
            "gf_mature_net": mf.foraging_net_intake,
        }
    return seed, out


# ==============================================================================
# Phase I–IV Confirmatory Runners (k = 30)
# ==============================================================================


def run_confirmatory_phase1(seeds: list[int], workers: int, info: dict[str, Any]) -> Path:
    print(f"\n[Phase I] Running k={len(seeds)} confirmatory worlds (workers={workers})...", flush=True)
    t0 = time.perf_counter()
    conditions = [
        "untrained_innate",
        "active_closed_loop",
        "passive_yoked_gondola",
        "passive_alien_sensor",
    ]
    by_seed: dict[int, dict[str, dict[str, float]]] = {}
    if workers > 1:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_phase1_worker, s) for s in seeds]
            for idx, fut in enumerate(cf.as_completed(futures), start=1):
                s, res = fut.result()
                by_seed[s] = res
                if idx % 5 == 0 or idx == len(seeds):
                    print(f"  Phase I progress: {idx}/{len(seeds)} worlds complete ({time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        for idx, s in enumerate(seeds, start=1):
            _, res = _phase1_worker(s)
            by_seed[s] = res
            if idx % 5 == 0 or idx == len(seeds):
                print(f"  Phase I progress: {idx}/{len(seeds)} worlds complete ({time.perf_counter()-t0:.1f}s)", flush=True)

    agg: dict[str, dict[str, list[float]]] = {
        c: {"mse": [], "val": [], "mir": [], "prec": [], "net": []} for c in conditions
    }
    for s in seeds:
        for c in conditions:
            for k in agg[c]:
                agg[c][k].append(by_seed[s][c][k])

    summary_by_cond: dict[str, dict[str, float]] = {}
    for c in conditions:
        d = agg[c]
        summary_by_cond[c] = {
            "cf_mse_mean": round(float(np.mean(d["mse"])), 6),
            "cf_mse_std": round(float(np.std(d["mse"], ddof=1)), 6),
            "valence_corr_mean": round(float(np.mean(d["val"])), 4),
            "valence_corr_std": round(float(np.std(d["val"], ddof=1)), 4),
            "mirror_self_acc_mean": round(float(np.mean(d["mir"])), 4),
            "mirror_self_acc_std": round(float(np.std(d["mir"], ddof=1)), 4),
            "foraging_precision_mean": round(float(np.mean(d["prec"])), 4),
            "foraging_net_intake_mean": round(float(np.mean(d["net"])), 4),
            "foraging_net_intake_std": round(float(np.std(d["net"], ddof=1)), 4),
        }

    comparisons = [
        ("cf_mse_yoked_minus_active", agg["passive_yoked_gondola"]["mse"], agg["active_closed_loop"]["mse"]),
        ("cf_mse_alien_minus_active", agg["passive_alien_sensor"]["mse"], agg["active_closed_loop"]["mse"]),
        ("mirror_active_vs_yoked", agg["active_closed_loop"]["mir"], agg["passive_yoked_gondola"]["mir"]),
        ("mirror_active_vs_alien", agg["active_closed_loop"]["mir"], agg["passive_alien_sensor"]["mir"]),
        ("valence_active_vs_yoked", agg["active_closed_loop"]["val"], agg["passive_yoked_gondola"]["val"]),
        ("valence_active_vs_alien", agg["active_closed_loop"]["val"], agg["passive_alien_sensor"]["val"]),
        ("precision_active_vs_yoked", agg["active_closed_loop"]["prec"], agg["passive_yoked_gondola"]["prec"]),
        ("net_intake_active_vs_yoked", agg["active_closed_loop"]["net"], agg["passive_yoked_gondola"]["net"]),
        ("net_intake_active_vs_alien", agg["active_closed_loop"]["net"], agg["passive_alien_sensor"]["net"]),
    ]
    contrasts: dict[str, dict[str, Any]] = {}
    for idx, (label, va, vb) in enumerate(comparisons):
        contrasts[label] = paired_contrast_stats(va, vb, bootstrap_seed=91000 + idx)
    apply_holm_bonferroni(contrasts)

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "phase": "Phase I — Confirmatory (k=30): Imperfect Perception, Forward World Model, Held & Hein & Mirror Reafference",
        "seed_partition": "CONFIRMATORY_WORLD_SEEDS",
        "seeds": seeds,
        "batch_size_per_world": 32,
        "total_organisms_per_condition": len(seeds) * 32,
        "dev_macro_steps": 260,
        "device": {"name": info["name"], "backend": info["backend"], "cuda_version": info["cuda_version"]},
        "elapsed_seconds": elapsed,
        "summary": summary_by_cond,
        "contrasts": contrasts,
        "per_seed_series": agg,
    }
    out_path = RESULTS_DIR / "phase1_confirmatory_k30.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Phase I] Saved -> {out_path} ({elapsed}s)", flush=True)
    return out_path


def run_confirmatory_phase3(seeds: list[int], info: dict[str, Any]) -> Path:
    print(f"\n[Phase III] Running k={len(seeds)} confirmatory worlds simultaneously on CUDA...", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    regimes_cfg = {
        "high_deception_5h_5d_2b": {"honest": 5, "deceptive": 5, "babbler": 2},
        "complementary_coop_7h_1d_2b": {"honest": 7, "deceptive": 1, "babbler": 2},
    }
    regimes_out: dict[str, Any] = {}
    for r_idx, (reg_name, rcfg) in enumerate(regimes_cfg.items()):
        rt0 = time.perf_counter()
        res = run_phase3_multiworld_experiment(
            world_seeds=seeds,
            num_focal=16,
            num_honest_peers=rcfg["honest"],
            num_deceptive_peers=rcfg["deceptive"],
            num_babbler_peers=rcfg["babbler"],
            cal_macro_steps=200,
            social_macro_steps=160,
        )
        r_elapsed = round(time.perf_counter() - rt0, 2)
        solo = res["no_social"]
        cred = res["credulous"]
        conseq = res["consequence_only"]
        adc = res["tripartite_adc"]

        pairs = [
            ("adc_vs_consequence_only_net", adc.per_world_net_intake, conseq.per_world_net_intake),
            ("adc_vs_credulous_net", adc.per_world_net_intake, cred.per_world_net_intake),
            ("adc_vs_no_social_net", adc.per_world_net_intake, solo.per_world_net_intake),
            ("credulous_vs_no_social_net", cred.per_world_net_intake, solo.per_world_net_intake),
            ("adc_vs_consequence_only_trust_gap", adc.per_world_trust_gap, conseq.per_world_trust_gap),
            ("consequence_minus_adc_toxin_hits", conseq.per_world_toxin_hits, adc.per_world_toxin_hits),
        ]
        contrasts: dict[str, dict[str, Any]] = {}
        for c_idx, (cname, va, vb) in enumerate(pairs):
            contrasts[cname] = paired_contrast_stats(va, vb, bootstrap_seed=93000 + r_idx * 100 + c_idx)
        apply_holm_bonferroni(contrasts)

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
            "contrasts": contrasts,
            "full_arm_metrics": {k: asdict(v) for k, v in res.items()},
        }
        print(f"  Phase III [{reg_name}] complete in {r_elapsed}s | ADC={adc.mean_net_intake:+.4f}, C-only={conseq.mean_net_intake:+.4f}, Solo={solo.mean_net_intake:+.4f}", flush=True)

    total_elapsed = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0
    payload = {
        "phase": "Phase III — Confirmatory (k=30): Multi-World Social Epistemic Vigilance & Tripartite (A-D-C) Attribution",
        "seed_partition": "CONFIRMATORY_WORLD_SEEDS",
        "seeds": seeds,
        "num_focal_per_world": 16,
        "total_focal_organisms_per_arm": len(seeds) * 16,
        "cal_macro_steps": 200,
        "social_macro_steps": 160,
        "device": {
            "name": info["name"],
            "backend": info["backend"],
            "cuda_version": info["cuda_version"],
            "peak_vram_mb": peak_vram_mb,
        },
        "total_elapsed_seconds": total_elapsed,
        "regimes": regimes_out,
    }
    out_path = RESULTS_DIR / "phase3_confirmatory_k30.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Phase III] Saved -> {out_path} ({total_elapsed}s, Peak VRAM {peak_vram_mb} MB)", flush=True)
    return out_path


def run_confirmatory_phase4(seeds: list[int], info: dict[str, Any]) -> Path:
    print(f"\n[Phase IV] Running k={len(seeds)} confirmatory worlds simultaneously on CUDA...", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    # 1. Regime Shock Single-Factor Ablation
    t_sh = time.perf_counter()
    shock_ablation = run_regime_shock_single_factor_ablation(
        world_seeds=seeds,
        batch_per_world=24,
        evolve_generations=6,
        test_macro_steps=200,
    )
    for idx, cond_key in enumerate(("A6_no_shock", "with_regime_shock")):
        pw = shock_ablation[cond_key]["per_world"]
        shock_ablation[cond_key]["contrast_plastic_vs_innate"] = paired_contrast_stats(
            pw["plastic_level1_enabled"],
            pw["innate_only_no_plasticity"],
            bootstrap_seed=94100 + idx,
        )
    diff_no_shock = np.asarray(shock_ablation["A6_no_shock"]["per_world"]["plastic_level1_enabled"]) - np.asarray(
        shock_ablation["A6_no_shock"]["per_world"]["innate_only_no_plasticity"]
    )
    diff_with_shock = np.asarray(shock_ablation["with_regime_shock"]["per_world"]["plastic_level1_enabled"]) - np.asarray(
        shock_ablation["with_regime_shock"]["per_world"]["innate_only_no_plasticity"]
    )
    shock_ablation["difference_in_differences_shock_vs_noshock"] = paired_contrast_stats(
        diff_with_shock, diff_no_shock, bootstrap_seed=94150
    )
    print(f"  Phase IV [1/3 Regime Shock] complete in {time.perf_counter()-t_sh:.1f}s", flush=True)

    # 2. Red-Queen Pathogen Single-Factor Ablation
    t_rq = time.perf_counter()
    pathogen_ablation = run_red_queen_pathogen_single_factor_ablation(
        world_seeds=seeds,
        batch_per_world=24,
        num_generations=9,
        life_macro_steps=90,
    )
    for idx, cond_key in enumerate(("A5_no_pathogen", "with_red_queen_pathogen")):
        a2 = pathogen_ablation[cond_key]["arms"]["A2_asexual"]
        a3 = pathogen_ablation[cond_key]["arms"]["A3_aligned"]
        pathogen_ablation[cond_key]["contrast_sex_vs_asex_energy"] = paired_contrast_stats(
            a3["per_world_final_energy"], a2["per_world_final_energy"], bootstrap_seed=94200 + idx * 10
        )
        pathogen_ablation[cond_key]["contrast_sex_vs_asex_diversity"] = paired_contrast_stats(
            a3["per_world_diversity"], a2["per_world_diversity"], bootstrap_seed=94205 + idx * 10
        )
    sex_gap_no_path = np.asarray(
        pathogen_ablation["A5_no_pathogen"]["arms"]["A3_aligned"]["per_world_final_energy"]
    ) - np.asarray(pathogen_ablation["A5_no_pathogen"]["arms"]["A2_asexual"]["per_world_final_energy"])
    sex_gap_with_path = np.asarray(
        pathogen_ablation["with_red_queen_pathogen"]["arms"]["A3_aligned"]["per_world_final_energy"]
    ) - np.asarray(pathogen_ablation["with_red_queen_pathogen"]["arms"]["A2_asexual"]["per_world_final_energy"])
    pathogen_ablation["difference_in_differences_pathogen_shift"] = paired_contrast_stats(
        sex_gap_with_path, sex_gap_no_path, bootstrap_seed=94299
    )
    print(f"  Phase IV [2/3 Red-Queen Pathogen] complete in {time.perf_counter()-t_rq:.1f}s", flush=True)

    # 3. Formal 2x2 Neuro-Symbolic Factorial Experiment
    t_ns = time.perf_counter()
    ns_2x2 = run_2x2_neuro_symbolic_experiment(
        world_seeds=seeds,
        batch_per_world=32,
        total_macro_steps=240,
        shock_macro_step=120,
        enable_shock=True,
    )
    cells_ser = {cname: asdict(cm) for cname, cm in ns_2x2["cells"].items()}
    y00 = np.asarray(cells_ser["N0_S0_A0_static"]["per_world_total_intake"])
    y01 = np.asarray(cells_ser["N0_S1_A8_symbolic"]["per_world_total_intake"])
    y10 = np.asarray(cells_ser["N1_S0_Path2_neural"]["per_world_total_intake"])
    y11 = np.asarray(cells_ser["N1_S1_A9_hybrid"]["per_world_total_intake"])
    zeros = np.zeros_like(y00)

    p00 = np.asarray(cells_ser["N0_S0_A0_static"]["per_world_post_shock_intake"])
    p01 = np.asarray(cells_ser["N0_S1_A8_symbolic"]["per_world_post_shock_intake"])
    p10 = np.asarray(cells_ser["N1_S0_Path2_neural"]["per_world_post_shock_intake"])
    p11 = np.asarray(cells_ser["N1_S1_A9_hybrid"]["per_world_post_shock_intake"])

    ns_contrasts = {
        "main_effect_neural_total": paired_contrast_stats(0.5 * ((y10 - y00) + (y11 - y01)), zeros, bootstrap_seed=94301),
        "main_effect_symbolic_total": paired_contrast_stats(0.5 * ((y01 - y00) + (y11 - y10)), zeros, bootstrap_seed=94302),
        "interaction_beta12_total": paired_contrast_stats(y11 - y10 - y01 + y00, zeros, bootstrap_seed=94303),
        "interaction_beta12_post_shock": paired_contrast_stats(p11 - p10 - p01 + p00, zeros, bootstrap_seed=94304),
        "hybrid_vs_neural_post_shock": paired_contrast_stats(p11, p10, bootstrap_seed=94305),
        "hybrid_vs_symbolic_total": paired_contrast_stats(y11, y01, bootstrap_seed=94306),
    }
    apply_holm_bonferroni(ns_contrasts)
    print(f"  Phase IV [3/3 2x2 Neuro-Symbolic] complete in {time.perf_counter()-t_ns:.1f}s", flush=True)

    total_elapsed = round(time.perf_counter() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0

    payload = {
        "phase": "Phase IV — Confirmatory (k=30): Orthogonal Ecological Amplifier Ablations & 2x2 Neuro-Symbolic Interaction",
        "seed_partition": "CONFIRMATORY_WORLD_SEEDS",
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
            "cells": cells_ser,
            "factorial_effects_total_intake": ns_2x2["factorial_effects_total_intake"],
            "factorial_effects_post_shock_intake": ns_2x2["factorial_effects_post_shock_intake"],
            "confirmatory_contrasts_holm": ns_contrasts,
        },
    }
    out_path = RESULTS_DIR / "phase4_confirmatory_k30.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Phase IV] Saved -> {out_path} ({total_elapsed}s, Peak VRAM {peak_vram_mb} MB)", flush=True)
    return out_path


def run_confirmatory_phase2(seeds: list[int], workers: int, info: dict[str, Any]) -> Path:
    print(f"\n[Phase II] Running k={len(seeds)} confirmatory worlds (workers={workers})...", flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    t0 = time.perf_counter()
    arms = list(PHASE2_ARM_SPECS.keys())
    by_seed: dict[int, dict[str, dict[str, float]]] = {}

    if workers > 1:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_phase2_worker, s) for s in seeds]
            for idx, fut in enumerate(cf.as_completed(futures), start=1):
                s, res = fut.result()
                by_seed[s] = res
                print(
                    f"  Phase II [{idx:02d}/{len(seeds)}] Seed {s} done ({time.perf_counter()-t0:.1f}s) | "
                    f"A3_aligned(t0/tT)={res['A3_aligned']['gf_birth_net']:+.3f}/{res['A3_aligned']['gf_mature_net']:+.3f} | "
                    f"A4_naive(tT)={res['A4_naive']['gf_mature_net']:+.3f}",
                    flush=True,
                )
    else:
        for idx, s in enumerate(seeds, start=1):
            _, res = _phase2_worker(s)
            by_seed[s] = res
            print(
                f"  Phase II [{idx:02d}/{len(seeds)}] Seed {s} done ({time.perf_counter()-t0:.1f}s) | "
                f"A3_aligned(t0/tT)={res['A3_aligned']['gf_birth_net']:+.3f}/{res['A3_aligned']['gf_mature_net']:+.3f}",
                flush=True,
            )

    keys = [
        "g0_birth_net", "g0_mature_net",
        "gf_birth_mse", "gf_birth_mir", "gf_birth_prec", "gf_birth_net",
        "gf_mature_mse", "gf_mature_val", "gf_mature_mir", "gf_mature_prec", "gf_mature_net",
    ]
    series: dict[str, dict[str, list[float]]] = {a: {k: [] for k in keys} for a in arms}
    for s in seeds:
        for a in arms:
            for k in keys:
                series[a][k].append(by_seed[s][a][k])

    summary_by_arm: dict[str, dict[str, float]] = {}
    for a in arms:
        d = series[a]
        summary_by_arm[a] = {k: round(float(np.mean(vals)), 5) for k, vals in d.items()}
        summary_by_arm[a]["gf_mature_net_std"] = round(float(np.std(d["gf_mature_net"], ddof=1)), 5)
        summary_by_arm[a]["gf_birth_net_std"] = round(float(np.std(d["gf_birth_net"], ddof=1)), 5)

    contrast_specs = [
        ("genetic_assimilation_A3_birth_gf_vs_g0", series["A3_aligned"]["gf_birth_net"], series["A3_aligned"]["g0_birth_net"]),
        ("cumulative_lineage_A3_mature_gf_vs_g0", series["A3_aligned"]["gf_mature_net"], series["A3_aligned"]["g0_mature_net"]),
        ("lifetime_plasticity_gain_A3_mature_vs_birth", series["A3_aligned"]["gf_mature_net"], series["A3_aligned"]["gf_birth_net"]),
        ("two_timescale_A3_vs_evo_no_plasticity", series["A3_aligned"]["gf_mature_net"], series["evo_no_plasticity"]["gf_mature_net"]),
        ("rebasin_A3_aligned_vs_A4_naive_mature", series["A3_aligned"]["gf_mature_net"], series["A4_naive"]["gf_mature_net"]),
        ("rebasin_A3_aligned_vs_A4_naive_birth", series["A3_aligned"]["gf_birth_net"], series["A4_naive"]["gf_birth_net"]),
        ("rebasin_A3_aligned_vs_A3_modular_mature", series["A3_aligned"]["gf_mature_net"], series["A3_modular"]["gf_mature_net"]),
        ("rebasin_A3_aligned_vs_A2_asexual_mature", series["A3_aligned"]["gf_mature_net"], series["A2_asexual"]["gf_mature_net"]),
    ]
    contrasts: dict[str, dict[str, Any]] = {}
    for idx, (label, va, vb) in enumerate(contrast_specs):
        contrasts[label] = paired_contrast_stats(va, vb, bootstrap_seed=92000 + idx)
    apply_holm_bonferroni(contrasts)

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "phase": "Phase II — Confirmatory (k=30): Level-1 Plasticity vs. Level-2 Multigenerational Weight Recombination",
        "seed_partition": "CONFIRMATORY_WORLD_SEEDS",
        "seeds": seeds,
        "batch_size_per_generation": 32,
        "num_generations": 10,
        "total_lifetimes_simulated": len(seeds) * len(arms) * 10 * 32,
        "life_macro_steps": 110,
        "cal_macro_steps": 150,
        "device": {"name": info["name"], "backend": info["backend"], "cuda_version": info["cuda_version"]},
        "elapsed_seconds": elapsed,
        "summary_by_arm": summary_by_arm,
        "contrasts": contrasts,
        "per_seed_series": series,
    }
    out_path = RESULTS_DIR / "phase2_confirmatory_k30.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Phase II] Saved -> {out_path} ({elapsed}s)", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute locked k=30 Confirmatory Campaign for Project Sensorium (V3).")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes for Phase I & Phase II.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = list(CONFIRMATORY_WORLD_SEEDS)
    assert len(seeds) == 30 and seeds[0] == 90_001 and seeds[-1] == 90_030

    code_hashes_before = collect_frozen_codebase_hashes()
    git_commit = get_git_head_commit()
    info = detect_compute_device(prefer_cuda=True)

    print("======================================================================", flush=True)
    print(" PROJECT SENSORIUM (V3) — LOCKED CONFIRMATORY CAMPAIGN (k = 30 WORLDS)", flush=True)
    print(f" Frozen Git Commit : {git_commit}", flush=True)
    print(f" Compute Device    : {info['name']} ({info['backend']}, CUDA {info['cuda_version']})", flush=True)
    print(f" Seed Partition    : CONFIRMATORY_WORLD_SEEDS [{seeds[0]}..{seeds[-1]}] (n={len(seeds)})", flush=True)
    print(f" Frozen Files      : {len(code_hashes_before)} sensorium/*.py modules hashed", flush=True)
    print("======================================================================", flush=True)

    campaign_t0 = time.perf_counter()
    p1_path = run_confirmatory_phase1(seeds, workers=args.workers, info=info)
    p3_path = run_confirmatory_phase3(seeds, info=info)
    p4_path = run_confirmatory_phase4(seeds, info=info)
    p2_path = run_confirmatory_phase2(seeds, workers=args.workers, info=info)
    total_campaign_s = round(time.perf_counter() - campaign_t0, 2)

    code_hashes_after = collect_frozen_codebase_hashes()
    assert code_hashes_before == code_hashes_after, "CRITICAL: Frozen sensorium/ codebase changed during confirmatory run!"

    output_files = {
        "phase1": p1_path,
        "phase2": p2_path,
        "phase3": p3_path,
        "phase4": p4_path,
    }
    manifest = {
        "project": "Project Sensorium (V3) — Staged Causal ALife & Embodied Epistemic Vigilance",
        "organization": "Luminea Research — Independent AI Research, Munich, Germany",
        "frozen_git_commit": git_commit,
        "seed_partition": "CONFIRMATORY_WORLD_SEEDS",
        "confirmatory_seeds": seeds,
        "num_confirmatory_worlds": len(seeds),
        "external_api_cost_eur": 0.0,
        "device": {
            "name": info["name"],
            "backend": info["backend"],
            "cuda_version": info["cuda_version"],
            "total_vram_mb": info["total_vram_mb"],
        },
        "total_campaign_elapsed_seconds": total_campaign_s,
        "codebase_unchanged_verified": True,
        "frozen_sensorium_sha256": code_hashes_after,
        "result_artifacts_sha256": {
            k: {"path": p.relative_to(V3_ROOT).as_posix(), "sha256": sha256_file(p)}
            for k, p in output_files.items()
        },
    }
    manifest_path = RESULTS_DIR / "confirmatory_v3_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n======================================================================", flush=True)
    print(f" ALL 4 CONFIRMATORY PHASES COMPLETE IN {total_campaign_s}s ({total_campaign_s/60:.2f} min)", flush=True)
    print(f" Manifest -> {manifest_path}", flush=True)
    print("======================================================================", flush=True)


if __name__ == "__main__":
    main()
