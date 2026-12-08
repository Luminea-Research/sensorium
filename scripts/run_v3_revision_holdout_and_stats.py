"""Post-Review Phase-I Disjoint Holdout Runner (k = 30 Worlds, Seeds 95,001..95,030)
and Complete Supplementary Statistical Audit Generator for Project Sensorium (V3).

Addresses peer-review findings transparently:
  1. Executes Phase I with the non-degenerate active-limb Held & Hein (1963) yoked gondola twin
     (`u_yoked != 0`, decoupled from physical motion) alongside `passive_no_motor` (`u = 0`,
     isolating the linear-algebraic `1`-column cancellation) on the fresh, strictly disjoint
     30-world holdout partition `PHASE1_REVISED_HOLDOUT_SEEDS` (`95_001..95_030`), saving
     `v3/results/phase1_revised_holdout_k30.json` while preserving `phase1_confirmatory_k30.json`.
  2. Extracts exact deterministic 30-world `per_world_pathogen_drain` vectors on `CONFIRMATORY_WORLD_SEEDS`
     (`90_001..90_030`), verifying bit-for-bit agreement with `phase4_confirmatory_k30.json`.
  3. Computes Two One-Sided Tests (TOST) equivalence statistics, unbounded non-central-t power sample
     sizes, Phase-II direct Baldwin acceleration tests (at both t=0 birth and t=T maturity), Phase-III
     credulous & toxin-hit contrasts, and Phase-IV pathogen-drain paired Wilcoxon tests, saving
     `v3/results/v3_revision_statistical_supplements.json` and `v3/results/revision_v3_manifest.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

V3_ROOT = Path(__file__).resolve().parent.parent
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

import numpy as np
from scipy import stats

from sensorium.assays import (
    run_phase1_quadruplet_experiment,
    run_red_queen_pathogen_single_factor_ablation,
)
from sensorium.config import (
    CONFIRMATORY_WORLD_SEEDS,
    PHASE1_REVISED_HOLDOUT_SEEDS,
    detect_compute_device,
)

RESULTS_DIR = V3_ROOT / "results"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def collect_codebase_hashes() -> dict[str, str]:
    pkg_dir = V3_ROOT / "sensorium"
    hashes: dict[str, str] = {}
    for py_file in sorted(pkg_dir.rglob("*.py")):
        rel = py_file.relative_to(V3_ROOT).as_posix()
        hashes[rel] = sha256_file(py_file)
    return hashes


def unbounded_paired_power_sample_size(
    paired_diffs: list[float] | np.ndarray,
    alpha: float = 0.05,
    target_power: float = 0.80,
    min_k: int = 5,
    max_k: int = 5000,
) -> dict[str, float | int]:
    """Exact two-sided non-central Student-t required sample size without the max_k=200 cap."""
    arr = np.asarray(paired_diffs, dtype=np.float64)
    mean_diff = float(np.mean(arr))
    std_diff = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    if std_diff < 1e-12:
        dz = float("inf") if abs(mean_diff) > 0 else 0.0
    else:
        dz = abs(mean_diff) / std_diff

    if dz == 0.0:
        return {"mean_diff": 0.0, "std_diff": round(std_diff, 6), "cohens_dz": 0.0, "required_k_80pct": max_k}
    if np.isinf(dz):
        return {"mean_diff": round(mean_diff, 6), "std_diff": 0.0, "cohens_dz": 999.0, "required_k_80pct": min_k}

    # Exact achieved power at current k = arr.size
    k_curr = int(arr.size)
    df_curr = k_curr - 1
    t_crit_curr = float(stats.t.ppf(1.0 - alpha / 2.0, df_curr))
    ncp_curr = dz * np.sqrt(k_curr)
    achieved_pwr = float(
        (1.0 - stats.nct.cdf(t_crit_curr, df_curr, ncp_curr))
        + stats.nct.cdf(-t_crit_curr, df_curr, ncp_curr)
    )
    if np.isnan(achieved_pwr):
        achieved_pwr = 1.0 if ncp_curr > t_crit_curr + 3.0 else 0.0

    req_k = max_k
    for k in range(min_k, max_k + 1):
        df = k - 1
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
        ncp = dz * np.sqrt(k)
        power = float((1.0 - stats.nct.cdf(t_crit, df, ncp)) + stats.nct.cdf(-t_crit, df, ncp))
        if power >= target_power:
            req_k = k
            break

    return {
        "mean_diff": round(mean_diff, 6),
        "std_diff": round(std_diff, 6),
        "cohens_dz": round(float(dz), 4),
        "achieved_power_at_k30": round(achieved_pwr, 4),
        "required_k_80pct": int(req_k),
    }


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
        "achieved_power_info": unbounded_paired_power_sample_size(diffs),
    }


def apply_holm_bonferroni(contrasts: dict[str, dict[str, Any]], p_key: str = "wilcoxon_two_sided_p") -> None:
    items = [(name, d[p_key]) for name, d in contrasts.items()]
    items_sorted = sorted(items, key=lambda kv: kv[1])
    m = len(items_sorted)
    running_max = 0.0
    for rank_idx, (name, raw_p) in enumerate(items_sorted):
        adj = min(1.0, raw_p * (m - rank_idx))
        running_max = max(running_max, adj)
        contrasts[name]["holm_bonferroni_p"] = float(f"{running_max:.8g}")


def paired_tost_equivalence(
    vec_a: list[float] | np.ndarray,
    vec_b: list[float] | np.ndarray,
    eq_bound: float,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Two One-Sided Tests (TOST) for paired equivalence within [-eq_bound, +eq_bound].
    Rejects H0 (|mu_diff| >= eq_bound) at level alpha iff BOTH one-sided tests reject at alpha
    (equivalently, the (1 - 2*alpha) = 90% paired confidence interval lies strictly inside
    (-eq_bound, +eq_bound)). Reports both parametric paired-t TOST and non-parametric Wilcoxon TOST."""
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    diffs = a - b
    n = int(diffs.size)
    df = n - 1
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1))
    se = std_diff / np.sqrt(n)

    # One-sided paired t-tests:
    # H0_low: mu_diff <= -eq_bound  vs  H1_low: mu_diff > -eq_bound
    t_low = (mean_diff - (-eq_bound)) / max(se, 1e-12)
    p_t_low = float(1.0 - stats.t.cdf(t_low, df))
    # H0_high: mu_diff >= +eq_bound vs  H1_high: mu_diff < +eq_bound
    t_high = (mean_diff - eq_bound) / max(se, 1e-12)
    p_t_high = float(stats.t.cdf(t_high, df))
    p_tost_t = max(p_t_low, p_t_high)

    t_crit_90 = float(stats.t.ppf(1.0 - alpha, df))
    ci90_low = mean_diff - t_crit_90 * se
    ci90_high = mean_diff + t_crit_90 * se

    # Non-parametric one-sided Wilcoxon signed-rank tests on shifted differences
    p_w_low = float(stats.wilcoxon(diffs + eq_bound, alternative="greater").pvalue)
    p_w_high = float(stats.wilcoxon(diffs - eq_bound, alternative="less").pvalue)
    p_tost_wilcoxon = max(p_w_low, p_w_high)

    # Minimum detectable equivalence bound at 80% TOST power for k = n:
    # Approx (t_{1-alpha, df} + t_{1-beta/2, df}) * se
    t_beta2 = float(stats.t.ppf(1.0 - 0.20 / 2.0, df))
    min_powered_bound_80pct = (t_crit_90 + t_beta2) * se

    return {
        "n_worlds": n,
        "equivalence_bound_abs": eq_bound,
        "equivalence_bound_standardized_dz": round(eq_bound / max(std_diff, 1e-12), 4),
        "mean_diff": round(mean_diff, 6),
        "std_diff": round(std_diff, 6),
        "se_diff": round(float(se), 6),
        "ci90_t_low": round(float(ci90_low), 6),
        "ci90_t_high": round(float(ci90_high), 6),
        "tost_ttest_p": float(f"{p_tost_t:.8g}"),
        "tost_wilcoxon_p": float(f"{p_tost_wilcoxon:.8g}"),
        "equivalent_at_alpha_0_05_ttest": bool(p_tost_t < alpha),
        "equivalent_at_alpha_0_05_wilcoxon": bool(p_tost_wilcoxon < alpha),
        "min_detectable_eq_bound_80pct_power": round(float(min_powered_bound_80pct), 6),
    }


def compute_condition_ci95(vals: list[float] | np.ndarray, seed: int, n_boot: int = 10_000) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    b_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(b_means, [2.5, 97.5])
    return {
        "mean": round(float(np.mean(arr)), 6),
        "std": round(float(np.std(arr, ddof=1)), 6),
        "ci95_low": round(float(lo), 6),
        "ci95_high": round(float(hi), 6),
    }


def _phase1_holdout_worker(seed: int) -> tuple[int, dict[str, dict[str, float]]]:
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


def run_phase1_revised_holdout(seeds: list[int], workers: int, info: dict[str, Any]) -> Path:
    print(f"\n[Phase I Revised Holdout] Running k={len(seeds)} disjoint worlds ({seeds[0]}..{seeds[-1]}, workers={workers})...", flush=True)
    t0 = time.perf_counter()
    conditions = [
        "untrained_innate",
        "active_closed_loop",
        "passive_yoked_gondola",
        "passive_no_motor",
        "passive_alien_sensor",
    ]
    by_seed: dict[int, dict[str, dict[str, float]]] = {}
    if workers > 1:
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_phase1_holdout_worker, s) for s in seeds]
            for idx, fut in enumerate(cf.as_completed(futures), start=1):
                s, res = fut.result()
                by_seed[s] = res
                if idx % 5 == 0 or idx == len(seeds):
                    print(
                        f"  Phase I Holdout progress: {idx}/{len(seeds)} worlds ({time.perf_counter()-t0:.1f}s) | "
                        f"Seed {s}: Act={res['active_closed_loop']['net']:+.3f} (mir={res['active_closed_loop']['mir']:.2f}) vs "
                        f"Yok={res['passive_yoked_gondola']['net']:+.3f} (mir={res['passive_yoked_gondola']['mir']:.2f})",
                        flush=True,
                    )
    else:
        for idx, s in enumerate(seeds, start=1):
            _, res = _phase1_holdout_worker(s)
            by_seed[s] = res
            if idx % 5 == 0 or idx == len(seeds):
                print(f"  Phase I Holdout progress: {idx}/{len(seeds)} worlds ({time.perf_counter()-t0:.1f}s)", flush=True)

    agg: dict[str, dict[str, list[float]]] = {
        c: {"mse": [], "val": [], "mir": [], "prec": [], "net": []} for c in conditions
    }
    for s in seeds:
        for c in conditions:
            for k in agg[c]:
                agg[c][k].append(by_seed[s][c][k])

    summary_by_cond: dict[str, dict[str, float]] = {}
    for c_idx, c in enumerate(conditions):
        d = agg[c]
        net_ci = compute_condition_ci95(d["net"], seed=95500 + c_idx * 10)
        mir_ci = compute_condition_ci95(d["mir"], seed=95505 + c_idx * 10)
        summary_by_cond[c] = {
            "cf_mse_mean": round(float(np.mean(d["mse"])), 6),
            "cf_mse_std": round(float(np.std(d["mse"], ddof=1)), 6),
            "valence_corr_mean": round(float(np.mean(d["val"])), 4),
            "valence_corr_std": round(float(np.std(d["val"], ddof=1)), 4),
            "mirror_self_acc_mean": round(float(np.mean(d["mir"])), 4),
            "mirror_self_acc_std": round(float(np.std(d["mir"], ddof=1)), 4),
            "mirror_self_acc_ci95_low": round(mir_ci["ci95_low"], 4),
            "mirror_self_acc_ci95_high": round(mir_ci["ci95_high"], 4),
            "foraging_precision_mean": round(float(np.mean(d["prec"])), 4),
            "foraging_precision_std": round(float(np.std(d["prec"], ddof=1)), 4),
            "foraging_net_intake_mean": round(float(np.mean(d["net"])), 4),
            "foraging_net_intake_std": round(float(np.std(d["net"], ddof=1)), 4),
            "foraging_net_intake_ci95_low": round(net_ci["ci95_low"], 4),
            "foraging_net_intake_ci95_high": round(net_ci["ci95_high"], 4),
        }

    # Primary Phase-I Holm family (9 active-vs-control comparisons matching the 9-comparison confirmatory family)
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
        contrasts[label] = paired_contrast_stats(va, vb, bootstrap_seed=95100 + idx)
    apply_holm_bonferroni(contrasts)

    # Diagnostic contrasts documenting that active-limb yoked control is strictly non-degenerate vs untrained/no-motor
    diagnostics = {
        "yoked_vs_untrained_mse": paired_contrast_stats(
            agg["passive_yoked_gondola"]["mse"], agg["untrained_innate"]["mse"], bootstrap_seed=95201
        ),
        "yoked_vs_untrained_net": paired_contrast_stats(
            agg["passive_yoked_gondola"]["net"], agg["untrained_innate"]["net"], bootstrap_seed=95202
        ),
        "nomotor_vs_untrained_mse": paired_contrast_stats(
            agg["passive_no_motor"]["mse"], agg["untrained_innate"]["mse"], bootstrap_seed=95203
        ),
        "active_vs_untrained_net": paired_contrast_stats(
            agg["active_closed_loop"]["net"], agg["untrained_innate"]["net"], bootstrap_seed=95204
        ),
    }

    elapsed = round(time.perf_counter() - t0, 2)
    payload = {
        "phase": "Phase I — Revised Disjoint Holdout (k=30, Seeds 95,001..95,030): Active-Limb Held & Hein Yoked Control",
        "seed_partition": "PHASE1_REVISED_HOLDOUT_SEEDS",
        "seeds": seeds,
        "batch_size_per_world": 32,
        "total_organisms_per_condition": len(seeds) * 32,
        "dev_macro_steps": 260,
        "holm_family_size": len(comparisons),
        "device": {"name": info["name"], "backend": info["backend"], "cuda_version": info["cuda_version"]},
        "elapsed_seconds": elapsed,
        "summary": summary_by_cond,
        "contrasts": contrasts,
        "diagnostic_contrasts": diagnostics,
        "per_seed_series": agg,
    }
    out_path = RESULTS_DIR / "phase1_revised_holdout_k30.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Phase I Revised Holdout] Saved -> {out_path} ({elapsed}s)", flush=True)
    return out_path


def build_statistical_supplements() -> Path:
    print("\n[Statistical Supplements] Computing TOST equivalence, Baldwin contrasts, Phase-III/IV tests...", flush=True)
    p1_rev = json.loads((RESULTS_DIR / "phase1_revised_holdout_k30.json").read_text(encoding="utf-8"))
    p2 = json.loads((RESULTS_DIR / "phase2_confirmatory_k30.json").read_text(encoding="utf-8"))
    p3 = json.loads((RESULTS_DIR / "phase3_confirmatory_k30.json").read_text(encoding="utf-8"))
    p4 = json.loads((RESULTS_DIR / "phase4_confirmatory_k30.json").read_text(encoding="utf-8"))

    # 1. Re-extract deterministic per-world pathogen drain on CONFIRMATORY_WORLD_SEEDS (90_001..90_030)
    t_rq = time.perf_counter()
    rq_repro = run_red_queen_pathogen_single_factor_ablation(
        world_seeds=list(CONFIRMATORY_WORLD_SEEDS),
        batch_per_world=24,
        num_generations=9,
        life_macro_steps=90,
    )
    print(f"  Re-extracted per-world Red-Queen pathogen drain in {time.perf_counter()-t_rq:.1f}s", flush=True)

    # Verify exact bit-for-bit match against stored phase4_confirmatory_k30.json
    rq_stored = p4["red_queen_pathogen_single_factor_ablation"]
    for env_k in ("A5_no_pathogen", "with_red_queen_pathogen"):
        for arm_k in ("A2_asexual", "A3_aligned"):
            rep_a = rq_repro[env_k]["arms"][arm_k]
            sto_a = rq_stored[env_k]["arms"][arm_k]
            assert rep_a["final_mean_pathogen_drain"] == sto_a["final_mean_pathogen_drain"], (
                f"Drain mismatch on {env_k}/{arm_k}: {rep_a['final_mean_pathogen_drain']} vs {sto_a['final_mean_pathogen_drain']}"
            )
            assert rep_a["per_world_final_energy"] == sto_a["per_world_final_energy"], (
                f"Energy vector mismatch on {env_k}/{arm_k}"
            )
            assert rep_a["per_world_diversity"] == sto_a["per_world_diversity"], (
                f"Diversity vector mismatch on {env_k}/{arm_k}"
            )

    drain_a2 = rq_repro["with_red_queen_pathogen"]["arms"]["A2_asexual"]["per_world_pathogen_drain"]
    drain_a3 = rq_repro["with_red_queen_pathogen"]["arms"]["A3_aligned"]["per_world_pathogen_drain"]

    # 2. Phase II extended 9-test Holm family (adding direct birth t=0 comparison vs evo_no_plasticity)
    s2 = p2["per_seed_series"]
    p2_arm_ci95 = {
        arm: {
            "gf_mature_net": compute_condition_ci95(s2[arm]["gf_mature_net"], seed=92500 + idx),
            "gf_birth_net": compute_condition_ci95(s2[arm]["gf_birth_net"], seed=92550 + idx),
        }
        for idx, arm in enumerate(s2.keys())
    }
    p2_extended_specs = [
        ("innate_evolution_A3_birth_gf_vs_g0", s2["A3_aligned"]["gf_birth_net"], s2["A3_aligned"]["g0_birth_net"]),
        ("cumulative_lineage_A3_mature_gf_vs_g0", s2["A3_aligned"]["gf_mature_net"], s2["A3_aligned"]["g0_mature_net"]),
        ("lifetime_plasticity_gain_A3_mature_vs_birth", s2["A3_aligned"]["gf_mature_net"], s2["A3_aligned"]["gf_birth_net"]),
        ("baldwin_acceleration_mature_A3_vs_evo_no_plasticity", s2["A3_aligned"]["gf_mature_net"], s2["evo_no_plasticity"]["gf_mature_net"]),
        ("baldwin_acceleration_birth_A3_vs_evo_no_plasticity", s2["A3_aligned"]["gf_birth_net"], s2["evo_no_plasticity"]["gf_birth_net"]),
        ("rebasin_A3_aligned_vs_A4_naive_mature", s2["A3_aligned"]["gf_mature_net"], s2["A4_naive"]["gf_mature_net"]),
        ("rebasin_A3_aligned_vs_A4_naive_birth", s2["A3_aligned"]["gf_birth_net"], s2["A4_naive"]["gf_birth_net"]),
        ("rebasin_A3_aligned_vs_A3_modular_mature", s2["A3_aligned"]["gf_mature_net"], s2["A3_modular"]["gf_mature_net"]),
        ("rebasin_A3_aligned_vs_A2_asexual_mature", s2["A3_aligned"]["gf_mature_net"], s2["A2_asexual"]["gf_mature_net"]),
    ]
    p2_ext_contrasts: dict[str, dict[str, Any]] = {}
    for idx, (lbl, va, vb) in enumerate(p2_extended_specs):
        p2_ext_contrasts[lbl] = paired_contrast_stats(va, vb, bootstrap_seed=92100 + idx)
    apply_holm_bonferroni(p2_ext_contrasts)

    p2_tost = {
        "A3_aligned_vs_A2_asexual_mature_bound_0_15": paired_tost_equivalence(
            s2["A3_aligned"]["gf_mature_net"], s2["A2_asexual"]["gf_mature_net"], eq_bound=0.15
        ),
        "A3_aligned_vs_A2_asexual_mature_bound_0_22": paired_tost_equivalence(
            s2["A3_aligned"]["gf_mature_net"], s2["A2_asexual"]["gf_mature_net"], eq_bound=0.22
        ),
        "A3_aligned_vs_A2_asexual_birth_bound_0_15": paired_tost_equivalence(
            s2["A3_aligned"]["gf_birth_net"], s2["A2_asexual"]["gf_birth_net"], eq_bound=0.15
        ),
    }

    # 3. Phase III condition 95% CIs, unbounded power, and toxin/precision contrasts vs solo & credulous
    p3_supplements: dict[str, Any] = {}
    for r_idx, reg_key in enumerate(("high_deception_5h_5d_2b", "complementary_coop_7h_1d_2b")):
        fm = p3["regimes"][reg_key]["full_arm_metrics"]
        arm_cis = {
            arm_k: {
                "net_intake": compute_condition_ci95(fm[arm_k]["per_world_net_intake"], seed=93500 + r_idx * 20 + a_i),
                "toxin_hits": compute_condition_ci95(fm[arm_k]["per_world_toxin_hits"], seed=93510 + r_idx * 20 + a_i),
                "food_precision": compute_condition_ci95(fm[arm_k]["per_world_food_precision"], seed=93515 + r_idx * 20 + a_i),
            }
            for a_i, arm_k in enumerate(fm.keys())
        }
        # Recompute exact 6-test confirmatory Holm family with unbounded required_k_80pct
        main6_specs = [
            ("three_crit_vs_consequence_only_net", fm["tripartite_adc"]["per_world_net_intake"], fm["consequence_only"]["per_world_net_intake"]),
            ("three_crit_vs_credulous_net", fm["tripartite_adc"]["per_world_net_intake"], fm["credulous"]["per_world_net_intake"]),
            ("three_crit_vs_no_social_net", fm["tripartite_adc"]["per_world_net_intake"], fm["no_social"]["per_world_net_intake"]),
            ("credulous_vs_no_social_net", fm["credulous"]["per_world_net_intake"], fm["no_social"]["per_world_net_intake"]),
            ("three_crit_vs_consequence_only_trust_gap", fm["tripartite_adc"]["per_world_trust_gap"], fm["consequence_only"]["per_world_trust_gap"]),
            ("consequence_minus_three_crit_toxin_hits", fm["consequence_only"]["per_world_toxin_hits"], fm["tripartite_adc"]["per_world_toxin_hits"]),
        ]
        main6_contrasts: dict[str, dict[str, Any]] = {}
        for c_i, (cname, va, vb) in enumerate(main6_specs):
            main6_contrasts[cname] = paired_contrast_stats(va, vb, bootstrap_seed=93000 + r_idx * 100 + c_i)
        apply_holm_bonferroni(main6_contrasts)

        extra_tradeoffs = {
            "three_crit_vs_no_social_toxin_hits": paired_contrast_stats(
                fm["tripartite_adc"]["per_world_toxin_hits"], fm["no_social"]["per_world_toxin_hits"], bootstrap_seed=93700 + r_idx * 10
            ),
            "three_crit_vs_no_social_precision": paired_contrast_stats(
                fm["tripartite_adc"]["per_world_food_precision"], fm["no_social"]["per_world_food_precision"], bootstrap_seed=93701 + r_idx * 10
            ),
            "credulous_vs_consequence_only_net": paired_contrast_stats(
                fm["credulous"]["per_world_net_intake"], fm["consequence_only"]["per_world_net_intake"], bootstrap_seed=93702 + r_idx * 10
            ),
        }
        p3_supplements[reg_key] = {
            "holm_family_size": 6,
            "arm_ci95": arm_cis,
            "confirmatory_6test_holm_unbounded_power": main6_contrasts,
            "secondary_tradeoff_contrasts": extra_tradeoffs,
        }

    # 4. Phase IV explicit Holm families (4.1 Regime Shock = 3 tests; 4.2 Red-Queen Pathogen = 6 tests; 4.3 2x2 = 6 tests)
    sh = p4["regime_shock_single_factor_ablation"]
    pw_no = sh["A6_no_shock"]["per_world"]
    pw_sh = sh["with_regime_shock"]["per_world"]
    diff_no = np.asarray(pw_no["plastic_level1_enabled"]) - np.asarray(pw_no["innate_only_no_plasticity"])
    diff_sh = np.asarray(pw_sh["plastic_level1_enabled"]) - np.asarray(pw_sh["innate_only_no_plasticity"])
    p4_shock_family = {
        "no_shock_plastic_vs_innate": paired_contrast_stats(pw_no["plastic_level1_enabled"], pw_no["innate_only_no_plasticity"], bootstrap_seed=94100),
        "with_shock_plastic_vs_innate": paired_contrast_stats(pw_sh["plastic_level1_enabled"], pw_sh["innate_only_no_plasticity"], bootstrap_seed=94101),
        "did_shock_minus_noshock_plastic_gain": paired_contrast_stats(diff_sh, diff_no, bootstrap_seed=94150),
    }
    apply_holm_bonferroni(p4_shock_family)

    a2_np = rq_stored["A5_no_pathogen"]["arms"]["A2_asexual"]
    a3_np = rq_stored["A5_no_pathogen"]["arms"]["A3_aligned"]
    a2_wp = rq_stored["with_red_queen_pathogen"]["arms"]["A2_asexual"]
    a3_wp = rq_stored["with_red_queen_pathogen"]["arms"]["A3_aligned"]
    sex_gap_np = np.asarray(a3_np["per_world_final_energy"]) - np.asarray(a2_np["per_world_final_energy"])
    sex_gap_wp = np.asarray(a3_wp["per_world_final_energy"]) - np.asarray(a2_wp["per_world_final_energy"])

    p4_rq_family = {
        "pathogen_drain_asex_minus_sex": paired_contrast_stats(drain_a2, drain_a3, bootstrap_seed=94250),
        "diversity_no_pathogen_sex_vs_asex": paired_contrast_stats(a3_np["per_world_diversity"], a2_np["per_world_diversity"], bootstrap_seed=94205),
        "diversity_with_pathogen_sex_vs_asex": paired_contrast_stats(a3_wp["per_world_diversity"], a2_wp["per_world_diversity"], bootstrap_seed=94215),
        "energy_no_pathogen_sex_vs_asex": paired_contrast_stats(a3_np["per_world_final_energy"], a2_np["per_world_final_energy"], bootstrap_seed=94200),
        "energy_with_pathogen_sex_vs_asex": paired_contrast_stats(a3_wp["per_world_final_energy"], a2_wp["per_world_final_energy"], bootstrap_seed=94210),
        "did_pathogen_x_reproduction_energy": paired_contrast_stats(sex_gap_wp, sex_gap_np, bootstrap_seed=94299),
    }
    apply_holm_bonferroni(p4_rq_family)

    p4_rq_diagnostics = {
        "A3_aligned_with_vs_without_pathogen_energy": paired_contrast_stats(
            a3_wp["per_world_final_energy"], a3_np["per_world_final_energy"], bootstrap_seed=94260
        ),
        "A2_asexual_with_vs_without_pathogen_energy": paired_contrast_stats(
            a2_wp["per_world_final_energy"], a2_np["per_world_final_energy"], bootstrap_seed=94261
        ),
        "tost_sex_vs_asex_with_pathogen_bound_0_15": paired_tost_equivalence(
            a3_wp["per_world_final_energy"], a2_wp["per_world_final_energy"], eq_bound=0.15
        ),
        "tost_sex_vs_asex_no_pathogen_bound_0_15": paired_tost_equivalence(
            a3_np["per_world_final_energy"], a2_np["per_world_final_energy"], eq_bound=0.15
        ),
    }

    ns_cells = p4["neuro_symbolic_2x2_factorial"]["cells"]
    p4_2x2_cell_ci95 = {
        ck: {
            "total_intake": compute_condition_ci95(ns_cells[ck]["per_world_total_intake"], seed=94500 + idx),
            "post_shock_intake": compute_condition_ci95(ns_cells[ck]["per_world_post_shock_intake"], seed=94550 + idx),
        }
        for idx, ck in enumerate(ns_cells.keys())
    }

    supplements = {
        "description": "Supplementary statistical analyses for Project Sensorium (V3) post-review revision",
        "phase1_revised_summary_digest": {
            "seeds": [p1_rev["seeds"][0], p1_rev["seeds"][-1]],
            "holm_family_size": p1_rev["holm_family_size"],
            "active_net": p1_rev["summary"]["active_closed_loop"]["foraging_net_intake_mean"],
            "yoked_net": p1_rev["summary"]["passive_yoked_gondola"]["foraging_net_intake_mean"],
            "nomotor_net": p1_rev["summary"]["passive_no_motor"]["foraging_net_intake_mean"],
            "active_mirror": p1_rev["summary"]["active_closed_loop"]["mirror_self_acc_mean"],
            "yoked_mirror": p1_rev["summary"]["passive_yoked_gondola"]["mirror_self_acc_mean"],
        },
        "phase2": {
            "holm_family_size_original": 8,
            "holm_family_size_extended": 9,
            "arm_ci95": p2_arm_ci95,
            "extended_9test_holm_contrasts": p2_ext_contrasts,
            "tost_equivalence": p2_tost,
        },
        "phase3": p3_supplements,
        "phase4": {
            "regime_shock_3test_holm_family": p4_shock_family,
            "red_queen_pathogen": {
                "holm_family_size": 6,
                "per_world_pathogen_drain_A2_asexual": drain_a2,
                "per_world_pathogen_drain_A3_aligned": drain_a3,
                "drain_A2_ci95": compute_condition_ci95(drain_a2, seed=94270),
                "drain_A3_ci95": compute_condition_ci95(drain_a3, seed=94271),
                "confirmatory_6test_holm_family": p4_rq_family,
                "diagnostics_and_tost": p4_rq_diagnostics,
            },
            "neuro_symbolic_2x2": {
                "holm_family_size": 6,
                "cell_ci95": p4_2x2_cell_ci95,
            },
        },
    }

    supp_path = RESULTS_DIR / "v3_revision_statistical_supplements.json"
    supp_path.write_text(json.dumps(supplements, indent=2), encoding="utf-8")
    print(f"[Statistical Supplements] Saved -> {supp_path}", flush=True)
    return supp_path


def write_revision_manifest() -> Path:
    orig_manifest = json.loads((RESULTS_DIR / "confirmatory_v3_manifest.json").read_text(encoding="utf-8"))
    curr_hashes = collect_codebase_hashes()
    orig_hashes = orig_manifest["frozen_sensorium_sha256"]

    unchanged_modules = [k for k, v in curr_hashes.items() if orig_hashes.get(k) == v]
    modified_modules = [k for k, v in curr_hashes.items() if orig_hashes.get(k) != v]

    dataset_files = {
        "phase1_initial_u0": RESULTS_DIR / "phase1_confirmatory_k30.json",
        "phase1_revised_active_limb_holdout": RESULTS_DIR / "phase1_revised_holdout_k30.json",
        "phase2_confirmatory": RESULTS_DIR / "phase2_confirmatory_k30.json",
        "phase3_confirmatory": RESULTS_DIR / "phase3_confirmatory_k30.json",
        "phase4_confirmatory": RESULTS_DIR / "phase4_confirmatory_k30.json",
        "statistical_supplements": RESULTS_DIR / "v3_revision_statistical_supplements.json",
    }

    rev_manifest = {
        "project": "Project Sensorium (V3) — Post-Review Revision Manifest",
        "organization": "Luminea Research — Independent AI Research, Munich, Germany",
        "initial_frozen_commit": orig_manifest["frozen_git_commit"],
        "confirmatory_seeds_phases_2_to_4": list(CONFIRMATORY_WORLD_SEEDS),
        "revised_phase1_holdout_seeds": list(PHASE1_REVISED_HOLDOUT_SEEDS),
        "num_sensorium_py_modules": len(curr_hashes),
        "unchanged_modules_since_9e360c5_count": len(unchanged_modules),
        "modified_modules_for_phase1_control_and_drain_logging": modified_modules,
        "current_sensorium_sha256": curr_hashes,
        "dataset_artifacts_sha256": {
            k: {"path": p.relative_to(V3_ROOT).as_posix(), "sha256": sha256_file(p)}
            for k, p in dataset_files.items()
        },
    }
    out_path = RESULTS_DIR / "revision_v3_manifest.json"
    out_path.write_text(json.dumps(rev_manifest, indent=2), encoding="utf-8")
    print(
        f"[Revision Manifest] Saved -> {out_path} ({len(curr_hashes)} .py modules: "
        f"{len(unchanged_modules)} unchanged from 9e360c5, {len(modified_modules)} updated; "
        f"{len(dataset_files)} JSON datasets hashed).",
        flush=True,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-phase1", action="store_true")
    args = parser.parse_args()

    info = detect_compute_device(prefer_cuda=True)
    seeds_p1 = list(PHASE1_REVISED_HOLDOUT_SEEDS)
    assert len(seeds_p1) == 30 and seeds_p1[0] == 95_001 and seeds_p1[-1] == 95_030

    if not args.skip_phase1:
        run_phase1_revised_holdout(seeds_p1, workers=args.workers, info=info)
    build_statistical_supplements()
    write_revision_manifest()


if __name__ == "__main__":
    main()
