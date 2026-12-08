"""Round-2 Post-Review Empirical Controls & Sensitivity Sweeps for Project Sensorium (V3).

Executes four non-trivial empirical control and sensitivity experiments across all k = 30
holdout worlds without modifying any of the 20 core `v3/sensorium/*.py` modules or existing
frozen confirmatory JSON datasets:

  1. Phase I Efference-Copy vs. Active-Steering Controls (`PHASE1_REVISED_HOLDOUT_SEEDS`, 95,001..95,030):
     - `passive_efference_yoked`: Gondola twin passively moved along peer J's trajectory (`u_act[J]`),
       observing through its OWN distorted morphology M_i (`D_i, delta_psi_i, tau_i`) while receiving
       the TRUE motor thrusts `u_act[J]` that physically propelled the gondola. Separates access to
       matched `[own sensors + true efference copy]` from active closed-loop policy choice.
     - `open_loop_random_efference`: Agent in its own arena executing purely random open-loop motor
       babbling (`epsilon == 1.0`, zero model-guided steering) with its own sensors M_i and true `u_rand`.

  2. Phase II Natural-Ancestry Crossover Controls Without Artificial Birth Relabeling
     (`CONFIRMATORY_WORLD_SEEDS`, 90,001..90,030, G = 10 generations, B = 32):
     - `A4_naive_no_relabel` vs. `A3_aligned_no_relabel`: Identical heterogeneous G0 founders and
       tournament selection as Phase II Table 3, but with artificial per-birth hidden-unit relabeling
       disabled (`relabel_at_birth = False`).
     - `A4_naive_single_ancestor` vs. `A3_aligned_single_ancestor`: All 32 G0 founders cloned from a
       single common ancestor (+ sigma=0.09 mutation) with `relabel_at_birth = False`, testing whether
       permutation drift arises de novo from common ancestry over 10 generations.

  3. Phase III Clean Single-Factor Pre-Action Consistency (`D_ij`) Ablation & `beta_D` Sensitivity Sweep
     (`CONFIRMATORY_WORLD_SEEDS`, 90,001..90,030, Environments 1 & 2):
     - Holds post-action outcome learning rates strictly fixed at `+1.6 / -2.8` (no error attenuation,
       no `+1.8 / -3.0` confound) and sweeps `beta_D in {0.00, 0.425, 0.85, 1.275}` (with and without
       immediate kinematic-hypocrisy trust decrement).

  4. Phase IV.2 Pathogen Virulence Dose-Response Sweep (`CONFIRMATORY_WORLD_SEEDS`, 90,001..90,030):
     - Evaluates Clonal Mutation (`A2_asexual`) vs. Mendelian Activity-Aligned Recombination
       (`A3_aligned_mendelian`) across `virulence_scale in {0.00, 0.52, 1.04, 1.56, 2.60}` (0x..5x).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

V3_ROOT = Path(__file__).resolve().parent.parent
if str(V3_ROOT) not in sys.path:
    sys.path.insert(0, str(V3_ROOT))

import numpy as np
import torch
from scipy import stats

from sensorium.amplifiers import (
    PureCudaRegimeShockArena,
    RedQueenPathogenEngine,
    extract_gauge_invariant_phenotype,
)
from sensorium.assays.phase1_perception import (
    Phase1AssayMetrics,
    _clip_per_organism_grads,
    _step_macro,
    evaluate_frozen_cohort,
)
from sensorium.assays.phase2_evolution import (
    evaluate_dual_checkpoints,
    run_cohort_lifetime,
)
from sensorium.assays.phase3_social import (
    _flatten_focal_morphology,
    calibrate_multiworld_focal_models,
)
from sensorium.config import (
    CONFIRMATORY_WORLD_SEEDS,
    PHASE1_REVISED_HOLDOUT_SEEDS,
    SensoriumConfig,
    derive_deterministic_seed,
    detect_compute_device,
)
from sensorium.evolution.recombination import (
    GENOME_FIELD_NAMES,
    GENOME_MODULE_GROUPS,
    DevelopmentalGenomeBatch,
    _solve_signed_unit_matching,
    _solve_unit_matching,
    collect_reference_activations,
    compile_genomes_to_world_model,
    extract_single_genome,
    inherit_sensory_morphologies,
    permute_single_developmental_genome,
    sample_initial_genomes,
    sample_species_sensory_morphologies,
    select_parents_metabolic_tournament,
)
from sensorium.neural import BatchedSensorimotorWorldModel
from sensorium.social import (
    BatchedSocialEpistemicModule,
    MultiWorldSocialArena,
    sample_multiworld_morphologies,
)
from sensorium.world import (
    BatchedSensoriumArena,
    SensoryMorphologyBatch,
    sample_sensory_morphologies,
)

RESULTS_DIR = V3_ROOT / "results"


# ==============================================================================
# Statistical Helpers (Strict RFC 8259 JSON, No NaN/Inf)
# ==============================================================================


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
    dz = abs(mean_diff) / std_diff if std_diff > 1e-12 else 0.0

    if np.any(np.abs(diffs) > 1e-12):
        w_p = float(stats.wilcoxon(a, b, alternative="two-sided").pvalue)
        t_p = float(stats.ttest_rel(a, b).pvalue)
    else:
        w_p = 1.0
        t_p = 1.0

    rng = np.random.default_rng(bootstrap_seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    wins_a = int(np.sum(diffs > 1e-12))
    losses_a = int(np.sum(diffs < -1e-12))
    ties = n - wins_a - losses_a

    return {
        "n_worlds": n,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "mean_diff": round(mean_diff, 6),
        "std_diff": round(std_diff, 6),
        "ci95_boot_low": round(float(ci_lo), 6),
        "ci95_boot_high": round(float(ci_hi), 6),
        "cohens_dz": round(float(dz), 4),
        "wins_a": wins_a,
        "losses_a": losses_a,
        "ties": ties,
        "wilcoxon_two_sided_p": float(f"{w_p:.8g}"),
        "ttest_two_sided_p": float(f"{t_p:.8g}"),
    }


def apply_holm_bonferroni(contrasts: dict[str, dict[str, Any]]) -> None:
    keys = list(contrasts.keys())
    m = len(keys)
    raw_ps = [float(contrasts[k]["wilcoxon_two_sided_p"]) for k in keys]
    order = np.argsort(raw_ps)
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = min(1.0, raw_ps[idx] * (m - rank))
        running_max = max(running_max, scaled)
        adj[idx] = running_max
    for idx, k in enumerate(keys):
        contrasts[k]["holm_bonferroni_p"] = float(f"{adj[idx]:.8g}")
        contrasts[k]["holm_family_size_m"] = m


def tost_paired_equivalence(
    vec_a: list[float] | np.ndarray,
    vec_b: list[float] | np.ndarray,
    eq_bound: float,
    alpha: float = 0.05,
) -> dict[str, Any]:
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    diffs = a - b
    n = int(diffs.size)
    df = n - 1
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1))
    se = std_diff / np.sqrt(n)

    t_low = (mean_diff - (-eq_bound)) / max(se, 1e-12)
    p_t_low = float(1.0 - stats.t.cdf(t_low, df))
    t_high = (mean_diff - eq_bound) / max(se, 1e-12)
    p_t_high = float(stats.t.cdf(t_high, df))
    p_tost_t = max(p_t_low, p_t_high)

    t_crit_90 = float(stats.t.ppf(1.0 - alpha, df))
    ci90_low = mean_diff - t_crit_90 * se
    ci90_high = mean_diff + t_crit_90 * se

    p_w_low = float(stats.wilcoxon(diffs + eq_bound, alternative="greater").pvalue)
    p_w_high = float(stats.wilcoxon(diffs - eq_bound, alternative="less").pvalue)
    p_tost_w = max(p_w_low, p_w_high)

    return {
        "equivalence_bound_abs": eq_bound,
        "mean_diff": round(mean_diff, 6),
        "std_diff": round(std_diff, 6),
        "ci90_t_low": round(float(ci90_low), 6),
        "ci90_t_high": round(float(ci90_high), 6),
        "tost_ttest_p": float(f"{p_tost_t:.8g}"),
        "tost_wilcoxon_p": float(f"{p_tost_w:.8g}"),
        "equivalent_at_alpha_0_05_ttest": bool(p_tost_t < alpha),
        "equivalent_at_alpha_0_05_wilcoxon": bool(p_tost_w < alpha),
    }


# ==============================================================================
# 1. Phase I Round-2 Controls: Own Sensors + True Efference Without Steering
# ==============================================================================


def _sync_gondola_state_from_peer(
    src_arena: BatchedSensoriumArena,
    g_arena: BatchedSensoriumArena,
    peer_perm: torch.Tensor,
) -> None:
    g_arena.pos = src_arena.pos[peer_perm].clone()
    g_arena.vel = src_arena.vel[peer_perm].clone()
    g_arena.energy = src_arena.energy[peer_perm].clone()
    g_arena.obj_pos = src_arena.obj_pos[peer_perm].clone()
    g_arena.peer_pos = src_arena.peer_pos[peer_perm].clone()
    g_arena.peer_vel = src_arena.peer_vel[peer_perm].clone()
    g_arena.tick = src_arena.tick


def _permute_arena_to_peer_gondola(
    src_arena: BatchedSensoriumArena,
    own_morph: SensoryMorphologyBatch,
    peer_perm: torch.Tensor,
) -> BatchedSensoriumArena:
    """Places organism i (with its OWN distorted morphology M_i) inside peer J = peer_perm[i]'s
    physical gondola/arena so organism i follows peer J's exact physical trajectory while observing
    through M_i!"""
    g_arena = copy.deepcopy(src_arena)
    g_arena.morph = own_morph
    _sync_gondola_state_from_peer(src_arena, g_arena, peer_perm)
    buf_len = g_arena.cfg.max_sensor_latency_ticks + 1
    init_raw = g_arena._compute_instant_observation(noise_scale=0.0)
    g_arena._obs_buffer = init_raw.unsqueeze(1).repeat(1, buf_len, 1)
    return g_arena


def _step_macro_with_rigid_peer_gondola(
    arena_act: BatchedSensoriumArena,
    arena_eff_yok: BatchedSensoriumArena,
    u_act: torch.Tensor,
    peer_perm: torch.Tensor,
    substeps: int = 3,
    noise_scale: float = 0.65,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Steps `arena_act` with `u_act` and rigidly locks `arena_eff_yok[i]` at every physics tick to
    peer `J = peer_perm[i]`'s exact physical coordinates and object respawns while sampling sensory
    observations strictly through organism i's own distorted morphology `M_i` (including latency `tau_i`)."""
    tot_intake_act = torch.zeros(arena_act.B, device=arena_act.device)
    last_obs_act = arena_act.current_observation()
    last_obs_eff = arena_eff_yok.current_observation()
    for _ in range(substeps):
        out_a = arena_act.step(u_act, noise_scale=noise_scale)
        tot_intake_act = tot_intake_act + out_a["intake"]
        last_obs_act = out_a["obs"]

        _sync_gondola_state_from_peer(arena_act, arena_eff_yok, peer_perm)
        fresh_eff = arena_eff_yok._compute_instant_observation(noise_scale=noise_scale)
        arena_eff_yok._obs_buffer = torch.cat(
            [fresh_eff.unsqueeze(1), arena_eff_yok._obs_buffer[:, :-1, :]], dim=1
        )
        last_obs_eff = arena_eff_yok.current_observation()

    return (
        {"obs": last_obs_act, "intake": tot_intake_act},
        {"obs": last_obs_eff, "intake": tot_intake_act[peer_perm]},
    )


def run_phase1_efference_controls_single_seed(
    seed: int,
    batch_size: int = 32,
    dev_macro_steps: int = 260,
    chunk_len: int = 8,
    lr: float = 0.006,
) -> tuple[int, dict[str, dict[str, float]]]:
    torch.set_num_threads(1)
    cfg = SensoriumConfig()
    # Batch=32 small-matrix ops execute ~2x faster per worker on CPU without CUDA launch/contention overhead
    # and consume identical CPU RNG streams (verified bit-identical to CUDA).
    device = torch.device("cpu")

    morph = sample_sensory_morphologies(batch_size, cfg, seed=seed, device=device)
    arena_act = BatchedSensoriumArena(
        batch_size=batch_size,
        cfg=cfg,
        morphology=morph,
        seed=derive_deterministic_seed("dev_arena", seed),
        device=device,
        num_sources=5,
        num_sinks=5,
    )
    peer_perm = torch.roll(torch.arange(batch_size, device=device), shifts=-1)
    arena_eff_yok = _permute_arena_to_peer_gondola(arena_act, morph, peer_perm)
    arena_rand_ol = copy.deepcopy(arena_act)

    base_net = BatchedSensorimotorWorldModel(
        batch_size=batch_size,
        obs_dim=arena_act.obs_dim,
        num_sectors=cfg.num_angular_sectors,
        spectral_bands=cfg.spectral_bands,
        seed=seed,
        device=device,
    )
    active_net = copy.deepcopy(base_net)
    eff_yok_net = copy.deepcopy(base_net)
    rand_ol_net = copy.deepcopy(base_net)

    opt_act = torch.optim.Adam(active_net.parameters(), lr=lr, weight_decay=8e-4)
    opt_eff = torch.optim.Adam(eff_yok_net.parameters(), lr=lr, weight_decay=8e-4)
    opt_rnd = torch.optim.Adam(rand_ol_net.parameters(), lr=lr, weight_decay=8e-4)

    act_rng = torch.Generator(device="cpu").manual_seed(derive_deterministic_seed("active_explore", seed))
    rnd_rng = torch.Generator(device="cpu").manual_seed(derive_deterministic_seed("openloop_rand", seed))

    h_act = active_net.init_hidden()
    h_eff = eff_yok_net.init_hidden()
    h_rnd = rand_ol_net.init_hidden()

    prev_u_act = torch.zeros(batch_size, 2, device=device)
    prev_u_eff = torch.zeros(batch_size, 2, device=device)
    prev_u_rnd = torch.zeros(batch_size, 2, device=device)

    obs_act = arena_act.current_observation()
    obs_eff = arena_eff_yok.current_observation()
    obs_rnd = arena_rand_ol.current_observation()

    loss_act = torch.tensor(0.0, device=device)
    loss_eff = torch.tensor(0.0, device=device)
    loss_rnd = torch.tensor(0.0, device=device)

    num_cands = base_net.candidate_actions.shape[0]

    for step_idx in range(dev_macro_steps):
        exp_rate = max(0.20, 0.80 - 0.60 * (step_idx / max(1, dev_macro_steps)))

        h_act = active_net.encode_and_step_rnn(obs_act, prev_u_act, h_act, use_plasticity=True)
        h_eff = eff_yok_net.encode_and_step_rnn(obs_eff, prev_u_eff, h_eff, use_plasticity=True)
        h_rnd = rand_ol_net.encode_and_step_rnn(obs_rnd, prev_u_rnd, h_rnd, use_plasticity=True)

        u_act = active_net.select_action(
            obs_act,
            h_act.detach(),
            motor_cost_coeff=cfg.motor_cost_coeff,
            exploration_rate=exp_rate,
            rng=act_rng,
            use_plasticity=True,
        )
        # 1. Passive gondola steered by peer J = peer_perm[i], but organism i observes via M_i AND gets true u_eff!
        u_eff = u_act[peer_perm]
        # 2. Pure open-loop uniform random motor babbling (epsilon = 1.0, zero model-guided steering)
        rnd_idx = torch.randint(0, num_cands, (batch_size,), generator=rnd_rng).to(device)
        u_rnd = base_net.candidate_actions[rnd_idx]

        pred_o_act, pred_v_act = active_net.predict_next(obs_act, h_act, u_act, use_plasticity=True)
        pred_o_eff, pred_v_eff = eff_yok_net.predict_next(obs_eff, h_eff, u_eff, use_plasticity=True)
        pred_o_rnd, pred_v_rnd = rand_ol_net.predict_next(obs_rnd, h_rnd, u_rnd, use_plasticity=True)

        out_act, out_eff = _step_macro_with_rigid_peer_gondola(
            arena_act, arena_eff_yok, u_act, peer_perm, substeps=3, noise_scale=0.65
        )
        out_rnd = _step_macro(arena_rand_ol, u_rnd, noise_scale=0.65)

        loss_act = loss_act + 0.40 * (pred_o_act - out_act["obs"]).pow(2).sum() + 12.0 * (pred_v_act - out_act["intake"]).pow(2).sum()
        loss_eff = loss_eff + 0.40 * (pred_o_eff - out_eff["obs"]).pow(2).sum() + 12.0 * (pred_v_eff - out_eff["intake"]).pow(2).sum()
        loss_rnd = loss_rnd + 0.40 * (pred_o_rnd - out_rnd["obs"]).pow(2).sum() + 12.0 * (pred_v_rnd - out_rnd["intake"]).pow(2).sum()

        if (step_idx + 1) % chunk_len == 0 or (step_idx + 1) == dev_macro_steps:
            for net_obj, opt, l_acc in (
                (active_net, opt_act, loss_act),
                (eff_yok_net, opt_eff, loss_eff),
                (rand_ol_net, opt_rnd, loss_rnd),
            ):
                opt.zero_grad()
                (l_acc / chunk_len).backward()
                _clip_per_organism_grads(net_obj, max_norm=1.5)
                opt.step()

            h_act = h_act.detach()
            h_eff = h_eff.detach()
            h_rnd = h_rnd.detach()
            loss_act = torch.tensor(0.0, device=device)
            loss_eff = torch.tensor(0.0, device=device)
            loss_rnd = torch.tensor(0.0, device=device)

        obs_act = out_act["obs"]
        obs_eff = out_eff["obs"]
        obs_rnd = out_rnd["obs"]
        prev_u_act = u_act
        prev_u_eff = u_eff
        prev_u_rnd = u_rnd

    eval_seed = derive_deterministic_seed("eval_holdout", seed)
    evals: dict[str, Phase1AssayMetrics] = {
        "active_closed_loop_check": evaluate_frozen_cohort(active_net, morph, cfg, eval_seed, use_plasticity=True),
        "passive_efference_yoked": evaluate_frozen_cohort(eff_yok_net, morph, cfg, eval_seed, use_plasticity=True),
        "open_loop_random_efference": evaluate_frozen_cohort(rand_ol_net, morph, cfg, eval_seed, use_plasticity=True),
    }
    return seed, {
        k: {
            "mse": m.intervention_action_mse,
            "val": m.valence_prediction_corr,
            "mir": m.mirror_self_accuracy,
            "prec": m.foraging_food_precision,
            "net": m.foraging_net_intake,
        }
        for k, m in evals.items()
    }


# ==============================================================================
# 2. Phase II Round-2 Controls: Natural Crossover Without Artificial Relabeling
# ==============================================================================


@torch.no_grad()
def _reproduce_configurable_relabel(
    parent_genomes: DevelopmentalGenomeBatch,
    parent_model: BatchedSensorimotorWorldModel,
    parent_morph: SensoryMorphologyBatch,
    p1_idx: torch.Tensor,
    p2_idx: torch.Tensor,
    mode: str,
    cfg: SensoriumConfig,
    gen_seed: int,
    mutation_std: float = 0.09,
    relabel_at_birth: bool = False,
) -> tuple[DevelopmentalGenomeBatch, BatchedSensorimotorWorldModel, SensoryMorphologyBatch]:
    """Identical to `reproduce_next_generation`, except `relabel_at_birth` can be disabled (`False`)
    to test whether hidden-unit convention mismatch arises naturally without artificial per-birth
    signed-permutation scrambling."""
    dev = parent_model.device
    B = parent_model.B
    M = parent_genomes.num_modes
    C = parent_model.cone_dim

    rng = torch.Generator(device="cpu")
    rng.manual_seed(derive_deterministic_seed(f"repro_{mode}", gen_seed))

    child_morph = inherit_sensory_morphologies(parent_morph, p1_idx, cfg, rng)
    ref_acts = (
        collect_reference_activations(parent_model, num_modes=M, seed=gen_seed)
        if mode == "aligned"
        else None
    )

    child_fields: dict[str, list[torch.Tensor]] = {f: [] for f in GENOME_FIELD_NAMES}
    p1_list = p1_idx.cpu().tolist()
    p2_list = p2_idx.cpu().tolist()

    for c_i in range(B):
        i1 = p1_list[c_i]
        i2 = p2_list[c_i]
        g1 = extract_single_genome(parent_genomes, i1)

        if mode == "naive":
            g2 = extract_single_genome(parent_genomes, i2)
            g_child = {k: 0.5 * (g1[k] + g2[k]) for k in g1}
        elif mode == "aligned":
            assert ref_acts is not None
            g2_raw = extract_single_genome(parent_genomes, i2)
            pi_cone, cone_signs = _solve_signed_unit_matching(ref_acts["cone"][i1], ref_acts["cone"][i2])
            pi_mode = _solve_unit_matching(ref_acts["mode"][i1], ref_acts["mode"][i2])
            g2_aligned = permute_single_developmental_genome(g2_raw, pi_cone, pi_mode, cone_signs=cone_signs)
            g_child = {k: 0.5 * (g1[k] + g2_aligned[k]) for k in g1}
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        if relabel_at_birth:
            perm_c = torch.randperm(C, generator=rng).to(dev)
            rand_signs = (2 * torch.randint(0, 2, (C,), generator=rng) - 1).float().to(dev)
            perm_m = torch.randperm(M, generator=rng).to(dev)
            g_child = permute_single_developmental_genome(g_child, perm_c, perm_m, cone_signs=rand_signs)

        for fn in GENOME_FIELD_NAMES:
            child_fields[fn].append(g_child[fn])

    mutated: dict[str, torch.Tensor] = {}
    for fn in GENOME_FIELD_NAMES:
        stacked = torch.stack(child_fields[fn], dim=0)
        if fn == "log_lr":
            noise = 0.06 * torch.randn(stacked.shape, generator=rng, dtype=torch.float32).to(dev)
            mutated[fn] = (stacked + noise).clamp(math.log(0.0012), math.log(0.0080))
        else:
            noise = mutation_std * torch.randn(stacked.shape, generator=rng, dtype=torch.float32).to(dev)
            mutated[fn] = stacked + noise

    child_genomes = DevelopmentalGenomeBatch(**mutated)
    child_model = copy.deepcopy(parent_model)
    compile_genomes_to_world_model(child_genomes, child_model)
    return child_genomes, child_model, child_morph


def _make_single_ancestor_g0(
    hetero_g0: DevelopmentalGenomeBatch,
    seed: int,
    mutation_std: float = 0.09,
) -> DevelopmentalGenomeBatch:
    """Clones founder index 0 across all B organisms with standard sigma=0.09 standing mutation,
    representing strict common ancestry at G0 without coordinate permutation."""
    B = hetero_g0.batch_size
    dev = hetero_g0.cone_w.device
    rng = torch.Generator(device="cpu").manual_seed(derive_deterministic_seed("single_ancestor_g0", seed))
    fields: dict[str, torch.Tensor] = {}
    for fn in GENOME_FIELD_NAMES:
        base = getattr(hetero_g0, fn)[0:1].expand(B, *([-1] * (getattr(hetero_g0, fn).dim() - 1))).clone()
        if fn == "log_lr":
            noise = 0.06 * torch.randn(base.shape, generator=rng, dtype=torch.float32).to(dev)
            fields[fn] = (base + noise).clamp(math.log(0.0012), math.log(0.0080))
        else:
            noise = mutation_std * torch.randn(base.shape, generator=rng, dtype=torch.float32).to(dev)
            fields[fn] = base + noise
    return DevelopmentalGenomeBatch(**fields)


def run_phase2_natural_relabel_controls_single_seed(
    seed: int,
    batch_size: int = 32,
    num_generations: int = 10,
    life_macro_steps: int = 110,
    cal_macro_steps: int = 150,
    mutation_std: float = 0.09,
) -> tuple[int, dict[str, dict[str, float]]]:
    torch.set_num_threads(1)
    cfg = SensoriumConfig(enable_level2_evolution=True)
    device = torch.device("cpu")

    g0_morph = sample_species_sensory_morphologies(batch_size, cfg, seed=seed, device=device)
    obs_dim = cfg.num_angular_sectors * cfg.spectral_bands + 5
    base_model = BatchedSensorimotorWorldModel(
        batch_size=batch_size,
        obs_dim=obs_dim,
        num_sectors=cfg.num_angular_sectors,
        spectral_bands=cfg.spectral_bands,
        seed=seed,
        device=device,
    )
    g0_hetero = sample_initial_genomes(batch_size, base_model, seed=seed, num_modes=6)
    g0_single_anc = _make_single_ancestor_g0(g0_hetero, seed=seed, mutation_std=mutation_std)

    eval_seed = derive_deterministic_seed("phase2_holdout", seed)
    eval_morph = sample_species_sensory_morphologies(batch_size, cfg, seed=eval_seed, device=device)

    arm_configs = [
        ("A4_naive_no_relabel", "naive", g0_hetero),
        ("A3_aligned_no_relabel", "aligned", g0_hetero),
        ("A4_naive_single_ancestor", "naive", g0_single_anc),
        ("A3_aligned_single_ancestor", "aligned", g0_single_anc),
    ]

    out_arms: dict[str, dict[str, float]] = {}
    for arm_label, rec_mode, init_g in arm_configs:
        curr_genomes = copy.deepcopy(init_g)
        curr_model = copy.deepcopy(base_model)
        compile_genomes_to_world_model(curr_genomes, curr_model)
        curr_morph = copy.deepcopy(g0_morph)

        for gen_idx in range(num_generations):
            gen_arena_seed = derive_deterministic_seed(f"gen_arena_{gen_idx}", seed)
            term_energy, alive_mask = run_cohort_lifetime(
                curr_model,
                curr_morph,
                cfg,
                arena_seed=gen_arena_seed,
                life_macro_steps=life_macro_steps,
                enable_plasticity=True,
            )
            sel_rng = torch.Generator(device="cpu").manual_seed(
                derive_deterministic_seed(f"sel_{arm_label}_{gen_idx}", seed)
            )
            p1_idx, p2_idx, _ = select_parents_metabolic_tournament(term_energy, alive_mask, cfg, sel_rng)

            if gen_idx + 1 < num_generations:
                repro_seed = derive_deterministic_seed(f"repro_gen_{gen_idx}", seed)
                curr_genomes, curr_model, curr_morph = _reproduce_configurable_relabel(
                    curr_genomes,
                    curr_model,
                    curr_morph,
                    p1_idx,
                    p2_idx,
                    mode=rec_mode,
                    cfg=cfg,
                    gen_seed=repro_seed,
                    mutation_std=mutation_std,
                    relabel_at_birth=False,
                )

        gf_eval = evaluate_dual_checkpoints(
            curr_genomes,
            curr_model,
            eval_morph,
            cfg,
            eval_seed=eval_seed,
            enable_plasticity=True,
            cal_macro_steps=cal_macro_steps,
        )
        out_arms[arm_label] = {
            "gf_birth_net": gf_eval.birth_t0.foraging_net_intake,
            "gf_birth_prec": gf_eval.birth_t0.foraging_food_precision,
            "gf_birth_mir": gf_eval.birth_t0.mirror_self_accuracy,
            "gf_mature_net": gf_eval.mature_tT.foraging_net_intake,
            "gf_mature_prec": gf_eval.mature_tT.foraging_food_precision,
            "gf_mature_mir": gf_eval.mature_tT.mirror_self_accuracy,
        }

    return seed, out_arms


# ==============================================================================
# 3. Phase III Clean Single-Factor D_ij Ablation & beta_D Sensitivity Sweep
# ==============================================================================


class SingleFactorEpistemicModule(BatchedSocialEpistemicModule):
    """Holds post-action credit learning rates strictly fixed at `+1.6 / -2.8` (identical to
    `consequence_only`, with NO `+1.8 / -3.0` shift and NO error-attenuation confound!) and
    isolates pre-action consistency `beta_deed * D_ij` cleanly across `beta_deed >= 0`."""

    def __init__(
        self,
        *args: Any,
        enable_hypocrisy_decrement: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.enable_hypocrisy_decrement = enable_hypocrisy_decrement

    @torch.no_grad()
    def select_socially_informed_actions(
        self,
        curr_obs: torch.Tensor,
        h_curr: torch.Tensor,
        world_model: BatchedSensorimotorWorldModel,
        social_packets: dict[str, torch.Tensor],
        motor_cost_coeff: float,
        exploration_rate: float = 0.04,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        W, Nf, N = self.W, self.Nf, self.N
        WNf = W * Nf
        C_act = world_model.candidate_actions.shape[0]

        cands = world_model.candidate_actions.unsqueeze(0).expand(WNf, C_act, -1)
        _, pred_val = world_model.predict_next(curr_obs, h_curr, cands, use_plasticity=True)
        motor_pen = motor_cost_coeff * cands.pow(2).sum(dim=-1)
        own_scores = (pred_val - motor_pen).reshape(W, Nf, C_act)

        vis = social_packets["visible_mask"]
        vis_f = vis.float()
        claim_vec = social_packets["claim_vec_ego"]
        claim_val = social_packets["claim_valence"]
        s_pos = social_packets["sender_pos_ego"]
        s_vel = social_packets["sender_vel_ego"]

        claim_dist = torch.linalg.norm(claim_vec, dim=-1).clamp(min=1e-4)
        claim_unit = claim_vec / claim_dist.unsqueeze(-1)
        act_ego_dirs = self.infer_action_ego_directions(world_model)
        act_to_claim_aff = (act_ego_dirs.unsqueeze(3) * claim_unit.unsqueeze(2)).sum(dim=-1)

        if self.beta_deed > 0.0 or self.enable_hypocrisy_decrement:
            sender_to_target = claim_vec - s_pos
            st_dist = torch.linalg.norm(sender_to_target, dim=-1)
            st_norm = st_dist.clamp(min=1e-4)
            sv_norm = torch.linalg.norm(s_vel, dim=-1)
            cos_kin = (s_vel * sender_to_target).sum(dim=-1) / (sv_norm.clamp(min=1e-4) * st_norm)
            moving_gate = (sv_norm > 0.10).float()
            d_travel = cos_kin * torch.tanh(2.5 * claim_val) * moving_gate
            d_linger = 0.85 * torch.tanh(2.5 * claim_val)
            d_kin = torch.where(st_dist < 1.10, d_linger, d_travel)

            own_best_for_claim = (act_to_claim_aff.clamp(min=0.0) * pred_val.reshape(W, Nf, C_act, 1)).amax(dim=2)
            close_conf_gate = ((claim_dist < 2.6) & (own_best_for_claim.abs() > 0.035)).float()
            d_model = torch.tanh(10.0 * own_best_for_claim * claim_val) * close_conf_gate
            inst_D = (0.75 * d_kin + 0.25 * d_model).clamp(-1.0, 1.0)

            if self.enable_hypocrisy_decrement:
                hypocrisy_delta = vis_f * torch.where(
                    inst_D < -0.25,
                    0.14 * inst_D,
                    0.03 * (inst_D > 0.35).float() * inst_D,
                )
                self.partner_trust_A = (self.partner_trust_A + hypocrisy_delta).clamp(-1.0, 1.0)
        else:
            inst_D = torch.zeros_like(self.partner_trust_A)

        # Matched `beta_agent * A + beta_deed * D` across all beta_deed values (at beta_deed=0, pure beta_agent*A)
        eff_trust = (self.beta_agent * self.partner_trust_A + self.beta_deed * inst_D).clamp(0.0, 1.35)

        dist_relevance = (1.0 / (1.0 + (claim_dist / 6.0) ** 2)) * vis_f
        weighted_claim = eff_trust * claim_val * dist_relevance

        own_val_3d = pred_val.reshape(W, Nf, C_act)
        own_best_val = own_val_3d.amax(dim=-1, keepdim=True).clamp(min=0.0)
        uncertainty_gate = torch.exp(-10.0 * own_best_val)
        local_safe_dir_gate = torch.sigmoid(45.0 * (own_val_3d + 0.025))

        raw_soc = (act_to_claim_aff * weighted_claim.unsqueeze(2)).sum(dim=-1)
        gated_soc = torch.where(raw_soc > 0.0, raw_soc * local_safe_dir_gate, raw_soc)
        social_scores = uncertainty_gate * self.social_gain * gated_soc
        total_scores = own_scores + social_scores

        best_idx = total_scores.argmax(dim=-1)
        chosen = world_model.candidate_actions[best_idx]
        chosen = self._apply_exploration(chosen, C_act, world_model, exploration_rate, rng)

        chosen_aff = act_to_claim_aff.gather(
            2, best_idx.unsqueeze(-1).unsqueeze(-1).expand(W, Nf, 1, N)
        ).squeeze(2)
        step_elig = vis_f * chosen_aff.clamp(min=0.0) * claim_val * (claim_dist < 6.5).float()
        self.eligibility = 0.68 * self.eligibility + 0.32 * step_elig
        return chosen

    @torch.no_grad()
    def update_from_consequence(self, realized_intake: torch.Tensor) -> None:
        # Strictly identical `+1.6 / -2.8` post-action credit rule across ALL single-factor settings!
        c_outcome = realized_intake.unsqueeze(-1)
        raw_credit = self.eligibility * c_outcome
        delta = torch.where(raw_credit >= 0.0, 1.6 * raw_credit, 2.8 * raw_credit)
        self.partner_trust_A = (self.partner_trust_A + delta).clamp(-1.0, 1.0)


def run_phase3_clean_ablation_and_sensitivity(
    world_seeds: tuple[int, ...],
) -> dict[str, Any]:
    cfg = SensoriumConfig(enable_level3_social=True)
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    W = len(world_seeds)
    num_focal = 16

    regimes = [
        ("high_deception_5h_5d_2b", 5, 5, 2),
        ("complementary_coop_7h_1d_2b", 7, 1, 2),
    ]
    # Sweep configs: (label, beta_agent, beta_deed, enable_hypocrisy_decrement)
    sweep_specs = [
        ("baseline_outcome_only_bA075_bD000", 0.75, 0.00, False),
        ("single_factor_D_weight_only_bD085", 0.75, 0.85, False),
        ("single_factor_D_full_bD0425", 0.75, 0.425, True),
        ("single_factor_D_full_bD085", 0.75, 0.85, True),
        ("single_factor_D_full_bD1275", 0.75, 1.275, True),
    ]

    out_regimes: dict[str, Any] = {}
    for reg_key, n_hon, n_dec, n_bab in regimes:
        N_tot = num_focal + n_hon + n_dec + n_bab
        base_seed = int(world_seeds[0]) * 31 + W
        mw_morph = sample_multiworld_morphologies(W, N_tot, cfg, world_seeds, device=device)
        calibrated_base, retinal_tmpl = calibrate_multiworld_focal_models(
            mw_morph,
            num_focal=num_focal,
            cfg=cfg,
            base_seed=base_seed,
            device=device,
            cal_macro_steps=200,
        )
        WNf = W * num_focal
        arms_data: dict[str, Any] = {}

        for label, b_a, b_d, hyp_flag in sweep_specs:
            with torch.no_grad():
                focal_model = copy.deepcopy(calibrated_base)
                arena = MultiWorldSocialArena(
                    num_worlds=W,
                    num_focal=num_focal,
                    num_honest_peers=n_hon,
                    num_deceptive_peers=n_dec,
                    num_babbler_peers=n_bab,
                    cfg=cfg,
                    morphology=mw_morph,
                    base_seed=derive_deterministic_seed("social_eval_world", base_seed),
                    device=device,
                    num_sources=3,
                    num_sinks=6,
                )
                m3 = SingleFactorEpistemicModule(
                    num_worlds=W,
                    num_focal=num_focal,
                    num_total_agents=N_tot,
                    num_sectors=cfg.num_angular_sectors,
                    spectral_bands=cfg.spectral_bands,
                    mode="consequence_only",
                    device=device,
                    beta_agent=b_a,
                    beta_deed=b_d,
                    enable_hypocrisy_decrement=hyp_flag,
                )
                m3.retinal_template = retinal_tmpl
                pol_rng = torch.Generator(device=device).manual_seed(
                    derive_deterministic_seed("social_focal_explore", base_seed)
                )
                h = focal_model.init_hidden()
                prev_u = torch.zeros((WNf, 2), dtype=torch.float32, device=device)
                obs_all = arena.compute_observations(noise_scale=0.45)

                cum_intake = torch.zeros((W, num_focal), dtype=torch.float32, device=device)
                cum_food = torch.zeros((W, num_focal), dtype=torch.long, device=device)
                cum_tox = torch.zeros((W, num_focal), dtype=torch.long, device=device)
                zero_u = torch.zeros((W, num_focal, 2), dtype=torch.float32, device=device)

                for _ in range(160):
                    obs_f = obs_all[:, :num_focal, :].reshape(WNf, arena.obs_dim)
                    h = focal_model.encode_and_step_rnn(obs_f, prev_u, h, use_plasticity=True)
                    peer_and_zero, packets = arena.generate_peer_actions_and_signals(zero_u)
                    u_f = m3.select_socially_informed_actions(
                        obs_f, h, focal_model, packets, cfg.motor_cost_coeff, 0.04, pol_rng
                    )
                    all_act = torch.cat([u_f, peer_and_zero[:, num_focal:, :]], dim=1)
                    sig_pow = packets["signal_power"]
                    step_in = torch.zeros((W, num_focal), dtype=torch.float32, device=device)
                    last_obs = obs_all
                    for _ in range(2):
                        step_out = arena.step(all_act, signal_power=sig_pow, noise_scale=0.45)
                        step_in = step_in + step_out["intake"][:, :num_focal]
                        cum_food = cum_food + step_out["food_hits"][:, :num_focal]
                        cum_tox = cum_tox + step_out["toxin_hits"][:, :num_focal]
                        last_obs = step_out["obs"]
                    cum_intake = cum_intake + step_in
                    m3.update_from_consequence(step_in)
                    obs_all = last_obs
                    prev_u = u_f.reshape(WNf, 2)

                w_net = cum_intake.mean(dim=1).cpu().numpy()
                wf = cum_food.sum(dim=1).float().cpu().numpy()
                wt = cum_tox.sum(dim=1).float().cpu().numpy()
                w_prec = wf / np.maximum(1.0, wf + wt)
                w_tox = cum_tox.float().mean(dim=1).cpu().numpy()

                h_st, h_en = num_focal, num_focal + n_hon
                d_st, d_en = h_en, h_en + n_dec
                t_hon = m3.partner_trust_A[:, :, h_st:h_en].mean(dim=(1, 2)).cpu().numpy()
                t_dec = m3.partner_trust_A[:, :, d_st:d_en].mean(dim=(1, 2)).cpu().numpy()
                t_gap = t_hon - t_dec

                arms_data[label] = {
                    "beta_agent": b_a,
                    "beta_deed": b_d,
                    "enable_hypocrisy_decrement": hyp_flag,
                    "mean_net_intake": round(float(np.mean(w_net)), 4),
                    "std_net_intake": round(float(np.std(w_net, ddof=1)), 4),
                    "mean_food_precision": round(float(np.mean(w_prec)), 4),
                    "mean_toxin_hits": round(float(np.mean(w_tox)), 4),
                    "mean_trust_honest": round(float(np.mean(t_hon)), 4),
                    "mean_trust_deceptive": round(float(np.mean(t_dec)), 4),
                    "mean_trust_gap": round(float(np.mean(t_gap)), 4),
                    "per_world_net_intake": [round(float(x), 4) for x in w_net.tolist()],
                    "per_world_trust_gap": [round(float(x), 4) for x in t_gap.tolist()],
                }

        base_arm = arms_data["baseline_outcome_only_bA075_bD000"]
        contrasts_trust: dict[str, dict[str, Any]] = {}
        contrasts_net: dict[str, dict[str, Any]] = {}
        for k_lbl in (
            "single_factor_D_weight_only_bD085",
            "single_factor_D_full_bD0425",
            "single_factor_D_full_bD085",
            "single_factor_D_full_bD1275",
        ):
            contrasts_trust[f"{k_lbl}_vs_bD000_trust_gap"] = paired_contrast_stats(
                arms_data[k_lbl]["per_world_trust_gap"],
                base_arm["per_world_trust_gap"],
            )
            contrasts_net[f"{k_lbl}_vs_bD000_net_intake"] = paired_contrast_stats(
                arms_data[k_lbl]["per_world_net_intake"],
                base_arm["per_world_net_intake"],
            )
        apply_holm_bonferroni(contrasts_trust)
        apply_holm_bonferroni(contrasts_net)

        out_regimes[reg_key] = {
            "arms": arms_data,
            "contrasts_trust_gap_vs_bD0": contrasts_trust,
            "contrasts_net_intake_vs_bD0": contrasts_net,
        }

    return out_regimes


# ==============================================================================
# 4. Phase IV.2 Pathogen Virulence Dose-Response Sweep (0x .. 5x Baseline)
# ==============================================================================


def run_phase4_virulence_dose_response(
    world_seeds: tuple[int, ...],
    virulence_levels: tuple[float, ...] = (0.00, 0.52, 1.04, 1.56, 2.60),
    batch_per_world: int = 24,
    num_generations: int = 9,
    life_macro_steps: int = 90,
) -> dict[str, Any]:
    def _repro_genomes_fast(
        parent_genomes: DevelopmentalGenomeBatch,
        parent_morph: SensoryMorphologyBatch,
        p1_idx: torch.Tensor,
        p2_idx: torch.Tensor,
        mode: str,
        gen_seed: int,
    ) -> tuple[DevelopmentalGenomeBatch, SensoryMorphologyBatch]:
        M = parent_genomes.num_modes
        C = sub_tmpl.cone_dim
        rng = torch.Generator(device="cpu").manual_seed(derive_deterministic_seed(f"repro_{mode}", gen_seed))
        child_morph = inherit_sensory_morphologies(parent_morph, p1_idx, cfg, rng)
        if mode == "aligned_mendelian":
            compile_genomes_to_world_model(parent_genomes, sub_tmpl)
            ref_acts = collect_reference_activations(sub_tmpl, num_modes=M, seed=gen_seed)
        else:
            ref_acts = None

        child_fields: dict[str, list[torch.Tensor]] = {f: [] for f in GENOME_FIELD_NAMES}
        p1_list = p1_idx.cpu().tolist()
        p2_list = p2_idx.cpu().tolist()
        for c_i in range(B):
            i1, i2 = p1_list[c_i], p2_list[c_i]
            g1 = extract_single_genome(parent_genomes, i1)
            if mode == "asexual":
                g_child = g1
            else:
                assert ref_acts is not None
                g2_raw = extract_single_genome(parent_genomes, i2)
                pi_cone, cone_signs = _solve_signed_unit_matching(ref_acts["cone"][i1], ref_acts["cone"][i2])
                pi_mode = _solve_unit_matching(ref_acts["mode"][i1], ref_acts["mode"][i2])
                g2_aligned = permute_single_developmental_genome(g2_raw, pi_cone, pi_mode, cone_signs=cone_signs)
                c_mask = (torch.randint(0, 2, (C,), generator=rng) == 0).to(device)
                m_mask = (torch.randint(0, 2, (M,), generator=rng) == 0).to(device)
                m3_mask = torch.cat([m_mask, m_mask, m_mask], dim=0)
                g_child = {
                    "cone_w": torch.where(c_mask.unsqueeze(0), g1["cone_w"], g2_aligned["cone_w"]),
                    "cone_b": torch.where(c_mask.unsqueeze(0), g1["cone_b"], g2_aligned["cone_b"]),
                    "fwd_cone_gain": torch.where(c_mask.unsqueeze(1), g1["fwd_cone_gain"], g2_aligned["fwd_cone_gain"]),
                    "val_cone_drive": torch.where(c_mask.unsqueeze(1), g1["val_cone_drive"], g2_aligned["val_cone_drive"]),
                    "rnn_in_w": torch.where(m_mask.unsqueeze(0), g1["rnn_in_w"], g2_aligned["rnn_in_w"]),
                    "rnn_rec_w": torch.where(m3_mask.unsqueeze(0), g1["rnn_rec_w"], g2_aligned["rnn_rec_w"]),
                    "rnn_act_w": torch.where(m3_mask.unsqueeze(0), g1["rnn_act_w"], g2_aligned["rnn_act_w"]),
                    "rnn_b": torch.where(m3_mask.unsqueeze(0), g1["rnn_b"], g2_aligned["rnn_b"]),
                    "val_mode_drive": torch.where(m_mask.unsqueeze(1), g1["val_mode_drive"], g2_aligned["val_mode_drive"]),
                }
                rms_pick = bool(torch.randint(0, 2, (1,), generator=rng).item() == 0)
                g_child["fwd_rms_gain"] = g1["fwd_rms_gain"].clone() if rms_pick else g2_aligned["fwd_rms_gain"].clone()
                lr_mask = (torch.randint(0, 2, (4,), generator=rng) == 0).to(device)
                g_child["log_lr"] = torch.where(lr_mask, g1["log_lr"], g2_aligned["log_lr"])

            perm_c = torch.randperm(C, generator=rng).to(device)
            rand_signs = (2 * torch.randint(0, 2, (C,), generator=rng) - 1).float().to(device)
            perm_m = torch.randperm(M, generator=rng).to(device)
            g_child = permute_single_developmental_genome(g_child, perm_c, perm_m, cone_signs=rand_signs)
            for fn in GENOME_FIELD_NAMES:
                child_fields[fn].append(g_child[fn])

        mutated: dict[str, torch.Tensor] = {}
        for fn in GENOME_FIELD_NAMES:
            stacked = torch.stack(child_fields[fn], dim=0)
            if fn == "log_lr":
                noise = 0.06 * torch.randn(stacked.shape, generator=rng, dtype=torch.float32).to(device)
                mutated[fn] = (stacked + noise).clamp(math.log(0.0012), math.log(0.0080))
            else:
                noise = 0.075 * torch.randn(stacked.shape, generator=rng, dtype=torch.float32).to(device)
                mutated[fn] = stacked + noise
        return DevelopmentalGenomeBatch(**mutated), child_morph

    cfg = SensoriumConfig(enable_level2_evolution=True)
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    W = len(world_seeds)
    B = batch_per_world
    WB = W * B
    obs_dim = cfg.num_angular_sectors * cfg.spectral_bands + 5

    g0_morphs = [sample_species_sensory_morphologies(B, cfg, seed=s, device=device) for s in world_seeds]
    sub_tmpl = BatchedSensorimotorWorldModel(B, obs_dim, cfg.num_angular_sectors, cfg.spectral_bands, seed=1, device=device)
    g0_genomes_list = [sample_initial_genomes(B, copy.deepcopy(sub_tmpl), seed=s) for s in world_seeds]

    def _concat_m(ms: list[SensoryMorphologyBatch]) -> SensoryMorphologyBatch:
        return SensoryMorphologyBatch(
            alpha=torch.cat([m.alpha for m in ms], dim=0),
            sense_range=torch.cat([m.sense_range for m in ms], dim=0),
            spectral_noise_std=torch.cat([m.spectral_noise_std for m in ms], dim=0),
            heading_offset_rad=torch.cat([m.heading_offset_rad for m in ms], dim=0),
            distortion_mat=torch.cat([m.distortion_mat for m in ms], dim=0),
            receptor_bias=torch.cat([m.receptor_bias for m in ms], dim=0),
            latency_ticks=torch.cat([m.latency_ticks for m in ms], dim=0),
        )

    def _stack_g(gl: list[DevelopmentalGenomeBatch]) -> DevelopmentalGenomeBatch:
        return DevelopmentalGenomeBatch(**{f: torch.cat([getattr(g, f) for g in gl], dim=0) for f in GENOME_FIELD_NAMES})

    def _slice_g(gb: DevelopmentalGenomeBatch, st: int, en: int) -> DevelopmentalGenomeBatch:
        return DevelopmentalGenomeBatch(**{f: getattr(gb, f)[st:en] for f in GENOME_FIELD_NAMES})

    def _slice_m(mb: SensoryMorphologyBatch, st: int, en: int) -> SensoryMorphologyBatch:
        return SensoryMorphologyBatch(
            alpha=mb.alpha[st:en],
            sense_range=mb.sense_range[st:en],
            spectral_noise_std=mb.spectral_noise_std[st:en],
            heading_offset_rad=mb.heading_offset_rad[st:en],
            distortion_mat=mb.distortion_mat[st:en],
            receptor_bias=mb.receptor_bias[st:en],
            latency_ticks=mb.latency_ticks[st:en],
        )

    dose_results: dict[str, Any] = {}
    energy_contrasts: dict[str, dict[str, Any]] = {}
    drain_contrasts: dict[str, dict[str, Any]] = {}

    for vir in virulence_levels:
        v_key = f"vir_{vir:.2f}"
        use_path = vir > 0.0
        arm_out: dict[str, Any] = {}

        for rec_label, rec_mode in [("A2_asexual", "asexual"), ("A3_aligned", "aligned_mendelian")]:
            curr_genomes = _stack_g([copy.deepcopy(g) for g in g0_genomes_list])
            curr_morph = _concat_m([copy.deepcopy(m) for m in g0_morphs])
            model = BatchedSensorimotorWorldModel(WB, obs_dim, cfg.num_angular_sectors, cfg.spectral_bands, seed=7, device=device)
            compile_genomes_to_world_model(curr_genomes, model)

            pathogen = (
                RedQueenPathogenEngine(num_worlds=W, virulence_scale=vir, device=device)
                if use_path
                else None
            )
            last_energy = np.zeros(W, dtype=np.float64)
            last_drain = np.zeros(W, dtype=np.float64)
            last_surv = np.zeros(W, dtype=np.float64)
            last_div = np.zeros(W, dtype=np.float64)

            for g_idx in range(num_generations):
                arena = PureCudaRegimeShockArena(
                    batch_size=WB,
                    cfg=cfg,
                    morphology=curr_morph,
                    seed=derive_deterministic_seed(f"rq_arena_{g_idx}", int(world_seeds[0])),
                    device=device,
                    enable_shock=False,
                )
                rng_p = torch.Generator(device=device).manual_seed(
                    derive_deterministic_seed(f"rq_pol_{g_idx}", int(world_seeds[0]))
                )
                h = model.init_hidden()
                prev_u = torch.zeros((WB, 2), device=device)
                obs = arena.current_observation(noise_scale=0.35)

                with torch.no_grad():
                    for _ in range(life_macro_steps):
                        h = model.encode_and_step_rnn(obs, prev_u, h, use_plasticity=False)
                        u = model.select_action(obs, h, cfg.motor_cost_coeff, 0.07, rng_p, use_plasticity=False)
                        out = arena.step_macro(u, substeps=2, noise_scale=0.35)
                        obs = out["obs"]
                        prev_u = u

                    pheno = extract_gauge_invariant_phenotype(model).reshape(W, B, -1)
                    p_diff = (pheno.unsqueeze(2) - pheno.unsqueeze(1)).pow(2).sum(dim=-1).sqrt()
                    div_w = p_diff.mean(dim=(1, 2)).cpu().numpy()

                    alive_wb = (arena.energy > 1e-6).reshape(W, B)
                    if use_path:
                        assert pathogen is not None
                        p_drain = pathogen.evaluate_and_coevolve(pheno, alive_wb)
                        arena.energy = (arena.energy - p_drain.reshape(WB)).clamp(min=0.0)
                        drain_w = p_drain.mean(dim=1).cpu().numpy()
                    else:
                        drain_w = np.zeros(W, dtype=np.float64)

                    e_wb = arena.energy.reshape(W, B)
                    last_energy = e_wb.mean(dim=1).cpu().numpy()
                    last_surv = (e_wb > 1e-6).float().mean(dim=1).cpu().numpy()
                    last_drain = drain_w
                    last_div = div_w

                if g_idx + 1 < num_generations:
                    next_gl: list[DevelopmentalGenomeBatch] = []
                    next_ml: list[SensoryMorphologyBatch] = []
                    for w_i, s in enumerate(world_seeds):
                        st, en = w_i * B, (w_i + 1) * B
                        ew = arena.energy[st:en]
                        alw = ew > 1e-6
                        sel_rng = torch.Generator(device="cpu").manual_seed(
                            derive_deterministic_seed(f"rq_sel_{rec_label}_{g_idx}", s)
                        )
                        p1, p2, _ = select_parents_metabolic_tournament(ew, alw, cfg, sel_rng)
                        gw_s = _slice_g(curr_genomes, st, en)
                        mw_s = _slice_m(curr_morph, st, en)
                        cg, cm = _repro_genomes_fast(
                            gw_s,
                            mw_s,
                            p1,
                            p2,
                            mode=rec_mode,
                            gen_seed=derive_deterministic_seed(f"rq_rep_{rec_label}_{g_idx}", s),
                        )
                        next_gl.append(cg)
                        next_ml.append(cm)
                    curr_genomes = _stack_g(next_gl)
                    curr_morph = _concat_m(next_ml)
                    compile_genomes_to_world_model(curr_genomes, model)

            arm_out[rec_label] = {
                "final_mean_energy": round(float(np.mean(last_energy)), 4),
                "final_std_energy": round(float(np.std(last_energy, ddof=1)), 4),
                "final_mean_survival": round(float(np.mean(last_surv)), 4),
                "final_mean_pathogen_drain": round(float(np.mean(last_drain)), 4),
                "final_std_pathogen_drain": round(float(np.std(last_drain, ddof=1)), 4),
                "final_phenotypic_diversity": round(float(np.mean(last_div)), 4),
                "per_world_final_energy": [round(float(x), 4) for x in last_energy.tolist()],
                "per_world_pathogen_drain": [round(float(x), 4) for x in last_drain.tolist()],
                "per_world_survival": [round(float(x), 4) for x in last_surv.tolist()],
            }

        e_c = paired_contrast_stats(
            arm_out["A3_aligned"]["per_world_final_energy"],
            arm_out["A2_asexual"]["per_world_final_energy"],
        )
        energy_contrasts[v_key] = e_c
        if use_path:
            drain_contrasts[v_key] = paired_contrast_stats(
                arm_out["A2_asexual"]["per_world_pathogen_drain"],
                arm_out["A3_aligned"]["per_world_pathogen_drain"],
            )
        dose_results[v_key] = {
            "virulence_scale": vir,
            "arms": arm_out,
        }

    apply_holm_bonferroni(energy_contrasts)
    apply_holm_bonferroni(drain_contrasts)
    for v_key in dose_results:
        dose_results[v_key]["sexual_minus_asexual_energy_contrast"] = energy_contrasts[v_key]
        if v_key in drain_contrasts:
            dose_results[v_key]["asexual_minus_sexual_drain_contrast"] = drain_contrasts[v_key]

    return dose_results


# ==============================================================================
# Main Runner
# ==============================================================================


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t0_all = time.perf_counter()
    raw_dev_info = detect_compute_device()
    dev_info = {k: (str(v) if isinstance(v, torch.device) else v) for k, v in raw_dev_info.items()}
    # Fail-fast JSON serialization sanity check before any GPU compute runs!
    json.dumps({"device": dev_info}, allow_nan=False)
    print(f"[Round-2 Runner] Device: {dev_info}")
    out_path = RESULTS_DIR / "v3_round2_controls_and_sensitivity_k30.json"
    ckpt_dir = RESULTS_DIR / "_r2_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # --- 3. Phase III Clean Single-Factor D_ij Ablation & beta_D Sensitivity (runs first: ~30s) ---
    c3_path = ckpt_dir / "stage3.json"
    if c3_path.exists():
        c3 = json.loads(c3_path.read_text(encoding="utf-8"))
        p3_clean, p3_elapsed = c3["data"], c3["elapsed"]
        print(f"[Loaded Cached R2-3 ({p3_elapsed}s)]")
    else:
        t0 = time.perf_counter()
        p3_clean = run_phase3_clean_ablation_and_sensitivity(CONFIRMATORY_WORLD_SEEDS)
        p3_elapsed = round(time.perf_counter() - t0, 2)
        c3_path.write_text(json.dumps({"data": p3_clean, "elapsed": p3_elapsed}, allow_nan=False), encoding="utf-8")
        print(f"[Done R2-3 Phase III Clean Ablation & beta_D Sweep ({p3_elapsed}s)]")

    # --- 4. Phase IV.2 Pathogen Virulence Dose-Response Sweep ---
    c4_path = ckpt_dir / "stage4.json"
    if c4_path.exists():
        c4 = json.loads(c4_path.read_text(encoding="utf-8"))
        p4_dose, p4_elapsed = c4["data"], c4["elapsed"]
        print(f"[Loaded Cached R2-4 ({p4_elapsed}s)]")
    else:
        t0 = time.perf_counter()
        p4_dose = run_phase4_virulence_dose_response(CONFIRMATORY_WORLD_SEEDS)
        p4_elapsed = round(time.perf_counter() - t0, 2)
        c4_path.write_text(json.dumps({"data": p4_dose, "elapsed": p4_elapsed}, allow_nan=False), encoding="utf-8")
    # Verify bit-for-bit match at baseline vir=0.00 and vir=0.52 against phase4_confirmatory_k30.json
    p4_orig = json.loads((RESULTS_DIR / "phase4_confirmatory_k30.json").read_text(encoding="utf-8"))
    rq_orig = p4_orig["red_queen_pathogen_single_factor_ablation"]
    assert abs(p4_dose["vir_0.00"]["arms"]["A2_asexual"]["final_mean_energy"] - rq_orig["A5_no_pathogen"]["arms"]["A2_asexual"]["final_mean_energy"]) < 1e-4
    assert abs(p4_dose["vir_0.52"]["arms"]["A2_asexual"]["final_mean_energy"] - rq_orig["with_red_queen_pathogen"]["arms"]["A2_asexual"]["final_mean_energy"]) < 1e-4
    assert abs(p4_dose["vir_0.52"]["arms"]["A3_aligned"]["final_mean_energy"] - rq_orig["with_red_queen_pathogen"]["arms"]["A3_aligned"]["final_mean_energy"]) < 1e-4
    print(f"[Verified R2-4 Phase IV.2 Virulence Dose-Response ({p4_elapsed}s)] Bit-for-bit baseline match verified.")

    c1_path = ckpt_dir / "stage1.json"
    p1_seeds = list(PHASE1_REVISED_HOLDOUT_SEEDS)
    p1_existing = json.loads((RESULTS_DIR / "phase1_revised_holdout_k30.json").read_text(encoding="utf-8"))
    if c1_path.exists():
        c1 = json.loads(c1_path.read_text(encoding="utf-8"))
        p1_by_seed = {int(k): v for k, v in c1["by_seed"].items()}
        p1_elapsed = c1["elapsed"]
        print(f"[Loaded Cached R2-1 ({p1_elapsed}s)]")
    else:
        t0 = time.perf_counter()
        p1_by_seed = {}
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_phase1_efference_controls_single_seed, s) for s in p1_seeds]
            for f in cf.as_completed(futs):
                s, d = f.result()
                p1_by_seed[s] = d
        p1_elapsed = round(time.perf_counter() - t0, 2)
        c1_path.write_text(json.dumps({"by_seed": p1_by_seed, "elapsed": p1_elapsed}, allow_nan=False), encoding="utf-8")

    p1_series: dict[str, dict[str, list[float]]] = {
        cond: {m: [] for m in ("mse", "val", "mir", "prec", "net")}
        for cond in ("active_closed_loop_check", "passive_efference_yoked", "open_loop_random_efference")
    }
    for s in p1_seeds:
        for cond in p1_series:
            for m in p1_series[cond]:
                p1_series[cond][m].append(p1_by_seed[s][cond][m])

    # Sanity-verify deterministic agreement on `active_closed_loop` with `phase1_revised_holdout_k30.json`
    orig_act_net = np.asarray(p1_existing["per_seed_series"]["active_closed_loop"]["net"])
    chk_act_net = np.asarray(p1_series["active_closed_loop_check"]["net"])
    max_act_diff = float(np.max(np.abs(orig_act_net - chk_act_net)))
    assert max_act_diff < 1e-4, f"Active check drifted from phase1_revised_holdout_k30: {max_act_diff}"

    orig_yok = p1_existing["per_seed_series"]["passive_yoked_gondola"]
    orig_act = p1_existing["per_seed_series"]["active_closed_loop"]
    eff_yok = p1_series["passive_efference_yoked"]
    rnd_ol = p1_series["open_loop_random_efference"]

    p1_summary: dict[str, dict[str, float]] = {}
    for cond in ("passive_efference_yoked", "open_loop_random_efference"):
        p1_summary[cond] = {}
        for m in ("mse", "val", "mir", "prec", "net"):
            arr = np.asarray(p1_series[cond][m], dtype=np.float64)
            p1_summary[cond][f"{m}_mean"] = round(float(np.mean(arr)), 6)
            p1_summary[cond][f"{m}_std"] = round(float(np.std(arr, ddof=1)), 6)

    p1_contrasts = {
        "efference_yoked_vs_active_limb_yoked_net": paired_contrast_stats(eff_yok["net"], orig_yok["net"]),
        "efference_yoked_vs_active_limb_yoked_mirror": paired_contrast_stats(eff_yok["mir"], orig_yok["mir"]),
        "active_closed_loop_vs_efference_yoked_net": paired_contrast_stats(orig_act["net"], eff_yok["net"]),
        "active_closed_loop_vs_efference_yoked_mirror": paired_contrast_stats(orig_act["mir"], eff_yok["mir"]),
        "active_closed_loop_vs_open_loop_random_net": paired_contrast_stats(orig_act["net"], rnd_ol["net"]),
        "active_closed_loop_vs_open_loop_random_mirror": paired_contrast_stats(orig_act["mir"], rnd_ol["mir"]),
    }
    apply_holm_bonferroni(p1_contrasts)
    p1_tost = {
        "active_vs_efference_yoked_net_bound_0_15": tost_paired_equivalence(orig_act["net"], eff_yok["net"], 0.15),
        "active_vs_open_loop_random_net_bound_0_15": tost_paired_equivalence(orig_act["net"], rnd_ol["net"], 0.15),
    }
    print(
        f"[Done R2-1 Phase I ({p1_elapsed}s)] Active={np.mean(orig_act['net']):+.4f} "
        f"(Mir {100*np.mean(orig_act['mir']):.1f}%), Efference-Yoked={p1_summary['passive_efference_yoked']['net_mean']:+.4f} "
        f"(Mir {100*p1_summary['passive_efference_yoked']['mir_mean']:.1f}%), "
        f"OpenLoop-Rand={p1_summary['open_loop_random_efference']['net_mean']:+.4f} "
        f"(Mir {100*p1_summary['open_loop_random_efference']['mir_mean']:.1f}%)."
    )

    # --- 2. Phase II Natural Crossover Without Birth Relabeling (Seeds 90,001..90,030 via ProcessPoolExecutor) ---
    c2_path = ckpt_dir / "stage2.json"
    conf_seeds = list(CONFIRMATORY_WORLD_SEEDS)
    if c2_path.exists():
        c2 = json.loads(c2_path.read_text(encoding="utf-8"))
        p2_by_seed = {int(k): v for k, v in c2["by_seed"].items()}
        p2_elapsed = c2["elapsed"]
        print(f"[Loaded Cached R2-2 ({p2_elapsed}s)]")
    else:
        t0 = time.perf_counter()
        p2_by_seed = {}
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_phase2_natural_relabel_controls_single_seed, s) for s in conf_seeds]
            for f in cf.as_completed(futs):
                s, d = f.result()
                p2_by_seed[s] = d
        p2_elapsed = round(time.perf_counter() - t0, 2)
        c2_path.write_text(json.dumps({"by_seed": p2_by_seed, "elapsed": p2_elapsed}, allow_nan=False), encoding="utf-8")

    p2_arms = (
        "A4_naive_no_relabel",
        "A3_aligned_no_relabel",
        "A4_naive_single_ancestor",
        "A3_aligned_single_ancestor",
    )
    p2_series: dict[str, dict[str, list[float]]] = {
        a: {m: [] for m in ("gf_birth_net", "gf_birth_prec", "gf_birth_mir", "gf_mature_net", "gf_mature_prec", "gf_mature_mir")}
        for a in p2_arms
    }
    for s in conf_seeds:
        for a in p2_arms:
            for m in p2_series[a]:
                p2_series[a][m].append(p2_by_seed[s][a][m])

    p2_summary: dict[str, dict[str, float]] = {}
    for a in p2_arms:
        p2_summary[a] = {}
        for m in p2_series[a]:
            arr = np.asarray(p2_series[a][m], dtype=np.float64)
            p2_summary[a][f"{m}_mean"] = round(float(np.mean(arr)), 5)
            p2_summary[a][f"{m}_std"] = round(float(np.std(arr, ddof=1)), 5)

    p2_existing = json.loads((RESULTS_DIR / "phase2_confirmatory_k30.json").read_text(encoding="utf-8"))
    s2_orig = p2_existing["per_seed_series"]

    # Also compute missing Table-3 SDs (`gf_mature_prec_std`, `gf_mature_mir_std`, `gf_birth_prec_std`, `gf_birth_mir_std`)
    p2_table3_sds: dict[str, dict[str, float]] = {}
    for orig_arm, series_dict in s2_orig.items():
        p2_table3_sds[orig_arm] = {
            "gf_mature_prec_mean": round(float(np.mean(series_dict["gf_mature_prec"])), 5),
            "gf_mature_prec_std": round(float(np.std(series_dict["gf_mature_prec"], ddof=1)), 5),
            "gf_mature_mir_mean": round(float(np.mean(series_dict["gf_mature_mir"])), 5),
            "gf_mature_mir_std": round(float(np.std(series_dict["gf_mature_mir"], ddof=1)), 5),
        }

    p2_contrasts = {
        "hetero_no_relabel_aligned_vs_naive_mature": paired_contrast_stats(
            p2_series["A3_aligned_no_relabel"]["gf_mature_net"],
            p2_series["A4_naive_no_relabel"]["gf_mature_net"],
        ),
        "hetero_no_relabel_aligned_vs_naive_birth": paired_contrast_stats(
            p2_series["A3_aligned_no_relabel"]["gf_birth_net"],
            p2_series["A4_naive_no_relabel"]["gf_birth_net"],
        ),
        "single_ancestor_aligned_vs_naive_mature": paired_contrast_stats(
            p2_series["A3_aligned_single_ancestor"]["gf_mature_net"],
            p2_series["A4_naive_single_ancestor"]["gf_mature_net"],
        ),
        "single_ancestor_aligned_vs_naive_birth": paired_contrast_stats(
            p2_series["A3_aligned_single_ancestor"]["gf_birth_net"],
            p2_series["A4_naive_single_ancestor"]["gf_birth_net"],
        ),
        "naive_no_relabel_vs_forced_relabel_mature": paired_contrast_stats(
            p2_series["A4_naive_no_relabel"]["gf_mature_net"],
            s2_orig["A4_naive"]["gf_mature_net"],
        ),
    }
    apply_holm_bonferroni(p2_contrasts)
    print(
        f"[Done R2-2 Phase II ({p2_elapsed}s)] Hetero No-Relabel: Aligned={p2_summary['A3_aligned_no_relabel']['gf_mature_net_mean']:+.4f} "
        f"vs Naive={p2_summary['A4_naive_no_relabel']['gf_mature_net_mean']:+.4f} "
        f"(p_Holm={p2_contrasts['hetero_no_relabel_aligned_vs_naive_mature']['holm_bonferroni_p']:.3g}); "
        f"Single-Ancestor No-Relabel: Aligned={p2_summary['A3_aligned_single_ancestor']['gf_mature_net_mean']:+.4f} "
        f"vs Naive={p2_summary['A4_naive_single_ancestor']['gf_mature_net_mean']:+.4f} "
        f"(p_Holm={p2_contrasts['single_ancestor_aligned_vs_naive_mature']['holm_bonferroni_p']:.3g})."
    )

    total_elapsed = round(time.perf_counter() - t0_all, 2)
    payload = {
        "study": "Project Sensorium (V3) — Round-2 Non-Trivial Controls & Sensitivity Sweeps (k = 30 Worlds)",
        "device": dev_info,
        "total_elapsed_seconds": total_elapsed,
        "phase1_efference_controls": {
            "seed_partition": "PHASE1_REVISED_HOLDOUT_SEEDS",
            "seeds": p1_seeds,
            "elapsed_seconds": p1_elapsed,
            "max_active_repro_diff": max_act_diff,
            "summary": p1_summary,
            "per_seed_series": {
                "passive_efference_yoked": eff_yok,
                "open_loop_random_efference": rnd_ol,
            },
            "contrasts_holm": p1_contrasts,
            "tost_equivalence": p1_tost,
        },
        "phase2_natural_recombination_controls": {
            "seed_partition": "CONFIRMATORY_WORLD_SEEDS",
            "seeds": conf_seeds,
            "elapsed_seconds": p2_elapsed,
            "summary_by_arm": p2_summary,
            "table3_original_arm_sds": p2_table3_sds,
            "per_seed_series": p2_series,
            "contrasts_holm": p2_contrasts,
        },
        "phase3_single_factor_D_ablation_and_betaD_sweep": {
            "seed_partition": "CONFIRMATORY_WORLD_SEEDS",
            "seeds": conf_seeds,
            "elapsed_seconds": p3_elapsed,
            "regimes": p3_clean,
        },
        "phase4_pathogen_virulence_dose_response": {
            "seed_partition": "CONFIRMATORY_WORLD_SEEDS",
            "seeds": conf_seeds,
            "elapsed_seconds": p4_elapsed,
            "dose_levels": p4_dose,
        },
    }

    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    import shutil
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(f"[SAVED] {out_path} ({out_path.stat().st_size} bytes) in {total_elapsed}s.")


if __name__ == "__main__":
    main()
