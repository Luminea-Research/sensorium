"""Phase IV — Multi-World Vectorized Orthogonal Ecological Amplifier Ablations
(`A5_no_pathogen` vs. Red-Queen Pathogens; `A6_no_shock` vs. Episodic Regime Shocks)
and Formal 2x2 Neuro-Symbolic Interaction Experiment (`A0`, `A8_symbolic`, `Path2_neural`, `A9_hybrid`).

Executes `W` disjoint worlds simultaneously in parallel on CUDA (`[W * B, ...]`).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from scipy import stats

from ..amplifiers import (
    PureCudaRegimeShockArena,
    RedQueenPathogenEngine,
    extract_gauge_invariant_phenotype,
)
from ..config import SensoriumConfig, derive_deterministic_seed
from ..evolution import (
    DevelopmentalGenomeBatch,
    RecombinationMode,
    compile_genomes_to_world_model,
    reproduce_next_generation,
    sample_initial_genomes,
    sample_species_sensory_morphologies,
    select_parents_metabolic_tournament,
)
from ..neural import BatchedSensorimotorWorldModel
from ..symbolic import BatchedSymbolicRuleEngine
from ..world import SensoryMorphologyBatch, sample_sensory_morphologies
from .phase1_perception import _clip_per_organism_grads
from .phase2_evolution import compute_paired_power_sample_size


def _concat_world_morphologies(morphs: list[SensoryMorphologyBatch]) -> SensoryMorphologyBatch:
    return SensoryMorphologyBatch(
        alpha=torch.cat([m.alpha for m in morphs], dim=0),
        sense_range=torch.cat([m.sense_range for m in morphs], dim=0),
        spectral_noise_std=torch.cat([m.spectral_noise_std for m in morphs], dim=0),
        heading_offset_rad=torch.cat([m.heading_offset_rad for m in morphs], dim=0),
        distortion_mat=torch.cat([m.distortion_mat for m in morphs], dim=0),
        receptor_bias=torch.cat([m.receptor_bias for m in morphs], dim=0),
        latency_ticks=torch.cat([m.latency_ticks for m in morphs], dim=0),
    )


# ==============================================================================
# 1. Formal 2x2 Factorial Neuro-Symbolic Assay (Neural in {0,1} x Symbolic in {0,1})
# ==============================================================================


@dataclass
class FactorialCellMetrics:
    cell_name: str
    neural_enabled: bool
    symbolic_enabled: bool
    mean_total_intake: float
    mean_pre_shock_intake: float
    mean_post_shock_intake: float
    mean_post_shock_precision: float
    mean_accepted_rule_revisions: float
    per_world_total_intake: list[float]
    per_world_post_shock_intake: list[float]


def run_2x2_neuro_symbolic_experiment(
    world_seeds: list[int] | tuple[int, ...],
    batch_per_world: int = 32,
    total_macro_steps: int = 240,
    shock_macro_step: int = 120,
    enable_shock: bool = True,
    lr: float = 0.006,
    cfg: SensoriumConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Runs all 4 cells of the 2x2 factorial design (`N0_S0`, `N0_S1` / `A8_symbolic`,
    `N1_S0` / `Path2_neural`, `N1_S1` / `A9_hybrid`) across `W = len(world_seeds)` worlds
    batched simultaneously on GPU, and tests the interaction term beta_12 = Y_11 - Y_10 - Y_01 + Y_00."""
    cfg = cfg or SensoriumConfig(enable_regime_shocks=enable_shock)
    device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))

    W = len(world_seeds)
    B = batch_per_world
    WB = W * B
    base_seed = int(world_seeds[0]) * 37 + W

    # Sample fully heterogeneous individualized imperfect morphologies per world (arbitrary D_i in O(4), delta_psi_i)
    morphs = [sample_sensory_morphologies(B, cfg, seed=s, device=device) for s in world_seeds]
    wb_morph = _concat_world_morphologies(morphs)

    obs_dim = cfg.num_angular_sectors * cfg.spectral_bands + 5
    base_net = BatchedSensorimotorWorldModel(
        batch_size=WB,
        obs_dim=obs_dim,
        num_sectors=cfg.num_angular_sectors,
        spectral_bands=cfg.spectral_bands,
        seed=derive_deterministic_seed("2x2_init_net", base_seed),
        device=device,
    )

    cells: list[tuple[str, bool, bool]] = [
        ("N0_S0_A0_static", False, False),
        ("N0_S1_A8_symbolic", False, True),
        ("N1_S0_Path2_neural", True, False),
        ("N1_S1_A9_hybrid", True, True),
    ]

    cell_results: dict[str, FactorialCellMetrics] = {}
    substeps = 2
    shock_tick = shock_macro_step * substeps
    chunk_len = 8

    for cell_name, use_neural, use_symbolic in cells:
        net = copy.deepcopy(base_net)
        net.reset_lifetime_plasticity()
        arena = PureCudaRegimeShockArena(
            batch_size=WB,
            cfg=cfg,
            morphology=wb_morph,
            seed=derive_deterministic_seed("2x2_arena", base_seed),
            device=device,
            num_sources=5,
            num_sinks=5,
            enable_shock=enable_shock,
            shock_tick=shock_tick,
        )
        sym_engine = (
            BatchedSymbolicRuleEngine(
                batch_size=WB,
                num_sectors=cfg.num_angular_sectors,
                spectral_bands=cfg.spectral_bands,
                candidate_actions=net.candidate_actions,
                seed=derive_deterministic_seed("2x2_sym", base_seed),
                device=device,
                buffer_size=24,
                gate_margin=0.0015,
            )
            if use_symbolic
            else None
        )
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=5e-4) if use_neural else None

        pol_rng = torch.Generator(device=device)
        pol_rng.manual_seed(derive_deterministic_seed("2x2_explore", base_seed))

        h = net.init_hidden()
        prev_u = torch.zeros((WB, 2), dtype=torch.float32, device=device)
        obs = arena.current_observation(noise_scale=0.40)

        pre_intake = torch.zeros(WB, dtype=torch.float32, device=device)
        post_intake = torch.zeros(WB, dtype=torch.float32, device=device)
        post_food = torch.zeros(WB, dtype=torch.long, device=device)
        post_tox = torch.zeros(WB, dtype=torch.long, device=device)

        loss_acc = torch.tensor(0.0, device=device)
        C_act = net.candidate_actions.shape[0]
        cands_exp = net.candidate_actions.unsqueeze(0).expand(WB, C_act, -1)

        for step_idx in range(total_macro_steps):
            if use_neural or use_symbolic:
                # Modest ongoing exploration allows detection of environmental shifts
                exp_rate = 0.45 if step_idx < 45 else 0.08
            else:
                exp_rate = 0.08

            if use_neural:
                h = net.encode_and_step_rnn(obs, prev_u, h, use_plasticity=True)
                with torch.no_grad():
                    _, cands_val = net.predict_next(obs, h.detach(), cands_exp, use_plasticity=True)
            else:
                with torch.no_grad():
                    h = net.encode_and_step_rnn(obs, prev_u, h, use_plasticity=False)
                    _, cands_val = net.predict_next(obs, h, cands_exp, use_plasticity=False)

            if use_symbolic:
                assert sym_engine is not None
                u = sym_engine.select_action_with_rules(
                    obs,
                    cands_val,
                    arena.energy,
                    motor_cost_coeff=cfg.motor_cost_coeff,
                    use_neural_grounding=use_neural,
                    exploration_rate=exp_rate,
                )
            else:
                u = net.select_action(
                    obs,
                    h.detach(),
                    motor_cost_coeff=cfg.motor_cost_coeff,
                    exploration_rate=exp_rate,
                    rng=pol_rng,
                    use_plasticity=use_neural,
                )

            if use_neural:
                pred_obs, raw_pred_val = net.predict_next(obs, h, u, use_plasticity=True)
                out = arena.step_macro(u, substeps=substeps, noise_scale=0.40)
                if use_symbolic:
                    assert sym_engine is not None
                    # Unit-norm polarity sign coupling (`|sym_polarity| == 1.0`, zero gradient choking!)
                    eff_pred_val = sym_engine.sym_polarity.detach() * raw_pred_val
                else:
                    eff_pred_val = raw_pred_val

                obs_err = 0.40 * (pred_obs - out["obs"]).pow(2).sum()
                val_err = 12.0 * (eff_pred_val - out["intake"]).pow(2).sum()
                loss_acc = loss_acc + obs_err + val_err

                if (step_idx + 1) % chunk_len == 0 or (step_idx + 1) == total_macro_steps:
                    assert opt is not None
                    opt.zero_grad()
                    (loss_acc / chunk_len).backward()
                    _clip_per_organism_grads(net, max_norm=1.5)
                    opt.step()
                    h = h.detach()
                    loss_acc = torch.tensor(0.0, device=device)
                raw_v_det = raw_pred_val.detach()
            else:
                with torch.no_grad():
                    _, raw_v_det = net.predict_next(obs, h, u, use_plasticity=False)
                    out = arena.step_macro(u, substeps=substeps, noise_scale=0.40)

            if use_symbolic:
                assert sym_engine is not None
                sym_engine.record_transition(obs, u, raw_v_det, out["intake"])
                if (step_idx + 1) % 8 == 0:
                    sym_engine.run_regression_gated_rule_step(use_neural_grounding=use_neural)

            if step_idx < shock_macro_step:
                pre_intake = pre_intake + out["intake"]
            else:
                post_intake = post_intake + out["intake"]
                post_food = post_food + out["food_hits"]
                post_tox = post_tox + out["toxin_hits"]

            obs = out["obs"]
            prev_u = u

        tot_w = (pre_intake + post_intake).reshape(W, B).mean(dim=1).cpu().numpy()
        pre_w = pre_intake.reshape(W, B).mean(dim=1).cpu().numpy()
        post_w = post_intake.reshape(W, B).mean(dim=1).cpu().numpy()
        pf_w = post_food.reshape(W, B).sum(dim=1).float().cpu().numpy()
        pt_w = post_tox.reshape(W, B).sum(dim=1).float().cpu().numpy()
        post_prec = pf_w / np.maximum(1.0, pf_w + pt_w)
        revs = float(sym_engine.accepted_rule_revisions.float().mean().item()) if sym_engine is not None else 0.0

        cell_results[cell_name] = FactorialCellMetrics(
            cell_name=cell_name,
            neural_enabled=use_neural,
            symbolic_enabled=use_symbolic,
            mean_total_intake=round(float(np.mean(tot_w)), 4),
            mean_pre_shock_intake=round(float(np.mean(pre_w)), 4),
            mean_post_shock_intake=round(float(np.mean(post_w)), 4),
            mean_post_shock_precision=round(float(np.mean(post_prec)), 4),
            mean_accepted_rule_revisions=round(revs, 2),
            per_world_total_intake=[round(float(x), 4) for x in tot_w.tolist()],
            per_world_post_shock_intake=[round(float(x), 4) for x in post_w.tolist()],
        )

    # Compute formal 2x2 factorial main effects & interaction beta_12 across W worlds
    y00_tot = np.asarray(cell_results["N0_S0_A0_static"].per_world_total_intake)
    y01_tot = np.asarray(cell_results["N0_S1_A8_symbolic"].per_world_total_intake)
    y10_tot = np.asarray(cell_results["N1_S0_Path2_neural"].per_world_total_intake)
    y11_tot = np.asarray(cell_results["N1_S1_A9_hybrid"].per_world_total_intake)

    y00_post = np.asarray(cell_results["N0_S0_A0_static"].per_world_post_shock_intake)
    y01_post = np.asarray(cell_results["N0_S1_A8_symbolic"].per_world_post_shock_intake)
    y10_post = np.asarray(cell_results["N1_S0_Path2_neural"].per_world_post_shock_intake)
    y11_post = np.asarray(cell_results["N1_S1_A9_hybrid"].per_world_post_shock_intake)

    beta12_tot = y11_tot - y10_tot - y01_tot + y00_tot
    beta12_post = y11_post - y10_post - y01_post + y00_post
    main_neural_tot = 0.5 * ((y11_tot - y01_tot) + (y10_tot - y00_tot))
    main_sym_tot = 0.5 * ((y11_tot - y10_tot) + (y01_tot - y00_tot))

    def _stat_summary(vec: np.ndarray) -> dict[str, object]:
        m = float(np.mean(vec))
        sd = float(np.std(vec, ddof=1)) if vec.size > 1 else 0.0
        p_wil = float(stats.wilcoxon(vec).pvalue) if vec.size >= 5 and np.any(np.abs(vec) > 1e-9) else 1.0
        p_t = float(stats.ttest_1samp(vec, 0.0).pvalue) if vec.size >= 3 and sd > 1e-12 else 1.0
        pwr = compute_paired_power_sample_size(vec) if vec.size >= 3 else {}
        return {
            "mean": round(m, 4),
            "std": round(sd, 4),
            "wilcoxon_two_sided_p": round(p_wil, 6),
            "ttest_two_sided_p": round(p_t, 6),
            "power_80pct": pwr,
            "per_world": [round(float(v), 4) for v in vec.tolist()],
        }

    return {
        "cells": cell_results,
        "factorial_effects_total_intake": {
            "main_effect_neural": _stat_summary(main_neural_tot),
            "main_effect_symbolic": _stat_summary(main_sym_tot),
            "interaction_beta12": _stat_summary(beta12_tot),
            "hybrid_vs_neural_alone": _stat_summary(y11_tot - y10_tot),
            "hybrid_vs_symbolic_alone": _stat_summary(y11_tot - y01_tot),
        },
        "factorial_effects_post_shock_intake": {
            "interaction_beta12_post_shock": _stat_summary(beta12_post),
            "hybrid_vs_neural_post_shock": _stat_summary(y11_post - y10_post),
        },
    }


# ==============================================================================
# 2. Orthogonal Single-Factor Ablation: Regime Shocks (`A6_no_shock` vs Shock)
# ==============================================================================


def run_regime_shock_single_factor_ablation(
    world_seeds: list[int] | tuple[int, ...],
    batch_per_world: int = 24,
    evolve_generations: int = 7,
    test_macro_steps: int = 220,
    cfg: SensoriumConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Tests Evolved Zero-Plasticity Specialists (`innate_only_no_plasticity`) vs. Evolved +
    Lifetime-Plastic Organisms (`plastic_level1_enabled`) when a post-evolution generation is born
    into either `A6_no_shock` (ancestral Regime A continues) or `with_regime_shock` (abrupt
    ecological regime inversion to Regime B at generation onset `shock_tick = 0`)."""
    cfg = cfg or SensoriumConfig(enable_level2_evolution=True)
    device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))

    W = len(world_seeds)
    B = batch_per_world
    WB = W * B
    obs_dim = cfg.num_angular_sectors * cfg.spectral_bands + 5

    # Vectorized multi-world evolution of species innate priors across W worlds simultaneously!
    morphs = [sample_species_sensory_morphologies(B, cfg, seed=s, device=device) for s in world_seeds]
    curr_morph = _concat_world_morphologies(morphs)

    model = BatchedSensorimotorWorldModel(
        batch_size=WB,
        obs_dim=obs_dim,
        num_sectors=cfg.num_angular_sectors,
        spectral_bands=cfg.spectral_bands,
        seed=int(world_seeds[0]),
        device=device,
    )
    genomes_list = [sample_initial_genomes(B, BatchedSensorimotorWorldModel(B, obs_dim, cfg.num_angular_sectors, cfg.spectral_bands, seed=s, device=device), seed=s) for s in world_seeds]

    def _stack_genomes(g_list: list[DevelopmentalGenomeBatch]) -> DevelopmentalGenomeBatch:
        fields = [
            "cone_w", "cone_b", "rnn_in_w", "rnn_rec_w", "rnn_act_w", "rnn_b",
            "fwd_cone_gain", "fwd_rms_gain", "val_cone_drive", "val_mode_drive", "log_lr",
        ]
        return DevelopmentalGenomeBatch(**{f: torch.cat([getattr(g, f) for g in g_list], dim=0) for f in fields})

    def _slice_genome(gb: DevelopmentalGenomeBatch, start: int, end: int) -> DevelopmentalGenomeBatch:
        fields = [
            "cone_w", "cone_b", "rnn_in_w", "rnn_rec_w", "rnn_act_w", "rnn_b",
            "fwd_cone_gain", "fwd_rms_gain", "val_cone_drive", "val_mode_drive", "log_lr",
        ]
        return DevelopmentalGenomeBatch(**{f: getattr(gb, f)[start:end] for f in fields})

    def _slice_morph(mb: SensoryMorphologyBatch, start: int, end: int) -> SensoryMorphologyBatch:
        return SensoryMorphologyBatch(
            alpha=mb.alpha[start:end],
            sense_range=mb.sense_range[start:end],
            spectral_noise_std=mb.spectral_noise_std[start:end],
            heading_offset_rad=mb.heading_offset_rad[start:end],
            distortion_mat=mb.distortion_mat[start:end],
            receptor_bias=mb.receptor_bias[start:end],
            latency_ticks=mb.latency_ticks[start:end],
        )

    curr_genomes = _stack_genomes(genomes_list)
    compile_genomes_to_world_model(curr_genomes, model)

    # Evolve shared adapted congenital baseline for `evolve_generations` in pre-shock environment
    for g_idx in range(evolve_generations):
        arena = PureCudaRegimeShockArena(
            batch_size=WB,
            cfg=cfg,
            morphology=curr_morph,
            seed=derive_deterministic_seed(f"shock_evo_{g_idx}", int(world_seeds[0])),
            device=device,
            enable_shock=False,
        )
        pol_rng = torch.Generator(device=device)
        pol_rng.manual_seed(derive_deterministic_seed(f"shock_evo_rng_{g_idx}", int(world_seeds[0])))
        h = model.init_hidden()
        prev_u = torch.zeros((WB, 2), device=device)
        obs = arena.current_observation(noise_scale=0.35)
        with torch.no_grad():
            for _ in range(90):
                h = model.encode_and_step_rnn(obs, prev_u, h, use_plasticity=False)
                u = model.select_action(obs, h, cfg.motor_cost_coeff, 0.08, pol_rng, use_plasticity=False)
                out = arena.step_macro(u, substeps=2, noise_scale=0.35)
                obs = out["obs"]
                prev_u = u

        # Per-world tournament selection & aligned recombination
        next_g_list: list[DevelopmentalGenomeBatch] = []
        next_m_list: list[SensoryMorphologyBatch] = []
        sub_tmpl = BatchedSensorimotorWorldModel(B, obs_dim, cfg.num_angular_sectors, cfg.spectral_bands, seed=1, device=device)
        for w_i, s in enumerate(world_seeds):
            st, en = w_i * B, (w_i + 1) * B
            e_w = arena.energy[st:en]
            al_w = e_w > 1e-6
            sel_rng = torch.Generator(device="cpu").manual_seed(derive_deterministic_seed(f"sh_sel_{g_idx}", s))
            p1, p2, _ = select_parents_metabolic_tournament(e_w, al_w, cfg, sel_rng)
            gw_sub = _slice_genome(curr_genomes, st, en)
            mw_sub = _slice_morph(curr_morph, st, en)
            compile_genomes_to_world_model(gw_sub, sub_tmpl)
            cg, _, cm = reproduce_next_generation(
                gw_sub, sub_tmpl, mw_sub, p1, p2, mode="aligned", cfg=cfg,
                gen_seed=derive_deterministic_seed(f"sh_rep_{g_idx}", s),
            )
            next_g_list.append(cg)
            next_m_list.append(cm)
        curr_genomes = _stack_genomes(next_g_list)
        curr_morph = _concat_world_morphologies(next_m_list)
        compile_genomes_to_world_model(curr_genomes, model)

    # Evaluate the evolved cohort when born into `A6_no_shock` (ancestral Regime A) vs.
    # `with_regime_shock` (new Regime B from birth `shock_tick = 0`), measuring mature second-half foraging!
    out_conditions: dict[str, dict[str, object]] = {}
    eval_window_start = test_macro_steps // 2
    plast_chunk = 2

    for cond_label, shock_flag in [("A6_no_shock", False), ("with_regime_shock", True)]:
        cond_res: dict[str, list[float]] = {}
        for agent_label, plast_flag in [("innate_only_no_plasticity", False), ("plastic_level1_enabled", True)]:
            eval_net = copy.deepcopy(model)
            eval_net.reset_lifetime_plasticity()
            test_arena = PureCudaRegimeShockArena(
                batch_size=WB,
                cfg=cfg,
                morphology=curr_morph,
                seed=derive_deterministic_seed("shock_holdout_test", int(world_seeds[0])),
                device=device,
                enable_shock=shock_flag,
                shock_tick=0,
            )
            opt = torch.optim.Adam(eval_net.parameters(), lr=0.014, weight_decay=2e-4) if plast_flag else None
            rng_p = torch.Generator(device=device).manual_seed(derive_deterministic_seed("sh_pol", int(world_seeds[0])))

            h = eval_net.init_hidden()
            prev_u = torch.zeros((WB, 2), device=device)
            obs = test_arena.current_observation(noise_scale=0.35)
            post_intake = torch.zeros(WB, device=device)
            loss_acc = torch.tensor(0.0, device=device)

            for step_k in range(test_macro_steps):
                if plast_flag:
                    exp_r = max(0.06, 0.60 - 0.54 * (step_k / max(1, eval_window_start)))
                    h = eval_net.encode_and_step_rnn(obs, prev_u, h, use_plasticity=True)
                    u = eval_net.select_action(obs, h.detach(), cfg.motor_cost_coeff, exp_r, rng_p, use_plasticity=True)
                    po, pv = eval_net.predict_next(obs, h, u, use_plasticity=True)
                    out = test_arena.step_macro(u, substeps=2, noise_scale=0.35)
                    loss_acc = loss_acc + 0.40 * (po - out["obs"]).pow(2).sum() + 12.0 * (pv - out["intake"]).pow(2).sum()
                    if (step_k + 1) % plast_chunk == 0 or (step_k + 1) == test_macro_steps:
                        assert opt is not None
                        opt.zero_grad()
                        (loss_acc / float(plast_chunk)).backward()
                        _clip_per_organism_grads(eval_net, 1.5)
                        opt.step()
                        h = h.detach()
                        loss_acc = torch.tensor(0.0, device=device)
                else:
                    exp_r = 0.06
                    with torch.no_grad():
                        h = eval_net.encode_and_step_rnn(obs, prev_u, h, use_plasticity=False)
                        u = eval_net.select_action(obs, h, cfg.motor_cost_coeff, exp_r, rng_p, use_plasticity=False)
                        out = test_arena.step_macro(u, substeps=2, noise_scale=0.35)

                if step_k >= eval_window_start:
                    post_intake = post_intake + out["intake"]
                obs = out["obs"]
                prev_u = u

            w_means = post_intake.reshape(W, B).mean(dim=1).cpu().numpy()
            cond_res[agent_label] = [round(float(x), 4) for x in w_means.tolist()]

        diff = np.asarray(cond_res["plastic_level1_enabled"]) - np.asarray(cond_res["innate_only_no_plasticity"])
        p_val = float(stats.wilcoxon(diff).pvalue) if W >= 5 and np.any(np.abs(diff) > 1e-9) else 1.0
        out_conditions[cond_label] = {
            "innate_only_post_shock_mean": round(float(np.mean(cond_res["innate_only_no_plasticity"])), 4),
            "plastic_post_shock_mean": round(float(np.mean(cond_res["plastic_level1_enabled"])), 4),
            "plasticity_advantage_mean": round(float(np.mean(diff)), 4),
            "wilcoxon_two_sided_p": round(p_val, 6),
            "power_80pct": compute_paired_power_sample_size(diff) if W >= 3 else {},
            "per_world": cond_res,
        }

    return out_conditions


# ==============================================================================
# 3. Orthogonal Single-Factor Ablation: Red-Queen Pathogens (`A5_no_pathogen` vs Pathogen)
# ==============================================================================


def run_red_queen_pathogen_single_factor_ablation(
    world_seeds: list[int] | tuple[int, ...],
    batch_per_world: int = 24,
    num_generations: int = 9,
    life_macro_steps: int = 90,
    cfg: SensoriumConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, object]:
    """Compares Monoclonal Asexual Evolution (`A2_asexual`) vs. Activation-Aligned Sexual
    Recombination (`A3_aligned`) under orthogonal `A5_no_pathogen` vs. `with_red_queen_pathogen`."""
    cfg = cfg or SensoriumConfig(enable_level2_evolution=True)
    device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))

    W = len(world_seeds)
    B = batch_per_world
    WB = W * B
    obs_dim = cfg.num_angular_sectors * cfg.spectral_bands + 5

    g0_morphs = [sample_species_sensory_morphologies(B, cfg, seed=s, device=device) for s in world_seeds]
    sub_tmpl = BatchedSensorimotorWorldModel(B, obs_dim, cfg.num_angular_sectors, cfg.spectral_bands, seed=1, device=device)
    g0_genomes_list = [sample_initial_genomes(B, copy.deepcopy(sub_tmpl), seed=s) for s in world_seeds]

    fields = [
        "cone_w", "cone_b", "rnn_in_w", "rnn_rec_w", "rnn_act_w", "rnn_b",
        "fwd_cone_gain", "fwd_rms_gain", "val_cone_drive", "val_mode_drive", "log_lr",
    ]

    def _stack_g(gl: list[DevelopmentalGenomeBatch]) -> DevelopmentalGenomeBatch:
        return DevelopmentalGenomeBatch(**{f: torch.cat([getattr(g, f) for g in gl], dim=0) for f in fields})

    def _slice_g(gb: DevelopmentalGenomeBatch, st: int, en: int) -> DevelopmentalGenomeBatch:
        return DevelopmentalGenomeBatch(**{f: getattr(gb, f)[st:en] for f in fields})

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

    out_ablation: dict[str, object] = {}

    for env_label, use_pathogen in [("A5_no_pathogen", False), ("with_red_queen_pathogen", True)]:
        arm_metrics: dict[str, dict[str, object]] = {}

        for rec_label, rec_mode in [("A2_asexual", "asexual"), ("A3_aligned", "aligned_mendelian")]:
            curr_genomes = _stack_g([copy.deepcopy(g) for g in g0_genomes_list])
            curr_morph = _concat_world_morphologies([copy.deepcopy(m) for m in g0_morphs])
            model = BatchedSensorimotorWorldModel(WB, obs_dim, cfg.num_angular_sectors, cfg.spectral_bands, seed=7, device=device)
            compile_genomes_to_world_model(curr_genomes, model)

            pathogen = RedQueenPathogenEngine(num_worlds=W, device=device) if use_pathogen else None
            last_net_energy = np.zeros(W, dtype=np.float64)
            last_diversity = np.zeros(W, dtype=np.float64)
            last_path_drain = np.zeros(W, dtype=np.float64)

            for g_idx in range(num_generations):
                arena = PureCudaRegimeShockArena(
                    batch_size=WB,
                    cfg=cfg,
                    morphology=curr_morph,
                    seed=derive_deterministic_seed(f"rq_arena_{g_idx}", int(world_seeds[0])),
                    device=device,
                    enable_shock=False,
                )
                rng_p = torch.Generator(device=device).manual_seed(derive_deterministic_seed(f"rq_pol_{g_idx}", int(world_seeds[0])))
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

                    pheno = extract_gauge_invariant_phenotype(model).reshape(W, B, -1)  # [W, B, 16]
                    # Pairwise functional phenotypic diversity per world [W]
                    p_diff = (pheno.unsqueeze(2) - pheno.unsqueeze(1)).pow(2).sum(dim=-1).sqrt()
                    div_w = p_diff.mean(dim=(1, 2)).cpu().numpy()

                    alive_wb = (arena.energy > 1e-6).reshape(W, B)
                    if use_pathogen:
                        assert pathogen is not None
                        p_drain = pathogen.evaluate_and_coevolve(pheno, alive_wb)  # [W, B]
                        arena.energy = (arena.energy - p_drain.reshape(WB)).clamp(min=0.0)
                        drain_w = p_drain.mean(dim=1).cpu().numpy()
                    else:
                        drain_w = np.zeros(W, dtype=np.float64)

                    e_wb = arena.energy.reshape(W, B)
                    last_net_energy = e_wb.mean(dim=1).cpu().numpy()
                    last_diversity = div_w
                    last_path_drain = drain_w

                if g_idx + 1 < num_generations:
                    next_gl: list[DevelopmentalGenomeBatch] = []
                    next_ml: list[SensoryMorphologyBatch] = []
                    # Matched mutation_std = 0.075 across both asexual and sexual arms (zero hyperparameter confound!)
                    mut_std = 0.075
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
                        compile_genomes_to_world_model(gw_s, sub_tmpl)
                        cg, _, cm = reproduce_next_generation(
                            gw_s, sub_tmpl, mw_s, p1, p2,
                            mode=rec_mode,  # type: ignore[arg-type]
                            cfg=cfg,
                            gen_seed=derive_deterministic_seed(f"rq_rep_{rec_label}_{g_idx}", s),
                            mutation_std=mut_std,
                        )
                        next_gl.append(cg)
                        next_ml.append(cm)
                    curr_genomes = _stack_g(next_gl)
                    curr_morph = _concat_world_morphologies(next_ml)
                    compile_genomes_to_world_model(curr_genomes, model)

            arm_metrics[rec_label] = {
                "final_mean_energy": round(float(np.mean(last_net_energy)), 4),
                "final_phenotypic_diversity": round(float(np.mean(last_diversity)), 4),
                "final_mean_pathogen_drain": round(float(np.mean(last_path_drain)), 4),
                "per_world_final_energy": [round(float(x), 4) for x in last_net_energy.tolist()],
                "per_world_diversity": [round(float(x), 4) for x in last_diversity.tolist()],
                "per_world_pathogen_drain": [round(float(x), 4) for x in last_path_drain.tolist()],
            }

        diff_e = np.asarray(arm_metrics["A3_aligned"]["per_world_final_energy"]) - np.asarray(
            arm_metrics["A2_asexual"]["per_world_final_energy"]
        )
        p_val = float(stats.wilcoxon(diff_e).pvalue) if W >= 5 and np.any(np.abs(diff_e) > 1e-9) else 1.0
        out_ablation[env_label] = {
            "arms": arm_metrics,
            "sexual_vs_asexual_energy_diff_mean": round(float(np.mean(diff_e)), 4),
            "wilcoxon_two_sided_p": round(p_val, 6),
            "power_80pct": compute_paired_power_sample_size(diff_e) if W >= 3 else {},
        }

    return out_ablation
