"""Phase II — Multigenerational Level-2 Inheritance vs. Level-1 Lifetime Plasticity,
Recurrent Recombination Comparison (`A2` Asexual, `A3_mod` Whole-Module, `A3_act` Activation
Git Re-Basin, `A4_naive` Unaligned Negative Control, plus `evo_no_plasticity`), and
Pilot Statistical Power Analysis for Project Sensorium (V3).

Evaluates Capability Lineage at two strictly separated checkpoints per generation:
  1. `birth_t0`  : Zero-shot congenital competence (`fast_* == 0`, plasticity disabled).
  2. `mature_tT` : Post-calibration competence after active closed-loop lifetime adaptation.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import numpy as np
import torch
from scipy import stats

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
from ..world import BatchedSensoriumArena, SensoryMorphologyBatch
from .phase1_perception import Phase1AssayMetrics, _clip_per_organism_grads, _step_macro, evaluate_frozen_cohort

Phase2ArmName = str

PHASE2_ARM_SPECS: dict[str, tuple[bool, RecombinationMode]] = {
    "evo_no_plasticity": (False, "aligned"),
    "A2_asexual": (True, "asexual"),
    "A3_modular": (True, "modular"),
    "A3_aligned": (True, "aligned"),
    "A4_naive": (True, "naive"),
}


@dataclass
class DualCheckpointMetrics:
    """Standardized out-of-distribution assay metrics at Birth (t = 0) and Maturity (t = T)."""

    birth_t0: Phase1AssayMetrics
    mature_tT: Phase1AssayMetrics


@dataclass
class Phase2ArmResult:
    """Complete evolutionary trajectory and dual-checkpoint evaluation for one Phase-II arm."""

    arm_name: str
    enable_plasticity: bool
    recombination_mode: str
    g0_eval: DualCheckpointMetrics
    g_final_eval: DualCheckpointMetrics
    generation_mean_energy: list[float]
    generation_survival_rate: list[float]
    generation_viability_rate: list[float]

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "arm_name": self.arm_name,
            "enable_plasticity": self.enable_plasticity,
            "recombination_mode": self.recombination_mode,
            "g0_birth_net_intake": self.g0_eval.birth_t0.foraging_net_intake,
            "g0_mature_net_intake": self.g0_eval.mature_tT.foraging_net_intake,
            "g_final_birth_cf_mse": self.g_final_eval.birth_t0.intervention_action_mse,
            "g_final_birth_mirror_acc": self.g_final_eval.birth_t0.mirror_self_accuracy,
            "g_final_birth_precision": self.g_final_eval.birth_t0.foraging_food_precision,
            "g_final_birth_net_intake": self.g_final_eval.birth_t0.foraging_net_intake,
            "g_final_mature_cf_mse": self.g_final_eval.mature_tT.intervention_action_mse,
            "g_final_mature_valence_corr": self.g_final_eval.mature_tT.valence_prediction_corr,
            "g_final_mature_mirror_acc": self.g_final_eval.mature_tT.mirror_self_accuracy,
            "g_final_mature_precision": self.g_final_eval.mature_tT.foraging_food_precision,
            "g_final_mature_net_intake": self.g_final_eval.mature_tT.foraging_net_intake,
            "generation_mean_energy": self.generation_mean_energy,
            "generation_survival_rate": self.generation_survival_rate,
            "generation_viability_rate": self.generation_viability_rate,
        }


def _apply_meta_plastic_lr_scaling(model: BatchedSensorimotorWorldModel, base_lr: float = 0.0035) -> None:
    """Scales each organism's `fast_*` parameter gradients by its evolved module learning-rate multiplier."""
    mult = (model.innate_log_lr.exp() / base_lr).clamp(0.25, 2.40)  # [B, 4]
    group_map = [
        (0, (model.fast_cone_w, model.fast_cone_b)),
        (
            1,
            (
                model.fast_enc_w,
                model.fast_enc_b,
                model.fast_gru_ih_w,
                model.fast_gru_hh_w,
                model.fast_gru_b,
                model.fast_hproj_w,
                model.fast_hproj_b,
            ),
        ),
        (2, (model.fast_fwd_w, model.fast_fwd_b)),
        (3, (model.fast_val_w, model.fast_val_b)),
    ]
    B = model.B
    for g_idx, params in group_map:
        g_scale = mult[:, g_idx]  # [B]
        for p in params:
            if p.grad is not None:
                view_shape = [B] + [1] * (p.grad.dim() - 1)
                p.grad.mul_(g_scale.view(*view_shape))


def run_cohort_lifetime(
    model: BatchedSensorimotorWorldModel,
    morph: SensoryMorphologyBatch,
    cfg: SensoriumConfig,
    arena_seed: int,
    life_macro_steps: int = 120,
    enable_plasticity: bool = True,
    enforce_mortality: bool = True,
    chunk_len: int = 8,
    base_lr: float = 0.0035,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulates one full lifetime of B organisms under the exact Metabolic Energy Budget,
    enforcing mortality (`energy <= 0`) and charging metabolic plasticity dissipation."""
    dev = model.device
    B = model.B
    model.reset_lifetime_plasticity()

    arena = BatchedSensoriumArena(
        batch_size=B,
        cfg=cfg,
        morphology=morph,
        seed=derive_deterministic_seed("life_arena", arena_seed),
        device=dev,
        num_sources=5,
        num_sinks=5,
    )

    opt = (
        torch.optim.Adam(model.parameters(), lr=base_lr, weight_decay=1.2e-2)
        if enable_plasticity
        else None
    )

    act_rng = torch.Generator(device="cpu")
    act_rng.manual_seed(derive_deterministic_seed("life_explore", arena_seed))

    h = model.init_hidden()
    prev_u = torch.zeros(B, 2, device=dev)
    obs = arena.current_observation()
    alive = torch.ones(B, dtype=torch.bool, device=dev)
    loss_acc = torch.tensor(0.0, device=dev)

    for step_idx in range(life_macro_steps):
        if enable_plasticity:
            exp_rate = max(0.06, 0.50 - 0.44 * (step_idx / max(1, 0.65 * life_macro_steps)))
        else:
            exp_rate = 0.08

        h = model.encode_and_step_rnn(obs, prev_u, h, use_plasticity=enable_plasticity)
        u_raw = model.select_action(
            obs,
            h.detach(),
            motor_cost_coeff=cfg.motor_cost_coeff,
            exploration_rate=exp_rate,
            rng=act_rng,
            use_plasticity=enable_plasticity,
        )
        # Dead organisms cannot exert motor thrust
        u = torch.where(alive.unsqueeze(-1), u_raw, torch.zeros_like(u_raw))

        if enable_plasticity:
            pred_obs, pred_val = model.predict_next(obs, h, u, use_plasticity=True)
            out = _step_macro(arena, u, substeps=2, noise_scale=0.40)
            next_obs = out["obs"]
            intake = out["intake"]

            alive_f = alive.float()
            obs_err = 0.40 * ((pred_obs - next_obs).pow(2).sum(dim=-1) * alive_f).sum()
            val_err = 12.0 * ((pred_val - intake).pow(2) * alive_f).sum()
            loss_acc = loss_acc + obs_err + val_err

            # Predictive-coding metabolic surprise dissipation (unpredicted sensory input incurs spiking cost)
            with torch.no_grad():
                surprise_mse = (pred_obs.detach() - next_obs).pow(2).mean(dim=-1)
                arena.energy = (arena.energy - 0.015 * surprise_mse * alive_f).clamp(min=0.0)

            if (step_idx + 1) % chunk_len == 0 or (step_idx + 1) == life_macro_steps:
                assert opt is not None
                with torch.no_grad():
                    snap = [p.detach().clone() for p in model.parameters()]

                opt.zero_grad()
                (loss_acc / chunk_len).backward()
                _clip_per_organism_grads(model, max_norm=1.5)
                _apply_meta_plastic_lr_scaling(model, base_lr=base_lr)
                opt.step()

                # Deduct metabolic synaptic plasticity cost from alive organisms
                with torch.no_grad():
                    delta_sq = torch.zeros(B, device=dev)
                    for p_new, p_old in zip(model.parameters(), snap):
                        if not alive.all():
                            view_shape = [B] + [1] * (p_new.dim() - 1)
                            p_new.copy_(torch.where(alive.view(*view_shape), p_new, p_old))
                        delta_sq = delta_sq + (p_new - p_old).reshape(B, -1).pow(2).sum(dim=-1)
                    plast_cost = cfg.plasticity_cost_coeff * delta_sq
                    arena.energy = (arena.energy - plast_cost).clamp(min=0.0)

                h = h.detach()
                loss_acc = torch.tensor(0.0, device=dev)
        else:
            with torch.no_grad():
                pred_obs_np, _ = model.predict_next(obs, h, u, use_plasticity=False)
                out = _step_macro(arena, u, substeps=2, noise_scale=0.40)
                next_obs = out["obs"]
                surprise_mse = (pred_obs_np - next_obs).pow(2).mean(dim=-1)
                arena.energy = (arena.energy - 0.015 * surprise_mse * alive.float()).clamp(min=0.0)

        # Enforce irreversible mortality when metabolic energy hits 0 (active during ecological selection)
        if enforce_mortality:
            with torch.no_grad():
                newly_dead = arena.energy <= 1e-7
                alive = alive & (~newly_dead)
                arena.energy = torch.where(alive, arena.energy, torch.zeros_like(arena.energy))

        obs = next_obs
        prev_u = u

    return arena.energy.detach().clone(), alive.detach().clone()


def evaluate_dual_checkpoints(
    genomes: DevelopmentalGenomeBatch,
    template_model: BatchedSensorimotorWorldModel,
    eval_morph: SensoryMorphologyBatch,
    cfg: SensoriumConfig,
    eval_seed: int,
    enable_plasticity: bool,
    cal_macro_steps: int = 160,
) -> DualCheckpointMetrics:
    """Evaluates a cohort on standardized held-out assays at BOTH:
      1. `birth_t0`  (zero-shot innate network, fast_* == 0)
      2. `mature_tT` (post-calibration mature network after `cal_macro_steps` of active experience)
    """
    eval_net = copy.deepcopy(template_model)
    compile_genomes_to_world_model(genomes, eval_net)

    # Checkpoint 1: Zero-Shot Congenital Competence at Birth (t = 0)
    birth_metrics = evaluate_frozen_cohort(
        eval_net,
        eval_morph,
        cfg,
        eval_seed=eval_seed,
        use_plasticity=False,
    )

    if not enable_plasticity:
        return DualCheckpointMetrics(birth_t0=birth_metrics, mature_tT=birth_metrics)

    # Checkpoint 2: Active Lifetime Sensorimotor Calibration on a disjoint calibration arena -> Evaluated on eval_seed
    cal_seed = derive_deterministic_seed("dual_cal_arena", eval_seed)
    run_cohort_lifetime(
        eval_net,
        eval_morph,
        cfg,
        arena_seed=cal_seed,
        life_macro_steps=cal_macro_steps,
        enable_plasticity=True,
        enforce_mortality=False,
    )
    mature_metrics = evaluate_frozen_cohort(
        eval_net,
        eval_morph,
        cfg,
        eval_seed=eval_seed,
        use_plasticity=True,
    )
    return DualCheckpointMetrics(birth_t0=birth_metrics, mature_tT=mature_metrics)


def run_phase2_evolution_experiment(
    seed: int,
    batch_size: int = 32,
    num_generations: int = 10,
    life_macro_steps: int = 120,
    cal_macro_steps: int = 160,
    mutation_std: float = 0.09,
    arms: tuple[str, ...] = tuple(PHASE2_ARM_SPECS.keys()),
    cfg: SensoriumConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, Phase2ArmResult]:
    """Runs all Phase-II arms starting from identical G0 founders across `num_generations`."""
    cfg = cfg or SensoriumConfig(enable_level2_evolution=True)
    device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))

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
    g0_genomes = sample_initial_genomes(batch_size, base_model, seed=seed, num_modes=6)
    compile_genomes_to_world_model(g0_genomes, base_model)

    # Standardized held-out test morphologies & evaluation seed shared identically across all arms & generations
    eval_seed = derive_deterministic_seed("phase2_holdout", seed)
    eval_morph = sample_species_sensory_morphologies(batch_size, cfg, seed=eval_seed, device=device)

    # Cache G0 dual evaluation (shared founders for plastic vs non-plastic arms)
    g0_eval_plastic = evaluate_dual_checkpoints(
        g0_genomes,
        base_model,
        eval_morph,
        cfg,
        eval_seed=eval_seed,
        enable_plasticity=True,
        cal_macro_steps=cal_macro_steps,
    )
    g0_eval_noplast = DualCheckpointMetrics(
        birth_t0=g0_eval_plastic.birth_t0,
        mature_tT=g0_eval_plastic.birth_t0,
    )

    results: dict[str, Phase2ArmResult] = {}

    for arm_name in arms:
        enable_plast, rec_mode = PHASE2_ARM_SPECS[arm_name]
        curr_genomes = copy.deepcopy(g0_genomes)
        curr_model = copy.deepcopy(base_model)
        curr_morph = copy.deepcopy(g0_morph)

        mean_energies: list[float] = []
        surv_rates: list[float] = []
        viab_rates: list[float] = []

        for gen_idx in range(num_generations):
            gen_arena_seed = derive_deterministic_seed(f"gen_arena_{gen_idx}", seed)
            term_energy, alive_mask = run_cohort_lifetime(
                curr_model,
                curr_morph,
                cfg,
                arena_seed=gen_arena_seed,
                life_macro_steps=life_macro_steps,
                enable_plasticity=enable_plast,
            )

            sel_rng = torch.Generator(device="cpu")
            sel_rng.manual_seed(derive_deterministic_seed(f"sel_{arm_name}_{gen_idx}", seed))
            p1_idx, p2_idx, gen_stats = select_parents_metabolic_tournament(
                term_energy, alive_mask, cfg, sel_rng
            )

            mean_energies.append(gen_stats["mean_terminal_energy"])
            surv_rates.append(gen_stats["survival_rate"])
            viab_rates.append(gen_stats["reproductive_viability_rate"])

            if gen_idx + 1 < num_generations:
                repro_seed = derive_deterministic_seed(f"repro_gen_{gen_idx}", seed)
                curr_genomes, curr_model, curr_morph = reproduce_next_generation(
                    curr_genomes,
                    curr_model,
                    curr_morph,
                    p1_idx,
                    p2_idx,
                    mode=rec_mode,
                    cfg=cfg,
                    gen_seed=repro_seed,
                    mutation_std=mutation_std,
                )

        g_final_eval = evaluate_dual_checkpoints(
            curr_genomes,
            curr_model,
            eval_morph,
            cfg,
            eval_seed=eval_seed,
            enable_plasticity=enable_plast,
            cal_macro_steps=cal_macro_steps,
        )

        results[arm_name] = Phase2ArmResult(
            arm_name=arm_name,
            enable_plasticity=enable_plast,
            recombination_mode=rec_mode,
            g0_eval=g0_eval_plastic if enable_plast else g0_eval_noplast,
            g_final_eval=g_final_eval,
            generation_mean_energy=mean_energies,
            generation_survival_rate=surv_rates,
            generation_viability_rate=viab_rates,
        )

    return results


def compute_paired_power_sample_size(
    paired_diffs: list[float] | np.ndarray,
    alpha: float = 0.05,
    target_power: float = 0.80,
    min_k: int = 5,
    max_k: int = 200,
) -> dict[str, float | int]:
    """Computes empirical paired Cohen's d_z and solves the exact two-sided non-central Student-t
    power equation for minimum confirmatory world sample size k achieving >= `target_power`."""
    arr = np.asarray(paired_diffs, dtype=np.float64)
    if arr.size < 3:
        raise ValueError("Need at least 3 pilot seeds to estimate paired variance.")

    mean_diff = float(np.mean(arr))
    std_diff = float(np.std(arr, ddof=1))
    if std_diff < 1e-12:
        dz = float("inf") if abs(mean_diff) > 0 else 0.0
    else:
        dz = abs(mean_diff) / std_diff

    if dz == 0.0:
        return {"mean_diff": 0.0, "std_diff": round(std_diff, 6), "cohens_dz": 0.0, "required_k_80pct": max_k}
    if np.isinf(dz):
        return {"mean_diff": round(mean_diff, 6), "std_diff": 0.0, "cohens_dz": 999.0, "required_k_80pct": min_k}

    req_k = max_k
    for k in range(min_k, max_k + 1):
        df = k - 1
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
        ncp = dz * np.sqrt(k)
        # Exact two-sided power under non-central t(df, ncp)
        power = float((1.0 - stats.nct.cdf(t_crit, df, ncp)) + stats.nct.cdf(-t_crit, df, ncp))
        if power >= target_power:
            req_k = k
            break

    return {
        "mean_diff": round(mean_diff, 6),
        "std_diff": round(std_diff, 6),
        "cohens_dz": round(float(dz), 4),
        "required_k_80pct": int(req_k),
    }
