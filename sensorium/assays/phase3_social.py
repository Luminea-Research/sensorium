"""Phase III — Multi-World Vectorized Social Epistemic Vigilance, Voluntary Complementary
Foraging (Zero Forced Locks), and Tripartite (`A-D-C`) vs. Consequence-Only (`C`-only) Ablation.

Executes all `W` worlds simultaneously in a single pure-CUDA tensor batch (`[W, N, ...]`)
on the local GPU, testing four matched `M3` social architectures starting from identical
calibrated `M1 + M2` individual sensorimotor world models:
  1. `no_social`        (`A7_no_social`)
  2. `credulous`        (Naive unfiltered social trust)
  3. `consequence_only` (Flat 1D outcome-only partner trust `C`-only)
  4. `tripartite_adc`   (Three-factor `A + D + C` epistemic attribution)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from ..config import SensoriumConfig, derive_deterministic_seed
from ..neural import BatchedSensorimotorWorldModel
from ..social import (
    SOCIAL_MODES,
    BatchedSocialEpistemicModule,
    MultiWorldMorphology,
    MultiWorldSocialArena,
    SocialMode,
    sample_multiworld_morphologies,
)
from ..world import BatchedSensoriumArena, SensoryMorphologyBatch
from .phase1_perception import _clip_per_organism_grads, _step_macro


@dataclass
class Phase3ArmMetrics:
    """Aggregated and per-world social foraging & epistemic attribution metrics across W worlds."""

    mode: str
    mean_net_intake: float
    std_net_intake: float
    mean_food_precision: float
    mean_toxin_hits_per_agent: float
    mean_trust_honest: float
    mean_trust_deceptive: float
    mean_trust_gap: float
    per_world_net_intake: list[float]
    per_world_food_precision: list[float]
    per_world_toxin_hits: list[float]
    per_world_trust_honest: list[float]
    per_world_trust_deceptive: list[float]
    per_world_trust_gap: list[float]


def _flatten_focal_morphology(
    mw_morph: MultiWorldMorphology,
    num_focal: int,
    device: torch.device,
) -> SensoryMorphologyBatch:
    """Extracts `[W * Nf, ...]` focal morphologies for parallel individual sensorimotor calibration."""
    W = mw_morph.alpha.shape[0]
    WNf = W * num_focal
    S = mw_morph.distortion_mat.shape[-1]
    return SensoryMorphologyBatch(
        alpha=mw_morph.alpha[:, :num_focal].reshape(WNf),
        sense_range=mw_morph.sense_range[:, :num_focal].reshape(WNf),
        spectral_noise_std=mw_morph.spectral_noise_std[:, :num_focal].reshape(WNf),
        heading_offset_rad=mw_morph.heading_offset_rad[:, :num_focal].reshape(WNf),
        distortion_mat=mw_morph.distortion_mat[:, :num_focal].reshape(WNf, S, S),
        receptor_bias=mw_morph.receptor_bias[:, :num_focal].reshape(WNf, S),
        latency_ticks=torch.zeros(WNf, dtype=torch.long, device=device),
    )


def calibrate_multiworld_focal_models(
    mw_morph: MultiWorldMorphology,
    num_focal: int,
    cfg: SensoriumConfig,
    base_seed: int,
    device: torch.device,
    cal_macro_steps: int = 200,
    lr: float = 0.006,
) -> tuple[BatchedSensorimotorWorldModel, torch.Tensor]:
    """Calibrates all `W * Nf` focal organisms' individual `M1 + M2` sensorimotor world models
    simultaneously in one batched GPU tensor pass and records each organism's self-experienced
    mean active-sector receptor template `[WNf, S]` (zero external oracle!)."""
    focal_morph = _flatten_focal_morphology(mw_morph, num_focal, device)
    WNf = focal_morph.alpha.shape[0]

    cal_arena = BatchedSensoriumArena(
        batch_size=WNf,
        cfg=cfg,
        morphology=focal_morph,
        seed=derive_deterministic_seed("phase3_precal_arena", base_seed),
        device=device,
        num_sources=5,
        num_sinks=5,
    )
    model = BatchedSensorimotorWorldModel(
        batch_size=WNf,
        obs_dim=cal_arena.obs_dim,
        num_sectors=cfg.num_angular_sectors,
        spectral_bands=cfg.spectral_bands,
        seed=derive_deterministic_seed("phase3_precal_net", base_seed),
        device=device,
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=8e-4)
    act_rng = torch.Generator(device="cpu")
    act_rng.manual_seed(derive_deterministic_seed("phase3_precal_exp", base_seed))

    h = model.init_hidden()
    prev_u = torch.zeros(WNf, 2, device=device)
    obs = cal_arena.current_observation()
    loss_acc = torch.tensor(0.0, device=device)
    chunk_len = 8
    K, S = cfg.num_angular_sectors, cfg.spectral_bands
    retinal_sum = torch.zeros((WNf, S), dtype=torch.float32, device=device)
    retinal_cnt = torch.full((WNf, 1), 1e-5, dtype=torch.float32, device=device)

    for step_idx in range(cal_macro_steps):
        with torch.no_grad():
            ext_sec = obs[:, : K * S].reshape(WNf, K, S)
            sec_mag = ext_sec.norm(dim=-1, keepdim=True)  # [WNf, K, 1]
            active_w = (sec_mag > 0.20).float()
            retinal_sum = retinal_sum + (ext_sec * active_w).sum(dim=1)
            retinal_cnt = retinal_cnt + active_w.sum(dim=1)
        exp_rate = max(0.15, 0.75 - 0.60 * (step_idx / max(1, cal_macro_steps)))
        h = model.encode_and_step_rnn(obs, prev_u, h, use_plasticity=True)
        u = model.select_action(
            obs,
            h.detach(),
            motor_cost_coeff=cfg.motor_cost_coeff,
            exploration_rate=exp_rate,
            rng=act_rng,
            use_plasticity=True,
        )
        pred_obs, pred_val = model.predict_next(obs, h, u, use_plasticity=True)
        out = _step_macro(cal_arena, u, substeps=3, noise_scale=0.50)

        obs_err = 0.40 * (pred_obs - out["obs"]).pow(2).sum()
        val_err = 12.0 * (pred_val - out["intake"]).pow(2).sum()
        loss_acc = loss_acc + obs_err + val_err

        if (step_idx + 1) % chunk_len == 0 or (step_idx + 1) == cal_macro_steps:
            opt.zero_grad()
            (loss_acc / chunk_len).backward()
            _clip_per_organism_grads(model, max_norm=1.5)
            opt.step()
            h = h.detach()
            loss_acc = torch.tensor(0.0, device=device)

        obs = out["obs"]
        prev_u = u

    retinal_template = 0.65 * (retinal_sum / retinal_cnt)
    return model, retinal_template


def run_phase3_multiworld_experiment(
    world_seeds: list[int] | tuple[int, ...],
    num_focal: int = 16,
    num_honest_peers: int = 5,
    num_deceptive_peers: int = 5,
    num_babbler_peers: int = 2,
    cal_macro_steps: int = 200,
    social_macro_steps: int = 160,
    modes: tuple[SocialMode, ...] = SOCIAL_MODES,
    cfg: SensoriumConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, Phase3ArmMetrics]:
    """Executes all `W = len(world_seeds)` worlds simultaneously in parallel on CUDA across all
    specified `M3` social cognition arms, returning paired per-world metrics."""
    cfg = cfg or SensoriumConfig(enable_level3_social=True)
    device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))

    W = len(world_seeds)
    N_tot = num_focal + num_honest_peers + num_deceptive_peers + num_babbler_peers
    base_seed = int(world_seeds[0]) * 31 + W

    mw_morph = sample_multiworld_morphologies(W, N_tot, cfg, world_seeds, device=device)
    calibrated_base, retinal_tmpl = calibrate_multiworld_focal_models(
        mw_morph,
        num_focal=num_focal,
        cfg=cfg,
        base_seed=base_seed,
        device=device,
        cal_macro_steps=cal_macro_steps,
    )

    results: dict[str, Phase3ArmMetrics] = {}
    WNf = W * num_focal

    for mode in modes:
        with torch.no_grad():
            focal_model = copy.deepcopy(calibrated_base)
            # All 4 arms experience the exact same shared social arena initialization & RNG stream!
            arena = MultiWorldSocialArena(
                num_worlds=W,
                num_focal=num_focal,
                num_honest_peers=num_honest_peers,
                num_deceptive_peers=num_deceptive_peers,
                num_babbler_peers=num_babbler_peers,
                cfg=cfg,
                morphology=mw_morph,
                base_seed=derive_deterministic_seed("social_eval_world", base_seed),
                device=device,
                num_sources=3,
                num_sinks=6,
            )
            m3 = BatchedSocialEpistemicModule(
                num_worlds=W,
                num_focal=num_focal,
                num_total_agents=N_tot,
                num_sectors=cfg.num_angular_sectors,
                spectral_bands=cfg.spectral_bands,
                mode=mode,
                device=device,
            )
            m3.retinal_template = retinal_tmpl

            pol_rng = torch.Generator(device=device)
            pol_rng.manual_seed(derive_deterministic_seed("social_focal_explore", base_seed))

            h = focal_model.init_hidden()
            prev_u = torch.zeros((WNf, 2), dtype=torch.float32, device=device)
            obs_all = arena.compute_observations(noise_scale=0.45)  # [W, N, obs_dim]

            cum_intake_focal = torch.zeros((W, num_focal), dtype=torch.float32, device=device)
            cum_food_hits = torch.zeros((W, num_focal), dtype=torch.long, device=device)
            cum_toxin_hits = torch.zeros((W, num_focal), dtype=torch.long, device=device)

            zero_focal_u = torch.zeros((W, num_focal, 2), dtype=torch.float32, device=device)

            for _ in range(social_macro_steps):
                obs_focal = obs_all[:, :num_focal, :].reshape(WNf, arena.obs_dim)
                h = focal_model.encode_and_step_rnn(obs_focal, prev_u, h, use_plasticity=True)

                # Query current ecological peer actions, signals & kinematics once per macro-step
                peer_and_zero, packets = arena.generate_peer_actions_and_signals(zero_focal_u)

                u_focal = m3.select_socially_informed_actions(
                    obs_focal,
                    h,
                    focal_model,
                    packets,
                    motor_cost_coeff=cfg.motor_cost_coeff,
                    exploration_rate=0.04,
                    rng=pol_rng,
                )  # [W, Nf, 2]

                all_actions = torch.cat([u_focal, peer_and_zero[:, num_focal:, :]], dim=1)
                sig_pow = packets["signal_power"]

                step_intake_f = torch.zeros((W, num_focal), dtype=torch.float32, device=device)
                last_obs = obs_all
                for _ in range(2):
                    step_out = arena.step(all_actions, signal_power=sig_pow, noise_scale=0.45)
                    step_intake_f = step_intake_f + step_out["intake"][:, :num_focal]
                    cum_food_hits = cum_food_hits + step_out["food_hits"][:, :num_focal]
                    cum_toxin_hits = cum_toxin_hits + step_out["toxin_hits"][:, :num_focal]
                    last_obs = step_out["obs"]

                cum_intake_focal = cum_intake_focal + step_intake_f
                m3.update_from_consequence(step_intake_f)

                obs_all = last_obs
                prev_u = u_focal.reshape(WNf, 2)

            # Compute per-world paired statistics [W] (single host transfer at end of entire 160-step run!)
            world_net = cum_intake_focal.mean(dim=1).cpu().numpy()  # [W]
            w_food = cum_food_hits.sum(dim=1).float().cpu().numpy()
            w_tox = cum_toxin_hits.sum(dim=1).float().cpu().numpy()
            world_prec = w_food / np.maximum(1.0, w_food + w_tox)
            world_tox_per_agent = (cum_toxin_hits.float().mean(dim=1)).cpu().numpy()

            # Partner trust attribution audit across honest vs. deceptive peer indices
            h_start = num_focal
            h_end = num_focal + num_honest_peers
            d_start = h_end
            d_end = d_start + num_deceptive_peers

            if num_honest_peers > 0:
                t_hon = m3.partner_trust_A[:, :, h_start:h_end].mean(dim=(1, 2)).cpu().numpy()
            else:
                t_hon = np.zeros(W, dtype=np.float64)

            if num_deceptive_peers > 0:
                t_dec = m3.partner_trust_A[:, :, d_start:d_end].mean(dim=(1, 2)).cpu().numpy()
            else:
                t_dec = np.zeros(W, dtype=np.float64)

            t_gap = t_hon - t_dec

            results[mode] = Phase3ArmMetrics(
                mode=mode,
                mean_net_intake=round(float(np.mean(world_net)), 4),
                std_net_intake=round(float(np.std(world_net, ddof=1 if W > 1 else 0)), 4),
                mean_food_precision=round(float(np.mean(world_prec)), 4),
                mean_toxin_hits_per_agent=round(float(np.mean(world_tox_per_agent)), 4),
                mean_trust_honest=round(float(np.mean(t_hon)), 4),
                mean_trust_deceptive=round(float(np.mean(t_dec)), 4),
                mean_trust_gap=round(float(np.mean(t_gap)), 4),
                per_world_net_intake=[round(float(x), 4) for x in world_net.tolist()],
                per_world_food_precision=[round(float(x), 4) for x in world_prec.tolist()],
                per_world_toxin_hits=[round(float(x), 4) for x in world_tox_per_agent.tolist()],
                per_world_trust_honest=[round(float(x), 4) for x in t_hon.tolist()],
                per_world_trust_deceptive=[round(float(x), 4) for x in t_dec.tolist()],
                per_world_trust_gap=[round(float(x), 4) for x in t_gap.tolist()],
            )

    return results
