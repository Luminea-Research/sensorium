"""Phase I — Individualized Imperfect Perception, Forward World-Model Calibration,
Held & Hein (1963) Active-vs.-Passive Yoked Experiment, and Mirror Self-Contingency Assay.

Compares five strictly matched conditions sharing identical congenital weights theta_0
and identical individualized imperfect sensor morphologies (D_i, b_i, alpha_i, delta_psi_i, tau_i):
  1. `untrained_innate`      : Congenital network at t = 0 (zero lifetime plasticity).
  2. `active_closed_loop`    : Active motor exploration & self-supervised efference-copy learning.
  3. `passive_yoked_gondola` : Active-limb Held & Hein (1963) yoked twin receiving 100% identical
                               sensory & metabolic streams as `active_closed_loop`, while issuing its
                               own independent motor commands u_yoked != 0 (decoupled from motion).
  4. `passive_no_motor`      : Motionless observational twin (u = 0), included to isolate the exact
                               linear-algebraic cancellation of state-only predictions in pred(u_a)-pred(u_b).
  5. `passive_alien_sensor`  : Offline action-labeled training on (o_t, u_t, o_{t+1}, intake)
                               recorded from neighbor J != i possessing different eyes D_J != D_i.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from scipy import stats

from ..config import SensoriumConfig, derive_deterministic_seed
from ..neural import BatchedSensorimotorWorldModel
from ..world import BatchedSensoriumArena, SensoryMorphologyBatch, sample_sensory_morphologies

MACRO_SUBSTEPS = 3


def _step_macro(
    arena: BatchedSensoriumArena,
    motor_cmd: torch.Tensor,
    substeps: int = MACRO_SUBSTEPS,
    noise_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Executes `substeps` continuous physics ticks for a single motor decision pulse."""
    total_intake = torch.zeros(arena.B, device=arena.device)
    total_net = torch.zeros(arena.B, device=arena.device)
    total_food_hits = torch.zeros(arena.B, dtype=torch.long, device=arena.device)
    total_toxin_hits = torch.zeros(arena.B, dtype=torch.long, device=arena.device)
    last_out: dict[str, torch.Tensor] = {}
    for _ in range(substeps):
        last_out = arena.step(motor_cmd, noise_scale=noise_scale)
        total_intake = total_intake + last_out["intake"]
        total_net = total_net + last_out["net_energy_delta"]
        total_food_hits = total_food_hits + last_out["food_hits"]
        total_toxin_hits = total_toxin_hits + last_out["toxin_hits"]
    return {
        "obs": last_out["obs"],
        "intake": total_intake,
        "food_hits": total_food_hits,
        "toxin_hits": total_toxin_hits,
        "net_energy_delta": total_net,
        "energy": last_out["energy"],
    }


def _clip_per_organism_grads(model: BatchedSensorimotorWorldModel, max_norm: float = 1.5) -> None:
    """Clips gradient L2 norm independently for each organism b in 0..B-1."""
    B = model.B
    sq_norms = torch.zeros(B, device=model.device)
    for p in model.parameters():
        if p.grad is not None:
            sq_norms = sq_norms + p.grad.reshape(B, -1).pow(2).sum(dim=-1)
    norms = sq_norms.sqrt().clamp(min=1e-8)
    scale = (max_norm / norms).clamp(max=1.0)
    for p in model.parameters():
        if p.grad is not None:
            view_shape = [B] + [1] * (p.grad.dim() - 1)
            p.grad.mul_(scale.view(*view_shape))


@dataclass
class Phase1AssayMetrics:
    """Quantitative out-of-distribution evaluation metrics for a batch of B organisms."""

    intervention_action_mse: float      # Causal prediction error of action-induced delta_obs (lower = better)
    valence_prediction_corr: float      # Correlation between predicted & true food/toxin intake (higher = better)
    mirror_self_accuracy: float         # Binary accuracy distinguishing own mirror reflection vs peer (chance = 0.50)
    foraging_food_precision: float      # Food hits / (food + toxin hits) in unseen arena (chance = 0.50)
    foraging_net_intake: float          # Mean cumulative metabolic intake in unseen arena (higher = better)
    per_organism_net_intake: list[float]
    per_organism_mirror_correct: list[float]


def evaluate_frozen_cohort(
    model: BatchedSensorimotorWorldModel,
    morph: SensoryMorphologyBatch,
    cfg: SensoriumConfig,
    eval_seed: int,
    use_plasticity: bool = True,
) -> Phase1AssayMetrics:
    """Evaluates a frozen cohort on three held-out cognitive & causal assays."""
    device = model.device
    B = model.B

    # ------------------------------------------------------------------
    # Assay 1: Counterfactual Motor-Intervention & Valence Prediction
    # ------------------------------------------------------------------
    arena_cf = BatchedSensoriumArena(
        batch_size=B,
        cfg=cfg,
        morphology=morph,
        seed=derive_deterministic_seed("assay_cf", eval_seed),
        device=device,
        num_sources=5,
        num_sinks=5,
    )
    h = model.init_hidden()
    prev_u = torch.zeros(B, 2, device=device)
    obs = arena_cf.current_observation()

    cf_rng = torch.Generator(device="cpu")
    cf_rng.manual_seed(derive_deterministic_seed("cf_actions", eval_seed))

    action_effect_sq_errs: list[torch.Tensor] = []
    pred_vals_all: list[torch.Tensor] = []
    true_vals_all: list[torch.Tensor] = []

    with torch.no_grad():
        for _ in range(45):
            h = model.encode_and_step_rnn(obs, prev_u, h, use_plasticity=use_plasticity)
            idx_a = torch.randint(0, 8, (B,), generator=cf_rng).to(device)
            idx_b = (idx_a + 4) % 8
            u_a = model.candidate_actions[idx_a]
            u_b = model.candidate_actions[idx_b]

            saved_pos = arena_cf.pos.clone()
            saved_vel = arena_cf.vel.clone()
            saved_obj = arena_cf.obj_pos.clone()
            saved_peer = arena_cf.peer_pos.clone()
            saved_pvel = arena_cf.peer_vel.clone()
            saved_buf = arena_cf._obs_buffer.clone()
            saved_tick = arena_cf.tick

            out_a = _step_macro(arena_cf, u_a, noise_scale=0.25)
            pred_obs_a, pred_val_a = model.predict_next(obs, h, u_a, use_plasticity=use_plasticity)

            arena_cf.pos.copy_(saved_pos)
            arena_cf.vel.copy_(saved_vel)
            arena_cf.obj_pos.copy_(saved_obj)
            arena_cf.peer_pos.copy_(saved_peer)
            arena_cf.peer_vel.copy_(saved_pvel)
            arena_cf._obs_buffer.copy_(saved_buf)
            arena_cf.tick = saved_tick
            out_b = _step_macro(arena_cf, u_b, noise_scale=0.25)
            pred_obs_b, pred_val_b = model.predict_next(obs, h, u_b, use_plasticity=use_plasticity)

            true_diff = out_a["obs"] - out_b["obs"]
            pred_diff = pred_obs_a - pred_obs_b
            action_effect_sq_errs.append((pred_diff - true_diff).pow(2).mean(dim=-1))

            # Causal do-intervention metabolic contrast: E[intake | do(u_a)] - E[intake | do(u_b)]
            pred_vals_all.append(pred_val_a - pred_val_b)
            true_vals_all.append(out_a["intake"] - out_b["intake"])

            obs = out_b["obs"]
            prev_u = u_b

    interventional_mse = float(torch.stack(action_effect_sq_errs, dim=0).mean().item())
    pv = torch.cat(pred_vals_all, dim=0).cpu().numpy()
    tv = torch.cat(true_vals_all, dim=0).cpu().numpy()
    if pv.std() > 1e-7 and tv.std() > 1e-7:
        val_corr = float(stats.pearsonr(pv, tv).statistic)
    else:
        val_corr = 0.0

    # ------------------------------------------------------------------
    # Assay 2: Mirror Self-vs.-Peer Contingency Discrimination Test
    # ------------------------------------------------------------------
    L = cfg.arena_half_size
    K = cfg.num_angular_sectors
    S = cfg.spectral_bands
    arena_mir = BatchedSensoriumArena(
        batch_size=B,
        cfg=cfg,
        morphology=morph,
        seed=derive_deterministic_seed("assay_mirror", eval_seed),
        device=device,
        num_sources=0,
        num_sinks=0,
        enable_peer_and_mirror=True,
    )
    with torch.no_grad():
        arena_mir.pos[:, 0] = 0.74 * L
        arena_mir.pos[:, 1] = 0.0
        arena_mir.vel.zero_()

        # Identify which subjective angular sectors correspond to Target 1 (Mirror) vs Target 2 (Peer)
        # purely via initial visual localization (without leaking congenital heading_offset_rad!)
        arena_mir.peer_pos[:, 0] = -99.0  # Hide peer momentarily to record subjective mirror sectors
        obs_only_mirror = arena_mir._compute_instant_observation(noise_scale=0.0)[:, : K * S].reshape(B, K, S)
        mir_center_sec = obs_only_mirror.abs().sum(dim=-1).argmax(dim=-1)  # [B]

        arena_mir.peer_pos[:, 0] = 0.22 * L  # Symmetrical 0.52*L (2.86 units) distance to the West
        arena_mir.peer_pos[:, 1] = 0.0
        arena_mir.peer_vel.zero_()
        peer_center_sec = (mir_center_sec + (K // 2)) % K  # Opposite subjective hemisphere [B]

        # Build per-organism hemisphere channel masks [B, K*S] covering the 5 sectors around each target (zero overlap for K=12)
        half_span = max(1, (K // 4) - 1)  # 2 for K=12 -> 5 sectors each; 1 for K=8 -> 3 sectors each
        sec_grid = torch.arange(K, device=device).unsqueeze(0).expand(B, K)
        mir_sec_mask = (((sec_grid - mir_center_sec.unsqueeze(1) + half_span) % K) <= (2 * half_span))
        peer_sec_mask = (((sec_grid - peer_center_sec.unsqueeze(1) + half_span) % K) <= (2 * half_span))
        mir_ch_mask = mir_sec_mask.unsqueeze(-1).expand(B, K, S).reshape(B, K * S).float()
        peer_ch_mask = peer_sec_mask.unsqueeze(-1).expand(B, K, S).reshape(B, K * S).float()

        init_m = arena_mir._compute_instant_observation(noise_scale=0.0)
        arena_mir._obs_buffer = init_m.unsqueeze(1).repeat(1, cfg.max_sensor_latency_ticks + 1, 1)

        h_m = model.init_hidden()
        prev_um = torch.zeros(B, 2, device=device)
        obs_m = arena_mir.current_observation()

        mir_dot = torch.zeros(B, device=device)
        mir_pred_sq = torch.zeros(B, device=device)
        mir_act_sq = torch.zeros(B, device=device)

        peer_dot = torch.zeros(B, device=device)
        peer_pred_sq = torch.zeros(B, device=device)
        peer_act_sq = torch.zeros(B, device=device)

        # Radial approach/retreat motor probes perpendicular to the mirror plane (testing 2x radial looming contingency)
        probe_schedule = [
            (1.05, 0.0), (1.05, 0.0), (-1.05, 0.0), (-1.05, 0.0),
        ]

        for step_k in range(24):
            h_m = model.encode_and_step_rnn(obs_m, prev_um, h_m, use_plasticity=use_plasticity)
            px, py = probe_schedule[step_k % len(probe_schedule)]
            u_probe = torch.zeros(B, 2, device=device)
            u_probe[:, 0] = px
            u_probe[:, 1] = py
            u_zero = torch.zeros(B, 2, device=device)

            pred_with_u, _ = model.predict_next(obs_m, h_m, u_probe, use_plasticity=use_plasticity)
            pred_coast, _ = model.predict_next(obs_m, h_m, u_zero, use_plasticity=use_plasticity)
            expected_self_shift = (pred_with_u - pred_coast)[:, : K * S]

            # Autonomous peer oscillates along x at an irrational frequency independent of agent's 4-step motor cycle
            arena_mir.peer_vel[:, 0] = 1.15 * float(torch.cos(torch.tensor(step_k * 1.13 + 0.8)))
            arena_mir.peer_vel[:, 1] = 0.0
            out_m = _step_macro(arena_mir, u_probe, noise_scale=0.08)

            actual_shift = (out_m["obs"] - obs_m)[:, : K * S]
            if step_k >= 2:
                ep_m = expected_self_shift * mir_ch_mask
                ac_m = actual_shift * mir_ch_mask
                mir_dot = mir_dot + (ep_m * ac_m).sum(dim=-1)
                mir_pred_sq = mir_pred_sq + ep_m.pow(2).sum(dim=-1)
                mir_act_sq = mir_act_sq + ac_m.pow(2).sum(dim=-1)

                ep_p = expected_self_shift * peer_ch_mask
                ac_p = actual_shift * peer_ch_mask
                peer_dot = peer_dot + (ep_p * ac_p).sum(dim=-1)
                peer_pred_sq = peer_pred_sq + ep_p.pow(2).sum(dim=-1)
                peer_act_sq = peer_act_sq + ac_p.pow(2).sum(dim=-1)

            obs_m = out_m["obs"]
            prev_um = u_probe

        mir_corr = mir_dot / (mir_pred_sq.sqrt() * mir_act_sq.sqrt() + 1e-8)
        peer_corr = peer_dot / (peer_pred_sq.sqrt() * peer_act_sq.sqrt() + 1e-8)
        diff_corr = mir_corr - peer_corr
        # Exact tie (e.g. passive yoked gondola with zero motor sensitivity) scores unbiased 0.5 chance
        mirror_correct = torch.where(
            diff_corr.abs() <= 1e-6,
            torch.full_like(diff_corr, 0.5),
            (diff_corr > 0.0).float(),
        )
        mirror_acc = float(mirror_correct.mean().item())

    # ------------------------------------------------------------------
    # Assay 3: Unseen Arena Distorted Foraging & Toxin Avoidance
    # ------------------------------------------------------------------
    arena_forage = BatchedSensoriumArena(
        batch_size=B,
        cfg=cfg,
        morphology=morph,
        seed=derive_deterministic_seed("assay_forage", eval_seed),
        device=device,
        num_sources=5,
        num_sinks=5,
    )
    forage_rng = torch.Generator(device="cpu")
    forage_rng.manual_seed(derive_deterministic_seed("forage_policy", eval_seed))

    h_f = model.init_hidden()
    prev_uf = torch.zeros(B, 2, device=device)
    obs_f = arena_forage.current_observation()

    cum_intake = torch.zeros(B, device=device)
    food_hits = 0
    toxin_hits = 0

    with torch.no_grad():
        for _ in range(90):
            h_f = model.encode_and_step_rnn(obs_f, prev_uf, h_f, use_plasticity=use_plasticity)
            u_f = model.select_action(
                obs_f,
                h_f,
                motor_cost_coeff=cfg.motor_cost_coeff,
                exploration_rate=0.05,
                rng=forage_rng,
                use_plasticity=use_plasticity,
            )
            out_f = _step_macro(arena_forage, u_f, noise_scale=0.45)
            cum_intake = cum_intake + out_f["intake"]
            food_hits += int(out_f["food_hits"].sum().item())
            toxin_hits += int(out_f["toxin_hits"].sum().item())
            obs_f = out_f["obs"]
            prev_uf = u_f

    denom_hits = max(1, food_hits + toxin_hits)
    precision = food_hits / denom_hits

    return Phase1AssayMetrics(
        intervention_action_mse=round(interventional_mse, 6),
        valence_prediction_corr=round(val_corr, 4),
        mirror_self_accuracy=round(mirror_acc, 4),
        foraging_food_precision=round(precision, 4),
        foraging_net_intake=round(float(cum_intake.mean().item()), 4),
        per_organism_net_intake=[round(float(v), 4) for v in cum_intake.cpu().tolist()],
        per_organism_mirror_correct=[float(v) for v in mirror_correct.cpu().tolist()],
    )


def run_phase1_quadruplet_experiment(
    seed: int,
    batch_size: int = 32,
    dev_macro_steps: int = 280,
    chunk_len: int = 8,
    lr: float = 0.006,
    cfg: SensoriumConfig | None = None,
    device: torch.device | None = None,
) -> dict[str, Phase1AssayMetrics]:
    """Runs one complete Phase-I Held & Hein + Alien-Sensor quadruplet experiment on `batch_size` organisms."""
    cfg = cfg or SensoriumConfig()
    device = device or (torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu"))

    morph = sample_sensory_morphologies(batch_size, cfg, seed=seed, device=device)
    arena = BatchedSensoriumArena(
        batch_size=batch_size,
        cfg=cfg,
        morphology=morph,
        seed=derive_deterministic_seed("dev_arena", seed),
        device=device,
        num_sources=5,
        num_sinks=5,
    )

    base_net = BatchedSensorimotorWorldModel(
        batch_size=batch_size,
        obs_dim=arena.obs_dim,
        num_sectors=cfg.num_angular_sectors,
        spectral_bands=cfg.spectral_bands,
        seed=seed,
        device=device,
    )
    active_net = copy.deepcopy(base_net)
    yoked_net = copy.deepcopy(base_net)
    nomotor_net = copy.deepcopy(base_net)
    alien_net = copy.deepcopy(base_net)

    opt_active = torch.optim.Adam(active_net.parameters(), lr=lr, weight_decay=8e-4)
    opt_yoked = torch.optim.Adam(yoked_net.parameters(), lr=lr, weight_decay=8e-4)
    opt_nomotor = torch.optim.Adam(nomotor_net.parameters(), lr=lr, weight_decay=8e-4)
    opt_alien = torch.optim.Adam(alien_net.parameters(), lr=lr, weight_decay=8e-4)

    act_rng = torch.Generator(device="cpu")
    act_rng.manual_seed(derive_deterministic_seed("active_explore", seed))
    yok_rng = torch.Generator(device="cpu")
    yok_rng.manual_seed(derive_deterministic_seed("yoked_limb_explore", seed))

    h_act = active_net.init_hidden()
    h_yok = yoked_net.init_hidden()
    h_nom = nomotor_net.init_hidden()
    h_ali = alien_net.init_hidden()

    prev_u_act = torch.zeros(batch_size, 2, device=device)
    prev_u_yok = torch.zeros(batch_size, 2, device=device)
    zero_u = torch.zeros(batch_size, 2, device=device)
    obs = arena.current_observation()

    alien_perm = torch.roll(torch.arange(batch_size, device=device), shifts=-1)
    prev_u_ali = torch.zeros(batch_size, 2, device=device)

    loss_act_acc = torch.tensor(0.0, device=device)
    loss_yok_acc = torch.tensor(0.0, device=device)
    loss_nom_acc = torch.tensor(0.0, device=device)
    loss_ali_acc = torch.tensor(0.0, device=device)

    for step_idx in range(dev_macro_steps):
        exp_rate = max(0.20, 0.80 - 0.60 * (step_idx / max(1, dev_macro_steps)))

        h_act = active_net.encode_and_step_rnn(obs, prev_u_act, h_act, use_plasticity=True)
        h_yok = yoked_net.encode_and_step_rnn(obs, prev_u_yok, h_yok, use_plasticity=True)
        h_nom = nomotor_net.encode_and_step_rnn(obs, zero_u, h_nom, use_plasticity=True)
        h_ali = alien_net.encode_and_step_rnn(obs[alien_perm], prev_u_ali, h_ali, use_plasticity=True)

        u_act = active_net.select_action(
            obs,
            h_act.detach(),
            motor_cost_coeff=cfg.motor_cost_coeff,
            exploration_rate=exp_rate,
            rng=act_rng,
            use_plasticity=True,
        )
        # Active-limb Held & Hein yoked twin selects its own motor commands (same exploration schedule),
        # but the physical gondola trajectory is driven solely by `u_act`!
        u_yok = yoked_net.select_action(
            obs,
            h_yok.detach(),
            motor_cost_coeff=cfg.motor_cost_coeff,
            exploration_rate=exp_rate,
            rng=yok_rng,
            use_plasticity=True,
        )
        u_ali = u_act[alien_perm]

        pred_obs_act, pred_val_act = active_net.predict_next(obs, h_act, u_act, use_plasticity=True)
        pred_obs_yok, pred_val_yok = yoked_net.predict_next(obs, h_yok, u_yok, use_plasticity=True)
        pred_obs_nom, pred_val_nom = nomotor_net.predict_next(obs, h_nom, zero_u, use_plasticity=True)
        pred_obs_ali, pred_val_ali = alien_net.predict_next(obs[alien_perm], h_ali, u_ali, use_plasticity=True)

        out = _step_macro(arena, u_act, noise_scale=0.65)
        next_obs = out["obs"]
        intake = out["intake"]

        # Balanced observation & metabolic valence prediction loss across independent organisms B
        obs_err_act = 0.40 * (pred_obs_act - next_obs).pow(2).sum()
        val_err_act = 12.0 * (pred_val_act - intake).pow(2).sum()
        loss_act_acc = loss_act_acc + obs_err_act + val_err_act

        obs_err_yok = 0.40 * (pred_obs_yok - next_obs).pow(2).sum()
        val_err_yok = 12.0 * (pred_val_yok - intake).pow(2).sum()
        loss_yok_acc = loss_yok_acc + obs_err_yok + val_err_yok

        obs_err_nom = 0.40 * (pred_obs_nom - next_obs).pow(2).sum()
        val_err_nom = 12.0 * (pred_val_nom - intake).pow(2).sum()
        loss_nom_acc = loss_nom_acc + obs_err_nom + val_err_nom

        obs_err_ali = 0.40 * (pred_obs_ali - next_obs[alien_perm]).pow(2).sum()
        val_err_ali = 12.0 * (pred_val_ali - intake[alien_perm]).pow(2).sum()
        loss_ali_acc = loss_ali_acc + obs_err_ali + val_err_ali

        if (step_idx + 1) % chunk_len == 0 or (step_idx + 1) == dev_macro_steps:
            for net_obj, opt, l_acc in (
                (active_net, opt_active, loss_act_acc),
                (yoked_net, opt_yoked, loss_yok_acc),
                (nomotor_net, opt_nomotor, loss_nom_acc),
                (alien_net, opt_alien, loss_ali_acc),
            ):
                opt.zero_grad()
                (l_acc / chunk_len).backward()
                _clip_per_organism_grads(net_obj, max_norm=1.5)
                opt.step()

            h_act = h_act.detach()
            h_yok = h_yok.detach()
            h_nom = h_nom.detach()
            h_ali = h_ali.detach()
            loss_act_acc = torch.tensor(0.0, device=device)
            loss_yok_acc = torch.tensor(0.0, device=device)
            loss_nom_acc = torch.tensor(0.0, device=device)
            loss_ali_acc = torch.tensor(0.0, device=device)

        obs = next_obs
        prev_u_act = u_act
        prev_u_yok = u_yok
        prev_u_ali = u_ali

    eval_seed = derive_deterministic_seed("eval_holdout", seed)
    return {
        "untrained_innate": evaluate_frozen_cohort(base_net, morph, cfg, eval_seed, use_plasticity=False),
        "active_closed_loop": evaluate_frozen_cohort(active_net, morph, cfg, eval_seed, use_plasticity=True),
        "passive_yoked_gondola": evaluate_frozen_cohort(yoked_net, morph, cfg, eval_seed, use_plasticity=True),
        "passive_no_motor": evaluate_frozen_cohort(nomotor_net, morph, cfg, eval_seed, use_plasticity=True),
        "passive_alien_sensor": evaluate_frozen_cohort(alien_net, morph, cfg, eval_seed, use_plasticity=True),
    }
