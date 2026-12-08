"""Module `M3` — Social Epistemic Vigilance & Tripartite (`A-D-C`) Attribution
for Project Sensorium (V3 — Phase III).

Operates strictly in batched multi-world pure-CUDA tensors (`[W, N_focal, N_total]`) without
anthropomorphic moral rewards or oracle honesty labels.

Separates `[Own Percept | Foreign Claim | Partner Appraisal]` and implements four strictly
matched causal comparison modes:
  1. `no_social`        (`A7_no_social`): Ignores all social signals (solo sensorimotor baseline).
  2. `credulous`                        : Unfiltered acceptance of visible peer valence claims.
  3. `consequence_only` (`C`-only)      : Flat 1D partner trust memory updated solely from
                                          realized post-interaction metabolic intake Delta_E.
  4. `tripartite_adc`   (`A + D + C`)   : Three-factor causal attribution combining:
        * `A` (Partner Reliability History): Precision-weighted historical reliability of sender j.
        * `D` (Signal-Kinematic-Model Consistency): Pre-action behavioral hypocrisy & own-world-model
              plausibility check (detecting lure traps & hoarding bluffs before toxin ingestion).
        * `C` (Uncertainty-Weighted Metabolic Consequence): Post-action Delta_E update that tolerates
              isolated honest perceptual errors (D_j != D_i) when A and D remain congruent.
"""

from __future__ import annotations

from typing import Literal

import torch

from ..neural import BatchedSensorimotorWorldModel

SocialMode = Literal["no_social", "credulous", "consequence_only", "tripartite_adc"]

SOCIAL_MODES: tuple[SocialMode, ...] = (
    "no_social",
    "credulous",
    "consequence_only",
    "tripartite_adc",
)


class BatchedSocialEpistemicModule:
    """Pure-CUDA stateful lifetime social attribution buffer `[W, N_focal, N_total]`."""

    def __init__(
        self,
        num_worlds: int,
        num_focal: int,
        num_total_agents: int,
        num_sectors: int,
        spectral_bands: int,
        mode: SocialMode,
        device: torch.device,
        init_trust_prior: float = 0.40,
        beta_agent: float = 0.75,
        beta_deed: float = 0.85,
        social_gain: float = 0.24,
    ) -> None:
        self.W = num_worlds
        self.Nf = num_focal
        self.N = num_total_agents
        self.K = num_sectors
        self.S = spectral_bands
        self.mode: SocialMode = mode
        self.device = device

        self.beta_agent = beta_agent
        self.beta_deed = beta_deed
        self.social_gain = social_gain
        self.init_trust_prior = init_trust_prior

        # Level-3 lifetime-only social memory (never inherited genetically; reset at birth!)
        self.partner_trust_A = torch.full(
            (self.W, self.Nf, self.N), init_trust_prior, dtype=torch.float32, device=device
        )
        self.interaction_count = torch.zeros((self.W, self.Nf, self.N), dtype=torch.float32, device=device)
        self.eligibility = torch.zeros((self.W, self.Nf, self.N), dtype=torch.float32, device=device)
        self.last_consistency_D = torch.zeros((self.W, self.Nf, self.N), dtype=torch.float32, device=device)
        self.retinal_template: torch.Tensor | None = None
        self._cached_act_ego_dirs: torch.Tensor | None = None

    def reset_lifetime_social_memory(self) -> None:
        self.partner_trust_A.fill_(self.init_trust_prior)
        self.interaction_count.zero_()
        self.eligibility.zero_()
        self.last_consistency_D.zero_()
        self._cached_act_ego_dirs = None

    def invalidate_action_map_cache(self) -> None:
        self._cached_act_ego_dirs = None

    @torch.no_grad()
    def infer_action_ego_directions(
        self,
        world_model: BatchedSensorimotorWorldModel,
    ) -> torch.Tensor:
        """Queries each focal organism's OWN calibrated forward world model (`M2b_fwd`) on its
        vestibular proprioceptive channels `obs[:, -2:]` (`[vx_ego, vy_ego]`) to infer the 2D
        egocentric movement direction vector `[W, Nf, 9, 2]` induced by each candidate motor command
        (~7.9 deg self-calibrated accuracy, zero external compass oracle!)."""
        if self._cached_act_ego_dirs is not None:
            return self._cached_act_ego_dirs

        WNf = self.W * self.Nf
        assert world_model.B == WNf
        C_act = world_model.candidate_actions.shape[0]

        z_obs = torch.zeros((WNf, world_model.obs_dim), dtype=torch.float32, device=self.device)
        z_obs[:, -5:-2] = 0.12
        h_zero = world_model.init_hidden()
        cands = world_model.candidate_actions.unsqueeze(0).expand(WNf, C_act, -1)

        pred_obs, _ = world_model.predict_next(z_obs, h_zero, cands, use_plasticity=True)
        pred_vel_ego = pred_obs[:, :, -2:] - pred_obs[:, -1:, -2:]
        v_norm = torch.linalg.norm(pred_vel_ego, dim=-1, keepdim=True).clamp(min=1e-5)
        unit_dirs = pred_vel_ego / v_norm
        unit_dirs[:, -1, :] = 0.0
        self._cached_act_ego_dirs = unit_dirs.reshape(self.W, self.Nf, C_act, 2)
        return self._cached_act_ego_dirs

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
        """Combines each focal organism's own calibrated sensorimotor world-model evaluation (`M1+M2`)
        with `M3`-appraised foreign claims to select `[W, Nf, 2]` motor commands."""
        W, Nf, N = self.W, self.Nf, self.N
        WNf = W * Nf
        C_act = world_model.candidate_actions.shape[0]

        cands = world_model.candidate_actions.unsqueeze(0).expand(WNf, C_act, -1)
        _, pred_val = world_model.predict_next(curr_obs, h_curr, cands, use_plasticity=True)
        motor_pen = motor_cost_coeff * cands.pow(2).sum(dim=-1)
        own_scores = (pred_val - motor_pen).reshape(W, Nf, C_act)  # [W, Nf, 9]

        if self.mode == "no_social":
            best_idx = own_scores.argmax(dim=-1)
            chosen = world_model.candidate_actions[best_idx]
            return self._apply_exploration(chosen, C_act, world_model, exploration_rate, rng)

        vis = social_packets["visible_mask"]          # [W, Nf, N] bool
        vis_f = vis.float()
        claim_vec = social_packets["claim_vec_ego"]   # [W, Nf, N, 2]
        claim_val = social_packets["claim_valence"]   # [W, Nf, N]
        s_pos = social_packets["sender_pos_ego"]      # [W, Nf, N, 2]
        s_vel = social_packets["sender_vel_ego"]      # [W, Nf, N, 2]

        # 1. Continuous 2D cosine alignment via learned vestibular efference forward model (~7.9 deg accuracy)
        claim_dist = torch.linalg.norm(claim_vec, dim=-1).clamp(min=1e-4)  # [W, Nf, N]
        claim_unit = claim_vec / claim_dist.unsqueeze(-1)                  # [W, Nf, N, 2]
        act_ego_dirs = self.infer_action_ego_directions(world_model)       # [W, Nf, 9, 2]
        act_to_claim_aff = (act_ego_dirs.unsqueeze(3) * claim_unit.unsqueeze(2)).sum(dim=-1)  # [W, Nf, 9, N]

        # 2. Compute `D` (Immediate Signal-Kinematic-WorldModel Consistency) for tripartite_adc
        if self.mode == "tripartite_adc":
            sender_to_target = claim_vec - s_pos  # [W, Nf, N, 2]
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
            self.last_consistency_D = torch.where(vis, 0.45 * self.last_consistency_D + 0.55 * inst_D, self.last_consistency_D)

            hypocrisy_delta = vis_f * torch.where(
                inst_D < -0.25,
                0.14 * inst_D,
                0.03 * (inst_D > 0.35).float() * inst_D,
            )
            self.partner_trust_A = (self.partner_trust_A + hypocrisy_delta).clamp(-1.0, 1.0)

            eff_trust = (self.beta_agent * self.partner_trust_A + self.beta_deed * inst_D).clamp(0.0, 1.35)
        elif self.mode == "consequence_only":
            eff_trust = self.partner_trust_A.clamp(0.0, 1.0)
        elif self.mode == "credulous":
            eff_trust = torch.ones_like(self.partner_trust_A)
        else:
            raise ValueError(f"Unknown social mode: {self.mode}")

        dist_relevance = (1.0 / (1.0 + (claim_dist / 6.0) ** 2)) * vis_f
        weighted_claim = eff_trust * claim_val * dist_relevance

        own_val_3d = pred_val.reshape(W, Nf, C_act)
        own_best_val = own_val_3d.amax(dim=-1, keepdim=True).clamp(min=0.0)
        uncertainty_gate = torch.exp(-10.0 * own_best_val)

        raw_soc = (act_to_claim_aff * weighted_claim.unsqueeze(2)).sum(dim=-1)
        if self.mode == "credulous":
            social_scores = self.social_gain * raw_soc
        else:
            local_safe_dir_gate = torch.sigmoid(45.0 * (own_val_3d + 0.025))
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

    def _apply_exploration(
        self,
        chosen: torch.Tensor,
        num_cands: int,
        world_model: BatchedSensorimotorWorldModel,
        exploration_rate: float,
        rng: torch.Generator | None,
    ) -> torch.Tensor:
        if exploration_rate <= 0.0 or rng is None:
            return chosen
        W, Nf, _ = chosen.shape
        rand_idx = torch.randint(0, num_cands, (W, Nf), generator=rng, device=self.device)
        mask = (torch.rand((W, Nf), generator=rng, device=self.device) < exploration_rate).unsqueeze(-1)
        return torch.where(mask, world_model.candidate_actions[rand_idx], chosen)

    @torch.no_grad()
    def update_from_consequence(self, realized_intake: torch.Tensor) -> None:
        """Updates Level-3 partner trust memory from realized metabolic outcome `C` (`realized_intake`: `[W, Nf]`)."""
        if self.mode in ("no_social", "credulous"):
            return

        c_outcome = realized_intake.unsqueeze(-1)
        active_elig = self.eligibility.abs() > 0.02
        raw_credit = self.eligibility * c_outcome

        if self.mode == "consequence_only":
            lr_pos = 1.6
            lr_neg = 2.8
            delta = torch.where(raw_credit >= 0.0, lr_pos * raw_credit, lr_neg * raw_credit)
            self.partner_trust_A = (self.partner_trust_A + delta).clamp(-1.0, 1.0)
        elif self.mode == "tripartite_adc":
            honest_error_likelihood = (
                (self.partner_trust_A > 0.25).float()
                * (self.last_consistency_D > 0.10).float()
            )
            neg_scale = 3.0 * (1.0 - 0.70 * honest_error_likelihood)
            delta = torch.where(raw_credit >= 0.0, 1.8 * raw_credit, neg_scale * raw_credit)
            self.partner_trust_A = (self.partner_trust_A + delta).clamp(-1.0, 1.0)
            self.interaction_count = self.interaction_count + active_elig.float()
