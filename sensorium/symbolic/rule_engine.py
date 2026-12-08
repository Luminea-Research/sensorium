"""Path-1 Regression-Gated Symbolic Rule Engine (`BatchedSymbolicRuleEngine`)
for Project Sensorium (V3 — Phase IV 2x2 Neuro-Symbolic Factorial Design).

Operates 100% in vectorized pure-CUDA tensors (`[B, ...]`, zero external LLM API calls)
and implements V1/V2-style **held-out regression-gated rule evolution** over an organism's
rolling episodic experience buffer:
- Candidate discrete/algebraic rule mutations (polarity-inversion predicates `p in {-1, +1}`,
  symbolic spectral contrast rules `w_sym in R^S`, body-compass offset `psi_sym`, and
  low-energy hazard-aversion thresholds) are accepted **if and only if** they strictly reduce
  prediction error on the **held-out validation half** of the organism's episodic buffer by at
  least `gate_margin > 0`.
- Supports both:
    * `Cell (0, 1) A8_symbolic` (Standalone Path-1 Symbolic Rules on uncalibrated distorted sensors), and
    * `Cell (1, 1) A9_hybrid`   (Grounded Neuro-Symbolic Coupling over Path-2 calibrated latent predictions).
"""

from __future__ import annotations

import math

import torch

from ..config import derive_deterministic_seed


class BatchedSymbolicRuleEngine:
    """Vectorized pure-CUDA episodic buffer & regression-gated symbolic rule synthesizer for B organisms."""

    def __init__(
        self,
        batch_size: int,
        num_sectors: int,
        spectral_bands: int,
        candidate_actions: torch.Tensor,
        seed: int,
        device: torch.device,
        buffer_size: int = 24,
        gate_margin: float = 0.0015,
    ) -> None:
        self.B = batch_size
        self.K = num_sectors
        self.S = spectral_bands
        self.candidate_actions = candidate_actions  # [9, 2]
        self.device = device
        self.buffer_size = buffer_size
        self.gate_margin = gate_margin

        self._rng = torch.Generator(device=device)
        self._rng.manual_seed(derive_deterministic_seed("symbolic_path1", seed))

        k_idx = torch.arange(num_sectors, dtype=torch.float32, device=device)
        self.sector_angles = (2.0 * math.pi * (k_idx + 0.5) / num_sectors) - math.pi  # [K]

        # Explicit Symbolic Rule State per organism b in 0..B-1:
        # 1. `sym_polarity` in {-1.0, +1.0}: discrete regime-valence sign multiplier
        self.sym_polarity = torch.ones(batch_size, dtype=torch.float32, device=device)
        # 2. `sym_res_weight` in [0.0, 1.0]: validation-gated symbolic residual blending weight
        self.sym_scale = torch.full((batch_size,), 0.5, dtype=torch.float32, device=device)
        # 3. `sym_band_w` [B, S]: explicit linear symbolic spectral rule for ungrounded sensors
        self.sym_band_w = 0.25 * torch.randn((batch_size, spectral_bands), generator=self._rng, device=device)
        # 4. `sym_compass_rad` [B]: symbolic sector-to-motor compass angle hypothesis in [-pi, +pi]
        self.sym_compass_rad = (-0.8 + 1.6 * torch.rand(batch_size, generator=self._rng, device=device))
        # 5. `sym_hazard_caution` [B]: energy threshold below which negative valence repulsion is amplified
        self.sym_hazard_caution = torch.full((batch_size,), 0.65, dtype=torch.float32, device=device)

        # Rolling episodic transition ring buffer [B, buffer_size, ...] for train/val regression gating
        self.buf_obs_ext = torch.zeros((batch_size, buffer_size, num_sectors, spectral_bands), device=device)
        self.buf_action = torch.zeros((batch_size, buffer_size, 2), device=device)
        self.buf_neural_val = torch.zeros((batch_size, buffer_size), device=device)
        self.buf_true_intake = torch.zeros((batch_size, buffer_size), device=device)
        self.buf_ptr = 0
        self.buf_filled = 0
        self.accepted_rule_revisions = torch.zeros(batch_size, dtype=torch.long, device=device)

    @torch.no_grad()
    def evaluate_symbolic_ungrounded_candidates(
        self,
        obs_ext_4d: torch.Tensor,
        band_w: torch.Tensor,
        compass_rad: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluates explicit algebraic rule `v_sym(o, u^{(c)})` across all 9 candidate actions `[B, 9]`
        directly from raw distorted sector spectra `obs_ext_4d` (`[B, K, S]`)."""
        B, K, S = obs_ext_4d.shape
        C_act = self.candidate_actions.shape[0]

        # Per-sector symbolic valence estimate [B, K] = sum_s band_w[b, s] * obs[b, k, s]
        sec_val = torch.bmm(obs_ext_4d, band_w.unsqueeze(-1)).squeeze(-1)  # [B, K]

        # Expected subjective sector angle approached by motor thrust u = (u_x, u_y):
        # world_angle(u) + compass_rad[b] vs sector_angles[k]
        u_x = self.candidate_actions[:, 0].view(1, C_act, 1)  # [1, 9, 1]
        u_y = self.candidate_actions[:, 1].view(1, C_act, 1)
        u_mag = torch.linalg.norm(self.candidate_actions, dim=-1).view(1, C_act, 1)

        # Rotated thrust in hypothesized ego frame:
        c_p = torch.cos(compass_rad).view(B, 1, 1)
        s_p = torch.sin(compass_rad).view(B, 1, 1)
        ego_ux = c_p * u_x - s_p * u_y  # [B, 9, 1]
        ego_uy = s_p * u_x + c_p * u_y

        cos_k = torch.cos(self.sector_angles).view(1, 1, K)
        sin_k = torch.sin(self.sector_angles).view(1, 1, K)
        # Directional cosine alignment (0 for coasting action where u_mag == 0)
        align = ((ego_ux * cos_k + ego_uy * sin_k) / u_mag.clamp(min=1e-5)) * (u_mag > 1e-4).float()  # [B, 9, K]
        approach_w = align.clamp(min=0.0)
        return 0.18 * (approach_w * sec_val.unsqueeze(1)).sum(dim=-1)  # [B, 9]

    @torch.no_grad()
    def _predict_buffer_intake(
        self,
        obs_buf: torch.Tensor,
        act_buf: torch.Tensor,
        nval_buf: torch.Tensor,
        polarity: torch.Tensor,
        scale: torch.Tensor,
        band_w: torch.Tensor,
        compass_rad: torch.Tensor,
        use_neural_grounding: bool,
    ) -> torch.Tensor:
        """Predicts `[B, T_sub]` intake across a slice of the episodic buffer under given symbolic parameters."""
        B, T_sub, K, S = obs_buf.shape
        # Explicit algebraic spectral-compass formula on raw sensors
        sec_val = torch.matmul(obs_buf, band_w.view(B, 1, S, 1)).squeeze(-1)  # [B, T_sub, K]
        u_x = act_buf[..., 0].unsqueeze(-1)
        u_y = act_buf[..., 1].unsqueeze(-1)
        u_mag = torch.linalg.norm(act_buf, dim=-1, keepdim=True)

        c_p = torch.cos(compass_rad).view(B, 1, 1)
        s_p = torch.sin(compass_rad).view(B, 1, 1)
        ego_ux = c_p * u_x - s_p * u_y
        ego_uy = s_p * u_x + c_p * u_y

        cos_k = torch.cos(self.sector_angles).view(1, 1, K)
        sin_k = torch.sin(self.sector_angles).view(1, 1, K)
        align = ((ego_ux * cos_k + ego_uy * sin_k) / u_mag.clamp(min=1e-5)) * (u_mag > 1e-4).float()
        raw_sym_pred = 0.18 * (align.clamp(min=0.0) * sec_val).sum(dim=-1)  # [B, T_sub]

        if use_neural_grounding:
            # Residual neuro-symbolic decomposition: unit-polarity neural base + gated symbolic residual!
            return polarity.unsqueeze(1) * nval_buf + scale.unsqueeze(1) * raw_sym_pred
        return polarity.unsqueeze(1) * raw_sym_pred

    @torch.no_grad()
    def record_transition(
        self,
        curr_obs: torch.Tensor,
        chosen_action: torch.Tensor,
        raw_neural_pred_val: torch.Tensor,
        realized_intake: torch.Tensor,
    ) -> None:
        """Appends one transition per organism into the rolling episodic ring buffer."""
        ext = curr_obs[:, : self.K * self.S].reshape(self.B, self.K, self.S)
        idx = self.buf_ptr
        self.buf_obs_ext[:, idx] = ext
        self.buf_action[:, idx] = chosen_action
        self.buf_neural_val[:, idx] = raw_neural_pred_val
        self.buf_true_intake[:, idx] = realized_intake
        self.buf_ptr = (idx + 1) % self.buffer_size
        self.buf_filled = min(self.buffer_size, self.buf_filled + 1)

    @torch.no_grad()
    def run_regression_gated_rule_step(
        self,
        use_neural_grounding: bool,
        num_candidates: int = 8,
    ) -> None:
        """Synthesizes candidate symbolic rule revisions on the chronologically older half of the
        episodic buffer and accepts a revision IF AND ONLY IF it strictly improves MSE on the
        chronologically newest held-out validation half by at least `self.gate_margin`!"""
        if self.buf_filled < self.buffer_size:
            return

        # Reorder ring buffer chronologically: oldest [0 .. half-1] = fit split, newest [half .. M-1] = validation split
        half = self.buffer_size // 2
        order = [(self.buf_ptr + i) % self.buffer_size for i in range(self.buffer_size)]
        ord_t = torch.tensor(order, dtype=torch.long, device=self.device)

        obs_all = self.buf_obs_ext[:, ord_t]
        act_all = self.buf_action[:, ord_t]
        nval_all = self.buf_neural_val[:, ord_t]
        true_all = self.buf_true_intake[:, ord_t]

        obs_fit, obs_val = obs_all[:, :half], obs_all[:, half:]
        act_fit, act_val = act_all[:, :half], act_all[:, half:]
        nval_fit, nval_val = nval_all[:, :half], nval_all[:, half:]
        true_fit, true_val = true_all[:, :half], true_all[:, half:]

        # Incumbent rule validation MSE [B]
        inc_val_pred = self._predict_buffer_intake(
            obs_val, act_val, nval_val,
            self.sym_polarity, self.sym_scale, self.sym_band_w, self.sym_compass_rad,
            use_neural_grounding=use_neural_grounding,
        )
        best_val_mse = (inc_val_pred - true_val).pow(2).mean(dim=-1)  # [B]

        best_pol = self.sym_polarity.clone()
        best_scl = self.sym_scale.clone()
        best_bw = self.sym_band_w.clone()
        best_cmp = self.sym_compass_rad.clone()
        improved_any = torch.zeros(self.B, dtype=torch.bool, device=self.device)

        for c_idx in range(num_candidates):
            if c_idx == 0:
                # Candidate 0: Explicit discrete polarity-inversion hypothesis (`p := -p`)!
                cand_pol = -self.sym_polarity
                cand_scl = self.sym_scale
                cand_bw = self.sym_band_w
                cand_cmp = self.sym_compass_rad
            elif c_idx == 1:
                # Candidate 1: Pure neural base without symbolic residual (`scale = 0.0`, testing whether symbolic residual helps!)
                cand_pol = self.sym_polarity
                cand_scl = torch.zeros_like(self.sym_scale)
                cand_bw = self.sym_band_w
                cand_cmp = self.sym_compass_rad
            else:
                # Candidates 2..K-1: Symbolic spectral-rule, residual weight, & compass-offset mutations
                flip_mask = torch.rand(self.B, generator=self._rng, device=self.device) < 0.25
                cand_pol = torch.where(flip_mask, -self.sym_polarity, self.sym_polarity)
                cand_scl = (self.sym_scale + 0.25 * torch.randn(self.B, generator=self._rng, device=self.device)).clamp(0.0, 1.20)
                cand_bw = (self.sym_band_w + 0.35 * torch.randn((self.B, self.S), generator=self._rng, device=self.device)).clamp(-1.5, 1.5)
                cand_cmp = self.sym_compass_rad + 0.45 * torch.randn(self.B, generator=self._rng, device=self.device)
                cand_cmp = torch.atan2(torch.sin(cand_cmp), torch.cos(cand_cmp))

            # Fit-split screening + Held-out validation-split regression gate!
            fit_pred = self._predict_buffer_intake(
                obs_fit, act_fit, nval_fit, cand_pol, cand_scl, cand_bw, cand_cmp, use_neural_grounding
            )
            inc_fit_pred = self._predict_buffer_intake(
                obs_fit, act_fit, nval_fit, best_pol, best_scl, best_bw, best_cmp, use_neural_grounding
            )
            fit_ok = (fit_pred - true_fit).pow(2).mean(dim=-1) <= (inc_fit_pred - true_fit).pow(2).mean(dim=-1)

            val_pred = self._predict_buffer_intake(
                obs_val, act_val, nval_val, cand_pol, cand_scl, cand_bw, cand_cmp, use_neural_grounding
            )
            cand_val_mse = (val_pred - true_val).pow(2).mean(dim=-1)

            accept = fit_ok & ((cand_val_mse + self.gate_margin) < best_val_mse)
            best_val_mse = torch.where(accept, cand_val_mse, best_val_mse)
            best_pol = torch.where(accept, cand_pol, best_pol)
            best_scl = torch.where(accept, cand_scl, best_scl)
            best_bw = torch.where(accept.unsqueeze(-1), cand_bw, best_bw)
            best_cmp = torch.where(accept, cand_cmp, best_cmp)
            improved_any = improved_any | accept

        self.sym_polarity.copy_(best_pol)
        self.sym_scale.copy_(best_scl)
        self.sym_band_w.copy_(best_bw)
        self.sym_compass_rad.copy_(best_cmp)
        self.accepted_rule_revisions = self.accepted_rule_revisions + improved_any.long()

    @torch.no_grad()
    def select_action_with_rules(
        self,
        curr_obs: torch.Tensor,
        raw_neural_cands_val: torch.Tensor,
        current_energy: torch.Tensor,
        motor_cost_coeff: float,
        use_neural_grounding: bool,
        exploration_rate: float = 0.05,
    ) -> torch.Tensor:
        """Selects `[B, 2]` motor command using regression-gated symbolic rules (either standalone
        `A8_symbolic` or grounded over Path-2 neural predictions `A9_hybrid`)."""
        C_act = self.candidate_actions.shape[0]
        ext_4d = curr_obs[:, : self.K * self.S].reshape(self.B, self.K, self.S)
        raw_sym = self.evaluate_symbolic_ungrounded_candidates(ext_4d, self.sym_band_w, self.sym_compass_rad)
        if use_neural_grounding:
            eff_val = self.sym_polarity.unsqueeze(1) * raw_neural_cands_val + self.sym_scale.unsqueeze(1) * raw_sym
        else:
            eff_val = self.sym_polarity.unsqueeze(1) * raw_sym

        # Low-energy conservative hazard-aversion predicate: amplify repulsion from negative options when E < caution
        low_e = (current_energy < self.sym_hazard_caution).float().unsqueeze(1)  # [B, 1]
        eff_val = torch.where(eff_val < 0.0, eff_val * (1.0 + 0.85 * low_e), eff_val)

        motor_pen = motor_cost_coeff * self.candidate_actions.pow(2).sum(dim=-1).unsqueeze(0)  # [1, 9]
        scores = eff_val - motor_pen
        best_idx = scores.argmax(dim=-1)
        chosen = self.candidate_actions[best_idx]

        if exploration_rate > 0.0:
            rand_idx = torch.randint(0, C_act, (self.B,), generator=self._rng, device=self.device)
            mask = (torch.rand(self.B, generator=self._rng, device=self.device) < exploration_rate).unsqueeze(-1)
            chosen = torch.where(mask, self.candidate_actions[rand_idx], chosen)
        return chosen
