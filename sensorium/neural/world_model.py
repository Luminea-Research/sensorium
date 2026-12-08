"""Batched Per-Organism Modular Recurrent Sensorimotor World Model (`M1` + `M2` + `M4`)
for Project Sensorium (V3).

Architectural separation of Level-1 vs. Level-2 parameters:
- `innate_*` tensors (`[B, ...]`) represent congenital parameters (Level 2: heritable across generations).
- `fast_*` tensors (`[B, ...]`) represent lifetime synaptic plasticity (Level 1: zeroed at birth,
  adapted exclusively via self-supervised forward sensorimotor & metabolic outcome prediction error).
- `M1` applies a per-organism trichromatic photoreceptor layer (`cone_dim = 3`) across the K angular
  ommatidia (calibrating congenital spectral distortion D_i and bias b_i) before recurrent integration.
- `M2` uses a compact low-rank bilinear Kronecker head `([cone_flat, h_proj] (x) [u_x, u_y, 1])`,
  avoiding multiplicative saddle points while preventing small-sample overfitting.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from ..config import derive_deterministic_seed


class BatchedSensorimotorWorldModel(nn.Module):
    """Per-organism batched neural world model executing B independent organisms in parallel via `bmm`."""

    def __init__(
        self,
        batch_size: int,
        obs_dim: int,
        num_sectors: int = 12,
        spectral_bands: int = 4,
        cone_dim: int = 3,
        action_dim: int = 2,
        latent_dim: int = 32,
        hidden_dim: int = 32,
        h_proj_dim: int = 16,
        seed: int = 1,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.B = batch_size
        self.obs_dim = obs_dim
        self.num_sectors = num_sectors
        self.spectral_bands = spectral_bands
        self.proprio_dim = obs_dim - (num_sectors * spectral_bands)
        self.cone_dim = cone_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.h_proj_dim = h_proj_dim
        self.device = device or torch.device("cpu")

        gen = torch.Generator(device="cpu")
        gen.manual_seed(derive_deterministic_seed("neural_init", seed))

        def _init_w(d_in: int, d_out: int, gain: float = 1.0) -> torch.Tensor:
            bound = gain / math.sqrt(max(1, d_in))
            t = -bound + 2.0 * bound * torch.rand((batch_size, d_in, d_out), generator=gen, dtype=torch.float32)
            return t.to(self.device)

        def _init_b(d_out: int) -> torch.Tensor:
            return torch.zeros((batch_size, 1, d_out), dtype=torch.float32, device=self.device)

        # Module M1: Per-organism trichromatic photoreceptor layer (shared across K angular sectors of organism b)
        self.register_buffer("innate_cone_w", _init_w(spectral_bands, cone_dim, gain=1.2))
        self.register_buffer("innate_cone_b", _init_b(cone_dim))

        self.cone_flat_dim = num_sectors * cone_dim
        enc_in = self.cone_flat_dim + self.proprio_dim
        self.register_buffer("innate_enc_w", _init_w(enc_in, latent_dim))
        self.register_buffer("innate_enc_b", _init_b(latent_dim))

        # Module M2a: Recurrent working memory (Batched GRU) + compact projection
        gru_in = latent_dim + action_dim
        self.register_buffer("innate_gru_ih_w", _init_w(gru_in, 3 * hidden_dim))
        self.register_buffer("innate_gru_hh_w", _init_w(hidden_dim, 3 * hidden_dim))
        self.register_buffer("innate_gru_b", _init_b(3 * hidden_dim))

        self.register_buffer("innate_hproj_w", _init_w(hidden_dim, h_proj_dim))
        self.register_buffer("innate_hproj_b", _init_b(h_proj_dim))

        # Module M2b: Compact Bilinear Kronecker heads (< 160 features to prevent small-sample overfitting):
        # - `fwd_w` operates on `[cone_flat (36), sector_rms (12), proprio (5)] (x) [u_x, u_y, 1]` (159 features),
        #   where `sector_rms` preserves non-metabolic mirror/peer body intensity independent of valence cones.
        # - `val_w` operates on `[cone_flat (36), h_proj (16)] (x) [u_x, u_y, 1]` (156 features).
        fwd_state_dim = self.cone_flat_dim + num_sectors + self.proprio_dim
        fwd_bilin_dim = fwd_state_dim * (action_dim + 1)

        inn_fwd = torch.zeros((batch_size, fwd_state_dim, action_dim + 1, obs_dim), dtype=torch.float32, device=self.device)
        inn_fwd[:, :, -1, :] = _init_w(fwd_state_dim, obs_dim, gain=0.10)
        self.register_buffer("innate_fwd_w", inn_fwd.reshape(batch_size, fwd_bilin_dim, obs_dim))
        self.register_buffer("innate_fwd_b", _init_b(obs_dim))

        val_state_dim = self.cone_flat_dim + h_proj_dim
        val_bilin_dim = val_state_dim * (action_dim + 1)

        inn_val = torch.zeros((batch_size, val_state_dim, action_dim + 1, 1), dtype=torch.float32, device=self.device)
        inn_val[:, :, -1, :] = _init_w(val_state_dim, 1, gain=0.10)
        self.register_buffer("innate_val_w", inn_val.reshape(batch_size, val_bilin_dim, 1))
        self.register_buffer("innate_val_b", _init_b(1))

        # Level-1 Lifetime Plasticity Deltas (strictly zero at birth)
        self.fast_cone_w = nn.Parameter(torch.zeros_like(self.innate_cone_w))
        self.fast_cone_b = nn.Parameter(torch.zeros_like(self.innate_cone_b))
        self.fast_enc_w = nn.Parameter(torch.zeros_like(self.innate_enc_w))
        self.fast_enc_b = nn.Parameter(torch.zeros_like(self.innate_enc_b))
        self.fast_gru_ih_w = nn.Parameter(torch.zeros_like(self.innate_gru_ih_w))
        self.fast_gru_hh_w = nn.Parameter(torch.zeros_like(self.innate_gru_hh_w))
        self.fast_gru_b = nn.Parameter(torch.zeros_like(self.innate_gru_b))
        self.fast_hproj_w = nn.Parameter(torch.zeros_like(self.innate_hproj_w))
        self.fast_hproj_b = nn.Parameter(torch.zeros_like(self.innate_hproj_b))
        self.fast_fwd_w = nn.Parameter(torch.zeros_like(self.innate_fwd_w))
        self.fast_fwd_b = nn.Parameter(torch.zeros_like(self.innate_fwd_b))
        self.fast_val_w = nn.Parameter(torch.zeros_like(self.innate_val_w))
        self.fast_val_b = nn.Parameter(torch.zeros_like(self.innate_val_b))

        # Candidate motor compass thrusts for model-based active planning (8 directions + coast)
        angles = [2.0 * math.pi * k / 8.0 for k in range(8)]
        dirs = [[1.35 * math.cos(a), 1.35 * math.sin(a)] for a in angles] + [[0.0, 0.0]]
        self.register_buffer("candidate_actions", torch.tensor(dirs, dtype=torch.float32, device=self.device))

        # Level-2 evolvable meta-plasticity log-learning-rates per module [cone, gru_stack, fwd, val]
        # Registered after all RNG draws so Phase-I seed trajectories remain bit-for-bit identical.
        self.register_buffer(
            "innate_log_lr",
            torch.full((batch_size, 4), math.log(0.006), dtype=torch.float32, device=self.device),
        )

    def clone_innate_from(self, other: "BatchedSensorimotorWorldModel") -> None:
        with torch.no_grad():
            for name, buf in self.named_buffers():
                if name.startswith("innate_"):
                    buf.copy_(getattr(other, name))
            self.reset_lifetime_plasticity()

    def reset_lifetime_plasticity(self) -> None:
        with torch.no_grad():
            for p in self.parameters():
                p.zero_()

    def init_hidden(self) -> torch.Tensor:
        return torch.zeros(self.B, self.hidden_dim, dtype=torch.float32, device=self.device)

    def _extract_cone_features(self, obs: torch.Tensor, scale: float) -> torch.Tensor:
        """Applies per-organism spectral photoreceptor layer across all K angular sectors -> [B, K, cone_dim]."""
        K, S = self.num_sectors, self.spectral_bands
        ext = obs[:, : K * S].reshape(self.B, K, S)
        cw = self.innate_cone_w + scale * self.fast_cone_w
        cb = self.innate_cone_b + scale * self.fast_cone_b
        active_sec = (ext.abs().sum(dim=-1, keepdim=True) > 1e-5).float()
        return torch.tanh(torch.bmm(ext, cw) + cb) * active_sec

    def encode_and_step_rnn(
        self,
        obs: torch.Tensor,
        prev_efference: torch.Tensor,
        h_prev: torch.Tensor,
        use_plasticity: bool = True,
    ) -> torch.Tensor:
        scale = 1.0 if use_plasticity else 0.0
        K, S = self.num_sectors, self.spectral_bands
        cone_feat = self._extract_cone_features(obs, scale)  # [B, K, cone_dim]
        proprio = obs[:, K * S :]
        enc_inp = torch.cat([cone_feat.reshape(self.B, self.cone_flat_dim), proprio], dim=-1)

        ew = self.innate_enc_w + scale * self.fast_enc_w
        eb = self.innate_enc_b + scale * self.fast_enc_b
        z = torch.tanh(torch.bmm(enc_inp.unsqueeze(1), ew) + eb).squeeze(1)

        x_in = torch.cat([z, prev_efference], dim=-1).unsqueeze(1)
        ih_w = self.innate_gru_ih_w + scale * self.fast_gru_ih_w
        hh_w = self.innate_gru_hh_w + scale * self.fast_gru_hh_w
        gb = self.innate_gru_b + scale * self.fast_gru_b

        gates_x = torch.bmm(x_in, ih_w).squeeze(1) + gb.squeeze(1)
        gates_h = torch.bmm(h_prev.unsqueeze(1), hh_w).squeeze(1)

        H = self.hidden_dim
        xr, xz, xn = gates_x[:, :H], gates_x[:, H : 2 * H], gates_x[:, 2 * H :]
        hr, hz, hn = gates_h[:, :H], gates_h[:, H : 2 * H], gates_h[:, 2 * H :]

        r_gate = torch.sigmoid(xr + hr)
        z_gate = torch.sigmoid(xz + hz)
        n_cand = torch.tanh(xn + r_gate * hn)
        return (1.0 - z_gate) * n_cand + z_gate * h_prev

    def predict_next(
        self,
        curr_obs: torch.Tensor,
        h_curr: torch.Tensor,
        candidate_action: torch.Tensor,
        use_plasticity: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compact bilinear outer-product forward prediction of (o_{t+1}, intake_{t+1})."""
        scale = 1.0 if use_plasticity else 0.0
        hpw = self.innate_hproj_w + scale * self.fast_hproj_w
        hpb = self.innate_hproj_b + scale * self.fast_hproj_b
        fw = self.innate_fwd_w + scale * self.fast_fwd_w
        fb = self.innate_fwd_b + scale * self.fast_fwd_b
        vw = self.innate_val_w + scale * self.fast_val_w
        vb = self.innate_val_b + scale * self.fast_val_b

        K, S = self.num_sectors, self.spectral_bands
        cone_flat = self._extract_cone_features(curr_obs, scale).reshape(self.B, self.cone_flat_dim)
        sector_rms = curr_obs[:, : K * S].reshape(self.B, K, S).pow(2).mean(dim=-1).add(1e-6).sqrt()
        proprio = curr_obs[:, K * S :]
        h_proj = torch.tanh(torch.bmm(h_curr.unsqueeze(1), hpw) + hpb).squeeze(1)

        fwd_state = torch.cat([cone_flat, sector_rms, proprio], dim=-1)  # [B, 53] -> 159 bilin features
        val_state = torch.cat([cone_flat, h_proj], dim=-1)               # [B, 52] -> 156 bilin features

        squeeze_seq = candidate_action.dim() == 2
        if squeeze_seq:
            u_seq = candidate_action.unsqueeze(1)
            sf_seq = fwd_state.unsqueeze(1)
            sv_seq = val_state.unsqueeze(1)
            base_obs = curr_obs.unsqueeze(1)
        else:
            C = candidate_action.shape[1]
            u_seq = candidate_action
            sf_seq = fwd_state.unsqueeze(1).expand(-1, C, -1)
            sv_seq = val_state.unsqueeze(1).expand(-1, C, -1)
            base_obs = curr_obs.unsqueeze(1).expand(-1, C, -1)

        ones = torch.ones(u_seq.shape[0], u_seq.shape[1], 1, device=self.device, dtype=u_seq.dtype)
        u_aug = torch.cat([u_seq, ones], dim=-1)

        bilin_fwd = (sf_seq.unsqueeze(-1) * u_aug.unsqueeze(-2)).reshape(self.B, u_seq.shape[1], -1)
        bilin_val = (sv_seq.unsqueeze(-1) * u_aug.unsqueeze(-2)).reshape(self.B, u_seq.shape[1], -1)

        delta_obs = torch.tanh(torch.bmm(bilin_fwd, fw) + fb)
        pred_obs = (base_obs + delta_obs).clamp(-1.0, 1.0)
        pred_val = (torch.bmm(bilin_val, vw) + vb).squeeze(-1)

        if squeeze_seq:
            return pred_obs.squeeze(1), pred_val.squeeze(1)
        return pred_obs, pred_val

    @torch.no_grad()
    def select_action(
        self,
        curr_obs: torch.Tensor,
        h_curr: torch.Tensor,
        motor_cost_coeff: float,
        exploration_rate: float = 0.0,
        rng: torch.Generator | None = None,
        use_plasticity: bool = True,
    ) -> torch.Tensor:
        C = self.candidate_actions.shape[0]
        cands = self.candidate_actions.unsqueeze(0).expand(self.B, C, -1)
        pred_obs, pred_val = self.predict_next(curr_obs, h_curr, cands, use_plasticity=use_plasticity)

        coast_obs = pred_obs[:, -1:, :]
        epistemic_salience = (pred_obs - coast_obs).pow(2).mean(dim=-1)
        motor_penalty = motor_cost_coeff * cands.pow(2).sum(dim=-1)
        scores = pred_val - motor_penalty + (0.20 * exploration_rate) * epistemic_salience

        best_idx = scores.argmax(dim=-1)
        chosen = self.candidate_actions[best_idx]

        if exploration_rate > 0.0 and rng is not None:
            rng_dev = rng.device
            rand_idx = torch.randint(0, C, (self.B,), generator=rng, device=rng_dev).to(self.device)
            explore_mask = (torch.rand(self.B, generator=rng, device=rng_dev) < exploration_rate).to(self.device).unsqueeze(-1)
            chosen = torch.where(explore_mask, self.candidate_actions[rand_idx], chosen)

        return chosen

    def parameter_count_per_organism(self) -> int:
        return sum(p.numel() // self.B for p in self.parameters())
