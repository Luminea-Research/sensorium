"""Batched 2D continuous physics, individualized imperfect sensory morphologies,
non-stationary spectral drift, and planar mirror reflections for Project Sensorium (V3).

Zero circularity:
- Every resource is physically solo-harvestable.
- No ground-truth coordinates, object labels, or distortion matrices are exposed to organisms.
- Mirror reflections and external peers share identical static body spectra, so distinguishing
  self-reflection from another body requires active motor-reafference contingency.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..config import SensoriumConfig, derive_deterministic_seed


@dataclass
class SensoryMorphologyBatch:
    """Congenital individualized sensory parameters for a batch of B organisms."""

    alpha: torch.Tensor              # [B] in [0.15, 0.85]: spatial range vs. spectral precision trade-off
    sense_range: torch.Tensor        # [B]: max spatial sensing distance R(alpha)
    spectral_noise_std: torch.Tensor # [B]: receptor noise std sigma(alpha)
    heading_offset_rad: torch.Tensor # [B]: congenital angular receptor mount offset in [-pi/2, +pi/2]
    distortion_mat: torch.Tensor     # [B, S, S]: individual invertible spectral rotation + gain skew
    receptor_bias: torch.Tensor      # [B, S]: congenital channel offset
    latency_ticks: torch.Tensor      # [B] int64 in {0, 1, ..., max_latency}


def sample_sensory_morphologies(
    batch_size: int,
    cfg: SensoriumConfig,
    seed: int,
    device: torch.device,
) -> SensoryMorphologyBatch:
    """Deterministically samples B distinct, imperfect sensory morphologies."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(derive_deterministic_seed("morphology", seed))

    S = cfg.spectral_bands
    alpha = 0.15 + 0.70 * torch.rand(batch_size, generator=gen)
    # Physical bandwidth trade-off: wider range incurs higher spectral receptor blur/noise
    sense_range = 3.2 + 4.8 * alpha
    spectral_noise_std = 0.02 + 0.16 * alpha
    heading_offset_rad = (-0.5 * torch.pi) + torch.pi * torch.rand(batch_size, generator=gen)

    # Individual congenital spectral rotation/reflection matrix Q_i * diag(gain_i)
    raw_mat = torch.randn(batch_size, S, S, generator=gen)
    q_mat, r_mat = torch.linalg.qr(raw_mat)
    # Ensure proper random signs on QR columns
    diag_sign = torch.sign(torch.diagonal(r_mat, dim1=-2, dim2=-1))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    q_mat = q_mat * diag_sign.unsqueeze(-2)
    gain_skew = 0.70 + 0.70 * torch.rand(batch_size, S, generator=gen)
    distortion_mat = q_mat * gain_skew.unsqueeze(-2)

    receptor_bias = -0.20 + 0.40 * torch.rand(batch_size, S, generator=gen)
    if cfg.max_sensor_latency_ticks > 0:
        latency_ticks = torch.randint(
            0, cfg.max_sensor_latency_ticks + 1, (batch_size,), generator=gen, dtype=torch.long
        )
    else:
        latency_ticks = torch.zeros(batch_size, dtype=torch.long)

    return SensoryMorphologyBatch(
        alpha=alpha.to(device),
        sense_range=sense_range.to(device),
        spectral_noise_std=spectral_noise_std.to(device),
        heading_offset_rad=heading_offset_rad.to(device),
        distortion_mat=distortion_mat.to(device),
        receptor_bias=receptor_bias.to(device),
        latency_ticks=latency_ticks.to(device),
    )


class BatchedSensoriumArena:
    """Vectorized batch of B continuous 2D arenas with nourishing sources, deceptive toxic sinks,
    an autonomous peer decoy, and a reflective mirror wall at x = +L."""

    def __init__(
        self,
        batch_size: int,
        cfg: SensoriumConfig,
        morphology: SensoryMorphologyBatch,
        seed: int,
        device: torch.device,
        num_sources: int = 5,
        num_sinks: int = 5,
        enable_peer_and_mirror: bool = True,
    ) -> None:
        self.B = batch_size
        self.cfg = cfg
        self.morph = morphology
        self.device = device
        self.num_sources = num_sources
        self.num_sinks = num_sinks
        self.enable_peer_and_mirror = enable_peer_and_mirror

        self._rng = torch.Generator(device="cpu")
        self._rng.manual_seed(derive_deterministic_seed("arena", seed))

        L = cfg.arena_half_size
        S = cfg.spectral_bands
        self.obs_dim = cfg.num_angular_sectors * S + 5

        # Agent kinematics & Metabolic Energy Budget
        self.pos = self._rand_unif((self.B, 2), -0.7 * L, 0.7 * L)
        self.vel = torch.zeros(self.B, 2, device=device)
        self.energy = torch.full((self.B,), cfg.initial_energy, device=device)
        self.tick = 0

        # Canonical spectral prototypes (equal L2 norm so brightness alone cannot separate food vs toxin!)
        proto = torch.tensor([0.85, -0.55, 0.45, -0.35][:S], dtype=torch.float32, device=device)
        self.food_proto = proto / torch.linalg.norm(proto)
        # Deceptive toxin shares first band brightness but inverts fine spectral bands
        tox = proto.clone()
        tox[1:] = -tox[1:]
        self.toxin_proto = tox / torch.linalg.norm(tox)
        # Distinct body signature shared identically by mirror reflection AND external peer
        body_p = torch.tensor([0.30, 0.80, 0.50, 0.40][:S], dtype=torch.float32, device=device)
        self.body_proto = 1.15 * (body_p / torch.linalg.norm(body_p))

        M = num_sources + num_sinks
        self.obj_pos = self._rand_unif((self.B, M, 2), -0.88 * L, 0.88 * L)
        is_food = torch.zeros(M, dtype=torch.bool, device=device)
        is_food[:num_sources] = True
        self.obj_is_food = is_food  # [M]
        self.obj_energy_yield = torch.where(
            is_food,
            torch.tensor(0.22, device=device),
            torch.tensor(-0.22, device=device),
        )  # [M]

        # Autonomous moving peer/decoy (same static body signature as mirror reflection)
        self.peer_pos = self._rand_unif((self.B, 2), -0.6 * L, 0.6 * L)
        ang = self._rand_unif((self.B,), 0.0, 6.2831853)
        self.peer_vel = 0.75 * torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)

        # Ring buffer for individualized sensory latency tau_i in {0..max_latency}
        buf_len = cfg.max_sensor_latency_ticks + 1
        init_raw = self._compute_instant_observation(noise_scale=0.0)
        self._obs_buffer = init_raw.unsqueeze(1).repeat(1, buf_len, 1)  # [B, buf_len, obs_dim]

    def _rand_unif(self, shape: tuple[int, ...], lo: float, hi: float) -> torch.Tensor:
        u = torch.rand(shape, generator=self._rng, dtype=torch.float32)
        return (lo + (hi - lo) * u).to(self.device)

    def _compute_instant_observation(self, noise_scale: float = 1.0) -> torch.Tensor:
        """Computes egocentric K-sector distorted spectral observations + 4 proprioceptive channels."""
        L = self.cfg.arena_half_size
        K = self.cfg.num_angular_sectors
        S = self.cfg.spectral_bands
        M = self.num_sources + self.num_sinks

        # Spectral regime drift (active only when ecological regime shocks are enabled in Phase IV)
        drift_rate = 0.004 if self.cfg.enable_regime_shocks else 0.0
        drift_angle = drift_rate * float(self.tick)
        c_d, s_d = float(torch.cos(torch.tensor(drift_angle))), float(torch.sin(torch.tensor(drift_angle)))
        food_sig = self.food_proto.clone()
        tox_sig = self.toxin_proto.clone()
        if S >= 3:
            food_sig[1], food_sig[2] = c_d * self.food_proto[1] - s_d * self.food_proto[2], s_d * self.food_proto[1] + c_d * self.food_proto[2]
            tox_sig[1], tox_sig[2] = c_d * self.toxin_proto[1] - s_d * self.toxin_proto[2], s_d * self.toxin_proto[1] + c_d * self.toxin_proto[2]

        obj_specs = torch.where(
            self.obj_is_food.view(1, M, 1),
            food_sig.view(1, 1, S).expand(self.B, M, S),
            tox_sig.view(1, 1, S).expand(self.B, M, S),
        )
        all_pos = self.obj_pos
        all_specs = obj_specs

        if self.enable_peer_and_mirror:
            extras_pos = [self.peer_pos.unsqueeze(1)]
            extras_spec = [self.body_proto.view(1, 1, S).expand(self.B, 1, S)]
            if self.cfg.enable_mirror_wall:
                # Planar mirror at x = +L reflects agent position to (2L - x, y)
                mirror_x = 2.0 * L - self.pos[:, 0]
                mirror_pos = torch.stack([mirror_x, self.pos[:, 1]], dim=-1).unsqueeze(1)
                extras_pos.append(mirror_pos)
                extras_spec.append(self.body_proto.view(1, 1, S).expand(self.B, 1, S))
            all_pos = torch.cat([all_pos] + extras_pos, dim=1)
            all_specs = torch.cat([all_specs] + extras_spec, dim=1)

        # Relative vectors [B, M_tot, 2] rotated by organism i's congenital angular receptor offset
        rel = all_pos - self.pos.unsqueeze(1)
        dist = torch.linalg.norm(rel, dim=-1).clamp(min=1e-4)  # [B, M_tot]
        raw_angles = torch.atan2(rel[..., 1], rel[..., 0]) + self.morph.heading_offset_rad.unsqueeze(1)
        wrapped_angles = torch.remainder(raw_angles + torch.pi, 2.0 * torch.pi)
        sector_idx = torch.floor((wrapped_angles / (2.0 * torch.pi)) * K).long().clamp(0, K - 1)

        # Steep inverse-square optical looming gated by organism's personal sense_range R(alpha_i)
        r_max = self.morph.sense_range.unsqueeze(1)  # [B, 1]
        in_range = (dist <= r_max).float()
        atten = (1.0 / (1.0 + (dist / 1.45) ** 2)) * in_range  # [B, M_tot]

        weighted_specs = all_specs * atten.unsqueeze(-1)  # [B, M_tot, S]
        sector_true = torch.zeros(self.B, K, S, device=self.device)
        sector_true.scatter_add_(1, sector_idx.unsqueeze(-1).expand(-1, -1, S), weighted_specs)

        # Apply organism i's congenital spectral distortion D_i, bias b_i, bandwidth noise, and saturation
        # sector_true: [B, K, S], distortion_mat: [B, S, S] -> bmm with transpose
        distorted = torch.bmm(sector_true, self.morph.distortion_mat.transpose(1, 2))
        active_mask = (sector_true.abs().sum(dim=-1, keepdim=True) > 1e-5).float()
        distorted = distorted + active_mask * self.morph.receptor_bias.unsqueeze(1)

        if noise_scale > 0.0:
            noise_cpu = torch.randn((self.B, K, S), generator=self._rng, dtype=torch.float32).to(self.device)
            distorted = distorted + (noise_scale * self.morph.spectral_noise_std.view(self.B, 1, 1)) * noise_cpu

        extero = torch.tanh(distorted).reshape(self.B, K * S)

        # 5 non-oracle proprioceptive/vestibular channels: wall proximity & egocentric body-frame velocity
        east_prox = torch.exp(-(L - self.pos[:, 0]).clamp(min=0.0) / 2.0)
        west_prox = torch.exp(-(self.pos[:, 0] + L).clamp(min=0.0) / 2.0)
        ns_prox = torch.exp(-(L - self.pos[:, 1].abs()).clamp(min=0.0) / 2.0)
        c_h = torch.cos(self.morph.heading_offset_rad)
        s_h = torch.sin(self.morph.heading_offset_rad)
        vx_ego = torch.tanh((c_h * self.vel[:, 0] - s_h * self.vel[:, 1]) / 2.0)
        vy_ego = torch.tanh((s_h * self.vel[:, 0] + c_h * self.vel[:, 1]) / 2.0)
        proprio = torch.stack([east_prox, west_prox, ns_prox, vx_ego, vy_ego], dim=-1)

        return torch.cat([extero, proprio], dim=-1)  # [B, obs_dim]

    def current_observation(self) -> torch.Tensor:
        """Returns each organism's latency-delayed sensory vector o_i(t - tau_i)."""
        idx = self.morph.latency_ticks.view(self.B, 1, 1).expand(self.B, 1, self.obs_dim)
        return self._obs_buffer.gather(1, idx).squeeze(1)

    def step(self, motor_cmd: torch.Tensor, noise_scale: float = 1.0) -> dict[str, torch.Tensor]:
        """Advances continuous kinematics, harvesting, metabolic energy budget, and delayed sensors."""
        L = self.cfg.arena_half_size
        dt = self.cfg.dt
        u = torch.clamp(motor_cmd, -1.5, 1.5)

        # Conservative pre-move chemotactic potential (zero energy for stationary organisms or closed loops)
        dists_before = torch.linalg.norm(self.obj_pos - self.pos.unsqueeze(1), dim=-1)  # [B, M]
        phi_before = (torch.exp(-((dists_before / 1.75) ** 2)) * self.obj_energy_yield.unsqueeze(0)).sum(dim=-1)

        self.vel = self.cfg.velocity_damping * self.vel + u * dt
        self.pos = self.pos + self.vel * dt

        # Elastic wall reflection inside [-L, +L]^2
        over_hi = self.pos > L
        over_lo = self.pos < -L
        self.vel = torch.where(over_hi | over_lo, -0.6 * self.vel, self.vel)
        self.pos = self.pos.clamp(-L, L)

        # Advance autonomous peer/decoy
        if self.enable_peer_and_mirror:
            self.peer_pos = self.peer_pos + self.peer_vel * dt
            p_hi = self.peer_pos > 0.85 * L
            p_lo = self.peer_pos < -0.85 * L
            self.peer_vel = torch.where(p_hi | p_lo, -self.peer_vel, self.peer_vel)
            self.peer_pos = self.peer_pos.clamp(-0.85 * L, 0.85 * L)

        # Post-move conservative chemotactic flux + core harvest consumption (r < 0.95)
        dists_after = torch.linalg.norm(self.obj_pos - self.pos.unsqueeze(1), dim=-1)  # [B, M]
        phi_after = (torch.exp(-((dists_after / 1.75) ** 2)) * self.obj_energy_yield.unsqueeze(0)).sum(dim=-1)
        flux_intake = 1.25 * (phi_after - phi_before)

        core_hit_mask = dists_after < 0.95  # [B, M]
        core_intake = (core_hit_mask.float() * self.obj_energy_yield.unsqueeze(0)).sum(dim=-1)
        intake = core_intake + flux_intake

        food_hits = (core_hit_mask & self.obj_is_food.unsqueeze(0)).sum(dim=-1)
        toxin_hits = (core_hit_mask & (~self.obj_is_food).unsqueeze(0)).sum(dim=-1)

        # Respawn any core-consumed object at a fresh random location (prevents spatial memorization)
        if core_hit_mask.any():
            fresh_pos = self._rand_unif(self.obj_pos.shape, -0.88 * L, 0.88 * L)
            self.obj_pos = torch.where(core_hit_mask.unsqueeze(-1), fresh_pos, self.obj_pos)

        # Exact Metabolic Energy Budget update
        motor_cost = self.cfg.motor_cost_coeff * (u * u).sum(dim=-1)
        net_delta = intake - self.cfg.basal_metabolic_drain - motor_cost
        self.energy = (self.energy + net_delta).clamp(min=0.0)

        self.tick += 1
        fresh_obs = self._compute_instant_observation(noise_scale=noise_scale)
        # Shift ring buffer: index 0 = newest (latency 0), index 1 = 1 tick ago, etc.
        self._obs_buffer = torch.cat([fresh_obs.unsqueeze(1), self._obs_buffer[:, :-1, :]], dim=1)
        delayed_obs = self.current_observation()

        return {
            "obs": delayed_obs,
            "intake": intake,
            "food_hits": food_hits,
            "toxin_hits": toxin_hits,
            "motor_cost": motor_cost,
            "net_energy_delta": net_delta,
            "energy": self.energy.clone(),
        }
