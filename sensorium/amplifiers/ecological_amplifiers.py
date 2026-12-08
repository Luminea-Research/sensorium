"""Pure-CUDA Ecological Amplifiers for Project Sensorium (V3 — Phase IV):
  1. Frequency-Dependent Red-Queen Pathogens (`RedQueenPathogenTracker`, ablated via `A5_no_pathogen`)
  2. Episodic Spectral Regime Shocks (`RegimeShockArena`, ablated via `A6_no_shock`)

Zero Circularity:
- Pathogen virulence depends strictly on physical phenotypic similarity between an organism's
  expressed invariant functional profile (sorted singular values & spectral-motor invariants of its
  compiled network, so gauge permutations cannot trivially fake diversity!) and an evolving
  per-world pathogen strain tracking the previous generation's dominant host phenotype cluster,
  modulated by local phenotypic crowding (monoclonal density vulnerability).
- Episodic regime shocks abruptly invert or rotate environmental food/toxin spectra mid-lifetime,
  penalizing rigid zero-plasticity specialists without leaking shock timestamps to organisms.
"""

from __future__ import annotations

import math

import torch

from ..config import SensoriumConfig, derive_deterministic_seed
from ..neural import BatchedSensorimotorWorldModel
from ..world import SensoryMorphologyBatch


@torch.no_grad()
def extract_gauge_invariant_phenotype(
    model: BatchedSensorimotorWorldModel,
) -> torch.Tensor:
    """Computes a permutation- and sign-gauge-invariant 16D expressed phenotype signature `[B, 16]`
    from each organism's compiled innate network (`innate_cone_w`, `innate_gru_hh_w`, `innate_val_w`).

    Why gauge-invariant? Because two monoclonal clones whose hidden neurons were merely relabeled by a
    permutation matrix P compute the EXACT same biological phenotype and must share identical pathogen
    susceptibility! Using sorted singular values & Gram-matrix invariants ensures only genuine functional
    genetic diversity escapes pathogen lock-on."""
    B = model.B
    # 1. Cone Gram matrix `cone_w @ cone_w^T` [B, S=4, S=4] is invariant under B_3 signed permutations!
    cw = model.innate_cone_w  # [B, 4, 3]
    gram_cone = torch.bmm(cw, cw.transpose(1, 2)).reshape(B, 16)[:, [0, 1, 2, 3, 5, 6, 7, 10, 11, 15]]  # 10 upper-tri entries

    # 2. Sorted singular values of recurrent hidden-to-hidden matrix [B, H, 3H] (invariant under S_H!)
    sv_gru = torch.linalg.svdvals(model.innate_gru_hh_w)[:, :3]  # [B, 3]

    # 3. Meta-plasticity log-learning-rate profile (first 3 modules) [B, 3]
    lr_prof = model.innate_log_lr[:, :3] - math.log(0.0035)

    raw_sig = torch.cat([gram_cone, sv_gru, lr_prof], dim=-1)  # [B, 16]
    return raw_sig / torch.linalg.norm(raw_sig, dim=-1, keepdim=True).clamp(min=1e-5)


class RedQueenPathogenEngine:
    """Per-world coevolving frequency-dependent pathogen strain (`[W, 16]`) operating purely on GPU."""

    def __init__(
        self,
        num_worlds: int,
        phenotype_dim: int = 16,
        adaptation_rate: float = 0.75,
        virulence_scale: float = 0.52,
        kernel_sigma: float = 0.13,
        device: torch.device | None = None,
    ) -> None:
        self.W = num_worlds
        self.D = phenotype_dim
        self.adaptation_rate = adaptation_rate
        self.virulence_scale = virulence_scale
        self.kernel_sigma = kernel_sigma
        self.device = device or torch.device("cpu")
        self.strain_vec = torch.zeros((num_worlds, phenotype_dim), dtype=torch.float32, device=self.device)
        self.initialized = False

    @torch.no_grad()
    def evaluate_and_coevolve(
        self,
        phenotypes_wb: torch.Tensor,
        alive_wb: torch.Tensor,
    ) -> torch.Tensor:
        """Computes per-organism metabolic pathogen drain `[W, B]` from:
          1. Strain match: Gaussian similarity to current world pathogen strain `strain_vec[w]`, AND
          2. Monoclonal crowding: Mean pairwise Gaussian similarity to surviving conspecifics in world w
             (epidemic transmission thrives in genetically uniform monoclonal populations!).
        Then coevolves `strain_vec[w]` toward the dominant surviving host phenotype of world w."""
        W, B, D = phenotypes_wb.shape
        assert (W, D) == (self.W, self.D)

        if not self.initialized:
            # Initialize pathogen strain near G0 founder mean
            mean_g0 = phenotypes_wb.mean(dim=1)
            self.strain_vec = mean_g0 / torch.linalg.norm(mean_g0, dim=-1, keepdim=True).clamp(min=1e-5)
            self.initialized = True

        # 1. Host-to-strain susceptibility [W, B]
        dist_sq_strain = (phenotypes_wb - self.strain_vec.unsqueeze(1)).pow(2).sum(dim=-1)
        strain_hit = torch.exp(-dist_sq_strain / (2.0 * (self.kernel_sigma ** 2)))  # [W, B] in (0, 1]

        # 2. Frequency-dependent monoclonal crowding transmission [W, B, B]
        diff_pair = phenotypes_wb.unsqueeze(2) - phenotypes_wb.unsqueeze(1)  # [W, B, B, D]
        dist_sq_pair = diff_pair.pow(2).sum(dim=-1)                          # [W, B, B]
        alive_pair = alive_wb.float().unsqueeze(1)                           # [W, 1, B]
        crowd_density = (
            torch.exp(-dist_sq_pair / (2.0 * (self.kernel_sigma ** 2))) * alive_pair
        ).sum(dim=-1) / max(1.0, float(B))  # [W, B] in (0, 1]

        # Combined epidemic metabolic drain: nonlinearly virulent on monoclonally crowded matching hosts
        drain = self.virulence_scale * (0.45 * strain_hit + 0.55 * crowd_density.pow(1.5)) * alive_wb.float()

        # Coevolve pathogen strain toward the MODAL (most monoclonally crowded) surviving host in each world!
        # (Avoids the geometric centroid fallacy where average of two clusters sits in empty space.)
        masked_crowd = torch.where(alive_wb, crowd_density, torch.full_like(crowd_density, -1.0))
        modal_idx = masked_crowd.argmax(dim=1)  # [W]
        gather_idx = modal_idx.view(W, 1, 1).expand(W, 1, D)
        modal_host = phenotypes_wb.gather(1, gather_idx).squeeze(1)  # [W, D]
        modal_host = modal_host / torch.linalg.norm(modal_host, dim=-1, keepdim=True).clamp(min=1e-5)

        updated = (1.0 - self.adaptation_rate) * self.strain_vec + self.adaptation_rate * modal_host
        self.strain_vec = updated / torch.linalg.norm(updated, dim=-1, keepdim=True).clamp(min=1e-5)

        return drain


class PureCudaRegimeShockArena:
    """Fast pure-CUDA vectorized 2D arena (`[B_tot, ...]`, zero CPU-GPU tick syncs) supporting
    toggleable mid-lifetime **Episodic Spectral Regime Shocks** (abrupt inversion of food/toxin
    fine spectral bands at `shock_tick`, keeping brightness band 0 equal-norm!)."""

    def __init__(
        self,
        batch_size: int,
        cfg: SensoriumConfig,
        morphology: SensoryMorphologyBatch,
        seed: int,
        device: torch.device,
        num_sources: int = 5,
        num_sinks: int = 5,
        enable_shock: bool = False,
        shock_tick: int = 160,
    ) -> None:
        self.B = batch_size
        self.cfg = cfg
        self.morph = morphology
        self.device = device
        self.num_sources = num_sources
        self.num_sinks = num_sinks
        self.M = num_sources + num_sinks
        self.enable_shock = enable_shock
        self.shock_tick = shock_tick

        self._rng = torch.Generator(device=device)
        self._rng.manual_seed(derive_deterministic_seed("phase4_cuda_arena", seed))

        L = cfg.arena_half_size
        S = cfg.spectral_bands
        self.obs_dim = cfg.num_angular_sectors * S + 5

        self.pos = self._rand_unif((self.B, 2), -0.70 * L, 0.70 * L)
        self.vel = torch.zeros((self.B, 2), dtype=torch.float32, device=device)
        self.energy = torch.full((self.B,), cfg.initial_energy, dtype=torch.float32, device=device)
        self.tick = 0

        proto = torch.tensor([0.85, -0.55, 0.45, -0.35][:S], dtype=torch.float32, device=device)
        self.food_proto = proto / torch.linalg.norm(proto)
        tox = proto.clone()
        tox[1:] = -tox[1:]
        self.toxin_proto = tox / torch.linalg.norm(tox)

        self.obj_pos = self._rand_unif((self.B, self.M, 2), -0.88 * L, 0.88 * L)
        is_food = torch.zeros(self.M, dtype=torch.bool, device=device)
        is_food[:num_sources] = True
        self.obj_is_food = is_food
        self.obj_energy_yield = torch.where(
            is_food,
            torch.tensor(0.24, device=device),
            torch.tensor(-0.24, device=device),
        )

        self._pre_shock_specs = torch.where(
            is_food.view(1, self.M, 1),
            self.food_proto.view(1, 1, S).expand(self.B, self.M, S),
            self.toxin_proto.view(1, 1, S).expand(self.B, self.M, S),
        ).contiguous()
        # Post-shock regime: nourishing and toxic fine spectral signatures swap (abrupt ecological inversion!)
        self._post_shock_specs = torch.where(
            is_food.view(1, self.M, 1),
            self.toxin_proto.view(1, 1, S).expand(self.B, self.M, S),
            self.food_proto.view(1, 1, S).expand(self.B, self.M, S),
        ).contiguous()

    def _rand_unif(self, shape: tuple[int, ...], lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(shape, generator=self._rng, dtype=torch.float32, device=self.device)

    def current_observation(self, noise_scale: float = 0.40) -> torch.Tensor:
        L = self.cfg.arena_half_size
        K = self.cfg.num_angular_sectors
        S = self.cfg.spectral_bands

        in_shock_regime = self.enable_shock and (self.tick >= self.shock_tick)
        obj_specs = self._post_shock_specs if in_shock_regime else self._pre_shock_specs

        rel = self.obj_pos - self.pos.unsqueeze(1)  # [B, M, 2]
        dist = torch.linalg.norm(rel, dim=-1).clamp(min=1e-4)
        raw_ang = torch.atan2(rel[..., 1], rel[..., 0]) + self.morph.heading_offset_rad.unsqueeze(1)
        wrapped = torch.remainder(raw_ang + math.pi, 2.0 * math.pi)
        sec_idx = torch.floor((wrapped / (2.0 * math.pi)) * K).long().clamp(0, K - 1)

        r_max = self.morph.sense_range.unsqueeze(1)
        in_range = (dist <= r_max).float()
        atten = (1.0 / (1.0 + (dist / 1.45) ** 2)) * in_range
        weighted = obj_specs * atten.unsqueeze(-1)

        sector_true = torch.zeros((self.B, K, S), dtype=torch.float32, device=self.device)
        sector_true.scatter_add_(1, sec_idx.unsqueeze(-1).expand(-1, -1, S), weighted)

        distorted = torch.bmm(sector_true, self.morph.distortion_mat.transpose(1, 2))
        active_mask = (sector_true.abs().sum(dim=-1, keepdim=True) > 1e-5).float()
        distorted = distorted + active_mask * self.morph.receptor_bias.unsqueeze(1)

        if noise_scale > 0.0:
            noise = torch.randn((self.B, K, S), generator=self._rng, dtype=torch.float32, device=self.device)
            distorted = distorted + (noise_scale * self.morph.spectral_noise_std.view(self.B, 1, 1)) * noise

        extero = torch.tanh(distorted).reshape(self.B, K * S)

        east_p = torch.exp(-(L - self.pos[:, 0]).clamp(min=0.0) / 2.0)
        west_p = torch.exp(-(self.pos[:, 0] + L).clamp(min=0.0) / 2.0)
        ns_p = torch.exp(-(L - self.pos[:, 1].abs()).clamp(min=0.0) / 2.0)
        c_h = torch.cos(self.morph.heading_offset_rad)
        s_h = torch.sin(self.morph.heading_offset_rad)
        vx_ego = torch.tanh((c_h * self.vel[:, 0] - s_h * self.vel[:, 1]) / 2.0)
        vy_ego = torch.tanh((s_h * self.vel[:, 0] + c_h * self.vel[:, 1]) / 2.0)
        proprio = torch.stack([east_p, west_p, ns_p, vx_ego, vy_ego], dim=-1)

        return torch.cat([extero, proprio], dim=-1)

    def step_macro(self, motor_cmd: torch.Tensor, substeps: int = 2, noise_scale: float = 0.40) -> dict[str, torch.Tensor]:
        L = self.cfg.arena_half_size
        dt = self.cfg.dt
        u = torch.clamp(motor_cmd, -1.5, 1.5)

        tot_intake = torch.zeros(self.B, dtype=torch.float32, device=self.device)
        tot_net = torch.zeros(self.B, dtype=torch.float32, device=self.device)
        tot_food = torch.zeros(self.B, dtype=torch.long, device=self.device)
        tot_tox = torch.zeros(self.B, dtype=torch.long, device=self.device)

        for _ in range(substeps):
            d_before = torch.linalg.norm(self.obj_pos - self.pos.unsqueeze(1), dim=-1)
            phi_before = (torch.exp(-((d_before / 1.75) ** 2)) * self.obj_energy_yield.unsqueeze(0)).sum(dim=-1)

            self.vel = self.cfg.velocity_damping * self.vel + u * dt
            self.pos = self.pos + self.vel * dt
            over_hi = self.pos > L
            over_lo = self.pos < -L
            self.vel = torch.where(over_hi | over_lo, -0.6 * self.vel, self.vel)
            self.pos = self.pos.clamp(-L, L)

            d_after = torch.linalg.norm(self.obj_pos - self.pos.unsqueeze(1), dim=-1)
            phi_after = (torch.exp(-((d_after / 1.75) ** 2)) * self.obj_energy_yield.unsqueeze(0)).sum(dim=-1)
            flux = 1.25 * (phi_after - phi_before)

            hits = d_after < 0.95
            core = (hits.float() * self.obj_energy_yield.unsqueeze(0)).sum(dim=-1)
            inc = core + flux

            f_hits = (hits & self.obj_is_food.unsqueeze(0)).sum(dim=-1)
            t_hits = (hits & (~self.obj_is_food).unsqueeze(0)).sum(dim=-1)

            fresh = self._rand_unif(self.obj_pos.shape, -0.88 * L, 0.88 * L)
            self.obj_pos = torch.where(hits.unsqueeze(-1), fresh, self.obj_pos)

            m_cost = self.cfg.motor_cost_coeff * (u * u).sum(dim=-1)
            net_d = inc - self.cfg.basal_metabolic_drain - m_cost
            self.energy = (self.energy + net_d).clamp(min=0.0)

            tot_intake = tot_intake + inc
            tot_net = tot_net + net_d
            tot_food = tot_food + f_hits
            tot_tox = tot_tox + t_hits
            self.tick += 1

        obs = self.current_observation(noise_scale=noise_scale)
        return {
            "obs": obs,
            "intake": tot_intake,
            "food_hits": tot_food,
            "toxin_hits": tot_tox,
            "net_energy_delta": tot_net,
            "energy": self.energy.clone(),
        }
