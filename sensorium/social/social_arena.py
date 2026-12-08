"""Pure-CUDA Multi-World Shared Social Arena (`[W, N, ...]`) for Project Sensorium (V3 — Phase III).

Executes `W` independent 2D continuous worlds in parallel on GPU, each populated by `N` co-existing
organisms with individualized imperfect sensory morphologies (D_{w,i}, b_{w,i}, alpha_{w,i}, delta_psi_{w,i})
sharing resources and exchanging costly metabolic signals.

Zero Environmental Circularity:
- Every nourishing source and deceptive toxic sink is 100% physically solo-harvestable.
- No ground-truth "honest" vs. "liar" labels are ever exposed; organisms only perceive peers' physical
  rel-positions and velocities within their personal `sense_range` R(alpha_i), plus broadcast signal
  packets `[rel_target_x, rel_target_y, claimed_valence, confidence]` transformed into the receiver's
  own egocentric body frame (including receiver's congenital mount offset delta_psi_i!).
- Supports mixed ecological populations containing:
    * Honest imperfect peers (who signal based on their own noisy/distorted perception and pay metabolic
      signaling cost C_signal * ||s||^2),
    * Strategic deceptive bluffers (who lure competitors toward toxic sinks or away from food they
      themselves rush to harvest), and
    * Uncalibrated noisy babblers.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..config import SensoriumConfig, derive_deterministic_seed


@dataclass
class MultiWorldMorphology:
    """Congenital individualized sensory parameters for W worlds x N organisms (`[W, N, ...]`)."""

    alpha: torch.Tensor              # [W, N] in [0.15, 0.85]: range vs. spectral precision trade-off
    sense_range: torch.Tensor        # [W, N]: personal sensing radius R(alpha)
    spectral_noise_std: torch.Tensor # [W, N]: personal spectral noise std sigma(alpha)
    heading_offset_rad: torch.Tensor # [W, N]: congenital angular mount offset in [-0.75, +0.75] rad
    distortion_mat: torch.Tensor     # [W, N, S, S]: individual congenital opsin distortion
    receptor_bias: torch.Tensor      # [W, N, S]: congenital receptor bias


def sample_multiworld_morphologies(
    num_worlds: int,
    num_agents: int,
    cfg: SensoriumConfig,
    world_seeds: list[int] | tuple[int, ...],
    device: torch.device,
) -> MultiWorldMorphology:
    """Deterministically samples `[W, N]` complementary imperfect sensory morphologies per world seed."""
    assert len(world_seeds) == num_worlds
    S = cfg.spectral_bands

    alphas, ranges, noises, headings, dists, biases = [], [], [], [], [], []
    for s in world_seeds:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(derive_deterministic_seed("phase3_morph", s))

        # Complementary bounded visual range (2.4..5.6 units) vs. wider acoustic call radius (~10.5 units)
        alpha = 0.15 + 0.70 * torch.rand(num_agents, generator=gen)
        sense_r = 2.4 + 3.2 * alpha
        spec_n = 0.02 + 0.22 * alpha
        head = -0.70 + 1.40 * torch.rand(num_agents, generator=gen)

        eye_s = torch.eye(S, dtype=torch.float32).unsqueeze(0).expand(num_agents, S, S)
        crosstalk = 0.38 * torch.randn(num_agents, S, S, generator=gen)
        gain = 0.68 + 0.65 * torch.rand(num_agents, S, generator=gen)
        d_mat = (eye_s + crosstalk) * gain.unsqueeze(-2)
        bias = -0.18 + 0.36 * torch.rand(num_agents, S, generator=gen)

        alphas.append(alpha)
        ranges.append(sense_r)
        noises.append(spec_n)
        headings.append(head)
        dists.append(d_mat)
        biases.append(bias)

    return MultiWorldMorphology(
        alpha=torch.stack(alphas, dim=0).to(device),
        sense_range=torch.stack(ranges, dim=0).to(device),
        spectral_noise_std=torch.stack(noises, dim=0).to(device),
        heading_offset_rad=torch.stack(headings, dim=0).to(device),
        distortion_mat=torch.stack(dists, dim=0).to(device),
        receptor_bias=torch.stack(biases, dim=0).to(device),
    )


class MultiWorldSocialArena:
    """Fused pure-CUDA multi-world shared social physics engine (`[W, N, ...]`).
    Zero per-tick CPU-GPU sync stalls (uses native device `torch.Generator` and mask-based respawns)."""

    # Sender behavioral phenotypes (hidden from receivers! Used only by ecological emitter policy & audit metrics)
    ROLE_FOCAL = 0
    ROLE_HONEST_PEER = 1
    ROLE_DECEPTIVE_BLUFFER = 2
    ROLE_NOISY_BABBLER = 3

    def __init__(
        self,
        num_worlds: int,
        num_focal: int,
        num_honest_peers: int,
        num_deceptive_peers: int,
        num_babbler_peers: int,
        cfg: SensoriumConfig,
        morphology: MultiWorldMorphology,
        base_seed: int,
        device: torch.device,
        num_sources: int = 3,
        num_sinks: int = 6,
        patch_servings: float = 12.0,
    ) -> None:
        self.W = num_worlds
        self.num_focal = num_focal
        self.num_honest = num_honest_peers
        self.num_deceptive = num_deceptive_peers
        self.num_babbler = num_babbler_peers
        self.N = num_focal + num_honest_peers + num_deceptive_peers + num_babbler_peers
        assert morphology.alpha.shape == (self.W, self.N)

        self.cfg = cfg
        self.morph = morphology
        self.device = device
        self.num_sources = num_sources
        self.num_sinks = num_sinks
        self.M = num_sources + num_sinks
        self.patch_servings = patch_servings

        # Native GPU cuRAND generator (zero CPU->GPU PCIe transfers during simulation ticks!)
        self._rng = torch.Generator(device=device)
        self._rng.manual_seed(derive_deterministic_seed("social_arena_gpu", base_seed))

        L = cfg.arena_half_size * 1.45  # Shared multi-agent landscape half-size (~7.975 -> ~16 x 16)
        self.L = L
        S = cfg.spectral_bands
        self.obs_dim = cfg.num_angular_sectors * S + 5

        # Hidden ecological roles [N] (never exposed to focal agents!)
        roles = (
            [self.ROLE_FOCAL] * num_focal
            + [self.ROLE_HONEST_PEER] * num_honest_peers
            + [self.ROLE_DECEPTIVE_BLUFFER] * num_deceptive_peers
            + [self.ROLE_NOISY_BABBLER] * num_babbler_peers
        )
        self.agent_roles = torch.tensor(roles, dtype=torch.long, device=device)  # [N]

        # Kinematics & Metabolic Energy Budget [W, N, ...]
        self.pos = self._rand_unif((self.W, self.N, 2), -0.75 * L, 0.75 * L)
        self.vel = torch.zeros((self.W, self.N, 2), dtype=torch.float32, device=device)
        self.energy = torch.full((self.W, self.N), cfg.initial_energy, dtype=torch.float32, device=device)
        self.tick = 0

        # Equal-norm food vs. deceptive toxin spectral prototypes
        proto = torch.tensor([0.85, -0.55, 0.45, -0.35][:S], dtype=torch.float32, device=device)
        self.food_proto = proto / torch.linalg.norm(proto)
        tox = proto.clone()
        tox[1:] = -tox[1:]
        self.toxin_proto = tox / torch.linalg.norm(tox)
        body_p = torch.tensor([0.30, 0.80, 0.50, 0.40][:S], dtype=torch.float32, device=device)
        self.body_proto = 0.75 * (body_p / torch.linalg.norm(body_p))

        # Shared world resource patches [W, M, 2] — multi-serving fruiting patches & toxic sinks (100% solo-harvestable!)
        self.obj_pos = self._rand_unif((self.W, self.M, 2), -0.88 * L, 0.88 * L)
        self.obj_remaining = torch.full((self.W, self.M), patch_servings, dtype=torch.float32, device=device)
        is_food = torch.zeros(self.M, dtype=torch.bool, device=device)
        is_food[:num_sources] = True
        self.obj_is_food = is_food
        self.obj_energy_yield = torch.where(
            is_food,
            torch.tensor(0.24, device=device),
            torch.tensor(-0.24, device=device),
        )  # [M]
        self._obj_specs = torch.where(
            is_food.view(1, self.M, 1),
            self.food_proto.view(1, 1, S).expand(self.W, self.M, S),
            self.toxin_proto.view(1, 1, S).expand(self.W, self.M, S),
        ).contiguous()

        # Self-exclusion mask for peer interactions [1, N, N]
        self._not_self = (~torch.eye(self.N, dtype=torch.bool, device=device)).unsqueeze(0)

    def _rand_unif(self, shape: tuple[int, ...], lo: float, hi: float) -> torch.Tensor:
        u = torch.rand(shape, generator=self._rng, dtype=torch.float32, device=self.device)
        return lo + (hi - lo) * u

    def compute_observations(self, noise_scale: float = 0.50) -> torch.Tensor:
        """Computes `[W, N, obs_dim]` individualized distorted observations completely on GPU."""
        W, N, M = self.W, self.N, self.M
        K = self.cfg.num_angular_sectors
        S = self.cfg.spectral_bands
        L = self.L

        # 1. Agent-to-object relative vectors [W, N, M, 2]
        rel_obj = self.obj_pos.unsqueeze(1) - self.pos.unsqueeze(2)
        dist_obj = torch.linalg.norm(rel_obj, dim=-1).clamp(min=1e-4)  # [W, N, M]

        # 2. Agent-to-peer relative vectors [W, N, N, 2] (excluding self via large distance)
        rel_peer = self.pos.unsqueeze(1) - self.pos.unsqueeze(2)
        dist_peer = torch.linalg.norm(rel_peer, dim=-1)
        dist_peer = torch.where(self._not_self, dist_peer.clamp(min=1e-4), torch.full_like(dist_peer, 999.0))

        all_rel = torch.cat([rel_obj, rel_peer], dim=2)    # [W, N, M + N, 2]
        all_dist = torch.cat([dist_obj, dist_peer], dim=2) # [W, N, M + N]

        peer_specs = self.body_proto.view(1, 1, 1, S).expand(W, N, N, S)
        obj_specs_exp = self._obj_specs.unsqueeze(1).expand(W, N, M, S)
        all_specs = torch.cat([obj_specs_exp, peer_specs], dim=2)  # [W, N, M + N, S]

        # Rotate into each organism's congenital angular receptor frame delta_psi_{w,i}
        raw_ang = torch.atan2(all_rel[..., 1], all_rel[..., 0]) + self.morph.heading_offset_rad.unsqueeze(-1)
        wrapped = torch.remainder(raw_ang + torch.pi, 2.0 * torch.pi)
        sec_idx = torch.floor((wrapped / (2.0 * torch.pi)) * K).long().clamp(0, K - 1)  # [W, N, M + N]

        r_max = self.morph.sense_range.unsqueeze(-1)  # [W, N, 1]
        in_range = (all_dist <= r_max).float()
        atten = (1.0 / (1.0 + (all_dist / 1.45) ** 2)) * in_range  # [W, N, M + N]
        weighted = all_specs * atten.unsqueeze(-1)  # [W, N, M + N, S]

        WN = W * N
        sector_true = torch.zeros((WN, K, S), dtype=torch.float32, device=self.device)
        sector_true.scatter_add_(
            1,
            sec_idx.reshape(WN, M + N, 1).expand(-1, -1, S),
            weighted.reshape(WN, M + N, S),
        )

        # Apply each organism's individual congenital spectral matrix D_{w,i} & bias b_{w,i}
        d_mat = self.morph.distortion_mat.reshape(WN, S, S)
        distorted = torch.bmm(sector_true, d_mat.transpose(1, 2))
        active_mask = (sector_true.abs().sum(dim=-1, keepdim=True) > 1e-5).float()
        distorted = distorted + active_mask * self.morph.receptor_bias.reshape(WN, 1, S)

        if noise_scale > 0.0:
            noise = torch.randn((WN, K, S), generator=self._rng, dtype=torch.float32, device=self.device)
            n_std = self.morph.spectral_noise_std.reshape(WN, 1, 1)
            distorted = distorted + (noise_scale * n_std) * noise

        extero = torch.tanh(distorted).reshape(W, N, K * S)

        # 5 non-oracle proprioceptive/vestibular channels in organism's body frame
        east_p = torch.exp(-(L - self.pos[..., 0]).clamp(min=0.0) / 2.0)
        west_p = torch.exp(-(self.pos[..., 0] + L).clamp(min=0.0) / 2.0)
        ns_p = torch.exp(-(L - self.pos[..., 1].abs()).clamp(min=0.0) / 2.0)
        c_h = torch.cos(self.morph.heading_offset_rad)
        s_h = torch.sin(self.morph.heading_offset_rad)
        vx_ego = torch.tanh((c_h * self.vel[..., 0] - s_h * self.vel[..., 1]) / 2.0)
        vy_ego = torch.tanh((s_h * self.vel[..., 0] + c_h * self.vel[..., 1]) / 2.0)
        proprio = torch.stack([east_p, west_p, ns_p, vx_ego, vy_ego], dim=-1)

        return torch.cat([extero, proprio], dim=-1)  # [W, N, obs_dim]

    def generate_peer_actions_and_signals(
        self,
        focal_actions: torch.Tensor,
        focal_world_claims: torch.Tensor | None = None,
        comm_range: float = 10.5,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Computes non-focal ecological peers' motor thrusts & broadcast social claims, and delivers
        received signals into each receiver's OWN egocentric coordinate frame (rotated by receiver's
        congenital `heading_offset_rad` so zero global compass oracle is ever leaked!).

        Returns:
          - `all_actions`: `[W, N, 2]` combined motor commands for focal + ecological peer organisms.
          - `social_packets`: dict of `[W, N_focal, N, ...]` observable peer kinematics & claims:
              * `visible_mask`    : `[W, N_focal, N]` bool (within comm_range & not self & signal active)
              * `claim_vec_ego`   : `[W, N_focal, N, 2]` claimed target offset from receiver in receiver's ego frame
              * `claim_valence`   : `[W, N_focal, N]` in [-1, +1] (+ = claimed nourishing, - = claimed toxic)
              * `sender_pos_ego`  : `[W, N_focal, N, 2]` sender's observable position relative to receiver (ego frame)
              * `sender_vel_ego`  : `[W, N_focal, N, 2]` sender's observable velocity in receiver's ego frame
              * `signal_power`    : `[W, N]` squared amplitude ||s_j||^2 for metabolic signaling cost accounting
        """
        W, N, Nf, M = self.W, self.N, self.num_focal, self.M
        S = self.cfg.spectral_bands
        Np = N - Nf

        # Ecological peers [W, Np] perceive objects ONLY through their OWN noisy imperfect sensors!
        peer_pos = self.pos[:, Nf:, :]  # [W, Np, 2]
        rel_p_obj = self.obj_pos.unsqueeze(1) - peer_pos.unsqueeze(2)  # [W, Np, M, 2]
        dist_p_obj = torch.linalg.norm(rel_p_obj, dim=-1).clamp(min=1e-4)  # [W, Np, M]
        in_p_range = dist_p_obj <= self.morph.sense_range[:, Nf:].unsqueeze(-1)  # [W, Np, M]

        # Each peer's noisy spectral estimate of nearby objects (honest peers STILL suffer perceptual noise!)
        true_val = torch.where(self.obj_is_food, torch.tensor(1.0, device=self.device), torch.tensor(-1.0, device=self.device))
        spec_noise = torch.randn((W, Np, M), generator=self._rng, device=self.device)
        # Higher alpha -> wider range, higher spectral classification noise!
        p_noise_std = 1.65 * self.morph.spectral_noise_std[:, Nf:].unsqueeze(-1)
        perceived_val = torch.tanh(1.35 * (true_val.view(1, 1, M) + p_noise_std * spec_noise))  # [W, Np, M]

        # Salience of objects within peer's personal sense_range
        salience = torch.where(in_p_range, 1.0 / (0.5 + dist_p_obj), torch.zeros_like(dist_p_obj))
        has_target = salience.max(dim=-1).values > 1e-4  # [W, Np]
        best_obj_idx = salience.argmax(dim=-1)           # [W, Np]

        gather_idx2 = best_obj_idx.unsqueeze(-1).unsqueeze(-1).expand(W, Np, 1, 2)
        target_rel_world = rel_p_obj.gather(2, gather_idx2).squeeze(2)  # [W, Np, 2]
        target_perc_val = perceived_val.gather(2, best_obj_idx.unsqueeze(-1)).squeeze(-1)  # [W, Np]
        target_world_pos = peer_pos + target_rel_world  # [W, Np, 2]

        # Separate target selection by ecological role:
        #   - Honest peers seek nourishing patches and flee toxins.
        #   - Deceptive lure bluffers station themselves safely just outside toxic sinks (dist ~ 1.35 > 0.98)
        #     moving tangentially/outward while broadcasting "+Food at the toxic sink core!" to lure rivals!
        peer_roles = self.agent_roles[Nf:].view(1, Np)  # [1, Np]
        is_deceptive = peer_roles == self.ROLE_DECEPTIVE_BLUFFER
        is_babbler = peer_roles == self.ROLE_NOISY_BABBLER

        # Deceptive bluffers target the nearest visible perceived toxin (-perceived_val) to set a lure trap
        honest_salience = salience
        tox_pref = torch.where(in_p_range & (perceived_val < 0.0), 1.0 / (0.5 + dist_p_obj), torch.zeros_like(dist_p_obj))
        role_salience = torch.where(is_deceptive.unsqueeze(-1), tox_pref, honest_salience)
        has_role_target = role_salience.max(dim=-1).values > 1e-4
        role_obj_idx = role_salience.argmax(dim=-1)

        r_gather2 = role_obj_idx.unsqueeze(-1).unsqueeze(-1).expand(W, Np, 1, 2)
        r_rel_world = rel_p_obj.gather(2, r_gather2).squeeze(2)   # [W, Np, 2]
        r_dist = torch.linalg.norm(r_rel_world, dim=-1, keepdim=True).clamp(min=1e-4)
        r_dir = r_rel_world / r_dist
        r_perc_val = perceived_val.gather(2, role_obj_idx.unsqueeze(-1)).squeeze(-1)
        r_world_pos = peer_pos + r_rel_world

        # Honest motor policy: approach food, brake inside food core (<0.75), flee toxins
        at_food_core = has_role_target & (r_perc_val > 0.0) & (r_dist.squeeze(-1) < 0.75)
        wander = self._rand_unif((W, Np, 2), -0.9, 0.9)
        honest_u = torch.where(
            has_role_target.unsqueeze(-1),
            1.25 * r_perc_val.unsqueeze(-1) * r_dir,
            wander,
        )
        honest_u = torch.where(at_food_core.unsqueeze(-1), 0.15 * r_dir, honest_u)

        # Deceptive bluffer motor policy: orbit / back away safely at dist ~ 1.45 from toxic core (never entering < 0.98!)
        tangential = torch.stack([-r_dir[..., 1], r_dir[..., 0]], dim=-1)
        radial_keepout = torch.where(r_dist < 1.55, -0.95 * r_dir, 0.55 * r_dir)
        deceptive_u = torch.where(
            has_role_target.unsqueeze(-1),
            radial_keepout + 0.75 * tangential,
            wander,
        )

        babble_pos = peer_pos + self._rand_unif((W, Np, 2), -4.0, 4.0)
        babble_val = self._rand_unif((W, Np), -1.0, 1.0)
        babble_u = self._rand_unif((W, Np, 2), -1.1, 1.1)

        peer_u = torch.where(is_deceptive.unsqueeze(-1), deceptive_u, honest_u)
        peer_u = torch.where(is_babbler.unsqueeze(-1), babble_u, peer_u)

        claimed_pos_p = torch.where(is_babbler.unsqueeze(-1), babble_pos, r_world_pos)
        # Deceptive bluffer claims high positive "+Food!" (+0.90) right on the toxic sink core!
        claimed_val_p = torch.where(is_deceptive, torch.clamp(-r_perc_val, min=0.65), r_perc_val)
        claimed_val_p = torch.where(is_babbler, babble_val, claimed_val_p)
        active_sig_p = torch.where(is_babbler, torch.ones_like(has_role_target), has_role_target)

        # Combine focal organisms [0..Nf-1] and ecological peers [Nf..N-1]
        all_actions = torch.cat([focal_actions, peer_u], dim=1)  # [W, N, 2]

        if focal_world_claims is not None:
            f_pos = focal_world_claims[:, :, :2]
            f_val = focal_world_claims[:, :, 2]
            f_act = focal_world_claims[:, :, 3] > 0.2
        else:
            f_pos = self.pos[:, :Nf, :]
            f_val = torch.zeros((W, Nf), device=self.device)
            f_act = torch.zeros((W, Nf), dtype=torch.bool, device=self.device)

        all_claim_pos = torch.cat([f_pos, claimed_pos_p], dim=1)    # [W, N, 2]
        all_claim_val = torch.cat([f_val, claimed_val_p], dim=1)    # [W, N]
        all_sig_active = torch.cat([f_act, active_sig_p], dim=1)    # [W, N]
        signal_power = all_sig_active.float() * (0.5 + all_claim_val.pow(2))  # [W, N]

        # Project all observable peer positions, peer velocities, and claimed target vectors
        # into EACH FOCAL RECEIVER i's distorted egocentric coordinate frame (rotated by +heading_offset_rad[w, i])!
        rec_pos = self.pos[:, :Nf, :].unsqueeze(2)                  # [W, Nf, 1, 2]
        rec_head = self.morph.heading_offset_rad[:, :Nf].unsqueeze(2)  # [W, Nf, 1]
        c_r = torch.cos(rec_head)
        s_r = torch.sin(rec_head)

        def _to_rec_ego(vec_world: torch.Tensor) -> torch.Tensor:
            # Matches BatchedSensoriumArena: raw_angle = atan2(dy, dx) + heading_offset_rad
            vx, vy = vec_world[..., 0], vec_world[..., 1]
            return torch.stack([c_r * vx - s_r * vy, s_r * vx + c_r * vy], dim=-1)

        rel_sender_world = self.pos.unsqueeze(1) - rec_pos          # [W, Nf, N, 2]
        dist_sender = torch.linalg.norm(rel_sender_world, dim=-1)   # [W, Nf, N]
        not_self_f = self._not_self[:, :Nf, :]                      # [1, Nf, N]
        # Receiver can observe sender's kinematics & signal if within comm_range (acoustic/visual social radius)
        vis_mask = not_self_f & all_sig_active.unsqueeze(1) & (dist_sender <= comm_range)

        rel_claim_world = all_claim_pos.unsqueeze(1) - rec_pos      # [W, Nf, N, 2]
        sender_vel_world = self.vel.unsqueeze(1).expand(W, Nf, N, 2)

        packets = {
            "visible_mask": vis_mask,                                       # [W, Nf, N]
            "claim_vec_ego": _to_rec_ego(rel_claim_world),                  # [W, Nf, N, 2]
            "claim_valence": all_claim_val.unsqueeze(1).expand(W, Nf, N),   # [W, Nf, N]
            "sender_pos_ego": _to_rec_ego(rel_sender_world),                # [W, Nf, N, 2]
            "sender_vel_ego": _to_rec_ego(sender_vel_world),                # [W, Nf, N, 2]
            "signal_power": signal_power,                                   # [W, N]
        }
        return all_actions, packets

    def step(
        self,
        all_actions: torch.Tensor,
        signal_power: torch.Tensor | None = None,
        noise_scale: float = 0.50,
    ) -> dict[str, torch.Tensor]:
        """Advances `[W, N]` continuous kinematics, conservative chemotactic flux, competitive shared-resource
        core harvesting, and Metabolic Energy Budget (including signaling cost) completely on GPU."""
        L = self.L
        dt = self.cfg.dt
        u = torch.clamp(all_actions, -1.5, 1.5)  # [W, N, 2]

        # Pre-move conservative chemotactic potential [W, N]
        dists_before = torch.linalg.norm(self.obj_pos.unsqueeze(1) - self.pos.unsqueeze(2), dim=-1)  # [W, N, M]
        phi_before = (torch.exp(-((dists_before / 1.75) ** 2)) * self.obj_energy_yield.view(1, 1, self.M)).sum(dim=-1)

        self.vel = self.cfg.velocity_damping * self.vel + u * dt
        self.pos = self.pos + self.vel * dt

        over_hi = self.pos > L
        over_lo = self.pos < -L
        self.vel = torch.where(over_hi | over_lo, -0.6 * self.vel, self.vel)
        self.pos = self.pos.clamp(-L, L)

        # Post-move conservative chemotactic flux + shared-resource core consumption (r < 0.98)
        dists_after = torch.linalg.norm(self.obj_pos.unsqueeze(1) - self.pos.unsqueeze(2), dim=-1)  # [W, N, M]
        phi_after = (torch.exp(-((dists_after / 1.75) ** 2)) * self.obj_energy_yield.view(1, 1, self.M)).sum(dim=-1)
        flux_intake = 1.25 * (phi_after - phi_before)  # [W, N]

        hit_agent_obj = dists_after < 0.98  # [W, N, M]
        # Multi-serving patch harvest: if simultaneous visitors exceed remaining servings, pro-rate strictly (exact conservation!)
        hit_counts_per_obj = hit_agent_obj.float().sum(dim=1, keepdim=True)                # [W, 1, M]
        avail_ratio = (self.obj_remaining.unsqueeze(1) / hit_counts_per_obj.clamp(min=1.0)).clamp(max=1.0)
        share_weights = hit_agent_obj.float() * avail_ratio                                # [W, N, M]
        core_intake = (share_weights * self.obj_energy_yield.view(1, 1, self.M)).sum(dim=-1)  # [W, N]
        intake = core_intake + flux_intake

        food_hits = (hit_agent_obj & self.obj_is_food.view(1, 1, self.M)).sum(dim=-1)       # [W, N]
        toxin_hits = (hit_agent_obj & (~self.obj_is_food).view(1, 1, self.M)).sum(dim=-1)   # [W, N]

        # Deduct harvested servings; respawn patch at a fresh location once depleted (zero .any() host sync stall!)
        servings_taken = share_weights.sum(dim=1)  # [W, M]
        self.obj_remaining = self.obj_remaining - servings_taken
        obj_depleted = self.obj_remaining <= 1e-4  # [W, M]
        fresh_obj_pos = self._rand_unif((self.W, self.M, 2), -0.88 * L, 0.88 * L)
        self.obj_pos = torch.where(obj_depleted.unsqueeze(-1), fresh_obj_pos, self.obj_pos)
        self.obj_remaining = torch.where(
            obj_depleted,
            torch.full_like(self.obj_remaining, self.patch_servings),
            self.obj_remaining,
        )

        # Exact Metabolic Energy Budget update (basal + motor + signaling dissipation)
        motor_cost = self.cfg.motor_cost_coeff * (u * u).sum(dim=-1)
        sig_cost = (
            self.cfg.signal_cost_coeff * signal_power
            if signal_power is not None
            else torch.zeros_like(motor_cost)
        )
        net_delta = intake - self.cfg.basal_metabolic_drain - motor_cost - sig_cost
        self.energy = (self.energy + net_delta).clamp(min=0.0)

        self.tick += 1
        obs = self.compute_observations(noise_scale=noise_scale)

        return {
            "obs": obs,
            "intake": intake,
            "food_hits": food_hits,
            "toxin_hits": toxin_hits,
            "motor_cost": motor_cost,
            "signal_cost": sig_cost,
            "net_energy_delta": net_delta,
            "energy": self.energy.clone(),
        }
