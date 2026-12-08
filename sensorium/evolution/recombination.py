"""Level-2 Evolutionary Inheritance, Developmental Genomic Bottleneck (Zador 2019),
Congenital Morphology Variation, and Recurrent Activation Git Re-Basin Alignment
for Project Sensorium (V3 — Phase II).

Implements strictly non-Lamarckian inheritance:
- All Level-1 `fast_*` synaptic deltas (~14,000 plastic synapses per organism) are zeroed at birth.
- Level-2 inheritance operates on a compact ~150-parameter `DevelopmentalGenomeBatch` encoding
  4 functional circuit modules (`M1_cone`, `M2a_rnn`, `M2b_fwd`, `M2b_val`) + meta-plasticity
  log-learning-rates, which deterministically compile at birth (t = 0) into the full innate
  `BatchedSensorimotorWorldModel`.
- Compares four matched Level-2 inheritance operators:
    1. `asexual`   (`A2`)      : Single-parent inheritance + Gaussian mutation.
    2. `modular`   (`A3_mod`)  : Whole-module sexual crossover (`M1_cone`, `M2a_rnn`, `M2b_fwd`, `M2b_val`).
    3. `aligned`   (`A3_act`)  : Activation-aligned sexual crossover (*Activation Git Re-Basin*,
                                 Ainsworth et al. 2023) matching internal cone & recurrent hidden modes
                                 on an unsupervised probe trajectory via Hungarian linear assignment
                                 with exact function-preserving permutation transport.
    4. `naive`     (`A4_naive`): Unaligned 50/50 coordinate-wise crossover (Negative Control).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from ..config import SensoriumConfig, derive_deterministic_seed
from ..neural import BatchedSensorimotorWorldModel
from ..world import SensoryMorphologyBatch

RecombinationMode = Literal["asexual", "modular", "aligned", "aligned_mendelian", "naive"]

GENOME_FIELD_NAMES: tuple[str, ...] = (
    "cone_w",        # [B, S=4, C=3]         (M1_cone)
    "cone_b",        # [B, 1, C=3]           (M1_cone)
    "rnn_in_w",      # [B, 3*C + proprio, M] (M2a_rnn: harmonics + proprio -> M=6 recurrent modes)
    "rnn_rec_w",     # [B, M, 3*M]           (M2a_rnn: recurrent mode GRU gates)
    "rnn_act_w",     # [B, 2, 3*M]           (M2a_rnn: efference -> recurrent mode GRU gates)
    "rnn_b",         # [B, 1, 3*M]           (M2a_rnn: GRU bias)
    "fwd_cone_gain", # [B, C, 2]             (M2b_fwd: radial & tangential optical flow gain per cone)
    "fwd_rms_gain",  # [B, 4]                (M2b_fwd: radial, tangential, & coasting optical flow on sector_rms)
    "val_cone_drive",# [B, C, 3]             (M2b_val: approach x, approach y, & baseline valence per cone)
    "val_mode_drive",# [B, M, 3]             (M2b_val: recurrent mode modulation of action valence)
    "log_lr",        # [B, 4]                (Meta-plasticity log learning rates per module)
)

GENOME_MODULE_GROUPS: dict[str, tuple[str, ...]] = {
    "M1_cone": ("cone_w", "cone_b"),
    "M2a_rnn": ("rnn_in_w", "rnn_rec_w", "rnn_act_w", "rnn_b"),
    "M2b_fwd": ("fwd_cone_gain", "fwd_rms_gain"),
    "M2b_val": ("val_cone_drive", "val_mode_drive"),
}


@dataclass
class DevelopmentalGenomeBatch:
    """Compact Level-2 developmental genome for B organisms (~160 heritable genes per organism)
    that compiles deterministically into the ~14,000-synapse `BatchedSensorimotorWorldModel` at birth."""

    cone_w: torch.Tensor         # [B, S, C]
    cone_b: torch.Tensor         # [B, 1, C]
    rnn_in_w: torch.Tensor       # [B, 3*C + proprio_dim, M]
    rnn_rec_w: torch.Tensor      # [B, M, 3*M]
    rnn_act_w: torch.Tensor      # [B, 2, 3*M]
    rnn_b: torch.Tensor          # [B, 1, 3*M]
    fwd_cone_gain: torch.Tensor  # [B, C, 2]
    fwd_rms_gain: torch.Tensor   # [B, 4]
    val_cone_drive: torch.Tensor # [B, C, 3]
    val_mode_drive: torch.Tensor # [B, M, 3]
    log_lr: torch.Tensor         # [B, 4]

    @property
    def batch_size(self) -> int:
        return int(self.cone_w.shape[0])

    @property
    def num_modes(self) -> int:
        return int(self.rnn_rec_w.shape[1])

    def gene_count_per_organism(self) -> int:
        return sum(getattr(self, f).numel() // self.batch_size for f in GENOME_FIELD_NAMES)


def sample_initial_genomes(
    batch_size: int,
    model: BatchedSensorimotorWorldModel,
    seed: int,
    num_modes: int = 6,
) -> DevelopmentalGenomeBatch:
    """Samples heterogeneous G0 founding genomes (uncalibrated zero-shot motor priors at G0)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(derive_deterministic_seed("dev_genome_g0", seed))
    dev = model.device
    S, C, P = model.spectral_bands, model.cone_dim, model.proprio_dim
    M = num_modes

    def _r(shape: tuple[int, ...], scale: float) -> torch.Tensor:
        return (scale * torch.randn(shape, generator=gen, dtype=torch.float32)).to(dev)

    return DevelopmentalGenomeBatch(
        cone_w=_r((batch_size, S, C), 0.75),
        cone_b=torch.zeros((batch_size, 1, C), dtype=torch.float32, device=dev),
        rnn_in_w=_r((batch_size, 3 * C + P, M), 0.35),
        rnn_rec_w=_r((batch_size, M, 3 * M), 0.30),
        rnn_act_w=_r((batch_size, 2, 3 * M), 0.25),
        rnn_b=torch.zeros((batch_size, 1, 3 * M), dtype=torch.float32, device=dev),
        # G0 starts near-zero on innate motor-flow & valence gains so Darwinian assimilation is measured cleanly from ~0
        fwd_cone_gain=_r((batch_size, C, 2), 0.02),
        fwd_rms_gain=_r((batch_size, 4), 0.02),
        val_cone_drive=_r((batch_size, C, 3), 0.02),
        val_mode_drive=_r((batch_size, M, 3), 0.02),
        log_lr=torch.full((batch_size, 4), math.log(0.0035), dtype=torch.float32, device=dev),
    )


@torch.no_grad()
def compile_genomes_to_world_model(
    genomes: DevelopmentalGenomeBatch,
    model: BatchedSensorimotorWorldModel,
) -> None:
    """Deterministically compiles `genomes` into `model.innate_*` buffers and zeroes `fast_*` plasticity.
    Preserves exact hidden-channel permutation equivariance between `cone_w` (C=3) and `rnn_*` (M=6)
    and the compiled `BatchedSensorimotorWorldModel`."""
    dev = model.device
    B = model.B
    K, S, C = model.num_sectors, model.spectral_bands, model.cone_dim
    P = model.proprio_dim
    L, H, Q = model.latent_dim, model.hidden_dim, model.h_proj_dim
    M = genomes.num_modes
    assert M <= min(L, H, Q), "num_modes must embed cleanly inside latent_dim, hidden_dim, and h_proj_dim"

    model.reset_lifetime_plasticity()
    for name, buf in model.named_buffers():
        if name.startswith("innate_"):
            buf.zero_()

    # Angular sector centers theta_k in [-pi, +pi] (matching BatchedSensoriumArena sector binning!)
    # In BatchedSensoriumArena: wrapped = (angle + pi) % (2*pi); sector_k = floor(wrapped / (2*pi) * K)
    # Therefore sector k center has wrapped_angle = 2*pi*(k + 0.5)/K => raw_angle = 2*pi*(k + 0.5)/K - pi!
    k_idx = torch.arange(K, dtype=torch.float32, device=dev)
    theta_k = (2.0 * math.pi * (k_idx + 0.5) / K) - math.pi  # [K]
    cos_k = torch.cos(theta_k)  # [K]
    sin_k = torch.sin(theta_k)  # [K]

    # 1. Module M1: Photoreceptor cones [B, S, C]
    model.innate_cone_w.copy_(genomes.cone_w)
    model.innate_cone_b.copy_(genomes.cone_b)

    # 2. Module M2a: Spatial harmonic basis [K*C + P, 3*C + P] -> M active modes embedded in L, H, Q
    harm_proj = torch.zeros((K * C + P, 3 * C + P), dtype=torch.float32, device=dev)
    for k in range(K):
        for c in range(C):
            row = k * C + c
            harm_proj[row, 3 * c + 0] = 1.0 / K
            harm_proj[row, 3 * c + 1] = cos_k[k] * (2.0 / K)
            harm_proj[row, 3 * c + 2] = sin_k[k] * (2.0 / K)
    for p_i in range(P):
        harm_proj[K * C + p_i, 3 * C + p_i] = 1.0

    # enc_w[:, :, :M] = harm_proj @ rnn_in_w -> [B, K*C + P, M]
    enc_active = torch.matmul(harm_proj.unsqueeze(0), genomes.rnn_in_w)  # [B, K*C + P, M]
    model.innate_enc_w[:, :, :M].copy_(enc_active)

    # GRU input-to-hidden: map latent modes 0..M-1 directly & action efference into the 3 gates of modes 0..M-1
    for g_idx in range(3):
        g_col_start = g_idx * H
        m_src_start = g_idx * M
        # Identity pass-through from z[:, :M] into gate pre-activation, plus action weights
        eye_m = torch.eye(M, dtype=torch.float32, device=dev).unsqueeze(0).expand(B, M, M)
        model.innate_gru_ih_w[:, :M, g_col_start : g_col_start + M].copy_(1.25 * eye_m)
        model.innate_gru_ih_w[:, L : L + 2, g_col_start : g_col_start + M].copy_(
            genomes.rnn_act_w[:, :, m_src_start : m_src_start + M]
        )
        model.innate_gru_hh_w[:, :M, g_col_start : g_col_start + M].copy_(
            genomes.rnn_rec_w[:, :, m_src_start : m_src_start + M]
        )
        model.innate_gru_b[:, 0, g_col_start : g_col_start + M].copy_(
            genomes.rnn_b[:, 0, m_src_start : m_src_start + M]
        )

    # hproj_w: identity map of active recurrent modes 0..M-1 into h_proj[:, :M]
    eye_hp = torch.eye(M, dtype=torch.float32, device=dev).unsqueeze(0).expand(B, M, M)
    model.innate_hproj_w[:, :M, :M].copy_(1.5 * eye_hp)

    # 3. Module M2b_fwd: Optical flow prior `[cone_flat (K*C), sector_rms (K), proprio (P)] (x) [u_x, u_y, 1]`
    fwd_state_dim = K * C + K + P
    fw_3d = torch.zeros((B, fwd_state_dim, 3, model.obs_dim), dtype=torch.float32, device=dev)

    # Radial & tangential sector shift induced by (u_x, u_y) on sector_rms (scaled by 1/sqrt(S*K) to prevent tanh saturation)
    rad_g = (0.18 * genomes.fwd_rms_gain[:, 0]).view(B, 1)
    tan_g = (0.18 * genomes.fwd_rms_gain[:, 1]).view(B, 1)
    adj_g = (0.18 * genomes.fwd_rms_gain[:, 2]).view(B, 1)
    coast_g = (0.12 * genomes.fwd_rms_gain[:, 3]).view(B, 1)

    for k in range(K):
        rms_row = K * C + k
        k_next = (k + 1) % K
        k_prev = (k - 1) % K
        for s_band in range(S):
            ch_self = k * S + s_band
            ch_next = k_next * S + s_band
            ch_prev = k_prev * S + s_band
            # Radial looming on self sector
            fw_3d[:, rms_row, 0, ch_self] += (rad_g[:, 0] * cos_k[k])
            fw_3d[:, rms_row, 1, ch_self] += (rad_g[:, 0] * sin_k[k])
            fw_3d[:, rms_row, 2, ch_self] += coast_g[:, 0]
            # Tangential angular sweep to adjacent sectors (-sin_k * u_x + cos_k * u_y)
            fw_3d[:, rms_row, 0, ch_next] += (tan_g[:, 0] * (-sin_k[k])) + (adj_g[:, 0] * cos_k[k])
            fw_3d[:, rms_row, 1, ch_next] += (tan_g[:, 0] * cos_k[k]) + (adj_g[:, 0] * sin_k[k])
            fw_3d[:, rms_row, 0, ch_prev] += (-tan_g[:, 0] * (-sin_k[k])) + (adj_g[:, 0] * cos_k[k])
            fw_3d[:, rms_row, 1, ch_prev] += (-tan_g[:, 0] * cos_k[k]) + (adj_g[:, 0] * sin_k[k])

        # Cone-specific chromatic optical flow contribution (scaled to prevent 48-channel broadcast saturation)
        for c in range(C):
            c_row = k * C + c
            cg_rad = 0.18 * genomes.fwd_cone_gain[:, c, 0]  # [B]
            cg_tan = 0.18 * genomes.fwd_cone_gain[:, c, 1]  # [B]
            for s_band in range(S):
                ch_self = k * S + s_band
                fw_3d[:, c_row, 0, ch_self] += cg_rad * cos_k[k] - cg_tan * sin_k[k]
                fw_3d[:, c_row, 1, ch_self] += cg_rad * sin_k[k] + cg_tan * cos_k[k]

    model.innate_fwd_w.copy_(fw_3d.reshape(B, fwd_state_dim * 3, model.obs_dim))

    # 4. Module M2b_val: Metabolic valence prior `[cone_flat (K*C), h_proj (Q)] (x) [u_x, u_y, 1]`
    val_state_dim = K * C + Q
    vw_3d = torch.zeros((B, val_state_dim, 3, 1), dtype=torch.float32, device=dev)
    for k in range(K):
        for c in range(C):
            c_row = k * C + c
            v_rad = genomes.val_cone_drive[:, c, 0]   # [B]: radial approach reward for cone c
            v_tan = genomes.val_cone_drive[:, c, 1]   # [B]: rotational skew compensation for cone c
            v_base = genomes.val_cone_drive[:, c, 2]  # [B]: coasting baseline
            vw_3d[:, c_row, 0, 0] = v_rad * cos_k[k] - v_tan * sin_k[k]
            vw_3d[:, c_row, 1, 0] = v_rad * sin_k[k] + v_tan * cos_k[k]
            vw_3d[:, c_row, 2, 0] = v_base / K

    # Recurrent mode modulation of action valence (rows K*C .. K*C + M - 1)
    vw_3d[:, K * C : K * C + M, :, 0] = genomes.val_mode_drive
    model.innate_val_w.copy_(vw_3d.reshape(B, val_state_dim * 3, 1))

    # 5. Meta-plasticity log learning rates
    model.innate_log_lr.copy_(genomes.log_lr)


def extract_single_genome(genomes: DevelopmentalGenomeBatch, idx: int) -> dict[str, torch.Tensor]:
    """Extracts detached single-organism developmental genes."""
    return {f: getattr(genomes, f)[idx].detach().clone() for f in GENOME_FIELD_NAMES}


def permute_single_developmental_genome(
    g_single: dict[str, torch.Tensor],
    pi_cone: torch.Tensor,
    pi_mode: torch.Tensor,
    cone_signs: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Applies exact function-preserving hyperoctahedral signed-permutation `(cone_signs in {-1,+1}^C,
    pi_cone in S_C)` on odd `tanh` cone channels and permutation `pi_mode in S_M` on recurrent GRU
    modes. Commutes identically with `compile_genomes_to_world_model`!"""
    C = int(pi_cone.shape[0])
    M = int(pi_mode.shape[0])
    dev = pi_cone.device
    signs = cone_signs.to(dev).float() if cone_signs is not None else torch.ones(C, device=dev)
    out = {k: v.clone() for k, v in g_single.items()}

    # 1. Odd `tanh` cone channels [S, C] & [1, C]: tanh((-w)x + (-b)) == -tanh(wx + b)
    out["cone_w"] = out["cone_w"][:, pi_cone] * signs.unsqueeze(0)
    out["cone_b"] = out["cone_b"][:, pi_cone] * signs.unsqueeze(0)

    # 3 harmonic rows (mean, cos, sin) per cone channel c in rnn_in_w [3*C + P, M]
    pi_harm3 = torch.cat([3 * pi_cone[c_new].view(1) + torch.arange(3, device=dev) for c_new in range(C)], dim=0)
    signs_harm3 = signs.repeat_interleave(3).unsqueeze(1)  # [3*C, 1]
    rin = out["rnn_in_w"]
    rin[: 3 * C, :] = rin[pi_harm3, :] * signs_harm3
    rin = rin[:, pi_mode]
    out["rnn_in_w"] = rin

    # 2. Recurrent GRU modes [M, 3*M], [2, 3*M], [1, 3*M] (unsigned S_M due to non-odd sigmoid gates)
    pi_m3 = torch.cat([pi_mode, M + pi_mode, 2 * M + pi_mode], dim=0)
    out["rnn_rec_w"] = out["rnn_rec_w"][pi_mode, :][:, pi_m3]
    out["rnn_act_w"] = out["rnn_act_w"][:, pi_m3]
    out["rnn_b"] = out["rnn_b"][:, pi_m3]

    # 3. Forward & valence cone/mode readouts (counter-signed so (-cone) * (-readout) == +cone * readout)
    out["fwd_cone_gain"] = out["fwd_cone_gain"][pi_cone, :] * signs.unsqueeze(1)
    out["val_cone_drive"] = out["val_cone_drive"][pi_cone, :] * signs.unsqueeze(1)
    out["val_mode_drive"] = out["val_mode_drive"][pi_mode, :]

    return out


def permute_single_innate_genome(
    genome: dict[str, torch.Tensor],
    model: BatchedSensorimotorWorldModel,
    pi_cone: torch.Tensor,
    pi_lat: torch.Tensor,
    pi_h: torch.Tensor,
    pi_proj: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Applies exact function-preserving hidden-unit permutation transport directly in the full
    compiled weight space of `BatchedSensorimotorWorldModel` (`cone`, `latent`, `GRU`, `h_proj`)."""
    K = model.num_sectors
    C = model.cone_dim
    H = model.hidden_dim
    L = model.latent_dim
    A_aug = model.action_dim + 1
    dev = pi_cone.device

    out: dict[str, torch.Tensor] = {k: v.clone() for k, v in genome.items()}

    out["innate_cone_w"] = out["innate_cone_w"][:, pi_cone]
    out["innate_cone_b"] = out["innate_cone_b"][:, pi_cone]
    pi_cone_flat = torch.cat([C * k + pi_cone for k in range(K)], dim=0).to(dev)

    ew = out["innate_enc_w"]
    ew[: K * C, :] = ew[pi_cone_flat, :]
    out["innate_enc_w"] = ew[:, pi_lat]
    out["innate_enc_b"] = out["innate_enc_b"][:, pi_lat]

    pi_gru3 = torch.cat([pi_h, H + pi_h, 2 * H + pi_h], dim=0)
    ih = out["innate_gru_ih_w"]
    ih[:L, :] = ih[pi_lat, :]
    out["innate_gru_ih_w"] = ih[:, pi_gru3]
    out["innate_gru_b"] = out["innate_gru_b"][:, pi_gru3]

    out["innate_gru_hh_w"] = out["innate_gru_hh_w"][pi_h, :][:, pi_gru3]
    out["innate_hproj_w"] = out["innate_hproj_w"][pi_h, :][:, pi_proj]
    out["innate_hproj_b"] = out["innate_hproj_b"][:, pi_proj]

    fwd_state_dim = K * C + K + model.proprio_dim
    fw_3d = out["innate_fwd_w"].reshape(fwd_state_dim, A_aug, model.obs_dim)
    fw_3d[: K * C] = fw_3d[pi_cone_flat]
    out["innate_fwd_w"] = fw_3d.reshape(fwd_state_dim * A_aug, model.obs_dim)

    val_state_dim = K * C + model.h_proj_dim
    vw_3d = out["innate_val_w"].reshape(val_state_dim, A_aug, 1)
    vw_3d[: K * C] = vw_3d[pi_cone_flat]
    vw_3d[K * C :] = vw_3d[K * C + pi_proj]
    out["innate_val_w"] = vw_3d.reshape(val_state_dim * A_aug, 1)

    return out


def sample_species_sensory_morphologies(
    batch_size: int,
    cfg: SensoriumConfig,
    seed: int,
    device: torch.device,
) -> SensoryMorphologyBatch:
    """Samples a species-coherent G0 cohort where every individual suffers substantial congenital
    imperfections (mount astigmatism +-28 deg, ~32% opsin cross-talk, gain skew, bias, bandwidth
    trade-off alpha_i, and latency tau_i), ensuring individualized perception ||o_i - o_j|| > 0.35
    while remaining within a biologically compatible species body plan."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(derive_deterministic_seed("species_morph", seed))

    S = cfg.spectral_bands
    alpha = 0.15 + 0.70 * torch.rand(batch_size, generator=gen)
    sense_range = 3.2 + 4.8 * alpha
    spectral_noise_std = 0.02 + 0.16 * alpha
    heading_offset_rad = -0.85 + 1.70 * torch.rand(batch_size, generator=gen)

    eye_s = torch.eye(S, dtype=torch.float32).unsqueeze(0).expand(batch_size, S, S)
    crosstalk = 0.46 * torch.randn(batch_size, S, S, generator=gen)
    gain_skew = 0.65 + 0.70 * torch.rand(batch_size, S, generator=gen)
    distortion_mat = (eye_s + crosstalk) * gain_skew.unsqueeze(-2)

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


def inherit_sensory_morphologies(
    parent_morph: SensoryMorphologyBatch,
    primary_parents: torch.Tensor,
    cfg: SensoriumConfig,
    rng: torch.Generator,
) -> SensoryMorphologyBatch:
    """Produces offspring morphologies with fresh congenital developmental imperfection at every birth.
    Matched identically across all evolutionary arms so morphology never confounds weight recombination."""
    dev = parent_morph.alpha.device
    B = primary_parents.shape[0]
    S = cfg.spectral_bands

    alpha_p = parent_morph.alpha[primary_parents].cpu()
    alpha = (alpha_p + 0.05 * torch.randn(B, generator=rng)).clamp(0.15, 0.85)
    sense_range = 3.2 + 4.8 * alpha
    spectral_noise_std = 0.02 + 0.16 * alpha

    h_p = parent_morph.heading_offset_rad[primary_parents].cpu()
    heading = (0.45 * h_p + 0.44 * torch.randn(B, generator=rng)).clamp(-0.88, 0.88)

    d_p = parent_morph.distortion_mat[primary_parents].cpu()
    eye_s = torch.eye(S, dtype=torch.float32).unsqueeze(0)
    d_child = 0.48 * d_p + 0.52 * eye_s + 0.31 * torch.randn(B, S, S, generator=rng)

    b_p = parent_morph.receptor_bias[primary_parents].cpu()
    bias = (0.65 * b_p + 0.10 * torch.randn(B, S, generator=rng)).clamp(-0.25, 0.25)

    lat_p = parent_morph.latency_ticks[primary_parents].cpu()
    if cfg.max_sensor_latency_ticks > 0:
        mut_mask = torch.rand(B, generator=rng) < 0.20
        rand_lat = torch.randint(0, cfg.max_sensor_latency_ticks + 1, (B,), generator=rng, dtype=torch.long)
        latency = torch.where(mut_mask, rand_lat, lat_p)
    else:
        latency = torch.zeros(B, dtype=torch.long)

    return SensoryMorphologyBatch(
        alpha=alpha.to(dev),
        sense_range=sense_range.to(dev),
        spectral_noise_std=spectral_noise_std.to(dev),
        heading_offset_rad=heading.to(dev),
        distortion_mat=d_child.to(dev),
        receptor_bias=bias.to(dev),
        latency_ticks=latency.to(dev),
    )


@torch.no_grad()
def collect_reference_activations(
    model: BatchedSensorimotorWorldModel,
    num_modes: int,
    seed: int,
    ref_steps: int = 24,
) -> dict[str, torch.Tensor]:
    """Runs all B organisms' compiled innate networks (`use_plasticity=False`) on a shared
    unsupervised sensory probe trajectory to record temporal cone & recurrent mode activations."""
    dev = model.device
    B = model.B

    gen = torch.Generator(device="cpu")
    gen.manual_seed(derive_deterministic_seed("rebasin_probe", seed))
    probe_obs = torch.tanh(0.85 * torch.randn((ref_steps, model.obs_dim), generator=gen)).to(dev)
    act_idx = torch.randint(0, model.candidate_actions.shape[0], (ref_steps,), generator=gen).to(dev)
    probe_u = model.candidate_actions[act_idx]

    h = model.init_hidden()
    prev_u = torch.zeros(B, 2, device=dev)

    cones_list: list[torch.Tensor] = []
    modes_list: list[torch.Tensor] = []

    for t in range(ref_steps):
        obs_t = probe_obs[t].unsqueeze(0).expand(B, -1)
        cone_t = model._extract_cone_features(obs_t, scale=0.0)  # [B, K, C]
        h = model.encode_and_step_rnn(obs_t, prev_u, h, use_plasticity=False)
        cones_list.append(cone_t)
        modes_list.append(h[:, :num_modes])
        prev_u = probe_u[t].unsqueeze(0).expand(B, -1)

    return {
        "cone": torch.cat(cones_list, dim=1),   # [B, T*K, C]
        "mode": torch.stack(modes_list, dim=1), # [B, T, M]
    }


def _solve_signed_unit_matching(act_p1: torch.Tensor, act_p2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Finds optimal hyperoctahedral signed permutation (pi, signs in {-1, +1}) maximizing
    sum_j |<act_p1[:, j], act_p2[:, pi[j]]>| for odd `tanh` layers."""
    sim = torch.matmul(act_p1.transpose(0, 1), act_p2).cpu().numpy()
    sim = np.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0)
    row_ind, col_ind = linear_sum_assignment(-np.abs(sim))
    matched_corr = sim[row_ind, col_ind]
    signs_np = np.where(matched_corr >= 0.0, 1.0, -1.0)
    dev = act_p1.device
    return (
        torch.tensor(col_ind, dtype=torch.long, device=dev),
        torch.tensor(signs_np, dtype=torch.float32, device=dev),
    )


def _solve_unit_matching(act_p1: torch.Tensor, act_p2: torch.Tensor) -> torch.Tensor:
    """Finds optimal permutation pi maximizing sum_j <act_p1[:, j], act_p2[:, pi[j]]> via Hungarian algorithm."""
    sim = torch.matmul(act_p1.transpose(0, 1), act_p2).cpu().numpy()
    sim = np.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0)
    _, col_ind = linear_sum_assignment(-sim)
    return torch.tensor(col_ind, dtype=torch.long, device=act_p1.device)


def select_parents_metabolic_tournament(
    terminal_energy: torch.Tensor,
    alive_mask: torch.Tensor,
    cfg: SensoriumConfig,
    rng: torch.Generator,
    tournament_k: int = 4,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Selects primary parents p1 and distinct secondary mates p2 via metabolic tournament selection,
    prioritizing surviving organisms that achieved reproductive threshold E >= E_repro."""
    B = terminal_energy.shape[0]
    dev = terminal_energy.device
    e_cpu = terminal_energy.detach().cpu()
    alive_cpu = alive_mask.detach().cpu()

    viable_cpu = alive_cpu & (e_cpu >= cfg.reproduction_threshold)
    eff_score = torch.where(alive_cpu, e_cpu - cfg.birth_conversion_loss, torch.full_like(e_cpu, -10.0))
    eff_score = eff_score + 1.5 * viable_cpu.float()

    cand_p1 = torch.randint(0, B, (B, tournament_k), generator=rng)
    p1_win = eff_score[cand_p1].argmax(dim=-1)
    p1_idx = cand_p1.gather(1, p1_win.unsqueeze(1)).squeeze(1)

    cand_p2 = torch.randint(0, B - 1, (B, tournament_k), generator=rng)
    cand_p2 = cand_p2 + (cand_p2 >= p1_idx.unsqueeze(1)).long()
    p2_win = eff_score[cand_p2].argmax(dim=-1)
    p2_idx = cand_p2.gather(1, p2_win.unsqueeze(1)).squeeze(1)

    stats_dict = {
        "survival_rate": round(float(alive_cpu.float().mean().item()), 4),
        "reproductive_viability_rate": round(float(viable_cpu.float().mean().item()), 4),
        "mean_terminal_energy": round(float(e_cpu.mean().item()), 4),
    }
    return p1_idx.to(dev), p2_idx.to(dev), stats_dict


@torch.no_grad()
def reproduce_next_generation(
    parent_genomes: DevelopmentalGenomeBatch,
    parent_model: BatchedSensorimotorWorldModel,
    parent_morph: SensoryMorphologyBatch,
    p1_idx: torch.Tensor,
    p2_idx: torch.Tensor,
    mode: RecombinationMode,
    cfg: SensoriumConfig,
    gen_seed: int,
    mutation_std: float = 0.09,
) -> tuple[DevelopmentalGenomeBatch, BatchedSensorimotorWorldModel, SensoryMorphologyBatch]:
    """Produces the next generation's developmental genomes, compiles them into fresh innate
    `BatchedSensorimotorWorldModel` weights (zeroing all Level-1 `fast_*` plasticity), and samples
    developmental offspring morphologies."""
    dev = parent_model.device
    B = parent_model.B
    M = parent_genomes.num_modes
    C = parent_model.cone_dim

    rng = torch.Generator(device="cpu")
    rng.manual_seed(derive_deterministic_seed(f"repro_{mode}", gen_seed))

    child_morph = inherit_sensory_morphologies(parent_morph, p1_idx, cfg, rng)
    ref_acts = (
        collect_reference_activations(parent_model, num_modes=M, seed=gen_seed)
        if mode in ("aligned", "aligned_mendelian")
        else None
    )

    child_fields: dict[str, list[torch.Tensor]] = {f: [] for f in GENOME_FIELD_NAMES}
    p1_list = p1_idx.cpu().tolist()
    p2_list = p2_idx.cpu().tolist()

    for c_i in range(B):
        i1 = p1_list[c_i]
        i2 = p2_list[c_i]
        g1 = extract_single_genome(parent_genomes, i1)

        if mode == "asexual":
            g_child = g1
        elif mode == "naive":
            g2 = extract_single_genome(parent_genomes, i2)
            g_child = {k: 0.5 * (g1[k] + g2[k]) for k in g1}
        elif mode == "modular":
            g2 = extract_single_genome(parent_genomes, i2)
            g_child = {}
            mod_choices = torch.randint(0, 2, (len(GENOME_MODULE_GROUPS),), generator=rng).tolist()
            for m_idx, (_, fnames) in enumerate(GENOME_MODULE_GROUPS.items()):
                donor = g1 if mod_choices[m_idx] == 0 else g2
                for fn in fnames:
                    g_child[fn] = donor[fn].clone()
            lr_mask = torch.randint(0, 2, (4,), generator=rng).to(dev) == 0
            g_child["log_lr"] = torch.where(lr_mask, g1["log_lr"], g2["log_lr"])
        elif mode == "aligned":
            assert ref_acts is not None
            g2_raw = extract_single_genome(parent_genomes, i2)
            pi_cone, cone_signs = _solve_signed_unit_matching(ref_acts["cone"][i1], ref_acts["cone"][i2])
            pi_mode = _solve_unit_matching(ref_acts["mode"][i1], ref_acts["mode"][i2])
            g2_aligned = permute_single_developmental_genome(g2_raw, pi_cone, pi_mode, cone_signs=cone_signs)
            g_child = {k: 0.5 * (g1[k] + g2_aligned[k]) for k in g1}
        elif mode == "aligned_mendelian":
            assert ref_acts is not None
            g2_raw = extract_single_genome(parent_genomes, i2)
            pi_cone, cone_signs = _solve_signed_unit_matching(ref_acts["cone"][i1], ref_acts["cone"][i2])
            pi_mode = _solve_unit_matching(ref_acts["mode"][i1], ref_acts["mode"][i2])
            g2_aligned = permute_single_developmental_genome(g2_raw, pi_cone, pi_mode, cone_signs=cone_signs)

            # Intact channel/locus Mendelian segregation (preserves each cone's 4D spectral hyperplane & mode dynamics!)
            c_mask = (torch.randint(0, 2, (C,), generator=rng) == 0).to(dev)  # [C]
            m_mask = (torch.randint(0, 2, (M,), generator=rng) == 0).to(dev)  # [M]
            m3_mask = torch.cat([m_mask, m_mask, m_mask], dim=0)              # [3*M]

            g_child = {}
            g_child["cone_w"] = torch.where(c_mask.unsqueeze(0), g1["cone_w"], g2_aligned["cone_w"])
            g_child["cone_b"] = torch.where(c_mask.unsqueeze(0), g1["cone_b"], g2_aligned["cone_b"])
            g_child["fwd_cone_gain"] = torch.where(c_mask.unsqueeze(1), g1["fwd_cone_gain"], g2_aligned["fwd_cone_gain"])
            g_child["val_cone_drive"] = torch.where(c_mask.unsqueeze(1), g1["val_cone_drive"], g2_aligned["val_cone_drive"])

            g_child["rnn_in_w"] = torch.where(m_mask.unsqueeze(0), g1["rnn_in_w"], g2_aligned["rnn_in_w"])
            g_child["rnn_rec_w"] = torch.where(m3_mask.unsqueeze(0), g1["rnn_rec_w"], g2_aligned["rnn_rec_w"])
            g_child["rnn_act_w"] = torch.where(m3_mask.unsqueeze(0), g1["rnn_act_w"], g2_aligned["rnn_act_w"])
            g_child["rnn_b"] = torch.where(m3_mask.unsqueeze(0), g1["rnn_b"], g2_aligned["rnn_b"])
            g_child["val_mode_drive"] = torch.where(m_mask.unsqueeze(1), g1["val_mode_drive"], g2_aligned["val_mode_drive"])

            rms_pick = bool(torch.randint(0, 2, (1,), generator=rng).item() == 0)
            g_child["fwd_rms_gain"] = g1["fwd_rms_gain"].clone() if rms_pick else g2_aligned["fwd_rms_gain"].clone()
            lr_mask = (torch.randint(0, 2, (4,), generator=rng) == 0).to(dev)
            g_child["log_lr"] = torch.where(lr_mask, g1["log_lr"], g2_aligned["log_lr"])
        else:
            raise ValueError(f"Unknown recombination mode: {mode}")

        # Biological neural symmetry neutral relabeling at birth (signed hyperoctahedral gauge on cones, S_M on modes)
        perm_c = torch.randperm(C, generator=rng).to(dev)
        rand_signs = (2 * torch.randint(0, 2, (C,), generator=rng) - 1).float().to(dev)
        perm_m = torch.randperm(M, generator=rng).to(dev)
        g_child = permute_single_developmental_genome(g_child, perm_c, perm_m, cone_signs=rand_signs)

        for fn in GENOME_FIELD_NAMES:
            child_fields[fn].append(g_child[fn])

    mutated: dict[str, torch.Tensor] = {}
    for fn in GENOME_FIELD_NAMES:
        stacked = torch.stack(child_fields[fn], dim=0)
        if fn == "log_lr":
            noise = 0.06 * torch.randn(stacked.shape, generator=rng, dtype=torch.float32).to(dev)
            mutated[fn] = (stacked + noise).clamp(math.log(0.0012), math.log(0.0080))
        else:
            noise = mutation_std * torch.randn(stacked.shape, generator=rng, dtype=torch.float32).to(dev)
            mutated[fn] = stacked + noise

    child_genomes = DevelopmentalGenomeBatch(**mutated)
    child_model = copy.deepcopy(parent_model)
    compile_genomes_to_world_model(child_genomes, child_model)
    return child_genomes, child_model, child_morph
