"""Core configuration, hardware device detection, and strictly disjoint seed registries
for Project Sensorium (V3).

Implements the revised 4-Phase Causal Research Blueprint:
- Strictly disjoint RNG seed partitions: Pilot (`10_001..10_020`), Validation (`50_001..50_050`),
  and Confirmatory (`90_001..90_030` — supporting pilot-powered k = 20..30 confirmatory worlds).
- Orthogonal single-factor experimental arms (separating pathogens, regime shocks, recombination
  modes, and the 2x2 neuro-symbolic interaction matrix).
- Explicit Metabolic Energy Budget parameters (including birth conversion loss).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

import torch

PILOT_WORLD_SEEDS: tuple[int, ...] = tuple(10_001 + i for i in range(20))
VALIDATION_ASSAY_SEEDS: tuple[int, ...] = tuple(50_001 + i for i in range(50))
CONFIRMATORY_WORLD_SEEDS: tuple[int, ...] = tuple(90_001 + i for i in range(30))
PHASE1_REVISED_HOLDOUT_SEEDS: tuple[int, ...] = tuple(95_001 + i for i in range(30))

ArmId = Literal[
    "A0", "A1", "A2", "A3_mod", "A3_act", "A4_naive",
    "A5_no_pathogen", "A6_no_shock", "A7_no_social",
    "A8_symbolic", "A9_hybrid",
]

EXPERIMENTAL_ARMS: dict[ArmId, str] = {
    "A0": "Static G0 Baseline (No Evolution, No Lifetime Plasticity)",
    "A1": "Passive Yoked Gondola Control (Held & Hein — Identical Sensory Stream, No Motor Contingency)",
    "A2": "Path 2 Neural — Active + Asexual Weight Mutation",
    "A3_mod": "Path 2 Neural — Active + Whole-Module Sexual Recombination",
    "A3_act": "Path 2 Neural — Active + Activation-Aligned (Git Re-Basin) Sexual Recombination",
    "A4_naive": "Path 2 Neural — Active + Naive Unaligned Weight Crossover (Negative Control)",
    "A5_no_pathogen": "Single-Factor Ablation — Active Sexual without Red-Queen Pathogens",
    "A6_no_shock": "Single-Factor Ablation — Active Sexual without Episodic Regime Shocks",
    "A7_no_social": "Single-Factor Ablation — Active Sexual with Muted Social Channel",
    "A8_symbolic": "Path 1 Symbolic — Regression-Gated Rule Evolution (Zero Neural Plasticity)",
    "A9_hybrid": "Path 1+2 Hybrid — 2x2 Neuro-Symbolic Interaction Arm",
}


@dataclass(frozen=True)
class SensoriumConfig:
    """Immutable physical, metabolic, and three-level learning constants for Sensorium."""

    # Continuous 2D arena geometry [-arena_half_size, +arena_half_size]^2
    arena_half_size: float = 5.5
    dt: float = 0.32
    velocity_damping: float = 0.72

    # Population capacities
    initial_population: int = 24
    max_population: int = 64
    zone1_carrying_capacity: int = 16

    # Metabolic Energy Budget (exact energy balance including birth conversion overhead)
    initial_energy: float = 1.00
    reproduction_threshold: float = 1.90
    offspring_seed_energy: float = 0.75
    birth_conversion_loss: float = 0.20
    basal_metabolic_drain: float = 0.0040
    motor_cost_coeff: float = 0.0025
    signal_cost_coeff: float = 0.0012
    plasticity_cost_coeff: float = 0.0008

    # Individualized imperfect perception
    num_angular_sectors: int = 12
    spectral_bands: int = 4
    max_sensor_latency_ticks: int = 2
    enable_mirror_wall: bool = True  # Reflective wall at x = +arena_half_size

    # Three-level learning switches (independently toggleable for clean ablations)
    enable_level1_plasticity: bool = True
    enable_level2_evolution: bool = False
    enable_level3_social: bool = False

    # Ecological amplifiers (disabled in Phase I baseline; toggled individually in Phase IV)
    enable_pathogens: bool = False
    enable_regime_shocks: bool = False
    shock_mean_interval_ticks: int = 400

    # Hardware safety ceiling for 4 GB Laptop GPU
    max_vram_budget_mb: int = 2200


def derive_deterministic_seed(namespace: str, base_seed: int) -> int:
    """Derives a reproducible 31-bit integer sub-seed from `(namespace, base_seed)` via SHA-256."""
    digest = hashlib.sha256(f"sensorium-v3::{namespace}::{base_seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFF_FFFF


def detect_compute_device(prefer_cuda: bool = True) -> dict[str, object]:
    """Detects PyTorch compute device and reports GPU name and VRAM capacity."""
    if prefer_cuda and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        total_mb = round(props.total_memory / (1024 * 1024), 1)
        return {
            "device": torch.device("cuda:0"),
            "backend": "cuda",
            "name": props.name,
            "total_vram_mb": total_mb,
            "cuda_version": torch.version.cuda,
        }
    return {
        "device": torch.device("cpu"),
        "backend": "cpu",
        "name": "CPU",
        "total_vram_mb": 0.0,
        "cuda_version": None,
    }
