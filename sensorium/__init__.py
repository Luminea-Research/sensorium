"""Project Sensorium (V3) — Closed-loop imperfect perception, social epistemic vigilance,
and permutation-aligned neural weight recombination vs. regression-gated symbolic rule evolution.

Strictly isolated from ../v1/ and ../v2/.
"""

from .config import (
    CONFIRMATORY_WORLD_SEEDS,
    EXPERIMENTAL_ARMS,
    PHASE1_REVISED_HOLDOUT_SEEDS,
    PILOT_WORLD_SEEDS,
    VALIDATION_ASSAY_SEEDS,
    SensoriumConfig,
    detect_compute_device,
)

__all__ = [
    "CONFIRMATORY_WORLD_SEEDS",
    "EXPERIMENTAL_ARMS",
    "PHASE1_REVISED_HOLDOUT_SEEDS",
    "PILOT_WORLD_SEEDS",
    "VALIDATION_ASSAY_SEEDS",
    "SensoriumConfig",
    "detect_compute_device",
]
__version__ = "0.1.0"
