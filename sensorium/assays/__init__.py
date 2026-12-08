"""Quantitative causal assays for Project Sensorium (V3)."""

from .phase1_perception import (
    Phase1AssayMetrics,
    evaluate_frozen_cohort,
    run_phase1_quadruplet_experiment,
)
from .phase2_evolution import (
    PHASE2_ARM_SPECS,
    DualCheckpointMetrics,
    Phase2ArmResult,
    compute_paired_power_sample_size,
    evaluate_dual_checkpoints,
    run_cohort_lifetime,
    run_phase2_evolution_experiment,
)
from .phase3_social import (
    Phase3ArmMetrics,
    calibrate_multiworld_focal_models,
    run_phase3_multiworld_experiment,
)
from .phase4_amplifiers_hybrid import (
    FactorialCellMetrics,
    run_2x2_neuro_symbolic_experiment,
    run_red_queen_pathogen_single_factor_ablation,
    run_regime_shock_single_factor_ablation,
)

__all__ = [
    "DualCheckpointMetrics",
    "FactorialCellMetrics",
    "PHASE2_ARM_SPECS",
    "Phase1AssayMetrics",
    "Phase2ArmResult",
    "Phase3ArmMetrics",
    "calibrate_multiworld_focal_models",
    "compute_paired_power_sample_size",
    "evaluate_dual_checkpoints",
    "evaluate_frozen_cohort",
    "run_2x2_neuro_symbolic_experiment",
    "run_cohort_lifetime",
    "run_phase1_quadruplet_experiment",
    "run_phase2_evolution_experiment",
    "run_phase3_multiworld_experiment",
    "run_red_queen_pathogen_single_factor_ablation",
    "run_regime_shock_single_factor_ablation",
]
