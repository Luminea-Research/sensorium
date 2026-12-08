"""Unit, Gauge-Invariance, and Causal Verification Tests for Phase IV:
- Gauge-invariance of expressed Red-Queen pathogen phenotype under hyperoctahedral signed permutations
- Orthogonal single-factor regime-shock ablation (`A6_no_shock` vs. `with_regime_shock`)
- Formal 2x2 Neuro-Symbolic Factorial Experiment (`A0`, `A8_symbolic`, `Path2_neural`, `A9_hybrid`)
"""

from __future__ import annotations

import copy
import unittest

import torch

from sensorium.amplifiers import extract_gauge_invariant_phenotype
from sensorium.assays import (
    run_2x2_neuro_symbolic_experiment,
    run_regime_shock_single_factor_ablation,
)
from sensorium.config import PILOT_WORLD_SEEDS, SensoriumConfig
from sensorium.evolution import (
    DevelopmentalGenomeBatch,
    compile_genomes_to_world_model,
    extract_single_genome,
    permute_single_developmental_genome,
    sample_initial_genomes,
)
from sensorium.neural import BatchedSensorimotorWorldModel


class TestPhase4AmplifiersHybrid(unittest.TestCase):
    def test_gauge_invariant_phenotype_is_strictly_invariant_under_signed_permutations(self) -> None:
        """Relabeling hidden cone channels (B_3) and recurrent GRU modes (S_6) of a monoclonal clone
        must produce the EXACT same 16D pathogen susceptibility phenotype (< 1e-5)."""
        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        cfg = SensoriumConfig()
        obs_dim = cfg.num_angular_sectors * cfg.spectral_bands + 5
        m1 = BatchedSensorimotorWorldModel(2, obs_dim, cfg.num_angular_sectors, cfg.spectral_bands, seed=33, device=dev)
        m2 = copy.deepcopy(m1)

        genomes = sample_initial_genomes(2, m1, seed=33, num_modes=6)
        compile_genomes_to_world_model(genomes, m1)

        g0 = extract_single_genome(genomes, 0)
        pi_c = torch.tensor([2, 0, 1], dtype=torch.long, device=dev)
        signs_c = torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float32, device=dev)
        pi_m = torch.tensor([3, 5, 0, 4, 1, 2], dtype=torch.long, device=dev)
        g0_perm = permute_single_developmental_genome(g0, pi_c, pi_m, cone_signs=signs_c)

        perm_batch = DevelopmentalGenomeBatch(**{k: torch.stack([g0_perm[k], g0[k]], dim=0) for k in g0})
        compile_genomes_to_world_model(perm_batch, m2)

        p1 = extract_gauge_invariant_phenotype(m1)[0]
        p2 = extract_gauge_invariant_phenotype(m2)[0]
        self.assertLess(float((p1 - p2).abs().max().item()), 1e-5)

    def test_regime_shock_ablation_and_2x2_neuro_symbolic_smoke(self) -> None:
        """Verifies single-factor regime-shock ablation and 2x2 neuro-symbolic interaction execution."""
        seeds = PILOT_WORLD_SEEDS[:3]

        shock_res = run_regime_shock_single_factor_ablation(
            world_seeds=seeds,
            batch_per_world=16,
            evolve_generations=6,
            test_macro_steps=200,
        )
        with_shock = shock_res["with_regime_shock"]
        self.assertGreater(
            float(with_shock["plastic_post_shock_mean"]),
            float(with_shock["innate_only_post_shock_mean"]),
        )

        ns_res = run_2x2_neuro_symbolic_experiment(
            world_seeds=seeds,
            batch_per_world=16,
            total_macro_steps=160,
            shock_macro_step=80,
            enable_shock=True,
        )
        cells = ns_res["cells"]
        self.assertEqual(len(cells), 4)
        self.assertGreater(cells["N1_S1_A9_hybrid"].mean_accepted_rule_revisions, 0.05)
        self.assertGreater(
            cells["N1_S1_A9_hybrid"].mean_total_intake,
            cells["N0_S0_A0_static"].mean_total_intake,
        )


if __name__ == "__main__":
    unittest.main()
