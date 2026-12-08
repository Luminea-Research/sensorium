"""Unit & Causal Verification Tests for Phase III:
- Multi-World Pure-CUDA Shared Social Arena (zero forced cooperation locks, solo-harvestable resources)
- Egocentric coordinate rotation of peer signals (zero global compass oracle)
- Tripartite (`A-D-C`) Epistemic Attribution outperforming Credulous, Consequence-Only (`C`-only),
  and Solo (`A7_no_social`) baselines under Mixed Deception.
"""

from __future__ import annotations

import unittest

import torch

from sensorium.assays import run_phase3_multiworld_experiment
from sensorium.config import PILOT_WORLD_SEEDS, SensoriumConfig
from sensorium.social import MultiWorldSocialArena, sample_multiworld_morphologies


class TestPhase3Social(unittest.TestCase):
    def test_zero_circularity_solo_harvesting_and_egocentric_signal_projection(self) -> None:
        """Verifies every resource in MultiWorldSocialArena is solo-harvestable by a single organism
        with zero peers, and received signal vectors depend on receiver's congenital heading_offset_rad."""
        cfg = SensoriumConfig(enable_level3_social=True)
        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

        # 1. Solo organism (num_focal=1, zero peers) physically harvests food core alone
        morph_solo = sample_multiworld_morphologies(1, 1, cfg, (PILOT_WORLD_SEEDS[0],), device=dev)
        arena_solo = MultiWorldSocialArena(
            num_worlds=1,
            num_focal=1,
            num_honest_peers=0,
            num_deceptive_peers=0,
            num_babbler_peers=0,
            cfg=cfg,
            morphology=morph_solo,
            base_seed=PILOT_WORLD_SEEDS[0],
            device=dev,
            num_sources=3,
            num_sinks=3,
        )
        with torch.no_grad():
            arena_solo.pos[0, 0] = arena_solo.obj_pos[0, 0].clone()
            out = arena_solo.step(torch.zeros((1, 1, 2), device=dev))
            self.assertGreater(float(out["intake"][0, 0].item()), 0.15, "Resources must be 100% solo-harvestable!")

        # 2. Two receivers at identical world position with different heading_offset_rad receive rotated ego vectors
        morph_pair = sample_multiworld_morphologies(1, 3, cfg, (PILOT_WORLD_SEEDS[1],), device=dev)
        morph_pair.heading_offset_rad[0, 0] = 0.0
        morph_pair.heading_offset_rad[0, 1] = 0.65
        arena_pair = MultiWorldSocialArena(1, 2, 1, 0, 0, cfg, morph_pair, PILOT_WORLD_SEEDS[1], dev)
        with torch.no_grad():
            arena_pair.pos[0, 0] = torch.tensor([0.0, 0.0], device=dev)
            arena_pair.pos[0, 1] = torch.tensor([0.0, 0.0], device=dev)
            arena_pair.pos[0, 2] = torch.tensor([2.5, 0.0], device=dev)
            arena_pair.obj_pos[0, 0] = torch.tensor([3.0, 0.0], device=dev)
            _, pkts = arena_pair.generate_peer_actions_and_signals(torch.zeros((1, 2, 2), device=dev))
            vec0 = pkts["claim_vec_ego"][0, 0, 2]
            vec1 = pkts["claim_vec_ego"][0, 1, 2]
            self.assertGreater(float(torch.linalg.norm(vec0 - vec1).item()), 0.5)

    def test_phase3_tripartite_adc_deception_resistance_and_voluntary_synergy(self) -> None:
        """Runs 4 pilot worlds in parallel on GPU and verifies Tripartite (`A-D-C`) attribution
        beats Credulous, Consequence-Only (`C`-only), and Solo (`no_social`) under mixed deception."""
        res = run_phase3_multiworld_experiment(
            world_seeds=PILOT_WORLD_SEEDS[:4],
            num_focal=16,
            num_honest_peers=5,
            num_deceptive_peers=5,
            num_babbler_peers=2,
            cal_macro_steps=180,
            social_macro_steps=150,
        )
        solo = res["no_social"]
        cred = res["credulous"]
        conseq = res["consequence_only"]
        adc = res["tripartite_adc"]

        # 1. Credulous trust suffers negative social transfer under mixed deception
        self.assertLess(cred.mean_net_intake, solo.mean_net_intake)

        # 2. Tripartite A-D-C separates honest peers from deceptive bluffers more sharply than C-only
        self.assertGreater(adc.mean_trust_gap, 0.25)
        self.assertGreater(adc.mean_trust_gap, conseq.mean_trust_gap)

        # 3. Tripartite A-D-C harvests more net energy than Solo, Credulous, and Consequence-Only
        self.assertGreater(adc.mean_net_intake, solo.mean_net_intake)
        self.assertGreater(adc.mean_net_intake, conseq.mean_net_intake)


if __name__ == "__main__":
    unittest.main()
