"""Unit & Causal Verification Tests for Phase I (Imperfect Perception, Forward World Model,
Held & Hein Active-vs.-Passive Yoked Control, and Mirror Self-Recognition)."""

from __future__ import annotations

import unittest

import torch

from sensorium.assays import run_phase1_quadruplet_experiment
from sensorium.config import PILOT_WORLD_SEEDS, SensoriumConfig
from sensorium.world import BatchedSensoriumArena, sample_sensory_morphologies


class TestPhase1Perception(unittest.TestCase):
    def test_individualized_perception_differs_at_identical_coordinates(self) -> None:
        """Two organisms placed at the exact same (x, y) coordinate must receive systematically
        different sensory observations due to congenital distortion D_i, bias b_i, and bandwidth alpha_i."""
        cfg = SensoriumConfig()
        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        morph = sample_sensory_morphologies(8, cfg, seed=PILOT_WORLD_SEEDS[0], device=dev)
        arena = BatchedSensoriumArena(8, cfg, morph, seed=PILOT_WORLD_SEEDS[0], device=dev)

        with torch.no_grad():
            # Force all 8 organisms and all objects to identical arena coordinates
            arena.pos.fill_(1.5)
            arena.vel.zero_()
            arena.obj_pos[:] = arena.obj_pos[0:1].expand(8, -1, -1)
            arena.peer_pos[:] = arena.peer_pos[0:1].expand(8, -1)
            obs_noiseless = arena._compute_instant_observation(noise_scale=0.0)

        diff_0_1 = float(torch.linalg.norm(obs_noiseless[0] - obs_noiseless[1]).item())
        self.assertGreater(diff_0_1, 0.35, "Organisms at identical coordinates must not share identical raw perceptions")

    def test_phase1_held_and_hein_and_mirror_contingency(self) -> None:
        """Verifies that active closed-loop sensorimotor experience outperforms passive yoked gondola
        and alien-sensor training across causal intervention prediction, mirror self-recognition,
        and unseen distorted foraging."""
        results = run_phase1_quadruplet_experiment(
            seed=PILOT_WORLD_SEEDS[0],
            batch_size=32,
            dev_macro_steps=220,
        )
        act = results["active_closed_loop"]
        yok = results["passive_yoked_gondola"]
        nom = results["passive_no_motor"]
        ali = results["passive_alien_sensor"]
        inn = results["untrained_innate"]

        # 0. Active-limb yoked gondola must actively update motor columns (strictly non-degenerate vs untrained)
        self.assertNotAlmostEqual(yok.intervention_action_mse, inn.intervention_action_mse, places=5)
        self.assertAlmostEqual(nom.intervention_action_mse, inn.intervention_action_mse, places=5)

        # 1. Counterfactual motor-intervention error must be strictly lower for Active than Passive Yoked & Untrained
        self.assertLess(act.intervention_action_mse, yok.intervention_action_mse)
        self.assertLess(act.intervention_action_mse, inn.intervention_action_mse)

        # 2. Mirror self-vs-peer discrimination must exceed passive yoked gondola
        self.assertGreater(act.mirror_self_accuracy, yok.mirror_self_accuracy)

        # 3. Active calibration to own sensors must beat training on alien sensors (D_J != D_i) on food/toxin valence
        self.assertGreater(act.valence_prediction_corr, ali.valence_prediction_corr)
        self.assertGreater(act.foraging_net_intake, inn.foraging_net_intake)


if __name__ == "__main__":
    unittest.main()
