"""Unit, Mathematical Equivariance, and Causal Verification Tests for Phase II:
- Exact recurrent GRU + bilinear Kronecker permutation invariance (both full weight space & Developmental Genome)
- Strict non-Lamarckian fast-weight zeroing at birth
- Species-coherent congenital sensory imperfection
- Activation Git Re-Basin vs. Naive Unaligned Crossover & Two-Timescale (Level-1 + Level-2) Synergy
"""

from __future__ import annotations

import copy
import unittest

import torch

from sensorium.assays import compute_paired_power_sample_size, run_phase2_evolution_experiment
from sensorium.config import PILOT_WORLD_SEEDS, SensoriumConfig
from sensorium.evolution import (
    DevelopmentalGenomeBatch,
    compile_genomes_to_world_model,
    extract_single_genome,
    permute_single_developmental_genome,
    permute_single_innate_genome,
    reproduce_next_generation,
    sample_initial_genomes,
    sample_species_sensory_morphologies,
)
from sensorium.neural import BatchedSensorimotorWorldModel
from sensorium.world import BatchedSensoriumArena


class TestPhase2Evolution(unittest.TestCase):
    def test_developmental_genome_permutation_equivariance_is_exact(self) -> None:
        """Permuting cone channels (S_3) and recurrent GRU modes (S_6) of a DevelopmentalGenome
        must produce bit-for-bit (< 1e-5) identical multi-step recurrent world-model predictions."""
        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        cfg = SensoriumConfig()
        obs_dim = cfg.num_angular_sectors * cfg.spectral_bands + 5
        m_orig = BatchedSensorimotorWorldModel(2, obs_dim, cfg.num_angular_sectors, cfg.spectral_bands, seed=77, device=dev)
        m_perm = copy.deepcopy(m_orig)

        genomes = sample_initial_genomes(2, m_orig, seed=77, num_modes=6)
        # Amplify readout weights so all pathways carry strong non-zero signals
        genomes.fwd_cone_gain.mul_(15.0)
        genomes.fwd_rms_gain.mul_(15.0)
        genomes.val_cone_drive.mul_(15.0)
        genomes.val_mode_drive.mul_(15.0)
        compile_genomes_to_world_model(genomes, m_orig)

        g0_dict = extract_single_genome(genomes, 0)
        pi_cone = torch.tensor([2, 0, 1], dtype=torch.long, device=dev)
        cone_signs = torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float32, device=dev)
        pi_mode = torch.tensor([4, 1, 5, 0, 3, 2], dtype=torch.long, device=dev)
        g0_perm = permute_single_developmental_genome(g0_dict, pi_cone, pi_mode, cone_signs=cone_signs)

        perm_batch = DevelopmentalGenomeBatch(
            **{k: torch.stack([g0_perm[k], g0_dict[k]], dim=0) for k in g0_dict}
        )
        compile_genomes_to_world_model(perm_batch, m_perm)

        gen = torch.Generator(device="cpu").manual_seed(999)
        obs_seq = torch.tanh(torch.randn(15, obs_dim, generator=gen)).to(dev)
        u_seq = torch.tanh(torch.randn(15, 2, generator=gen)).to(dev)

        h1 = m_orig.init_hidden()
        h2 = m_perm.init_hidden()
        prev_u = torch.zeros(2, 2, device=dev)

        with torch.no_grad():
            for t in range(15):
                o_t = obs_seq[t].unsqueeze(0).expand(2, -1)
                u_t = u_seq[t].unsqueeze(0).expand(2, -1)
                h1 = m_orig.encode_and_step_rnn(o_t, prev_u, h1, use_plasticity=False)
                h2 = m_perm.encode_and_step_rnn(o_t, prev_u, h2, use_plasticity=False)
                po1, pv1 = m_orig.predict_next(o_t, h1, u_t, use_plasticity=False)
                po2, pv2 = m_perm.predict_next(o_t, h2, u_t, use_plasticity=False)
                self.assertLess(float((po1[0] - po2[0]).abs().max().item()), 1e-5)
                self.assertLess(float((pv1[0] - pv2[0]).abs().max().item()), 1e-5)
                prev_u = u_t

    def test_full_world_model_git_rebasin_permutation_equivariance_is_exact(self) -> None:
        """Permuting all 4 internal hidden layers (cone, latent, GRU gates, h_proj) directly in the
        14,000-synapse compiled weight space preserves recurrent multi-step predictions to < 1e-5."""
        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        cfg = SensoriumConfig()
        obs_dim = cfg.num_angular_sectors * cfg.spectral_bands + 5
        m_orig = BatchedSensorimotorWorldModel(1, obs_dim, cfg.num_angular_sectors, cfg.spectral_bands, seed=123, device=dev)
        # Fill motor slices with non-zero random weights to test full bilinear readout transport
        rng = torch.Generator(device="cpu").manual_seed(456)
        with torch.no_grad():
            m_orig.innate_fwd_w.copy_(0.15 * torch.randn(m_orig.innate_fwd_w.shape, generator=rng).to(dev))
            m_orig.innate_val_w.copy_(0.15 * torch.randn(m_orig.innate_val_w.shape, generator=rng).to(dev))

        m_perm = copy.deepcopy(m_orig)
        weight_keys = [
            "innate_cone_w", "innate_cone_b", "innate_enc_w", "innate_enc_b",
            "innate_gru_ih_w", "innate_gru_hh_w", "innate_gru_b",
            "innate_hproj_w", "innate_hproj_b", "innate_fwd_w", "innate_fwd_b",
            "innate_val_w", "innate_val_b",
        ]
        raw_dict = {k: getattr(m_orig, k)[0].clone() for k in weight_keys}
        pi_cone = torch.randperm(m_orig.cone_dim, generator=rng).to(dev)
        pi_lat = torch.randperm(m_orig.latent_dim, generator=rng).to(dev)
        pi_h = torch.randperm(m_orig.hidden_dim, generator=rng).to(dev)
        pi_proj = torch.randperm(m_orig.h_proj_dim, generator=rng).to(dev)

        perm_dict = permute_single_innate_genome(raw_dict, m_orig, pi_cone, pi_lat, pi_h, pi_proj)
        with torch.no_grad():
            for k, val in perm_dict.items():
                getattr(m_perm, k)[0].copy_(val)

        obs_seq = torch.tanh(torch.randn(12, 1, obs_dim, generator=rng)).to(dev)
        u_seq = torch.tanh(torch.randn(12, 1, 2, generator=rng)).to(dev)
        h1, h2 = m_orig.init_hidden(), m_perm.init_hidden()
        prev_u = torch.zeros(1, 2, device=dev)
        with torch.no_grad():
            for t in range(12):
                h1 = m_orig.encode_and_step_rnn(obs_seq[t], prev_u, h1, use_plasticity=False)
                h2 = m_perm.encode_and_step_rnn(obs_seq[t], prev_u, h2, use_plasticity=False)
                po1, pv1 = m_orig.predict_next(obs_seq[t], h1, u_seq[t], use_plasticity=False)
                po2, pv2 = m_perm.predict_next(obs_seq[t], h2, u_seq[t], use_plasticity=False)
                self.assertLess(float((po1 - po2).abs().max().item()), 1e-5)
                self.assertLess(float((pv1 - pv2).abs().max().item()), 1e-5)
                prev_u = u_seq[t]

    def test_strict_non_lamarckian_zeroing_and_species_imperfection(self) -> None:
        """Verifies species sensory imperfection ||o_0 - o_1|| > 0.30 and zero Lamarckian fast-weight leakage."""
        cfg = SensoriumConfig()
        dev = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        morph = sample_species_sensory_morphologies(8, cfg, seed=PILOT_WORLD_SEEDS[0], device=dev)
        arena = BatchedSensoriumArena(8, cfg, morph, seed=PILOT_WORLD_SEEDS[0], device=dev)
        with torch.no_grad():
            arena.pos.fill_(1.2)
            arena.vel.zero_()
            arena.obj_pos[:] = arena.obj_pos[0:1].expand(8, -1, -1)
            arena.peer_pos[:] = arena.peer_pos[0:1].expand(8, -1)
            obs = arena._compute_instant_observation(noise_scale=0.0)
        self.assertGreater(float(torch.linalg.norm(obs[0] - obs[1]).item()), 0.30)

        model = BatchedSensorimotorWorldModel(8, arena.obs_dim, cfg.num_angular_sectors, cfg.spectral_bands, seed=1, device=dev)
        genomes = sample_initial_genomes(8, model, seed=1)
        compile_genomes_to_world_model(genomes, model)
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(2.5)  # Simulate large lifetime plastic changes

        p1 = torch.arange(8, device=dev)
        p2 = torch.roll(p1, shifts=-1)
        _, child_model, _ = reproduce_next_generation(genomes, model, morph, p1, p2, "aligned", cfg, gen_seed=99)
        for p in child_model.parameters():
            self.assertEqual(float(p.abs().max().item()), 0.0, "Lamarckian leakage detected in fast_* weights!")

        pwr = compute_paired_power_sample_size([0.15, 0.22, 0.18, 0.11, 0.25, 0.19])
        self.assertGreater(float(pwr["cohens_dz"]), 1.0)
        self.assertLessEqual(int(pwr["required_k_80pct"]), 15)

    def test_phase2_aligned_recombination_beats_naive_crossover_smoke(self) -> None:
        """Fast 6-generation causal smoke test verifying Activation Git Re-Basin (`A3_aligned`)
        outperforms unaligned naive crossover (`A4_naive`) at maturity on pilot seed 10001."""
        res = run_phase2_evolution_experiment(
            seed=PILOT_WORLD_SEEDS[0],
            batch_size=24,
            num_generations=6,
            life_macro_steps=80,
            cal_macro_steps=110,
            arms=("A3_aligned", "A4_naive"),
        )
        act_net = res["A3_aligned"].g_final_eval.mature_tT.foraging_net_intake
        nai_net = res["A4_naive"].g_final_eval.mature_tT.foraging_net_intake
        self.assertGreater(act_net, nai_net)


if __name__ == "__main__":
    unittest.main()
