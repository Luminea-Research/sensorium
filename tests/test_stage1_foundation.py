"""Stage-1 Foundation & Isolation Tests for Project Sensorium (V3)."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

import torch

from sensorium import (
    CONFIRMATORY_WORLD_SEEDS,
    EXPERIMENTAL_ARMS,
    PHASE1_REVISED_HOLDOUT_SEEDS,
    PILOT_WORLD_SEEDS,
    VALIDATION_ASSAY_SEEDS,
    SensoriumConfig,
    detect_compute_device,
)
from sensorium.config import derive_deterministic_seed

V3_ROOT = Path(__file__).resolve().parent.parent


class TestStage1Foundation(unittest.TestCase):
    def test_strict_isolation_from_v1_and_v2(self) -> None:
        """Verifies zero imports from v1, v2, luminea, or pruefstein anywhere in v3/."""
        forbidden = {"v1", "v2", "luminea", "pruefstein", "aeonia"}
        py_files = (
            list((V3_ROOT / "sensorium").rglob("*.py"))
            + list((V3_ROOT / "tests").rglob("*.py"))
            + list((V3_ROOT / "scripts").rglob("*.py"))
        )
        self.assertGreaterEqual(len(py_files), 3)

        for py in py_files:
            if py.resolve() == Path(__file__).resolve():
                continue
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0].lower()
                        self.assertNotIn(top, forbidden, f"Forbidden import {alias.name} in {py}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0].lower()
                    self.assertNotIn(top, forbidden, f"Forbidden import {node.module} in {py}")

    def test_disjoint_seed_partitions_and_9_arms(self) -> None:
        pilot = set(PILOT_WORLD_SEEDS)
        val = set(VALIDATION_ASSAY_SEEDS)
        conf = set(CONFIRMATORY_WORLD_SEEDS)
        rev1 = set(PHASE1_REVISED_HOLDOUT_SEEDS)
        self.assertEqual(len(pilot & val), 0)
        self.assertEqual(len(pilot & conf), 0)
        self.assertEqual(len(val & conf), 0)
        self.assertEqual(len(rev1 & pilot), 0)
        self.assertEqual(len(rev1 & val), 0)
        self.assertEqual(len(rev1 & conf), 0)
        self.assertEqual(len(conf), 30)
        self.assertEqual(len(rev1), 30)
        self.assertEqual(len(EXPERIMENTAL_ARMS), 11)

        s1 = derive_deterministic_seed("world_init", 90_001)
        s2 = derive_deterministic_seed("world_init", 90_001)
        s3 = derive_deterministic_seed("pathogen", 90_001)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)

    def test_energy_conservation_and_cuda_batched_tensor_smoke(self) -> None:
        cfg = SensoriumConfig()
        self.assertLess(cfg.offspring_seed_energy, cfg.reproduction_threshold)

        info = detect_compute_device(prefer_cuda=True)
        dev = info["device"]
        self.assertIsInstance(dev, torch.device)
        # Verify CUDA acceleration on machines equipped with an NVIDIA GPU
        if torch.cuda.is_available():
            self.assertEqual(info["backend"], "cuda")
            self.assertGreater(float(info["total_vram_mb"]), 2000.0)

        # Batched population forward+backward plasticity smoke test (64 organisms in parallel)
        torch.manual_seed(42)
        pop_size, obs_dim, hid_dim = cfg.max_population, 24, 96
        w1 = torch.randn(pop_size, obs_dim, hid_dim, device=dev, requires_grad=True)
        obs = torch.randn(pop_size, 1, obs_dim, device=dev)
        pred = torch.tanh(torch.bmm(obs, w1)).sum()
        pred.backward()
        self.assertIsNotNone(w1.grad)
        self.assertEqual(tuple(w1.grad.shape), (pop_size, obs_dim, hid_dim))


if __name__ == "__main__":
    unittest.main()
