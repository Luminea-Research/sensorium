"""Unit test wrapper executing the deterministic cryptographic freeze and statistical audit
for the locked k = 30 confirmatory campaign (`90_001..90_030`) and publication artifacts."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path


class TestConfirmatoryPaperAudit(unittest.TestCase):
    def test_frozen_hashes_and_all_confirmatory_paper_statistics(self) -> None:
        v3_root = Path(__file__).resolve().parent.parent
        script = v3_root / "scripts" / "verify_v3_paper_results.py"
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(v3_root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Audit failed:\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("ALL HOLDOUT CHECKS, HASHES, TOST & HTML RENDERS VERIFIED (100%)", proc.stdout)


if __name__ == "__main__":
    unittest.main()
