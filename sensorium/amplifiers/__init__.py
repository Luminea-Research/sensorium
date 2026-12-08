"""Phase-IV Ecological Amplifiers: Frequency-Dependent Red-Queen Pathogens & Episodic Regime Shocks."""

from .ecological_amplifiers import (
    PureCudaRegimeShockArena,
    RedQueenPathogenEngine,
    extract_gauge_invariant_phenotype,
)

__all__ = [
    "PureCudaRegimeShockArena",
    "RedQueenPathogenEngine",
    "extract_gauge_invariant_phenotype",
]
