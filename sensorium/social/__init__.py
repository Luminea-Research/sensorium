"""Phase-III Multi-World Shared Social Arena & Module `M3` Tripartite Epistemic Attribution."""

from .epistemic_m3 import SOCIAL_MODES, BatchedSocialEpistemicModule, SocialMode
from .social_arena import MultiWorldMorphology, MultiWorldSocialArena, sample_multiworld_morphologies

__all__ = [
    "BatchedSocialEpistemicModule",
    "MultiWorldMorphology",
    "MultiWorldSocialArena",
    "SOCIAL_MODES",
    "SocialMode",
    "sample_multiworld_morphologies",
]
