# Sensorium — Embodied Simulation Testbed for Sensorimotor Efference Coupling, Neural Recombination, and Signal Filtering

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24982881.svg)](https://doi.org/10.5281/zenodo.24982881)

**Author:** Martin Schweizer · Independent AI Research ([luminea-research.org](https://luminea-research.org)), Munich, Germany  
**Repository:** [github.com/Luminea-Research/sensorium](https://github.com/Luminea-Research/sensorium) · **DOI (all versions):** [10.5281/zenodo.24982881](https://doi.org/10.5281/zenodo.24982881) (`v1.0.0`: `10.5281/zenodo.24982882`) · **Release:** `1.0.1` · **License:** Apache-2.0 (Code) · CC-BY-4.0 (Data & Manuscripts)

This repository contains the complete PyTorch/CUDA simulation engine, four-stage causal experimental assays, Round-1 and Round-2 control & sensitivity runners, raw $k = 30$ holdout world datasets, cryptographic SHA-256 manifests, unit tests, and trilingual (English, German, and Chinese) manuscripts for:

> **Sensorium: Sensorimotor Efference Coupling, Activity-Aligned Neural Recombination, Receiver Signal Filtering, and Valence-Reversal Adaptation Under Individual Sensory Distortion** (December 2026).

---

## Overview & Key Empirical Findings ($k = 30$ Holdout Worlds per Assay)

*Sensorium* evaluates recurrent bilinear forward world-model organisms (`302` heritable developmental genes compiling into `16,956` plastic synapses) equipped with individual congenital sensor distortions ($D_i \in O(4)$, receptor biases $b_i$, angular offsets $\Delta\psi_i$, acuity limits $\alpha_i$, and conduction delays $\tau_i$) on consumer `4 GB VRAM` hardware (`NVIDIA GeForce RTX 3050 Ti Laptop GPU`, zero external LLM API calls).

Testing the guiding hypothesis that active perception, two-parent genetic recombination, and social communication each produce a statistically significant foraging gain ($p_{\text{Holm}} < 0.05$) over matched passive, clonal, and solo baselines yields a three-part empirical verdict:

1. **Pillar I — Sensorimotor Perception (Supported; Driven by Matched Efference Copy):** Self-controlled movement outperforms an active-limb Held & Hein yoked twin (`+0.4409` vs. `+0.0529` net intake, $p_{\text{Holm}} = 1.86 \times 10^{-8}$; mirror contingency `80.52%` vs. `49.58%`). A non-steering `Passive Efference-Yoked` twin receiving its own distorted sensors paired with the true propelling gondola thrusts recovers `+0.4000` (`79.58%` mirror, TOST-equivalent within $\pm 0.15$ units, $p = 0.0110$), isolating matched sensorimotor efference coupling—rather than closed-loop action choice—as the primary calibration requirement.
2. **Pillar II — Two-Parent Neural Recombination (Not Supported at This Scale):** Activity-aligned weight blending repairs crossover loss across independently initialized founders without artificial birth relabeling (`+0.5387` vs. `+0.2926`, $p_{\text{Holm}} = 0.0228$), whereas populations descending from a single common ancestor preserve hidden-unit correspondence naturally over 10 generations (`+0.4924` unaligned). However, aligned recombination matches—without exceeding—single-parent clonal mutation (`+0.5374` vs. `+0.5280`, TOST-equivalent within $\pm 0.22$) and yields no significant Baldwin acceleration over non-plastic evolution ($p_{\text{Holm}} = 0.209$).
3. **Pillar III — Social Signal Filtering (Conditionally Supported Under Honest Majority):** When honest broadcasts predominate (Environment 2), social signaling adds `+1.5882` energy units over solo foraging (`+1.9610` vs. `+0.3728`, $p_{\text{Holm}} = 3.43 \times 10^{-6}$). Under 58% deceptive/noisy broadcasts (Environment 1), three-criterion filtering prevents unfiltered collapse (`+0.7776` vs. `-3.9311`), and a clean single-factor pre-action consistency check ($\beta_D = 0.85$, fixed post-action credit constants) significantly increases trust separation and intake (`+1.1218` vs. `+0.4051`, $p_{\text{Holm}} = 0.0201$).
4. **Ecological Stressors & $2 \times 2$ Hybrid Coupling:** Online learning outperforms fixed instincts after a valence swap at birth (`+0.1706` vs. `-0.4017`, `Regime × Plasticity` interaction $p_{\text{Holm}} = 0.164$, n.s.). Across a $1\times\text{–}5\times$ coevolving pathogen virulence sweep, Mendelian aligned recombination incurs lower pathogen drain than clonal lineages (`0.0259` vs. `0.0707` at $1\times$; `0.1209` vs. `0.2567` at $5\times$, all $p_{\text{Holm}} \le 9.20 \times 10^{-4}$) without yielding a significant net energy advantage ($p_{\text{Holm}} = 1.0$). In a $2 \times 2$ mid-life polarity-reversal assay, additive neuro-symbolic action-value coupling is strictly sub-additive ($\hat{\beta}_{12} = -0.8896$, $p_{\text{Holm}} = 1.12 \times 10^{-8}$).

---

## Repository Structure

```text
├── CITATION.cff                         # Citation metadata (CFF 1.2.0)
├── LICENSE                              # Apache-2.0 (Code) & CC-BY-4.0 (Data & Manuscripts)
├── pyproject.toml                       # Python 3.11+ package specification
├── README.md                            # Overview & reproduction instructions
├── SENSORIUM_DESIGN.md                  # Initial 4-phase pilot-stage architectural blueprint
├── sensorium/                           # Core PyTorch/CUDA simulation & assay package (20 modules)
│   ├── config.py                        # Disjoint seed partitions & SensoriumConfig
│   ├── world/physics_and_sensors.py     # Continuous 2D arena, mirror wall & O(4) sensory distortion
│   ├── neural/world_model.py            # 302-gene developmental genome -> 16,956-synapse GRU world model
│   ├── evolution/recombination.py       # B_3 x S_6 activation-aligned blending & Mendelian crossover
│   ├── social/                          # Pure-CUDA MultiWorldSocialArena & 3-criterion receiver filter
│   ├── amplifiers/                      # Frequency-dependent pathogens & spectral valence reversals
│   ├── symbolic/rule_engine.py          # Validation-gated compass & polarity-flip rule module
│   └── assays/                          # Phases I–IV experimental protocols
├── scripts/
│   ├── verify_v3_paper_results.py       # Deterministic CPU-only audit of all hashes, stats & paper tokens (< 1 s)
│   ├── generate_v3_figures.py           # Localized (EN/DE/ZH) vector SVG generator + XML overlap audit
│   ├── build_v3_publication_html.py     # Zero-CDN standalone academic HTML compiler
│   ├── run_confirmatory_v3.py           # Primary k = 30 holdout runner (90,001..90,030)
│   ├── run_v3_revision_holdout_and_stats.py       # Round-1 active-limb yoked holdout (95,001..95,030) & TOST/power
│   ├── run_v3_round2_controls_and_sensitivity.py  # Round-2 efference-yoked, natural ancestry, beta_D & virulence sweeps
│   └── run_phase1_pilot.py .. run_phase4_pilot.py # Pilot development scripts (10,001..10,010)
├── tests/                               # 14 unit, isolation & confirmatory audit tests
├── results/                             # Raw k = 30 holdout JSON datasets, pilot summaries & SHA-256 manifests
└── publication/                         # PAPER_EN, PAPER_DE & PAPER_ZH (.md, .html, .pdf) + 9 localized vector SVGs
```

---

## Quick Verification (`< 5 s`, Zero GPU or API Keys Required)

Requires Python 3.11+ with `numpy`, `scipy`, and `torch`.

```bash
# 1. Independently recompute all SHA-256 digests, tensor counts (302 -> 16,956),
#    means, SDs, bootstrap 95% CIs, Wilcoxon/t-test/Holm p-values, TOST bounds, and paper numbers
python scripts/verify_v3_paper_results.py

# 2. Run the full 14-test unit, isolation, and statistical audit suite
python -m unittest discover -s tests -v

# 3. Regenerate all 9 localized vector SVGs and standalone HTML papers
python scripts/generate_v3_figures.py
python scripts/build_v3_publication_html.py
```

## Full Holdout Campaign Reproduction

```bash
python scripts/run_confirmatory_v3.py --workers 4
python scripts/run_v3_revision_holdout_and_stats.py
python scripts/run_v3_round2_controls_and_sensitivity.py
```
