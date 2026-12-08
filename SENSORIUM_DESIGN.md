# Project Sensorium (V3) — Scientific Architecture & 4-Phase Causal Research Blueprint

**Research Initiative:** Luminea Research (`luminea-research.org`), Munich, Germany  
**Project Code:** `Sensorium` (`v3/`)  
**Runtime Scope:** Isolated Python 3.11 + PyTorch CUDA (`NVIDIA GeForce RTX 3050 Ti`, 4 GB VRAM) · Zero imports from `v1/` or `v2/`

---

## 1. Overarching Research Question & Epistemological Discipline

### 1.1 Central Research Question
> *Under what ecological and architectural conditions do individualized imperfect perception, active sensorimotor experience, lifetime synaptic plasticity, social information verification, and evolutionary parameter selection produce cumulative, increasingly generalizable artificial cognition?*

Notice that this formulation leaves **open** whether and under which conditions cumulative progress emerges—treating stagnation, regression, or negative interactions as equally valid empirical outcomes.

### 1.2 Terminological & Physical Precision
1. **No consciousness claims:** Self-vs.-external discrimination (including mirror tests) is strictly defined and measured as **reafference / efference-copy contingency prediction**, never as phenomenal consciousness.
2. **Metabolic Energy Budget (not thermodynamic "Free Energy"):** All survival and reproduction equations are specified as an exact **metabolic energy balance** including explicit conversion losses at birth and action dissipation.
3. **Zero Environmental Circularity:** No resource or ecological zone contains hard-coded multi-agent "door locks" requiring two agents by rule. Every resource is physically harvestable by a single organism; social signaling or complementary pairing provides an advantage *if and only if* combining noisy individualized observations statistically reduces false-positive toxin intake or search cost relative to solo foraging.

---

## 2. Explicit Three-Level Learning & Memory Separation

To avoid confounding lifetime adaptation, genetic evolution, and social transmission, *Sensorium* isolates three distinct learning timescales as independently toggleable architectural pathways:

| Level | Mechanism | Timescale | Memory Substrate | Inherited at Birth? |
| :--- | :--- | :--- | :--- | :--- |
| **Level 1: Individual Learning** | Self-supervised forward sensorimotor & outcome prediction error minimization | Within 1 lifetime ($t = 1 \dots T$) | Recurrent working state $h_i(t)$ + plastic fast-weight delta $\Delta\theta_i^{\text{fast}}$ | **No** (reset to zero at birth; only innate *capacity* to adapt is inherited) |
| **Level 2: Evolutionary Learning** | Mutation, modular/aligned recombination, and ecological selection | Across generations ($G_0 \to G_g$) | Innate neural parameters $\theta_i^{\text{innate}}$ (Path 2) or regression-gated rule library $\mathcal{R}_i$ (Path 1) | **Yes** (measured both at birth $t=0$ and maturity $t=T$) |
| **Level 3: Social Learning** | Peer signal emission, affirmation/veto comparison, and trust updating | Real-time peer interaction | Explicit 3-state social buffer (*Own Percept $o_i$*, *Peer Claim $s_j$*, *Context-Specific Trust $T_{i \to j, c}$*) | **No** (social trust is acquired per lifetime; signaling circuitry $\theta_{\text{soc}}$ is Level 2) |

### Tracking Cumulative Cognitive Lineage (*Capability Lineage*)
Every generation $G_g$ is evaluated at **two distinct checkpoints** on held-out standardized assays:
1. **Innate Zero-Shot Competence ($t = 0$, plasticity disabled):** Measures what genetic evolution alone encoded directly into $\theta^{\text{innate}}$.
2. **Post-Calibration Competence ($t = T_{\text{cal}}$, plasticity enabled):** Measures **meta-plasticity** (whether later generations calibrate faster or reach higher causal world-model accuracy from active experience than $G_0$).

---

## 3. Physical World, Imperfect Sensors & Stepwise Complexity

### 3.1 Baseline Minimal World & Metabolic Energy Budget
Organisms inhabit a continuous 2D arena $[-L, L]^2$ with damped inertial kinematics ($v_i(t+1) = \gamma v_i(t) + u_i(t)\Delta t$). Each organism maintains an internal **Metabolic Energy Budget** $E_i(t)$:
$$E_i(t+1) = E_i(t) + \Delta E_{\text{intake}}(i, t) - C_{\text{basal}} - C_{\text{motor}}\|u_i(t)\|^2 - C_{\text{signal}}\|s_i(t)\|^2 - C_{\text{plasticity}}\|\delta\theta_i^{\text{fast}}(t)\|^2 - \Delta E_{\text{pathogen}}(i, t)$$
- **Mortality:** $E_i(t) \le 0$ removes the organism.
- **Balanced Reproduction Energy Accounting:** Reproduction requires $E_i \ge E_{\text{repro}}$; parent(s) expend $\Delta E_{\text{parent}} = E_{\text{seed}} + C_{\text{birth}}$, where $E_{\text{seed}}$ initializes the offspring and $C_{\text{birth}} > 0$ represents irreversible metabolic conversion loss.

### 3.2 Individualized Imperfect Sensory Morphology
Each organism $i$ possesses congenital sensory parameters $\phi_i = (\alpha_i, D_i, b_i, \tau_i)$:
- **Spatial-vs.-Spectral Bandwidth Trade-Off ($\alpha_i \in [0, 1]$):** Controls maximum sensing range $R(\alpha_i)$ inversely against spectral receptor noise $\sigma_{\text{spec}}(\alpha_i)$.
- **Individual Congenital Distortion ($D_i \in \mathbb{R}^{S \times S},\; b_i \in \mathbb{R}^S$):** An organism-specific invertible spectral mixing/rotation matrix and bias followed by `tanh` receptor saturation, plus sensory delay $\tau_i \in \{0, 1, 2\}$ ticks. Two organisms at the exact same position receive systematically different raw receptor vectors.
- **Reflective Mirror Surfaces:** Planar mirror boundaries create geometric virtual reflections of organisms. Because a mirror reflection and an external peer share identical visual body features on any single frame, distinguishing **Self (reflection)** from **Other (peer)** requires active motor probing and forward efference-copy matching.

### 3.3 Ecological Amplifiers (Added Stepwise, Ablated Individually)
Rather than hard-coding all pressures into a single monolithic world, challenges are introduced incrementally across phases and ablated **one factor at a time**:
1. **Non-Stationary Spectral Drift:** Continuous drift of resource/toxin spectral prototypes.
2. **Episodic Regime Shocks (*Ablated independently*):** Abrupt environmental inversions penalizing rigid, zero-plasticity specialists.
3. **Frequency-Dependent Pathogens (*Ablated independently*):** Contagious strains adapting to dense monoclonal phenotypes (*Red-Queen selection*).

---

## 4. Neural Recombination & Social Operationalization

### 4.1 Recurrent World Model & Three Recombination Modes
Because static row-wise weight matching can disrupt temporal gate dynamics in recurrent (`GRU`) networks, Phase II explicitly compares **four isolated inheritance operators** on `M1` (Sensory Encoder), `M2` (Recurrent Forward World Model), `M3` (Social Vigilance), and `M4` (Motor Policy):
1. **Asexual Mutation Control:** Gaussian perturbation of innate weights without crossover.
2. **Whole-Module Recombination:** Offspring inherit intact functional modules (`M1..M4`) across parents without splitting internal recurrent matrices.
3. **Activation-Aligned Recombination (*Activation Git Re-Basin*, Ainsworth et al. 2023):** Parents process a short shared reference trajectory; hidden units are matched via linear assignment maximizing temporal activation correlation before weight interpolation and input/output permutation transport.
4. **Naive Unaligned Crossover (Negative Control):** Raw index-wise weight averaging without alignment.

### 4.2 Operationalized Social Epistemic Vigilance & Tripartite Attribution (Phase III)
Social processing avoids anthropomorphic or normative "morality" bonuses while capturing structured causal attribution under individualized perceptual distortion ($D_i \neq D_j$). Module `M3` separates own perception ($z_i^{\text{self}}$) from foreign claims ($s_{j \to i}$) and factorizes social appraisal into three purely physical, evolvable dimensions (tested via ablation against a flat 1D consequence-only trust baseline):
1. **Partner Reliability History ($A_{i \to j}$):** Identifiable sender $j$'s historical prediction accuracy across past encounters within organism $i$'s lifetime.
2. **Immediate Signal–Behavior–Model Consistency ($D_{i \to j}(t)$):** Plausibility of sender $j$'s current signal $s_{j \to i}(t)$ relative to $j$'s simultaneously observed kinematics and organism $i$'s own calibrated forward world model (`M2`), flagging behavioral hypocrisy before acting.
3. **Realized Metabolic Consequence ($C_i(t+\Delta t)$):** Verified post-interaction energy delta $\Delta E_i$, integrated with $(A_{i \to j}, D_{i \to j})$ under perceptual uncertainty so single honest errors ($D_j \neq D_i$) are distinguished from systematic parasitic deception.

---

## 5. Four-Phase Research Roadmap & Statistical Rigor

Instead of building and interpreting 11 mechanisms simultaneously, *Sensorium* proceeds in **four sequential, falsifiable phases**, where each phase must pass its own isolated validation before unlocking the next:

### Phase I — Perception, Forward World Model & Active Experience *(Completed — Pilot Verified)*
- **Scope:** Level-1 lifetime learning only (no genetic evolution, no social channel, no pathogens).
- **Causal Test:** Three matched twin conditions with identical initial weights $\theta_0$, identical congenital sensor distortion $(D_i, b_i, \alpha_i, \tau_i)$, and identical training step budgets:
  1. **`Active-ClosedLoop`:** Organism actively selects motor commands $u_t$ and learns from $(o_t, u_t, o_{t+1}, \Delta E_{t+1})$.
  2. **`Passive-Yoked-Gondola` (*Held & Hein 1963*):** Twin receives the exact same sensory stream $o_t$ along the active twin's trajectory without self-generated motor efference contingency.
  3. **`Passive-Alien-Sensor`:** Twin trains passively on $(o_t^J, u_t^J, o_{t+1}^J)$ recorded from a differently distorted individual $J \neq i$.
- **Primary Endpoints:** (1) Counterfactual intervention world-model prediction error, (2) Mirror Self-vs.-Peer discrimination accuracy, and (3) Post-calibration net metabolic energy harvested in unseen arenas.

### Phase II — Lifetime Plasticity vs. Evolutionary Weight Recombination *(Completed — Pilot Verified)*
- **Scope:** Adds Level-2 genetic inheritance in the minimal non-stationary world.
- **Causal Tests:** Isolates Level-1 vs. Level-2 contributions ($t=0$ birth vs. $t=T$ maturity) and compares *Asexual Mutation*, *Whole-Module Crossover*, *Activation-Aligned Crossover*, and *Naive Unaligned Crossover*.
- **Sample Size via Pilot Power Analysis:** Variance across 10 disjoint pilot seeds (`10,001–10,010`) determines confirmatory world seed count $k$ (default $k = 20\text{–}30$ disjoint confirmatory seeds `90,001+` for $\ge 80\%$ two-sided power at $\alpha = 0.05$).

### Phase III — Social Epistemic Vigilance & Spontaneous Cooperation *(Completed — Pilot Verified)*
- **Scope:** Adds Level-3 social signaling in worlds where all resources remain solo-harvestable, testing whether complementary imperfect morphologies spontaneously develop calibrated trust and bluff resistance.

### Phase IV — Open-Ended Amplifiers & 2×2 Neuro-Symbolic Interaction *(Completed — Pilot Verified)*
- **Scope:** Evaluates single-factor ablations of Red-Queen pathogens and regime shocks separately, and tests Path 1 (regression-gated symbolic rules) vs. Path 2 (neural weights) in a formal **2×2 factorial design** ($\text{Neural} \in \{0,1\} \times \text{Symbolic} \in \{0,1\}$), requiring a statistically significant positive interaction term ($\beta_{12} > 0$) to claim genuine hybrid synergy.
