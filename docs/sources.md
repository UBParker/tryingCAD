# Sources for parameter ranges

Each range used by `sample_params` in `src/prochw/bumps.py`, with the source it comes from. Sources that are not peer-reviewed are tagged.

| Parameter | Range | Source |
|---|---|---|
| Pitch | 15 to 20 µm | Vinci research page on thermal and warpage analysis of 2.5D HBM packages, which says "micro-bump arrays (~15–20 µm pitch)". [vendor page] https://www.getvinci.ai/research/deterministic-solver-accurate-thermal-and-warpage-analysis-at-manufacturing-resolution-for-advanced-2-5d-hbm-packages/ |
| Diameter / pitch | 0.50 to 0.60 | Lower end: De Vos et al. 2011, "High density 20μm pitch CuSn microbump process for high-end 3D applications", IEEE 61st ECTC, pp. 27 to 31. The abstract reports "10μm diameter bumps" at "20μm pitch". https://doi.org/10.1109/ECTC.2011.5898486 (record: https://imec-publications.be/handle/20.500.12860/18808). Upper end: LaPedus 2019, "The Race To Next-Gen 2.5D/3D Packages", Semiconductor Engineering: "A 20µm pitch involves a 11 to 12µm pillar size with 8 to 9µm spacing." [trade press] https://semiengineering.com/the-race-to-next-gen |
| Height / pitch | 1.0 to 1.1 | LaPedus 2021, "Scaling Bump Pitches In Advanced Packaging", Semiconductor Engineering, quoting Onto Innovation: "18μm pitch with 9μm diameter and 20μm tall" and "10μm pitch with 5μm diameter and 10μm tall". [trade press] https://semiengineering.com/scaling-bump-pitches-in-advanced-packaging. Caveat: these are as-plated pillar heights, not the bonded joint gap, which is what the patch thickness should represent. A better source for bonded gap at this pitch was not found. |
| Rows, columns | 4 to 8 each | Illustrative, no source. Chosen to keep patches small enough for fast CAD and later solves. |

# Sources for formulas

| Formula | Where it is used | Source |
|---|---|---|
| Series and parallel (Wiener) bounds: the volume-weighted harmonic and arithmetic means of the phase conductivities | `series_bound` and `parallel_bound` in `src/prochw/solver.py` | T. R. Ferguson and M. Z. Bazant 2012, "Nonequilibrium Thermodynamics of Porous Electrodes", Journal of The Electrochemical Society 159, A1967 to A1985. https://doi.org/10.1149/2.048212jes (journal reference confirmed on Crossref). The equations were read in the arXiv version, https://arxiv.org/abs/1204.2934 (v3, section IV.A), which gives the upper Wiener bound σmax = ⟨σ⟩ = Σ Φi σi, eq. (19), the lower Wiener bound σmin = ⟨σ⁻¹⟩⁻¹ = 1 / Σ (Φi / σi), eq. (20), and ⟨σ⁻¹⟩⁻¹ ≤ σ ≤ ⟨σ⟩, eq. (21). Peer-reviewed journal paper; equations read in the arXiv preprint. |
| Hashin-Shtrikman bounds on the effective conductivity of a two-phase isotropic medium in d dimensions | `hashin_shtrikman_2d` in `src/prochw/solver.py`, with d = 2 | S. Torquato and D. Chen 2018, "Multifunctional hyperuniform cellular networks: optimality, anisotropy and disorder", Multifunctional Materials 1, 015001, eqs. (38) to (40). https://doi.org/10.1088/2399-7532/aaca91. The equations were read in the arXiv version, https://arxiv.org/abs/1808.02553 (PDF page 7, section 3.3), which states, for σ2 ≥ σ1, σL = ⟨σ⟩ − φ1 φ2 (σ2 − σ1)² / (d σ1 + (σ2 − σ1) φ1) and σU = ⟨σ⟩ − φ1 φ2 (σ2 − σ1)² / (d σ2 + (σ1 − σ2) φ2). The same section gives the anisotropic two-point bounds, eqs. (25) to (27), which reduce to these when the tensor A in a2 = (A − φ1 φ2 I)/d vanishes. A is traceless, so square symmetry, which makes any symmetric second-rank tensor in the plane a multiple of I, forces A = 0; this is why the bounds apply to a square array. Peer-reviewed journal paper; equations read in the arXiv preprint. The original derivation is Z. Hashin and S. Shtrikman 1962, J. Appl. Phys. 33, 3125, which was not opened here. |

Setting d = 2 and simplifying (k1 = k_low, k2 = k_high, f2 the high-conductivity fraction, f1 = 1 − f2):

    lower = k1 (k1 + k2 + f2 (k2 − k1)) / (k1 + k2 − f2 (k2 − k1))
    upper = k2 (k1 + k2 − f1 (k2 − k1)) / (k1 + k2 + f1 (k2 − k1))

Checked symbolically: both equal k1 at f2 = 0 and k2 at f2 = 1; upper − lower = f1 f2 (k2 − k1)³ / ((k1 + k2 − f2 (k2 − k1)) (k1 + k2 + f1 (k2 − k1))) ≥ 0; lower − series = f1 f2 k1 (k2 − k1)² / ((k2 − f2 (k2 − k1)) (k1 + k2 − f2 (k2 − k1))) ≥ 0; parallel − upper = f1 f2 (k2 − k1)² / (k1 + k2 + f1 (k2 − k1)) ≥ 0. The slope of the lower bound at f2 = 0 is 2 k1 (k2 − k1) / (k1 + k2), the dilute limit for circular inclusions.
