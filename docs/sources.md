# Sources for parameter ranges

Each range used by `sample_params` in `src/prochw/bumps.py`, with the source it comes from. Sources that are not peer-reviewed are tagged.

| Parameter | Range | Source |
|---|---|---|
| Pitch | 15 to 20 µm | Vinci research page on thermal and warpage analysis of 2.5D HBM packages, which says "micro-bump arrays (~15–20 µm pitch)". [vendor page] https://www.getvinci.ai/research/deterministic-solver-accurate-thermal-and-warpage-analysis-at-manufacturing-resolution-for-advanced-2-5d-hbm-packages/ |
| Diameter / pitch | 0.50 to 0.60 | Lower end: De Vos et al. 2011, "High density 20μm pitch CuSn microbump process for high-end 3D applications", IEEE 61st ECTC, pp. 27 to 31. The abstract reports "10μm diameter bumps" at "20μm pitch". https://doi.org/10.1109/ECTC.2011.5898486 (record: https://imec-publications.be/handle/20.500.12860/18808). Upper end: LaPedus 2019, "The Race To Next-Gen 2.5D/3D Packages", Semiconductor Engineering: "A 20µm pitch involves a 11 to 12µm pillar size with 8 to 9µm spacing." [trade press] https://semiengineering.com/the-race-to-next-gen |
| Height / pitch | 1.0 to 1.1 | LaPedus 2021, "Scaling Bump Pitches In Advanced Packaging", Semiconductor Engineering, quoting Onto Innovation: "18μm pitch with 9μm diameter and 20μm tall" and "10μm pitch with 5μm diameter and 10μm tall". [trade press] https://semiengineering.com/scaling-bump-pitches-in-advanced-packaging. Caveat: these are as-plated pillar heights, not the bonded joint gap, which is what the patch thickness should represent. A better source for bonded gap at this pitch was not found. |
| Rows, columns | 4 to 8 each | Illustrative, no source. Chosen to keep patches small enough for fast CAD and later solves. |

# Ranges used by `sample_capped_params`

`sample_capped_params(seed)` in `src/prochw/bumps.py` takes pitch, diameter, height and grid from `sample_params(seed)` unchanged and adds a solder cap and two copper pads.

| Parameter | Range | Source |
|---|---|---|
| Solder cap height / layer height | 0.1 to 0.4 | Upper end: H.-Y. Hsiao, A. D. Trigg and T. C. Chai 2015, "Failure Mechanism for Fine Pitch Microbump in Cu/Sn/Cu System During Current Stressing", IEEE Transactions on Components, Packaging and Manufacturing Technology 5(3), 314 to 319, https://doi.org/10.1109/TCPMT.2015.2398416 (journal reference confirmed on Crossref). Read in the author manuscript on the A*STAR open access repository, https://oar.a-star.edu.sg/storage/v/vdqy837gm2/failure-mechanism-for-fine-pitch-micro-bump-in-cusncu-system-during-current-stressing.pdf: "There are 664 bumps on a pitch of 40 µm", "Cu pillar (diameter 20 µm)", "The thickness of Cu pillar decreased from 20µm to 7µm" (after current stressing, so 20 µm as built) and "Before assembly the tin layer on top of the Cu pillar was about 12 µm thick", a cap of 12 / 32 = 0.375 of the as-plated stack. Caveats: the cap is pure Sn, not SnAg; the pitch is 40 µm, twice the sampled pitch; and as-plated thickness, like the height caveat above, is not the bonded thickness. Lower end, 0.1: illustrative, no source; bonding squeezes the cap and converts part of it to intermetallic. Peer-reviewed journal paper, read as the author manuscript. |
| Pad diameter / pillar diameter | 1.0 to 1.3, at most 0.95 of the pitch | Illustrative, no source. |
| Pad thickness | 1 to 2 µm | Illustrative, no source. |

# Sources for material values

See [materials.md](materials.md). The solder value, 57.26 W/(m K) for Castin (Sn-2.5Ag-0.8Cu-0.5Sb), is from NIST and Colorado School of Mines, "Database for Solder Properties with Emphasis on New Lead-free Solders", Release 4.0, 2002, Table 2.2.2, https://www.msed.nist.gov/solder/NIST_LeadfreeSolder_v4.pdf [government compilation]. A contradicting 33 W/(m K) for 96.5Sn/3.5Ag is in the Indium Corporation Solder Ribbon and Foil data sheet, https://conro.com/downloads/Manuals/Solder-Ribbon-and-Foil.pdf [vendor data sheet]; materials.md explains why it is not used.

# Sources for formulas

| Formula | Where it is used | Source |
|---|---|---|
| Series and parallel (Wiener) bounds: the volume-weighted harmonic and arithmetic means of the phase conductivities | `series_bound` and `parallel_bound` in `src/prochw/solver.py` | T. R. Ferguson and M. Z. Bazant 2012, "Nonequilibrium Thermodynamics of Porous Electrodes", Journal of The Electrochemical Society 159, A1967 to A1985. https://doi.org/10.1149/2.048212jes (journal reference confirmed on Crossref). The equations were read in the arXiv version, https://arxiv.org/abs/1204.2934 (v3, section IV.A), which gives the upper Wiener bound σmax = ⟨σ⟩ = Σ Φi σi, eq. (19), the lower Wiener bound σmin = ⟨σ⁻¹⟩⁻¹ = 1 / Σ (Φi / σi), eq. (20), and ⟨σ⁻¹⟩⁻¹ ≤ σ ≤ ⟨σ⟩, eq. (21). Peer-reviewed journal paper; equations read in the arXiv preprint. |
| Hashin-Shtrikman bounds on the effective conductivity of a two-phase isotropic medium in d dimensions | `hashin_shtrikman_2d` in `src/prochw/solver.py`, with d = 2 | S. Torquato and D. Chen 2018, "Multifunctional hyperuniform cellular networks: optimality, anisotropy and disorder", Multifunctional Materials 1, 015001, eqs. (38) to (40). https://doi.org/10.1088/2399-7532/aaca91. The equations were read in the arXiv version, https://arxiv.org/abs/1808.02553 (PDF page 7, section 3.3), which states, for σ2 ≥ σ1, σL = ⟨σ⟩ − φ1 φ2 (σ2 − σ1)² / (d σ1 + (σ2 − σ1) φ1) and σU = ⟨σ⟩ − φ1 φ2 (σ2 − σ1)² / (d σ2 + (σ1 − σ2) φ2). The same section gives the anisotropic two-point bounds, eqs. (25) to (27), which reduce to these when the tensor A in a2 = (A − φ1 φ2 I)/d vanishes. A is traceless, so square symmetry, which makes any symmetric second-rank tensor in the plane a multiple of I, forces A = 0; this is why the bounds apply to a square array. Peer-reviewed journal paper; equations read in the arXiv preprint. The original derivation is Z. Hashin and S. Shtrikman 1962, J. Appl. Phys. 33, 3125, which was not opened here. |
| Series for the in-plane effective conductivity of a square lattice of circular cylinders, to f¹² | `square_array_series` in `src/prochw/solver.py` | Y. A. Godin 2012, "The effective conductivity of a periodic lattice of circular inclusions", Journal of Mathematical Physics 53, 063703. https://doi.org/10.1063/1.4726213 (journal reference confirmed on Crossref). The equations were read in the arXiv version, https://arxiv.org/abs/1201.1419 (v2), section V.A, eq. (76) on PDF page 14: σ* = σex (1 + 2αf + 2α²f² + 2α³f³ + 2α⁴f⁴ + 2(α⁵ + 3α³S2²/π⁴) f⁵ + ... + O(f¹³)), printed through f¹² and implemented through f¹², with α = (σin − σex)/(σin + σex) (below eq. (21) and eq. (71)), f = πa²/ℓ² (page 13) and S2 = Σ′ 1/(m + in)⁴ = 3.15121 and S4 = Σ′ 1/(m + in)⁸ = 4.25577 (below eq. (76)); direct sums over |m|, |n| ≤ 1500 give 3.1512119 and 4.2557730. Godin cites L. Rayleigh 1892, Phil. Mag. 34, 481, as the first treatment of the square array; that paper was not opened here. Peer-reviewed journal paper; equations read in the arXiv preprint. |

Setting d = 2 and simplifying (k1 = k_low, k2 = k_high, f2 the high-conductivity fraction, f1 = 1 − f2):

    lower = k1 (k1 + k2 + f2 (k2 − k1)) / (k1 + k2 − f2 (k2 − k1))
    upper = k2 (k1 + k2 − f1 (k2 − k1)) / (k1 + k2 + f1 (k2 − k1))

Checked symbolically: both equal k1 at f2 = 0 and k2 at f2 = 1; upper − lower = f1 f2 (k2 − k1)³ / ((k1 + k2 − f2 (k2 − k1)) (k1 + k2 + f1 (k2 − k1))) ≥ 0; lower − series = f1 f2 k1 (k2 − k1)² / ((k2 − f2 (k2 − k1)) (k1 + k2 − f2 (k2 − k1))) ≥ 0; parallel − upper = f1 f2 (k2 − k1)² / (k1 + k2 + f1 (k2 − k1)) ≥ 0. The slope of the lower bound at f2 = 0 is 2 k1 (k2 − k1) / (k1 + k2), the dilute limit for circular inclusions.

# Estimates for heat through a segmented layer

| Estimate | Where it is used | Source |
|---|---|---|
| Insulated columns (lower bound on kz) and isothermal planes (upper bound on kz) | `insulated_columns_estimate` and `isothermal_planes_estimate` in `src/prochw/solver.py`, `tests/test_capped_bumps.py`, `scripts/cap_effect.py` | Derived here, no source opened. Insulated columns: every line of voxels along the drive axis in series, the lines in parallel. Isothermal planes: every voxel layer normal to the drive axis replaced by its arithmetic mean, the layers in series. Thomson's principle (the true flow dissipates least among divergence-free flows of the same total current) with the column-wise flow as trial gives the lower bound; Dirichlet's principle (the true temperature dissipates least among fields with the same end temperatures) with a temperature depending on the drive coordinate only gives the upper bound. Both hold for the voxel network as well as the continuum: a column's series value is exactly the chain of harmonic-mean face conductances the solver uses, and the layer-to-layer conductance of a z-only trial field on the network, the sum over columns of 2 ka kb / (ka + kb), is at most the series combination of the two layer sums. For full-height pillars both reduce to the parallel bound. |

# Sources for the stack experiment

| Quantity | Where it is used | Source |
|---|---|---|
| Silicon thermal conductivity, 144 W/(m K) at 300 K | `K_SILICON` in `src/prochw/stack.py`, `scripts/stack_vs_homogenized.py` | R. K. Kremer, K. Graf, M. Cardona, G. G. Devyatykh, A. V. Gusev, A. M. Gibin, A. V. Inyushkin, A. N. Taldenkov and H.-J. Pohl 2004, "Thermal conductivity of isotopically enriched 28Si: revisited", Solid State Communications 131, 499 to 503. https://doi.org/10.1016/j.ssc.2004.06.022 (journal reference confirmed on Crossref). Read in the arXiv version, https://arxiv.org/abs/cond-mat/0407060, page 4: for natural Si between 220 and 320 K, κ⁻¹ [m K W⁻¹] = 1.60(2)×10⁻⁵ T + 2.37(6)×10⁻⁸ T², which is 144.2 W/(m K) at 300 K. Peer-reviewed journal paper; read in the preprint. Temperature dependent; see docs/materials.md. |
| Isothermal-interface (homogenized) resistance is a lower bound on the resolved stack resistance | `stack_resistance` in `src/prochw/stack.py` | Thomson's (Dirichlet's) principle: the steady temperature field minimises the dissipation at fixed boundary temperatures. Constraining the interface planes to be isothermal restricts the admissible fields and so can only raise the conductance; the argument is written out in the `stack_resistance` docstring for the finite-volume network. Standard result, derived in the code rather than taken from a cited text. |
