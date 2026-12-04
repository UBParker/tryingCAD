# Sources for parameter ranges

Each range used by `sample_params` in `src/prochw/bumps.py`, with the source it comes from. Sources that are not peer-reviewed are tagged.

| Parameter | Range | Source |
|---|---|---|
| Pitch | 15 to 20 µm | Vinci, "Deterministic solver: accurate thermal and warpage analysis at manufacturing resolution for advanced 2.5D HBM packages", which says "micro-bump arrays (~15–20 µm pitch)". [vendor page] https://www.getvinci.ai/research/deterministic-solver-accurate-thermal-and-warpage-analysis-at-manufacturing-resolution-for-advanced-2-5d-hbm-packages/ |
| Diameter / pitch | 0.50 to 0.60 | Lower end: De Vos et al. 2011, "High density 20μm pitch CuSn microbump process for high-end 3D applications", IEEE 61st ECTC, pp. 27 to 31. The abstract reports "10μm diameter bumps" at "20μm pitch". https://doi.org/10.1109/ECTC.2011.5898486 (record: https://imec-publications.be/handle/20.500.12860/18808). Upper end: LaPedus 2019, "The Race To Next-Gen 2.5D/3D Packages", Semiconductor Engineering: "A 20µm pitch involves a 11 to 12µm pillar size with 8 to 9µm spacing." [trade press] https://semiengineering.com/the-race-to-next-gen |
| Height / pitch | 1.0 to 1.1 | LaPedus 2021, "Scaling Bump Pitches In Advanced Packaging", Semiconductor Engineering, quoting Onto Innovation: "18μm pitch with 9μm diameter and 20μm tall" and "10μm pitch with 5μm diameter and 10μm tall". [trade press] https://semiengineering.com/scaling-bump-pitches-in-advanced-packaging. Caveat: these are as-plated pillar heights, not the bonded joint gap, which is what the patch thickness should represent. A better source for bonded gap at this pitch was not found. |
| Rows, columns | 4 to 8 each | Illustrative, no source. Chosen to keep patches small enough for fast CAD and later solves. |
