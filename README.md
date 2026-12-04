# tryingCAD

Package-level thermal solvers cannot mesh every micro-bump, so a bump layer is usually replaced by a homogenized slab with an anisotropic conductivity. This repository generates such layers procedurally as [build123d](https://build123d.readthedocs.io/en/latest/) solids (copper pillars in underfill, with optional solder caps and copper pads), computes the slab's conductivity tensor with a voxel finite-volume solver checked against bounds and an exact reference, and measures how wrong the slab is by solving the same layer resolved between two silicon slabs. For pillar diameters of 0.50 to 0.60 of the pitch, the range taken from [De Vos et al. 2011](https://doi.org/10.1109/ECTC.2011.5898486) (lower end) and [LaPedus 2019](https://semiengineering.com/the-race-to-next-gen) [trade press] (upper end), the resolved stack has 1.18 to 1.23 times the through-thickness resistance that the homogenized slab predicts, because heat constricts in the silicon into each pillar and spreads out again.

![Temperature and heat flux in silicon, bump layer and silicon, with temperature profiles against the homogenized profile](docs/img/stack_field.png)

One pitch cell of silicon (20 µm), bump layer (d = 11 µm, H = 20 µm) and silicon, from `scripts/stack_vs_homogenized.py`. Left: flux lines bunch into the pillars and the isotherms bend near each interface. Right: the resolved temperature on and between the pillar axes departs from the piecewise-linear profile of the homogenized stack.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12. Times are from one run on a laptop with a light load.

```sh
uv sync
uv run pytest -q                                  # 273 tests, about 10 s (45 s on a cold first run)
uv run python scripts/stack_vs_homogenized.py     # resolved stack against homogenized layer, about 20 s
uv run python scripts/sweep.py                    # kz and kx against copper fraction, about 40 s
uv run python scripts/cap_effect.py               # solder cap effect, a few seconds
uv run python scripts/compare_shapes.py           # circular against octagonal pillars, a few seconds
uv run python scripts/convergence.py              # grid convergence up to 320 voxels per pitch, about 2 min
uv run python scripts/render_gallery.py           # gallery and close-up images
uv run python scripts/make_dataset.py --n 200 --out out/plain --plain   # or --capped; --step adds STEP files
uv run python scripts/check_dataset.py out/plain                         # checks and figures for a dataset
uv run --group notebook jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.record_timing=False notebooks/octagon_columns.ipynb
```

The result scripts print their tables and rewrite their figures in `docs/img/`. Dataset output goes under `out/`, which git ignores.

## Layout

| Path | What it holds |
|---|---|
| `src/prochw/bumps.py` | `BumpLayerParams`, the seeded samplers, bump segments (pad, pillar, cap, pad) and the build123d solids |
| `src/prochw/solver.py` | voxelizer, finite-volume steady conduction solver, Wiener and Hashin-Shtrikman bounds, square-array series, kz estimates for segmented bumps |
| `src/prochw/stack.py` | silicon / bump layer / silicon stack, resolved and homogenized resistance |
| `src/prochw/dataset.py`, `dataset_checks.py` | dataset records, grid-aligned capped sampler, CSV and manifest, checks |
| `src/prochw/render.py` | drawing of patches, columns and outlines |
| `scripts/`, `tests/`, `docs/` | one script per result, the tests, and the sources, materials, reports and figures |

## Limits

- Steady conduction only: no transients, convection, radiation, warpage or mechanical behaviour.
- No interface or contact resistance anywhere (bump to underfill, pad, solder joint), and no intermetallic or nickel barrier layers.
- No temperature dependence: every conductivity is a constant. Silicon is 144 W/(m K) at 300 K ([Kremer et al. 2004](https://doi.org/10.1016/j.ssc.2004.06.022)), and the same fit gives 114 W/(m K) at 85 °C, outside its stated range ([materials.md](docs/materials.md)); the excess resistance of the stack scales as 1 / k_Si.
- Cubic voxels, so curved and diagonal walls are stair-stepped and the voxel copper fraction differs from the CAD; over the plain dataset at 40 voxels per pitch it is off by −4.3 to +3.1 %.
- The solver does not read the CAD or STEP solids. It rebuilds the geometry from the parameters by formula (a voxel is copper when its centre lies inside the circle or polygon). The tests tie the two only by volume fractions, point-in-solid queries and bounding boxes, so a defect in the CAD would not reach the solver.
- Rows, columns, pitch and overall scale do not change any output for circles or even-sided polygons: conduction has no intrinsic length, and the patch is identical mirror-symmetric cells in series and in parallel, so one cell gives the answer. (In the capped dataset pitch acts only because pad thickness is drawn in µm.)
- The plain dataset has one effective degree of freedom, diameter / pitch, and at 40 voxels per pitch it holds only 14 distinct geometries, so kx and kz take 14 distinct values.
- The solder value, 57.26 W/(m K) for a Sn-Ag-Cu-Sb alloy from the [NIST solder database](https://www.msed.nist.gov/solder/NIST_LeadfreeSolder_v4.pdf) [government compilation], is contradicted by 33 W/(m K) for 96.5Sn/3.5Ag in an [Indium Corporation data sheet](https://conro.com/downloads/Manuals/Solder-Ribbon-and-Foil.pdf) [vendor data sheet]. [materials.md](docs/materials.md) explains why the NIST value is used.
- Results with pads and caps at their as-drawn thicknesses are not grid-converged: each thin segment gains or loses a voxel layer between resolutions and kz jumps by up to 12.7 %. The dataset therefore moves those thicknesses onto a pitch / 40 grid.
- The stack comparison heats uniformly through isothermal faces on a periodic array: no hotspots, no lateral spreading in the die, no array edge.
- The underfill value, 0.5 W/(m K), is a representative number from vendor sources ([materials.md](docs/materials.md)), not a measured micro-bump underfill.
- Polygons with an odd number of sides give patch-dependent results, which are not a property of the layer.
- Laptop scale, and not compared with any commercial tool or measurement.

## Results

Detail, full tables and the test inventory are in [docs/results.md](docs/results.md). Copper is 401 W/(m K) ([Engineering ToolBox](https://www.engineeringtoolbox.com/thermal-conductivity-metals-d_858.html) [reference website]) and underfill 0.5 W/(m K) ([YINCAE white paper](https://www.smtnet.com/library/files/upload/WP112213.pdf) [vendor white paper], [Henkel data sheet](https://datasheets.tdx.henkel.com/LOCTITE-ECCOBOND-FP4531-en_GL.pdf) [vendor data sheet]) throughout.

### kz and kx against copper fraction

![Effective conductivity against copper volume fraction, with bounds](docs/img/sweep.png)

`scripts/sweep.py`, pitch and height 20 µm, d/p 0.2 to 0.9, 40 voxels per pitch. kz equals the parallel (arithmetic) bound exactly for full-height pillars, while kx stays near the two-dimensional Hashin-Shtrikman lower bound ([Torquato and Chen 2018](https://doi.org/10.1088/2399-7532/aaca91)), within 0.8 % of it up to 34 % copper, so from 19.8 % copper upward kz is 99 to 136 times kx. At 40 voxels per pitch kx lies 0.02 to 0.81 % above the square-array series of [Godin 2012](https://doi.org/10.1063/1.4726213) up to 44.8 % copper. [Detail](docs/results.md#1-kz-and-kx-against-copper-fraction).

### Resolved stack against homogenized layer

`scripts/stack_vs_homogenized.py`: silicon 20 µm / bump layer 20 µm / silicon 20 µm, pitch 20 µm, 40 voxels per pitch. `k_implied` is the layer conductivity that makes the series model reproduce the resolved resistance.

| d/p | kz of the layer, W/(m K) | k_implied, W/(m K) | R_resolved / R_homogenized |
|---|---|---|---|
| 0.30 | 28.5 | 19.8 | 1.32 |
| 0.50 | 79.6 | 53.5 | 1.23 |
| 0.55 | 96.6 | 65.6 | 1.20 |
| 0.60 | 112.6 | 77.6 | 1.18 |
| 0.80 | 203.8 | 158.5 | 1.07 |

The ratio is never below 1, by Thomson's principle. The excess resistance saturates once the silicon is half a pitch thick and hardly depends on layer height, so k_implied and the excess carry over to a real die while the ratio depends on the slab thicknesses chosen. From 40 to 80 voxels per pitch the ratio at d/p 0.55 moves by 0.004. [Detail](docs/results.md#2-resolved-stack-against-the-homogenized-layer).

### Solder caps

`scripts/cap_effect.py`: pitch 20 µm, diameter 11 µm, height 20 µm, one cell at 40 voxels per pitch.

| Solder cap / height | 0 | 0.10 | 0.25 | 0.50 |
|---|---|---|---|---|
| kz, W/(m K) | 96.62 | 60.68 | 39.08 | 24.56 |
| kx, W/(m K) | 0.8183 | 0.8181 | 0.8173 | 0.8157 |

A cap in series cuts kz sharply, and the solver stays between the insulated-columns and isothermal-planes estimates, which differ by at most 1.05 % here. kx hardly moves, because in-plane heat crosses the underfill between pillars. [Detail](docs/results.md#3-solder-caps-and-pads).

### Dataset and its checks

`scripts/make_dataset.py` writes one record per seed (inputs, voxel fractions, kx, ky, kz, the analytic bounds for that sample, diagnostics, timings); `scripts/check_dataset.py` checks coverage, bounds, outliers, duplicates and which inputs are live. Committed run: 2000 plain and 600 capped samples, no failures, no bound violations, no outliers, no duplicates. Largest change when one input moves to either end of its range:

| Input | Plain kz | Capped kz |
|---|---|---|
| diameter / pitch | 35 % | 34 % |
| cap / height | not sampled | 103 % |
| height / pitch | dead (2e-14) | 3.2 % |
| pitch | dead (4e-14) | 0.51 % |
| rows, cols, overall scale | dead (≤ 6e-13) | dead (≤ 2e-12) |

[Report](docs/dataset_report.md), [example dataset](docs/example_dataset/).

### Grid convergence

![Net error of the refined circle and field error of the fixed staircase](docs/img/convergence.png)

`scripts/convergence.py`, against an exact Rayleigh-system reference ([Andrianov and Mityushev 2017](https://arxiv.org/abs/1708.02137) [preprint, not peer-reviewed]). The net in-plane error is the sum of two errors of opposite sign: the solver's field error is downward (extrapolated −0.32 % at d/p 0.2 to −1.15 % at 0.7 on the 40-per-pitch staircase) and the stair-stepped outline adds more than that back. So the net error falls from above but not at a clean first order (observed orders 0.46 to 1.27 per doubling over d/p 0.25 to 0.75), and at 640 voxels per pitch the solver is within 0.13 % of the exact value at every diameter. Above about 50 % copper the f^12 series itself is too low (2.9 % at f = 0.636). [Tables](docs/convergence.txt), [detail](docs/results.md#5-grid-convergence).

## Octagonal pillars

`BumpLayerParams(..., sides=8)` gives octagonal pillars; any `sides` of 3 or more builds, but only some give a property of the layer. Side counts divisible by 4 give kx = ky and results independent of the patch, other even counts are patch-independent but anisotropic (a hexagon gives kx / ky = 0.984 at d/p 0.8 and 40 voxels per pitch), and odd counts depend on the patch. At 320 voxels per pitch an octagon conducts 0.1 % (at 5 % copper) to 1.3 % (at 50 %) better in the plane than the exact series value for circles at the same copper fraction, and kz depends on copper fraction alone. [`notebooks/octagon_columns.ipynb`](notebooks/octagon_columns.ipynb) shows the octagon layer in seven figures, including temperature fields from the solver; the circle-against-octagon tables are in [docs/results.md](docs/results.md#6-other-pillar-shapes).

## Sources

Every sampled range, material value and formula, with quotes and caveats, is in [docs/sources.md](docs/sources.md) and [docs/materials.md](docs/materials.md); a combined table is in [docs/results.md](docs/results.md#9-sources-at-a-glance).

## License

MIT, see [LICENSE](LICENSE).
