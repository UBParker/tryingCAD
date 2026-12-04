# proceduralHardwareCAD

This project generates micro-bump interconnect layers as parametric CAD solids in [build123d](https://build123d.readthedocs.io/en/latest/), each a square grid of copper cylinders running through a block of underfill, drawn reproducibly from a seed. It then voxelizes each layer and computes its effective thermal conductivity in three directions (kx, ky, kz) with a finite-volume steady conduction solver.

![Close-up of the patch from seed 0](docs/img/closeup.png)

![Twelve generated patches, seeds 0 to 11](docs/img/gallery.png)

Both images are produced from fixed seeds by `scripts/render_gallery.py`.

## What it shows

![Effective conductivity against copper volume fraction](docs/img/sweep.png)

The sweep (`scripts/sweep.py`) holds pitch and height at 20 µm, varies bump diameter from 0.2 to 0.9 of the pitch, and solves at 40 voxels per pitch; the x axis is the copper fraction actually present in the voxel grid. Heat through the layer follows the copper: kz equals the parallel bound exactly for these full-height pillars, rising from 13.5 W/(m K) at 3.3 % copper to 255.8 W/(m K) at 63.8 % copper. Heat along the layer stays near the series bound, at 0.53 to 2.59 W/(m K) against a series bound of 0.52 to 1.38 W/(m K), so kz is about 25 times kx at 3.3 % copper and 100 to 135 times kx from 20 % copper upward (79.6 against 0.75 W/(m K) at 19.8 %), which means one averaged number cannot describe the layer.

Full table printed by the script (conductivities in W/(m K); `f_exact` is the closed-form fraction π d² / (4 p²), `f_voxel` the fraction in the grid):

```
  d/p  f_exact  f_voxel       k_z     k_xy   series  parallel
 0.20   0.0314   0.0325    13.516    0.534    0.517    13.516
 0.25   0.0491   0.0500    20.525    0.553    0.526    20.525
 0.30   0.0707   0.0700    28.535    0.576    0.538    28.535
 0.35   0.0962   0.0975    39.549    0.609    0.554    39.549
 0.40   0.1257   0.1300    52.565    0.650    0.575    52.565
 0.45   0.1590   0.1600    64.580    0.692    0.595    64.580
 0.50   0.1963   0.1975    79.599    0.748    0.623    79.599
 0.55   0.2376   0.2400    96.620    0.818    0.658    96.620
 0.60   0.2827   0.2800   112.640    0.893    0.694   112.640
 0.65   0.3318   0.3375   135.669    1.015    0.754   135.669
 0.70   0.3848   0.3850   154.693    1.139    0.812   154.692
 0.75   0.4418   0.4475   179.724    1.335    0.904   179.724
 0.80   0.5027   0.5075   203.754    1.583    1.014   203.754
 0.85   0.5675   0.5700   228.785    1.953    1.161   228.785
 0.90   0.6362   0.6375   255.819    2.589    1.376   255.819
```

## How it is checked

- Generator (`tests/test_bumps.py`): bump count is rows times columns, CAD volumes match the closed-form fraction, the same seed gives the same part, and invalid parameters raise.
- Solver against exact answers (`tests/test_solver.py`): a uniform block returns its own conductivity, stacked slabs return the series and parallel bounds, and full-height pillars give kz equal to the parallel bound.
- Solver behaviour (`tests/test_solver.py`): a bump layer lies between the bounds with kx equal to ky, and in-plane conductivity and voxel fraction converge under refinement.
- CAD joined to solver (`tests/test_layer_tensor.py`): for a sampled layer, `effective_tensor_for` gives kz equal to the parallel bound and kx equal to ky between the bounds, and the voxel bump fraction at 256 voxels per pitch is within 1 % of the fraction from the build123d solids.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

```sh
uv sync
uv run pytest -q                            # tests, a few seconds
uv run python scripts/render_gallery.py     # writes docs/img/gallery.png and docs/img/closeup.png
uv run python scripts/sweep.py              # prints the table above, writes docs/img/sweep.png, about 40 s
```

## Sources

Every sampled range and material value, from [docs/sources.md](docs/sources.md) and [docs/materials.md](docs/materials.md).

| Quantity | Value | Source | Source type |
|---|---|---|---|
| Pitch | 15 to 20 µm | Vinci research page on thermal and warpage analysis of 2.5D HBM packages, which says "micro-bump arrays (~15–20 µm pitch)". [link](https://www.getvinci.ai/research/deterministic-solver-accurate-thermal-and-warpage-analysis-at-manufacturing-resolution-for-advanced-2-5d-hbm-packages/) | vendor page |
| Diameter / pitch, lower end | 0.50 | De Vos et al. 2011, "High density 20μm pitch CuSn microbump process for high-end 3D applications", IEEE 61st ECTC, pp. 27 to 31. The abstract reports "10μm diameter bumps" at "20μm pitch". [doi:10.1109/ECTC.2011.5898486](https://doi.org/10.1109/ECTC.2011.5898486) ([record](https://imec-publications.be/handle/20.500.12860/18808)) | conference paper (IEEE ECTC) |
| Diameter / pitch, upper end | 0.60 | LaPedus 2019, "The Race To Next-Gen 2.5D/3D Packages", Semiconductor Engineering: "A 20µm pitch involves a 11 to 12µm pillar size with 8 to 9µm spacing." [link](https://semiengineering.com/the-race-to-next-gen) | trade press |
| Height / pitch | 1.0 to 1.1 | LaPedus 2021, "Scaling Bump Pitches In Advanced Packaging", Semiconductor Engineering, quoting Onto Innovation: "18μm pitch with 9μm diameter and 20μm tall" and "10μm pitch with 5μm diameter and 10μm tall". [link](https://semiengineering.com/scaling-bump-pitches-in-advanced-packaging). Caveat: these are as-plated pillar heights, not the bonded joint gap, which is what the patch thickness should represent. A better source for bonded gap at this pitch was not found. | trade press |
| Rows, columns | 4 to 8 each | Illustrative, no source. Chosen to keep patches small enough for fast CAD and later solves. | illustrative |
| Copper (pure) conductivity | 401 W/(m K) | [Engineering ToolBox, Metals, Metallic Elements and Alloys: Thermal Conductivities](https://www.engineeringtoolbox.com/thermal-conductivity-metals-d_858.html), row "Copper, pure", 0 °C | reference website, not peer-reviewed |
| Epoxy underfill conductivity | 0.5 W/(m K) | illustrative, no source | illustrative |

## What this does not do

- It covers one part family: a square grid of cylindrical bumps through a block of underfill.
- It solves steady conduction only, with no transients, convection or radiation.
- It does not model warpage or any mechanical behaviour.
- It has no contact or interface resistance between bump and underfill or at the pad.
- The solver works on cubic voxels, so curved bump walls are stair-stepped and the copper fraction differs slightly from the CAD.
- Everything runs at laptop scale, on patches of a few to a few dozen bumps.
- It has not been compared with any commercial or other tool.
- The underfill conductivity of 0.5 W/(m K) is illustrative and has no source.

## License

MIT, see [LICENSE](LICENSE).
