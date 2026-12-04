# tryingCAD

This project generates micro-bump interconnect layers as parametric CAD solids in [build123d](https://build123d.readthedocs.io/en/latest/), each a square grid of copper cylinders running through a block of underfill, drawn reproducibly from a seed. It then builds a voxel grid for each layer from the same parameters, recomputing the pillar cross-section analytically rather than reading the CAD solids, and computes its effective thermal conductivity in three directions (kx, ky, kz) with a finite-volume steady conduction solver; the build123d solids are used for drawing and for the volume and point-in-solid checks in the tests.

![Close-up of the patch from seed 0](docs/img/closeup.png)

![Twelve generated patches, seeds 0 to 11](docs/img/gallery.png)

Both images are produced from fixed seeds by `scripts/render_gallery.py`.

## What it shows

![Effective conductivity against copper volume fraction](docs/img/sweep.png)

The sweep (`scripts/sweep.py`) holds pitch and height at 20 µm, varies bump diameter from 0.2 to 0.9 of the pitch, and solves at 40 voxels per pitch; the x axis is the copper fraction actually present in the voxel grid. Heat through the layer follows the copper: kz equals the parallel bound exactly for these full-height pillars, rising from 13.5 W/(m K) at 3.3 % copper to 255.8 W/(m K) at 63.8 % copper. Heat along the layer is far lower, 0.53 to 2.59 W/(m K) against a harmonic-mean (series) bound of 0.52 to 1.38 W/(m K), so kz is 25 times kx at 3.3 % copper, 106 times at 19.8 % (79.6 against 0.75 W/(m K)), 136 times at its peak at 38.5 % and 99 times at 63.8 %; from 19.8 % copper upward it stays between 99 and 136 times kx, which means one averaged number cannot describe the layer.

The two directions meet their simple bounds differently. Along z every voxel column is one material over the whole heat path, so the columns conduct side by side and kz is the parallel mean exactly; in the plane, heat can pass around the pillars, and the copper is not connected, so the underfill carries the heat from one pillar to the next; kx is then above the harmonic-mean bound, which would need every path to cross the phases in sequence, and far below the parallel bound. The in-plane problem is two-dimensional and isotropic for a square array, so the exact kx must lie between the two-dimensional Hashin-Shtrikman bounds. The finite-volume kx respects them within its discretisation error: over every distinct voxelized circle smaller than the pitch, it falls below the lower bound by at most 0.04 % at 40 voxels per pitch and 0.65 % at 10, both times for a pillar two voxels wide. Over the sweep it stays close to the lower bound: kx / hs_lower is 1.0002 to 1.008 up to 34 % copper and 1.15 at 63.8 %.

The square array also has an exact series solution in the copper area fraction f ([Godin 2012](https://doi.org/10.1063/1.4726213), eq. (76), printed to f^12; Godin cites Rayleigh 1892 as the first treatment of the square array). It equals the expansion of the Hashin-Shtrikman lower bound through f^4 and rises above it from f^5 on, by 0.6 % at 38.5 % copper, 1.4 % at 44.8 % and 2.8 % at 50.8 %. At 40 voxels per pitch the solver lies 0.02 to 0.8 % above the series up to 44.8 % copper, and refining the grid brings it down onto the series at first order: at d/p = 0.7 (38.5 % copper) the excess is 0.80, 0.34, 0.20, 0.10 and 0.05 % at 40, 80, 160, 320 and 640 voxels per pitch. Above about 50 % copper the series to f^12 is no longer accurate: the solver at 640 voxels per pitch is 0.7 % above it at 57 % copper and 3.1 % above at 64 %.

Full table printed by the script (conductivities in W/(m K); `f_exact` is the closed-form fraction π d² / (4 p²), `f_voxel` the fraction in the grid; `harmonic` is the harmonic-mean (series) bound, `hs_lower` the two-dimensional Hashin-Shtrikman lower bound and `series` the square-array series to f^12, all at `f_voxel`):

```
  d/p  f_exact  f_voxel       k_z     k_xy   harmonic  parallel  hs_lower   series  k_xy/hs_lower  k_xy/series
 0.20   0.0314   0.0325    13.516    0.534      0.517    13.516     0.534    0.534         1.0002       1.0002
 0.25   0.0491   0.0500    20.525    0.553      0.526    20.525     0.552    0.552         1.0018       1.0018
 0.30   0.0707   0.0700    28.535    0.576      0.538    28.535     0.575    0.575         1.0017       1.0016
 0.35   0.0962   0.0975    39.549    0.609      0.554    39.549     0.608    0.608         1.0018       1.0018
 0.40   0.1257   0.1300    52.565    0.650      0.575    52.565     0.649    0.649         1.0018       1.0018
 0.45   0.1590   0.1600    64.580    0.692      0.595    64.580     0.690    0.690         1.0024       1.0023
 0.50   0.1963   0.1975    79.599    0.748      0.623    79.599     0.745    0.745         1.0042       1.0040
 0.55   0.2376   0.2400    96.620    0.818      0.658    96.620     0.815    0.815         1.0044       1.0039
 0.60   0.2827   0.2800   112.640    0.893      0.694   112.640     0.888    0.889         1.0067       1.0056
 0.65   0.3318   0.3375   135.669    1.015      0.754   135.669     1.008    1.011         1.0077       1.0047
 0.70   0.3848   0.3850   154.693    1.139      0.812   154.692     1.123    1.130         1.0142       1.0080
 0.75   0.4418   0.4475   179.724    1.335      0.904   179.724     1.306    1.324         1.0218       1.0080
 0.80   0.5027   0.5075   203.754    1.583      1.014   203.754     1.525    1.567         1.0378       1.0100
 0.85   0.5675   0.5700   228.785    1.953      1.161   228.785     1.818    1.914         1.0741       1.0202
 0.90   0.6362   0.6375   255.819    2.589      1.376   255.819     2.247    2.469         1.1525       1.0488
```

## Other pillar shapes

![Close-up of the patch from seed 0 with octagonal pillars](docs/img/octagon.png)

Pillars can also be right prisms with a regular-polygon cross-section. `BumpLayerParams(..., sides=8)` gives octagons; `sides=None`, the default, keeps the circular pillars and every result above, and any integer of at least 3 gives that polygon. Not every polygon gives a property of the layer, though. The insulated sides of the solved patch stand in for the infinite array only when the pillar is mirror-symmetric about both cell axes, which here means an even number of sides, and kx equals ky only when the number of sides is divisible by 4. At d/p = 0.8 and 40 voxels per pitch, a triangle gives kx = 0.854 W/(m K) for one cell and 0.846 for a 2 by 5 patch, with kx / ky = 0.970; a hexagon gives the same kx for both patches but kx / ky = 0.984; 4, 8 and 12 sides give kx = ky, unchanged between the patches. `diameter_um` is then the diameter of the circumscribed circle, which for an even number of sides is the corner-to-corner width; the flat-to-flat width is `diameter_um * cos(pi / n)` and the cross-section area is (n / 2) R² sin(2π / n) with R = `diameter_um / 2`. One side always faces +x, so the corners sit at angles (2k + 1)π / n from the x axis; for any n divisible by 4, the octagon and the square among them, the flats are parallel to x and y and no corner lies on an axis. The polygon lies inside its circumscribed circle, so the rule `diameter_um < pitch_um` still keeps neighbouring pillars apart. The CAD solid is a build123d `RegularPolygon` extruded to the pillar height, and the voxelizer marks a voxel as copper when its centre lies inside the same polygon. The image above is seed 0 with `sides=8`, rendered by `scripts/render_gallery.py`.

`scripts/compare_shapes.py` puts circles and octagons at the same exact copper area fraction (0.05 to 0.50) and solves one pitch cell at 40 and at 320 voxels per pitch. `f_vox_c` and `f_vox_o` are the fractions in the voxel grid, `hs` the two-dimensional Hashin-Shtrikman lower bound at each shape's own voxel fraction, and `ser` the square-array series for circular cylinders at each shape's own voxel fraction, so `kx_c/ser` is the circle's grid error and `kx_o/ser` compares the octagon with the exact circle at the same fraction:

```
pitch 20 um, 40 voxels per pitch, octagon = 8 sides; k in W/(m K)
    f d_circ/p  D_oct/p  f_vox_c  f_vox_o     kz_c     kz_o    kx_c    kx_o  kx_c/hs  kx_o/hs  kx_o/kx_c  (o/hs)/(c/hs)  kx_c/ser  kx_o/ser
 0.05   0.2523   0.2659   0.0500   0.0475    20.53    19.52  0.5535  0.5503   1.0018   1.0010     0.9942         0.9992    1.0018    1.0010
 0.15   0.4370   0.4606   0.1500   0.1650    60.58    66.58  0.6791  0.6993   1.0046   1.0032     1.0297         0.9986    1.0045    1.0031
 0.25   0.5642   0.5946   0.2450   0.2500    98.62   100.62  0.8265  0.8368   1.0037   1.0055     1.0125         1.0018    1.0032    1.0049
 0.35   0.6676   0.7035   0.3475   0.3525   139.67   141.68  1.0384  1.0532   1.0076   1.0105     1.0143         1.0028    1.0041    1.0066
 0.50   0.7979   0.8409   0.5075   0.5025   203.75   201.75  1.5829  1.6063   1.0378   1.0673     1.0148         1.0285    1.0100    1.0403

pitch 20 um, 320 voxels per pitch, octagon = 8 sides; k in W/(m K)
    f d_circ/p  D_oct/p  f_vox_c  f_vox_o     kz_c     kz_o    kx_c    kx_o  kx_c/hs  kx_o/hs  kx_o/kx_c  (o/hs)/(c/hs)  kx_c/ser  kx_o/ser
 0.05   0.2523   0.2659   0.0499   0.0495        -        -  0.5525  0.5525   1.0003   1.0010     1.0000         1.0007    1.0003    1.0010
 0.15   0.4370   0.4606   0.1500   0.1502        -        -  0.6763  0.6782   1.0005   1.0030     1.0029         1.0025    1.0005    1.0030
 0.25   0.5642   0.5946   0.2500   0.2507        -        -  0.8333  0.8383   1.0013   1.0058     1.0061         1.0046    1.0006    1.0052
 0.35   0.6676   0.7035   0.3501   0.3510        -        -  1.0414  1.0504   1.0047   1.0112     1.0086         1.0065    1.0010    1.0074
 0.50   0.7979   0.8409   0.4998   0.4980        -        -  1.5359  1.5433   1.0280   1.0379     1.0048         1.0096    1.0027    1.0128
```

Through the layer both shapes give the parallel bound, so kz depends on the copper fraction alone. In the plane, 40 voxels per pitch does not resolve a difference: the two shapes land on voxel fractions up to 1.5 points apart, which drives the raw ratio `kx_o/kx_c` (0.994 to 1.030), and after dividing each by the lower bound at its own fraction the octagon and circle differ by 0.3 % or less up to 35 % copper, inside the circle's own grid error of 0.2 to 0.5 % at these points. At 50 % copper the octagon's grid error at 40 voxels per pitch is itself about 2.7 % (`kx_o/ser` 1.040 there against 1.013 at 320). At 320 voxels per pitch, where the circle is within 0.3 % of the series, a small difference emerges: the octagon conducts better than the series value for circles at the same fraction, by 0.1 % at 5 % copper, 0.3 % at 15 %, 0.5 % at 25 %, 0.7 % at 35 % and 1.3 % at 50 %. Running the script at 640 voxels per pitch changes `kx_o/ser` by at most 0.0013 (at 50 % copper), so these figures are converged to about that level.

The exact series check applies only to circular pillars. Octagons are checked against the CAD, the parallel bound, in-plane symmetry and the Hashin-Shtrikman bounds, which hold for any two-phase layer with an isotropic in-plane tensor; an octagon with flats along x and y has every symmetry of the square lattice, which makes the tensor isotropic by the same argument as for the circle (see [docs/sources.md](docs/sources.md)).

## Notebook: octagonal columns

[`notebooks/octagon_columns.ipynb`](notebooks/octagon_columns.ipynb) shows the octagonal-pillar layer in seven figures: one column with its size convention, the layer in 3D, round and octagonal pillars at the same copper fraction, octagons growing until they nearly touch, temperature fields from the solver, the voxel mask against the exact outline, and kx and kz for octagon against circle. It is committed with its outputs, so GitHub shows the figures. The temperature fields, from `conduction_field` in `src/prochw/solver.py`:

![Temperature and heat-flux streamlines in the octagon layer, driven through the layer and in the plane](docs/img/octagon_temperature.png)

Driven through the layer, the isotherms are flat and the flux runs in the copper; driven in the plane, each column is nearly at one temperature and the flux lines bend into and out of the columns. To re-run the notebook, which also rewrites `docs/img/octagon_temperature.png` (under a minute):

```sh
uv run --group notebook jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False notebooks/octagon_columns.ipynb
```

## How it is checked

- Generator (`tests/test_bumps.py`): bump count is rows times columns, CAD volumes match the closed-form fraction, the same seed gives the same part, and invalid parameters raise.
- Solver against exact answers (`tests/test_solver.py`): a uniform block returns its own conductivity, stacked slabs return the series and parallel bounds, and full-height pillars give kz equal to the parallel bound.
- Solver behaviour (`tests/test_solver.py`): a bump layer lies between the bounds with kx equal to ky, and in-plane conductivity and voxel fraction converge under refinement.
- Solver against the two-dimensional Hashin-Shtrikman bounds (`tests/test_solver.py`): the bound function returns the phase conductivities at fractions 0 and 1, keeps lower at most upper and both between the series and parallel bounds, and matches a hand-computed value. At all 15 sweep diameters kx lies below the upper bound and at most 0.1 % below the lower bound, an allowance for the solver's discretisation error (the worst case over all circle masks at 40 voxels per pitch is 0.04 % below), and within 3 % of the lower bound at low copper fraction. A second test records a known case below the bound, 0.99354 of it for a two-voxel-wide pillar at 10 voxels per pitch.
- Solver against the square-array series (`tests/test_solver.py`): the series returns the matrix value at zero fraction and for equal conductivities, and its difference from the lower bound scales as f^5. At d/p = 0.5 the ratio kx / series falls from 1.0040 to 1.0021 to 1.0011 at 40, 80 and 160 voxels per pitch. At 40 voxels per pitch every sweep point up to 45 % copper lies between 0.1 % below and 1.0 % above the series.
- Grid error, measured by refining the circle from 40 to 640 voxels per pitch: at 40 voxels per pitch the solver lies above the series by 0.02 to 0.8 % up to 45 % copper and 1.0 % at 51 %, and the excess roughly halves with each doubling. Above about 50 % copper the series' omitted terms limit this comparison. Subdividing each voxel of a fixed 40-per-pitch grid instead isolates the solver's own field error, which has the opposite sign (0.3 % low at d/p = 0.2 to 1.07 % low at 0.7); the stair-stepped circle adds more than that back.
- Polygon pillars (`tests/test_polygon_pillars.py`): `sides` of 2, 0, 2.5, 8.0 or `True` is rejected, and `sides=None` gives the circle's closed-form fraction and CAD volume, and the same voxel mask and tensor as a circle mask written out in the test. `scripts/sweep.py` reprints the table above unchanged and the existing images regenerate byte for byte. For 3, 4, 6 and 8 sides the CAD volume equals the closed form to 1e-9 relative and pillars plus underfill equal the block. The octagon's bounding box is `diameter_um * cos(pi / 8)` wide along both x and y, and for 3, 4, 5, 6 and 8 sides the solid's corners lie at angles (2k + 1)π / n on the circumscribed circle. The voxel fraction at 256 voxels per pitch is within 1 % of the CAD fraction. Orientation between CAD and voxels: every voxel centre between the inscribed and circumscribed circles (where a rotated polygon would differ) is classified the same by the voxelizer and by a point-in-solid query on the build123d prism, for 3, 6 and 8 sides, and the voxel mask's extent along x and y matches the solid's bounding box to one voxel; rotating either the CAD or the voxel polygon by π / n makes these tests fail. Physics for octagons: kz equals the parallel bound, kx equals ky to 1e-6, and at six diameters from 0.25 to 0.95 of the pitch kx lies between the two-dimensional Hashin-Shtrikman bounds with no allowance.
- Temperature field (`tests/test_conduction_field.py`): `conduction_field` gives a uniform block a temperature linear between the two boundary temperatures and uniform flux, gives stacked slabs the analytical piecewise-linear profile, and conserves flux through every cross-section; the conductivity from its boundary flux equals `effective_conductivity`.
- Notebook (`tests/test_notebook.py`, without running it): every code cell has been executed in order with no errors or stderr, the outputs are PNG images and plain text only, the file holds no absolute paths and stays under 3 MB.
- CAD joined to solver (`tests/test_layer_tensor.py`): for a sampled layer, `effective_tensor_for` gives kz equal to the parallel bound and kx equal to ky between the bounds, and the voxel bump fraction at 256 voxels per pitch is within 1 % of the fraction from the build123d solids.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

```sh
uv sync
uv run pytest -q                            # tests, a few seconds
uv run python scripts/render_gallery.py     # writes docs/img/gallery.png, closeup.png and octagon.png
uv run python scripts/sweep.py              # prints the table above, writes docs/img/sweep.png, about 40 s
uv run python scripts/compare_shapes.py     # circle against octagon table, a few seconds
```

## Sources

Every sampled range, material value and bound formula, from [docs/sources.md](docs/sources.md) and [docs/materials.md](docs/materials.md).

| Quantity | Value | Source | Source type |
|---|---|---|---|
| Pitch | 15 to 20 µm | Vinci research page on thermal and warpage analysis of 2.5D HBM packages, which says "micro-bump arrays (~15–20 µm pitch)". [link](https://www.getvinci.ai/research/deterministic-solver-accurate-thermal-and-warpage-analysis-at-manufacturing-resolution-for-advanced-2-5d-hbm-packages/) | vendor page |
| Diameter / pitch, lower end | 0.50 | De Vos et al. 2011, "High density 20μm pitch CuSn microbump process for high-end 3D applications", IEEE 61st ECTC, pp. 27 to 31. The abstract reports "10μm diameter bumps" at "20μm pitch". [doi:10.1109/ECTC.2011.5898486](https://doi.org/10.1109/ECTC.2011.5898486) ([record](https://imec-publications.be/handle/20.500.12860/18808)) | conference paper (IEEE ECTC) |
| Diameter / pitch, upper end | 0.60 | LaPedus 2019, "The Race To Next-Gen 2.5D/3D Packages", Semiconductor Engineering: "A 20µm pitch involves a 11 to 12µm pillar size with 8 to 9µm spacing." [link](https://semiengineering.com/the-race-to-next-gen) | trade press |
| Height / pitch | 1.0 to 1.1 | LaPedus 2021, "Scaling Bump Pitches In Advanced Packaging", Semiconductor Engineering, quoting Onto Innovation: "18μm pitch with 9μm diameter and 20μm tall" and "10μm pitch with 5μm diameter and 10μm tall". [link](https://semiengineering.com/scaling-bump-pitches-in-advanced-packaging). Caveat: these are as-plated pillar heights, not the bonded joint gap, which is what the patch thickness should represent. A better source for bonded gap at this pitch was not found. | trade press |
| Rows, columns | 4 to 8 each | Illustrative, no source. Chosen to keep patches small enough for fast CAD and later solves. | illustrative |
| Copper (pure) conductivity | 401 W/(m K) | [Engineering ToolBox, Metals, Metallic Elements and Alloys: Thermal Conductivities](https://www.engineeringtoolbox.com/thermal-conductivity-metals-d_858.html), row "Copper, pure", 0 °C | reference website, not peer-reviewed |
| Epoxy underfill conductivity | 0.5 W/(m K) | Representative value within 0.4 to 0.61 W/(m K). Liu and Yin 2013, YINCAE white paper: "silica filled underfill is normally known as 0.4-0.5W/mk". [link](https://www.smtnet.com/library/files/upload/WP112213.pdf). Henkel LOCTITE ECCOBOND FP4531 data sheet, an epoxy flip chip on flex underfill: "Thermal Conductivity, W/(m-K) 0.61". [link](https://datasheets.tdx.henkel.com/LOCTITE-ECCOBOND-FP4531-en_GL.pdf) | vendor white paper; vendor data sheet |
| Series and parallel (Wiener) bounds | eqs. (19) to (21) | Ferguson and Bazant 2012, "Nonequilibrium Thermodynamics of Porous Electrodes", J. Electrochem. Soc. 159, A1967. [doi:10.1149/2.048212jes](https://doi.org/10.1149/2.048212jes) ([arXiv:1204.2934](https://arxiv.org/abs/1204.2934), where the equations were read) | journal paper; equations read in the arXiv preprint |
| Hashin-Shtrikman bounds in d dimensions, used with d = 2 | eqs. (38) to (40) | Torquato and Chen 2018, "Multifunctional hyperuniform cellular networks: optimality, anisotropy and disorder", Multifunct. Mater. 1, 015001. [doi:10.1088/2399-7532/aaca91](https://doi.org/10.1088/2399-7532/aaca91) ([arXiv:1808.02553](https://arxiv.org/abs/1808.02553), where the equations were read) | journal paper; equations read in the arXiv preprint |
| Square-array series, to f^12 | eq. (76) | Godin 2012, "The effective conductivity of a periodic lattice of circular inclusions", J. Math. Phys. 53, 063703. [doi:10.1063/1.4726213](https://doi.org/10.1063/1.4726213) ([arXiv:1201.1419](https://arxiv.org/abs/1201.1419), where the equation was read) | journal paper; equation read in the arXiv preprint |

## What this does not do

- It covers one part family: a square grid of cylindrical or regular-polygon prism bumps through a block of underfill.
- It solves steady conduction only, with no transients, convection or radiation.
- It does not model warpage or any mechanical behaviour.
- It has no contact or interface resistance between bump and underfill or at the pad.
- The solver does not consume the CAD solids, so a defect in the CAD would not reach the solver; the tests tie the two together only by volume fraction and orientation checks (point-in-solid queries and the bounding-box extent).
- The solver works on cubic voxels, so curved and diagonal bump walls are stair-stepped and the copper fraction differs slightly from the CAD.
- Everything runs at laptop scale, on patches of a few to a few dozen bumps.
- It has not been compared with any commercial or other tool.
- The underfill conductivity of 0.5 W/(m K) is a representative value from vendor sources for flip chip underfill, not a measured value for a particular product or for micro-bump underfill.

## License

MIT, see [LICENSE](LICENSE).
