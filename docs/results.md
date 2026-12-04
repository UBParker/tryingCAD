# Results in detail

The long tables, the test inventory and the detail behind each short section of the [README](../README.md). Every table here is printed by the script named in its section, with conductivities in W/(m K) unless stated. Material values and their sources are in [materials.md](materials.md); parameter ranges and formula sources in [sources.md](sources.md).

## 1. kz and kx against copper fraction

![Effective conductivity against copper volume fraction](img/sweep.png)

`scripts/sweep.py` holds pitch and height at 20 µm, varies bump diameter from 0.2 to 0.9 of the pitch on a 3 by 3 patch, and solves at 40 voxels per pitch; the x axis is the copper fraction actually present in the voxel grid. Heat through the layer follows the copper: kz equals the parallel bound exactly for these full-height pillars, rising from 13.5 W/(m K) at 3.3 % copper to 255.8 W/(m K) at 63.8 % copper. Heat along the layer is far lower, 0.53 to 2.59 W/(m K) against a harmonic-mean (series) bound of 0.52 to 1.38 W/(m K), so kz is 25 times kx at 3.3 % copper, 106 times at 19.8 % (79.6 against 0.75 W/(m K)), 136 times at its peak at 38.5 % and 99 times at 63.8 %. From 19.8 % copper upward it stays between 99 and 136 times kx, so one averaged number cannot describe the layer.

The two directions meet their simple bounds differently. Along z every voxel column is one material over the whole heat path, so the columns conduct side by side and kz is the parallel mean exactly. In the plane, heat can pass around the pillars, and the copper is not connected, so the underfill carries the heat from one pillar to the next; kx is then above the harmonic-mean bound, which would need every path to cross the phases in sequence, and far below the parallel bound. The in-plane problem is two-dimensional and isotropic for a square array, so the exact kx must lie between the two-dimensional Hashin-Shtrikman bounds ([Torquato and Chen 2018](https://doi.org/10.1088/2399-7532/aaca91), eqs. (38) to (40)). The finite-volume kx respects them within its discretisation error: over every distinct voxelized circle smaller than the pitch, it falls below the lower bound by at most 0.04 % at 40 voxels per pitch and 0.65 % at 10, both times for a pillar two voxels wide. Over the sweep it stays close to the lower bound: kx / hs_lower is 1.0002 to 1.008 up to 34 % copper and 1.15 at 63.8 %.

The square array also has an exact series solution in the copper area fraction f ([Godin 2012](https://doi.org/10.1063/1.4726213), eq. (76), printed to f^12; Godin cites Rayleigh 1892 as the first treatment of the square array). It equals the expansion of the Hashin-Shtrikman lower bound through f^4 and rises above it from f^5 on, by 0.6 % at 38.5 % copper, 1.4 % at 44.8 % and 2.8 % at 50.8 %. At 40 voxels per pitch the solver lies 0.02 to 0.81 % above the series up to 44.8 % copper. The gap is grid error; section 5 shows how it shrinks under refinement. Above about 50 % copper the series to f^12 is itself no longer accurate, see section 5.

Full table printed by the script (`f_exact` is the closed-form fraction π d² / (4 p²), `f_voxel` the fraction in the grid; `harmonic` is the harmonic-mean (series) bound, `hs_lower` the two-dimensional Hashin-Shtrikman lower bound and `series` the square-array series to f^12, all at `f_voxel`):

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

## 2. Resolved stack against the homogenized layer

![Layer kz, stack resistance ratio, silicon thickness and layer height](img/stack_vs_homogenized.png)

`scripts/stack_vs_homogenized.py` puts the bump layer between two silicon slabs and solves one pitch cell (a quarter cell by mirror symmetry) with the pillars resolved, insulated sides and isothermal outer silicon faces. Definitions, with lengths in µm and k in W/(m K) so that R is in mm² K/W:

- `kz_layer`: the layer's own isothermal-face conductivity, the parallel mean for full-height pillars.
- `R_res`: (T_hot − T_cold) / (heat flow per unit area), from one resolved solve.
- `R_hom` = 2 t / k_Si + H / kz_layer, the three slabs in series.
- `ratio` = R_res / R_hom; `k_implied` = H / (R_res − 2 t / k_Si), the layer conductivity that makes the series model reproduce R_res; `R_excess` = R_res − R_hom.

R_res ≥ R_hom for any positive conductivities: forcing the interfaces to be isothermal restricts the admissible temperature fields, which can only raise the conductance (Thomson's or Dirichlet's principle; the argument for the finite-volume network is in the `stack_resistance` docstring in `src/prochw/stack.py`). The gap is the resistance of heat constricting in the silicon into each pillar and spreading out again. Silicon is 144 W/(m K), natural Si at 300 K from the fit in [Kremer et al. 2004](https://doi.org/10.1016/j.ssc.2004.06.022) (read in [arXiv:cond-mat/0407060](https://arxiv.org/abs/cond-mat/0407060)); copper 401 and underfill 0.5 W/(m K) as in [materials.md](materials.md).

Table 1, pillar diameter, H = t = p = 20 µm, 40 voxels per pitch:

```
      d/p    f_voxel   kz_layer  k_implied   k_imp/kz      R_hom      R_res      ratio   R_excess
     0.20     0.0325      13.52      10.00     0.7396     1.7575     2.2784     1.2964     0.5209
     0.25     0.0500      20.53      14.62     0.7123     1.2522     1.6459     1.3144     0.3937
     0.30     0.0700      28.54      19.78     0.6933     0.9787     1.2887     1.3168     0.3101
     0.35     0.0975      39.55      26.84     0.6787     0.7835     1.0229     1.3056     0.2394
     0.40     0.1300      52.57      35.26     0.6708     0.6583     0.8450     1.2836     0.1867
     0.45     0.1600      64.58      43.21     0.6691     0.5875     0.7406     1.2607     0.1531
     0.50     0.1975      79.60      53.48     0.6719     0.5290     0.6517     1.2319     0.1227
     0.55     0.2400      96.62      65.62     0.6791     0.4848     0.5826     1.2018     0.0978
     0.60     0.2800     112.64      77.61     0.6890     0.4553     0.5355     1.1760     0.0801
     0.65     0.3375     135.67      95.93     0.7071     0.4252     0.4863     1.1436     0.0611
     0.70     0.3850     154.69     112.09     0.7246     0.4071     0.4562     1.1207     0.0491
     0.75     0.4475     179.72     134.95     0.7509     0.3891     0.4260     1.0949     0.0369
     0.80     0.5075     203.75     158.46     0.7777     0.3759     0.4040     1.0746     0.0281
     0.85     0.5700     228.79     184.69     0.8072     0.3652     0.3861     1.0572     0.0209
     0.90     0.6375     255.82     214.68     0.8392     0.3560     0.3709     1.0421     0.0150
octagon, same exact area as the circle at d/p = 0.55 (D/p = 0.5796):
     0.58     0.2500     100.63      68.57     0.6814     0.4765     0.5695     1.1950     0.0929
```

Over d/p 0.2 to 0.9 the homogenized model understates the stack resistance by 4 % to 32 %, most at d/p 0.30. In the cited diameter range, d/p 0.50 to 0.60, the ratio is 1.18 to 1.23 and k_implied is 0.67 to 0.69 of the parallel mean. The octagon of the same exact area gives 1.195 against the circle's 1.202, at a voxel copper fraction one point higher.

Table 2, silicon thickness on each side, d/p 0.55, H = p:

```
      t/p       R_Si      R_res      ratio  k_implied   R_excess  Rex/Rex_max
    0.000     0.0000     0.2070     1.0000      96.62    0.00000     0.0000
    0.025     0.0069     0.2348     1.0975      87.77    0.02086     0.2133
    0.050     0.0139     0.2589     1.1722      81.62    0.03804     0.3889
    0.100     0.0278     0.2977     1.2680      74.10    0.06292     0.6433
    0.150     0.0417     0.3269     1.3144      70.13    0.07819     0.7994
    0.200     0.0556     0.3496     1.3316      68.02    0.08705     0.8900
    0.300     0.0833     0.3850     1.3262      66.29    0.09470     0.9682
    0.500     0.1389     0.4434     1.2820      65.67    0.09756     0.9974
    0.750     0.2083     0.5131     1.2355      65.62    0.09780     0.9999
    1.000     0.2778     0.5826     1.2018      65.62    0.09781     1.0000
    1.500     0.4167     0.7215     1.1568      65.62    0.09781     1.0000
    2.000     0.5556     0.8604     1.1283      65.62    0.09781     1.0000
    3.000     0.8333     1.1381     1.0940      65.62    0.09781     1.0000
```

R_excess saturates (99.7 % of its thick-silicon value at t = 0.5 p) and so does k_implied, at 65.6 W/(m K). The ratio does not: it peaks near t = 0.2 p and then falls because the silicon's own resistance keeps growing. For a real die, tens to hundreds of µm thick, k_implied and R_excess are the quantities that carry over; the ratio depends on the slab thicknesses chosen.

Table 3, layer height, d/p 0.55, t = p:

```
      H/p   kz_layer  k_implied   k_imp/kz      R_hom      R_res      ratio   R_excess
     0.25      96.62      33.61     0.3478     0.3295     0.4266     1.2945    0.09703
     0.50      96.62      49.71     0.5145     0.3813     0.4789     1.2561    0.09765
     0.75      96.62      59.28     0.6136     0.4330     0.5308     1.2258    0.09777
     1.00      96.62      65.62     0.6791     0.4848     0.5826     1.2018    0.09781
     1.50      96.62      73.47     0.7604     0.5883     0.6861     1.1663    0.09782
     2.00      96.62      78.15     0.8089     0.6918     0.7896     1.1414    0.09782
     3.00      96.62      83.47     0.8639     0.8988     0.9966     1.1088    0.09782
```

R_excess hardly depends on H, so the two interfaces act independently, and taller layers come closer to the isothermal-face value.

Table 4, grid refinement at d/p 0.55 (the default run; `--full-refinement` adds 160 voxels per pitch at d/p 0.30, 0.55 and 0.80 and takes about 15 minutes):

```
      d/p          N    f_voxel   kz_layer  k_implied   k_imp/kz      ratio   R_excess
     0.55         20    0.22000      88.61      58.67     0.6621     1.2288    0.11519
     0.55         40    0.24000      96.62      65.62     0.6791     1.2018    0.09781
     0.55         80    0.23875      96.12      65.78     0.6843     1.1976    0.09599
```

From 40 to 80 voxels per pitch the ratio moves by 0.004 and k_implied by 0.2 %.

![Temperature and heat flux on a slice through the pillar axes, and temperature profiles against the homogenized profile](img/stack_field.png)

The field figure, at d/p 0.55 and H = t = p, shows heat converging in the silicon into each pillar and spreading out again, and the temperature on the pillar axis and midway between pillars against the homogenized piecewise-linear profile.

The model heats uniformly through isothermal outer faces on a periodic array: there are no hotspots, no lateral spreading in the die and no array edge, and their effect on the comparison has not been measured. It has no pads, solder caps, intermetallics, liners or interface resistances in the stack. The quarter-cell reduction holds for circles and for even-sided polygons in this orientation.

## 3. Solder caps and pads

![Close-up of seed 0 from sample_capped_params, with copper pads and a solder cap](img/capped_bumps.png)

`BumpLayerParams` takes `cap_height_um`, `pad_thickness_um` and `pad_diameter_um` (pillar diameter when `None`); `bump_segments(params)` turns them into a bottom-to-top tuple of segments (bottom copper pad, copper pillar filling the rest, solder cap of the pillar's cross-section, top copper pad), and both the CAD builder and the voxelizer read only that tuple. Material labels are `UNDERFILL = 0`, `COPPER = 1`, `SOLDER = 2`. With the defaults the bump is one full-height copper pillar. Example, as run:

```python
from prochw.bumps import BumpLayerParams, bump_segments, generate_bump_layer
from prochw.solver import effective_tensor_for

p = BumpLayerParams(pitch_um=20.0, diameter_um=11.0, height_um=21.0, rows=2, cols=2,
                    cap_height_um=4.0, pad_diameter_um=14.0, pad_thickness_um=2.0)
for s in bump_segments(p):
    print(s)
layer = generate_bump_layer(p)
print({name: round(shape.volume, 3) for name, shape in layer.materials.items()})
kx, ky, kz = effective_tensor_for(p, 20)
print(f"kx {kx:.4f}  ky {ky:.4f}  kz {kz:.3f} W/(m K)")
```

```
Segment(material=1, diameter_um=14.0, z0_um=0.0, z1_um=2.0)
Segment(material=1, diameter_um=11.0, z0_um=2.0, z1_um=15.0)
Segment(material=2, diameter_um=11.0, z0_um=15.0, z1_um=19.0)
Segment(material=1, diameter_um=14.0, z0_um=19.0, z1_um=21.0)
{'copper': 7404.734, 'solder': 1520.531, 'underfill': 24674.735}
kx 0.8889  ky 0.8889  kz 42.355 W/(m K)
```

![kz and kx against solder cap fraction, with the two analytic kz estimates](img/cap_effect.png)

`scripts/cap_effect.py`: pitch 20 µm, diameter 11 µm, height 20 µm, no pads, one pitch cell at 40 voxels per pitch. `columns` is the insulated-columns estimate (a lower bound on kz) and `planes` the isothermal-planes estimate (an upper bound); both are derived in `src/prochw/solver.py` and [sources.md](sources.md). `position` is where the solver sits between them.

```
pitch 20 um, diameter 11 um, height 20 um, no pads, 40 voxels per pitch, pillar area fraction 0.2400; k in W/(m K)
 cap/H   columns       k_z    planes  planes/columns  position      k_x
  0.00    96.620    96.620    96.620        1.000000       nan   0.8183
  0.05    74.402    74.484    74.779        1.005064     0.218   0.8182
  0.10    60.518    60.680    60.991        1.007817     0.342   0.8181
  0.15    51.020    51.224    51.497        1.009339     0.427   0.8178
  0.20    44.113    44.332    44.560        1.010129     0.489   0.8176
  0.25    38.864    39.081    39.270        1.010449     0.535   0.8173
  0.30    34.740    34.946    35.103        1.010449     0.568   0.8170
  0.35    31.414    31.604    31.735        1.010221     0.591   0.8167
  0.40    28.675    28.846    28.957        1.009828     0.607   0.8164
  0.45    26.381    26.532    26.626        1.009308     0.616   0.8160
  0.50    24.431    24.562    24.643        1.008692     0.619   0.8157
k_x with an all-copper pillar 0.8183, with an all-solder pillar 0.8119
```

The two estimates are within 1.05 % of each other here because the cap has the pillar's cross-section and the underfill carries almost nothing, so there is little lateral flow to allow or forbid. kx barely moves: in-plane heat crosses the underfill between pillars, so the pillar material hardly matters. Without a cap kz does not depend on layer height; with one it does (`tests/test_capped_bumps.py`).

Solder is 57.26 W/(m K), the value for Castin (Sn-2.5Ag-0.8Cu-0.5Sb) in the [NIST database for solder properties](https://www.msed.nist.gov/solder/NIST_LeadfreeSolder_v4.pdf) [government compilation of a conference-paper value]. An Indium Corporation [data sheet](https://conro.com/downloads/Manuals/Solder-Ribbon-and-Foil.pdf) [vendor data sheet] gives 33 W/(m K) for 96.5Sn/3.5Ag; [materials.md](materials.md) explains why that value is not used. Pads are copper and both the same size, the cap always has the pillar's shape, and there is no intermetallic, nickel barrier or interface resistance. Cap and pad dimensions are as plated or illustrative, not bonded-joint dimensions. A segment thinner than a voxel raises `ValueError`, and a segment's voxel thickness is within one voxel of its true thickness, which is why as-drawn thicknesses are not grid-converged (section 4 and [dataset_report.md](dataset_report.md)).

## 4. Dataset

The full report, with its figures, is [dataset_report.md](dataset_report.md); a 20-row example and its manifest are in [example_dataset/](example_dataset/). `prochw.dataset.make_records` turns seeds into one flat record each (inputs, dimensionless inputs, closed-form and voxel fractions, grid, kx, ky, kz, the analytic bounds for that sample and where each output sits between them, solver diagnostics, timings, code version). A failing sample is recorded and the batch continues. `scripts/check_dataset.py` checks input coverage, which inputs change which outputs, bounds, outliers, duplicates, failures and timing.

Commands, as used for the committed report:

```sh
uv run python scripts/make_dataset.py --n 2000 --out out/plain --plain
uv run python scripts/make_dataset.py --n 600 --out out/capped --capped     # add --step for one STEP file per sample
uv run python scripts/check_dataset.py out/plain out/capped --fig-dir docs/img
uv run python scripts/dataset_resolution.py
```

The plain set (2000 samples) and the capped set (600) had no failures, no bound violations, no outliers at 5 robust standard deviations and no duplicate parameter sets. The plain set holds only 14 distinct voxel masks at 40 voxels per pitch, so kx and kz take 14 distinct values; the capped set has 597 distinct geometries among 600 and five dimensionless degrees of freedom. The capped sampler moves height, cap and pad thickness onto a pitch / 40 grid; with thicknesses as drawn, kz jumps by up to 12.7 % between successive resolutions without settling. On that grid the change from 40 to 80 voxels per pitch has a median of 0.17 to 0.41 % and a largest value of 1.9 % (kx) and 4.3 % (kz), the largest coming from the stair-stepped circle.

## 5. Grid convergence

![Net error of the refined circle and field error of the fixed staircase](img/convergence.png)

`scripts/convergence.py` writes [convergence.txt](convergence.txt) (with `--max-n 640 --write`; the default stops at 320 voxels per pitch). All numbers are for one pitch cell, 20 µm pitch, one voxel thick, each grid compared at its own voxel copper fraction. "Series" is Godin's f^12 series; "exact" is the untruncated Rayleigh system for the square array, from Andrianov and Mityushev 2017, [arXiv:1708.02137](https://arxiv.org/abs/1708.02137), eq. (2.19) [preprint, not peer-reviewed].

When the circle is voxelized afresh on finer grids, the solver's in-plane conductivity comes down onto the exact value from above, but not at a clean first order. At d/p 0.7 (38.5 % copper) the excess over the series is 0.81, 0.34, 0.20, 0.10 and 0.05 % at 40, 80, 160, 320 and 640 voxels per pitch; at d/p 0.5 the ratio k_xy / series is 1.0040, 1.0021, 1.0011, 1.0006 and 1.0003. Over d/p 0.25 to 0.75 the observed order per doubling lies between 0.46 and 1.27 (Table 8), and at d/p 0.2 the error first grows, from 0.021 % at 40 to 0.045 % at 80. At 640 voxels per pitch the solver is within 0.13 % of the exact value at every diameter of the sweep.

The scatter comes from two errors of opposite sign. Holding the 40-per-pitch staircase fixed and subdividing each voxel isolates the solver's own field error, which is downward (k too low) at an observed order of 1.13 to 1.29; extrapolated to the limit it is −0.32 % at d/p 0.2, −0.77 % at 0.5, −1.15 % at 0.7 and −2.07 % at 0.9 (Table 7). The stair-stepped outline adds more than that back, by an amount that jumps with how voxel centres fall on the circle, so the net error is upward.

The f^12 series is accurate to 0.03 % up to 44 % copper and then falls below the exact value: at the 640-per-pitch fractions it is 0.12 % low at f = 0.503, 0.61 % low at 0.567 and 2.9 % low at 0.636 (Table 5). That is why the solver at 640 voxels per pitch still sits 0.20 %, 0.71 % and 3.1 % above the series at those fractions while being within 0.08 %, 0.09 % and 0.13 % of the exact value.

Run times, from the script's docstring: about 2 minutes for the default run and 6 to 14 minutes for `--max-n 640 --write`, where each of the 15 solves at 640 voxels per pitch has 410 000 unknowns.

## 6. Other pillar shapes

![Close-up of the patch from seed 0 with octagonal pillars](img/octagon.png)

Pillars can also be right prisms with a regular-polygon cross-section. `BumpLayerParams(..., sides=8)` gives octagons; `sides=None`, the default, keeps the circular pillars, and any integer of at least 3 builds that polygon. Not every polygon gives a property of the periodic layer, though. The insulated sides of the solved patch stand in for the infinite array only when the pillar is mirror-symmetric about both cell axes, which in this orientation means an even number of sides, and kx equals ky only when the number of sides is divisible by 4. So 4, 8 and 12 sides give kx = ky, unchanged between patches; other even counts are patch-independent but anisotropic; odd counts depend on the patch. At d/p = 0.8 and 40 voxels per pitch, a triangle gives kx = 0.854 W/(m K) for one cell and 0.846 for a 2 by 5 patch, with kx / ky = 0.970; a hexagon gives the same kx for both patches but kx / ky = 0.984 (`tests/test_polygon_pillars.py`).

`diameter_um` is the diameter of the circumscribed circle, which for an even number of sides is the corner-to-corner width; the flat-to-flat width is `diameter_um * cos(pi / n)` and the cross-section area is (n / 2) R² sin(2π / n) with R = `diameter_um / 2`. One side always faces +x, so the corners sit at angles (2k + 1)π / n from the x axis; for any n divisible by 4 the flats are parallel to x and y and no corner lies on an axis. The polygon lies inside its circumscribed circle, so the rule `diameter_um < pitch_um` still keeps neighbouring pillars apart. The CAD solid is a build123d `RegularPolygon` extruded to the pillar height, and the voxelizer marks a voxel as copper when its centre lies inside the same polygon, computed from the parameters. The image above is seed 0 with `sides=8`, rendered by `scripts/render_gallery.py`.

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

Through the layer both shapes give the parallel bound, so kz depends on the copper fraction alone. In the plane, 40 voxels per pitch does not resolve a difference: the two shapes land on voxel fractions up to 1.5 points apart, which drives the raw ratio `kx_o/kx_c` (0.994 to 1.030), and after dividing each by the lower bound at its own fraction the octagon and circle differ by 0.3 % or less up to 35 % copper, inside the circle's own grid error of 0.2 to 0.5 % at these points. At 50 % copper the octagon's grid error at 40 voxels per pitch is itself about 2.7 % (`kx_o/ser` 1.040 there against 1.013 at 320). At 320 voxels per pitch, where the circle is within 0.3 % of the series, a small difference emerges: the octagon conducts better than the series value for circles at the same fraction, by 0.1 % at 5 % copper, 0.3 % at 15 %, 0.5 % at 25 %, 0.7 % at 35 % and 1.3 % at 50 %. Running the script at 640 voxels per pitch (`uv run python scripts/compare_shapes.py 640`) changes `kx_o/ser` by at most 0.0013 (at 50 % copper), so these figures are converged to about that level.

The exact series check applies only to circular pillars. Octagons are checked against the CAD, the parallel bound, in-plane symmetry and the Hashin-Shtrikman bounds, which hold for any two-phase layer with an isotropic in-plane tensor; an octagon with flats along x and y has every symmetry of the square lattice, which makes the tensor isotropic by the same argument as for the circle (see [sources.md](sources.md)).

## 7. Notebook: octagonal columns

[`notebooks/octagon_columns.ipynb`](../notebooks/octagon_columns.ipynb) shows the octagonal-pillar layer in seven figures: one column with its size convention, the layer in 3D, round and octagonal pillars at the same copper fraction, octagons growing until they nearly touch, temperature fields from the solver, the voxel mask against the exact outline, and kx and kz for octagon against circle. It is committed with its outputs, so GitHub shows the figures. The temperature fields, from `conduction_field` in `src/prochw/solver.py`:

![Temperature and heat-flux streamlines in the octagon layer, driven through the layer and in the plane](img/octagon_temperature.png)

Driven through the layer, the isotherms are flat and the flux runs in the copper; driven in the plane, each column is nearly at one temperature and the flux lines bend into and out of the columns. Re-running the notebook also rewrites `docs/img/octagon_temperature.png`.

## 8. How it is checked

- Generator (`tests/test_bumps.py`): bump count is rows times columns, CAD volumes match the closed-form fraction, the same seed gives the same part, and invalid parameters raise.
- Solver against exact answers (`tests/test_solver.py`): a uniform block returns its own conductivity, stacked slabs return the series and parallel bounds, and full-height pillars give kz equal to the parallel bound.
- Solver behaviour (`tests/test_solver.py`): a bump layer lies between the bounds with kx equal to ky, and in-plane conductivity and voxel fraction converge under refinement.
- Solver against the two-dimensional Hashin-Shtrikman bounds (`tests/test_solver.py`): the bound function returns the phase conductivities at fractions 0 and 1, keeps lower at most upper and both between the series and parallel bounds, and matches a hand-computed value. At all 15 sweep diameters kx lies below the upper bound and at most 0.1 % below the lower bound, an allowance for the solver's discretisation error (the worst case over all circle masks at 40 voxels per pitch is 0.04 % below), and within 3 % of the lower bound at low copper fraction. A second test records a known case below the bound, 0.99354 of it for a two-voxel-wide pillar at 10 voxels per pitch.
- Solver against the square-array series (`tests/test_solver.py`): the series returns the matrix value at zero fraction and for equal conductivities, and its difference from the lower bound scales as f^5. At d/p = 0.5 the ratio kx / series falls from 1.0040 to 1.0021 to 1.0011 at 40, 80 and 160 voxels per pitch. At 40 voxels per pitch every sweep point up to 45 % copper lies between 0.1 % below and 1.0 % above the series.
- Convergence script (`tests/test_convergence_script.py`): the committed [convergence.txt](convergence.txt) has its full tables and its low-resolution rows are reproduced; the lattice sums match Godin's printed values; the Rayleigh reference reproduces Godin's f^12 series at low fraction and the printed hexagonal-lattice expansion of Andrianov and Mityushev, and is converged in truncation at the highest fraction.
- Polygon pillars (`tests/test_polygon_pillars.py`): `sides` of 2, 0, 2.5, 8.0 or `True` is rejected, and `sides=None` gives the circle's closed-form fraction and CAD volume, and the same voxel mask and tensor as a circle mask written out in the test. For 3, 4, 6 and 8 sides the CAD volume equals the closed form to 1e-9 relative and pillars plus underfill equal the block. The octagon's bounding box is `diameter_um * cos(pi / 8)` wide along both x and y, and for 3, 4, 5, 6 and 8 sides the solid's corners lie at angles (2k + 1)π / n on the circumscribed circle. The voxel fraction at 256 voxels per pitch is within 1 % of the CAD fraction. Orientation between CAD and voxels: every voxel centre between the inscribed and circumscribed circles (where a rotated polygon would differ) is classified the same by the voxelizer and by a point-in-solid query on the build123d prism, for 3, 6 and 8 sides, and the voxel mask's extent along x and y matches the solid's bounding box to one voxel; rotating either the CAD or the voxel polygon by π / n makes these tests fail. Physics for octagons: kz equals the parallel bound, kx equals ky to 1e-6, and at six diameters from 0.25 to 0.95 of the pitch kx lies between the two-dimensional Hashin-Shtrikman bounds with no allowance. The triangle's patch dependence and the hexagon's anisotropy are pinned.
- Cross-section helpers and drawing (`tests/test_cross_section_helpers.py`, `tests/test_render.py`): polygon vertices are the corners the voxelizer uses, octagon flats lie along x and y, `diameter_for_fraction` inverts the closed-form fraction, and chords and outlines agree with the point test.
- Capped bumps (`tests/test_capped_bumps.py`): segment order and extent, invalid stacks raise, the plain sampler is unchanged, CAD volumes and labels per material, voxel fractions against CAD per material and point-in-solid agreement, a segment thinner than a voxel raises; kz lies between the insulated-columns and isothermal-planes estimates (also with pads and high contrast), both reduce to the parallel bound for full-height pillars; a zero cap, a cap of copper conductivity and pads of pillar diameter all give the plain result; kz rises with height at fixed cap thickness and does not depend on height without a cap; kx lies between the all-solder and all-copper pillar values.
- Stack (`tests/test_stack.py`): silicon constant, labels and grid checks; the quarter cell equals the full cell; equal pillar and fill conductivity gives the series formula and zero silicon gives the layer result; the resolved resistance is never below the homogenized one; very conductive silicon approaches the homogenized value; the field agrees with the resistance and conserves flux; and grid refinement of the implied conductivity.
- Dataset (`tests/test_dataset.py`): records are deterministic apart from timings and hold inputs, outputs and references; a forced failure is recorded and the batch continues; the CSV round-trips every float; manifest counts match the table; the aligned sampler puts every boundary on a voxel face; one cell equals the full patch; the dead-input test detects overall scale as dead and diameter as live; the checker flags corrupted rows; identical voxel masks are grouped.
- Temperature field (`tests/test_conduction_field.py`): `conduction_field` gives a uniform block a temperature linear between the two boundary temperatures and uniform flux, gives stacked slabs the analytical piecewise-linear profile, and conserves flux through every cross-section; the conductivity from its boundary flux equals `effective_conductivity`.
- Notebook (`tests/test_notebook.py`, without running it): every code cell has been executed in order with no errors or stderr, the outputs are PNG images and plain text only, the file holds no absolute paths and stays under 3 MB.
- CAD joined to solver (`tests/test_layer_tensor.py`): for a sampled layer, `effective_tensor_for` gives kz equal to the parallel bound and kx equal to ky between the bounds, and the voxel bump fraction at 256 voxels per pitch is within 1 % of the fraction from the build123d solids.
- Sweep script (`tests/test_sweep_script.py`): the script uses the package's material constants rather than copies.

## 9. Sources at a glance

Every sampled range, material value and bound formula, from [sources.md](sources.md) and [materials.md](materials.md), which hold the quotes and caveats.

| Quantity | Value | Source | Source type |
|---|---|---|---|
| Pitch | 15 to 20 µm | Vinci research page on thermal and warpage analysis of 2.5D HBM packages, which says "micro-bump arrays (~15–20 µm pitch)". [link](https://www.getvinci.ai/research/deterministic-solver-accurate-thermal-and-warpage-analysis-at-manufacturing-resolution-for-advanced-2-5d-hbm-packages/) | vendor page |
| Diameter / pitch, lower end | 0.50 | De Vos et al. 2011, "High density 20μm pitch CuSn microbump process for high-end 3D applications", IEEE 61st ECTC, pp. 27 to 31. The abstract reports "10μm diameter bumps" at "20μm pitch". [doi:10.1109/ECTC.2011.5898486](https://doi.org/10.1109/ECTC.2011.5898486) ([record](https://imec-publications.be/handle/20.500.12860/18808)) | conference paper (IEEE ECTC) |
| Diameter / pitch, upper end | 0.60 | LaPedus 2019, "The Race To Next-Gen 2.5D/3D Packages", Semiconductor Engineering: "A 20µm pitch involves a 11 to 12µm pillar size with 8 to 9µm spacing." [link](https://semiengineering.com/the-race-to-next-gen) | trade press |
| Height / pitch | 1.0 to 1.1 | LaPedus 2021, "Scaling Bump Pitches In Advanced Packaging", Semiconductor Engineering, quoting Onto Innovation: "18μm pitch with 9μm diameter and 20μm tall" and "10μm pitch with 5μm diameter and 10μm tall". [link](https://semiengineering.com/scaling-bump-pitches-in-advanced-packaging). Caveat: these are as-plated pillar heights, not the bonded joint gap. | trade press |
| Rows, columns | 4 to 8 each | Illustrative, no source. | illustrative |
| Solder cap / layer height | 0.1 to 0.4 | Upper end: Hsiao, Trigg and Chai 2015, IEEE TCPMT 5(3), 314, [doi:10.1109/TCPMT.2015.2398416](https://doi.org/10.1109/TCPMT.2015.2398416), read in the [author manuscript](https://oar.a-star.edu.sg/storage/v/vdqy837gm2/failure-mechanism-for-fine-pitch-micro-bump-in-cusncu-system-during-current-stressing.pdf): a 12 µm tin layer on a 20 µm pillar, 0.375 of the stack, at 40 µm pitch. Lower end illustrative. | journal paper, read as author manuscript |
| Pad diameter, pad thickness | 1.0 to 1.3 pillar diameters, 1 to 2 µm | Illustrative, no source. | illustrative |
| Copper (pure) conductivity | 401 W/(m K) | [Engineering ToolBox, Metals, Metallic Elements and Alloys: Thermal Conductivities](https://www.engineeringtoolbox.com/thermal-conductivity-metals-d_858.html), row "Copper, pure", 0 °C | reference website, not peer-reviewed |
| Epoxy underfill conductivity | 0.5 W/(m K) | Representative value within 0.4 to 0.61 W/(m K). Liu and Yin 2013, YINCAE white paper: "silica filled underfill is normally known as 0.4-0.5W/mk". [link](https://www.smtnet.com/library/files/upload/WP112213.pdf). Henkel LOCTITE ECCOBOND FP4531 data sheet: "Thermal Conductivity, W/(m-K) 0.61". [link](https://datasheets.tdx.henkel.com/LOCTITE-ECCOBOND-FP4531-en_GL.pdf) | vendor white paper; vendor data sheet |
| Solder conductivity | 57.26 W/(m K) | NIST and Colorado School of Mines, [Database for Solder Properties, Release 4.0](https://www.msed.nist.gov/solder/NIST_LeadfreeSolder_v4.pdf), Table 2.2.2, Castin (Sn-2.5Ag-0.8Cu-0.5Sb). Contradicted by 33 W/(m K) for 96.5Sn/3.5Ag in an Indium Corporation [data sheet](https://conro.com/downloads/Manuals/Solder-Ribbon-and-Foil.pdf); see materials.md | government compilation; contradicting vendor data sheet |
| Silicon conductivity | 144 W/(m K) | Kremer et al. 2004, Solid State Commun. 131, 499, [doi:10.1016/j.ssc.2004.06.022](https://doi.org/10.1016/j.ssc.2004.06.022), fit for natural Si at 300 K, read in [arXiv:cond-mat/0407060](https://arxiv.org/abs/cond-mat/0407060) | journal paper; read in the preprint |
| Series and parallel (Wiener) bounds | eqs. (19) to (21) | Ferguson and Bazant 2012, J. Electrochem. Soc. 159, A1967. [doi:10.1149/2.048212jes](https://doi.org/10.1149/2.048212jes) ([arXiv:1204.2934](https://arxiv.org/abs/1204.2934), where the equations were read) | journal paper; equations read in the arXiv preprint |
| Hashin-Shtrikman bounds in d dimensions, used with d = 2 | eqs. (38) to (40) | Torquato and Chen 2018, Multifunct. Mater. 1, 015001. [doi:10.1088/2399-7532/aaca91](https://doi.org/10.1088/2399-7532/aaca91) ([arXiv:1808.02553](https://arxiv.org/abs/1808.02553), where the equations were read) | journal paper; equations read in the arXiv preprint |
| Square-array series, to f^12 | eq. (76) | Godin 2012, J. Math. Phys. 53, 063703. [doi:10.1063/1.4726213](https://doi.org/10.1063/1.4726213) ([arXiv:1201.1419](https://arxiv.org/abs/1201.1419), where the equation was read) | journal paper; equation read in the arXiv preprint |
| Exact square-array reference | eq. (2.19) | Andrianov and Mityushev 2017, "Exact and 'exact' formulae in the theory of composites", [arXiv:1708.02137](https://arxiv.org/abs/1708.02137) | preprint, not peer-reviewed |
