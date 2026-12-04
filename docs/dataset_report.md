# Dataset report: sampled bump layers and their conductivity tensors

This page reports one real run of the dataset tooling: 2000 layers from the plain sampler and 600 from the capped sampler, each solved for kx, ky and kz at 40 voxels per pitch, then checked by `scripts/check_dataset.py`. Every number below comes from that run, from `scripts/dataset_resolution.py`, or from the 20-row example in [`example_dataset/`](example_dataset/), whose `manifest.json` lists every column with its type and meaning.

## What a record is

`prochw.dataset.make_records(seeds, voxels_per_pitch, sampler)` returns one flat record per seed. A record holds the seed and sampler name; every sampled parameter (pitch, diameter, height, rows, cols, sides, cap thickness, pad diameter and thickness); dimensionless inputs (diameter / pitch, height / pitch, cap / height, pad diameter / pillar diameter and / pitch, pad thickness / height and / pitch); copper and solder volume fractions in closed form and as voxelized; the grid (voxels per pitch, voxel size, nx, ny, nz, voxel layers in the cap and in each pad, whether every segment boundary lies on a voxel face); kx, ky and kz in W/(m K); the analytic references for that sample; solver diagnostics; wall times; the package version and git commit.

The references are the parallel and harmonic means at the voxel fractions (Wiener bounds), the insulated-lines and isothermal-planes estimates along each of x, y and z (lower and upper bounds on the voxel grid, see `insulated_columns_estimate` and `isothermal_planes_estimate` in `src/prochw/solver.py`), and the two-dimensional Hashin-Shtrikman bounds on kx where they apply (two phases, z-invariant, in-plane isotropic: the plain set only). Where each output sits is recorded as kx / hs_lower, the position of kx and of kz between their lower and upper estimates (0 at the lower, 1 at the upper), kz / parallel mean and kz / kx.

The solver exposes neither CG iterations nor a residual without a change to its interface, so the record holds the solve method (sparse direct up to 40 000 unknowns, otherwise Jacobi-preconditioned CG with relative tolerance 1e-11, both from `solver._solve`), the number of unknowns, and for each drive direction the relative difference between the heat entering and leaving through the two driven faces, taken from `conduction_field`.

A failure in a sample (an exception in the sampler, the voxelizer or the solver) is caught, its class and message are recorded, the outputs are NaN, and the batch continues. The same seeds, resolution and sampler give identical records apart from the two timing fields; `tests/test_dataset.py` checks both.

### One cell instead of the patch

Each record solves one pitch cell. The patch has insulated side walls and fixed-temperature ends; when the pillar is mirror-symmetric about both cell axes (a circle, or a polygon with an even number of sides in this package's orientation), every cell face normal to the drive is isothermal and every face along it carries no flux, so the rows x cols patch is identical cells in series and in parallel. On the voxel grid this is exact as well, because the two voxels either side of a cell face are mirror images and their harmonic-mean conductance equals two half-cell conductances in series. For odd polygons the code solves the full patch. Both samplers draw circles, so rows and cols are recorded but cannot change any output; the direct test below confirms it to 3e-11.

## Samplers

- `plain`: `sample_params`, full-height copper pillars. Pitch 15 to 20 µm, diameter / pitch 0.50 to 0.60, height / pitch 1.0 to 1.1, rows and cols 4 to 8. Ranges and sources are those in `src/prochw/bumps.py` and [sources.md](sources.md), copied into each manifest.
- `capped`: `sample_capped_aligned_params`, new in `prochw.dataset`. It takes `sample_capped_params(seed)` (a solder cap of 0.1 to 0.4 of the height and two copper pads 1 to 2 µm thick and 1.0 to 1.3 pillar diameters wide) and moves the height, cap thickness and pad thickness to whole multiples of pitch / 40. The reason is in the next section. The move is at most half a unit, 0.19 to 0.25 µm; 93 of the 600 pads landed outside the illustrative 1 to 2 µm range (0.81 to 2.14 µm). The recorded parameters are the moved ones, which are the ones solved. `sample_capped_params` itself is unchanged and stays available as `capped_unaligned`.

## Resolution

![Relative change of kx and kz between successive resolutions](img/dataset_resolution.png)

`scripts/dataset_resolution.py` solves seeds 0 to 4 of each sampler on one cell at several resolutions. Changes are (finer - coarser) / finer.

| sampler | output | pair | median of the five, % | largest, % |
|---|---|---|---|---|
| plain | kx | 10 to 20 | 6.0 | 8.0 |
| plain | kx | 20 to 40 | 0.24 | 4.3 |
| plain | kx | 40 to 80 | 0.41 | 1.9 |
| plain | kz | 10 to 20 | 9.0 | 14.2 |
| plain | kz | 20 to 40 | 1.1 | 8.3 |
| plain | kz | 40 to 80 | 0.28 | 4.3 |
| capped, thicknesses as drawn | kz | each step of 20, 30, 40, 60, 80 | 1.9 to 5.4 | 12.7 (30 to 40) |
| capped, pitch / 20 grid | kz | 20 to 40 / 40 to 80 | 1.0 / 0.35 | 8.2 / 4.2 |
| capped, pitch / 40 grid (dataset) | kx | 40 to 80 | 0.17 | 1.6 |
| capped, pitch / 40 grid (dataset) | kz | 40 to 80 | 0.35 | 4.3 |

Two effects show. With the thicknesses as drawn, each cap and pad gains or loses up to one voxel layer from one resolution to the next, and kz moves up and down by up to 13 % between steps without settling (seed 1: 52.2, 53.0, 49.4, 52.8, 52.4 W/(m K) at 20, 30, 40, 60 and 80 voxels per pitch). Moving every thickness onto a grid shared by all resolutions removes that: with the pitch / 20 grid, three of the five seeds change kz by 0.18 to 1.01 % from 20 to 40, and four of the five by 0.46 % or less from 40 to 80.

The second effect is the stair-stepped circle. At 40 voxels per pitch the pillar is 20 to 24 voxels across, and the voxel copper fraction differs from the closed form by -4.3 to +3.1 % over the plain set (median 1.1 %). For full-height pillars kz is exactly the parallel mean of the voxel fractions, so kz inherits that error one for one; seed 3 is such a case in every series above (4.3 % from 40 to 80). The audit's 8 % change in kx between 10 and 20 voxels per pitch is reproduced here: 6.0 to 8.0 % on all five plain seeds.

The default is 40 voxels per pitch, with height, cap and pad on the pitch / 40 grid. It is a discretisation choice, and each manifest records it as one together with the measured 40 to 80 change: median 0.4 % (kx) and 0.3 % (kz) for plain, 0.17 % and 0.35 % for capped, largest 1.9 % and 4.3 %. The grid error does not fall at a clean first order ([convergence.txt](convergence.txt)), so the 40 to 80 change indicates the size of the error at 40 against the drawn geometry without bounding it. Against the voxel geometry, which is what each row's voxel fractions describe, the error is smaller: kz of the plain set equals the parallel mean of its voxel fractions exactly, and kx lies 0.25 to 0.78 % above the Hashin-Shtrikman lower bound. Resolving the 1 to 2 µm pads well enough for continuous thickness inputs would need 80 voxels per pitch or more, which took about 12 s per pair of solves against 0.5 s at 40 in the study; that is not affordable for hundreds of samples here, so the sampler is constrained instead.

## Which inputs matter

![Largest relative change in kx and kz when one sampled input moves to either end of its range](img/dataset_sensitivity.png)

For each sampled input, the first four successful samples of each set were re-solved with that input at each end of its range and everything else held, in the sampler's own coordinates. Rows and cols were re-solved as full patches at 10 voxels per pitch (8 x 8 cells at 40 per pitch would be 4.1 to 4.5 million unknowns); every other input on one cell at 40. "All lengths x 0.75 or 1.3" scales pitch and pad thickness together with every ratio held. An input is dead when no output changes by more than 1e-6.

| input | plain kx | plain kz | capped kx | capped kz |
|---|---|---|---|---|
| pitch | dead (2e-12) | dead (4e-14) | live, 1.5 % | live, 0.51 % |
| diameter / pitch | live, 17 % | live, 35 % | live, 18 % | live, 34 % |
| height / pitch | dead (5e-14) | dead (2e-14) | live, 0.52 % | live, 3.2 % |
| rows | dead (2e-11) | dead (7e-15) | dead (1e-11) | dead (2e-14) |
| cols | dead (3e-11) | dead (1e-14) | dead (2e-11) | dead (5e-14) |
| all lengths scaled | dead (4e-11) | dead (6e-13) | dead (2e-11) | dead (2e-12) |
| cap / height | not sampled | not sampled | live, 0.12 % | live, 103 % |
| pad diameter / pillar diameter | not sampled | not sampled | live, 7.5 % | live, 0.95 % |
| pad thickness | not sampled | not sampled | live, 2.9 % | live, 1.1 % |

ky behaves as kx in every row (the full table is in the checker output). Why each dead input is dead:

- Pitch, plain: conduction has no length scale, so at fixed ratios the voxel grid is the same and the conductivity is the same. In the capped set pitch is live only because the sampler draws the pad thickness in micrometres: changing pitch at fixed pad thickness changes pad thickness / pitch. Scaling every length together is dead in both sets.
- Height / pitch, plain: the pillars are z-invariant and the top and bottom are insulated for in-plane drive, so kx is a two-dimensional problem and kz is the parallel mean; neither depends on the height. With a cap and pads the layer is no longer z-invariant and height matters.
- Rows and cols, both: the periodic mirror argument above.

Rank correlation agrees: over the plain set diameter / pitch has Spearman 0.99 with kx, kz and kz / kx, and pitch, height / pitch, rows and cols lie between -0.02 and 0.02. Over the capped set kz is driven by cap / height (-0.90) and diameter / pitch (0.46), kx by diameter / pitch (0.87) and pad diameter / pillar diameter (0.45); rank correlation alone shows pitch, height / pitch and pad thickness near zero (-0.08 to 0.09) although the direct test shows them live at the 0.5 to 3 % level.

## Input coverage

![Histograms of sampled and derived inputs](img/dataset_coverage.png)

No sampled input is constant within a set. The checker flags the cap and pad columns and the solder fractions of the plain set as constant (zero) or absent, which is the plain sampler's definition. In the capped set the aligned lengths take few levels: height is 40 to 44 voxels (5 levels of height / pitch), each pad is 2 to 5 voxels (76, 247, 224 and 53 samples), the cap is 5 to 17 voxels (13 levels), giving 61 distinct values of cap / height and 20 of pad thickness / height. Pitch, diameter / pitch and pad diameter / pillar diameter are continuous draws.

## Output validity

All 2600 samples lie inside every bound, with no NaN or non-positive value: 0 violations. The checks are the Wiener bounds for each output, the insulated-lines and isothermal-planes estimates for each output (no allowance beyond 1e-6 for the CG tolerance), kx equal to ky within 1e-6 (circles), and, for the plain set, kx above the Hashin-Shtrikman lower bound less 0.65 %, the largest shortfall `tests/test_solver.py` records over all circle masks (at 10 voxels per pitch; 0.04 % at 40), and below the upper bound. Over the plain set kx / hs_lower is 1.0025 to 1.0078 and kz / parallel mean is 1.000000. Over the capped set kz sits 0.25 to 0.60 of the way from the insulated-columns estimate to the isothermal-planes estimate, and kz / parallel mean is 0.38 to 0.66. The largest |kx - ky| / kx is 1.6e-13 and the largest heat-in versus heat-out difference is 6.8e-11 (plain) and 7.1e-10 (capped).

## Outputs and outliers

![Distributions of kx, kz and kz / kx, fits against copper fraction, and time per sample](img/dataset_outputs.png)

The plain set has kx 0.75 to 0.89 W/(m K), kz 80 to 113 W/(m K) and kz / kx 106 to 126. The capped set has kz 24 to 69 W/(m K) and kz / kx 31 to 73: the solder cap in series cuts kz to 0.38 to 0.66 of the parallel mean, while wide copper pads raise kx to as much as 1.05 W/(m K). A quadratic fit of kx and of kz against voxel copper fraction flags samples more than 5 robust standard deviations (1.4826 times the median absolute deviation) from it: 0 in either set. The plain residuals are 0.001 W/(m K) for kx and round-off for kz; the capped residuals are 0.038 and 3.2 W/(m K), because copper fraction alone does not determine a capped layer.

## Duplicates, failures and timing

No two seeds gave identical parameters and no seed was reused, in either set. No sample failed. Distinct solved geometries are a different matter: the 2000 plain samples hold 14 distinct copper masks at 40 voxels per pitch, and kx and kz take exactly 14 distinct values (within one mask they agree to 6e-11). The capped set has 597 distinct geometries among 600.

| set | samples | wall time | workers | samples per minute | time per sample, one worker: median, 90th percentile, max |
|---|---|---|---|---|---|
| plain | 2000 | 447 s | 6 | 268 | 0.72, 2.88, 3.83 s |
| capped | 600 | 255 s | 6 | 141 | 2.85, 3.38, 4.47 s |

The machine was shared with other jobs (1-minute load average 5 to 13 on 10 cores during the work), so these times are upper bounds; the 20-row capped example, run later on a quieter machine, took 0.26 s per sample. Every sample in both sets used the same CG path with 64 000 to 70 400 unknowns, so the plain set's second group of samples near 3 s is most likely machine load, which was not confirmed. Generation (sampling, voxelizing and evaluating the references) takes 3 to 5 ms of each sample; the three solves take the rest.

## STEP export

`scripts/make_dataset.py --step` writes one STEP file per sample: the full rows x cols patch built by `generate_bump_layer`, as an assembly with one child per material named `copper`, `solder` and `underfill`, each with a colour. `build123d.export_step` (0.13.0) keeps labels and colours through the XCAF document. Reading a file back with `import_step` returns the three children with their names; the colour comes back on `underfill` but not on the `copper` and `solder` groups, although all three `COLOUR_RGB` entries are in the file. The model is in micrometres, so the export passes `unit=Unit.MC`: the file declares millimetres and the writer converts (a 92.58 µm patch is 0.09258 in the file). With the default `Unit.MM` every length would be 1000 times too large. A fixed header timestamp keeps the files reproducible; the header holds no user or machine name. Over the 20 example samples the files are 0.54 to 2.15 MB, 1.14 MB on average, and building the CAD took 0.03 to 0.11 s and writing 0.02 to 0.07 s per sample; an earlier run under load took 1.0 s and 0.6 s. STEP files are not committed.

## What this dataset is and is not good for

The plain set has one effective degree of freedom, diameter / pitch, and at 40 voxels per pitch it is further reduced to 14 distinct output values. It can test that a model learns kz as the parallel mean and kx as a near-Hashin-Shtrikman function of copper fraction, and that it ignores pitch, height, rows and cols. It cannot teach anything else, and a model trained on it will see a staircase in diameter / pitch, which the voxel copper fraction column resolves.

The capped set has five dimensionless degrees of freedom: diameter / pitch, height / pitch, cap / height, pad diameter / pillar diameter and pad thickness / pitch (equivalently / height). Pitch enters only through pad thickness / pitch, so a model should be given the ratios rather than pitch and pad thickness in micrometres. Height, cap and pad thickness are quantised to 5, 13 and 4 voxel counts, so the set covers them at a few levels each, not continuously. Its outputs carry a discretisation error of about 0.2 to 0.4 % typically and up to about 4 % in kz where the stair-stepped circle is worst; the voxel fractions in each row describe the geometry actually solved.

Neither set is good for rows, columns or absolute size, because the generator gives them no way to act. For rows and columns to matter, the generator would need something that breaks the periodic mirror symmetry of the patch: an underfill margin or fillet around the array, a heat-transfer or fixed-temperature condition on the patch sides, missing or misplaced bumps, bumps that differ from one another, or a pillar cross-section without the two mirror planes (odd polygons, which the solver already handles by solving the full patch). For absolute scale to matter, it would need a physical length: an interface or contact resistance between bump and underfill or at the pad (a resistance per area divided by a conductivity is a length), an intermetallic or seed layer of fixed thickness, or size-dependent conductivity of thin layers. None of these is implemented.

## How to reproduce

```sh
uv run python scripts/dataset_resolution.py                                # study and docs/img/dataset_resolution.png, about a minute on a quiet machine
uv run python scripts/make_dataset.py --n 2000 --out out/plain --plain     # 447 s here
uv run python scripts/make_dataset.py --n 600 --out out/capped --capped    # 255 s here
uv run python scripts/check_dataset.py out/plain out/capped --fig-dir docs/img
uv run python scripts/make_dataset.py --n 20 --out out/example --capped --step
```

Outputs go under `out/`, which git ignores. CSV is the only table format: Parquet would need pyarrow or fastparquet, and the CSV holds every float exactly (Python `repr`), which `tests/test_dataset.py` checks by round trip.
