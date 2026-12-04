# proceduralHardwareCAD

A toy, laptop-scale generator of chip-package interconnect geometry written with [build123d](https://build123d.readthedocs.io/en/latest/). Given a seed, it draws a parameter set and builds a micro-bump layer patch: a square grid of cylindrical bumps running through a rectangular block of underfill, both as CAD solids in micrometres. Pitch is drawn from 15 to 20 µm, bump diameter from 0.50 to 0.60 of the pitch, bump height from 1.0 to 1.1 of the pitch, and the grid from 4 to 8 rows and columns. Where each range comes from, with links and caveats, is in [docs/sources.md](docs/sources.md); the row and column range is illustrative and has no source.

![Twelve generated patches, seeds 0 to 11](docs/img/gallery.png)

![Close-up of the patch from seed 0](docs/img/closeup.png)

Both images are produced from fixed seeds by `scripts/render_gallery.py`.

## Running it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

```sh
uv sync
uv run pytest -q                            # tests
uv run python scripts/render_gallery.py     # writes docs/img/gallery.png and docs/img/closeup.png
```

## Status

Only the bump-layer generator and its pictures are finished. The conduction solver is still in progress and the dataset is not built yet.

## License

MIT, see [LICENSE](LICENSE).
