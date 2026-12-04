# Material conductivities

Values used by `src/prochw/solver.py` (`K_COPPER`, `K_UNDERFILL`) and `scripts/sweep.py`.

| Material | k | Unit | Source | Source type |
|---|---|---|---|---|
| Copper (pure) | 401 | W/(m K) | [Engineering ToolBox, Metals, Metallic Elements and Alloys: Thermal Conductivities](https://www.engineeringtoolbox.com/thermal-conductivity-metals-d_858.html), row "Copper, pure", 0 °C | reference website, not peer-reviewed |
| Epoxy underfill | 0.5 | W/(m K) | illustrative, no source | illustrative |

The copper value was read on the linked page (the same table gives 413 W/(m K) at -73 °C and 392 W/(m K) at 127 °C, and 390 W/(m K) for electrolytic ETP copper at 0 to 25 °C).

The underfill value is a round illustrative number. Search results pointed to vendor datasheets listing about 0.5 W/(m K) for unfilled-type flip-chip underfills (for example Parker LORD CoolTherm ME-531), but those pages returned HTTP 403 when fetched, so the number could not be confirmed on the source and is not presented as sourced.
