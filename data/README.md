# Analysis inputs and provenance

## Archived inputs

- `COMPLETE_daily_fired_confounders_with_bui.zip`: weather-enriched daily fire observations through December 2024 (131,427 rows).
- `fired_uswest_daily_with_bui.zip`: full daily mapped fire history (131,627 observations).
- `reproduction/event_attributes.csv.gz`: event-level exposure and WUI classification attributes used in the descriptive analyses.
- `reproduction/event_centroids.gpkg`: projected centroids of original event perimeters; includes event year and maximum growth. Centroids are derived from the same geometry used in the maps.
- `reproduction/largest_daily_centroids.gpkg`: coordinates of mapped maximum-growth polygons for the fitted fires, taken from the saved geographic plot inputs.
- `reproduction/tl_2023_us_state.zip`: Census TIGER/Line 2023 state boundaries.
- `reproduction/map_inputs.json`: relative paths to the portable figure inputs. These are point geometries, not substitute fire perimeters for spatial rematching.
- `reproduction/fired_speed_matches.csv.gz`: final reciprocal daily crosswalk for the developmental S5/T11 FIRED vector delivery, with matching flags, prior-date links and the supplied speed measurement. `match_source.json` records the source delivery and checks; it is not the raw CONUS vector dataset. The alternative-outcome estimates use the saved values as supplied, without additional duration normalization; the units must be confirmed with the data provider.
- `reproduction/mtbs_selected_matches.csv.gz` and `reproduction/feds_daily_agreement.csv.gz`: observation-level matches required to reproduce the date-agreement summaries for Table S8 and Figure S11, using the original matching rules.
- `reproduction/fig_s1_daily.gpkg`: daily geometries and original WUI fractions for the four case-study fires (FIRED IDs 6259, 878, 49101, 2483). The original notebook polygons were matched by fire ID and calendar date to the full daily archive and checked against daily IDs, growth and BUI. The four original WUI raster classes are used without splitting forest and shrub because separate vegetation cover values are not available for every case in the source shape. No satellite basemap is needed. The renderer uses positive BUI for the first descriptive encounter, not the primary model threshold.
- `manifest.csv`: relative file paths, byte sizes and SHA-256 checksums of the archived data inputs.

The historical BUI values in these archives are converted once from ft² to m² (0.09290304), consistent with the original analysis. The primary fire-day cohort and controls are reconstructed in `src/data.py`.

## Source products and raw preprocessing

- FIRED: [FIREDpy](https://github.com/earthlab/firedpy), MODIS burned-area product; spatial/temporal delineation 5 pixels and 11 days.
- Global WUI: [SILVIS Lab global WUI](https://silvis.forest.wisc.edu/globalwui/), 10-m 2020 map.
- HISDAC-US: [Version II built-up intensity](https://doi.org/10.7910/DVN/CSLOJP), 250-m grid, epochs 2000, 2005, 2010, 2015 and 2020.
- Weather: [Open-Meteo historical weather API](https://open-meteo.com/), as described in the supplementary methods.
- Vegetation: [Copernicus Global Land Cover](https://doi.org/10.2909/C6377C6E-76CC-4D03-8330-628A03693042).
- Terrain: [LANDFIRE](https://landfire.gov/) 2020.
- MTBS: [Monitoring Trends in Burn Severity](https://doi.org/10.5066/P9IED7RZ), version 12.
- FEDS/VIIRS: [Fire Event Data Suite Western US Archive](https://doi.org/10.5281/zenodo.15261836), version 1.0.0.
- State boundaries: [2023 TIGER/Line state boundaries](https://www2.census.gov/geo/tiger/TIGER2023/STATE/tl_2023_us_state.zip).

For source-data rebuilding, recreate the local input configuration using `python -m preprocessing.inputs --help` or by providing a local JSON mapping of the named datasets to paths. Do not commit that local manifest.

The original BUI extraction was checked against 131,627 daily polygons and 34,579 event polygons. The raw-data reconstruction scripts are included for exposure extraction and audits; environmental preprocessing has not been independently reconstructed in full. Use the original perimeters, not the released map centroids, for the following optional source-level workflows:

```sh
python -m preprocessing.audit --sample-fires 100 --sample-days 1000
python -m preprocessing.rebuild --kind daily
python -m preprocessing.rebuild --kind event
python -m preprocessing.validation
python match_fired_speed.py /path/to/fired_outputs_conus_2000-2025_s05_t11_daily.gpkg --match-only --out results/raw_vector_check
```

The raw FIRED developmental vector generation functionality is not part of the public FIREDpy release. The archived crosswalk contains the inputs needed to refit the alternative outcome, conditional on the spatial matching. Release of derived data is contingent on applicable source-data terms and provider permission.

To rebuild the portable S1 input from the original daily shapefile:

```sh
python -m src.case_study --extract-from /path/to/COMPLETE_fire_weather_wui_vegetation_topography_with_bui_days.shp --input /path/to/new_fig_s1_daily.gpkg
```
