# Wildfires Grow Faster through Developed Landscapes

Reproducibility code and analysis-ready data for the manuscript by Manley et al. The statistical analyses compare daily wildfire growth with and without building exposure, using inverse-probability weighting and fire fixed effects, and generalized propensity scores for continuous building exposure. All fitted models use the original study inputs. The observational design does not resolve within-day causal ordering.

## Reproduce

Clone or download the archived release and run from its root:

```sh
conda env create -f environment.yml
conda activate wui-revision
python -m pytest -q tests
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u reproduce.py
```

If the environment already exists, activate it rather than recreating it. The full run refits the primary analysis (200 fire-cluster bootstrap draws), statistical robustness analyses (500 within-fire permutations), geographic comparisons, alternative propagation outcome, and generated supplementary Tables S1–S8. It re-aggregates the archived MTBS/FEDS match observations. It writes to `results/` (ignored by Git). Run in a fresh checkout; the wrapper will not overwrite an existing nonempty results directory.

To redraw from archived fitted results instead of refitting:

```sh
python reproduce.py --figures-only
```

Do not run both modes in the same nonempty results directory. The figures in `publication/figures/` are the frozen release artwork. Figures 1 and 2 use the manuscript's embedded artwork; the supplied portable Python plotter reproduces their descriptive data with a different layout and basemap. Other regenerated plots can vary slightly across platforms and fonts. The table generator provides numerical tables with its own layout/captions, not the typeset supplementary document.

## Repository structure

| Path | Contents |
| --- | --- |
| `data/` | Analysis-ready daily archives, derived map geometry and observation-level validation inputs; see the data README and checksums |
| `run.py`, `robustness.py` | Primary analyses and statistical sensitivity analyses |
| `figure5.py` | Fire-specific contrasts and geographic shifts (Figures 5 and S14) |
| `fired_speed_supplement.py` | Alternative FIRED-derived propagation outcome (Figure S13) |
| `match_fired_speed.py` | Original spatial crosswalk construction |
| `supplement_tables.py` | Numerical assembly of Tables S1–S8 |
| `src/case_study.py` | Daily progression and building exposure for four descriptive fires (Figure S1) |
| `src/`, `preprocessing/` | Shared methods, figure routines and spatial preprocessing |
| `tests/` | Implementation tests |
| `publication/` | Frozen final figure PDFs and supporting output CSVs (one copy of each published result set) |

The main analysis uses a building-overlap threshold of 100 m², daily burned area capped at the 99.5th percentile of the full weather-enriched archive, and calendar-day weather history. The dose-response analysis uses positive building exposure up to its pooled 95th percentile. Individual-fire geographic estimates and changes over time are descriptive comparisons; the alternative outcome is derived from the same satellite burn product rather than independent ground truth.

## Individual steps

```sh
python run.py
python robustness.py
python -m src.descriptive_figures --stage all --inputs data/reproduction/map_inputs.json --states data/reproduction/tl_2023_us_state.zip
python figure5.py --inputs data/reproduction/map_inputs.json --states data/reproduction/tl_2023_us_state.zip
python fired_speed_supplement.py --matches data/reproduction/fired_speed_matches.csv.gz
python supplement_tables.py
python -m src.case_study
```

Use the full wrapper for the date summary and centralized outputs. The S13 crosswalk is specifically the final S5/T11 delivery, not the superseded S11/T5 analysis. The vector-generation functionality remains developmental; the released analysis uses the archived matched values. The raw-input recreation workflow is documented in the data README. No access to a personal directory is required for refitting from the archived analysis-ready inputs.

## Scope

The archived input tables are the basis for reproducing the statistical analyses, not a claim that every historical raw-input processing step can be rerun automatically. The original WUI/vegetation/weather/terrain preprocessing requires the original source products and provenance documented in the supplement. See the data README for how to rerun spatial matching with independently obtained source products. Figure S1 is regenerated from the archived matched daily polygons for four descriptive case studies; no basemap or network access is required. The material-stock calculation should be accompanied by the contributor's original analysis data and method before the final release.

## Licensing

The MIT license applies to the original project software. Third-party source data and derived inputs are subject to their applicable source terms; see the data README.
