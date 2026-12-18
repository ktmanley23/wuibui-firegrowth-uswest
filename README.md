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

## Scope

The archived input tables are the basis for reproducing the statistical analyses. The original WUI/vegetation/weather/terrain preprocessing requires the original source products and provenance documented in the supplement. See the data README for how to rerun spatial matching with independently obtained source products. 

## Licensing

The MIT license applies to the original project software. Third-party source data and derived inputs are subject to their applicable source terms; see the data README.
