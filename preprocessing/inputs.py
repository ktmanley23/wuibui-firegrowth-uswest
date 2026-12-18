"""Locate existing project inputs without copying large files or changing originals."""
import argparse
from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[1]
# Paths relative to the original project, not to a particular computer.
FILES = {
    'daily_raw': 'Fired_Data/fired_uswest_2000_2025_daily.shp',
    'event_raw': 'Fired_Data/fired_uswest_2000_to_2025_events.shp',
    'daily_wui': 'Final_Shapefiles/fired_uswest_daily_with_wui_SIMPLE.shp',
    'event_wui': 'Fired_Data/fired_uswest_2000_to_2025_events_with_wui.shp',
    'daily_bui': 'Final_Shapefiles/fired_uswest_daily_with_bui.shp',
    'event_bui': 'Final_Shapefiles/fired_uswest_events_with_bui.shp',
    'event_csv': 'Final_Shapefiles/fired_events_with_bui_for_ipw.csv',
    'confounders': 'wui_weather_confounders/COMPLETE_daily_fired_confounders_final.csv',
    'confounders_bui': 'wui_weather_confounders/COMPLETE_daily_fired_confounders_with_bui.csv',
    'daily_validation': 'wui_weather_confounders/COMPLETE_fire_weather_wui_vegetation_topography_with_bui_days.shp',
    'weather': 'wui_weather_confounders/complete_daily_fire_weather.csv',
    'fire_effects': 'Shapefiles_for_ArcGIS/fire_level_bui_effects.gpkg',
    'wui': 'WUI_Raster/WUI_merged.tif',
    'region': 'USWest_Data/USWest_AOI_Final.shp',
    **{f'bui_{y}': f'BUI/{y}_BUI.tif' for y in range(2000, 2021, 5)},
    **{f'feds_{y}': f'FEDS/feds_western_us_{y}_pixels.csv' for y in range(2012, 2022)},
}


def load_inputs(path=ROOT / 'data' / 'local_inputs.json'):
    return {k: Path(v) for k, v in json.loads(Path(path).read_text()).items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--mtbs', type=Path)
    p.add_argument('--vegetation', type=Path, help='Directory with grass_2019.tif, shrub_2019.tif, tree_2019.tif')
    p.add_argument('--topography', type=Path, help='Root containing LANDFIRE elevation, slope and aspect rasters')
    p.add_argument('--out', type=Path, default=ROOT / 'data' / 'local_inputs.json')
    args = p.parse_args()
    paths = {k: args.project.expanduser() / v for k, v in FILES.items()}
    if args.mtbs:
        paths['mtbs'] = args.mtbs.expanduser()
    if args.vegetation:
        paths.update({k: args.vegetation.expanduser() / f'{k}_2019.tif' for k in ['grass', 'shrub', 'tree']})
    if args.topography:
        for k, name in [
            ('elevation', 'LC20_Elev_220.tif'),
            ('slope', 'LC20_SlpD_220.tif'),
            ('aspect', 'LC20_Asp_220.tif')
        ]:
            hits = list(args.topography.expanduser().rglob(name))
            if len(hits) == 1:
                paths[k] = hits[0]
            else:
                print(f'{k}: expected one {name}; found {len(hits)}')
    found = {}
    for k, v in paths.items():
        parts = [v] + ([v.with_suffix(s) for s in ('.dbf', '.shx', '.prj')] if v.suffix == '.shp' else [])
        if all((f.is_file() and f.stat().st_size > 2 for f in parts)):
            found[k] = str(v.resolve())
            print(f'OK      {k}: {v.name}')
        else:
            print(f'MISSING {k}: {v}')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(found, indent=2) + '\n')
    print(f'\n{len(found)}/{len(paths)} inputs located; wrote {args.out}. Keep this machine-specific file out of Git.')

if __name__ == '__main__':
    main()
