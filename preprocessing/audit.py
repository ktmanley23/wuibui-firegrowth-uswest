"""Verify stored BUI and geometry semantics against original spatial inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from shapely.ops import unary_union
from .inputs import ROOT, load_inputs
from .spatial import EPOCHS, extract_bui


def geometry_check(g):
    """Compare each day's geometry with prior union and recorded daily area."""
    g = g.to_crs(5070).sort_values(['id', 'date'])
    rows = []
    for fire, days in g.groupby('id'):
        previous = None
        for r in days.itertuples():
            geom = r.geometry
            if not geom.is_valid:
                geom = geom.buffer(0)
            area = geom.area / 1000000.0
            overlap = geom.intersection(previous).area / 1000000.0 if previous is not None else 0.0
            rows.append(dict(
                id=fire,
                did=r.did,
                date=str(r.date),
                geometry_km2=area,
                recorded_growth_km2=r.dy_ar_km2,
                recorded_final_km2=r.tot_ar_km2,
                overlap_prior_km2=overlap,
                overlap_fraction=overlap / area if area else np.nan,
                first_day=previous is None
            ))
            previous = geom if previous is None else unary_union([previous, geom])
    return pd.DataFrame(rows)


def compare(stored, computed):
    d = pd.DataFrame({'stored': stored, 'computed': computed})
    d['difference'] = d.computed - d.stored
    valid = d.dropna()
    pos = valid[valid.stored > 0]
    ratios = pos.computed / pos.stored
    return dict(
        n=len(d),
        valid=len(valid),
        positive_saved=len(pos),
        missing_recomputed=int(d.computed.isna().sum()),
        match_fraction=float(np.isclose(valid.stored, valid.computed, rtol=1e-05, atol=0.01).mean()),
        positive_match_fraction=float(np.isclose(pos.stored, pos.computed, rtol=1e-05, atol=0.01).mean()),
        median_ratio=float(ratios.median()),
        mean_absolute_difference=float(valid.difference.abs().mean())
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, default=ROOT / 'data' / 'local_inputs.json')
    p.add_argument('--sample-fires', type=int, default=100)
    p.add_argument('--sample-days', type=int, default=1000)
    p.add_argument('--out', type=Path, default=ROOT / 'results' / 'spatial_audit')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    paths = load_inputs(a.inputs)
    report = {}
    rasters = {y: paths[f'bui_{y}'] for y in EPOCHS}
    report['rasters'] = {}
    for y, path in rasters.items():
        with rasterio.open(path) as r:
            report['rasters'][y] = dict(
                crs=str(r.crs),
                resolution=list(r.res),
                nodata=r.nodata,
                units=list(r.units),
                tags=r.tags(),
                band_tags=r.tags(1)
            )
    g = gpd.read_file(paths['daily_bui'], columns=['id', 'did', 'date', 'dy_ar_km2', 'tot_ar_km2', 'bui_sum'])
    if g.did.duplicated().any():
        raise ValueError('Duplicate daily polygon identifier')
    g['date'] = pd.to_datetime(g.date, format='mixed', errors='raise')
    # Balanced sample deliberately includes positive values, where unit/raster tests matter.
    samples = []
    for group in [g[g.bui_sum > 0], g[g.bui_sum == 0]]:
        if len(group):
            samples.append(group.sample(min(a.sample_days // 2, len(group)), random_state=42))
    s = pd.concat(samples).reset_index(drop=True)
    for touched in [False, True]:
        b = extract_bui(s, s.date.dt.year, rasters, touched)
        col = f"recomputed_{('all_touched' if touched else 'center')}"
        s[col] = b.bui_sum
        report[col] = compare(s.bui_sum, s[col])
    s.drop(columns='geometry').to_csv(a.out / 'bui_reextraction.csv', index=False)
    ids = g.id.drop_duplicates().sample(min(a.sample_fires, g.id.nunique()), random_state=42)
    z = geometry_check(g[g.id.isin(ids)])
    z.to_csv(a.out / 'geometry_check.csv', index=False)
    later = z[~z.first_day]
    valid = z[z.recorded_growth_km2 > 0]
    report['geometry'] = dict(
        fires=int(z.id.nunique()),
        days=len(z),
        median_geometry_to_growth_ratio=float((valid.geometry_km2 / valid.recorded_growth_km2).median()),
        median_prior_overlap_fraction=float(later.overlap_fraction.median()),
        fraction_later_days_under_1pct_overlap=float(later.overlap_fraction.lt(0.01).mean())
    )
    c = pd.read_csv(paths['confounders_bui'], usecols=['did', 'bui_sum'])
    j = c.merge(
        g[['did', 'bui_sum']],
        on='did',
        how='left',
        validate='one_to_one',
        suffixes=('_csv', '_shp'),
        indicator=True
    )
    report['csv_to_shape'] = compare(j.bui_sum_csv, j.bui_sum_shp)
    report['csv_to_shape']['unmatched'] = int(j._merge.ne('both').sum())
    (a.out / 'audit.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
    print(json.dumps(report, indent=2, default=str))

if __name__ == '__main__':
    main()
