"""Independent event-start (MTBS) and mapped daily-date (VIIRS/FEDS) checks."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
from .inputs import ROOT, load_inputs


def clean(g):
    g = g[g.geometry.notna() & ~g.geometry.is_empty].to_crs(5070).copy()
    bad = ~g.geometry.is_valid
    g.loc[bad, 'geometry'] = g.loc[bad, 'geometry'].buffer(0)
    return g[~g.geometry.is_empty & g.geometry.is_valid].reset_index(drop=True)


def date(s):
    return pd.to_datetime(s, format='mixed', errors='coerce', utc=True).dt.tz_localize(None).dt.normalize()


def summary(s, label):
    s = s.dropna()
    a = s.abs()
    return dict(
        label=label,
        n=len(s),
        median_signed=s.median(),
        median_absolute=a.median(),
        mean_absolute=a.mean(),
        **{f'within_{i}_days': a.le(i).mean() for i in [0, 1, 2, 3, 7]}
    )


def mtbs_check(g, ref, out, agreement):
    """Spatial matches with broad time gate, mutual best IoU and ambiguity check."""
    events = g[['id', 'ig_date', 'geometry']].dissolve('id', aggfunc='min', as_index=False)
    events = clean(events)
    events['fired_start'] = date(events.ig_date)
    m = clean(gpd.read_file(ref))
    lookup = {c.lower(): c for c in m}
    m['mtbs_start'] = date(m[lookup['ig_date']])
    m['ref_id'] = np.arange(len(m))
    m = m[['ref_id', 'mtbs_start', 'geometry']]
    pairs = gpd.sjoin(
        events[['id', 'fired_start', 'geometry']],
        m,
        how='inner',
        predicate='intersects'
    ).reset_index(drop=True)
    pairs['offset'] = (pairs.fired_start - pairs.mtbs_start).dt.days
    pairs = pairs[pairs.offset.abs().le(90)].copy()
    right = gpd.GeoSeries(m.geometry.iloc[pairs.index_right].to_numpy(), index=pairs.index, crs=5070)
    inter = pairs.geometry.intersection(right).area
    pairs['iou'] = inter / (pairs.geometry.area + right.area - inter)
    pairs['overlap_smaller'] = inter / np.minimum(pairs.geometry.area, right.area)
    pairs = pairs[pairs.overlap_smaller >= 0.05].drop(columns='geometry').sort_values(['iou', 'id', 'ref_id'], ascending=[False, True, True])
    pairs.to_csv(out / 'mtbs_candidate_matches.csv', index=False)
    summaries = []
    selected = []
    for cutoff in [0.1, 0.25, 0.5]:
        x = pairs[pairs.iou >= cutoff].copy()
        best = x.drop_duplicates('id').merge(x.drop_duplicates('ref_id')[['id', 'ref_id']], on=['id', 'ref_id'])
        # Runner-up margin calculated over all eligible spatial candidates, not only after thresholding.
        second_fire = pairs.groupby('id').iou.agg(lambda a: a.iloc[1] if len(a) > 1 else 0.0)
        second_ref = pairs.groupby('ref_id').iou.agg(lambda a: a.iloc[1] if len(a) > 1 else 0.0)
        best = best[(best.iou - best.id.map(second_fire) >= 0.1) & (best.iou - best.ref_id.map(second_ref) >= 0.1)].copy()
        best['iou_cutoff'] = cutoff
        best['agreement_fire'] = best.id.isin(agreement)
        selected.append(best)
        for name, sub in [('all', best), ('agreement', best[best.agreement_fire])]:
            summaries.append(summary(sub.offset, f'MTBS IoU≥{cutoff:g}, {name}'))
    pd.concat(selected).to_csv(out / 'mtbs_selected_matches.csv', index=False)
    return summaries


def feds_check(g, paths, out, distance_m, agreement, years):
    """Within-year spatial nearest matching; exact-distance ties excluded in primary summaries."""
    rows = []
    days = []
    yearly = []
    peaks = []
    g['major_growth'] = g.groupby('id').dy_ar_km2.rank(pct=True).ge(0.8) & g.dy_ar_km2.ge(1)
    for y in years:
        poly = g[g.date.dt.year.eq(y)][[
            'id',
            'did',
            'date',
            'dy_ar_km2',
            'major_growth',
            'geometry'
        ]].reset_index(drop=True)
        if poly.empty:
            continue
        f = pd.read_csv(paths[f'feds_{y}'], usecols=lambda c: c in ['Lat', 'Lon', 'datetime', 'in_fline', 'fid'])
        f['feds_date'] = date(f.datetime)
        f = f.dropna(subset=['feds_date', 'Lat', 'Lon'])
        f = f[f.Lat.between(-90, 90) & f.Lon.between(-180, 180)].reset_index(drop=True)
        f['pixel_id'] = np.arange(len(f))
        f['fireline'] = f.get('in_fline', pd.Series(False, index=f.index)).astype(str).str.lower().eq('true')
        p = gpd.GeoDataFrame(
            f[['pixel_id', 'feds_date', 'fireline']],
            geometry=gpd.points_from_xy(f.Lon, f.Lat),
            crs=4326
        ).to_crs(5070)
        matches = gpd.sjoin_nearest(
            p,
            poly,
            how='inner',
            max_distance=distance_m,
            distance_col='distance_m'
        ).reset_index(drop=True)
        counts = matches.groupby('pixel_id').size()
        ambiguous = counts.gt(1)
        matches = matches[matches.pixel_id.map(counts).eq(1)].drop(columns=['geometry', 'index_right']).copy()
        matches['offset'] = (matches.feds_date - matches.date).dt.days
        matches['year'] = y
        matches['agreement_fire'] = matches.id.isin(agreement)
        matches.to_csv(out / f'feds_matches_{y}.csv.gz', index=False, compression='gzip')
        yearly.append(dict(
            year=y,
            points=len(f),
            any_match=len(counts),
            ambiguous_nearest=int(ambiguous.sum()),
            unique_matches=len(matches)
        ))
        for name, sub in [
            ('all', matches),
            ('agreement', matches[matches.agreement_fire]),
            ('fireline', matches[matches.fireline])
        ]:
            rows.append(dict(year=y, **summary(sub.offset, f'FEDS points, {name}')))
        # Mode date is descriptive, not a true burn-date observation. Explicitly flag mode ties.
        modes = matches.groupby('did').feds_date.agg(lambda s: s.mode().iloc[0] if len(s.mode()) == 1 else pd.NaT).rename('mode_feds_date')
        d = poly.drop(columns='geometry').merge(modes, on='did', how='left')
        d['offset'] = (d.mode_feds_date - d.date).dt.days
        d['agreement_fire'] = d.id.isin(agreement)
        days.append(d)
        # Peak-day agreement and lag correlations (calendar-day counts of matched detections).
        poly_groups = poly.groupby('id')
        for fire, sub in matches.groupby('id'):
            q = poly_groups.get_group(fire)
            start = min(q.date.min(), sub.feds_date.min())
            end = max(q.date.max(), sub.feds_date.max())
            idx = pd.date_range(start, end)
            growth = q.groupby('date').dy_ar_km2.sum().reindex(idx, fill_value=0)
            pixels = sub.groupby('feds_date').size().reindex(idx, fill_value=0)
            if len(idx) < 3 or growth.max() <= 0:
                continue
            corr = {lag: growth.corr(pixels.shift(-lag)) for lag in range(-5, 6)}
            valid = {k: v for k, v in corr.items() if np.isfinite(v)}
            peaks.append(dict(
                year=y,
                id=fire,
                peak_offset=(pixels.idxmax() - growth.idxmax()).days,
                zero_lag_correlation=corr[0],
                best_lag=max(valid, key=valid.get) if valid else np.nan,
                **{f'corr_{k:+d}': v for k, v in corr.items()}
            ))
    d = pd.concat(days, ignore_index=True)
    d.to_csv(out / 'feds_daily_agreement.csv', index=False)
    pd.DataFrame(yearly).to_csv(out / 'feds_coverage.csv', index=False)
    pd.DataFrame(peaks).to_csv(out / 'feds_event_peaks.csv', index=False)
    pd.DataFrame(rows).to_csv(out / 'feds_point_agreement_by_year.csv', index=False)
    return [
        summary(sub.offset, label) for label,
        sub in [('FEDS matched daily mode', d), ('FEDS major-growth days', d[d.major_growth]), ('FEDS agreement fires', d[d.agreement_fire]), ('FEDS major growth, agreement', d[d.major_growth & d.agreement_fire])]
    ]


def run_validation(
    out,
    figures,
    inputs=ROOT / 'data' / 'local_inputs.json',
    stage='all',
    distance=1000,
    years=tuple(range(2012, 2022))
):
    out.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    paths = load_inputs(inputs)
    g = clean(gpd.read_file(paths['daily_validation'], columns=['id', 'did', 'date', 'ig_date', 'dy_ar_km2']))
    g['date'] = date(g.date)
    c = pd.read_csv(paths['confounders_bui'], usecols=['id', 'bui_sum', 'tot_wui_p'])
    eligible = c.groupby('id')[['bui_sum', 'tot_wui_p']].max()
    agreement = set(eligible.index[(eligible > 0).all(axis=1)])
    results = []
    if stage in ['mtbs', 'all']:
        results += mtbs_check(g, paths['mtbs'], out, agreement)
    if stage in ['feds', 'all']:
        results += feds_check(g, paths, out, distance, agreement, years)
    z = pd.DataFrame(results)
    z.to_csv(out / 'date_agreement_summary.csv', index=False)
    print(z.to_string(index=False))
    from src.supplement_figures import plot_date_agreement
    # The standalone validator can write to an arbitrary summary folder.
    plot_date_agreement(out.parent, figures, summary_path=out / 'date_agreement_summary.csv')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, default=ROOT / 'data' / 'local_inputs.json')
    p.add_argument('--stage', choices=['mtbs', 'feds', 'all'], default='all')
    p.add_argument('--distance', type=float, default=1000)
    p.add_argument('--years', type=int, nargs='+', default=list(range(2012, 2022)))
    p.add_argument('--out', type=Path, default=ROOT / 'results' / 'tables' / 'date_validation')
    p.add_argument('--figures', type=Path, default=ROOT / 'results' / 'figures')
    a = p.parse_args()
    run_validation(a.out, a.figures, a.inputs, a.stage, a.distance, a.years)

if __name__ == '__main__':
    main()
