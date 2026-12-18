"""Rebuild exposure attributes and join to saved weather/confounder data."""
import argparse
from pathlib import Path
import pandas as pd
import geopandas as gpd
from .inputs import load_inputs, ROOT
from .spatial import extract_bui, extract_wui, extract_covariates, EPOCHS


def unique(g, key):
    if g[key].isna().any() or g[key].duplicated().any():
        raise ValueError(f'{key} must be nonmissing and unique')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, default=ROOT / 'data' / 'local_inputs.json')
    p.add_argument('--kind', choices=['daily', 'event'], default='daily')
    p.add_argument('--out', type=Path, default=ROOT / 'data' / 'rebuilt')
    p.add_argument('--sample', type=int, default=0, help='Random subset for QA, 0 = all')
    p.add_argument(
        '--all-touched',
        action='store_true',
        help='Alternative BUI inclusion rule; verify against saved data first'
    )
    p.add_argument('--recompute-wui', action='store_true')
    p.add_argument('--recompute-covariates', action='store_true')
    args = p.parse_args()
    paths = load_inputs(args.inputs)
    args.out.mkdir(parents=True, exist_ok=True)
    kind = args.kind
    key = 'did' if kind == 'daily' else 'id'
    g = gpd.read_file(paths[f'{kind}_raw' if args.recompute_wui else f'{kind}_wui'])
    unique(g, key)
    if args.sample:
        g = g.sample(min(args.sample, len(g)), random_state=42).copy()
    g = g.reset_index(drop=True)
    year_col = 'date' if kind == 'daily' else 'ig_date'
    years = pd.to_datetime(g[year_col], format='mixed', errors='raise').dt.year
    b = extract_bui(g, years, {y: paths[f'bui_{y}'] for y in EPOCHS}, args.all_touched)
    for c in b:
        g[c] = b[c]
    if args.recompute_wui:
        w = extract_wui(g, paths['wui'])
        for c in w:
            g[c] = w[c]
    if args.recompute_covariates:
        v = extract_covariates(g, paths)
        for c in v:
            g[c] = v[c]
    if kind == 'event' and 'wui_pcttot' not in g and ('tot_wui_p' in g):
        g['wui_pcttot'] = g['tot_wui_p']
    # No zero filling of failed/no-coverage extractions.
    print('Missing BUI extractions:', int(g.bui_sum.isna().sum()))
    suffix = f'_sample{args.sample}' if args.sample else ''
    stem = args.out / f'{kind}_exposure{suffix}'
    g.to_file(stem.with_suffix('.gpkg'), driver='GPKG', index=False)
    pd.DataFrame(g.drop(columns='geometry')).to_csv(stem.with_suffix('.csv'), index=False)
    if kind == 'daily':
        base = pd.read_csv(paths['confounders'], low_memory=False)
        unique(base, key)
        cols = [c for c in g.columns if c.startswith('bui_')]
        if args.recompute_wui:
            cols += [c for c in g if c.startswith('pct_cls_')] + ['tot_wui_p']
        if args.recompute_covariates:
            cols += list(v.columns)
        cols = list(dict.fromkeys(cols))
        base = base.drop(columns=cols, errors='ignore')
        merged = base.merge(
            pd.DataFrame(g[[key] + cols]),
            on=key,
            how='inner' if args.sample else 'left',
            validate='one_to_one',
            indicator=True
        )
        print(merged['_merge'].value_counts().to_string())
        merged = merged.drop(columns='_merge')
        merged['bui_any'] = merged.bui_sum.gt(0).where(merged.bui_sum.notna())
        merged['bui_log'] = __import__('numpy').log1p(merged.bui_mean)
        merged.to_csv(args.out / f'confounders_with_bui{suffix}.csv', index=False)
    print('Wrote', stem)

if __name__ == '__main__':
    main()
