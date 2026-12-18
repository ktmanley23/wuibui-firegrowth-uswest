"""Manuscript Figures 1–2 and event-level scaling results from original inputs.

Replots the scientific panels without relying on pre-rendered maps. Styling is
not a pixel-for-pixel reconstruction. All plotted summaries are exported.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from preprocessing.inputs import ROOT, load_inputs
from preprocessing.spatial import FT2_TO_M2

CLASSES = ['1_forest', '1_shrub', '3_grass', '2_forest', '2_shrub', '4_grass']
LABELS = [
    'Forest\nintermix',
    'Shrub\nintermix',
    'Grass\nintermix',
    'Forest\ninterface',
    'Shrub\ninterface',
    'Grass\ninterface'
]
COLORS = ['#5C3A21', '#C0390B', '#1A6B4A', '#C8A96E', '#F4956A', '#8DC63F']
CATEGORIES = ['Neither', 'WUI only', 'BUI only', 'Both']
CATEGORY_COLORS = ['#d9d9d9', '#b2182b', '#d95f02', '#7b3294']
WEST = [
    'California',
    'Oregon',
    'Washington',
    'Nevada',
    'Idaho',
    'Montana',
    'Wyoming',
    'Utah',
    'Colorado',
    'Arizona',
    'New Mexico'
]
ABBR = dict(zip(WEST, ['CA', 'OR', 'WA', 'NV', 'ID', 'MT', 'WY', 'UT', 'CO', 'AZ', 'NM']))


def category(wui, bui):
    return np.select([wui & bui, wui, bui], ['Both', 'WUI only', 'BUI only'], 'Neither')


def load_data(paths, daily, confounders):
    d = pd.read_csv(daily, low_memory=False, usecols=['id', 'ig_year', 'bui_sum', 'tot_wui_p', 'dy_ar_km2'])
    c = pd.read_csv(confounders, usecols=['id', 'tree_cover', 'shrub_cove', 'grass_cove'])
    e = pd.read_csv(
        paths['event_csv'],
        low_memory=False,
        usecols=['id', 'ig_year', 'bui_sum', 'wui_pcttot'] + [f'pct_cls_{i}' for i in range(1, 5)]
    )
    if e.id.duplicated().any():
        raise ValueError('Duplicate event IDs')
    d['bui_m2'] = d.bui_sum * FT2_TO_M2
    e['bui_m2'] = e.bui_sum * FT2_TO_M2
    d['category'] = category(d.tot_wui_p.gt(0), d.bui_m2.gt(0))
    e['category'] = category(e.wui_pcttot.gt(0), e.bui_m2.gt(0))
    veg = c.groupby('id')[['tree_cover', 'shrub_cove', 'grass_cove']].mean()
    e = e.merge(veg, on='id', how='left', validate='one_to_one')
    p = e[[f'pct_cls_{i}' for i in range(1, 5)]].fillna(0)
    typ = p.to_numpy().argmax(axis=1) + 1
    forest = e.tree_cover.fillna(0) >= e.shrub_cove.fillna(0)
    e['refined_class'] = np.select(
        [typ == 1, typ == 2, typ == 3, typ == 4],
        [np.where(forest, '1_forest', '1_shrub'), np.where(forest, '2_forest', '2_shrub'), '3_grass', '4_grass'],
        ''
    )
    e.loc[p.max(axis=1).eq(0), 'refined_class'] = ''
    e = e.merge(d.groupby('id').dy_ar_km2.max().rename('max_growth'), on='id', how='left')
    return (d, e)


def save(fig, out, name):
    from src.figures import save as save_figure
    save_figure(fig, out / name)


def figure2(d, e, out, tables=None):
    tables = out if tables is None else tables
    # Panel A: daily values grouped by event-level exposure category and ignition year.
    a = d.merge(
        e[['id', 'category']].rename(columns={'category': 'event_category'}),
        on='id',
        how='inner',
        validate='many_to_one'
    )
    a = a[a.ig_year.between(2001, 2024) & a.event_category.isin(['BUI only', 'Both'])]
    annual = a.groupby(['ig_year', 'event_category']).bui_m2.sum().unstack(fill_value=0).reindex(
        index=range(2001, 2025),
        columns=['BUI only', 'Both'],
        fill_value=0
    ).fillna(0)
    annual['total'] = annual.sum(axis=1)
    annual.to_csv(tables / 'Fig02_annual.csv')
    # Panel B: event-level raster sums, not sums across days.
    b = e[e.category.eq('Both') & e.refined_class.ne('')].groupby('refined_class').agg(bui_m2=('bui_m2', 'sum'), fires=('id', 'size')).reindex(CLASSES, fill_value=0)
    b.to_csv(tables / 'Fig02_class.csv')
    # Panel C: original plotted distribution excluded zero and top 1% of positive growth.
    g = d[d.dy_ar_km2.gt(0)].copy()
    cap = g.dy_ar_km2.quantile(0.99)
    g = g[g.dy_ar_km2.le(cap)]
    g.groupby('category').dy_ar_km2.agg(['count', 'mean', 'median', 'min', 'max']).to_csv(tables / 'Fig02_growth.csv')
    pd.DataFrame({'positive_growth_99pct_cap_km2': [cap]}).to_csv(tables / 'Fig02_plot_trim.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout='constrained')
    ax = axes[0]
    x = annual.index
    ax.bar(x, annual['BUI only'], label='BUI only', color=CATEGORY_COLORS[2])
    ax.bar(x, annual.Both, bottom=annual['BUI only'], label='WUI–structure', color=CATEGORY_COLORS[3])
    slope, intercept = np.polyfit(x, annual.total, 1)
    ax.plot(x, slope * x + intercept, 'k--', label=f'{slope:,.0f} m²/year')
    ax.legend(frameon=False)
    ax.set(title='A. Annual building exposure', xlabel='Ignition year', ylabel='BUI exposure (m²)')
    ax = axes[1]
    ax.bar(range(6), b.bui_m2, color=COLORS)
    ax.set_xticks(range(6), LABELS, rotation=15, ha='right')
    ax.axvline(2.5, color='grey', lw=0.7)
    ax.set(title='B. Building exposure by WUI class', ylabel='BUI exposure (m²)')
    for i, r in enumerate(b.itertuples()):
        ax.text(i, r.bui_m2, f'n={r.fires:,}', ha='center', va='bottom', fontsize=9)
    ax = axes[2]
    bp = ax.boxplot(
        [g.loc[g.category.eq(c), 'dy_ar_km2'] for c in CATEGORIES],
        showmeans=True,
        meanline=True,
        showfliers=False,
        patch_artist=True,
        meanprops={'color': 'black', 'linestyle': '--'},
        medianprops={'color': 'black'}
    )
    ax.set_xticks(range(1, 5), CATEGORIES, rotation=15, ha='right')
    ax.set(title='C. Daily growth by exposure category', ylabel='Daily growth (km²/day)')
    for patch, col in zip(bp['boxes'], CATEGORY_COLORS):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    save(fig, out, 'Fig02_building_exposure')


def figure1(e, paths, states_path, out, tables=None):
    tables = out if tables is None else tables
    g = gpd.read_file(paths['event_bui'], columns=['id', 'mx_grw_km2', 'bui_sum']).to_crs(5070)
    if g.id.duplicated().any():
        raise ValueError('Duplicate event geometries')
    g = g[['id', 'geometry']].merge(e[e.category.eq('Both')], on='id', how='inner', validate='one_to_one')
    g.geometry = g.geometry.centroid
    states = gpd.read_file(states_path).to_crs(5070)
    col = next((c for c in ['NAME', 'name', 'STATE_NAME', 'State_Name'] if c in states))
    states = states[states[col].isin(WEST)][[col, 'geometry']].rename(columns={col: 'state'})
    joined = gpd.sjoin(g, states, how='left', predicate='within')
    print('Unassigned state centroids:', joined.state.isna().sum())
    if joined.id.duplicated().any():
        raise ValueError('Overlapping state polygons produced duplicate assignments')
    state = joined.groupby('state').bui_m2.sum().reindex(WEST, fill_value=0).sort_values(ascending=False)
    state.rename('bui_m2').to_csv(tables / 'Fig01_state_totals.csv')
    g.drop(columns='geometry').to_csv(tables / 'Fig01_event_data.csv', index=False)
    # Consistent area-symbol bins and growth colors; no external tile dependency.
    q = g[g.max_growth.gt(0) & g.bui_m2.gt(0)].copy()
    sd = q.bui_m2.std()
    z = (q.bui_m2 - q.bui_m2.mean()) / (sd if sd > 0 else 1)
    sizes = np.array([8, 35, 120, 300])[np.digitize(z, [0.5, 1.5, 2.5])]
    norm = LogNorm(vmin=q.max_growth.min(), vmax=max(q.max_growth.quantile(0.99), q.max_growth.min() * 1.01))
    fig, (ax, bax) = plt.subplots(2, 1, figsize=(10, 10), height_ratios=[4, 1], layout='constrained')
    states.plot(ax=ax, color='#eeeeee', edgecolor='#777777', linewidth=0.6)
    sc = ax.scatter(
        q.geometry.x,
        q.geometry.y,
        c=q.max_growth,
        s=sizes,
        norm=norm,
        cmap='YlOrRd',
        alpha=0.7,
        linewidth=0.2,
        edgecolors='black'
    )
    fig.colorbar(sc, ax=ax, label='Maximum daily growth (km²/day)', shrink=0.7)
    ax.set(title='A. WUI–structure fires', aspect='equal')
    ax.set_axis_off()
    for i, (s, label) in enumerate(zip(
        [8, 35, 120, 300],
        ['≤ mean + 0.5 SD', '0.5–1.5 SD above mean', '1.5–2.5 SD above mean', '> 2.5 SD above mean']
    )):
        ax.scatter([], [], s=s, c='#888888', label=label)
    ax.legend(title='BUI exposure (symbol area)', loc='lower left', frameon=True, fontsize=8)
    plot = pd.concat([pd.Series({'Total': state.sum()}), state])
    bax.bar(range(len(plot)), plot / 1000000.0, color='#7b3294')
    bax.set_xticks(range(len(plot)), [ABBR.get(k, k) for k in plot.index])
    bax.set(title='B. Building exposure by state', ylabel='BUI exposure (km²)')
    save(fig, out, 'Fig01_geography')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path, default=ROOT / 'data' / 'local_inputs.json')
    p.add_argument('--states', type=Path, help='TIGER state boundaries ZIP or shapefile; required for Figure 1')
    p.add_argument('--stage', choices=['fig1', 'fig2', 'all'], default='fig2')
    p.add_argument('--daily', type=Path, default=ROOT / 'data' / 'fired_uswest_daily_with_bui.zip')
    p.add_argument(
        '--confounders',
        type=Path,
        default=ROOT / 'data' / 'COMPLETE_daily_fired_confounders_with_bui.zip'
    )
    p.add_argument('--out', type=Path, default=ROOT / 'results')
    a = p.parse_args()
    from run import output_dirs
    tables, figures = output_dirs(a.out)
    paths = load_inputs(a.inputs)
    plt.rcParams.update({
        'font.size': 12,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'svg.fonttype': 'none'
    })
    d, e = load_data(paths, a.daily, a.confounders)
    if a.stage in ['fig2', 'all']:
        figure2(d, e, figures, tables)
    if a.stage in ['fig1', 'all']:
        if a.states is None:
            p.error('--states is required for Figure 1')
        figure1(e, paths, a.states, figures, tables)

if __name__ == '__main__':
    main()
