"""Render manuscript Figs. 3–4 from saved estimates, without refitting models."""
import argparse
import json
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, MultipleLocator, NullLocator
import numpy as np
import pandas as pd

from src.data import ANALYSIS, CLASSES, prepare

# Preserve the ecological palette of the submitted manuscript.
PALETTE = {
    'Forest intermix': '#62432D', 'Shrub intermix': '#BE441C',
    'Grass intermix': '#216C55', 'Forest interface': '#BD9C59',
    'Shrub interface': '#EB916D', 'Grass interface': '#88AE45',
    'Overall': '#283A48',
}
VEGETATION = ('Forest', 'Shrub', 'Grass')


def style():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 10, 'axes.labelsize': 11, 'axes.titlesize': 11,
        'axes.linewidth': .7, 'axes.edgecolor': '#454545',
        'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'xtick.major.width': .65, 'ytick.major.width': .65,
        'xtick.major.size': 3, 'ytick.major.size': 3,
        'text.color': '#232323', 'axes.labelcolor': '#232323',
        'xtick.color': '#404040', 'ytick.color': '#404040',
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
        'savefig.transparent': True,
    })


def save(fig, path):
    for extension in ('png', 'svg', 'pdf'):
        fig.savefig(path.with_suffix('.' + extension), dpi=600,
                    transparent=True, bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def tidy_axes(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)


def fig3(primary, out):
    d = pd.read_csv(primary / 'Fig03_binary_growth.csv').set_index('label')
    order = ['Grass interface', 'Shrub interface', 'Forest interface',
             'Grass intermix', 'Shrub intermix', 'Forest intermix', 'Overall']
    y = [6.5, 5.5, 4.5, 3.1, 2.1, 1.1, -.35]
    d = d.loc[order]
    if not np.isfinite(d[['estimate','ci_lo','ci_hi']]).all().all():
        raise ValueError('Figure 3 has non-finite estimates or intervals.')
    fig, ax = plt.subplots(figsize=(7.2, 3.75))
    fig.subplots_adjust(left=.24, right=.86, bottom=.18, top=.91)
    low = min(-.4, d.ci_lo.min())
    high = max(1, d.ci_hi.max())
    span = high-low
    ax.set_xlim(low-.05*span, high+.09*span)
    ax.set_ylim(-1.02, 7.24)
    ax.axhspan(4.02, 7.02, color='#EAF0F3', alpha=.65, zorder=0)
    ax.axhspan(.61, 3.6, color='#F1F5F1', alpha=.7, zorder=0)
    ax.axhspan(-.9, .28, color='#F2F2F2', alpha=.75, zorder=0)
    ax.axvline(0, lw=.9, color='#777777', ls=(0,(4,3)), zorder=1)
    ax.grid(axis='x', color='#D7DBDE', linewidth=.55, alpha=.65)
    for label, ypos in zip(order,y):
        r=d.loc[label]
        color=PALETTE[label]
        ax.errorbar(r.estimate, ypos,
                    xerr=[[r.estimate-r.ci_lo],[r.ci_hi-r.estimate]],
                    fmt='D' if label=='Overall' else 'o',
                    color=color, ecolor=color, elinewidth=1.5, capsize=3,
                    capthick=1.0, markersize=6.8 if label=='Overall' else 6,
                    markeredgecolor='white', markeredgewidth=.55, zorder=3,
                    alpha=1 if r.p<.05 else .56)
        ax.text(1.035,ypos,f'{int(r.n):,}',transform=ax.get_yaxis_transform(),
                va='center',ha='left',fontsize=9,color='#505050',clip_on=False)
    ax.text(1.035,7.22,'Fire-days',transform=ax.get_yaxis_transform(),
            va='bottom',ha='left',fontsize=9,fontweight='medium',clip_on=False)
    ax.set_yticks(y,[x.title() for x in order])
    ax.tick_params(axis='y',length=0,pad=8)
    ax.get_yticklabels()[-1].set_fontweight('bold')
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_xlabel('Effect on daily fire growth (km²/day)',labelpad=9)
    ax.set_title('Building exposure and wildfire growth', loc='left', pad=12)
    tidy_axes(ax)
    ax.spines['left'].set_visible(False)
    save(fig,out/'Fig03_binary_growth')


def model_data(primary, data):
    """Recreate the exact positive-dose sample used for the saved fits."""
    meta=primary/'run_metadata.json'
    if not meta.exists():
        raise FileNotFoundError('Need run_metadata.json alongside the saved dose results.')
    metadata=json.loads(meta.read_text())
    args=metadata['args']
    if metadata.get('input_sha256'):
        with data.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=metadata['input_sha256']:
                raise ValueError('Input data fingerprint differs from the fitted model.')
    d=prepare(data,float(args['threshold']),args['source_units'],bool(args['legacy']))
    s=pd.read_csv(primary/'dose_sample_retention.csv').set_index('label')
    cap=float(s.loc['Overall','dose_cap_m2'])
    d=d[d.agreement & d.bui_m2.gt(0) & d.bui_m2.le(cap)].copy()
    if len(d)!=int(s.loc['Overall','retained']):
        raise ValueError('Dose sample count differs from the fitted model.')
    for key,label in CLASSES.items():
        if d.wui_class.eq(key).sum()!=int(s.loc[label,'retained']):
            raise ValueError(f'Dose sample count differs for {label}.')
    return d,s,cap


def fig4(primary, out, data):
    """Saved positive-dose predictions with compact class-specific support rugs."""
    # FIG04_RUG_SUPPORT_V6
    curves = pd.read_csv(primary / 'dose_curves.csv')
    d, s, cap = model_data(primary, data)
    fig, (ax, rug) = plt.subplots(
        2, 1, figsize=(7.2, 5.5), sharex=True,
        gridspec_kw={'height_ratios': [4.7, 0.86], 'hspace': .055}
    )
    fig.subplots_adjust(left=.16, right=.98, bottom=.11, top=.98)
    order = ['Overall'] + [f'{v} {k}' for k in ('intermix', 'interface') for v in VEGETATION]
    for label in order:
        g = curves[curves.label.eq(label)].sort_values('bui_m2')
        if g.empty or not np.isfinite(g[['bui_m2','predicted_growth','ci_lo','ci_hi']]).all().all():
            raise ValueError(f'Missing or non-finite curve: {label}')
        sample = d.bui_m2 if label == 'Overall' else d.loc[d.wui_class.eq(next(k for k,v in CLASSES.items() if v == label)), 'bui_m2']
        if g.bui_m2.min() < sample.min()-1e-6 or g.bui_m2.max() > sample.max()+1e-6:
            raise ValueError(f'Saved curve extends beyond the observed dose range: {label}')
        x = g.bui_m2.to_numpy() / 1000
        overall = label == 'Overall'
        color = '#161616' if overall else PALETTE[label]
        if overall:
            ax.fill_between(x, g.ci_lo.to_numpy(), g.ci_hi.to_numpy(),
                            color='#787878', alpha=.18, lw=0, zorder=1)
        ax.plot(x, g.predicted_growth.to_numpy(), color=color,
                lw=2.8 if overall else 2.05,
                ls=(0, (4, 2)) if label.endswith('interface') else '-',
                label=f'{label} (n={int(s.loc[label, "retained"]):,})',
                zorder=4 if overall else 3)
    ax.axhline(0, color='#888888', ls=(0, (4, 3)), lw=.75, zorder=0)
    ax.grid(color='#DDE0E1', linewidth=.5, alpha=.65)
    ax.set_xlim(0, cap / 1000 * 1.02)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_ylabel('Predicted daily fire growth (km²/day)', labelpad=8)
    ax.legend(loc='upper left', ncol=2, frameon=False, fontsize=8.7,
              handlelength=2.5, columnspacing=1.1, handletextpad=.55,
              labelspacing=.42, borderaxespad=.65)
    ax.tick_params(axis='x', labelbottom=False, bottom=False)
    tidy_axes(ax)

    from matplotlib.collections import LineCollection
    for y, label in zip(np.arange(len(order))[::-1], order):
        sample = d.bui_m2 if label == 'Overall' else d.loc[d.wui_class.eq(next(k for k,v in CLASSES.items() if v == label)), 'bui_m2']
        x = sample.to_numpy()/1000
        if len(x) != int(s.loc[label, 'retained']):
            raise ValueError(f'Rug count differs from fitted sample: {label}')
        segments = np.stack([
            np.column_stack((x, np.full(len(x), y-.27))),
            np.column_stack((x, np.full(len(x), y+.27)))
        ], axis=1)
        color = '#161616' if label == 'Overall' else PALETTE[label]
        rug.add_collection(LineCollection(
            segments, colors=color, linewidths=.30, alpha=.28, rasterized=True, zorder=2
        ))
    rug.set_ylim(-.45, len(order)-.55)
    rug.set_yticks([])
    rug.set_ylabel('Sample\nsupport', fontsize=9, labelpad=0, rotation=90, linespacing=1.0)
    rug.yaxis.set_label_coords(0, .5)
    rug.tick_params(axis='y', length=0)
    rug.tick_params(axis='x', pad=2)
    rug.spines[['left','top','right']].set_visible(False)
    rug.spines['bottom'].set_linewidth(.6)
    rug.xaxis.set_major_locator(MultipleLocator(2))
    rug.set_xlabel('BUI exposure (1,000 m²)', labelpad=5)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    label = rug.yaxis.label
    bounds = label.get_window_extent(renderer)
    if bounds.height > .86 * rug.bbox.height:
        label.set_fontsize(label.get_fontsize() * .86 * rug.bbox.height / bounds.height)
        fig.canvas.draw()
    bounds = label.get_window_extent(fig.canvas.get_renderer())
    # Keep the right edge of the two-line label exactly 7 pt left of
    # the rug panel, independent of figure width, font or backend.
    gap = 7 * fig.dpi / 72
    x = (rug.bbox.x0 - gap - bounds.x1) / rug.bbox.width
    rug.yaxis.set_label_coords(x, .5)
    fig.canvas.draw()
    bounds = label.get_window_extent(fig.canvas.get_renderer())
    if abs(rug.bbox.x0 - bounds.x1 - gap) > 1:
        raise RuntimeError('Sample support label has unexpected horizontal spacing.')
    if bounds.y0 < rug.bbox.y0 or bounds.y1 > rug.bbox.y1:
        raise RuntimeError('Sample support label extends outside its panel.')

    bins = np.linspace(0, cap / 1000, 19)
    support = []
    for key, label in CLASSES.items():
        n, _ = np.histogram(d.loc[d.wui_class.eq(key), 'bui_m2']/1000, bins=bins)
        if n.sum() != int(s.loc[label, 'retained']):
            raise ValueError(f'Support count differs from fitted sample: {label}')
        support.extend(dict(label=label, bin_min_m2=1000*bins[i],
                            bin_max_m2=1000*bins[i+1], fire_days=int(v))
                       for i, v in enumerate(n))
    pd.DataFrame(support).to_csv(primary / 'Fig04_dose_support.csv', index=False)
    save(fig, out / 'Fig04_dose_response')
