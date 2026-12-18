"""Compact supplementary figures from saved encounter and sensitivity results."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

INK='#333333'
BROWN='#5C3A21'
GREEN='#216C55'
ORANGE='#BE441C'
GREY='#929292'
from .figures import PALETTE as COLORS
plt.rcParams.update({
    'font.family':'DejaVu Sans',
    'font.size':10,
    'axes.spines.top':False,
    'axes.spines.right':False,
    'axes.labelsize':10,
    'axes.titlesize':11,
    'svg.fonttype':'none',
    'pdf.fonttype':42,
    'axes.unicode_minus':True
})

def save(fig,out,name):
    for ext in ('png', 'svg', 'pdf'):
        fig.savefig(out / f'{name}.{ext}', dpi=600, bbox_inches='tight', transparent=True)
    plt.close(fig)

def forest(ax,d,labels,title,color=GREEN,xlabel='Growth difference (km²/day)'):
    assert len(d)==len(labels),(title,len(d),len(labels))
    y=np.arange(len(d))[::-1]
    c=[color]*len(d) if isinstance(color,str) else color
    ax.axvline(0,ls='--',lw=.8,color=GREY,zorder=0)
    for yi,(_,r),ci in zip(y,d.iterrows(),c):
        ax.errorbar(
            r.estimate,
            yi,
            xerr=[[r.estimate-r.ci_lo],[r.ci_hi-r.estimate]],
            fmt='o',
            color=ci,
            ms=4.5,
            lw=1.5,
            capsize=2.3
        )
    ax.set(yticks=y,yticklabels=labels,xlabel=xlabel,title=title)
    ax.tick_params(axis='y',length=0)
    ax.grid(axis='x',alpha=.13)

def select(d,col,labels):
    return d.set_index(col).loc[labels].reset_index()

def plot_supplement(tables, figures):
    figures.mkdir(parents=True, exist_ok=True)
    e=pd.read_csv(tables/'encounter_models.csv')
    e=e[(e.cohort=='original WUI/BUI cohort')&(e.estimator=='IPW-FE')&(e.model=='prior size + growth')&(e.outcome=='growth')]
    f=pd.read_csv(tables/'flexible_encounter_models.csv')
    f=f[(f.cohort=='Original WUI/BUI cohort')&(f.configuration=='All')&(f.estimator=='IPW-FE')]
    t=pd.read_csv(tables/'first_encounter_trajectory.csv')
    t=t[(t.cohort=='original WUI/BUI cohort')&(t.definition=='any')&(t.window_end==0)&(t.model=='original controls')].sort_values('event_day')
    # S7: trajectory and adjusted progression; separate panels for different estimands.
    fig,ax=plt.subplots(2,2,figsize=(10.6,7.4),layout='constrained',gridspec_kw={'width_ratios':[1,1.25]})
    z=ax[0,0]
    z.axhline(0,ls=':',color=GREY)
    z.axvline(0,ls='--',color=ORANGE,lw=1)
    z.errorbar(t.event_day,t.estimate,yerr=[t.estimate-t.ci_lo,t.ci_hi-t.estimate],fmt='o-',color=GREEN,lw=1.7,capsize=3)
    z.set(
        xticks=[-3,-2,-1,0],
        xlabel='Days from first positive overlap',
        ylabel='Growth difference from day −3 (km²/day)',
        title=f'A  First encounter ({int(t.fires.iloc[0])} fires)'
    )
    s=f[f.test=='Same-day overlap']
    names=['Original controls','Raw prior growth + sqrt size','Log prior growth + log size','Spline progression']
    forest(
        ax[0,1],
        select(s,'model',names),
        ['Original controls','Raw growth, √size','Log growth, log size','Flexible splines'],
        'B  Same-day overlap; common sample'
    )
    s=f[(f.model=='Spline progression')]
    names=[
        'any: First encounter tomorrow (strict pre)',
        'any: First encounter within two days (strict pre)',
        'any: First encounter today',
        'any: First encounter yesterday (pre-exposure history)'
    ]
    forest(ax[1,0],select(s,'test',names),['Tomorrow','Within 2 days','Today','Yesterday'],'C  First positive encounter',color=[GREY,GREY,GREEN,ORANGE])
    s=f[f.test.str.startswith('Prior-day overlap')]
    first='Prior-day overlap: pre-exposure history'
    second='Prior-day overlap: add encounter-day history'
    names3=['Raw prior growth + sqrt size','Log prior growth + log size','Spline progression']
    rows=pd.concat([select(s[s.test==first],'model',names3),select(s[s.test==second],'model',names3)],ignore_index=True)
    forest(
        ax[1,1],
        rows,
        ['Raw: pre-exposure','Log: pre-exposure','Spline: pre-exposure','Raw: incl. encounter day','Log: incl. encounter day','Spline: incl. encounter day'],
        'D  Prior-day overlap',
        color=[GREEN]*3+[ORANGE]*3
    )
    save(fig,figures,'FigS07_temporal_ordering')
    # S8: recurrence and model design.
    fig,ax=plt.subplots(2,2,figsize=(10.6,7.4),layout='constrained')
    names=['Same-day overlap','Remove first threshold day','Remove first threshold day and next day','Only after first threshold day']
    forest(
        ax[0,0],
        select(e[e.definition=='threshold'],'test',names),
        ['All consecutive days','Exclude first threshold day','Exclude first + next day','After first threshold day'],
        'A  Excluding initial exposure'
    )
    tr=pd.read_csv(tables/'encounter_transitions.csv')
    tr=tr[(tr.cohort=='original WUI/BUI cohort')&(tr.model=='prior size + growth')]
    names=['entry vs unexposed (01−00)','continued vs exit (11−10)','exit vs unexposed (10−00)','continued vs entry (11−01)']
    forest(
        ax[0,1],
        select(tr,'contrast',names),
        ['Entry vs unexposed','Continued vs exit','Exit vs unexposed','Continued vs entry'],
        'B  Consecutive-day transitions'
    )
    r=pd.read_csv(tables/'threshold_sensitivity.csv')
    forest(
        ax[1,0],
        r,
        ['Any overlap','10 m²','50 m²','100 m²','250 m²','500 m²','1,000 m²','5,000 m²'],
        'C  Treatment threshold',
        color=[GREY,GREY,GREY,BROWN,GREY,GREY,GREY,GREY]
    )
    r=pd.read_csv(tables/'origin_and_ablation.csv')
    names=['Unadjusted FE','Age','Age + vegetation + terrain','Full']
    forest(
        ax[1,1],
        select(r,'label',names),
        ['Fire FE only','+ Age','+ Vegetation and terrain','+ Weather'],
        'D  Covariate adjustment'
    )
    save(fig,figures,'FigS08_exposure_robustness')
    # S9: weather matched pairs and alternative windows; no claim of equivalent estimands.
    r=pd.read_csv(tables/'burn_date_sensitivity.csv')
    fig,ax=plt.subplots(1,2,figsize=(10.6,4.3),layout='constrained')
    forest(
        ax[0],
        r.iloc[:8],
        ['−2 d: matched baseline','−2 d: shifted weather','−1 d: matched baseline','−1 d: shifted weather','+1 d: matched baseline','+1 d: shifted weather','+2 d: matched baseline','+2 d: shifted weather'],
        'A  Calendar-day weather shifts',
        color=[GREY,GREEN]*4
    )
    forest(
        ax[1],
        r.iloc[8:],
        ['Growth ≥0.25 km²','Growth ≥0.5 km²','Growth ≥1 km²','Age from 1% final area','Age from 5% final area','2-day windows','3-day windows'],
        'B  Growth and timing definitions',
        color=[GREY]*3+[GREEN]*2+[ORANGE]*2
    )
    save(fig,figures,'FigS09_measurement_sensitivity')
    # S10: dose uncertainty and sample support, retained for supplement only.
    curves=pd.read_csv(tables/'dose_curves.csv')
    dose=pd.read_csv(tables/'within_fire_dose_sensitivity.csv')
    fig,ax=plt.subplots(
        2,
        2,
        figsize=(9.5,6.8),
        layout='constrained',
        gridspec_kw={'height_ratios':[1.6,1]}
    )
    for z,config,letter in zip(ax[0],['intermix','interface'],'AB'):
        for name,g in curves[curves.label.str.endswith(config)].groupby('label',sort=False):
            c=COLORS[name]
            z.plot(
                g.bui_m2,
                g.predicted_growth,
                color=c,
                label=name.split()[0],
                lw=1.8,
                ls='-' if config=='intermix' else '--'
            )
            z.fill_between(g.bui_m2,g.ci_lo,g.ci_hi,color=c,alpha=.15)
        z.axhline(0,ls=':',color=GREY,lw=.7)
        z.set(
            title=f'{letter}  {config.capitalize()} GPS predictions',
            xlabel='BUI exposure (m²)',
            ylabel='Predicted daily growth (km²/day)'
        )
        z.legend(frameon=False,fontsize=9)
    lim=[min(z.get_ylim()[0] for z in ax[0]),max(z.get_ylim()[1] for z in ax[0])]
    [z.set_ylim(lim) for z in ax[0]]
    # Use the exact binned counts exported with Figure 4, including zero-count bins.
    counts=pd.read_csv(tables/'Fig04_dose_support.csv')
    z=ax[1,0]
    for name,g in counts.groupby('label',sort=False):
        if name not in COLORS or name=='Overall': continue
        center=(g.bin_min_m2+g.bin_max_m2)/2
        z.plot(center,g.fire_days,color=COLORS[name],ls='--' if name.endswith('interface') else '-',lw=1.4,label=name)
    z.set(
        yscale='symlog',
        xlabel='BUI exposure (m²)',
        ylabel='Fire-days per bin',
        title='C  Observed dose support'
    )
    z.set_ylim(bottom=0)
    z.grid(axis='y',alpha=.15)
    names=['All','Intermix','Interface']
    rows=pd.concat([select(dose[dose.model==m],'configuration',names) for m in ['Original controls','Spline progression']],ignore_index=True)
    forest(
        ax[1,1],
        rows,
        ['Overall: original','Intermix: original','Interface: original','Overall: splines','Intermix: splines','Interface: splines'],
        'D  Within-fire dose slopes',
        color=[GREY]*3+[GREEN]*3,
        xlabel='km²/day per 1,000 m² BUI'
    )
    save(fig,figures,'FigS10_dose_robustness')


def plot_balance(tables, figures):
    """Primary overall balance and dose balance for all WUI classes."""
    binary = pd.read_csv(tables / 'binary_covariate_balance.csv')
    gps = pd.read_csv(tables / 'dose_balance.csv')
    for d, before, after, group, xlabel, name in [
        (binary, 'smd_before', 'smd_after', 'group', 'Standardized mean difference', 'FigS05_binary_balance'),
        (gps, 'r_before', 'r_after', 'label', 'Weighted correlation with dose', 'FigS06_dose_balance'),
    ]:
        # Show overall and each ecological class, using a common horizontal scale.
        labels = list(d[group].unique())
        fig, axes = plt.subplots(2, 4, figsize=(12, 8.5), sharex=True, sharey=True, layout='constrained')
        for ax, label in zip(axes.flat, labels):
            g = d[d[group] == label].copy()
            y = np.arange(len(g))[::-1]
            ax.axvspan(-.1, .1, color='#E9EEEB', zorder=0)
            ax.axvline(0, color=GREY, lw=.7)
            ax.scatter(g[before], y, s=15, facecolors='none', edgecolors=GREY, label='Before weighting')
            ax.scatter(g[after], y, s=15, color=GREEN, label='After weighting')
            ax.set(yticks=y, yticklabels=g.covariate.str.replace('_', ' '), title=label)
            ax.tick_params(axis='y', labelsize=7, length=0)
        for ax in list(axes.flat)[len(labels):]:
            ax.set_axis_off()
        axes.flat[0].legend(frameon=False, fontsize=8)
        fig.supxlabel(xlabel)
        save(fig, figures, name)


def plot_exposure_patterns(a, tables, figures):
    """S3: unadjusted peak-growth and exposure summaries for the primary cohort."""
    fires = a.groupby('id').agg(days=('treated', 'size'), exposed_days=('treated', 'sum'))
    fires['baseline'] = fires.exposed_days / fires.days
    # Use uncapped growth to identify maxima; give each fire equal weight, including ties.
    peaks = a[a.growth_raw.eq(a.groupby('id').growth_raw.transform('max'))]
    fires['peak_exposure'] = peaks.groupby('id').treated.mean()
    fires['all_peaks_exposed'] = peaks.groupby('id').treated.min()
    fires['any_peak_exposed'] = peaks.groupby('id').treated.max()
    fires['peak_days'] = peaks.groupby('id').size()
    fires.to_csv(tables / 'FigS03_fire_exposure.csv')
    baseline = fires.baseline.mean()
    peak = fires.peak_exposure.mean()
    pooled = a.treated.mean()
    means = a.groupby('treated').growth_raw.mean()
    exposed = fires.exposed_days
    summary = dict(fires=len(fires), fire_days=len(a), exposed_days=int(a.treated.sum()),
                   pooled_exposure_pct=100*pooled, fire_mean_exposure_pct=100*baseline,
                   fire_mean_peak_exposure_pct=100*peak, peak_to_baseline_ratio=peak/baseline,
                   all_peaks_exposed_pct=100*fires.all_peaks_exposed.mean(),
                   mixed_peak_fires=int((fires.all_peaks_exposed != fires.any_peak_exposed).sum()),
                   mean_growth_unexposed=means[0], mean_growth_exposed=means[1],
                   mean_exposed_days=exposed.mean(), median_exposed_days=exposed.median(),
                   min_exposed_days=exposed.min(), max_exposed_days=exposed.max())
    pd.DataFrame([summary]).to_csv(tables / 'FigS03_exposure_summary.csv', index=False)
    fig, ax = plt.subplots(2, 2, figsize=(9, 7), layout='constrained')
    z = ax[0, 0]
    bars = z.bar(['All days\n(pooled)', 'All days\n(per fire)', 'Peak days\n(per fire)'],
                 100*np.array([pooled, baseline, peak]), color=[GREY, GREEN, ORANGE], width=.64)
    z.bar_label(bars, fmt='%.1f%%', padding=3)
    z.set(ylabel='Exposure frequency (%)', ylim=(0, 100), title='A  Exposure during peak growth')
    z = ax[0, 1]
    bars = z.bar(['Unexposed', 'Exposed'], means.reindex([0, 1]), color=[GREEN, ORANGE], width=.56)
    z.bar_label(bars, fmt='%.2f', padding=3)
    z.set(ylabel='Mean daily growth (km²/day)', ylim=(0, means.max()*1.2), title='B  Unadjusted daily growth')
    z = ax[1, 0]
    z.hist(exposed, bins=np.arange(exposed.max()+2)-.5, color=ORANGE, rwidth=.84)
    z.axvline(exposed.median(), color=INK, ls='--', label='Median')
    z.axvline(exposed.mean(), color=INK, ls=':', label='Mean')
    z.set(xlabel='Exposed days per fire', ylabel='Number of fires', title='C  Exposure duration')
    z.legend(frameon=False)
    z = ax[1, 1]
    z.set_title('D  Sample summary', loc='left')
    z.axis('off')
    rows = [('Fires', f'{len(fires):,}'), ('Fire-days', f'{len(a):,}'),
            ('Exposed fire-days', f'{int(a.treated.sum()):,}'),
            ('Median exposed days per fire', f'{exposed.median():g}'),
            ('Mean exposed days per fire', f'{exposed.mean():.2f}'),
            ('Peak / fire-weighted baseline', f'{peak/baseline:.2f}×'),
            ('Fires with mixed exposure at tied peaks', f'{summary["mixed_peak_fires"]:,}')]
    for i, (label, value) in enumerate(rows):
        y = .88 - i*.12
        z.text(.01, y, label, transform=z.transAxes, va='center', fontsize=10)
        z.text(.98, y, value, transform=z.transAxes, va='center', ha='right', fontweight='medium')
        z.plot([0, 1], [y-.06, y-.06], transform=z.transAxes, color=GREY, alpha=.25, lw=.7)
    save(fig, figures, 'FigS03_exposure_patterns')
    print(pd.DataFrame([summary]).to_string(index=False))


def plot_origin(tables, figures):
    """S4: reuse the saved, separately fitted origin models."""
    rows = select(pd.read_csv(tables / 'origin_and_ablation.csv'), 'label',
                  ['Wildland origin', 'WUI or BUI origin'])
    fig, ax = plt.subplots(figsize=(7.4, 2.7), layout='constrained')
    labels = [f'{label}\n(n = {int(n):,} fires)' for label, n in
              zip(['Wildland origin', 'WUI or BUI origin'], rows.fires)]
    forest(ax, rows, labels, 'Growth differences by first mapped fire location', color=[GREEN, ORANGE])
    ax.set_ylim(-.6, 1.6)
    ax.set_xlim(min(0, rows.ci_lo.min())-.6, rows.ci_hi.max()+.8)
    for y, r in zip([1, 0], rows.itertuples()):
        ax.annotate(f'{r.estimate:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]',
                    (r.estimate, y), xytext=(0, 12), textcoords='offset points',
                    ha='center', fontsize=9)
    save(fig, figures, 'FigS04_fire_origin')
    print(rows[['label', 'fires', 'n', 'estimate', 'ci_lo', 'ci_hi', 'p']].to_string(index=False))


def plot_date_agreement(tables, figures, summary_path=None):
    """S11: plot existing MTBS and FEDS date-comparison summaries."""
    path = summary_path or tables / 'date_validation' / 'date_agreement_summary.csv'
    if not path.exists():
        print('S11 skipped: run --date-validation to create the date summary.')
        return
    z = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(8, max(3, .46*len(z))), layout='constrained')
    labels = z.label.str.replace('agreement fires', 'WUI-structure fires', regex=False).str.replace(', agreement', ', WUI-structure', regex=False)
    ax.barh(labels, z.within_1_days*100, color=GREEN, label='Within 1 day')
    ax.barh(labels, (z.within_3_days-z.within_1_days)*100, left=z.within_1_days*100,
            color='#BD9C59', label='Additional within 3 days')
    ax.invert_yaxis()
    ax.set(xlabel='Matched observations (%)', xlim=(0, 100))
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2)
    save(fig, figures, 'FigS11_date_agreement')


def plot_permutation(tables, figures):
    """S12: use the observed primary estimate and saved fixed-weight permutations."""
    perm = pd.read_csv(tables / 'permutation_diagnostic.csv').permuted_estimate.dropna()
    observed = pd.read_csv(tables / 'Fig03_binary_growth.csv').set_index('label').loc['Overall', 'estimate']
    if perm.empty:
        raise ValueError('No valid permutation estimates')
    fig, ax = plt.subplots(figsize=(6.5, 3.8), layout='constrained')
    ax.hist(perm, bins=20, color=GREY, label=f'Shuffled exposure (n = {len(perm):,})')
    ax.axvline(observed, color=ORANGE, lw=1.8, label=f'Observed: {observed:.2f}')
    ax.set(xlabel='Estimated difference (km²/day)', ylabel='Permutations')
    ax.legend(frameon=False)
    save(fig, figures, 'FigS12_permutation_diagnostic')
    print(f'Permutation diagnostic: n={len(perm)}, mean={perm.mean():.4f}, '
          f'95% range=[{perm.quantile(.025):.4f}, {perm.quantile(.975):.4f}], observed={observed:.4f}')
