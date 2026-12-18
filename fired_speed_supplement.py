"""Supplementary FIRED speed analysis using the saved spatial crosswalk.

Run from the repository root after match_fired_speed.py. No spatial rematching,
changes to primary data, or changes to primary outputs are made.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from src.data import prepare, CONFS, CLASSES, offset
from src.models import fit, impute, weights, within, contrast
from src.dose import gps, wcorr
from src.figures import style, save, PALETTE
from robustness import spline_columns
import matplotlib.pyplot as plt

GROUPS = ['Overall', 'Intermix', 'Interface'] + list(CLASSES.values())
COLORS = {**PALETTE, 'Intermix': '#62432D', 'Interface': '#BD9C59'}
STRICT = '95% daily and preceding polygons'


def subset(d, group):
    if group == 'Overall':
        return d.copy()
    if group in ['Intermix', 'Interface']:
        return d[d.wui_class.ne('') & d.intermix.eq(int(group == 'Intermix'))].copy()
    key = next(k for k, v in CLASSES.items() if v == group)
    return d[d.wui_class.eq(key)].copy()


def strict(d, cutoff=.95, event=.75):
    return (d.iou.ge(cutoff) & d.previous_iou.ge(cutoff)
            & d.event_iou.ge(event) & d.event_consistent.eq(True)
            & d.previous_pair_agrees.eq(True) & d.valid_speed.eq(True)
            & np.isfinite(d.fire_speed) & d.fire_speed.ge(0))


def load_data(path):
    a = prepare()
    for c in ['did', 'id']:
        a[c] = a[c].astype('string').str.replace(r'^([0-9]+)\.0+$', r'\1', regex=True)
    m = pd.read_csv(path, dtype={c: 'string' for c in ['did','id','speed_id','speed_did','prev_did','speed_prev_did']})
    for c in ['date', 'prev_date', 'speed_prev_date']:
        m[c] = pd.to_datetime(m[c], errors='raise').dt.normalize()
    for c in ['event_consistent', 'previous_pair_agrees', 'valid_speed']:
        if not m[c].isin([True, False]).all():
            raise ValueError(f'Unexpected boolean values in {c}')
    if m.did.duplicated().any() or m.speed_did.duplicated().any():
        raise ValueError('Crosswalk not one-to-one')
    check = a[['did','id','date']].merge(m[['did','id','date']], on='did', suffixes=('_old','_match'), validate='one_to_one')
    if len(check) != len(m) or not (check.id_old.eq(check.id_match) & check.date_old.eq(check.date_match)).all():
        raise ValueError('Saved matches do not agree with original archive IDs/dates')
    # Exact-calendar history from the entire archive, before selecting speed days.
    a['prior_growth'] = offset(a, ['growth_raw'], -1).growth_raw
    a['prev_mapped_did'] = a.groupby('id').did.shift()
    a = a.merge(m.drop(columns=['id','date']), on='did', how='left', validate='one_to_one')
    # Prior speed is itself spatially validated, not a lag over the filtered sample.
    prev = a.loc[strict(a) & a.speed_gap_days.eq(1), ['did','fire_speed','speed_did','speed_id']].set_index('did')
    a['prior_speed'] = a.prev_did.map(prev.fire_speed)
    same = a.prev_did.map(prev.speed_did).eq(a.speed_prev_did).fillna(False)
    same &= a.prev_did.map(prev.speed_id).eq(a.speed_id).fillna(False)
    a.loc[~(same & a.speed_gap_days.eq(1)), 'prior_speed'] = np.nan
    return a[a.agreement].reset_index(drop=True)


def enough(d):
    return len(d) >= 30 and d.groupby('id').treated.nunique().eq(2).sum() >= 10


def binary(d, label, group, conf=CONFS, outcome='fire_speed'):
    d = d.reset_index(drop=True)
    r = dict(sample=label, group=group, outcome=outcome, n=len(d), fires=d.id.nunique())
    if not enough(d):
        return dict(**r, error='Insufficient within-fire treatment variation')
    try:
        est, b = fit(d, conf, y=outcome)
        r.update(est, max_abs_smd=b.smd_after.abs().max())
    except (ValueError, np.linalg.LinAlgError) as exc:
        r['error'] = str(exc)
    return r


def relative_ci(d, nboot, rng):
    """Fire-cluster bootstrap conditional on fitted IPW, matching primary analysis."""
    d = d.reset_index(drop=True)
    x = impute(d, CONFS)
    w, _ = weights(d, x)
    X = pd.concat([d[['treated']], x], axis=1)
    beta, _, Y, Z, _ = within(d.fire_speed, X, d.id, w)
    clusters = list(d.groupby('id').indices.values())
    G, p = len(clusters), Z.shape[1]
    xx, xy = np.zeros((G,p*p)), np.zeros((G,p))
    num, den = np.zeros(G), np.zeros(G)
    y = d.fire_speed.to_numpy()
    control = d.treated.eq(0).to_numpy()
    for j, ix in enumerate(clusters):
        z = Z[ix] * np.sqrt(w[ix,None])
        xx[j] = (z.T @ z).ravel()
        xy[j] = z.T @ (Y[ix] * np.sqrt(w[ix]))
        c = ix[control[ix]]
        num[j], den[j] = w[c] @ y[c], w[c].sum()
    baseline = num.sum()/den.sum()
    draws = []
    for _ in range(nboot):
        m = np.bincount(rng.integers(G, size=G), minlength=G)
        if m @ den <= 0 or m @ num <= 0:
            continue
        mat = (m @ xx).reshape(p,p)
        # Reject replicates with no identifiable treatment coefficient.
        if mat[0,0] <= 1e-12:
            continue
        b = np.linalg.lstsq(mat, m @ xy, rcond=1e-10)[0][0]
        draws.append(100*b/(m @ num/(m @ den)))
    lo, hi = np.percentile(draws,[2.5,97.5]) if draws else (np.nan,np.nan)
    return dict(baseline_km_day=baseline, relative_pct=100*beta[0]/baseline if baseline>0 else np.nan,
                relative_ci_lo=lo, relative_ci_hi=hi, bootstrap_valid=len(draws))


def interaction(d, label, conf=CONFS, outcome='fire_speed'):
    """Same configuration interaction as src.models.interaction, with selectable outcome."""
    d = d[d.wui_class.ne('')].reset_index(drop=True)
    if not all(enough(subset(d,g)) for g in ['Intermix','Interface']):
        return [dict(sample=label,outcome=outcome,error='Insufficient configuration support')]
    x = impute(d, conf)
    w = np.zeros(len(d))
    for level in (0,1):
        i = d.intermix.eq(level)
        w[i], _ = weights(d.loc[i], x.loc[i])
    X = pd.concat([d[['treated','intermix']], (d.treated*d.intermix).rename('interaction'),x],axis=1)
    b,c,*_ = within(d[outcome], X,d.id,w)
    v = np.zeros(len(b)); v[0] = 1
    z = v.copy(); z[2] = 1
    return [dict(sample=label,outcome=outcome,group=g,n=len(d),fires=d.id.nunique(),**contrast(b,c,k))
            for g,k in [('Interface',v),('Intermix',z),('Intermix minus interface',z-v)]]


def history_models(d):
    rows, interactions = [], []
    # Same-sample comparisons; complete original covariates as in main SI progression tests.
    for label, cols in [('Prior area and growth',['prior_area','prior_growth']),
                        ('Prior area, growth and speed',['prior_area','prior_growth','prior_speed'])]:
        g = d.dropna(subset=CONFS+cols).copy()
        g = g[g.groupby('id').id.transform('size').gt(1)].reset_index(drop=True)
        print(label, len(g), 'fire-days', flush=True)
        for group in ['Overall','Intermix','Interface']:
            s = subset(g,group).reset_index(drop=True)
            if not enough(s):
                rows.append(dict(sample=label,group=group,n=len(s),error='Insufficient within-fire treatment variation'))
                continue
            spl = [name for col in cols for name in spline_columns(s,col)]
            for spec, conf in [('Original controls',CONFS),('Spline progression',CONFS+spl)]:
                for outcome in ['growth','fire_speed']:
                    r = binary(s,label,group,conf,outcome)
                    rows.append(dict(specification=spec,**r))
        if enough(g):
            spl = [name for col in cols for name in spline_columns(g,col)]
            for spec, conf in [('Original controls',CONFS),('Spline progression',CONFS+spl)]:
                try:
                    interactions.extend(dict(specification=spec,**r) for r in interaction(g,label,conf))
                except (ValueError,np.linalg.LinAlgError) as exc:
                    interactions.append(dict(sample=label,specification=spec,error=str(exc)))
    return rows,interactions


def dose_models(d, cap):
    """Reuse existing GPS, fixed original positive-dose support cutoff; no zero-dose contrasts."""
    rows, balances, counts, hist = [], [], [], []
    for group in GROUPS:
        s = subset(d,group)
        positive = s[s.bui_m2.gt(0)]
        g = positive[positive.bui_m2.le(cap)].reset_index(drop=True)
        counts.append(dict(group=group,all_days=len(s),positive_days=len(positive),retained=len(g),excluded=len(positive)-len(g),cap_m2=cap))
        print('GPS',group,len(g),flush=True)
        if len(g)<50 or g.id.nunique()<10 or g.bui_m2.nunique()<3:
            rows.append(dict(group=group,n=len(g),error='Insufficient positive-dose support'))
            continue
        w, raw, wcap = gps(g)
        x = g.bui_m2.to_numpy()/1000
        X = sm.add_constant(x)
        xx = impute(g,CONFS)
        corr = [dict(group=group,covariate=c,r_before=wcorr(x,xx[c].to_numpy(),np.ones(len(g))),r_after=wcorr(x,xx[c].to_numpy(),w)) for c in CONFS]
        balances.extend(corr)
        meta = dict(group=group,n=len(g),fires=g.id.nunique(),min_bui_m2=g.bui_m2.min(),max_bui_m2=g.bui_m2.max(),max_abs_r=max(abs(c['r_after']) for c in corr),weights_capped=int((raw>wcap).sum()),ess=w.sum()**2/(w@w))
        for outcome in ['growth','fire_speed']:
            y = g[outcome].to_numpy()
            r = sm.WLS(y,X,weights=w).fit(cov_type='cluster',cov_kwds={'groups':g.id})
            rows.append(dict(**meta,outcome=outcome,estimator='GPS',estimate=r.params[1],se=r.bse[1],ci_lo=r.params[1]-1.96*r.bse[1],ci_hi=r.params[1]+1.96*r.bse[1],p=r.pvalues[1]))
            try:
                design = pd.concat([pd.Series(x,name='dose'),xx],axis=1)
                b,c,*_ = within(y,design,g.id,w)
                rows.append(dict(**meta,outcome=outcome,estimator='GPS-FE',**contrast(b,c,[1]+[0]*xx.shape[1])))
            except ValueError as exc:
                rows.append(dict(**meta,outcome=outcome,estimator='GPS-FE',error=str(exc)))
        if group in ['Overall','Intermix','Interface']:
            h = g.dropna(subset=CONFS+['prior_area','prior_growth','prior_speed']).copy()
            h = h[h.groupby('id').id.transform('size').gt(1)].reset_index(drop=True)
            if len(h)<30 or h.groupby('id').bui_m2.nunique().gt(1).sum()<10:
                hist.append(dict(group=group,n=len(h),error='Insufficient within-fire dose variation'))
                continue
            spl = [name for col in ['prior_area','prior_growth','prior_speed'] for name in spline_columns(h,col)]
            for spec,conf in [('Original controls',CONFS),('Spline progression',CONFS+spl)]:
                design = pd.concat([h.bui_m2.div(1000).rename('dose'),impute(h,conf)],axis=1)
                for outcome in ['growth','fire_speed']:
                    try:
                        b,c,*_ = within(h[outcome],design,h.id,np.ones(len(h)))
                        hist.append(dict(group=group,specification=spec,outcome=outcome,n=len(h),fires=h.id.nunique(),**contrast(b,c,[1]+[0]*(design.shape[1]-1))))
                    except ValueError as exc:
                        hist.append(dict(group=group,specification=spec,outcome=outcome,n=len(h),error=str(exc)))
    return rows,balances,counts,hist


def sensitivity(a,d):
    rows=[]
    for cutoff in [.50,.75,.90,.95,.99]:
        g=a[strict(a,cutoff)]
        for outcome in ['growth','fire_speed']:
            rows.append(binary(g,f'IoU ≥ {cutoff:.2f}','Overall',outcome=outcome))
    for label,g in [('Event IoU ≥ 0.90',a[strict(a,event=.90)]),('Consecutive calendar dates',d[d.speed_gap_days.eq(1)])]:
        for outcome in ['growth','fire_speed']:
            rows.append(binary(g,label,'Overall',outcome=outcome))
    # Fixed matched cohort; only speed outcome is capped, never delete high speeds.
    q = d.fire_speed.quantile(.995)
    g=d.copy();g['fire_speed']=g.fire_speed.clip(upper=q)
    rows.append(dict(cap_km_day=q,**binary(g,'Speed capped at 99.5th percentile','Overall')))
    for threshold in [0,10,50,100,250,500,1000,5000]:
        g=d.copy();g['treated']=(g.bui_m2.gt(0) if threshold==0 else g.bui_m2.ge(threshold)).astype(int)
        rows.append(dict(threshold_m2=threshold,**binary(g,'Any positive BUI' if threshold==0 else f'BUI ≥ {threshold} m²','Overall')))
    return rows


def make_figure(out):
    style()
    plt.rcParams.update({'font.size':12,'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11})
    b=pd.read_csv(out/'binary.csv'); s=pd.read_csv(out/'sensitivity.csv'); h=pd.read_csv(out/'progression.csv'); d=pd.read_csv(out/'dose.csv')
    fig,axs=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    def forest(ax, df, labels, title, xlabel, colors=None):
        ax.axvline(0,color='.55',ls='--',lw=1); ax.grid(axis='x',alpha=.18)
        for i,(_,r) in enumerate(df.iterrows()):
            if not np.isfinite(r.get('estimate',np.nan)):
                continue
            ax.errorbar(r.estimate,i,xerr=[[max(0,r.estimate-r.ci_lo)],[max(0,r.ci_hi-r.estimate)]],fmt='o',capsize=3,color=(colors[i] if colors else '#283A48'),markersize=5.5)
        ax.set_yticks(range(len(labels)),labels);ax.invert_yaxis();ax.set_title(title,loc='left',fontweight='bold');ax.set_xlabel(xlabel);ax.spines[['right','top']].set_visible(False)
    g=b[(b.outcome=='fire_speed') & b['sample'].eq(STRICT)].set_index('group').reindex(GROUPS).reset_index()
    forest(axs[0,0],g,GROUPS,'A  Building exposure','Difference in linear spread rate\n(km/day)',[COLORS[k] for k in GROUPS])
    labels=['IoU ≥ 0.90','IoU ≥ 0.95','IoU ≥ 0.99','Event IoU ≥ 0.90','Consecutive calendar dates','Speed capped at 99.5th percentile']
    g=s[s.outcome.eq('fire_speed')].set_index('sample').reindex(labels).reset_index()
    forest(axs[0,1],g,['90% daily / prior IoU','95% daily / prior IoU','99% daily / prior IoU','90% event IoU','Consecutive days','99.5% spread-rate cap'],'B  Matching and outcome sensitivity','Difference in linear spread rate\n(km/day)')
    g=h[(h.outcome=='fire_speed') & h.group.eq('Overall')].copy()
    labels=[('Area + growth' if r['sample']=='Prior area and growth' else 'Area + growth + spread rate')+'\n'+('Original controls' if r.specification=='Original controls' else 'Spline controls') for _,r in g.iterrows()]
    forest(axs[1,0],g,labels,'C  Prior fire progression','Difference in linear spread rate\n(km/day)',['#777777' if x=='Original controls' else '#216C55' for x in g.specification])
    g=d[(d.outcome=='fire_speed') & d.estimator.eq('GPS')].set_index('group').reindex(GROUPS).reset_index()
    forest(axs[1,1],g,GROUPS,'D  Positive-dose response','Spread-rate slope\n(km/day per 1,000 m² BUI)',[COLORS[k] for k in GROUPS])
    # Export PDF even on installations using the earlier PNG/SVG-only save.
    plt.rcParams['pdf.fonttype'] = 42
    fig.savefig(out/'FigS13_fired_speed.pdf', dpi=600, transparent=True, bbox_inches='tight', pad_inches=.08)
    save(fig,out/'FigS13_fired_speed')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matches',type=Path,default=Path('results/fired_speed_checks/spatial/reciprocal_daily_matches.csv'))
    p.add_argument('--out',type=Path,default=Path('results/fired_speed_supplement'))
    p.add_argument('--bootstrap',type=int,default=200)
    args=p.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    a=load_data(args.matches);d=a[strict(a)].reset_index(drop=True)
    if not enough(d):
        raise ValueError('Insufficient strict spatial matches')
    print(f'Original: {len(a):,} days, {a.id.nunique():,} fires; strict matched: {len(d):,} days, {d.id.nunique():,} fires',flush=True)
    rng=np.random.default_rng(42);rows=[];rel=[]
    rows.append(binary(a,'Full original','Overall',outcome='growth'))
    later=a[a.prev_mapped_did.notna()]
    rows.append(binary(later,'Original excluding first mapped day','Overall',outcome='growth'))
    for group in GROUPS:
        g=subset(d,group)
        print('Binary',group,len(g),flush=True)
        for outcome in ['growth','fire_speed']:
            rows.append(binary(g,STRICT,group,outcome=outcome))
        if enough(g):
            try:
                rel.append(dict(group=group,n=len(g),fires=g.id.nunique(),**relative_ci(g,args.bootstrap,rng)))
            except (ValueError,np.linalg.LinAlgError) as exc:
                rel.append(dict(group=group,error=str(exc)))
    pd.DataFrame(rows).to_csv(out/'binary.csv',index=False)
    pd.DataFrame(rel).to_csv(out/'relative_speed.csv',index=False)
    ints=[]
    for outcome in ['growth','fire_speed']:
        ints.extend(interaction(d,STRICT,outcome=outcome))
    pd.DataFrame(ints).to_csv(out/'configuration_interaction.csv',index=False)
    h,hi=history_models(d)
    pd.DataFrame(h).to_csv(out/'progression.csv',index=False)
    pd.DataFrame(hi).to_csv(out/'progression_interaction.csv',index=False)
    cap=a.loc[a.bui_m2.gt(0),'bui_m2'].quantile(.95)
    dose,balance,counts,dh=dose_models(d,cap)
    for name,r in [('dose',dose),('dose_balance',balance),('dose_retention',counts),('dose_progression',dh),('sensitivity',sensitivity(a,d))]:
        pd.DataFrame(r).to_csv(out/f'{name}.csv',index=False)
    # Document selection by exposure and mapped age; no imputation of missing speed.
    selection=a.assign(matched=strict(a),later=a.prev_mapped_did.notna()).groupby(['treated','later'],dropna=False).agg(original=('did','size'),matched=('matched','sum')).reset_index()
    selection['retained_pct']=100*selection.matched/selection.original
    selection.to_csv(out/'selection.csv',index=False)
    # Numerical diagnostic only: confirm interpretation with dataset developer.
    q=d[d.fire_speed.gt(0)&d.speed_vec_dist.gt(0)&d.speed_gap_days.gt(0)].copy()
    for scale,divisor in [('distance / speed',1),('distance / gap / speed',q.speed_gap_days)]:
        print(scale, (q.speed_vec_dist/q.fire_speed/divisor).quantile([.05,.5,.95]).to_dict(),flush=True)
    meta=dict(original_days=len(a),matched_days=len(d),matched_fires=d.id.nunique(),mixed_fires=int(d.groupby('id').treated.nunique().eq(2).sum()),treated=int(d.treated.sum()),controls=int(d.treated.eq(0).sum()),dose_cap_m2=float(cap),bootstrap=args.bootstrap,matching='reciprocal daily IoU >= .95, previous IoU >= .95, event IoU >= .75, bidirectional event overlap share >= .90',speed_definition='Developmental FIRED maximum linear fire-front spread rate (km/day); supplied fire_speed used without additional normalization; units confirmed by user')
    source_info = args.matches.parent/'match_source.json'
    if source_info.exists():
        meta.update(json.loads(source_info.read_text()))
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    make_figure(out)
    for name in ['binary','relative_speed','configuration_interaction','progression','dose','sensitivity']:
        df=pd.read_csv(out/f'{name}.csv')
        cols=[c for c in ['sample','group','specification','estimator','outcome','n','estimate','ci_lo','ci_hi','baseline_km_day','relative_pct','relative_ci_lo','relative_ci_hi','max_abs_smd','max_abs_r','error'] if c in df]
        print('\n'+name+'\n'+df[cols].to_string(index=False),flush=True)
    print('\nOutputs:',out.resolve(),flush=True)

if __name__=='__main__':
    main()
