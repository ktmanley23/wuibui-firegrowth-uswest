"""Fire-specific IPW contrasts and the geographic shift (Figure 5).

The original per-fire estimator is a weighted difference of means, not a
fire-clustered regression. With one fire there is no cluster-based SE.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.data import prepare, ANALYSIS, CONFS, CLASSES, FT2_TO_M2
from src.models import impute, weights, within

PERIODS = [(2001, 2012), (2013, 2024)]
LABELS = ['2001–2012', '2013–2024']


def period(year):
    return np.select([year.between(*p) for p in PERIODS], LABELS, default='Outside')


def difference(y, t, w):
    return np.average(y[t], weights=w[t]) - np.average(y[~t], weights=w[~t])


def diagnostics(t, w, p):
    ess = lambda a: float(a.sum()**2 / (a @ a))
    return dict(outside_fraction=np.mean((p < .01) | (p > .99)),
                ess_treated=ess(w[t]), ess_control=ess(w[~t]))


def fire_estimates(d, legacy=False):
    rows = []
    d = d[d.agreement].copy()
    if not legacy:
        # Same pooled propensity model as the primary analysis, as a sensitivity.
        pooled_x = impute(d, CONFS)
        d['pooled_w'], d['pooled_p'] = weights(d, pooled_x)
        design = pd.concat([d[['treated']].astype(float), pooled_x], axis=1)
        beta, *_ = within(d.growth, design, d.id, d.pooled_w)
        # Estimate common covariate slopes across fires, then form per-fire
        # contrasts of adjusted outcomes. Avoid estimating 27+ slopes per fire.
        d['pooled_adjusted_growth'] = d.growth - pooled_x.to_numpy() @ beta[1:]
    for fid, g in d.groupby('id', sort=True):
        t = g.treated.to_numpy(bool)
        n1, n0 = int(t.sum()), int((~t).sum())
        counts = g.wui_class.value_counts().reindex(CLASSES, fill_value=0)
        cls = counts.idxmax() if counts.max() > 0 else ''
        r = dict(id=fid, ig_year=int(g.ig_date.iloc[0].year), n=len(g),
                 treated=n1, control=n0, wui_class=cls,
                 growth_raw_max=g.growth_raw.max(),
                 largest_did=g.loc[g.growth_raw.idxmax(), 'did'],
                 estimate=np.nan, eligible=False, reason='')
        if len(g) < 10 or min(n1, n0) == 0:
            r['reason'] = 'fewer than 10 days or no exposure contrast'
        else:
            x = impute(g, CONFS)
            if legacy:
                # Historical notebook: unscaled logistic model, 1000 ft²,
                # observation-based lags. Its reported SE used just one cluster.
                p = LogisticRegression(max_iter=1000, random_state=42).fit(x.to_numpy(), t).predict_proba(x.to_numpy())[:, 1]
                pp = np.clip(p, .01, .99)
                w = np.where(t, 1/pp, 1/(1-pp))
            else:
                w, p = weights(g, x)
            y = g.growth.to_numpy()
            r.update(estimate=difference(y, t, w), **diagnostics(t, w, p))
            if not legacy:
                pw = g.pooled_w.to_numpy()
                r['pooled_estimate'] = difference(y, t, pw)
                r['pooled_adjusted_estimate'] = difference(g.pooled_adjusted_growth.to_numpy(), t, pw)
                r['unweighted_estimate'] = difference(y, t, np.ones(len(g)))
                # Additional balance diagnostics, not another exclusion rule.
                sd = np.sqrt((x.loc[t, CONFS].var(ddof=0) + x.loc[~t, CONFS].var(ddof=0))/2)
                delta = np.average(x.loc[t, CONFS], axis=0, weights=w[t]) - np.average(x.loc[~t, CONFS], axis=0, weights=w[~t])
                r['max_abs_smd'] = np.max(np.abs(np.divide(delta, sd, out=np.zeros(len(sd)), where=sd.to_numpy()>0)))
            r['eligible'] = min(n1, n0) >= 5 and r['outside_fraction'] <= .20
            if not r['eligible']:
                r['reason'] = 'fewer than 5 days per exposure state' if min(n1, n0) < 5 else 'poor propensity overlap'
        rows.append(r)
    a = pd.DataFrame(rows)
    a['period'] = period(a.ig_year)
    return a


def describe(a, name, col='estimate'):
    a = a[a.period.isin(LABELS) & a[col].notna()].copy()
    rows = []
    for label, g in a.groupby('period', sort=False):
        v = g[col]
        rows.append(dict(model=name, period=label, fires=len(v), mean=v.mean(), median=v.median(), positive_pct=100*v.gt(0).mean(), q25=v.quantile(.25), q75=v.quantile(.75)))
    return rows


def compare(a, name, col='estimate', bootstrap=2000):
    # Independent resampling of fires within each period; conditional on the
    # estimated contrasts. Does not quantify individual fire-model uncertainty.
    a = a[a.period.isin(LABELS) & a[col].notna()]
    x, y = [a.loc[a.period.eq(p), col].to_numpy() for p in LABELS]
    if not len(x) or not len(y):
        return dict(model=name, difference=np.nan)
    rng = np.random.default_rng(42)
    sims = np.array([rng.choice(y, len(y)).mean()-rng.choice(x, len(x)).mean() for _ in range(bootstrap)])
    # Descriptive composition standardization using pooled shares of WUI classes
    # represented in both periods (not a causal time-trend estimate).
    tab = a.groupby(['wui_class','period'])[col].agg(['mean','size']).unstack()
    tab = tab.reindex(columns=pd.MultiIndex.from_product([['mean','size'], LABELS])).dropna()
    shares = tab['size'].sum(axis=1)
    adj = np.average(tab['mean'][LABELS[1]]-tab['mean'][LABELS[0]], weights=shares) if len(shares) else np.nan
    return dict(model=name, difference=y.mean()-x.mean(), ci_lo=np.quantile(sims,.025), ci_hi=np.quantile(sims,.975), median_difference=np.median(y)-np.median(x), composition_standardized_difference=adj, common_class_fires=int(shares.sum()))


def estimate(data, out):
    print('Historical estimator (1000 ft², at least 10 days, both exposure states)', flush=True)
    old = fire_estimates(prepare(data, threshold=1000*FT2_TO_M2, legacy=True), True)
    print('Updated estimator (100 m², calendar-day controls)', flush=True)
    new = fire_estimates(prepare(data))
    old.to_csv(out/'historical_fire_estimates.csv', index=False)
    new.to_csv(out/'fire_estimates.csv', index=False)
    strict = new[new.eligible].copy()
    same = old[old.id.isin(strict.id)]
    variants = [(old,'Historical implemented','estimate'),(new,'Updated, original implemented eligibility','estimate'),(strict,'Updated, documented eligibility','estimate'),(same,'Historical, same eligible fires','estimate'),(strict,'Updated, pooled propensity sensitivity','pooled_estimate'),(strict,'Updated, pooled covariate-adjusted sensitivity','pooled_adjusted_estimate'),(strict,'Updated, unweighted sensitivity','unweighted_estimate')]
    summary = pd.DataFrame([r for d,n,c in variants for r in describe(d,n,c)])
    contrasts = pd.DataFrame([compare(d,n,c) for d,n,c in variants])
    summary.to_csv(out/'period_summary.csv', index=False)
    contrasts.to_csv(out/'period_contrasts.csv', index=False)
    strict.groupby(['period','wui_class']).estimate.agg(['size','mean','median']).to_csv(out/'class_period_summary.csv')
    print(summary.to_string(index=False), '\n', contrasts.to_string(index=False), flush=True)
    print('Updated eligibility:',new.reason.replace('', 'Eligible').value_counts().to_dict(), flush=True)
    return new


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ANALYSIS)
    p.add_argument('--out',type=Path,default=Path('results/figure5'))
    p.add_argument('--states',type=Path,default=Path('data/external/tl_2023_us_state.zip'))
    p.add_argument('--estimate-only',action='store_true')
    p.add_argument('--figures-only',action='store_true')
    p.add_argument('--inputs',type=Path,default=Path('data/local_inputs.json'))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.estimate_only and args.figures_only:
        p.error('Choose one mode')
    new = pd.read_csv(args.out/'fire_estimates.csv') if args.figures_only else estimate(args.data,args.out)
    if not args.estimate_only:
        from src.figure5_maps import make_maps
        make_maps(new,args.inputs,args.states,args.out)


if __name__ == '__main__':
    main()
