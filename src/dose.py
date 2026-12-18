"""Continuous positive-dose analysis: marginal density weighting and support diagnostics."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import KernelDensity
from sklearn.model_selection import GroupKFold
from .data import CLASSES, CONFS
from .models import impute, within, contrast


def gps(d):
    x = impute(d, CONFS).to_numpy()
    dose = d.bui_m2.to_numpy()
    mu = GradientBoostingRegressor(
        n_estimators=400,
        max_depth=3,
        learning_rate=0.05,
        random_state=42
    ).fit(x, dose).predict(x)
    variance = GradientBoostingRegressor(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.05,
        random_state=42
    ).fit(x, (dose - mu) ** 2).predict(x)
    floor = np.percentile(variance[variance > 0], 5) if np.any(variance > 0) else 1e-06
    sd = np.sqrt(np.maximum(variance, floor))
    r = norm.pdf(dose, mu, sd)
    iqr = np.diff(np.percentile(dose, [25, 75]))[0]
    s = np.std(dose, ddof=1)
    bw = max(0.9 * min(s, iqr / 1.349 if iqr > 0 else s) * len(dose) ** (-0.2), 1e-06)
    f = np.exp(KernelDensity(bandwidth=bw).fit(dose[:, None]).score_samples(dose[:, None]))
    raw = f / np.maximum(r, 1e-12)
    cap = np.percentile(raw, 99)
    w = np.clip(raw, 0.01, max(0.01, cap))
    return (w / w.mean(), raw, cap)


def design(x, degree):
    return np.column_stack([x ** i for i in range(degree + 1)])


def wcorr(x, y, w):
    dx = x - np.average(x, weights=w)
    dy = y - np.average(y, weights=w)
    den = np.sqrt(np.average(dx ** 2, weights=w) * np.average(dy ** 2, weights=w))
    return np.average(dx * dy, weights=w) / den if den else 0.0


def run(a, out, nboot=200):
    pos = a[a.bui_m2 > 0].copy()
    cap = pos.bui_m2.quantile(0.95)
    trimmed = pos[pos.bui_m2 <= cap].copy()
    rows = []
    curves = []
    cv = []
    balances = []
    counts = []
    rng = np.random.default_rng(42)
    for key, label in [('', 'Overall')] + list(CLASSES.items()):
        pre = pos if not key else pos[pos.wui_class == key]
        d = trimmed if not key else trimmed[trimmed.wui_class == key]
        d = d.reset_index(drop=True)
        counts.append(dict(
            label=label,
            total_fire_days=len(a if not key else a[a.wui_class == key]),
            positive_days=len(pre),
            retained=len(d),
            excluded_dose=len(pre) - len(d),
            dose_cap_m2=cap
        ))
        if len(d) < 50 or d.id.nunique() < 5 or d.bui_m2.nunique() < 3:
            continue
        w, raw, wcap = gps(d)
        x = d.bui_m2.to_numpy() / 1000
        y = d.growth.to_numpy()
        ids = d.id.to_numpy()
        X = design(x, 1)
        res = sm.WLS(y, X, weights=w).fit(cov_type='cluster', cov_kwds={'groups': ids})
        g = np.linspace(x.min(), x.max(), 200)
        pred = design(g, 1) @ res.params
        # Resample fire clusters, conditional on original fitted GPS weights.
        idxs = list(d.groupby('id').indices.values())
        boots = []
        for _ in range(nboot):
            ix = np.concatenate([idxs[j] for j in rng.integers(0, len(idxs), len(idxs))])
            boots.append(design(g, 1) @ np.linalg.lstsq(
                X[ix] * np.sqrt(w[ix, None]),
                y[ix] * np.sqrt(w[ix]),
                rcond=None
            )[0])
        if boots:
            lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        else:
            se = np.sqrt(np.einsum('ij,jk,ik->i', design(g, 1), res.cov_params(), design(g, 1)))
            lo, hi = (pred - 1.96 * se, pred + 1.96 * se)
        rows.append(dict(
            label=label,
            n=len(d),
            fires=d.id.nunique(),
            slope_per_1000_m2=res.params[1],
            se=res.bse[1],
            p=res.pvalues[1],
            weights_capped=int((raw > wcap).sum()),
            weight_cap=wcap,
            min_bui_m2=x.min() * 1000,
            max_bui_m2=x.max() * 1000
        ))
        curves.append(pd.DataFrame(dict(label=label, bui_m2=g * 1000, predicted_growth=pred, ci_lo=lo, ci_hi=hi)))
        # Fixed GPS weights: held-out-fire comparison of response shapes, not end-to-end GPS cross-validation.
        splits = list(GroupKFold(n_splits=5).split(x, y, groups=ids))
        for deg in (1, 2, 3):
            scores = []
            for tr, te in splits:
                z = design(x, deg)
                beta = np.linalg.lstsq(z[tr] * np.sqrt(w[tr, None]), y[tr] * np.sqrt(w[tr]), rcond=None)[0]
                scores.append(np.sqrt(np.average((y[te] - z[te] @ beta) ** 2, weights=w[te])))
            cv.append(dict(label=label, degree=deg, weighted_rmse=np.mean(scores)))
        xx = impute(d, CONFS)
        for c in CONFS:
            balances.append(dict(
                label=label,
                covariate=c,
                r_before=wcorr(x, xx[c].to_numpy(), np.ones(len(d))),
                r_after=wcorr(x, xx[c].to_numpy(), w)
            ))
        # Alternative within-fire positive-dose slope with adjustment, not a contrast with zero exposure.
        try:
            beta, cov, *_ = within(y, pd.concat([pd.Series(x, name='dose'), xx], axis=1), ids, w)
            r = contrast(beta, cov, [1] + [0] * xx.shape[1])
            rows[-1].update({'within_fire_' + k: v for k, v in r.items()})
        except ValueError as e:
            rows[-1]['within_fire_error'] = str(e)
        print('GPS', label, len(d), flush=True)
    for name, data in [
        ('dose_summary', rows),
        ('dose_model_comparison', cv),
        ('dose_balance', balances),
        ('dose_sample_retention', counts)
    ]:
        pd.DataFrame(data).to_csv(out / f'{name}.csv', index=False)
    if curves:
        pd.concat(curves).to_csv(out / 'dose_curves.csv', index=False)
