"""Shared IPW and weighted within-fire regression. No dense fire dummy matrix."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm


def impute(d, cols):
    x = d[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    miss = x.isna().astype(float).add_prefix('miss_')
    x = x.fillna(x.groupby(d.id).transform('median')).fillna(x.median()).fillna(0)
    return pd.concat([x, miss], axis=1)


def weights(d, x, t='treated', legacy=False):
    a = d[t].astype(int).to_numpy()
    if len(np.unique(a)) < 2:
        raise ValueError('Only one exposure class')
    xx = x.to_numpy()
    if not legacy:
        xx = StandardScaler().fit_transform(xx)
    lr = LogisticRegression(max_iter=2000, random_state=42).fit(xx, a)
    raw = lr.predict_proba(xx)[:, 1]
    p = np.clip(raw, 0.01, 0.99)
    w = np.where(a == 1, 1 / p, 1 / (1 - p))
    return (w / w.mean(), raw)


def demean(z, g, w):
    z = pd.DataFrame(z).reset_index(drop=True)
    g = pd.Series(np.asarray(g))
    w = pd.Series(w)
    means = z.mul(w, axis=0).groupby(g).transform('sum').div(w.groupby(g).transform('sum'), axis=0)
    return (z - means).to_numpy()


def within(y, x, g, w):
    """Weighted FWL plus fire-cluster sandwich, counting absorbed FE for CR1."""
    y = np.asarray(y, float)
    g = np.asarray(g)
    w = np.asarray(w, float)
    X = demean(x, g, w)
    Y = demean(y, g, w).ravel()
    Z = X * np.sqrt(w[:, None])
    target = Y * np.sqrt(w)
    beta, _, rank, _ = np.linalg.lstsq(Z, target, rcond=1e-10)
    resid = Y - X @ beta
    bread = np.linalg.pinv(Z.T @ Z, rcond=1e-12)
    scores = pd.DataFrame(X * (w * resid)[:, None]).groupby(g).sum().to_numpy()
    G = len(scores)
    N = len(Y)
    k = rank + G
    if G < 2 or N <= k:
        raise ValueError('Insufficient residual degrees of freedom')
    cov = bread @ (scores.T @ scores) @ bread * (G / (G - 1)) * ((N - 1) / (N - k))
    return (beta, cov, Y, X, rank)


def contrast(beta, cov, v):
    v = np.asarray(v)
    est = float(v @ beta)
    se = float(np.sqrt(max(0, v @ cov @ v)))
    return dict(
        estimate=est,
        se=se,
        ci_lo=est - 1.96 * se,
        ci_hi=est + 1.96 * se,
        p=2 * norm.sf(abs(est / se)) if se > 0 else np.nan
    )


def fit(d, conf, t='treated', y='growth', legacy=False):
    d = d.dropna(subset=[t, y]).reset_index(drop=True).copy()
    if d.groupby('id')[t].nunique().max() < 2:
        raise ValueError('No within-fire exposure contrast')
    x = impute(d, conf)
    w, p = weights(d, x, t, legacy)
    design = pd.concat([d[[t]].astype(float), x], axis=1)
    beta, cov, Y, X, rank = within(d[y], design, d.id, w)
    # Guard against nonidentified treatment after partialling out nuisance covariates.
    z = X * np.sqrt(w[:, None])
    residual = z[:, 0] - z[:, 1:] @ np.linalg.lstsq(z[:, 1:], z[:, 0], rcond=1e-10)[0]
    if np.linalg.norm(residual) < 1e-08:
        raise ValueError('Treatment collinear with fixed effects/covariates')
    r = contrast(beta, cov, [1] + [0] * (len(beta) - 1))
    a = d[t].to_numpy() == 1
    baseline = float(np.average(d.loc[~a, y], weights=w[~a]))
    r.update(
        n=len(d),
        fires=d.id.nunique(),
        mixed_fires=int(d.groupby('id')[t].nunique().eq(2).sum()),
        treated=int(a.sum()),
        controls=int((~a).sum()),
        baseline=baseline,
        relative_pct=r['estimate'] / baseline * 100 if baseline else np.nan,
        ps_outside=int(((p < 0.01) | (p > 0.99)).sum()),
        ess=float(w.sum() ** 2 / (w @ w))
    )
    balance = []
    for c in conf:
        v = x[c].to_numpy()
        sd = np.sqrt((v[a].var() + v[~a].var()) / 2)
        balance.append({
            'covariate': c,
            'smd_before': (v[a].mean() - v[~a].mean()) / sd if sd else 0,
            'smd_after': (np.average(v[a], weights=w[a]) - np.average(v[~a], weights=w[~a])) / sd if sd else 0
        })
    return (r, pd.DataFrame(balance))


def interaction(d, conf, legacy=False):
    d = d[d.wui_class != ''].reset_index(drop=True).copy()
    x = impute(d, conf)
    w = np.zeros(len(d))
    for level in (0, 1):
        i = d.intermix.eq(level)
        w[i], _ = weights(d.loc[i], x.loc[i], legacy=legacy)
    design = pd.concat([d[['treated', 'intermix']], (d.treated * d.intermix).rename('interaction'), x], axis=1)
    beta, cov, *_ = within(d.growth, design, d.id, w)
    v = np.zeros(len(beta))
    v[0] = 1
    inter = v.copy()
    inter[2] = 1
    diff = inter - v
    return pd.DataFrame([
        dict(label=label, **contrast(beta, cov, c), n=len(d), fires=d.id.nunique()) for label,
        c in [('Interface', v), ('Intermix', inter), ('Intermix minus interface', diff)]
    ])
