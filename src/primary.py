"""Binary encounter models, formal WUI interaction and relative growth estimates."""
import numpy as np
import pandas as pd
from .data import CONFS, CLASSES, WEATHER
from .models import fit, interaction, impute, weights, within

def estimate(d, label, conf=CONFS, t='treated', y='growth', legacy=False):
    try:
        result, b = fit(d, conf, t, y, legacy)
        print(label, round(result['estimate'], 4), flush=True)
        return (dict(label=label, outcome=y, **result), b)
    except ValueError as e:
        print(label, 'NOT ESTIMABLE:', e, flush=True)
        return (dict(label=label, outcome=y, error=str(e)), pd.DataFrame())

def primary(a, out, legacy=False):
    rows = []
    balances = []
    for key, label in [('', 'Overall')] + list(CLASSES.items()):
        sub = a if not key else a[a.wui_class == key]
        r, b = estimate(sub, label, legacy=legacy)
        rows.append(r)
        b['group'] = label
        balances.append(b)
    pd.DataFrame(rows).to_csv(out / 'Fig03_binary_growth.csv', index=False)
    pd.concat(balances).to_csv(out / 'binary_covariate_balance.csv', index=False)
    interaction(a, CONFS, legacy).to_csv(out / 'configuration_interaction.csv', index=False)
    return rows

def relative_growth(a, out, nboot=200, legacy=False):
    rng = np.random.default_rng(42)
    rows = []
    for key, label in [('', 'Overall')] + list(CLASSES.items()):
        d = (a if not key else a[a.wui_class == key]).reset_index(drop=True)
        if not len(d) or d.treated.nunique() < 2:
            continue
        x = impute(d, CONFS)
        w, _ = weights(d, x, legacy=legacy)
        X = pd.concat([d[['treated']], x], axis=1)
        beta, _, Y, Z, _ = within(d.growth, X, d.id, w)
        # Each cluster contributes its within-fire weighted sufficient statistics.
        groups = list(d.groupby('id').indices.values())
        G = len(groups)
        p = Z.shape[1]
        xx = np.empty((G, p * p))
        xy = np.empty((G, p))
        num = np.empty(G)
        den = np.empty(G)
        control = d.treated.eq(0).to_numpy()
        y = d.growth.to_numpy()
        for j, ix in enumerate(groups):
            z = Z[ix] * np.sqrt(w[ix, None])
            xx[j] = (z.T @ z).ravel()
            xy[j] = z.T @ (Y[ix] * np.sqrt(w[ix]))
            c = ix[control[ix]]
            num[j] = w[c] @ y[c]
            den[j] = w[c].sum()
        baseline = num.sum() / den.sum()
        point = 100 * beta[0] / baseline
        draws = []
        for _ in range(nboot):
            m = np.bincount(rng.integers(0, G, G), minlength=G)
            b = np.linalg.lstsq((m @ xx).reshape(p, p), m @ xy, rcond=1e-10)[0][0]
            base = m @ num / (m @ den) if m @ den > 0 else np.nan
            if np.isfinite(base) and base > 0:
                draws.append(100 * b / base)
        lo, hi = np.percentile(draws, [2.5, 97.5]) if draws else (np.nan, np.nan)
        rows.append(dict(
            label=label,
            estimate=point,
            ci_lo=lo,
            ci_hi=hi,
            bootstrap_valid=len(draws),
            baseline_km2_day=baseline,
            n=len(d),
            fires=G,
            method='Fire-cluster bootstrap conditional on fitted IPW'
        ))
        print('Relative effect', label, round(point, 2), flush=True)
    pd.DataFrame(rows).to_csv(out / 'relative_growth_bootstrap.csv', index=False)
