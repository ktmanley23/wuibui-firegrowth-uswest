"""Sensitivity analyses for daily building encounters and fire growth."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.preprocessing import SplineTransformer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from src.data import ANALYSIS, DAILY, CONFS, WEATHER, VEG, AGE, FT2_TO_M2, prepare, load_csv, offset, add_age, weather_features
from src.models import fit, within, contrast, impute, weights, demean
from src.primary import estimate
from src.figures import save

# 1. Calendar timing, geometry, thresholds and environmental adjustment

def calendar_timing(a, out, legacy=False):
    d = a.copy()
    rows = []
    geo = []
    for k in (-2, -1, 1, 2):
        d[f't{k:+}'] = offset(d, ['treated'], k).treated
    d['prior_growth'] = offset(d, ['growth_raw'], -1).growth_raw
    d['entry'] = d.treated.eq(1) & d['t-1'].eq(0)
    for k in (-2, -1, 1, 2):
        sub = d[d[f't{k:+}'].notna()]
        rows.append(estimate(sub, f'Same-day on {k:+} day sample', legacy=legacy)[0])
        rows.append(estimate(sub, f'Exposure t{k:+}', t=f't{k:+}', legacy=legacy)[0])
    common = d.dropna(subset=['t-2', 't-1', 't+1', 't+2'])
    for k in ['treated', 't-2', 't-1', 't+1', 't+2']:
        rows.append(estimate(common, f'Common all-offset sample: {k}', t=k, legacy=legacy)[0])
    rows.append(estimate(d[~d.entry], 'Exclude entry days', legacy=legacy)[0])
    rows.append(estimate(d[d['t-1'].eq(d.treated)], 'Stable status on consecutive days', legacy=legacy)[0])
    pd.DataFrame(rows).to_csv(out / 'timing_sensitivity.csv', index=False)
    common = d.dropna(subset=['t-1'])
    for t in ['treated', 't-1']:
        for y in ['growth', 'sqrt_growth']:
            geo.append(estimate(common, f'{t}: {y}, prior size', CONFS + ['sqrt_prior_area'], t, y, legacy)[0])
        geo.append(estimate(
            common,
            f'{t}: prior size and growth',
            CONFS + ['sqrt_prior_area', 'prior_growth'],
            t,
            'growth',
            legacy
        )[0])
    pd.DataFrame(geo).to_csv(out / 'geometry_sensitivity.csv', index=False)


def measurement_sensitivity(a, full, out, legacy=False):
    rows = []
    for thr in [0, 10, 50, 100, 250, 500, 1000, 5000]:
        d = a.copy()
        d['threshold'] = (d.bui_m2.gt(0) if thr == 0 else d.bui_m2.ge(thr)).astype(int)
        rows.append(estimate(d, f'BUI threshold {thr} m² (0 = any)', t='threshold', legacy=legacy)[0])
    pd.DataFrame(rows).to_csv(out / 'threshold_sensitivity.csv', index=False)
    rows = []
    for days in [-2, -1, 1, 2]:
        d = full.copy()
        shift = offset(d, WEATHER, days)
        d[WEATHER] = shift
        d = weather_features(d, legacy=False)
        d = d[d.agreement & shift.notna().all(axis=1)]
        ids = d.index
        b = full.loc[ids]
        rows.append(estimate(b, f'Unshifted, offset {days:+} common sample', legacy=legacy)[0])
        rows.append(estimate(d, f'Weather t{days:+} (observed dates only)', legacy=legacy)[0])
    for cutoff in [0.25, 0.5, 1]:
        rows.append(estimate(
            a[a.growth_raw >= cutoff],
            f'Exclude growth < {cutoff} km² (outcome-selected diagnostic)',
            legacy=legacy
        )[0])
    for fraction in [0.01, 0.05]:
        d = a.copy()
        final = d.groupby('id').growth_raw.transform('sum')
        origin = d.date.where(d.cum_area >= fraction * final).groupby(d.id).transform('min')
        age = (d.date - origin).dt.days
        add_age(d, age, legacy)
        rows.append(estimate(d, f'Age from {fraction:.0%} of mapped final area', legacy=legacy)[0])
    # Non-overlapping calendar windows: require all mapped dates; do not fill absence with zero.
    for n in [2, 3]:
        d = a.copy()
        d['window'] = (d.date - d.groupby('id').date.transform('min')).dt.days // n
        aggs = {c: 'mean' for c in CONFS}
        aggs.update(growth_raw='sum', bui_m2='sum', treated='max', date='size')
        windows = d.groupby(['id', 'window'], as_index=False).agg(aggs)
        windows = windows[windows.date.eq(n)].copy()
        windows['growth'] = windows.growth_raw / n
        windows['growth'] = windows.growth.clip(upper=windows.growth.quantile(0.995))
        rows.append(estimate(windows, f'{n}-day complete windows: any threshold-exposed day', legacy=legacy)[0])
    pd.DataFrame(rows).to_csv(out / 'burn_date_sensitivity.csv', index=False)
    # Origin, ablation, same-day overlap selection, negative controls
    rows = []
    origin = full.sort_values('date').groupby('id').first()
    wild = origin.index[~origin.in_wui & origin.bui_m2.eq(0)]
    for label, sub in [
        ('Wildland origin', a[a.id.isin(wild)]),
        ('WUI or BUI origin', a[~a.id.isin(wild)]),
        ('At least one same-day WUI and BUI overlap', a[a.coincident])
    ]:
        rows.append(estimate(sub, label, legacy=legacy)[0])
    for label, conf in [
        ('Unadjusted FE', []),
        ('Age', AGE),
        ('Age + vegetation + terrain', AGE + VEG + ['slope_mean']),
        ('Full', CONFS)
    ]:
        if not conf:
            # intercept-only propensity (constant feature) plus fire FE
            sub = a.assign(constant=1.0)
            conf = ['constant']
        else:
            sub = a
        rows.append(estimate(sub, label, conf, legacy=legacy)[0])
    pd.DataFrame(rows).to_csv(out / 'origin_and_ablation.csv', index=False)

# 2. First encounter, repeated exposure and transitions

PRE = ['pre_' + c for c in WEATHER + VEG + ['slope_mean']] + AGE
HIST = ['prior_size', 'prior_growth']

def attach_history(d, h, threshold, units):
    h = h.sort_values(['id', 'date']).copy()
    h['mapped_bui'] = pd.to_numeric(h.bui_sum, errors='raise') * (FT2_TO_M2 if units == 'ft2' else 1)
    h['mapped_growth'] = pd.to_numeric(h.dy_ar_km2, errors='raise')
    if h[['mapped_bui', 'mapped_growth']].isna().any().any() or h[['mapped_bui', 'mapped_growth']].lt(0).any().any():
        raise ValueError('Missing or negative history values')
    h['first_mapped'] = h.groupby('id').date.transform('min')
    prior = h.groupby('id').mapped_growth.cumsum() - h.mapped_growth
    h['prior_size'] = np.log1p(prior)
    h['sqrt_area_growth'] = np.sqrt(prior + h.mapped_growth) - np.sqrt(prior)
    for k in (-2, -1, 1, 2):
        h[f'growth_{k:+}'] = offset(h, ['mapped_growth'], k).mapped_growth
    h['size_before_previous'] = offset(h, ['prior_size'], -1).prior_size
    for name, exposed in [('any', h.mapped_bui.gt(0)), ('threshold', h.mapped_bui.ge(threshold))]:
        first = h.date.where(exposed).groupby(h.id).transform('min')
        h[f'day_{name}'] = (h.date - first).dt.days
    cols = [
        'id',
        'did',
        'date',
        'first_mapped',
        'mapped_bui',
        'mapped_growth',
        'prior_size',
        'sqrt_area_growth',
        'size_before_previous',
        'day_any',
        'day_threshold'
    ] + [f'growth_{k:+}' for k in (-2, -1, 1, 2)]
    z = d.merge(h[cols], on=['id', 'did', 'date'], how='left', validate='one_to_one', indicator=True)
    if not z._merge.eq('both').all() or not np.allclose(z.bui_m2, z.mapped_bui) or (not np.allclose(z.growth_raw, z.mapped_growth)):
        raise ValueError('Daily archives do not agree on matched exposure and growth')
    z['sqrt_area_growth'] = z.sqrt_area_growth.clip(upper=z.sqrt_area_growth.quantile(0.995))
    z['prior_growth'] = np.log1p(z['growth_-1'])
    z['prior_size_sqrt'] = np.sqrt(np.expm1(z.prior_size))
    z['pre_encounter_growth'] = np.log1p(z['growth_-2'])
    prev = offset(z, WEATHER + VEG + ['slope_mean'], -1)
    for c in prev:
        z['pre_' + c] = prev[c]
    return z.drop(columns='_merge')

def risk_sets(d, definition):
    e = d[f'day_{definition}']
    prior = d['growth_-1'].notna()
    first = d.loc[(e.isna() | e.le(0)) & prior].copy()
    first['test_t'] = first[f'day_{definition}'].eq(0).astype(int)
    pre = d.loc[(e.isna() | e.lt(0)) & prior].copy()
    lead1 = pre.loc[pre['growth_+1'].notna()].copy()
    lead1['test_t'] = lead1[f'day_{definition}'].eq(-1).astype(int)
    lead2 = pre.loc[pre[['growth_+1', 'growth_+2']].notna().all(axis=1)].copy()
    lead2['test_t'] = lead2[f'day_{definition}'].isin([-1, -2]).astype(int)
    # Today's exposure is downstream of yesterday's encounter; do not condition on it.
    lag = d.loc[(e.isna() | e.le(1)) & prior & d['growth_-2'].notna()].copy()
    lag['test_t'] = lag[f'day_{definition}'].eq(1).astype(int)
    return (first, lead1, lead2, lag)

def encounter_model(d, t, y, conf, weighted):
    d = d[d.groupby('id').id.transform('size').gt(1)].reset_index(drop=True)
    mixed = int(d.groupby('id')[t].nunique().eq(2).sum())
    if mixed < 2:
        raise ValueError('Insufficient within-fire exposure variation')
    if weighted:
        r, b = fit(d, conf, t, y)
        r['max_abs_smd_after'] = b.smd_after.abs().max()
    else:
        beta, cov, _, X, _ = within(d[y], d[[t] + conf], d.id, np.ones(len(d)))
        residual = X[:, 0] - X[:, 1:] @ np.linalg.lstsq(X[:, 1:], X[:, 0], rcond=1e-10)[0]
        if np.linalg.norm(residual) < 1e-08:
            raise ValueError('Exposure collinear with controls')
        r = contrast(beta, cov, [1] + [0] * len(conf))
        r.update(
            n=len(d),
            fires=d.id.nunique(),
            mixed_fires=mixed,
            treated=int(d[t].sum()),
            controls=int(d[t].eq(0).sum())
        )
    return r

def ladder(d, label, t, rows, cohort, definition, y='growth', specs=None):
    if specs is None:
        specs = [
            ('original', CONFS),
            ('prior size + growth', CONFS + HIST),
            ('previous-day landscape/weather + history', PRE + HIST)
        ]
    cols = list(dict.fromkeys([t, y] + [c for _, conf in specs for c in conf]))
    common = d.dropna(subset=cols).copy()
    for name, conf in specs:
        for weighted in (False, True):
            r = dict(
                cohort=cohort,
                definition=definition,
                test=label,
                model=name,
                estimator='IPW-FE' if weighted else 'FE',
                outcome=y,
                eligible_rows=len(d),
                common_rows=len(common)
            )
            try:
                r.update(encounter_model(common, t, y, conf, weighted))
            except ValueError as exc:
                r['error'] = str(exc)
            rows.append(r)
    print(cohort, definition, label, 'common', len(common), flush=True)

def trajectory(d, definition, cohort):
    """Balanced calendar windows; descriptive FE contrasts, not absorbing-treatment DiD."""
    rows = []
    desc = []
    e = f'day_{definition}'
    for end in (-1, 0, 3):
        a = d[d[e].between(-3, end)].dropna(subset=CONFS + ['growth']).copy()
        counts = a.groupby('id')[e].nunique()
        a = a[a.id.isin(counts[counts.eq(end + 4)].index)].reset_index(drop=True)
        if a.id.nunique() < 3:
            continue
        for k, g in a.groupby(e):
            desc.append(dict(
                cohort=cohort,
                definition=definition,
                window_end=end,
                event_day=k,
                fires=g.id.nunique(),
                mean_growth=g.growth.mean(),
                mean_raw_growth=g.growth_raw.mean(),
                median_growth=g.growth_raw.median(),
                positive_bui_share=g.bui_m2.gt(0).mean(),
                threshold_share=g.treated.mean()
            ))
        ev = [f'event_{k:+}' for k in range(-2, end + 1)]
        for k, c in zip(range(-2, end + 1), ev):
            a[c] = a[e].eq(k).astype(float)
        for name, conf in [('unadjusted', []), ('original controls', CONFS)]:
            beta, cov, _, X, _ = within(a.growth, a[ev + conf], a.id, np.ones(len(a)))
            ok = []
            for j in range(len(ev)):
                z = np.delete(X, j, axis=1)
                ok.append(np.linalg.norm(X[:, j] - z @ np.linalg.lstsq(z, X[:, j], rcond=1e-10)[0]) > 1e-08)
            V = cov[:2, :2]
            p = float(chi2.sf(beta[:2] @ np.linalg.pinv(V) @ beta[:2], 2)) if all(ok[:2]) and np.linalg.matrix_rank(V) == 2 else np.nan
            base = dict(
                cohort=cohort,
                definition=definition,
                window_end=end,
                model=name,
                n=len(a),
                fires=a.id.nunique(),
                joint_pretrend_p=p
            )
            rows.append(dict(**base, event_day=-3, estimate=0, ci_lo=0, ci_hi=0))
            for j, k in enumerate(range(-2, end + 1)):
                if not ok[j]:
                    continue
                v = np.zeros(len(beta))
                v[j] = 1
                r = dict(**base, event_day=k, **contrast(beta, cov, v))
                if k >= 0 and ok[1]:
                    v[1] -= 1
                    r.update({'vs_day_minus1_' + key: val for key, val in contrast(beta, cov, v).items()})
                rows.append(r)
    return (rows, desc)

def transitions(a, cohort):
    """Joint previous/current exposure contrasts, with 0→0 as reference."""
    a = a.copy()
    a['lag_t'] = offset(a, ['treated'], -1).treated
    a = a.dropna(subset=['lag_t', 'growth'] + CONFS + HIST).reset_index(drop=True)
    a = a[a.groupby('id').id.transform('size').gt(1)].reset_index(drop=True)
    keys = ['entry', 'exit', 'continued']
    for key, old, new in [('entry', 0, 1), ('exit', 1, 0), ('continued', 1, 1)]:
        a[key] = ((a.lag_t == old) & (a.treated == new)).astype(float)
    rows = []
    for name, conf in [
        ('original', CONFS),
        ('prior size + growth', CONFS + HIST),
        ('previous-day landscape/weather + history', PRE + HIST)
    ]:
        g = a.dropna(subset=conf)
        beta, cov, _, X, _ = within(g.growth, g[keys + conf], g.id, np.ones(len(g)))
        for label, v3 in [
            ('entry vs unexposed (01−00)', [1, 0, 0]),
            ('exit vs unexposed (10−00)', [0, 1, 0]),
            ('continued vs exit (11−10)', [0, -1, 1]),
            ('continued vs entry (11−01)', [-1, 0, 1])
        ]:
            v = np.r_[v3, np.zeros(len(conf))]
            # Check contrast belongs to the estimable row space.
            if not np.allclose(v, np.linalg.pinv(X) @ X @ v, atol=1e-06):
                continue
            rows.append(dict(
                cohort=cohort,
                model=name,
                contrast=label,
                n=len(g),
                fires=g.id.nunique(),
                n00=int(((g.lag_t == 0) & (g.treated == 0)).sum()),
                n01=int(g.entry.sum()),
                n10=int(g.exit.sum()),
                n11=int(g.continued.sum()),
                **contrast(beta, cov, v)
            ))
    return rows

def encounter_tests(d, out, threshold):
    rows = []
    traj = []
    desc = []
    counts = []
    trans = []
    for cohort, a in [('original WUI/BUI cohort', d[d.agreement]), ('all mapped fires', d)]:
        a = a.copy()
        for definition in ['any', 'threshold']:
            e = a[f'day_{definition}']
            first, lead1, lead2, lag = risk_sets(a, definition)
            counts.append(dict(
                cohort=cohort,
                definition=definition,
                days=len(a),
                fires=a.id.nunique(),
                ever_exposed=a.loc[e.notna(), 'id'].nunique(),
                first_mapped_exposure=a.loc[e.eq(0) & a.date.eq(a.first_mapped), 'id'].nunique(),
                first_with_prior_day=first.loc[first.test_t.eq(1), 'id'].nunique()
            ))
            for label, g in [
                ('First encounter today', first),
                ('First encounter tomorrow (pre-exposure)', lead1),
                ('First encounter within 2 days (pre-exposure)', lead2)
            ]:
                ladder(g, label, 'test_t', rows, cohort, definition)
            conf = CONFS + ['size_before_previous', 'pre_encounter_growth']
            ladder(
                lag,
                'First encounter yesterday',
                'test_t',
                rows,
                cohort,
                definition,
                specs=[('original', CONFS), ('size and growth before encounter', conf), ('add encounter-day growth (possible mediator)', conf + ['prior_growth'])]
            )
            r, s = trajectory(a, definition, cohort)
            traj += r
            desc += s
        trans += transitions(a, cohort)
        e = a.day_threshold
        for label, g in [
            ('Same-day overlap', a),
            ('Remove first threshold day', a[~e.eq(0)]),
            ('Remove first threshold day and next day', a[~e.isin([0, 1])]),
            ('Only after first threshold day', a[e.gt(0)])
        ]:
            ladder(
                g,
                label,
                'treated',
                rows,
                cohort,
                'threshold',
                specs=[('original', CONFS), ('prior size + growth', CONFS + HIST)]
            )
        a['lag_t'] = offset(a, ['treated'], -1).treated
        g = a.dropna(subset=['lag_t'] + CONFS + HIST + ['growth', 'growth_raw', 'sqrt_area_growth'])
        for y in ['growth', 'growth_raw', 'sqrt_area_growth']:
            for t in ['treated', 'lag_t']:
                ladder(
                    g,
                    'Same-day vs lagged: ' + t,
                    t,
                    rows,
                    cohort,
                    'threshold',
                    y,
                    specs=[('original', CONFS), ('prior size only (sqrt)', CONFS + ['prior_size_sqrt']), ('prior size + raw growth', CONFS + ['prior_size_sqrt', 'growth_-1']), ('prior size + growth', CONFS + HIST)]
                )
    pd.DataFrame(trans).to_csv(out / 'encounter_transitions.csv', index=False)
    pd.DataFrame(rows).to_csv(out / 'encounter_models.csv', index=False)
    pd.DataFrame(counts).to_csv(out / 'encounter_samples.csv', index=False)
    tr = pd.DataFrame(traj)
    tr.to_csv(out / 'first_encounter_trajectory.csv', index=False)
    pd.DataFrame(desc).to_csv(out / 'first_encounter_descriptive.csv', index=False)


# 3. Nonlinear fire progression and configuration-specific timing

def spline_columns(d, col):
    v = np.log1p(d[col].to_numpy(float))
    knots = np.unique(np.quantile(v, [0, 0.33, 0.67, 1]))
    if len(knots) < 2:
        return []
    b = SplineTransformer(
        knots=knots[:, None],
        degree=3,
        include_bias=False,
        extrapolation='constant'
    ).fit_transform(v[:, None])
    names = [f'sp_{col}_{j}' for j in range(b.shape[1])]
    d[names] = b
    return names

def compare(d, label, t, size, prev, cohort, config, rows):
    g = d.dropna(subset=list(dict.fromkeys(CONFS + [t, size, prev, 'growth']))).copy()
    g = g[g.groupby('id').id.transform('size').gt(1)].reset_index(drop=True)
    base = dict(cohort=cohort, configuration=config, test=label, common_rows=len(g))
    if len(g) < 30 or g.groupby('id')[t].nunique().eq(2).sum() < 5:
        rows.append(dict(**base, error='Insufficient within-fire contrast'))
        return
    g['size_log'] = np.log1p(g[size])
    g['prev_log'] = np.log1p(g[prev])
    g['size_sqrt'] = np.sqrt(g[size])
    spl = spline_columns(g, size) + spline_columns(g, prev)
    for name, conf in [
        ('Original controls', CONFS),
        ('Raw prior growth + sqrt size', CONFS + ['size_sqrt', prev]),
        ('Log prior growth + log size', CONFS + ['size_log', 'prev_log']),
        ('Spline progression', CONFS + spl)
    ]:
        for weighted in (False, True):
            r = dict(**base, model=name, estimator='IPW-FE' if weighted else 'FE')
            try:
                r.update(encounter_model(g, t, 'growth', conf, weighted))
            except ValueError as exc:
                r['error'] = str(exc)
            rows.append(r)
    print(cohort, config, label, 'n=', len(g), flush=True)

def setup(d):
    d = d.copy()
    d['size_t'] = np.expm1(d.prior_size)
    d['size_tminus1'] = np.expm1(d.size_before_previous)
    d['lag_t'] = offset(d, ['treated'], -1).treated
    # Descriptive event groups, defined by the first positive overlap day, not a predetermined modifier.
    first = d.loc[d.day_any.eq(0), ['id', 'wui_class']].copy()
    first['first_configuration'] = np.select(
        [first.wui_class.str.startswith(('1_', '3_')), first.wui_class.str.startswith(('2_', '4_'))],
        ['Intermix', 'Interface'],
        default='No mapped WUI'
    )
    return d.merge(first[['id', 'first_configuration']], on='id', how='left', validate='many_to_one')

def flexible_timing(a, cohort, config, rows, definitions):
    g = a.dropna(subset=['lag_t', 'size_t', 'size_tminus1', 'growth_-1', 'growth_-2'] + CONFS)
    for label, t, size, prev in [
        ('Same-day overlap', 'treated', 'size_t', 'growth_-1'),
        ('Prior-day overlap: pre-exposure history', 'lag_t', 'size_tminus1', 'growth_-2'),
        ('Prior-day overlap: add encounter-day history', 'lag_t', 'size_t', 'growth_-1')
    ]:
        compare(g, label, t, size, prev, cohort, config, rows)
    for definition in definitions:
        first, lead1, lead2, lag = risk_sets(a, definition)
        for label, b, size, prev in [
            ('First encounter today', first, 'size_t', 'growth_-1'),
            ('First encounter tomorrow (strict pre)', lead1, 'size_t', 'growth_-1'),
            ('First encounter within two days (strict pre)', lead2, 'size_t', 'growth_-1'),
            ('First encounter yesterday (pre-exposure history)', lag, 'size_tminus1', 'growth_-2'),
            ('First encounter yesterday (add encounter-day history)', lag, 'size_t', 'growth_-1')
        ]:
            compare(b, definition + ': ' + label, 'test_t', size, prev, cohort, config, rows)

def flexible_tests(d, out):
    d = setup(d)
    rows = []
    traj = []
    counts = []
    dose = []
    for cohort, a in [('Original WUI/BUI cohort', d[d.agreement]), ('All mapped fires', d)]:
        flexible_timing(a, cohort, 'All', rows, ['any', 'threshold'])
        if cohort != 'Original WUI/BUI cohort':
            continue
        for config in ['Intermix', 'Interface', 'No mapped WUI']:
            s = a[a.first_configuration.eq(config)]
            counts.append(dict(configuration=config, n=len(s), fires=s.id.nunique()))
            if config == 'No mapped WUI':
                continue
            flexible_timing(s, cohort, config, rows, ['any'])
            r, _ = trajectory(s, 'any', config)
            traj.extend(r)
        counts.append(dict(
            configuration='First overlap absent from regression data',
            n=int(a.first_configuration.isna().sum()),
            fires=a.loc[a.first_configuration.isna(), 'id'].nunique()
        ))
        # Positive-dose within-fire slope, no extrapolation to zero; daily WUI classes as in original analysis.
        pos = a[a.bui_m2.gt(0)].copy()
        cap = pos.bui_m2.quantile(0.95)
        for config, sub in [
            ('All', pos),
            ('Intermix', pos[pos.wui_class.ne('') & pos.intermix.eq(1)]),
            ('Interface', pos[pos.wui_class.ne('') & pos.intermix.eq(0)])
        ]:
            b = sub[sub.bui_m2.le(cap)].dropna(subset=CONFS + ['growth', 'size_t', 'growth_-1']).copy()
            b = b[b.groupby('id').id.transform('size').gt(1)].reset_index(drop=True)
            if len(b) < 30:
                continue
            b['dose'] = b.bui_m2 / 1000
            sp = spline_columns(b, 'size_t') + spline_columns(b, 'growth_-1')
            for name, conf in [('Original controls', CONFS), ('Spline progression', CONFS + sp)]:
                try:
                    beta, cov, _, X, _ = within(b.growth, b[['dose'] + conf], b.id, np.ones(len(b)))
                    r = X[:, 0] - X[:, 1:] @ np.linalg.lstsq(X[:, 1:], X[:, 0], rcond=1e-10)[0]
                    if np.linalg.norm(r) < 1e-08:
                        continue
                    dose.append(dict(
                        configuration=config,
                        model=name,
                        n=len(b),
                        fires=b.id.nunique(),
                        variable_fires=int(b.groupby('id').dose.nunique().gt(1).sum()),
                        dose_cap_m2=cap,
                        **contrast(beta, cov, [1] + [0] * len(conf))
                    ))
                except ValueError as exc:
                    print('Dose:', exc)
    for name, items in [
        ('flexible_encounter_models', rows),
        ('configuration_trajectories', traj),
        ('configuration_samples', counts),
        ('within_fire_dose_sensitivity', dose)
    ]:
        pd.DataFrame(items).to_csv(out / (name + '.csv'), index=False)
    return pd.DataFrame(rows)

# 4. Omitted-variable sensitivity and growth caps

def residual(y, x):
    return y - x @ np.linalg.lstsq(x, y, rcond=1e-10)[0] if x.shape[1] else y.copy()

def rv(f2):
    return 2 * f2 / (np.sqrt(f2 * f2 + 4 * f2) + f2) if f2 else 0.0

def sensitivity(d, conf, name, blocks):
    d = d.reset_index(drop=True)
    x = impute(d, conf)
    w, _ = weights(d, x)
    design = pd.concat([d[['treated']], x], axis=1)
    beta, cov, Y, Z, rank = within(d.growth, design, d.id, w)
    z = Z * np.sqrt(w[:, None])
    y = Y * np.sqrt(w)
    rd = residual(z[:, 0], z[:, 1:])
    ry = residual(y, z)
    sd = rd @ rd
    sy = ry @ ry
    if min(sd, sy) <= 0:
        raise ValueError('Degenerate residual variance')
    scale = np.sqrt(sy / sd)
    f2 = (beta[0] / scale) ** 2
    result = dict(
        model=name,
        n=len(d),
        fires=d.id.nunique(),
        mixed_fires=int(d.groupby('id').treated.nunique().eq(2).sum()),
        **contrast(beta, cov, [1] + [0] * (len(beta) - 1)),
        bias_scale=scale,
        partial_r2=f2 / (1 + f2),
        rv_zero=rv(f2),
        rv_half=rv(f2 / 4)
    )
    b = []
    for label, cols in blocks.items():
        removed = set(cols) | {'miss_' + c for c in cols}
        keep = [i for i, c in enumerate(design.columns) if c not in removed]
        if len(keep) == z.shape[1]:
            continue
        zr = z[:, keep]
        dr = residual(z[:, 0], zr[:, 1:])
        yr = residual(y, zr)
        br = np.linalg.lstsq(zr, y, rcond=1e-10)[0][0]
        b.append(dict(
            model=name,
            block=label,
            partial_r2_treatment=max(0, 1 - sd / (dr @ dr)),
            partial_r2_outcome=max(0, 1 - sy / (yr @ yr)),
            estimate_without_block_fixed_weights=br,
            change_from_full=br - beta[0]
        ))
    return (result, b)

def plot_confounding(rows, out):
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'svg.fonttype': 'none'
    })
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.7), layout='constrained', sharex=True, sharey=True)
    grid = np.linspace(1e-05, 0.6, 351)
    X, Y = np.meshgrid(grid, grid)
    for ax, r, letter in zip(axes, rows, 'AB'):
        adj = r['estimate'] - np.sign(r['estimate']) * r['bias_scale'] * np.sqrt(X * Y / (1 - X))
        cs = ax.contour(
            X,
            Y,
            adj,
            levels=[0, r['estimate'] / 2, r['estimate'] * 0.75],
            colors=['#B74725', '#9C826A', '#9C826A'],
            linewidths=[2, 1, 1],
            linestyles=['solid', 'dashed', 'dashed']
        )
        ax.clabel(cs, fmt='%.1f', fontsize=8)
        ax.scatter(r['rv_zero'], r['rv_zero'], s=85, marker='*', color='#B74725', zorder=5)
        ax.annotate(
            f"RV = {r['rv_zero']:.1%}",
            (r['rv_zero'], r['rv_zero']),
            xytext=(8, 8),
            textcoords='offset points',
            fontsize=9
        )
        ax.set(
            xlim=(0, 0.6),
            ylim=(0, 0.6),
            xlabel='Residual treatment variance explained',
            title=letter + '  ' + r['model']
        )
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_aspect('equal')
    axes[0].set_ylabel('Residual growth variance explained')
    save(fig, out / 'FigS02_confounding')

def confounding_tests(d, primary, history, out, figures):
    blocks = {
        'Fire age': AGE,
        'Vegetation': VEG,
        'Slope': ['slope_mean'],
        'All weather': [c for c in CONFS if c not in AGE + VEG + ['slope_mean']]
    }
    for c in WEATHER:
        blocks[c] = [c, c + '_lag1', c + '_ma3']
    h = history.copy()
    h['lag_t'] = offset(h, ['treated'], -1).treated
    h = h[h.agreement].dropna(subset=CONFS + [
        'growth',
        'prior_size',
        'size_before_previous',
        'growth_-1',
        'growth_-2',
        'lag_t'
    ]).copy()
    h = h[h.groupby('id').id.transform('size').gt(1)].reset_index(drop=True)
    h['size_t'] = np.expm1(h.prior_size)
    sp = spline_columns(h, 'size_t') + spline_columns(h, 'growth_-1')
    rows = []
    b = []
    for z, c, name, bb in [
        (primary, CONFS, 'Primary', blocks),
        (h, CONFS, 'Matched history sample', blocks),
        (h, CONFS + sp, 'Progression-adjusted', {**blocks, 'Starting size and prior growth': sp})
    ]:
        r, t = sensitivity(z, c, name, bb)
        rows.append(r)
        b.extend(t)
    pd.DataFrame(rows).to_csv(out / 'unmeasured_confounding.csv', index=False)
    pd.DataFrame(b).to_csv(out / 'observed_covariate_deletion.csv', index=False)
    # Resolve the documented vs implemented winsorization discrepancy on the same sample.
    caps = []
    for label, cap in [
        ('Primary: full-archive 99.5th percentile', d.growth_raw.quantile(0.995)),
        ('Originally reported cap', 31.8),
        ('Analysis-cohort 99.5th percentile', primary.growth_raw.quantile(0.995)),
        ('Uncapped', float('inf'))
    ]:
        z = primary.assign(growth=primary.growth_raw.clip(upper=cap))
        r, _ = fit(z, CONFS)
        caps.append(dict(label=label, cap_km2=cap, days_capped=int((primary.growth_raw > cap).sum()), **r))
    pd.DataFrame(caps).to_csv(out / 'growth_cap_sensitivity.csv', index=False)
    plot_confounding([rows[0], rows[2]], figures)
    print(pd.DataFrame(rows).to_string(index=False))

# 5. Falsification diagnostics (not randomized-experiment inference)

def placebo_tests(a, full, out, figures, nperm=500, legacy=False):
    rng = np.random.default_rng(42)
    d = a.reset_index(drop=True).copy()
    x = impute(d, CONFS)
    w, _ = weights(d, x, legacy=legacy)
    X = pd.concat([d[['treated']], x], axis=1)
    beta, cov, Y, Z, rank = within(d.growth, X, d.id, w)
    # Fixed-weight within-fire permutation diagnostic. Do not interpret as a randomized experiment.
    nuisance = Z[:, 1:] * np.sqrt(w[:, None])
    wy = Y * np.sqrt(w)
    U, s, _ = np.linalg.svd(nuisance, full_matrices=False)
    Q = U[:, s > max(s) * 1e-10] if len(s) else U
    ry = wy - Q @ (Q.T @ wy)
    groups = list(d.groupby('id').indices.values())
    values = d.treated.to_numpy()
    perm = []
    for i in range(nperm):
        p = values.copy()
        for ix in groups:
            p[ix] = rng.permutation(p[ix])
        tstar = demean(p, d.id, w).ravel() * np.sqrt(w)
        rt = tstar - Q @ (Q.T @ tstar)
        den = rt @ rt
        perm.append(float(rt @ ry / den) if den else np.nan)
    pd.DataFrame({'permuted_estimate': perm}).to_csv(out / 'permutation_diagnostic.csv', index=False)
    from src.supplement_figures import plot_permutation
    plot_permutation(out, figures)
    # Age-matched placebo among fires with neither any WUI nor any BUI.
    event = full.groupby('id').agg(wui=('in_wui', 'max'), bui=('bui_m2', 'max'))
    ids = event.index[~event.wui & event.bui.eq(0)]
    wild = full[full.id.isin(ids)].copy()
    bins = [-np.inf, 0, 7, 14, 30, 60, np.inf]
    age = pd.cut(d.age_days, bins, right=False)
    rates = d.groupby(age, observed=False).treated.mean()
    probability = pd.cut(wild.age_days, bins, right=False).map(rates).astype(float).fillna(d.treated.mean())
    wild['placebo'] = (rng.random(len(wild)) < probability).astype(int)
    r, _ = fit(wild, CONFS, t='placebo', legacy=legacy)
    pd.DataFrame([r]).to_csv(out / 'wildland_placebo.csv', index=False)

# Run the models and write the manuscript and supplementary outputs.
def main():
    from run import primary_results, output_dirs, arguments
    from src.supplement_figures import (plot_supplement, plot_balance, plot_exposure_patterns,
                                        plot_origin, plot_date_agreement, plot_permutation)
    from src.figures import style
    parser = arguments(__doc__, default_out='results')
    parser.add_argument('--history', type=Path, default=DAILY)
    parser.add_argument('--permutations', type=int, default=500)
    parser.add_argument(
        '--date-validation',
        action='store_true',
        help='Also run the MTBS and FEDS date comparisons using local spatial inputs.'
    )
    parser.add_argument('--additional-figures-only', action='store_true',
                        help='Generate S3, S4, S11 and S12 from existing data and results without refitting.')
    args = parser.parse_args()
    tables, figures = output_dirs(args.out)
    style()
    if args.additional_figures_only:
        import hashlib
        import json
        metadata = json.loads((tables / 'run_metadata.json').read_text())
        with args.data.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != metadata['input_sha256']:
                raise ValueError('Input archive differs from the fitted models.')
        saved = metadata['args']
        d = prepare(args.data, saved['threshold'], saved['source_units'], saved['legacy'])
        plot_exposure_patterns(d[d.agreement], tables, figures)
        plot_origin(tables, figures)
        plot_date_agreement(tables, figures)
        plot_permutation(tables, figures)
        print(f'Finished: {args.out.resolve()}')
        return
    d, a = primary_results(args, tables, figures)
    h = attach_history(d, load_csv(args.history), args.threshold, args.source_units)
    print('Calendar timing and measurement sensitivity', flush=True)
    calendar_timing(a, tables)
    measurement_sensitivity(a, d, tables)
    print('First and repeated encounters', flush=True)
    encounter_tests(h, tables, args.threshold)
    print('Flexible progression models', flush=True)
    flexible_tests(h, tables)
    print('Confounding and growth-cap sensitivity', flush=True)
    confounding_tests(d, a, h, tables, figures)
    print('Placebo diagnostics', flush=True)
    placebo_tests(a, d, tables, figures, args.permutations)
    plot_supplement(tables, figures)
    plot_balance(tables, figures)
    plot_exposure_patterns(a, tables, figures)
    plot_origin(tables, figures)
    if args.date_validation:
        from preprocessing.validation import run_validation
        run_validation(tables / 'date_validation', figures)
    else:
        plot_date_agreement(tables, figures)
    print(f'Finished: {args.out.resolve()}')

if __name__ == '__main__':
    main()
