"""Data loading, exposure definitions and explicit calendar-time features."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
ANALYSIS = DATA / 'COMPLETE_daily_fired_confounders_with_bui.zip'
DAILY = DATA / 'fired_uswest_daily_with_bui.zip'
WEATHER = ['temp_max', 'temp_min', 'wind_max', 'gust_max', 'precip_sum', 'vpd_max']
VEG = ['grass_cove', 'shrub_cove', 'tree_cover']
WUI = [f'pct_cls_{i}' for i in range(1, 5)]
CLASSES = {
    '1_forest': 'Forest intermix',
    '1_shrub': 'Shrub intermix',
    '3_grass': 'Grass intermix',
    '2_forest': 'Forest interface',
    '2_shrub': 'Shrub interface',
    '4_grass': 'Grass interface'
}
AGE = ['age_0_6', 'age_7_13', 'age_14_29', 'age_30_59', 'age_60plus']
CONFS = [v for x in WEATHER for v in (x, x + '_lag1', x + '_ma3')] + VEG + ['slope_mean'] + AGE
FT2_TO_M2 = 0.09290304


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)
    d = pd.read_csv(path, low_memory=False)
    for c in ('date', 'ig_date'):
        d[c] = pd.to_datetime(d[c], format='mixed', errors='raise').dt.normalize()
    if d.duplicated(['id', 'date']).any():
        raise ValueError('Duplicate fire/calendar-date records')
    return d.sort_values(['id', 'date']).reset_index(drop=True)


def add_age(d, age, legacy=False):
    # Legacy bins were right-closed and differed from labels. Corrected mode uses left-closed intervals.
    edges = [-np.inf, 0, 7, 14, 30, 60, np.inf]
    cat = pd.cut(age, edges, labels=['invalid'] + AGE, right=legacy)
    for a in AGE:
        d[a] = (cat == a).astype(float)
    return d


def offset(d, cols, days):
    """Value on t+days, exact date match; no filling gaps with other dates."""
    src = d[['id', 'date'] + list(cols)].copy()
    src['date'] -= pd.Timedelta(days=days)
    ans = d[['id', 'date']].merge(src, on=['id', 'date'], how='left', validate='one_to_one')
    ans.index = d.index
    return ans[list(cols)]


def weather_features(d, legacy=False):
    if legacy:
        for c in WEATHER:
            d[c + '_lag1'] = d.groupby('id')[c].shift(1)
            d[c + '_ma3'] = d.groupby('id')[c].transform(lambda x: x.rolling(3, min_periods=1).mean())
    else:
        prev = offset(d, WEATHER, -1)
        prev2 = offset(d, WEATHER, -2)
        for c in WEATHER:
            d[c + '_lag1'] = prev[c]
            d[c + '_ma3'] = pd.concat([d[c], prev[c], prev2[c]], axis=1).mean(axis=1)
    return d


def prepare(path=ANALYSIS, threshold=100, source_units='ft2', legacy=False):
    d = load_csv(path)
    numeric = ['bui_sum', 'tot_wui_p', 'dy_ar_km2', 'tot_ar_km2'] + WEATHER + VEG + WUI + ['slope_mean']
    for c in numeric:
        d[c] = pd.to_numeric(d[c], errors='coerce')
    # Preserve original source columns; the existing GitHub notebook converts from ft².
    d['bui_m2'] = d['bui_sum'].fillna(0) * (FT2_TO_M2 if source_units == 'ft2' else 1)
    d['treated'] = (d.bui_m2 >= threshold).astype(int)
    d['in_wui'] = d.tot_wui_p.fillna(0).gt(0)
    d['growth_raw'] = d.dy_ar_km2
    d['growth'] = d.growth_raw.clip(upper=d.growth_raw.quantile(0.995))
    if d.growth_raw.isna().any() or d.growth_raw.lt(0).any():
        raise ValueError('Missing/negative growth: audit before fitting')
    d['cum_area'] = d.groupby('id').growth_raw.cumsum()
    d['prior_area'] = d.cum_area - d.growth_raw
    d['sqrt_prior_area'] = np.sqrt(d.prior_area)
    d['sqrt_growth'] = np.sqrt(d.cum_area) - np.sqrt(d.prior_area)
    d['sqrt_growth'] = d.sqrt_growth.clip(upper=d.sqrt_growth.quantile(0.995))
    # The old notebooks use observation lags for weather, zero-fill vegetation and slope.
    if legacy:
        d[VEG + WUI + ['slope_mean']] = d[VEG + WUI + ['slope_mean']].fillna(0)
    pct = d[WUI].fillna(0)
    typ = pct.to_numpy().argmax(axis=1) + 1
    d['wui_class'] = np.select(
        [typ == 1, typ == 2, typ == 3, typ == 4],
        ['1_' + np.where(d.tree_cover.fillna(0) >= d.shrub_cove.fillna(0), 'forest', 'shrub'), '2_' + np.where(d.tree_cover.fillna(0) >= d.shrub_cove.fillna(0), 'forest', 'shrub'), '3_grass', '4_grass'],
        default=''
    )
    d.loc[pct.max(axis=1) <= 0, 'wui_class'] = ''
    d['intermix'] = d.wui_class.str.startswith(('1_', '3_')).astype(int)
    d['age_days'] = (d.date - d.ig_date).dt.days
    add_age(d, d.age_days, legacy)
    weather_features(d, legacy)
    # Original notebook definition: any WUI and any BUI over event, not necessarily same day.
    ids = d.groupby('id').agg(wui=('in_wui', 'max'), bui=('bui_m2', 'max'))
    agree = ids.index[ids.wui & ids.bui.gt(0)]
    d['agreement'] = d.id.isin(agree)
    d['coincident'] = (d.in_wui & d.bui_m2.gt(0)).groupby(d.id).transform('max')
    return d


def audit(d, out, threshold, source_units):
    a = d[d.agreement]
    both = a.groupby('id').treated.nunique().eq(2)
    prior = offset(a, ['treated'], -1).treated
    counts = {
        'all_rows': len(d),
        'all_fires': d.id.nunique(),
        'analysis_rows': len(a),
        'analysis_fires': a.id.nunique(),
        'same_day_overlap_fires': d.loc[d.coincident, 'id'].nunique(),
        'mixed_treatment_fires': int(both.sum()),
        'treated_rows': int(a.treated.sum()),
        'control_rows': int((a.treated == 0).sum()),
        'entry_days': int(((prior == 0) & (a.treated == 1)).sum()),
        'exit_days': int(((prior == 1) & (a.treated == 0)).sum()),
        'constant_tot_ar_events': int(d.groupby('id').tot_ar_km2.nunique().eq(1).sum()),
        'growth_cap_km2': float(d.growth.max()),
        'threshold_m2': threshold,
        'source_units_assumed': source_units,
        'date_min': str(d.date.min().date()),
        'date_max': str(d.date.max().date()),
        'missing_bui': int(d.bui_sum.isna().sum()),
        'missing_weather': d[WEATHER].isna().sum().to_dict()
    }
    (out / 'data_audit.json').write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2), flush=True)
    return a.copy()
