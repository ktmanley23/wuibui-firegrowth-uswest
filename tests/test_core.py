import numpy as np
import pandas as pd
import statsmodels.api as sm
from src.data import offset, add_age
from src.models import within


def test_calendar_gap():
    d = pd.DataFrame({
        'id': [1, 1, 1, 2],
        'date': pd.to_datetime(['2020-01-01', '2020-01-03', '2020-01-04', '2020-01-03']),
        'treated': [0, 1, 0, 1]
    })
    lag = offset(d, ['treated'], -1).treated
    assert lag.isna().tolist() == [True, True, False, True]
    assert lag.iloc[2] == 1


def test_age_edges():
    d = pd.DataFrame(index=range(4))
    add_age(d, pd.Series([0, 6, 7, 60]))
    assert d.age_0_6.tolist() == [1, 1, 0, 0]
    assert d.age_7_13.tolist() == [0, 0, 1, 0]
    assert d.age_60plus.tolist() == [0, 0, 0, 1]


def test_weighted_fwl_matches_dense_fe():
    rng = np.random.default_rng(4)
    g = np.repeat(np.arange(15), 8)
    n = len(g)
    x = rng.normal(size=(n, 3))
    w = rng.uniform(0.5, 2, n)
    y = x @ np.array([2.0, 0.3, -0.5]) + g * 0.1 + rng.normal(size=n)
    beta, cov, *_ = within(y, x, g, w)
    dense = np.column_stack([x, pd.get_dummies(g, dtype=float).to_numpy()])
    fit = sm.WLS(y, dense, weights=w).fit(cov_type='cluster', cov_kwds={'groups': g})
    np.testing.assert_allclose(beta, fit.params[:3], atol=1e-08)
    np.testing.assert_allclose(cov, fit.cov_params()[:3, :3], atol=1e-08)
