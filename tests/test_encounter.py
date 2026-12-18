import pandas as pd
from robustness import risk_sets

def test_strict_first_encounter():
    # Fire with first overlap on day 4, then zero overlap on day 5.
    d = pd.DataFrame({
        'day_any': [-3, -2, -1, 0, 1, 2],
        'growth_-1': [None, 1, 1, 1, 1, 1],
        'growth_-2': [None, None, 1, 1, 1, 1],
        'growth_+1': [1, 1, 1, 1, 1, None],
        'growth_+2': [1, 1, 1, 1, None, None]
    })
    first, lead1, lead2, lag = risk_sets(d, 'any')
    assert first.day_any.tolist() == [-2, -1, 0]
    assert lead1.day_any.tolist() == [-2, -1]
    assert lead1.test_t.tolist() == [0, 1]
    assert lead2.test_t.tolist() == [1, 1]
    assert lag.loc[lag.test_t.eq(1), 'day_any'].tolist() == [1]

def test_missing_days_not_zero_exposure():
    d = pd.DataFrame({
        'day_any': [-1, 0, 1],
        'growth_-1': [None, 1, 1],
        'growth_-2': [None, None, None],
        'growth_+1': [1, 1, None],
        'growth_+2': [1, None, None]
    })
    _, lead1, _, lag = risk_sets(d, 'any')
    assert lead1.empty and lag.empty
