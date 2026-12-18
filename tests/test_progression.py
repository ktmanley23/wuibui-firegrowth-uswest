import numpy as np
import pandas as pd
from robustness import spline_columns


def test_splines_zero_and_tied():
    d = pd.DataFrame({'x': [0, 0, 0, 0, 1, 2, 10, 100]})
    names = spline_columns(d, 'x')
    assert names and np.isfinite(d[names]).all().all()
    assert np.allclose(d.loc[0, names].astype(float), d.loc[1, names].astype(float))
    assert spline_columns(pd.DataFrame({'x': [0, 0]}), 'x') == []
