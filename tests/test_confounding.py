import numpy as np
from robustness import residual, rv

def test_rv_identity():
    for f2 in [0.0001, 0.01, 0.1, 1, 10]:
        r = rv(f2)
        assert 0 < r < 1
        assert np.isclose(r * r / (1 - r), f2)

def test_weighted_omitted_variable_identity():
    rng = np.random.default_rng(123)
    n = 300
    z = rng.normal(size=n)
    x = rng.normal(size=n)
    d = 0.7 * z + 0.3 * x + rng.normal(size=n)
    y = 2 * d + 1.5 * z - 0.4 * x + rng.normal(size=n)
    w = rng.uniform(0.4, 2, n) ** 0.5
    X = np.column_stack([np.ones(n), x]) * w[:, None]
    D = d * w
    Y = y * w
    Z = z * w
    A = np.column_stack([X, D])
    B = np.column_stack([A, Z])
    beta = np.linalg.lstsq(A, Y, rcond=None)[0][-1]
    full = np.linalg.lstsq(B, Y, rcond=None)[0][-2]
    rd = residual(D, X)
    ry = residual(Y, A)
    r2d = 1 - residual(D, np.column_stack([X, Z])) @ residual(D, np.column_stack([X, Z])) / (rd @ rd)
    ryz = residual(Y, B)
    r2y = 1 - ryz @ ryz / (ry @ ry)
    bias = np.sqrt(ry @ ry / (rd @ rd) * r2d * r2y / (1 - r2d))
    assert np.isclose(abs(beta - full), bias)
