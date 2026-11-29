import numpy as np
import pytest
from scipy.integrate import quad

from protectbayes import protect_elastic_net, protect_lasso
from protectbayes.core import _local_variance, _normal_precision, _normal_regression


def test_correlated_precision_gaussian():
    rng = np.random.default_rng(7)
    Q = np.array([[2, 0.7], [0.7, 1]])
    h = np.array([1, -2])
    b = np.array([_normal_precision(Q, h, rng) for _ in range(18000)])
    assert np.max(np.abs(b.mean(0) - np.linalg.solve(Q, h))) < 0.035
    assert np.max(np.abs(np.cov(b.T) - np.linalg.inv(Q))) < 0.035


@pytest.mark.parametrize("b", [0, 0.1, 2])
def test_local_variance_moments(b):
    rng = np.random.default_rng(8)
    rate = 1.3
    v = _local_variance(np.full(80000, b), rate, rng)
    assert abs(v.mean() - (abs(b) / rate + 1 / rate**2)) < 0.025
    if b:
        assert abs(np.mean(1 / v) - rate / abs(b)) / (rate / abs(b)) < 0.04


@pytest.mark.parametrize("lasso,ridge", [(1.2, 0.7), (0, 2), (1.2, 0)])
def test_elastic_net_vs_independent_integration(lasso, ridge):
    x = np.array([-1, -0.5, 0.2, 0.7, 1.2, 1.8])
    y = np.array([-0.3, -0.4, 0.7, 1, 0.8, 2.1])

    def target(z):
        return np.exp(-lasso * abs(z) - ridge * z * z / 2) * (1 + np.sum((y - x * z) ** 2) / 2) ** (
            -5
        )

    norm = quad(target, -np.inf, np.inf, epsabs=1e-10)[0]
    mean = quad(lambda z: z * target(z), -np.inf, np.inf, epsabs=1e-10)[0] / norm
    second = quad(lambda z: z * z * target(z), -np.inf, np.inf, epsabs=1e-10)[0] / norm
    f = protect_elastic_net(
        x[:, None],
        y,
        intercept=False,
        standardize=False,
        lasso=lasso,
        ridge=ridge,
        draws=3000,
        warmup=600,
        chains=4,
        seed=719,
    )
    dg = f.diagnostics()
    assert abs(f.coef_[0] - mean) < max(0.015, 6 * dg.mcse_mean.iloc[0])
    assert abs(f.beta.var() - (second - mean**2)) < 0.008
    assert dg.r_hat.max() < 1.02


def test_bpl_vs_independent_integration():
    x = np.array([-1, 0, 1, 2])
    y = np.array([-0.5, 0.3, 1.1, 1.9])

    def marginal(beta):
        def kernel(t):
            s = np.exp(t)
            return np.exp(
                -4.5 * t
                - (1 + np.sum((y - x * beta) ** 2) / 2) / s
                - np.sqrt(2) * abs(beta) / np.sqrt(s)
            )

        return quad(kernel, -15, 15, epsabs=1e-9)[0]

    norm = quad(marginal, -8, 8, epsabs=1e-7)[0]
    mean = quad(lambda b: b * marginal(b), -8, 8, epsabs=1e-7)[0] / norm
    f = protect_lasso(
        x[:, None],
        y,
        protected=["x1"],
        intercept=False,
        standardize=False,
        draws=3000,
        warmup=500,
        chains=3,
    )
    assert abs(f.coef_[0] - mean) < 0.025


def test_high_dimension_auxiliary_sampler():
    rng = np.random.default_rng(89)
    X = rng.normal(size=(3, 5))
    y = np.array([0.2, 1, -0.5])
    s = 0.8
    precision = np.linspace(1, 2, 5)
    Q = X.T @ X / s + np.diag(precision)
    exact = np.linalg.solve(Q, X.T @ y / s)
    b = np.array([_normal_regression(X, None, X.T @ y, y, s, precision, rng) for _ in range(12000)])
    assert np.max(np.abs(b.mean(0) - exact)) < 0.035
    assert np.max(np.abs(np.cov(b.T) - np.linalg.inv(Q))) < 0.035
    f = protect_lasso(X, y, draws=20, warmup=20, chains=1)
    assert np.isfinite(f.beta).all()
