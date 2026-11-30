import json

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import binom, gamma, norm, poisson

from protectbayes import cv_protect, load_fit, protect_elastic_net, protect_lasso

SET = dict(draws=30, warmup=25, chains=2, seed=712)


def test_gaussian_precision_and_offset_are_equivalent_to_whitening():
    x = np.column_stack((np.arange(6), np.cos(np.arange(6))))
    y = np.array([-1, 0.7, 1.5, 2.1, 1.8, 2.9])
    o = np.linspace(0, 0.5, 6)
    w = np.linspace(0.5, 3, 6)
    for fitter in (protect_lasso, protect_elastic_net):
        args = dict(intercept=False, standardize=False, **SET)
        f = fitter(x, y, offset=o, weights=w, **args)
        root = np.sqrt(w)
        white = fitter(x * root[:, None], (y - o) * root, **args)
        np.testing.assert_array_equal(f.beta, white.beta)
        np.testing.assert_array_equal(f.sigma, white.sigma)
        mu = f.posterior_epred()
        np.testing.assert_allclose(f.posterior_epred(x, offset=o), mu)
        s = f.sigma.T.reshape(-1, 1) / root
        np.testing.assert_allclose(f.log_lik(), norm.logpdf(y, mu, s))
        z = np.random.default_rng(6).normal(size=mu.shape)
        np.testing.assert_allclose(f.posterior_predict(seed=6), mu + z * s)
        with pytest.raises(ValueError, match="Supply offset"):
            f.predict(x)


def test_one_weights_preserve_default_seeded_gaussian_draws():
    x = np.arange(8.0)[:, None]
    y = np.linspace(-1, 1, 8) ** 3
    for fitter in (protect_lasso, protect_elastic_net):
        f = fitter(x, y, **SET)
        g = fitter(x, y, weights=np.ones(len(x)), offset=np.zeros(len(x)), **SET)
        np.testing.assert_array_equal(f.beta, g.beta)
        np.testing.assert_array_equal(f.sigma, g.sigma)


def test_complete_case_optional_and_persistence(tmp_path):
    x = pd.DataFrame({"x": pd.array([1, 2, None, 4, 5, 6, 7, 8], dtype="Float64")})
    y = pd.Series([0, 1, 0, 0, None, 1, 0, 1], dtype="Int64")
    off = np.array([0, 0.2, 0, 0.5, 0, 0, np.nan, 0])
    weights = np.array([1, 2, 1, 1, 1, np.nan, 2, 1])
    keep = [0, 1, 3, 7]
    with pytest.raises(ValueError, match="missing"):
        protect_lasso(x, y, family="binomial", offset=off, weights=weights, **SET)
    f = protect_lasso(x, y, offset=off, weights=weights, family="binomial", missing="drop", **SET)
    b = protect_lasso(
        x.iloc[keep],
        y.iloc[keep],
        offset=off[keep],
        weights=weights[keep],
        family="binomial",
        **SET,
    )
    np.testing.assert_array_equal(f.beta, b.beta)
    np.testing.assert_array_equal(f.design["kept_rows"], keep)
    assert f.sigma is None
    assert f.summary().shape[0] == 2
    path = tmp_path / "result"
    f.save(path)
    restored = load_fit(path)
    assert restored.family == "binomial"
    assert restored.sigma is None
    np.testing.assert_array_equal(restored.log_lik(), f.log_lik())
    np.testing.assert_array_equal(restored.posterior_predict(), f.posterior_predict())
    np.testing.assert_array_equal(restored.design["kept_rows"], keep)


def test_v1_archives_still_load(tmp_path):
    fit = protect_lasso(np.arange(8.0)[:, None], np.arange(8.0) ** 2, **SET)
    keys = ("X", "y", "center", "scale", "protected")
    data = {k: fit.design[k] for k in keys}
    data.update(beta=fit.beta, sigma=fit.sigma, **{"lambda": fit.lambda_})
    old_meta = dict(
        format_version=1,
        method=fit.method,
        settings=fit.settings,
        chain_seeds=fit.chain_seeds,
        provenance=fit.provenance,
        design={k: fit.design[k] for k in ("names", "standardize", "intercept", "y_center")},
    )
    archive = tmp_path / "v1.npz"
    np.savez_compressed(archive, **data, metadata=np.array(json.dumps(old_meta)))
    restored = load_fit(archive)
    assert restored.family == "gaussian"
    np.testing.assert_array_equal(restored.posterior_epred(), fit.posterior_epred())
    np.testing.assert_allclose(restored.log_lik(), fit.log_lik())


@pytest.mark.parametrize("family", ["binomial", "poisson"])
def test_discrete_against_independent_two_dimensional_integration(family):
    x = np.tile([-1.0, 1.0], 5)
    off = np.repeat([-0.2, 0.3], 5)
    w = np.tile([1, 2], 5)
    a, b = np.meshgrid(np.linspace(-5.5, 5.5, 201), np.linspace(-5.5, 5.5, 201))
    eta = a[..., None] + b[..., None] * x + off
    kw = dict(
        family=family,
        offset=off,
        weights=w,
        standardize=False,
        intercept_sd=1.5,
        draws=2000,
        warmup=500,
        chains=3,
        seed=491,
    )
    if family == "binomial":
        y = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0, 1])
        ll = binom.logpmf(y, 1, expit(eta))
        prior = -np.sqrt(2) * np.abs(b)
        fit = protect_lasso(x[:, None], y, protected=["x1"], **kw)
        check_ll = binom.logpmf(y, 1, fit.posterior_epred()) * w
    else:
        y = np.array([0, 1, 1, 1, 1, 2, 1, 3, 1, 2])
        ll = poisson.logpmf(y, np.exp(eta))
        prior = -0.6 * np.abs(b) - 0.35 * b * b
        fit = protect_elastic_net(x[:, None], y, lasso=0.6, ridge=0.7, **kw)
        check_ll = poisson.logpmf(y, fit.posterior_epred()) * w
    post = (ll * w).sum(axis=-1) + norm.logpdf(a, scale=1.5) + prior
    mass = np.exp(post - np.max(post))
    mass /= mass.sum()
    mean = np.array([(mass * a).sum(), (mass * b).sum()])
    sd = np.sqrt(np.array([(mass * a * a).sum(), (mass * b * b).sum()]) - mean**2)
    np.testing.assert_allclose(fit.coef_, mean, atol=0.06)
    np.testing.assert_allclose(fit.beta.std(axis=(0, 1)), sd, atol=0.075)
    np.testing.assert_allclose(fit.log_lik(), check_ll)
    pred = fit.posterior_predict()
    assert (pred >= 0).all() and (pred == np.floor(pred)).all()
    if family == "binomial":
        assert np.max(pred) <= 1
    else:
        lo = fit.posterior_epred(x[:2, None], offset=np.zeros(2))
        hi = fit.posterior_epred(x[:2, None], offset=np.log([3, 3]))
        np.testing.assert_allclose(hi, 3 * lo)


def test_learned_lasso_rate_against_independent_integration():
    x = np.array([-2.0, -1.0, 0.0, 0.5, 1.0, 1.5])
    y = np.array([0, 1, 1, 2, 2, 3])
    b, lam = np.meshgrid(np.linspace(-4, 4, 321), np.linspace(0.01, 8, 321))
    log_mass = (
        poisson.logpmf(y, np.exp(b[..., None] * x)).sum(axis=-1)
        + np.log(lam / 2)
        - lam * np.abs(b)
        + gamma.logpdf(lam**2, a=2, scale=1 / 0.3)
        + np.log(2 * lam)
    )
    mass = np.exp(log_mass - np.max(log_mass))
    mass /= mass.sum()
    f = protect_lasso(
        x[:, None],
        y,
        family="poisson",
        intercept=False,
        standardize=False,
        lambda_prior=(2, 0.3),
        draws=2400,
        warmup=600,
        chains=3,
        seed=901,
    )
    assert abs(f.coef_[0] - (mass * b).sum()) < 0.04
    assert abs(f.lambda_.mean() - (mass * lam).sum()) < 0.10


def test_weighted_cv_integrates_predictive_density_and_keeps_rows():
    x = np.tile([-1.0, 0, 1], 8)
    y = np.tile([0.0, 1, 1, 0, 0, 1], 4)
    y[6] = np.nan
    ids = np.repeat([1, 2, 3], 8)
    off = np.tile([-0.3, 0.5], 12)
    w = np.tile([1, 2], 12)
    with pytest.warns(RuntimeWarning, match="weak diagnostics"):
        cv = cv_protect(
            x[:, None],
            y,
            family="binomial",
            fold_id=ids,
            weights=w,
            offset=off,
            missing="drop",
            grid=[(0.5, 1)],
            **SET,
        )
    seed = np.random.default_rng(SET["seed"]).integers(0, 2**31 - 1, size=4)[0]
    train, held = ids != 1, (ids == 1) & np.isfinite(y)
    f = protect_elastic_net(
        x[train, None],
        y[train],
        weights=w[train],
        offset=off[train],
        lasso=0.5,
        ridge=1,
        family="binomial",
        **(SET | {"seed": int(seed)}),
    )
    mu = f.predict(x[held, None], offset=off[held])
    expect = np.average(-np.log(np.where(y[held] == 1, mu, 1 - mu)), weights=w[held])
    np.testing.assert_allclose(cv.fold_scores.neg_log_score.iloc[0], expect)
    np.testing.assert_array_equal(np.flatnonzero(np.isnan(cv.predictions)), [6])
    assert cv.fit.family == "binomial"


def test_discrete_invalid_weights_outcomes_and_offsets_fail_clearly():
    x = np.arange(6)[:, None]
    with pytest.raises(ValueError, match="0 or 1"):
        protect_lasso(x, np.arange(6), family="binomial")
    with pytest.raises(ValueError, match="integers"):
        protect_lasso(x, np.arange(6) / 2, family="poisson")
    with pytest.raises(ValueError, match="frequency"):
        protect_lasso(x, np.arange(6), family="poisson", weights=np.repeat(1.5, 6))
    with pytest.raises(ValueError, match="positive"):
        protect_lasso(x, np.arange(6), weights=np.zeros(6))
    with pytest.raises(ValueError, match="offset"):
        protect_lasso(x, np.arange(6), offset=np.ones(4))
    with pytest.raises(ValueError, match="finite"):
        protect_lasso(x, np.arange(6), offset=np.full(6, np.inf), missing="drop")
