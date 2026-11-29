import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from protectbayes import cv_protect, load_fit, protect_elastic_net, protect_lasso


@pytest.fixture
def data():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 3))
    x[:, 0] = 5 + 2 * x[:, 0]
    y = 4 + 1.5 * x[:, 0] - x[:, 1] + rng.normal(size=40)
    return x, y


QUICK = dict(draws=30, warmup=30, chains=2)


@pytest.mark.parametrize("fun", [protect_lasso, protect_elastic_net])
def test_protection_names_and_seed_scope(data, fun):
    x, y = data
    np.random.seed(87)
    before = np.random.get_state()
    a = fun(x, y, protected=["x1"], **QUICK)
    after = np.random.get_state()
    assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    np.random.seed(65)
    b = fun(x, y, protected=["x1"], **QUICK)
    assert_array_equal(a.beta, b.beta)
    assert not np.array_equal(a.beta[:, 0], a.beta[:, 1])
    c = fun(x, y, protected=["x3"], **QUICK)
    assert not np.array_equal(a.beta, c.beta)
    assert_array_equal(a.design["protected"], [True, False, False])
    with pytest.raises(ValueError, match="Unknown"):
        fun(x, y, protected=["missing"], **QUICK)
    with pytest.raises(ValueError, match="sequence"):
        fun(x, y, protected="x1", **QUICK)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(draws=0),
        dict(chains=1.2),
        dict(warmup=-1),
        dict(seed=np.nan),
        dict(variance_prior=(0, 1)),
        dict(standardize=None),
        dict(protected=["x1", "x1"]),
        dict(feature_names=["a", "a", "a"]),
    ],
)
def test_input_validation(data, kwargs):
    x, y = data
    with pytest.raises(ValueError):
        protect_lasso(x, y, **kwargs)


def test_nonfinite_missing_and_constant(data):
    x, y = data
    for bad in (np.nan, np.inf):
        z = x.copy()
        z[0, 0] = bad
        with pytest.raises(ValueError, match="finite"):
            protect_lasso(z, y)
    x[:, 0] = 1
    with pytest.raises(ValueError, match="Constant"):
        protect_lasso(x, y)
    with pytest.raises(ValueError, match="numeric"):
        protect_lasso(pd.DataFrame({"a": ["A", "B", "C"]}), [1, 2, 3])
    with pytest.raises(ValueError, match="one value"):
        protect_lasso(data[0], y[:-1])


@pytest.mark.parametrize("fun", [protect_lasso, protect_elastic_net])
@pytest.mark.parametrize("protection", [[], ["x1"]])
def test_single_predictor_all_protected_dimensions(fun, protection):
    x = np.linspace(-1, 1, 20)[:, None]
    f = fun(x, 3 + 2 * x[:, 0], protected=protection, draws=1, warmup=0, chains=1)
    assert f.beta.shape == (1, 1, 2)
    assert f.posterior_epred(x[:1]).shape == (1, 1)
    assert np.isfinite(f.beta).all()
    if protection:
        assert f.lambda_ is None


def test_no_intercept_and_thinning(data):
    x, y = data
    f = protect_lasso(x, y, intercept=False, draws=7, warmup=13, thin=3, chains=2)
    assert f.beta.shape == (7, 2, 3)
    assert f.sigma.shape == f.lambda_.shape == (7, 2)
    assert f.predict(np.zeros((1, 3)))[0] == 0


def test_original_units_schema_and_outcome_independence(data):
    x, y = data
    df = pd.DataFrame(x, columns=["a", "b", "c"])
    f = protect_elastic_net(df, y, **QUICK)
    assert_allclose(f.predict(x[:3]), np.column_stack([np.ones(3), x[:3]]) @ f.coef_)
    assert_allclose(f.predict(x[:1]), f.predict(x[:3])[:1])
    assert_allclose(f.predict(df[["c", "b", "a"]]), f.predict(df))
    assert f.log_lik().shape == (60, 40)
    assert f.predict(x[:1], interval="credible").shape == (1, 3)
    assert f.predict(x[:1], interval="prediction").shape == (1, 3)
    with pytest.raises(ValueError, match="match"):
        f.predict(df[["a", "b"]])
    with pytest.raises(ValueError, match="Supply y"):
        f.log_lik(x)
    with pytest.raises(ValueError, match="level"):
        f.predict(x, level=1)


def test_uncertainty_and_serialization(data, tmp_path):
    x, y = data
    f = protect_elastic_net(x, y, draws=1500, warmup=300, chains=2)
    mu = f.posterior_epred(x[:1])
    pred = f.posterior_predict(x[:1], seed=73)
    assert_array_equal(pred, f.posterior_predict(x[:1], seed=73))
    assert abs(np.mean((pred - mu) ** 2) - np.mean(f.sigma**2)) < 0.1
    assert pred.var() > mu.var()
    path = tmp_path / "fit.npz"
    f.save(path)
    loaded = load_fit(path)
    assert_array_equal(loaded.beta, f.beta)
    assert_array_equal(loaded.predict(x), f.predict(x))
    assert loaded.settings == f.settings
    assert loaded.chain_seeds == f.chain_seeds


def test_arviz_diagnostics_preserve_names(data):
    x, y = data
    f = protect_lasso(x, y, feature_names=["sigma", "b", "c"], draws=100, warmup=50, chains=2)
    d = f.diagnostics()
    assert len(d) == 6
    assert {"r_hat", "ess_bulk", "ess_tail", "mcse_mean"} <= set(d.columns)
    assert len(f.summary()) == 4
    assert "beta:sigma" in d.index
    assert np.isfinite(d.r_hat).all()


def test_cv_held_out_scores_and_refit(data):
    x, y = data
    ids = np.arange(40) % 3 + 1
    with pytest.warns(RuntimeWarning, match="weak diagnostics"):
        cv = cv_protect(x, y, grid=[(0.5, 1), (2, 1)], fold_id=ids, **QUICK)
    assert len(cv.scores) == 2
    assert len(cv.fold_scores) == 6
    assert_allclose(cv.scores.mse.iloc[cv.best], np.mean((y - cv.predictions) ** 2))
    assert len(cv.fit.design["X"]) == 40
    assert_array_equal(cv.fold_id, ids)
    with pytest.raises(ValueError, match="fold_id"):
        cv_protect(x, y, fold_id=np.zeros(40))
    with pytest.raises(ValueError, match="nonnegative"):
        cv_protect(x, y, grid=[(-1, 1)])
