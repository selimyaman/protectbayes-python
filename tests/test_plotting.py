"""Exercise statistical chart coordinates as well as rendering."""

import io

import numpy as np
import pandas as pd
import pytest

from protectbayes import protect_elastic_net, protect_lasso

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")


@pytest.fixture
def fit():
    rng = np.random.default_rng(903)
    x = pd.DataFrame(rng.normal(size=(28, 3)), columns=["Theory", "Discovery", "Control"])
    y = 1.1 + x["Theory"] - 0.3*x["Control"] + rng.normal(size=len(x))
    return protect_lasso(x, y, protected=["Theory"], seed=1, draws=36, warmup=30, chains=2)


@pytest.fixture(autouse=True)
def clean_figures():
    yield
    plt.close("all")


def test_coefficient_interval_geometry(fit):
    fig = fit.plot("intervals", terms=["Theory", "Discovery"], level=0.90)
    ax = fig.axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Theory", "Discovery"]
    assert "90%" in ax.texts[0].get_text()
    expected = np.quantile(fit.beta[:, :, 1], [.05, .95])
    np.testing.assert_allclose(ax.collections[0].get_segments()[0][:, 0], expected)
    np.testing.assert_allclose(
        ax.collections[2].get_offsets()[0], [np.median(fit.beta[:, :, 1]), 0]
    )
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Protected", "Exploratory"]


def test_prediction_plot_sorts_index_and_uses_expected_draws(fit):
    x = np.array([[2, 0, 0], [0, 0, 0], [1, 0, 0]])
    fig = fit.plot("prediction", newdata=x, index=[2, 0, 1], observed=[2.1, 0.2, 0.9])
    ax = fig.axes[0]
    np.testing.assert_array_equal(ax.lines[0].get_xdata(), [0, 1, 2])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), fit.predict(x)[[1, 2, 0]])
    np.testing.assert_allclose(ax.collections[-1].get_offsets()[:, 1], [0.2, 0.9, 2.1])
    assert len(ax.get_legend().get_texts()) == 4
    tied = fit.plot("prediction", newdata=x, index=[1, 1, 2])
    assert not tied.axes[0].lines


def test_prediction_forwards_offset_weights_and_seed(fit, monkeypatch):
    x = [[1, 0, 0], [0, 0, 0]]
    offsets = [0.1, 0.2]
    case_weights = [1, 2]

    def epred(newdata, *, offset):
        assert newdata is x and offset is offsets
        return np.array([[1.0, 0.0], [1.2, 0.4]])

    def ppred(newdata, *, seed, offset, weights):
        assert newdata is x and offset is offsets and weights is case_weights and seed == 8
        return np.array([[1.7, -0.2], [0.5, 0.8]])

    monkeypatch.setattr(fit, "posterior_epred", epred)
    monkeypatch.setattr(fit, "posterior_predict", ppred)
    fig = fit.plot("prediction", newdata=x, offset=offsets, weights=case_weights, seed=8)
    np.testing.assert_allclose(fig.axes[0].lines[0].get_ydata(), [1.1, 0.2])


def test_trace_diagnostics_and_supplied_axis(fit, monkeypatch):
    fig, ax = plt.subplots()
    assert fit.plot("trace", parameter="Theory", ax=ax) is fig
    np.testing.assert_allclose(ax.lines[1].get_ydata(), fit.beta[:, 0, 1])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Chain 1", "Chain 2"]
    diagnostics = pd.DataFrame(
        {"r_hat": [1.005, np.nan], "ess_bulk": [103, np.nan], "ess_tail": [84, 17]},
        index=["beta:Theory", "beta:Discovery"],
    )
    monkeypatch.setattr(fit, "diagnostics", lambda: diagnostics)
    ax = fit.plot("diagnostics", terms=["Discovery", "Theory"]).axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Discovery", "Theory"]
    assert {t.get_text() for t in ax.texts} >= {"n/a", "103", "84", "17"}
    np.testing.assert_allclose(ax.collections[1].get_offsets()[0], [1.005, 1])


@pytest.mark.parametrize("kind", ["intervals", "prediction", "trace", "diagnostics"])
def test_plot_exports_svg_for_elastic_net(kind):
    x = np.arange(9.0)[:, None]
    fit = protect_elastic_net(x, x[:, 0], draws=20, warmup=15, chains=2)
    fig = fit.plot(kind)
    out = io.BytesIO()
    fig.savefig(out, format="svg")
    assert b"<svg" in out.getvalue() and len(out.getvalue()) > 1000


def test_invalid_inputs(fit):
    with pytest.raises(ValueError, match="type"):
        fit.plot("something")
    with pytest.raises(ValueError, match="unique"):
        fit.plot(terms=["Theory", "Theory"])
    with pytest.raises(ValueError, match="prediction"):
        fit.plot("trace", observed=[2])
    with pytest.raises(ValueError, match="index"):
        fit.plot("prediction", index=[1])
    with pytest.raises(ValueError, match="parameter"):
        fit.plot("trace", parameter="missing")
    with pytest.raises(ValueError, match="level"):
        fit.plot(level=1)
