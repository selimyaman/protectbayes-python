"""Explicit Gibbs conditionals; see docs/mathematics.md for the joint densities."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import norm

from . import _glm


def _scalar(value, name, lower=0, strict=False, integer=False):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be a finite numeric scalar")
    try:
        finite = np.isfinite(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if (
        not finite
        or (value <= lower if strict else value < lower)
        or (integer and (int(value) != value or value > 2**31 - 1))
    ):
        raise ValueError(f"Invalid {name}: expected {'>' if strict else '>='} {lower}")


def _flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a boolean")


def _pair(value, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (2,) or np.any(~np.isfinite(result) | (result <= 0)):
        raise ValueError(f"{name} must contain two positive finite parameters")
    return result


def _matrix(x, *, allow_missing=False):
    # Numeric DataFrames are supported without a mandatory pandas import.
    names = list(x.columns) if hasattr(x, "columns") else None
    a = np.asarray(x)
    if (
        names is not None
        and a.dtype.kind == "O"
        and all(getattr(t, "kind", "") in ("i", "u", "f") for t in x.dtypes)
    ):
        a = x.to_numpy(dtype=float, na_value=np.nan)
    if a.ndim != 2 or a.dtype.kind not in "iuf":
        raise ValueError("x must be a numeric matrix; encode categorical columns explicitly")
    a = np.array(a, dtype=float, copy=True)
    if np.isinf(a).any() or (not allow_missing and np.isnan(a).any()):
        raise ValueError("Predictors must be finite; missing values are not silently removed")
    return a, names


def _vector(value, n, name, default=None):
    if value is None and default is not None:
        return np.full(n, default, dtype=float)
    a = np.asarray(value)
    if (
        a.dtype.kind == "O"
        and hasattr(value, "to_numpy")
        and getattr(getattr(value, "dtype", None), "kind", "") in ("i", "u", "f")
    ):
        a = value.to_numpy(dtype=float, na_value=np.nan)
    if a.shape != (n,) or a.dtype.kind not in "iuf" or np.isinf(a).any():
        raise ValueError(f"{name} must be a finite numeric vector with one value per row")
    return np.asarray(a, dtype=float)


def _weights(w, family):
    if np.any(~np.isfinite(w) | (w <= 0)) or not np.isfinite(w.sum()):
        raise ValueError("weights must be finite, strictly positive, and sum to a finite value")
    if family != "gaussian" and np.any(w != np.floor(w)):
        raise ValueError("Discrete frequency weights must be positive integers")
    return w


def _observations(x, y, offset, weights, missing, family):
    if missing not in ("raise", "drop"):
        raise ValueError("missing must be 'raise' or 'drop'")
    X, names = _matrix(x, allow_missing=True)
    n = len(X)
    y = _vector(y, n, "y")
    o = _vector(offset, n, "offset", 0)
    w = _vector(weights, n, "weights", 1)
    keep = ~(np.isnan(X).any(axis=1) | np.isnan(y) | np.isnan(o) | np.isnan(w))
    if missing == "raise" and not keep.all():
        raise ValueError("Inputs must be finite; missing values require missing='drop'")
    _weights(w[keep], family)
    _glm.validate_response(y[keep], family)
    return X, y, o, w, keep, names


def _design(
    x,
    y,
    feature_names,
    protected,
    standardize,
    intercept,
    offset=None,
    weights=None,
    missing="raise",
    family="gaussian",
):
    _flag(standardize, "standardize")
    _flag(intercept, "intercept")
    X, y, o, w, keep, frame_names = _observations(x, y, offset, weights, missing, family)
    X, y, o, w = X[keep], y[keep], o[keep], w[keep]
    if X.shape[0] < 3 or X.shape[1] < 1:
        raise ValueError("x needs at least three complete rows and one column")
    if feature_names is not None and frame_names is not None:
        if list(feature_names) != frame_names:
            raise ValueError("feature_names must match DataFrame columns")
    names = list(feature_names) if feature_names is not None else frame_names
    if names is None:
        names = [f"x{i + 1}" for i in range(X.shape[1])]
    if (
        len(names) != X.shape[1]
        or any(not isinstance(s, str) or not s for s in names)
        or len(set(names)) != len(names)
        or "(Intercept)" in names
    ):
        raise ValueError("feature_names must be unique nonempty strings, excluding '(Intercept)'")
    if isinstance(protected, str):
        raise ValueError("protected must be a sequence of names, not a single string")
    protected = list(protected)
    if any(not isinstance(s, str) for s in protected) or len(set(protected)) != len(protected):
        raise ValueError("protected must contain unique string names")
    unknown = set(protected) - set(names)
    if unknown:
        raise ValueError(f"Unknown protected names: {sorted(unknown)}")
    gaussian = family == "gaussian"
    weighted = gaussian and not np.all(w == 1)
    center = (
        ((w / w.sum()) @ X if weighted else X.mean(axis=0)) if intercept else np.zeros(X.shape[1])
    )
    sd = X.std(axis=0, ddof=1)
    if np.any(~np.isfinite(sd) | (sd <= 0)):
        raise ValueError("Constant or numerically invalid predictor columns are not supported")
    scale = sd if standardize else np.ones(X.shape[1])
    adjusted = y - o if gaussian else y
    yc = (
        ((w / w.sum()) @ adjusted if weighted else adjusted.mean())
        if gaussian and intercept
        else 0.0
    )
    X = (X - center) / scale
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(adjusted - yc)):
        raise ValueError("Data scaling overflow")
    return dict(
        X=X,
        y=adjusted - yc,
        response=y,
        offset=o,
        weights=w,
        offset_explicit=offset is not None,
        kept_rows=np.flatnonzero(keep),
        n_input=len(keep),
        y_center=float(yc),
        center=center,
        scale=scale,
        names=names,
        protected=np.array([s in protected for s in names]),
        intercept=bool(intercept),
        standardize=bool(standardize),
    )


def _local_variance(b, rate, rng):
    """Stable reciprocal inverse Gaussian, with exact Gamma limit at b=0."""
    b = np.asarray(b)
    z = rng.normal(size=b.shape) ** 2
    h = np.abs(b) / rate
    a = z / (2 * np.asarray(rate) ** 2)
    large = h + a + np.sqrt(a) * np.sqrt(2 * h + a)
    v = np.where(rng.random(b.shape) <= 1 / (1 + h / large), large, h * (h / large))
    if np.any(~np.isfinite(v) | (v <= 0)):
        raise FloatingPointError("Local variance overflow/underflow; rescale or revise priors")
    return v


def _normal_precision(Q, h, rng):
    U = cholesky(Q, lower=False, check_finite=False)
    mean = solve_triangular(
        U, solve_triangular(U.T, h, lower=True, check_finite=False), check_finite=False
    )
    return mean + solve_triangular(U, rng.normal(size=len(h)), check_finite=False)


def _normal_regression(X, XX, Xy, y, s, precision, rng):
    n, p = X.shape
    if p <= n:
        Q = XX / s + np.diag(precision)
        return _normal_precision(Q, Xy / s, rng)
    D = 1 / precision
    u = rng.normal(size=p) * np.sqrt(D)
    delta = rng.normal(size=n) * np.sqrt(s)
    A = (X * D) @ X.T + s * np.eye(n)
    U = cholesky(A, lower=False, check_finite=False)
    w = solve_triangular(
        U,
        solve_triangular(U.T, y - X @ u - delta, lower=True, check_finite=False),
        check_finite=False,
    )
    return u + D * (X.T @ w)


def _chain(d, settings, method, seed):
    rng = np.random.default_rng(seed)
    X, y = d["X"], d["y"]
    n, p = X.shape
    w = d["weights"]
    sw = w.sum()
    if not np.all(w == 1):
        X, y = X * np.sqrt(w)[:, None], y * np.sqrt(w)
    reg = ~d["protected"]
    draws, warmup, thin = (settings[s] for s in ("draws", "warmup", "thin"))
    vp, lp = settings["variance_prior"], settings["lambda_prior"]
    lasso, ridge = settings["lasso"], settings["ridge"]
    XX = X.T @ X if p <= n else None
    Xy = X.T @ y
    s = np.exp(rng.normal())
    lam2 = rng.gamma(lp[0], 1 / lp[1])
    v = np.ones(p)
    B = np.empty((draws, p + int(d["intercept"])))
    S, L = np.empty(draws), np.empty(draws)
    for i in range(warmup + draws * thin):
        if method == "lasso":
            beta = _normal_regression(X, XX, Xy, y, s, 1 / (s * v), rng)
            rates = np.full(p, np.sqrt(2 * settings["protected_rate"]))
            rates[reg] = np.sqrt(lam2)
            v = _local_variance(beta / np.sqrt(s), rates, rng)
            shape = vp[0] + (n - int(d["intercept"]) + p) / 2
            scale = vp[1] + (np.sum((y - X @ beta) ** 2) + np.sum(beta**2 / v)) / 2
            s = 1 / rng.gamma(shape, 1 / scale)
            if reg.any():
                lam2 = rng.gamma(lp[0] + reg.sum(), 1 / (lp[1] + v[reg].sum() / 2))
        else:
            precision = np.full(p, 1 / settings["protected_sd"] ** 2)
            precision[reg] = ridge + (1 / v[reg] if lasso > 0 else 0)
            beta = _normal_regression(X, XX, Xy, y, s, precision, rng)
            if lasso > 0 and reg.any():
                v[reg] = _local_variance(beta[reg], lasso, rng)
            shape = vp[0] + (n - int(d["intercept"])) / 2
            scale = vp[1] + np.sum((y - X @ beta) ** 2) / 2
            s = 1 / rng.gamma(shape, 1 / scale)
        if not np.isfinite(s) or s <= 0 or not np.isfinite(beta).all() or not np.isfinite(lam2):
            raise FloatingPointError("Non-finite sampler state; rescale data or revise priors")
        if i >= warmup and (i - warmup + 1) % thin == 0:
            k = (i - warmup + 1) // thin - 1
            raw = beta / d["scale"]
            if d["intercept"]:
                alpha = rng.normal(d["y_center"], np.sqrt(s / sw)) - d["center"] @ raw
                B[k] = np.r_[alpha, raw]
            else:
                B[k] = raw
            S[k], L[k] = np.sqrt(s), np.sqrt(lam2)
    return B, S, L


@dataclass
class ProtectedFit:
    """Posterior result; beta axes are (draw, chain, coefficient).

    sigma has axes (draw, chain) for Gaussian fits and is None otherwise.

    Coefficients and predictions use original data units. Retained preprocessing
    comes only from training data. The mutable arrays are public for analysis;
    changing them changes subsequent summaries. Use save/load_fit for safe NPZ
    persistence without executable pickle objects.
    """

    beta: np.ndarray
    sigma: np.ndarray | None
    lambda_: np.ndarray | None
    design: dict
    method: str
    settings: dict
    chain_seeds: list[int]
    provenance: dict
    family: str = "gaussian"

    @property
    def coefficient_names(self):
        return (["(Intercept)"] if self.design["intercept"] else []) + self.design["names"]

    @property
    def coef_(self):
        """Posterior means in coefficient_names order, including any intercept."""
        return self.beta.mean(axis=(0, 1))

    def plot(
        self, type="intervals", *, newdata=None, index=None, observed=None,
        terms=None, parameter=None, level=0.95, seed=123, offset=None, weights=None,
        title=None, xlabel=None, ylabel=None, ax=None,
    ):
        """Return a Matplotlib Figure for a fitted model without displaying it.

        `type` selects coefficient `"intervals"`, `"prediction"`, chain `"trace"`,
        or `"diagnostics"`. Interval plots show posterior medians, a central 50%
        interval (or half the requested level if at most 50%) and a central
        `level` interval. Intervals and diagnostics may
        select exact coefficient names with `terms`; a trace selects one
        `parameter` (coefficient or available sigma/lambda).

        For prediction, `newdata`, `offset` and `weights` have the meaning of
        `posterior_predict()`. `index` is a finite numeric horizontal coordinate
        per prediction row, and `observed` optionally overlays matching observed
        responses. Without an index, the horizontal axis is the row position.
        The prediction plot distinguishes uncertainty in the expected response
        from the spread of replicated observations.

        Supply an existing Matplotlib `ax` to draw in a compound figure, or use
        the returned figure's `savefig()` method to export it. Matplotlib loads
        only when plotting; install `protectbayes[plot]` if needed.
        """
        from .plotting import plot_fit

        return plot_fit(
            self, type, newdata=newdata, index=index, observed=observed,
            terms=terms, parameter=parameter, level=level, seed=seed,
            offset=offset, weights=weights, title=title, xlabel=xlabel,
            ylabel=ylabel, ax=ax,
        )

    def _flat_beta(self):
        return self.beta.transpose(1, 0, 2).reshape(-1, self.beta.shape[2])

    def _matrix(self, newdata):
        d = self.design
        if newdata is None:
            return d["X"] * d["scale"] + d["center"]
        X, names = _matrix(newdata)
        if names is not None:
            if len(set(names)) != len(names) or set(names) != set(d["names"]):
                raise ValueError("newdata columns must match training predictors")
            X = X[:, [names.index(s) for s in d["names"]]]
        if X.shape[1] != len(d["names"]) or len(X) < 1:
            raise ValueError("newdata has incompatible dimensions")
        return X

    def _eta(self, newdata, offset):
        X = self._matrix(newdata)
        if newdata is None:
            if offset is not None:
                raise ValueError("offset can only override offsets for newdata")
            offset = self.design.get("offset")
        elif self.design.get("offset_explicit", False) and offset is None:
            raise ValueError("Supply offset for newdata when an explicit training offset was used")
        offset = _vector(offset, len(X), "offset", 0)
        if not np.isfinite(offset).all():
            raise ValueError("offset must be finite")
        if self.design["intercept"]:
            X = np.column_stack([np.ones(len(X)), X])
        eta = self._flat_beta() @ X.T + offset
        if not np.isfinite(eta).all():
            raise ValueError("Non-finite linear predictor; check newdata and offsets")
        return eta

    def _prediction_weights(self, newdata, n, weights):
        if newdata is None and weights is None:
            weights = self.design.get("weights")
        return _weights(_vector(weights, n, "weights", 1), self.family)

    def posterior_epred(self, newdata=None, *, offset=None):
        """Conditional mean draws, (draws*chains) by rows, flattened by chain."""
        return _glm.mean_response(self._eta(newdata, offset), self.family)

    def posterior_predict(self, newdata=None, *, seed=123, offset=None, weights=None):
        """Replicated observations including parameter and observation uncertainty."""
        mu = self.posterior_epred(newdata, offset=offset)
        if seed is not None:
            _scalar(seed, "seed", integer=True)
        rng = np.random.default_rng(seed)
        w = self._prediction_weights(newdata, mu.shape[1], weights)
        if self.family == "binomial":
            return rng.binomial(1, mu)
        if self.family == "poisson":
            return rng.poisson(mu)
        return mu + rng.normal(size=mu.shape) * (self.sigma.T.reshape(-1, 1) / np.sqrt(w))

    def predict(
        self, newdata=None, *, interval=None, level=0.95, seed=123, offset=None, weights=None
    ):
        """Mean predictions, or columns [mean, lower, upper] for an interval.

        interval=None, 'credible' (conditional mean), or 'prediction' (new
        observations). New data never needs outcomes. Matrix columns must have
        training order; DataFrame columns are aligned by exact names. Explicit
        training offsets require explicit offsets for newdata.
        """
        _scalar(level, "level", strict=True)
        if level >= 1:
            raise ValueError("level must be below one")
        if interval not in (None, "credible", "prediction"):
            raise ValueError("interval must be None, 'credible' or 'prediction'")
        mu = self.posterior_epred(newdata, offset=offset)
        if interval is None:
            return mu.mean(axis=0)
        samples = (
            self.posterior_predict(newdata, seed=seed, offset=offset, weights=weights)
            if interval == "prediction"
            else mu
        )
        method = (
            "inverted_cdf" if interval == "prediction" and self.family != "gaussian" else "linear"
        )
        q = np.quantile(samples, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0, method=method)
        return np.column_stack([mu.mean(axis=0), q.T])

    def to_arviz(self):
        """ArviZ DataTree (1.x) or InferenceData (0.x), preserving named chains."""
        import arviz as az

        variables = {
            f"beta:{name}": self.beta[:, :, j].T for j, name in enumerate(self.coefficient_names)
        }
        if self.sigma is not None:
            variables["sigma"] = self.sigma.T
        if self.lambda_ is not None:
            variables["lambda"] = self.lambda_.T
        if int(az.__version__.split(".")[0]) >= 1:
            return az.from_dict({"posterior": variables})
        return az.from_dict(posterior=variables)

    def diagnostics(self):
        """Rank-normalized R-hat, bulk/tail ESS and MCSE via ArviZ."""
        import arviz as az

        return az.summary(self.to_arviz(), kind="diagnostics", round_to="none")

    def summary(self, *, level=0.95):
        """DataFrame of equal-tailed coefficient intervals and diagnostics."""
        import pandas as pd

        _scalar(level, "level", strict=True)
        if level >= 1:
            raise ValueError("level must be below one")
        b = self._flat_beta()
        q = np.quantile(b, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0)
        result = pd.DataFrame(
            dict(
                term=self.coefficient_names,
                mean=b.mean(0),
                median=np.median(b, axis=0),
                sd=b.std(0, ddof=1),
                lower=q[0],
                upper=q[1],
                protected=([True] if self.design["intercept"] else [])
                + self.design["protected"].tolist(),
            )
        )
        dg = self.diagnostics().iloc[: b.shape[1]].reset_index(drop=True)
        return pd.concat([result, dg], axis=1)

    def log_lik(self, newdata=None, y=None, *, offset=None, weights=None):
        """Pointwise log density; discrete frequency contributions group a row."""
        if y is None:
            if newdata is not None:
                raise ValueError("Supply y for newdata")
            y = self.design.get("response")
            if y is None:
                y = self.design["y"] + self.design["y_center"]
        eta = self._eta(newdata, offset)
        y = _vector(y, eta.shape[1], "y")
        if not np.isfinite(y).all():
            raise ValueError("y must be finite with one value per observation")
        _glm.validate_response(y, self.family)
        w = self._prediction_weights(newdata, eta.shape[1], weights)
        if self.family != "gaussian":
            return _glm.log_likelihood(eta, y, self.family) * w
        return norm.logpdf(y, loc=eta, scale=self.sigma.T.reshape(-1, 1) / np.sqrt(w))

    def save(self, path):
        """Save a complete fit as compressed NPZ plus JSON metadata (no pickle)."""
        d = self.design
        array_fields = (
            "X",
            "y",
            "center",
            "scale",
            "protected",
            "response",
            "offset",
            "weights",
            "kept_rows",
        )
        arrays = {k: d[k] for k in array_fields if k in d}
        arrays["beta"] = self.beta
        if self.sigma is not None:
            arrays["sigma"] = self.sigma
        if self.lambda_ is not None:
            arrays["lambda"] = self.lambda_
        meta = dict(
            format_version=2,
            family=self.family,
            method=self.method,
            settings=self.settings,
            chain_seeds=self.chain_seeds,
            provenance=self.provenance,
            design={k: v for k, v in d.items() if k not in arrays},
        )
        arrays["metadata"] = np.array(json.dumps(meta))
        with Path(path).open("wb") as stream:
            np.savez_compressed(stream, **arrays)


def load_fit(path):
    """Load a fit written by ProtectedFit.save, without allowing pickle payloads."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata"]))
        if meta.get("format_version") not in (1, 2):
            raise ValueError("Unsupported fit format")
        d = meta["design"]
        array_fields = (
            "X",
            "y",
            "center",
            "scale",
            "protected",
            "response",
            "offset",
            "weights",
            "kept_rows",
        )
        d.update({k: z[k].copy() for k in array_fields if k in z})
        return ProtectedFit(
            z["beta"].copy(),
            z["sigma"].copy() if "sigma" in z else None,
            z["lambda"].copy() if "lambda" in z else None,
            d,
            meta["method"],
            meta["settings"],
            meta["chain_seeds"],
            meta["provenance"],
            _glm.validate_family(meta.get("family", "gaussian")),
        )


def _fit(
    x,
    y,
    protected,
    feature_names,
    draws,
    warmup,
    chains,
    thin,
    seed,
    standardize,
    intercept,
    variance_prior,
    method,
    lambda_prior,
    protected_rate,
    lasso,
    ridge,
    protected_sd,
    family,
    offset,
    weights,
    missing,
    intercept_sd,
):
    for name, value in (("draws", draws), ("chains", chains), ("thin", thin)):
        _scalar(value, name, lower=1, integer=True)
    _scalar(warmup, "warmup", integer=True)
    _scalar(warmup + draws * thin, "total iterations", lower=1, integer=True)
    if seed is not None:
        _scalar(seed, "seed", integer=True)
    family = _glm.validate_family(family)
    vp = _pair(variance_prior, "variance_prior") if family == "gaussian" else None
    lp = _pair(lambda_prior, "lambda_prior")
    if protected_sd is None:
        protected_sd = 100 if family == "gaussian" else 2.5
    _scalar(intercept_sd, "intercept_sd", strict=True)
    _scalar(protected_rate, "protected_rate", strict=True)
    _scalar(protected_sd, "protected_sd", strict=True)
    _scalar(lasso, "lasso")
    _scalar(ridge, "ridge")
    d = _design(
        x, y, feature_names, protected, standardize, intercept, offset, weights, missing, family
    )
    if method == "elastic_net" and lasso == 0 and ridge == 0 and (~d["protected"]).any():
        raise ValueError("At least one penalty must be positive for unprotected predictors")
    settings = dict(
        draws=int(draws),
        warmup=int(warmup),
        chains=int(chains),
        thin=int(thin),
        seed=int(seed) if seed is not None else None,
        variance_prior=vp.tolist() if vp is not None else None,
        family=family,
        missing=missing,
        intercept_sd=float(intercept_sd),
        lambda_prior=lp.tolist(),
        protected_rate=float(protected_rate),
        lasso=float(lasso),
        ridge=float(ridge),
        protected_sd=float(protected_sd),
    )
    seeds = [
        int(s.generate_state(1)[0])
        for s in np.random.SeedSequence(int(seed) if seed is not None else None).spawn(int(chains))
    ]
    results = [
        _chain(d, settings, method, s)
        if family == "gaussian"
        else _glm.chain(d, settings, method, s, _local_variance)
        for s in seeds
    ]
    beta = np.stack([r[0] for r in results], axis=1)
    sigma = np.stack([r[1] for r in results], axis=1) if family == "gaussian" else None
    lam = (
        np.stack([r[2] for r in results], axis=1)
        if method == "lasso" and (~d["protected"]).any()
        else None
    )
    from . import __version__

    return ProtectedFit(
        beta,
        sigma,
        lam,
        d,
        method,
        settings,
        seeds,
        dict(
            package_version=__version__,
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            rng="numpy.random.Generator(PCG64)",
        ),
        family,
    )


def protect_lasso(
    x,
    y,
    *,
    protected=(),
    feature_names=None,
    draws=1000,
    warmup=1000,
    chains=4,
    thin=1,
    seed=123,
    standardize=True,
    intercept=True,
    variance_prior=(2, 1),
    lambda_prior=(1, 0.1),
    protected_rate=1,
    family="gaussian",
    offset=None,
    weights=None,
    missing="raise",
    intercept_sd=5,
):
    """Fit residual-scaled hierarchical Bayesian partially protected Lasso.

    x: finite numeric matrix or numeric DataFrame; y: finite response vector.
    protected: exact feature names, independent of position. Unnamed matrices
    use x1, x2, ... unless feature_names is supplied. Protected local variances
    have Exp(protected_rate) priors, so they still receive fixed local shrinkage.
    Only unprotected local variances update lambda^2 ~ Gamma(shape, rate).
    variance_prior is inverse-gamma (shape, scale) in response units; (2,1)
    has mean variance 1 and is not universally weak. draws are retained per
    chain after warmup and thin. seed uses local RNGs and never changes NumPy's
    global RNG. standardize uses training sample SDs; priors apply on that
    scale. The Gaussian intercept has a flat prior. For family="binomial"
    (numeric 0/1) or "poisson" (nonnegative integers) there is no residual
    scale, and the centered intercept has a Normal(0, intercept_sd**2) prior.
    offset is additive on the link scale and weights are Gaussian relative
    precisions or positive integer discrete frequencies. missing="drop" fits
    complete cases without imputation; kept_rows records original positions.
    See docs/mathematics.md.
    """
    return _fit(
        x,
        y,
        protected,
        feature_names,
        draws,
        warmup,
        chains,
        thin,
        seed,
        standardize,
        intercept,
        variance_prior,
        "lasso",
        lambda_prior,
        protected_rate,
        1,
        0,
        100,
        family,
        offset,
        weights,
        missing,
        intercept_sd,
    )


def protect_elastic_net(
    x,
    y,
    *,
    protected=(),
    feature_names=None,
    draws=1000,
    warmup=1000,
    chains=4,
    thin=1,
    seed=123,
    standardize=True,
    intercept=True,
    variance_prior=(2, 1),
    lasso=1,
    ridge=1,
    protected_sd=None,
    family="gaussian",
    offset=None,
    weights=None,
    missing="raise",
    intercept_sd=5,
):
    """Fit BPEN with fixed L1 rate and L2 precision.

    Unprotected prior: proportional to exp(-lasso*abs(beta)-ridge*beta^2/2).
    Protected prior: N(0,protected_sd^2), independent of residual variance.
    lasso is the RECIPROCAL of the JAS paper Appendix 2's Laplace scale.
    Larger lasso/ridge strengthens shrinkage. lasso=0 is ridge; ridge=0 is
    residual-independent Lasso, distinct from protect_lasso's hierarchy.
    At least one penalty must be positive unless every feature is protected.
    The default protected_sd is 100 for Gaussian and 2.5 for discrete models.
    Other arguments follow protect_lasso.
    """
    return _fit(
        x,
        y,
        protected,
        feature_names,
        draws,
        warmup,
        chains,
        thin,
        seed,
        standardize,
        intercept,
        variance_prior,
        "elastic_net",
        (1, 0.1),
        1,
        lasso,
        ridge,
        protected_sd,
        family,
        offset,
        weights,
        missing,
        intercept_sd,
    )
