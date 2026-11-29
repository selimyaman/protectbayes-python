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


def _matrix(x):
    # Numeric DataFrames are supported without a mandatory pandas import.
    names = list(x.columns) if hasattr(x, "columns") else None
    a = np.asarray(x)
    if a.ndim != 2 or a.dtype.kind not in "iuf":
        raise ValueError("x must be a numeric matrix; encode categorical columns explicitly")
    a = np.array(a, dtype=float, copy=True)
    if not np.all(np.isfinite(a)):
        raise ValueError("Predictors must be finite; missing values are not silently removed")
    return a, names


def _design(x, y, feature_names, protected, standardize, intercept):
    _flag(standardize, "standardize")
    _flag(intercept, "intercept")
    X, frame_names = _matrix(x)
    if X.shape[0] < 3 or X.shape[1] < 1:
        raise ValueError("x needs at least three rows and one column")
    y = np.asarray(y)
    if y.dtype.kind not in "iuf" or y.shape != (len(X),) or not np.all(np.isfinite(y)):
        raise ValueError("y must be a finite numeric vector with one value per row")
    y = y.astype(float, copy=True)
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
    center = X.mean(axis=0) if intercept else np.zeros(X.shape[1])
    sd = X.std(axis=0, ddof=1)
    if np.any(~np.isfinite(sd) | (sd <= 0)):
        raise ValueError("Constant or numerically invalid predictor columns are not supported")
    scale = sd if standardize else np.ones(X.shape[1])
    yc = y.mean() if intercept else 0.0
    X = (X - center) / scale
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y - yc)):
        raise ValueError("Data scaling overflow")
    return dict(
        X=X,
        y=y - yc,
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
                alpha = rng.normal(d["y_center"], np.sqrt(s / n)) - d["center"] @ raw
                B[k] = np.r_[alpha, raw]
            else:
                B[k] = raw
            S[k], L[k] = np.sqrt(s), np.sqrt(lam2)
    return B, S, L


@dataclass
class ProtectedFit:
    """Posterior result; beta has axes (draw, chain, coefficient), sigma (draw, chain).

    Coefficients and predictions use original data units. Retained preprocessing
    comes only from training data. The mutable arrays are public for analysis;
    changing them changes subsequent summaries. Use save/load_fit for safe NPZ
    persistence without executable pickle objects.
    """

    beta: np.ndarray
    sigma: np.ndarray
    lambda_: np.ndarray | None
    design: dict
    method: str
    settings: dict
    chain_seeds: list[int]
    provenance: dict

    @property
    def coefficient_names(self):
        return (["(Intercept)"] if self.design["intercept"] else []) + self.design["names"]

    @property
    def coef_(self):
        """Posterior means in coefficient_names order, including any intercept."""
        return self.beta.mean(axis=(0, 1))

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

    def posterior_epred(self, newdata=None):
        """Conditional mean draws, (draws*chains) by rows, flattened by chain."""
        X = self._matrix(newdata)
        if self.design["intercept"]:
            X = np.column_stack([np.ones(len(X)), X])
        return self._flat_beta() @ X.T

    def posterior_predict(self, newdata=None, *, seed=123):
        """Replicated observations including parameter and observation uncertainty."""
        mu = self.posterior_epred(newdata)
        if seed is not None:
            _scalar(seed, "seed", integer=True)
        rng = np.random.default_rng(seed)
        return mu + rng.normal(size=mu.shape) * self.sigma.T.reshape(-1, 1)

    def predict(self, newdata=None, *, interval=None, level=0.95, seed=123):
        """Mean predictions, or columns [mean, lower, upper] for an interval.

        interval=None, 'credible' (conditional mean), or 'prediction' (new
        observations). New data never needs outcomes. Matrix columns must have
        training order; DataFrame columns are aligned by exact names.
        """
        _scalar(level, "level", strict=True)
        if level >= 1:
            raise ValueError("level must be below one")
        if interval not in (None, "credible", "prediction"):
            raise ValueError("interval must be None, 'credible' or 'prediction'")
        mu = self.posterior_epred(newdata)
        if interval is None:
            return mu.mean(axis=0)
        samples = self.posterior_predict(newdata, seed=seed) if interval == "prediction" else mu
        q = np.quantile(samples, [(1 - level) / 2, 1 - (1 - level) / 2], axis=0)
        return np.column_stack([mu.mean(axis=0), q.T])

    def to_arviz(self):
        """ArviZ DataTree (1.x) or InferenceData (0.x), preserving named chains."""
        import arviz as az

        variables = {
            f"beta:{name}": self.beta[:, :, j].T for j, name in enumerate(self.coefficient_names)
        }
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

    def log_lik(self, newdata=None, y=None):
        """Pointwise Gaussian log density, (draws*chains) by observations."""
        if y is None:
            if newdata is not None:
                raise ValueError("Supply y for newdata")
            y = self.design["y"] + self.design["y_center"]
        mu = self.posterior_epred(newdata)
        y = np.asarray(y)
        if y.shape != (mu.shape[1],) or y.dtype.kind not in "iuf" or not np.isfinite(y).all():
            raise ValueError("y must be finite with one value per observation")
        return norm.logpdf(y, loc=mu, scale=self.sigma.T.reshape(-1, 1))

    def save(self, path):
        """Save a complete fit as compressed NPZ plus JSON metadata (no pickle)."""
        d = self.design
        arrays = {k: d[k] for k in ("X", "y", "center", "scale", "protected")}
        arrays.update(beta=self.beta, sigma=self.sigma)
        if self.lambda_ is not None:
            arrays["lambda"] = self.lambda_
        meta = dict(
            format_version=1,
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
        if meta.get("format_version") != 1:
            raise ValueError("Unsupported fit format")
        d = meta["design"]
        d.update({k: z[k].copy() for k in ("X", "y", "center", "scale", "protected")})
        return ProtectedFit(
            z["beta"].copy(),
            z["sigma"].copy(),
            z["lambda"].copy() if "lambda" in z else None,
            d,
            meta["method"],
            meta["settings"],
            meta["chain_seeds"],
            meta["provenance"],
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
):
    for name, value in (("draws", draws), ("chains", chains), ("thin", thin)):
        _scalar(value, name, lower=1, integer=True)
    _scalar(warmup, "warmup", integer=True)
    _scalar(warmup + draws * thin, "total iterations", lower=1, integer=True)
    if seed is not None:
        _scalar(seed, "seed", integer=True)
    vp, lp = _pair(variance_prior, "variance_prior"), _pair(lambda_prior, "lambda_prior")
    _scalar(protected_rate, "protected_rate", strict=True)
    _scalar(protected_sd, "protected_sd", strict=True)
    _scalar(lasso, "lasso")
    _scalar(ridge, "ridge")
    d = _design(x, y, feature_names, protected, standardize, intercept)
    if method == "elastic_net" and lasso == 0 and ridge == 0 and (~d["protected"]).any():
        raise ValueError("At least one penalty must be positive for unprotected predictors")
    settings = dict(
        draws=int(draws),
        warmup=int(warmup),
        chains=int(chains),
        thin=int(thin),
        seed=int(seed) if seed is not None else None,
        variance_prior=vp.tolist(),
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
    results = [_chain(d, settings, method, s) for s in seeds]
    beta = np.stack([r[0] for r in results], axis=1)
    sigma = np.stack([r[1] for r in results], axis=1)
    lam = (
        np.stack([r[2] for r in results], axis=1)
        if method == "lasso" and (~d["protected"]).any()
        else None
    )
    return ProtectedFit(
        beta,
        sigma,
        lam,
        d,
        method,
        settings,
        seeds,
        dict(
            package_version="0.1.0",
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            rng="numpy.random.Generator(PCG64)",
        ),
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
    scale. intercept has a flat prior. See docs/mathematics.md.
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
    protected_sd=100,
):
    """Fit Gaussian BPEN with fixed L1 rate and L2 precision.

    Unprotected prior: proportional to exp(-lasso*abs(beta)-ridge*beta^2/2).
    Protected prior: N(0,protected_sd^2), independent of residual variance.
    lasso is the RECIPROCAL of the JAS paper Appendix 2's Laplace scale.
    Larger lasso/ridge strengthens shrinkage. lasso=0 is ridge; ridge=0 is
    residual-independent Lasso, distinct from protect_lasso's hierarchy.
    At least one penalty must be positive unless every feature is protected.
    Other arguments follow protect_lasso. Gaussian outcomes only.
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
    )
