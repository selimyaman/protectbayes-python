"""Bernoulli-logit and Poisson-log likelihoods and exact slice updates."""

import numpy as np
from scipy.special import expit, gammaln, logsumexp


def validate_family(family):
    if not isinstance(family, str) or family not in ("gaussian", "binomial", "poisson"):
        raise ValueError("family must be gaussian, binomial (Bernoulli), or poisson")
    return family


def validate_response(y, family):
    if family == "binomial" and not np.isin(y, (0, 1)).all():
        raise ValueError("Binomial outcomes must be numeric 0 or 1")
    if family == "poisson" and np.any((y < 0) | (y != np.floor(y))):
        raise ValueError("Poisson outcomes must be nonnegative integers")


def log_likelihood(eta, y, family):
    if family == "binomial":
        return -np.logaddexp(0, (1 - 2 * y) * eta)
    with np.errstate(over="ignore", invalid="ignore"):
        value = y * eta - np.exp(eta) - gammaln(y + 1)
    return np.where(np.isnan(value), -np.inf, value)


def mean_response(eta, family):
    if family == "gaussian":
        return eta
    if family == "binomial":
        return expit(eta)
    with np.errstate(over="ignore"):
        mu = np.exp(eta)
    if not np.isfinite(mu).all():
        raise ValueError("Poisson prediction overflow; check newdata and offsets")
    return mu


def _slice(current, density, height, width, rng):
    # Randomly split finite stepping-out budget (Neal, 2003).
    left = current - rng.random() * width
    right = left + width
    j = rng.integers(64)
    k = 63 - j
    while j > 0 and density(left) > height:
        left -= width
        j -= 1
    while k > 0 and density(right) > height:
        right += width
        k -= 1
    for _ in range(2000):
        z = rng.uniform(left, right)
        if density(z) >= height:
            return z
        if z < current:
            left = z
        else:
            right = z
    raise FloatingPointError("GLM slice sampler failed; rescale data or revise priors")


def chain(d, cfg, method, seed, local_variance):
    rng = np.random.default_rng(seed)
    family = cfg["family"]
    X, y, offset, weight = (d[k] for k in ("X", "response", "offset", "weights"))
    at = int(d["intercept"])
    p = X.shape[1]
    if at:
        X = np.column_stack((np.ones(len(X)), X))
    reg = ~d["protected"]
    lp = cfg["lambda_prior"]
    hierarchical = method == "lasso"
    lasso, ridge = cfg["lasso"], cfg["ridge"]
    wy = weight * y
    total_y = wy.sum()
    b = np.zeros(p + at)
    if at and family == "binomial":
        b[0] = (
            np.log(total_y + 0.5)
            - np.log((weight * (1 - y)).sum() + 0.5)
            - np.average(offset, weights=weight)
        )
    elif at:
        b[0] = np.log(total_y + 0.5) - logsumexp(offset, b=weight)

    if family == "binomial":
        sign = 1 - 2 * y

        def likelihood(z):
            return -np.sum(weight * np.logaddexp(0, sign * (z + offset)))
    else:

        def likelihood(z):
            e = z + offset
            if not np.isfinite(e).all():
                return -np.inf
            with np.errstate(over="ignore", invalid="ignore"):
                value = np.sum(wy * e - weight * np.exp(e))
            return -np.inf if not np.isfinite(value) else value

    xb = X @ b
    ll = likelihood(xb)
    curvature = 0.25 if family == "binomial" else max(0.1, total_y / weight.sum())
    info = (X**2).T @ weight * curvature
    if not np.isfinite(ll) or not np.isfinite(info).all():
        raise FloatingPointError("Non-finite initial GLM state; check data and offsets")
    lam2 = rng.gamma(lp[0], 1 / lp[1]) if hierarchical and reg.any() else None
    v = np.ones(p)
    draws, warmup, thin = (cfg[k] for k in ("draws", "warmup", "thin"))
    B = np.empty((draws, p + at))
    L = np.empty(draws) if lam2 is not None else None

    for i in range(warmup + draws * thin):
        if hierarchical:
            sd = np.sqrt(v)
        else:
            sd = np.full(p, cfg["protected_sd"])
            sd[reg] = 1 / np.sqrt(ridge + (1 / v[reg] if lasso > 0 else 0))
        if at:
            sd = np.r_[cfg["intercept_sd"], sd]
        width = np.maximum(2 / np.sqrt(info + 1 / sd**2), np.finfo(float).eps)
        for j in range(len(b)):
            current, column, scale = b[j], X[:, j], sd[j]

            def target(z, current=current, column=column, scale=scale, xb=xb):
                return likelihood(xb + (z - current) * column) - 0.5 * (z / scale) ** 2

            height = ll - 0.5 * (current / scale) ** 2 - rng.exponential()
            b[j] = _slice(current, target, height, width[j], rng)
            xb = xb + (b[j] - current) * column
            ll = likelihood(xb)
        xb = X @ b
        ll = likelihood(xb)
        if not np.isfinite(ll):
            raise FloatingPointError("Non-finite GLM sampler state")
        slope = b[at:]
        if hierarchical:
            rates = np.full(p, np.sqrt(2 * cfg["protected_rate"]))
            if lam2 is not None:
                rates[reg] = np.sqrt(lam2)
            v = local_variance(slope, rates, rng)
            if lam2 is not None:
                lam2 = rng.gamma(lp[0] + reg.sum(), 1 / (lp[1] + v[reg].sum() / 2))
                if not np.isfinite(lam2) or lam2 <= 0:
                    raise FloatingPointError("Non-finite Lasso rate")
        elif lasso > 0 and reg.any():
            v[reg] = local_variance(slope[reg], lasso, rng)
        if i >= warmup and (i - warmup + 1) % thin == 0:
            k = (i - warmup + 1) // thin - 1
            raw = slope / d["scale"]
            B[k] = np.r_[b[0] - d["center"] @ raw, raw] if at else raw
            if L is not None:
                L[k] = np.sqrt(lam2)
    return B, None, L
