"""Fold-local Bayesian elastic-net tuning without test-outcome preprocessing."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from ._glm import validate_family
from .core import ProtectedFit, _observations, _scalar, protect_elastic_net


@dataclass
class CVResult:
    """CV selection results; best is a zero-based grid row, fit uses all input rows."""

    scores: pd.DataFrame
    fold_scores: pd.DataFrame
    fold_id: np.ndarray
    best: int
    predictions: np.ndarray
    fit: ProtectedFit


def cv_protect(
    x,
    y,
    *,
    grid=((0.5, 0), (1, 0), (1, 1)),
    folds=5,
    fold_id=None,
    seed=123,
    feature_names=None,
    family="gaussian",
    offset=None,
    weights=None,
    missing="raise",
    **fit_kwargs,
):
    """Choose fixed BPEN penalty pairs by MSE or negative log predictive density.

    Scores use relative precision for Gaussian and frequencies for discrete
    families. With missing='drop', omitted rows have NaN predictions and
    never contribute to either training or validation scores.

    grid is an (n,2) numeric array or DataFrame with lasso/ridge columns.
    fold_id optionally contains consecutive labels 1..K, e.g. for grouped
    splits. Preprocessing is learned separately on each training fold. The
    selected CV error is optimistic after tuning; use nested CV or an untouched
    test set. No rolling time splits are implemented. fit_kwargs are passed to
    protect_elastic_net, excluding its data, seed, penalties and feature_names.
    """
    family = validate_family(family)
    score_name = "mse" if family == "gaussian" else "neg_log_score"
    X, y, off, weight, keep, frame_names = _observations(x, y, offset, weights, missing, family)
    retained = int(keep.sum())
    names = feature_names if feature_names is not None else frame_names
    if feature_names is not None and frame_names is not None and list(feature_names) != frame_names:
        raise ValueError("feature_names must match DataFrame columns")
    n = len(X)
    if retained < 6:
        raise ValueError("Need at least six complete rows")
    if hasattr(grid, "columns"):
        if set(grid.columns) != {"lasso", "ridge"}:
            raise ValueError("grid needs lasso and ridge columns")
        grid = grid[["lasso", "ridge"]].to_numpy()
    grid = np.asarray(grid, dtype=float)
    if (
        grid.ndim != 2
        or grid.shape[1] != 2
        or len(grid) < 1
        or np.any(~np.isfinite(grid) | (grid < 0))
    ):
        raise ValueError("grid must contain nonnegative finite (lasso, ridge) pairs")
    if {"seed", "lasso", "ridge", "x", "y", "feature_names"}.intersection(fit_kwargs):
        raise ValueError("Do not override data, seed or penalties in fit_kwargs")
    if seed is not None:
        _scalar(seed, "seed", integer=True)
    rng = np.random.default_rng(int(seed) if seed is not None else None)
    if fold_id is None:
        _scalar(folds, "folds", lower=2, integer=True)
        if folds > retained:
            raise ValueError("folds exceeds the number of complete rows")
        ids = np.ones(n, dtype=int)
        ids[keep] = rng.permutation(np.arange(retained) % int(folds) + 1)
    else:
        ids = np.asarray(fold_id)
        if ids.shape != (n,) or ids.dtype.kind not in "iuf" or not np.isfinite(ids).all():
            raise ValueError("fold_id must contain one finite integer label per row")
        if np.any(ids != np.floor(ids)) or ids.min() != 1 or ids.max() > n:
            raise ValueError("fold_id must use consecutive integer labels starting at 1")
        ids = ids.astype(int)
        if not np.array_equal(np.unique(ids), np.arange(1, ids.max() + 1)):
            raise ValueError("fold_id must use consecutive integer labels starting at 1")
    K = ids.max()
    held_count = np.bincount(ids[keep], minlength=K + 1)[1:]
    if K < 2 or np.any((retained - held_count < 3) | (held_count == 0)):
        raise ValueError("Each fold needs three complete training rows and one held-out row")
    preds = np.full((n, len(grid)), np.nan)
    losses = np.full_like(preds, np.nan)
    fold_scores = []
    seeds = rng.integers(0, 2**31 - 1, size=len(grid) * K + 1)
    count = 0
    for g, (lasso, ridge) in enumerate(grid):
        for fold in range(1, K + 1):
            held = (ids == fold) & keep
            train = (ids != fold) & keep
            held_offset = off[held] if offset is not None else None
            fit = protect_elastic_net(
                X[train],
                y[train],
                family=family,
                offset=off[train] if offset is not None else None,
                weights=weight[train] if weights is not None else None,
                feature_names=names,
                lasso=lasso,
                ridge=ridge,
                seed=int(seeds[count]),
                **fit_kwargs,
            )
            count += 1
            preds[held, g] = fit.predict(X[held], offset=held_offset)
            if family == "gaussian":
                losses[held, g] = (y[held] - preds[held, g]) ** 2
            else:
                ll = fit.log_lik(X[held], y[held], offset=held_offset)
                losses[held, g] = np.log(ll.shape[0]) - logsumexp(ll, axis=0)
            dg = fit.diagnostics()
            fold_scores.append(
                dict(
                    candidate=g,
                    fold=fold,
                    n=int(held.sum()),
                    max_rhat=float(dg.r_hat.max(skipna=False)),
                    min_ess_bulk=float(dg.ess_bulk.min(skipna=False)),
                    **{score_name: float(np.average(losses[held, g], weights=weight[held]))},
                )
            )
    fs = pd.DataFrame(fold_scores)
    if (
        (~np.isfinite(fs.max_rhat))
        | (fs.max_rhat > 1.01)
        | (~np.isfinite(fs.min_ess_bulk))
        | (fs.min_ess_bulk < 100)
    ).any():
        warnings.warn(
            "Some CV chains have weak diagnostics; inspect fold_scores and increase draws",
            RuntimeWarning,
            stacklevel=2,
        )
    scores = pd.DataFrame(grid, columns=["lasso", "ridge"])
    scores[score_name] = np.average(losses[keep], axis=0, weights=weight[keep])
    if not np.isfinite(scores[score_name]).any():
        raise ValueError("No candidate had a finite cross-validation score")
    best = int(np.argmin(scores[score_name]))
    fit = protect_elastic_net(
        X,
        y,
        feature_names=names,
        family=family,
        offset=off if offset is not None else None,
        weights=weight if weights is not None else None,
        missing=missing,
        lasso=grid[best, 0],
        ridge=grid[best, 1],
        seed=int(seeds[-1]),
        **fit_kwargs,
    )
    return CVResult(scores, fs, ids, best, preds[:, best], fit)
