"""Fold-local Bayesian elastic-net tuning without test-outcome preprocessing."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .core import ProtectedFit, _matrix, _scalar, protect_elastic_net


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
    **fit_kwargs,
):
    """Choose fixed BPEN (lasso rate, ridge precision) pairs by held-out MSE.

    grid is an (n,2) numeric array or DataFrame with lasso/ridge columns.
    fold_id optionally contains consecutive labels 1..K, e.g. for grouped
    splits. Preprocessing is learned separately on each training fold. The
    selected CV error is optimistic after tuning; use nested CV or an untouched
    test set. No rolling time splits are implemented. fit_kwargs are passed to
    protect_elastic_net, excluding its data, seed, penalties and feature_names.
    """
    X, frame_names = _matrix(x)
    names = feature_names if feature_names is not None else frame_names
    if feature_names is not None and frame_names is not None and list(feature_names) != frame_names:
        raise ValueError("feature_names must match DataFrame columns")
    y = np.asarray(y)
    n = len(X)
    if n < 6 or y.shape != (n,) or y.dtype.kind not in "iuf" or not np.isfinite(y).all():
        raise ValueError("Need >=6 rows and one finite numeric response per row")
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
        if folds > n:
            raise ValueError("folds exceeds the number of rows")
        ids = rng.permutation(np.arange(n) % int(folds) + 1)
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
    if K < 2 or np.any(n - np.bincount(ids)[1:] < 3):
        raise ValueError("Each training fold needs at least three rows")
    preds = np.empty((n, len(grid)))
    fold_scores = []
    seeds = rng.integers(0, 2**31 - 1, size=len(grid) * K + 1)
    count = 0
    for g, (lasso, ridge) in enumerate(grid):
        for fold in range(1, K + 1):
            held = ids == fold
            fit = protect_elastic_net(
                X[~held],
                y[~held],
                feature_names=names,
                lasso=lasso,
                ridge=ridge,
                seed=int(seeds[count]),
                **fit_kwargs,
            )
            count += 1
            preds[held, g] = fit.predict(X[held])
            dg = fit.diagnostics()
            fold_scores.append(
                dict(
                    candidate=g,
                    fold=fold,
                    n=int(held.sum()),
                    mse=float(np.mean((y[held] - preds[held, g]) ** 2)),
                    max_rhat=float(dg.r_hat.max(skipna=False)),
                    min_ess_bulk=float(dg.ess_bulk.min(skipna=False)),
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
    scores["mse"] = ((preds - y[:, None]) ** 2).mean(axis=0)
    best = int(np.argmin(scores.mse))
    fit = protect_elastic_net(
        X,
        y,
        feature_names=names,
        lasso=grid[best, 0],
        ridge=grid[best, 1],
        seed=int(seeds[-1]),
        **fit_kwargs,
    )
    return CVResult(scores, fs, ids, best, preds[:, best], fit)
