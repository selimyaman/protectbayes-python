"""Run one article from its pinned data. See the article for installation and units."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from data import DESIGNS, read_source
from sklearn.linear_model import Lasso
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from protectbayes import protect_elastic_net, protect_lasso

SEED = 421
BPL = {"elections", "psychology", "statistics"}


def partitions(case, data, target):
    indices = np.arange(len(data))
    if case in {"elections", "survey"}:
        cutoff = 2004 if case == "elections" else 2010
        return [(indices[data.year <= cutoff], indices[data.year > cutoff])]
    if case == "finance":
        return [(indices[:-400], indices[-400:])]
    if case == "birth":
        return StratifiedKFold(5, shuffle=True, random_state=SEED).split(indices, data[target])
    if case == "statistics":
        return KFold(5, shuffle=True, random_state=SEED).split(indices)
    return [train_test_split(indices, test_size=0.25, random_state=SEED)]


def run(case, cache, output):
    frame, features, target, protected = DESIGNS[case](read_source(case, cache))
    binary = case == "birth"
    results, terms = [], []
    for fold, (train, test) in enumerate(partitions(case, frame, target)):
        x, new = frame.iloc[train][features], frame.iloc[test][features]
        y = frame.iloc[train][target]
        center, scale = (0, 1) if binary else (y.mean(), y.std())
        observed = frame.iloc[test][target]
        out = pd.DataFrame(
            {
                "id": frame.index[test],
                "fold": fold,
                "observed": observed.to_numpy(),
                "baseline": y.mean(),
                "n_train": len(y),
            }
        )
        if case == "elections":
            out["baseline"] = new.lag4.to_numpy()
            out["group"] = frame.iloc[test].year.to_numpy()
        elif case == "finance":
            out["baseline"] = 0.0
        elif case == "survey":
            out["group"] = frame.iloc[test].year.to_numpy()
        if case in {"statistics", "growth"}:
            # Tune only within the outer training sample, including feature scaling.
            grid = GridSearchCV(
                make_pipeline(StandardScaler(), Lasso(max_iter=50000)),
                {"lasso__alpha": np.geomspace(0.005, 1, 20)},
                scoring="neg_mean_squared_error",
                cv=KFold(5, shuffle=True, random_state=SEED),
            )
            grid.fit(x, (y - center) / scale)
            out["lasso_cv"] = center + scale * grid.predict(new)
            out["nonzero"] = np.count_nonzero(grid.best_estimator_[-1].coef_)
        for label, keep in [("common", []), ("protected", protected)]:
            sampler = protect_lasso if case in BPL else protect_elastic_net
            prior = (
                {"protected_rate": 1}
                if case in BPL
                else {"lasso": 1, "ridge": 1, "protected_sd": 2.5}
            )
            fit = sampler(
                x,
                (y - center) / scale,
                protected=keep,
                family="binomial" if binary else "gaussian",
                draws=1000,
                warmup=500,
                chains=4,
                seed=SEED + fold,
                **prior,
            )
            pred = fit.predict(new)
            if not np.isfinite(pred).all():
                raise ValueError("Non-finite prediction")
            out[label] = center + scale * pred
            summary = fit.summary().query("term != '(Intercept)'").copy()
            for col in ["mean", "lower", "upper"]:
                summary[col] *= scale
            summary["x_sd"] = x.std().reindex(summary.term).to_numpy()
            summary["model"], summary["fold"] = label, fold
            terms.append(summary)
        results.append(out)
    output.mkdir(parents=True, exist_ok=True)
    predicted = pd.concat(results, ignore_index=True)
    coeff = pd.concat(terms, ignore_index=True)
    predicted.to_csv(output / f"{case}-predictions.csv", index=False)
    coeff.to_csv(output / f"{case}-coefficients.csv", index=False)
    print(f"{case}: {len(frame)} rows, {len(features)} predictors, {len(predicted)} held out")
    for m in ["baseline", "lasso_cv", "common", "protected"]:
        if m in predicted:
            err = predicted[m] - predicted.observed
            score = (err**2).mean() if binary else np.sqrt((err**2).mean())
            print(f"{m:12s} {score:.6f}")
    print(f"Max slope R-hat {coeff.r_hat.max():.3f}, min bulk ESS {coeff.ess_bulk.min():.0f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=DESIGNS)
    parser.add_argument("--cache", type=Path, default=Path("fieldnotes-output/data"))
    parser.add_argument("--output", type=Path, default=Path("fieldnotes-output"))
    args = parser.parse_args()
    run(args.case, args.cache, args.output)
