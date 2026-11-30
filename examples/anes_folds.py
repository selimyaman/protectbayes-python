"""Repeat the ANES prior comparison with each fifth of the file held out in turn."""
from pathlib import Path

import numpy as np
import pandas as pd

from protectbayes import protect_elastic_net


def compare_folds():
    survey = pd.read_csv(Path(__file__).with_name("anes96.tsv"), sep="\t", quotechar="'")
    x = survey[["PID", "selfLR", "age", "educ", "income", "TVnews"]]
    y = survey["vote"]
    fold = np.arange(1, len(y) + 1) % 5
    predictions = pd.DataFrame(index=y.index, columns=["share", "common", "protected"], dtype=float)
    for number in range(5):
        test = fold == number
        predictions.loc[test, "share"] = y.loc[~test].mean()
        for model, terms in [("common", []), ("protected", ["PID", "selfLR"])]:
            fit = protect_elastic_net(
                x.loc[~test], y.loc[~test], protected=terms, family="binomial",
                lasso=1, ridge=1, protected_sd=2.5, draws=1000, warmup=500, chains=4, seed=1996,
            )
            predictions.loc[test, model] = fit.predict(x.loc[test])
    assert np.isfinite(predictions).all().all()
    losses = predictions.sub(y, axis="index").pow(2)
    print(losses.groupby(fold).mean().round(6).to_string())
    print("Pooled held-out Brier across all respondents")
    print(losses.mean().round(6).to_string())


if __name__ == "__main__":
    compare_folds()
