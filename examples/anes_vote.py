"""Compare two priors for expected vote in the 1996 US election."""
from pathlib import Path

import numpy as np
import pandas as pd

from protectbayes import protect_elastic_net


def compare_priors():
    survey = pd.read_csv(Path(__file__).with_name("anes96.tsv"), sep="\t", quotechar="'")
    features = ["PID", "selfLR", "age", "educ", "income", "TVnews"]
    x, y = survey[features], survey["vote"]
    # Reserve every fifth row in the published file, starting at row five.
    test = np.arange(1, len(y) + 1) % 5 == 0
    baseline = np.mean((y.loc[~test].mean() - y.loc[test]) ** 2)
    print(f"Training-share baseline | Brier {baseline:.5f}")
    for prior, protected in [("Common", []), ("Protected", ["PID", "selfLR"])]:
        fit = protect_elastic_net(
            x.loc[~test], y.loc[~test], protected=protected, family="binomial",
            lasso=1, ridge=1, protected_sd=2.5, draws=1000, warmup=500, chains=4, seed=1996,
        )
        summary = fit.summary()
        probability = fit.predict(x.loc[test])
        brier = np.mean((probability - y.loc[test]) ** 2)
        assert np.all(np.isfinite(probability)) and np.all((probability >= 0) & (probability <= 1))
        assert len(probability) == 188
        print(f"{prior} prior | {sum(~test)} training, {sum(test)} held out | Brier {brier:.5f}")
        print(summary.to_string(index=False))
        yield prior, summary, brier


if __name__ == "__main__":
    list(compare_priors())
