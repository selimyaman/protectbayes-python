"""Compare independent R and Python weighted/offset model posterior moments."""

from pathlib import Path

import numpy as np
import pandas as pd

from protectbayes import protect_elastic_net, protect_lasso

root = Path(__file__).resolve().parent
d = pd.read_csv(root / "extended-parity-data.csv")
rows = []
for family in ("gaussian", "binomial", "poisson"):
    fitter = protect_elastic_net if family == "binomial" else protect_lasso
    precision = "precision" if family == "gaussian" else "frequency"
    fit = fitter(
        d[["x1", "x2"]],
        d[family].to_numpy(),
        protected=["x1"],
        family=family,
        offset=d.offset.to_numpy(),
        weights=d[precision].to_numpy(),
        missing="drop",
        draws=3500,
        warmup=700,
        chains=4,
        seed=859,
    )
    dg = fit.diagnostics()
    arrays = {f"beta:{name}": fit.beta[:, :, j] for j, name in enumerate(fit.coefficient_names)}
    if fit.sigma is not None:
        arrays["sigma"] = fit.sigma
    if fit.lambda_ is not None:
        arrays["lambda"] = fit.lambda_
    for variable, arr in arrays.items():
        rows.append(
            dict(
                family=family,
                variable=variable,
                mean=arr.mean(),
                sd=arr.std(ddof=1),
                mcse_mean=dg.loc[variable, "mcse_mean"],
                mcse_sd=dg.loc[variable, "mcse_sd"],
                rhat=dg.loc[variable, "r_hat"],
                ess_bulk=dg.loc[variable, "ess_bulk"],
            )
        )

python = pd.DataFrame(rows)
r = pd.read_csv(root / "extended-parity-r.csv")
j = r.merge(python, on=["family", "variable"], suffixes=("_r", "_python"), validate="one_to_one")
for metric in ("mean", "sd"):
    se = np.hypot(j[f"mcse_{metric}_r"], j[f"mcse_{metric}_python"])
    j[f"z_{metric}"] = (j[f"{metric}_r"] - j[f"{metric}_python"]) / se
assert len(j) == len(r) == len(python)
assert np.isfinite(j[["z_mean", "z_sd"]]).all().all()
assert j[["z_mean", "z_sd"]].abs().max().max() < 6
assert j[["rhat_r", "rhat_python"]].max().max() < 1.02
j.to_csv(root / "extended-parity-comparison.csv", index=False)
print(j.groupby("family")[["z_mean", "z_sd"]].agg(lambda a: a.abs().max()))
print(f"PASS: {len(j)} posterior distributions compared; absolute mean and SD z below 6.")
