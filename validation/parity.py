"""Run after Rscript validation/parity.R; compare moments with combined MCSE."""

from pathlib import Path

import numpy as np
import pandas as pd

from protectbayes import protect_elastic_net, protect_lasso

root = Path(__file__).resolve().parents[1]
d = pd.read_csv(root / "validation/parity-data.csv")
x = d.drop(columns="y")
y = d.y.to_numpy()
rows = []
for method in ("lasso", "elastic_net", "ridge", "high_dim"):
    X, Y = (x.iloc[:4], y[:4]) if method == "high_dim" else (x, y)
    common = dict(protected=["x1", "x3"], draws=4000, warmup=1000, chains=4, seed=892)
    fit = (
        protect_lasso(X, Y, **common)
        if method in ("lasso", "high_dim")
        else protect_elastic_net(X, Y, lasso=0 if method == "ridge" else 1.2, ridge=0.7, **common)
    )
    dg = fit.diagnostics()
    arrays = {f"beta:{name}": fit.beta[:, :, j] for j, name in enumerate(fit.coefficient_names)}
    arrays["sigma"] = fit.sigma
    if fit.lambda_ is not None:
        arrays["lambda"] = fit.lambda_
    for name, a in arrays.items():
        rows.append(
            dict(
                method=method,
                variable=name,
                mean=a.mean(),
                sd=a.std(ddof=1),
                mcse_mean=dg.loc[name, "mcse_mean"],
                mcse_sd=dg.loc[name, "mcse_sd"],
                rhat=dg.loc[name, "r_hat"],
                ess_bulk=dg.loc[name, "ess_bulk"],
            )
        )
p = pd.DataFrame(rows)
p.to_csv(root / "validation/parity-python.csv", index=False)
r = pd.read_csv(root / "validation/parity-r.csv")
j = r.merge(p, on=["method", "variable"], suffixes=("_r", "_python"), validate="one_to_one")
for metric in ("mean", "sd"):
    se = np.sqrt(j[f"mcse_{metric}_r"] ** 2 + j[f"mcse_{metric}_python"] ** 2)
    j[f"z_{metric}"] = (j[f"{metric}_r"] - j[f"{metric}_python"]) / se
j.to_csv(root / "validation/parity-comparison.csv", index=False)
print(j.groupby("method")[["z_mean", "z_sd"]].agg(lambda a: np.abs(a).max()))
assert len(j) == len(p)
assert np.isfinite(j[["z_mean", "z_sd"]]).all().all()
assert j[["z_mean", "z_sd"]].abs().max().max() < 6
assert j[["rhat_r", "rhat_python"]].max().max() < 1.02
print(f"PASS: {len(j)} parameter distributions across four scenarios, within 6 combined MCSE.")
