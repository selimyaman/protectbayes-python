# Migrating from protectR

This document describes the shared statistical specification and the R predecessor. Python uses the same targets, with a numeric matrix/DataFrame API; see [Python API](api.md) for its interface. Formula encoding is R-only.

`protectBayes` is the improved second version of the `protectR` package,
distributed under a new package name. It preserves the three original
developers and cites both papers. Updated prior specifications, sampling,
protection by name and prediction handling mean that numerical results need
not match the first version.

| Old protectR | protectBayes |
|---|---|
| `bayesian_lasso(df, outcome_var, protected_vars)` | `protect_lasso(y ~ ., data, protected=...)` |
| `num.reps`, `burn` | `draws` retained **per chain**, `warmup` discarded **per chain** |
| `mean_beta` in standardized-predictor units | `coef(fit)` in original predictor/response units, with intercept |
| `beta_post` matrix | `fit$beta`: draw x chain x coefficient; `as_draws(fit)` |
| `calculate_mse(...)` | `mean((test$y - predict(fit,test))^2)` |
| `get_coefficients(model,df,outcome_var)` | `summary(fit)`; no training frame needed |
| `plot_beta_post` or `plot_from_coefs` | `plot(fit)` and `plot(fit,type="trace",parameter="x")` |
| Optional automatic file output | Explicit `saveRDS(fit,"fit.rds")` |
| No elastic-net fitter | `protect_elastic_net(...)` |

Protection names are case-sensitive. Unknown and duplicate names error. Formula
term protection includes all contrast columns for a factor, and interactions
must be protected explicitly by their term name. Inspect `fit$design$names`
and `fit$design$protected` to audit the actual decision. Protecting a main
effect does not automatically protect every interaction containing it.

Python accepts numeric arrays and numeric DataFrames, not formulas. Encode
categorical variables before fitting and apply the same column schema to new
data. Protection follows exact feature names. A Gaussian fit still uses
inverse-gamma shape/scale for the residual variance. BPL uses fixed local
shrinkage for protected slopes; BPEN's protected slopes instead have a proper
normal prior. Setting BPEN `ridge=0` does not turn it into hierarchical BPL.

Gaussian is the default. Binary and count outcomes opt into Bernoulli-logistic
or Poisson-log, respectively. See [the Python API](api.md) for offsets,
observation weights, and complete cases. For observations with missing values,
review whether complete-case filtering is scientifically appropriate; model or
impute the missingness separately when needed.

For visualizations, use `fit.plot(type="intervals")` or
`fit.plot(type="trace", parameter="x")`. Plotting is optional; see the
[gallery](visualizations.md) for installation and examples.
