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

Categorical variables are encoded rather than silently discarded. Missing
values error rather than silently dropping rows. Clean or impute data before
fitting, within training splits, and account for imputation uncertainty in the
analysis. New factor levels at prediction time error explicitly.

The BPL default interprets protected Gamma(1,1) as a prior on local variance,
which remains a fixed shrinkage prior. All-protected BPL is therefore not
flat-prior linear regression. For the JAS weak-normal protected prior, use
BPEN. Setting BPEN `ridge=0` produces its independent-scale Lasso limit, not
hierarchical BPL. The `variance_prior` default is a proper inverse-gamma(2,1),
not the old sampler's implicit improper prior. Set it deliberately in outcome
units; inspect the mathematics and perform sensitivity analyses.

The new interface supports Gaussian outcomes only. The later article discusses
logistic models, but the original public code does not supply that implementation.
Do not pass binary outcomes and interpret Gaussian fitted values as probabilities.
