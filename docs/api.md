# Python API

Import `protect_lasso`, `protect_elastic_net`, `cv_protect` and `load_fit` from
`protectbayes`. All fit-time operations are local; no network or implicit file
writes. Python >=3.10, NumPy, SciPy, pandas and ArviZ are required.

## Fitting

```python
protect_lasso(x, y, *, protected=(), feature_names=None,
              draws=1000, warmup=1000, chains=4, thin=1, seed=123,
              standardize=True, intercept=True,
              variance_prior=(2,1), lambda_prior=(1,0.1), protected_rate=1,
              family="gaussian", offset=None, weights=None,
              missing="raise", intercept_sd=5)

protect_elastic_net(x, y, *, protected=(), feature_names=None,
                    draws=1000, warmup=1000, chains=4, thin=1, seed=123,
                    standardize=True, intercept=True,
                    variance_prior=(2,1), lasso=1, ridge=1, protected_sd=None,
                    family="gaussian", offset=None, weights=None,
                    missing="raise", intercept_sd=5)
```

`x` is an n-by-p numeric array or numeric pandas DataFrame. At least three
retained rows and one predictor are required. DataFrame column names are
preserved; unnamed arrays use `x1`, `x2`, … unless `feature_names` is
supplied. Constants, infinity, and nonnumeric features are rejected. Encode
categories before fitting and reuse the same encoding for prediction.

| Input | Contract |
|---|---|
| `family="gaussian"` (default) | Continuous numeric `y`; identity link and residual variance |
| `family="binomial"` | Bernoulli trials coded as numeric 0 or 1; logit link, not grouped successes/trials |
| `family="poisson"` | Nonnegative integer counts; log link |
| `offset` | One known value per row, added on the link scale; e.g. log-exposure for Poisson |
| `weights` | Positive relative precisions for Gaussian (variance = sigma² / weight); positive integer observation frequencies otherwise. Not survey weights |
| `missing` | `"raise"` rejects missing inputs; `"drop"` explicitly fits complete cases, without imputation. Inspect zero-based `fit.design["kept_rows"]` |
| `intercept_sd` | Normal prior SD for the centred intercept in a discrete fit |
| `protected_sd` | In BPEN, `None` selects 100 for Gaussian or 2.5 for discrete fits |

`protected` is a sequence of unique, exact names. All-protected and
no-protection fits are supported. `draws` counts retained draws per chain;
`warmup` counts discarded iterations; `thin` defaults to 1. A local NumPy
Generator/SeedSequence controls chains without changing global RNG state.
`seed=None` uses OS entropy; the generated chain seeds remain in the fit.

Predictor scaling uses training sample standard deviations, and centering
occurs only when an intercept is fitted (weighted means for Gaussian precision
weights). Priors apply on that scale. Coefficients use original predictor units
on the link scale. Predictions are on the response scale. `variance_prior`
is inverse-gamma shape/scale; `lambda_prior` is Gamma shape/rate on the global
squared BPL rate.
Read the mathematics before choosing prior scales.

## Fitted result

`ProtectedFit` exposes:

| Attribute / method | Meaning |
|---|---|
| `beta` | Array (draw, chain, coefficient), including any intercept |
| `family`, `sigma` | Fitted likelihood; residual SD array (draw, chain) for Gaussian or `None` for discrete fits |
| `lambda_` | BPL global rate array, or None if unused |
| `coefficient_names`, `coef_` | Original-unit names and posterior means |
| `design`, `settings`, `chain_seeds`, `provenance` | Stored preprocessing and reproducibility metadata |
| `summary(level=.95)` | Coefficient DataFrame with equal-tailed intervals and diagnostics |
| `diagnostics()` | Rank-normalized R-hat, bulk/tail ESS, mean/SD MCSE |
| `predict(newdata=None, *, interval=None, level=.95, seed=123, offset=None, weights=None)` | Mean vector, or [mean, lower, upper] matrix |
| `posterior_epred(newdata=None, *, offset=None)` | Conditional-mean draws, (draws*chains) by observations |
| `posterior_predict(newdata=None, *, seed=123, offset=None, weights=None)` | Replicated observations, same shape |
| `log_lik(newdata=None, y=None, *, offset=None, weights=None)` | Pointwise log likelihood, same shape |
| `to_arviz()` | ArviZ DataTree for 1.x; InferenceData for 0.x |
| `plot(type="intervals", ...)` | Matplotlib Figure; see the [gallery](visualizations.md) and install the optional `plot` extra |
| `save(path)` / `load_fit(path)` | NPZ arrays and JSON metadata, with pickle disabled |

Flattened posterior matrices list one chain's draws before the next chain.
`predict` accepts interval='credible' for mean uncertainty or 'prediction' for
observation uncertainty. New numeric arrays must keep training column order;
DataFrames are matched by names. Responses are never needed for prediction.
Omitting `newdata` uses the retained complete training design. New predictors must be
complete; if training used explicit offsets, supply the corresponding offsets for
new data. New Gaussian prediction precision defaults to one. Discrete predictive
draws describe one response per row even when frequencies were used for fitting;
frequency-weighted `log_lik()` values describe grouped likelihoods, not individual
LOO contributions. Stored arrays are mutable: editing them changes summaries.
Saved files contain training data; handle them according to your data-governance
rules.

## Cross-validation

```python
cv_protect(x, y, *, grid=((.5,0), (1,0), (1,1)), folds=5,
           fold_id=None, seed=123, feature_names=None, family="gaussian",
           offset=None, weights=None, missing="raise", **fit_kwargs)
```

Grid rows are (L1 rate, L2 precision), or a DataFrame with `lasso` and `ridge`
columns. `fit_kwargs` forwards protection, sampling, and prior settings;
`family`, `offset`, `weights`, and `missing` are explicit CV arguments. For discrete outcomes, CV uses
negative log posterior predictive density (`neg_log_score`); for Gaussian
it uses `mse`. In drop mode the prediction vector keeps input order and
contains NaN at omitted positions.
`fold_id` optionally supplies consecutive labels 1..K, enabling group-aware
splits. Each training fold fits its own scaling. Category encoding and any
imputation must also respect the fold boundary in your pipeline.

Returns `CVResult` with scores, per-fold diagnostics, fold_id, a **zero-based**
best grid row, held-out predictions for that row, and the selected refitted
model. The selected error is optimistic after tuning. Use a separate test set
or nested CV for honest assessment. Weak fold diagnostics emit a warning.
