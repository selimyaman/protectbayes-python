# Python API

Import `protect_lasso`, `protect_elastic_net`, `cv_protect` and `load_fit` from
`protectbayes`. All fit-time operations are local; no network or implicit file
writes. Python >=3.10, NumPy, SciPy, pandas and ArviZ are required.

## Fitting

```python
protect_lasso(x, y, *, protected=(), feature_names=None,
              draws=1000, warmup=1000, chains=4, thin=1, seed=123,
              standardize=True, intercept=True,
              variance_prior=(2,1), lambda_prior=(1,0.1), protected_rate=1)

protect_elastic_net(x, y, *, protected=(), feature_names=None,
                    draws=1000, warmup=1000, chains=4, thin=1, seed=123,
                    standardize=True, intercept=True,
                    variance_prior=(2,1), lasso=1, ridge=1, protected_sd=100)
```

`x` is an n-by-p numeric array or numeric pandas DataFrame. `y` is a finite
length-n numeric vector. At least 3 rows and 1 predictor are needed. DataFrame
column names are preserved; unnamed arrays use x1, x2, ... unless feature_names
is supplied. Constant columns, missing/nonfinite values and categorical types
error. Encode categories yourself and retain the training encoding. No formula,
weights, offsets, logistic or other non-Gaussian likelihood is supported.

`protected` is a sequence of unique, exact names. All-protected and
no-protection fits are supported. `draws` counts retained draws per chain;
`warmup` counts discarded iterations; `thin` defaults to 1. A local NumPy
Generator/SeedSequence controls chains without changing global RNG state.
`seed=None` uses OS entropy; the generated chain seeds remain in the fit.

Predictor scaling uses training sample standard deviations, and centering
occurs only when an intercept is fitted. Priors apply on that scale. Draws and
predictions are returned in original units. `variance_prior` is inverse-gamma
shape/scale; `lambda_prior` is Gamma shape/rate on the global squared BPL rate.
Read the mathematics before choosing prior scales.

## Fitted result

`ProtectedFit` exposes:

| Attribute / method | Meaning |
|---|---|
| `beta` | Array (draw, chain, coefficient), including any intercept |
| `sigma` | Residual SD array (draw, chain) |
| `lambda_` | BPL global rate array, or None if unused |
| `coefficient_names`, `coef_` | Original-unit names and posterior means |
| `design`, `settings`, `chain_seeds`, `provenance` | Stored preprocessing and reproducibility metadata |
| `summary(level=.95)` | Coefficient DataFrame with equal-tailed intervals and diagnostics |
| `diagnostics()` | Rank-normalized R-hat, bulk/tail ESS, mean/SD MCSE |
| `predict(newdata=None, interval=None, level=.95, seed=123)` | Mean vector, or [mean, lower, upper] matrix |
| `posterior_epred(newdata=None)` | Conditional-mean draws, (draws*chains) by observations |
| `posterior_predict(newdata=None, seed=123)` | Replicated observations, same shape |
| `log_lik(newdata=None, y=None)` | Pointwise Gaussian log likelihood, same shape |
| `to_arviz()` | ArviZ DataTree for 1.x; InferenceData for 0.x |
| `save(path)` / `load_fit(path)` | NPZ arrays and JSON metadata, with pickle disabled |

Flattened posterior matrices list one chain's draws before the next chain.
`predict` accepts interval='credible' for mean uncertainty or 'prediction' for
observation uncertainty. New numeric arrays must keep training column order;
DataFrames are matched by names. Responses are never needed for prediction.
No newdata uses the retained training design. Stored arrays are mutable: editing
them changes summaries. Saved files contain training data and should be handled
according to your data-governance rules.

## Cross-validation

```python
cv_protect(x, y, *, grid=((.5,0), (1,0), (1,1)), folds=5,
           fold_id=None, seed=123, feature_names=None, **fit_kwargs)
```

Grid rows are (L1 rate, L2 precision), or a DataFrame with `lasso` and `ridge`
columns. `fit_kwargs` forwards protection, sampling and prior settings.
`fold_id` optionally supplies consecutive labels 1..K, enabling group-aware
splits. Each training fold fits its own scaling. Category encoding and any
imputation must also respect the fold boundary in your pipeline.

Returns `CVResult` with scores, per-fold diagnostics, fold_id, a **zero-based**
best grid row, held-out predictions for that row, and the selected refitted
model. The selected error is optimistic after tuning. Use a separate test set
or nested CV for honest assessment. Weak fold diagnostics emit a warning.
