# protectbayes for Python

**Bayesian partially protected Lasso and elastic net regression.**
Supports Gaussian, Bernoulli-logistic and Poisson-log likelihoods.

A Python implementation of the explicitly specified models in
[protectBayes for R](https://github.com/selimyaman/protectBayes), the improved
second version of [protectR](https://github.com/selimyaman/protectR), by
**Selim Yaman, Yasir Atalan and Jeff Gill**.

[![Tests](https://github.com/selimyaman/protectbayes-python/actions/workflows/tests.yaml/badge.svg)](https://github.com/selimyaman/protectbayes-python/actions/workflows/tests.yaml)
[Documentation](https://selimyaman.github.io/protectbayes-python/) ·
[Visualizations](https://selimyaman.github.io/protectbayes-python/docs/visualizations.html) ·
[Mathematics](https://selimyaman.github.io/protectbayes-python/docs/mathematics.html) · [Validation](https://selimyaman.github.io/protectbayes-python/docs/validation.html)

[Field notes: seven real-data tutorials in R and Python](https://selimyaman.github.io/protectbayes-python/docs/field-notes.html)

## Install

Python 3.10 or later.

```sh
python -m pip install "protectbayes==0.1.0.dev2"
```

For the figures, install `protectbayes[plot]==0.1.0.dev2`. [PyPI releases](https://pypi.org/project/protectbayes/#history).

## What changes when you protect party identification?

In the 1996 American National Election Studies, respondents reported which candidate they expected to vote for. We fitted the same six-predictor model twice, giving party identification and ideology their own priors in the second fit. The party-identification slope moved from 1.02 to 1.05 log odds per scale point. Predictions for the 188 held-out respondents barely changed.

![Posterior means and 95% intervals for party identification and ideology under the two priors](https://selimyaman.github.io/protectbayes-python/docs/figures/anes-vote.png)

[Read the election example and run it in Python](https://selimyaman.github.io/protectbayes-python/docs/anes-vote.html) · [Give two predictors a separate prior](https://selimyaman.github.io/protectbayes-python/docs/protect-two-predictors.html) · [Predict counts with unequal exposure](https://selimyaman.github.io/protectbayes-python/docs/poisson-exposure.html)

## Fit and predict

```python
import numpy as np
from protectbayes import protect_lasso, protect_elastic_net

rng = np.random.default_rng(41)
X = rng.normal(size=(120, 3))
y = 3 + 1.5 * X[:, 0] - 0.5 * X[:, 1] + rng.normal(size=120)
names = ["theory", "exploratory", "noise"]

bpl = protect_lasso(X[:90], y[:90], feature_names=names, protected=["theory"], seed=123)
bpen = protect_elastic_net(
    X[:90], y[:90], feature_names=names, protected=["theory"], lasso=1, ridge=0.5, seed=123
)
print(bpen.summary())
print(bpen.diagnostics())
print(bpen.predict(X[90:], interval="prediction"))
print(np.mean((y[90:] - bpen.predict(X[90:])) ** 2))
bpen.save("fit.npz")
```

For counts where each row has a known amount of exposure:

```python
exposure = rng.uniform(0.5, 3, size=len(X))
events = rng.poisson(exposure * np.exp(0.2 + 0.4 * X[:, 0]))
poisson_fit = protect_lasso(
    X[:90], events[:90], family="poisson",
    feature_names=names, protected=["theory"], offset=np.log(exposure[:90]),
)
expected_counts = poisson_fit.predict(X[90:], offset=np.log(exposure[90:]))
```

Use `family="binomial"` for numeric 0/1 outcomes, and `missing="drop"`
only to opt into complete-case fitting. The [API guide](https://selimyaman.github.io/protectbayes-python/docs/api.html)
documents weights, missing rows, and prediction shapes.

Use `load_fit("fit.npz")` to restore the complete fit without pickle.
`posterior_epred()` returns mean-response draws; `posterior_predict()` draws
new observations from the fitted likelihood. `log_lik()` returns observation
log likelihoods; `to_arviz()` exposes draws for further diagnostics.

`beta` has axes **draw, chain, coefficient**; `sigma` has axes draw, chain
for Gaussian fits and is absent for discrete likelihoods.
Coefficient names include the intercept when present. `coef_` contains
posterior means in the original predictor units on the link scale. Predictions accept numeric matrices
in training-column order, or numeric pandas DataFrames aligned by column name.
Categorical columns must be explicitly encoded; the Python API does not yet
provide R's formula/contrast interface. Save and reuse the training encoding.

## Visualizations

`bpen.plot(type="intervals")` separates protected and exploratory terms without
using a zero-crossing interval as a variable-selection rule.
`bpen.plot(type="prediction")` separates uncertainty in the mean from the
variation expected in a new observation. Install the optional plotting
dependency with
`python -m pip install "protectbayes[plot]==0.1.0.dev2"`.

[![Posterior coefficient intervals from a simulated protected Lasso fit](https://selimyaman.github.io/protectbayes-python/docs/figures/coefficients.svg)](https://selimyaman.github.io/protectbayes-python/docs/visualizations.html#coefficients)

[![Predictive uncertainty from a simulated protected elastic net fit](https://selimyaman.github.io/protectbayes-python/docs/figures/prediction.svg)](https://selimyaman.github.io/protectbayes-python/docs/visualizations.html#prediction)

[See the visualization gallery](https://selimyaman.github.io/protectbayes-python/docs/visualizations.html)
for examples, source code and convergence diagnostics. For a task-to-method
quick reference, see the [agent guide](https://selimyaman.github.io/protectbayes-python/llms.txt)
or its [GitHub mirror](https://github.com/selimyaman/protectbayes-python/blob/main/llms.txt).

## Statistical contract

* Gaussian BPL uses residual-scaled normal/exponential mixtures; discrete BPL uses the corresponding link-scale priors. Protected coefficients
  retain a fixed local shrinkage prior and are excluded from learning the
  global Lasso penalty.
* BPEN uses a fixed normal-Laplace prior for exploratory slopes and a weak
  normal prior for protected slopes. `lasso` is an L1 **rate**, so larger means
  stronger shrinkage. It equals the reciprocal of the paper's Appendix 2
  Laplace scale. `ridge` is L2 precision.
* BPEN `ridge=0` and `lasso=0` give its Lasso and ridge limits. Its Lasso limit
  differs from the hierarchical residual-scaled BPL model.
* Default `variance_prior=(2,1)` is inverse-gamma shape/scale with mean variance
  1 in response units. Choose a scientifically suitable scale; it is not
  universally weak.
* Protection never guarantees statistical significance, causality, exact
  sparsity or better prediction.
* Explicit offsets act on the linear predictor. Gaussian weights are relative
  observation precision; discrete weights are positive integer frequencies,
  not complex-survey weights. Missing training values are rejected unless
  complete-case fitting is explicitly requested.

`cv_protect()` tunes fixed BPEN penalties with training-fold scaling and held-out
MSE for Gaussian forecasts or negative log posterior predictive density for
discrete forecasts. Pass group-aware `fold_id` for clustered data. Selection
scores are optimistic after tuning; use an untouched test set or nested CV.

## Reliability

Gaussian Gibbs conditionals use Cholesky or auxiliary draws. Discrete
likelihoods use coordinate-wise slice sampling and conditional Gibbs updates.
Both use independent NumPy generators, rank-normalized ArviZ diagnostics and
safe NPZ persistence.
See the mathematical derivation and executed validation rather than treating
software output as proof of inferential validity. Check R-hat, bulk/tail ESS,
MCSE, traces and prior sensitivity. R/Python equivalence is distributional,
not identical random streams. Dense designs and stored posterior draws limit
very large datasets.

## Required scholarly citation

Please cite the articles in work using these methods; cite both for BPL and BPEN:

1. Yaman, S., Atalan, Y., & Gill, J. (2024). Bridging prediction and theory:
   Introducing the Bayesian Partially-Protected Lasso. *Electoral Studies*,
   87, 102730. [doi:10.1016/j.electstud.2023.102730](https://doi.org/10.1016/j.electstud.2023.102730).
2. Atalan, Y., Yaman, S., & Gill, J. (2026). Bayesian partially-protected
   regularization as a model selection tool. *Journal of Applied Statistics*,
   53(7), 1316–1341. [doi:10.1080/02664763.2025.2559025](https://doi.org/10.1080/02664763.2025.2559025).

Machine-readable citations are in `CITATION.cff` and `codemeta.json`.
Scholarly citation is requested separately from the MIT software license.

## Development and AI assistance

This implementation was prepared with AI assistance in Codex. The maintainer
requested the acknowledgement **“GPT-6.2 Astra, extra high.”** All three developers
retain attribution; AI assistance is not authorship or independent peer review.

Run `python -m pip install -e '.[dev]'`, `pytest`, `ruff check .`,
`python -m build` and `twine check dist/*`. See [contributing](https://selimyaman.github.io/protectbayes-python/CONTRIBUTING.html).
