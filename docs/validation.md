# Validation

The initial Gaussian implementation was validated on Python 3.13.5 with 29 passing tests,
including direct posterior integration, Gaussian conditional moments, the
zero-coefficient local-variance limit, high-dimensional sampling, protection
mapping, input errors, RNG isolation, prediction units, serialization,
ArviZ diagnostics and cross-validation. That baseline suite passed against ArviZ 1.3.0 and 0.22.0. Exact dependency versions
are recorded in `validation/requirements-validation.txt`; both test logs are
included. Wheel and source distributions pass `twine check`.

Independent R/Python comparisons cover BPL, BPEN, ridge and p>n designs:
34 parameter distributions, 4 chains, 4,000 retained draws and 1,000 warmup
per chain. The largest mean discrepancy is 1.84 combined Monte Carlo standard
errors; the largest SD discrepancy is 2.27. Both are below the prespecified
six-MCSE implementation-check threshold. Seeds and all input data, scripts
and parameter summaries are in validation/. This supports distributional
agreement, not bitwise equivalence or proof for every possible dataset.

The R implementation also has a 500-dataset prior-predictive calibration
study. See its [validation report](https://selimyaman.github.io/protectBayes/docs/validation.html).
That study is R evidence; it is not represented as a separate Python calibration
run. The two implementations are compared through independent random streams.

These historical R/Python distribution checks apply only to the Gaussian
implementation. They should not be read as numerical validation of a
different likelihood, or as evidence of better prediction on arbitrary data.

## Weighted and discrete development checks

The development version checks complete-case alignment, Gaussian whitening,
offsets and observation weights, discrete scoring and old NPZ reads. Three
independent numerical integrals check protected Bernoulli Lasso, Poisson
elastic net and the learned Poisson Lasso rate.

The extended parity fixtures compare Gaussian Lasso with precision weights,
Bernoulli elastic net with frequency weights, and Poisson Lasso with frequency
weights. Each uses nonzero offsets and omits two incomplete rows. At four
chains of 3,500 retained draws each, the largest discrepancies across
12 parameter distributions were 1.94 combined MCSE for means and 2.10
for standard deviations, both below the six-MCSE diagnostic threshold.
The table and scripts are in the [validation directory](https://github.com/selimyaman/protectbayes-python/tree/main/validation).
The comparison checks these fixtures, not calibration on arbitrary data.
