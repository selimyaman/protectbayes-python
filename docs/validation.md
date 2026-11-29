# Validation

Local validation uses Python 3.13.5. The current suite has 29 passing tests,
including direct posterior integration, Gaussian conditional moments, the
zero-coefficient local-variance limit, high-dimensional sampling, protection
mapping, input errors, RNG isolation, prediction units, serialization,
ArviZ diagnostics and cross-validation. Final environment and results will
be recorded before the release is submitted.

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

Gaussian models only. No empirical article data are bundled or reproduced,
and no universal predictive superiority or causal guarantee is claimed.
