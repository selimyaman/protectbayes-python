# Release status

## 0.2.0

[protectbayes 0.2.0](https://pypi.org/project/protectbayes/0.2.0/) became
the first stable PyPI release on 30 December 2026. It supports Gaussian,
Bernoulli-logistic and Poisson-log regression, offsets, observation weights,
opt-in complete-case fitting and optional Matplotlib plots.
The sampling algorithms and the saved-fit format are unchanged from `0.1.0.dev2`.

The [publication run](https://github.com/selimyaman/protectbayes-python/actions/runs/52717333717)
uploaded both the wheel and the source archive. Both files downloaded from
PyPI matched the local builds byte for byte. The installed wheel passed
all 47 tests on Python 3.12, both task guides and the ANES example.
It also loaded saved fits from `0.1.0.dev2` for both priors and all three
likelihoods. In the same environment with fixed seeds, the coefficient
draws and predictions matched fresh fits for these six cases.

## Earlier versions

The previous development release was [0.1.0.dev2](https://pypi.org/project/protectbayes/0.1.0.dev2/). It includes the revised package description and links to the worked examples. The [publication run](https://github.com/selimyaman/protectbayes-python/actions/runs/46424768995) built the wheel and source archive after the test suite passed. The two task guides and the ANES comparison were also run against the wheel downloaded from PyPI.

Python distributions are available from [PyPI](https://pypi.org/project/protectbayes/#history). The first public PyPI version was `0.1.0.dev1`, released on 30 November 2026 as a wheel and a source archive. The [publication record](https://github.com/selimyaman/protectbayes-python/actions/runs/46409131378) includes the test, build and metadata checks.

The [0.1.0 GitHub release](https://github.com/selimyaman/protectbayes-python/releases/tag/v0.1.0) records the earlier Gaussian implementation. Its 29 tests passed with ArviZ 1.3.0 and 0.22.0. The [validation guide](validation.md) documents the numerical comparisons and subsequent extensions.

[Current installation instructions](../README.md) · [Cross-platform checks](https://github.com/selimyaman/protectbayes-python/actions/workflows/tests.yaml)
