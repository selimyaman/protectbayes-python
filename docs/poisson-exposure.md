# How do I predict counts with unequal exposure?

Three events over two days and three over eight days imply different rates. Here each row records an event count over a known number of days. All durations must be positive. The eight rows below are illustrative.

## Install

```sh
python -m pip install "protectbayes==0.1.0.dev2"
```

## Fit and check

```python
import numpy as np
import pandas as pd
from protectbayes import protect_elastic_net

x = pd.DataFrame({"weekend": [0, 1, 0, 1, 0, 1, 0, 1]})
days = np.array([2, 2, 4, 4, 8, 8, 3, 3])
events = np.array([3, 5, 6, 9, 13, 18, 4, 7])
fit = protect_elastic_net(
    x, events, family="poisson", offset=np.log(days),
    chains=4, warmup=300, draws=500, seed=27,
)
future = pd.DataFrame({"weekend": [0, 0]})
mu = fit.posterior_epred(future, offset=np.log([3, 6]))
np.testing.assert_allclose(mu[:, 1], 2 * mu[:, 0])
print(mu.mean(axis=0).round(2))
print(fit.diagnostics())
```

This run gave expected counts of 4.69 and 9.39 (rounded). The two columns are expected counts for otherwise identical three-day and six-day periods. The second is twice the first in every posterior draw because log exposure enters with coefficient one. To simulate observed counts, use `posterior_predict` with the same new data and exposures. Individual simulated counts will fluctuate around these means.

[Run this example in R](https://selimyaman.github.io/protectBayes/docs/poisson-exposure.html) · [Election survey example](anes-vote.md)
