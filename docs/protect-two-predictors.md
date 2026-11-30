# How do I give two predictors their own prior?

Suppose baseline response and age are specified in your analysis plan, and two additional predictors are exploratory. With a partially protected elastic net you can fix a normal prior for the first two while sharing elastic net penalties across the others. Choose the protected set before inspecting the outcome.

## Install

```sh
python -m pip install "protectbayes==0.1.0.dev2"
```

## Fit and check

```python
import numpy as np
import pandas as pd
from protectbayes import protect_elastic_net

rng = np.random.default_rng(17)
x = pd.DataFrame(rng.normal(size=(80, 4)), columns=["baseline", "age_z", "x1", "x2"])
y = 2 + x["baseline"] + 0.4 * x["age_z"] + rng.normal(size=len(x))
fit = protect_elastic_net(
    x, y, protected=["baseline", "age_z"], lasso=1, ridge=1,
    protected_sd=2, chains=4, warmup=300, draws=500, seed=27,
)
slopes = fit.summary().set_index("term").loc[x.columns]
print(slopes[["mean", "lower", "upper", "protected"]].round(2))
assert set(slopes.index[slopes.protected]) == {"baseline", "age_z"}
print(fit.diagnostics())
```

The four slope rows should mark only `baseline` and `age_z` as protected. Their normal prior has mean zero and SD 2 on the standardized predictor scale. Increase or decrease that SD to check prior sensitivity. The reported coefficients are back on the input scale. The interval columns are posterior quantiles. A zero inside an interval does not imply that the sampler selected a coefficient of zero.

[Run this example in R](https://selimyaman.github.io/protectBayes/docs/protect-two-predictors.html) · [Election survey example](anes-vote.md)
