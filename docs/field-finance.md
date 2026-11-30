# Tomorrow’s DAX return has a stubborn benchmark

Write down zero before the next trading session. That forecast takes no parameters, no tuning and no knowledge of the current price level. Any model of daily returns should have to beat it on observations that come later in time.

The *EuStockMarkets* series contains 1,860 closes for the DAX, SMI, CAC and FTSE between 1991 and 1998. We converted levels to daily log returns multiplied by 100. At a forecast origin after all four previous closes, the inputs are those four lagged returns, the preceding five-session mean DAX return and the preceding twenty-session mean absolute DAX return. Both rolling windows end before the target session. The outcome is the next DAX return in log-return percentage points.

The first 1,439 usable sessions trained the model. We froze the coefficients and forecast the final 400 using the previous sessions' observed closes as they became available. Protecting the DAX's own lag lets us ask whether yesterday's domestic return deserves a separate prior alongside the other markets.

The shift must come before the rolling average. At row t, yesterday’s close and the close before it can be used to forecast the return ending at t. Run the snippet from the Python repository root.

```python
import numpy as np
from examples.fieldnotes.data import read_source

prices = read_source("finance", "fieldnotes-output/data")
daily = 100 * np.log(prices["DAX"]).diff()
history = daily.shift(1)
features = history.to_frame("lag_DAX").assign(
    past5=history.rolling(5).mean(), past20_abs=history.abs().rolling(20).mean()
)
print(features.join(daily.rename("target")).dropna().head())
```

[![Errors for the zero forecast and the protected elastic net across four consecutive 100-session windows.](figures/field-finance.svg)](figures/field-finance.svg)

| Forecast | RMSE, final 400 sessions |
|---|---:|
| Zero daily return | 1.4063 |
| Common elastic-net prior | 1.3983 |
| Protected DAX lag | 1.3984 |

The difference between the two fitted models is smaller than one ten-thousandth of a log-return percentage point before rounding. In the second hundred-session block even the zero forecast edged ahead. Averaging all 400 sessions smooths over a conspicuously more volatile block.

The protected coefficient on yesterday's DAX return was −0.017, with a 95% posterior interval from −0.104 to 0.068. A one-point rise yesterday is compatible with either sign today. A mild aggregate error advantage over zero can coexist with little information about this particular lag. The evaluation covers prediction error in one historical window. It includes no trading rule, execution prices, costs or portfolio returns.

## Reproduce the analysis

From a checkout of the [Python repository](https://github.com/selimyaman/protectbayes-python), the first command installs the article environment. The next two recreate the held-out predictions, coefficient summaries and figure.

```sh
python -m pip install -r examples/fieldnotes/requirements.txt
python examples/fieldnotes/run.py finance
python examples/fieldnotes/plot.py finance
```

**Find the hardest hundred sessions.** After running the commands above:

```python
import pandas as pd

p = pd.read_csv("fieldnotes-output/finance-predictions.csv")
block = p.index // 100 + 1
sq_error = p[["baseline", "protected"]].sub(p.observed, axis="index").pow(2)
print(sq_error.groupby(block).mean().pow(0.5).round(3))
```

The Python fits used four chains, 500 warmup iterations and 1,000 retained iterations per chain. Across the fitted slopes, maximum rank-normalized R-hat was 1.002 and minimum bulk effective sample size was 3,492. The independent R implementation on the same rows gave RMSE scores of 1.39853 (common) and 1.39834 (protected). From an [R checkout](https://github.com/selimyaman/protectBayes), run `Rscript examples/fieldnotes/run.R finance` after installing the development package and `digest`. [Setup and model specifications](https://selimyaman.github.io/protectbayes-python/docs/field-notes.html#reproduce-the-figures).

[Dataset and variable definitions](https://vincentarelbundock.github.io/Rdatasets/doc/datasets/EuStockMarkets.html) · [R analysis code](https://github.com/selimyaman/protectBayes/blob/main/examples/fieldnotes/run.R) · [Python analysis code](https://github.com/selimyaman/protectbayes-python/blob/main/examples/fieldnotes/run.py). The methodological papers are [Yaman, Atalan & Gill on the Bayesian partially protected Lasso](https://doi.org/10.1016/j.electstud.2023.102730) and [Atalan, Yaman & Gill on partially protected elastic-net regularization](https://doi.org/10.1080/02664763.2025.2559025).

[All seven field notes](field-notes.md)
