# Can a state forecast beat the last presidential election?

Wyoming has no 2016 return in the copy of the election data used here. That missing row matters more to the design than it might seem. A forecast is scored only where there is a recorded result, and a four-year lag must refer to the election four years earlier. Taking the previous row in a state's file can silently turn a missing election into an eight-year lag.

The target is the Democratic share of the presidential vote in each state and DC. The unit of error is a percentage point. Each recorded jurisdiction gets one vote in the score, whatever its population. An Electoral College forecast would need a different target.

## What was knowable before election day?

For each state-year we joined the Democratic shares four and eight years earlier and added an indicator for states of the former Confederacy. We fitted the model to 458 state elections from 1972 through 2004. The coefficients then stayed frozen. For each later election we supplied the returns available by that date, so a 2016 prediction can use 2012 even though 2012 was outside the training period.

The political argument for protecting the four-year lag is persistence. If a state leaned Democratic last time, a national model has good reason to carry some of that lean forward. The common Bayesian Lasso lets all three slopes share a learned shrinkage rate. The protected fit gives the four-year slope its own local-variance prior. A simpler benchmark dispenses with estimation and carries the last result forward exactly.

Inspect what the model would have known for Ohio in 2012. Joining by year makes the 2004 and 2008 returns available without bringing the 2012 outcome into either predictor. Run the snippet from the Python repository root.

```python
from examples.fieldnotes.data import elections, read_source

state_year, x, outcome, keep = elections(read_source("elections", "fieldnotes-output/data"))
print(state_year.loc[(state_year.state == "Ohio") & (state_year.year == 2012),
                     ["state", "year", "lag8", "lag4", outcome]])
```

[![Held-out errors at the 2008, 2012 and 2016 elections for the last-election benchmark and two Lasso fits.](figures/field-elections.svg)](figures/field-elections.svg)

Across 152 held-out state returns, the last election scored **4.98** points RMSE. The common and protected fits scored **6.04** and **6.03**. The benchmark won in each of the three elections. In 2008 the protected model predicted a mean Democratic share of 45.9% across jurisdictions, against an observed 51.3%. A region flag and historical state returns leave much of a national swing unexplained.

The fitted four-year slope moved from 0.629 to 0.633 when protected. Its 95% posterior interval in the protected fit was 0.552 to 0.712. The party's past performance clearly carries information. The experiment also tells us how expensive it can be to estimate a relationship that a simple forecast already uses well. The 152 errors share three national shocks, so treating them as 152 independent election experiments would overstate the evidence.

## Reproduce the analysis

From a checkout of the [Python repository](https://github.com/selimyaman/protectbayes-python), the first command installs the article environment. The next two recreate the held-out predictions, coefficient summaries and figure.

```sh
python -m pip install -r examples/fieldnotes/requirements.txt
python examples/fieldnotes/run.py elections
python examples/fieldnotes/plot.py elections
```

**Inspect the missed national swing.** After running the commands above:

```python
import pandas as pd

p = pd.read_csv("fieldnotes-output/elections-predictions.csv")
print(p.groupby("group")[["observed", "baseline", "protected"]].mean().round(2))
```

The Python fits used four chains, 500 warmup iterations and 1,000 retained iterations per chain. Across the fitted slopes, maximum rank-normalized R-hat was 1.001 and minimum bulk effective sample size was 3,580. The independent R implementation on the same rows gave RMSE scores of 6.05364 (common) and 6.02887 (protected). From an [R checkout](https://github.com/selimyaman/protectBayes), run `Rscript examples/fieldnotes/run.R elections` after installing the development package and `digest`. [Setup and model specifications](https://selimyaman.github.io/protectbayes-python/docs/field-notes.html#reproduce-the-figures).

[Dataset and variable definitions](https://vincentarelbundock.github.io/Rdatasets/doc/pscl/presidentialElections.html) · [R analysis code](https://github.com/selimyaman/protectBayes/blob/main/examples/fieldnotes/run.R) · [Python analysis code](https://github.com/selimyaman/protectbayes-python/blob/main/examples/fieldnotes/run.py). The methodological papers are [Yaman, Atalan & Gill on the Bayesian partially protected Lasso](https://doi.org/10.1016/j.electstud.2023.102730) and [Atalan, Yaman & Gill on partially protected elastic-net regularization](https://doi.org/10.1080/02664763.2025.2559025).

[All seven field notes](field-notes.md)
