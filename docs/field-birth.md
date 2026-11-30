# Two prespecified slopes in a low-birth-weight model

Fifty-nine of the 189 births in the 1986 Baystate Medical Center sample weighed less than 2.5 kg. A model that assigns every birth the training event rate is a sensible place to start. The more interesting question is whether recording maternal smoking and a history of hypertension changes the probabilities enough to matter when those two predictors get separate priors.

We used six recorded predictors: maternal age, weight at the last menstrual period, smoking during pregnancy, previous premature labours, hypertension history and uterine irritability. Birth weight in grams never enters the predictor matrix: it defines the outcome. Some variables describe the pregnancy itself, so the analysis does not establish what could be predicted at a first prenatal visit.

## Score each birth once

A stratified five-fold split kept approximately the same event fraction in each test fold. All six slopes shared an elastic-net prior in the first logistic model. In the second, smoking and hypertension received independent normal priors with SD 2.5 on the standardized log-odds scale. Each held-out birth received one posterior mean probability.

The dangerous shortcut in this file is selecting every numeric column as a predictor. The following check prints the actual input names and verifies that neither version of the outcome enters the design. Run the snippet from the Python repository root.

```python
from examples.fieldnotes.data import birth, read_source

records, features, outcome, protected = birth(read_source("birth", "fieldnotes-output/data"))
assert {outcome, "bwt"}.isdisjoint(features)
print(features, protected, records[outcome].value_counts().to_dict())
```

[![Observed event fractions versus mean held-out probabilities in four groups of predicted risk.](figures/field-birth.svg)](figures/field-birth.svg)

The protected model assigned an average risk of **14.4%** to its lowest quarter and **55.8%** to its highest. The recorded event fractions were **14.6%** and **53.2%**. Each point represents only about 47 births. The diagonal shows agreement between average forecast and observed fraction within a group; individual probabilities inside the group can still be poorly estimated.

| Out-of-fold forecast | Brier score | Log loss |
|---|---:|---:|
| Training event rate | 0.21475 | 0.62089 |
| Common logistic elastic net | 0.19959 | 0.59153 |
| Protected smoking and hypertension | 0.19950 | 0.59093 |

Both scores reward accurate probabilities and are better when smaller. Changing priors moved an individual prediction by 0.009 on average in absolute terms. The independent R fit even reversed the two models' very small Brier ordering. A precision difference in the fourth decimal place cannot carry a clinical argument. This single-centre teaching sample can demonstrate prior specification and out-of-fold calibration; using these probabilities for care would require validation in the intended population and time period.

## Reproduce the analysis

From a checkout of the [Python repository](https://github.com/selimyaman/protectbayes-python), the first command installs the article environment. The next two recreate the held-out predictions, coefficient summaries and figure.

```sh
python -m pip install -r examples/fieldnotes/requirements.txt
python examples/fieldnotes/run.py birth
python examples/fieldnotes/plot.py birth
```

**Inspect held-out event rates.** After running the commands above:

```python
import pandas as pd

p = pd.read_csv("fieldnotes-output/birth-predictions.csv")
groups = pd.qcut(p.protected, 4)
print(p.groupby(groups, observed=True)[["observed", "protected"]].mean().round(3))
```

The Python fits used four chains, 500 warmup iterations and 1,000 retained iterations per chain. Across the fitted slopes, maximum rank-normalized R-hat was 1.002 and minimum bulk effective sample size was 2,120. The independent R implementation on the same rows gave Brier scores of 0.19949 (common) and 0.19965 (protected). From an [R checkout](https://github.com/selimyaman/protectBayes), run `Rscript examples/fieldnotes/run.R birth` after installing the development package and `digest`. [Setup and model specifications](https://selimyaman.github.io/protectbayes-python/docs/field-notes.html#reproduce-the-figures).

[Dataset and variable definitions](https://vincentarelbundock.github.io/Rdatasets/doc/MASS/birthwt.html) · [R analysis code](https://github.com/selimyaman/protectBayes/blob/main/examples/fieldnotes/run.R) · [Python analysis code](https://github.com/selimyaman/protectbayes-python/blob/main/examples/fieldnotes/run.py). The methodological papers are [Yaman, Atalan & Gill on the Bayesian partially protected Lasso](https://doi.org/10.1016/j.electstud.2023.102730) and [Atalan, Yaman & Gill on partially protected elastic-net regularization](https://doi.org/10.1080/02664763.2025.2559025).

The Bernoulli likelihood here uses the package’s logistic extension. The original Gaussian analyses in the articles address a different outcome model.

[All seven field notes](field-notes.md)
