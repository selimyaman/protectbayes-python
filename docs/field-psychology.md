# Can four personality items predict the fifth?

A questionnaire asks respondents how accurately “Make friends easily” describes them. Predicting their answer from an extraversion score that already includes that item would be circular. We removed the item first, built a four-item score, and asked how well it predicted the omitted response in people held out of training.

The SAPA/IPIP demonstration data contain 2,800 self-reports on six-point scales. We reverse-scored the two items about talking little and finding it difficult to approach others, then averaged them with the items about captivating people and taking charge. Four other domain averages and age complete the model. Reversing a six-point item means subtracting its response from seven. We required all items used in a score to be present. That left 2,436 respondents: 1,827 for training and 609 for testing.

## How much should the scoring key buy us?

The four-item score was the prespecified predictor in a hierarchical Bayesian Lasso. Its local variance had an exponential prior with rate one. The comparison fit estimated a common shrinkage rate for all six slopes. Neither fit used test responses to construct a scale or choose a prior.

Here is the scoring step for the focal predictor. Keeping the four column names explicit makes accidental inclusion of E4 easy to catch. Run the snippet from the Python repository root.

```python
from examples.fieldnotes.data import read_source

items = read_source("psychology", "fieldnotes-output/data")
four = items[["E1", "E2", "E3", "E5"]].copy()
four[["E1", "E2"]] = 7 - four[["E1", "E2"]]
sociability = four.mean(axis=1, skipna=False)
print(sociability.describe())
```

[![Average predicted and observed self-ratings in five groups of held-out respondents.](figures/field-psychology.svg)](figures/field-psychology.svg)

A training-mean prediction missed by **1.519 response points** RMSE. Both Lasso fits scored **1.081**. A one-point increase in the four-item average corresponded to a 0.656-point increase in the predicted item, holding the other predictors fixed. The protected slope's 95% posterior interval was 0.599 to 0.710. The common-prior estimate was 0.654.

The lowest fifth of predicted scores averaged 2.97, while its actual responses averaged 2.67. At the high end the two averages were 5.60 and 5.55. Nine individual predictions fell outside the allowed one-to-six range. Keeping the Gaussian model makes the units easy to interpret, but an ordinal model would be a better candidate if the deliverable were probabilities for each response category.

This is an item-recovery exercise in self-report data from the same sitting. Shared wording and response style can contribute to the fit. Predicting who will actually make friends in a new setting would require a separate behavioural outcome.

## Reproduce the analysis

From a checkout of the [Python repository](https://github.com/selimyaman/protectbayes-python), the first command installs the article environment. The next two recreate the held-out predictions, coefficient summaries and figure.

```sh
python -m pip install -r examples/fieldnotes/requirements.txt
python examples/fieldnotes/run.py psychology
python examples/fieldnotes/plot.py psychology
```

**Check the limits of the response scale.** After running the commands above:

```python
import pandas as pd

p = pd.read_csv("fieldnotes-output/psychology-predictions.csv")
outside = (p.protected < 1) | (p.protected > 6)
print("Predictions outside the response scale:", outside.sum(), "of", len(p))
```

The Python fits used four chains, 500 warmup iterations and 1,000 retained iterations per chain. Across the fitted slopes, maximum rank-normalized R-hat was 1.001 and minimum bulk effective sample size was 3,530. The independent R implementation on the same rows gave RMSE scores of 1.08085 (common) and 1.08081 (protected). From an [R checkout](https://github.com/selimyaman/protectBayes), run `Rscript examples/fieldnotes/run.R psychology` after installing the development package and `digest`. [Setup and model specifications](https://selimyaman.github.io/protectbayes-python/docs/field-notes.html#reproduce-the-figures).

[Dataset and variable definitions](https://vincentarelbundock.github.io/Rdatasets/doc/psych/bfi.html) · [R analysis code](https://github.com/selimyaman/protectBayes/blob/main/examples/fieldnotes/run.R) · [Python analysis code](https://github.com/selimyaman/protectbayes-python/blob/main/examples/fieldnotes/run.py). The methodological papers are [Yaman, Atalan & Gill on the Bayesian partially protected Lasso](https://doi.org/10.1016/j.electstud.2023.102730) and [Atalan, Yaman & Gill on partially protected elastic-net regularization](https://doi.org/10.1080/02664763.2025.2559025).

[All seven field notes](field-notes.md)
