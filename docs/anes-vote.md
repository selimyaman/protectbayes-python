# What is the predictive price of protecting party identification?

Party identification and ideology are natural predictors of a US voter's intentions. Does letting these two slopes follow their own prior change what we predict about someone outside the training sample? This example takes the predictive-price question from [Yaman, Atalan and Gill (2024)](https://doi.org/10.1016/j.electstud.2023.102730) and applies the package's logistic elastic net extension to a different election.

## The comparison

The public 1996 American National Election Studies subset contains 944 respondents. The outcome is **expected vote** for Dole (1) or Clinton (0). Party identification ranges from 0 (strong Democrat) to 6 (strong Republican). Ideology runs from 1 (extremely liberal) to 7 (extremely conservative). We entered these as ordered scores with a single slope each. The other four predictors are age, education category, income category and weekly TV news frequency. The model uses the recorded ordinal codes for education and income.

We reserved every fifth row, starting with row five, in the distributed file. Both fits use the same 756 training rows and the same 188 test rows. In the first fit all six standardized slopes share fixed L1 and L2 penalties of one. In the second, the two named slopes receive independent normal priors with mean zero and SD 2.5. The other priors and training data are identical. Each fit uses four chains, 500 warmup iterations and 1,000 retained draws per chain.

![Posterior means and 95% equal-tailed intervals from the Python fits](figures/anes-vote.png)

The horizontal axis measures the change in log odds per **one original scale point**, holding the other predictors fixed. The largest visible shift is in party identification. The intervals overlap substantially.

| Implementation and prior | Party identification | Ideology | Held-out Brier score |
|---|---:|---:|---:|
| R, common | 1.016 [0.874, 1.173] | 0.489 [0.270, 0.717] | 0.05804 |
| R, two protected | 1.051 [0.905, 1.212] | 0.508 [0.286, 0.735] | 0.05761 |
| Python, common | 1.017 [0.871, 1.174] | 0.489 [0.266, 0.719] | 0.05802 |
| Python, two protected | 1.055 [0.897, 1.221] | 0.506 [0.274, 0.746] | 0.05756 |

Entries are posterior means with 95% equal-tailed intervals. The Brier score averages squared differences between predicted probabilities and the recorded 0/1 responses. Lower is better. Predicting the training-set Dole share (0.427) for everyone gives a held-out Brier score of 0.23672. Giving the two slopes their own priors moved the scores by less than 0.0005 on this split. The scores describe one unweighted survey subset and one fixed holdout. They cannot establish a population effect or a general advantage in prediction. All four fits had maximum coefficient R-hat below 1.01 and minimum bulk and tail ESS above 1,700. Independent R and Python chains account for small numerical differences.

## Does the result depend on the split?

We repeated the Python comparison five times, rotating which fifth of the file we held out. Each of the 944 respondents received one prediction from each model fitted without that respondent. The penalties and prior scale stayed fixed across folds.

| Held-out Brier score, pooled over 944 respondents | Score |
|---|---:|
| Training-fold vote share | 0.243268 |
| Common prior | 0.078625 |
| Two protected slopes | 0.078599 |

The protected fit scored better in three folds and worse in two. Most of the predictive gain came from including the six predictors. Across all five folds, changing the prior for party identification and ideology made little difference to prediction. These are unweighted results for the released survey subset. [Reproduce the five-fold comparison in Python](https://github.com/selimyaman/protectbayes-python/blob/main/examples/anes_folds.py).

In scikit-learn, `LogisticRegression` can fit an elastic net through its regularization settings. Here the extra decision is which named slopes get their own normal prior. Draws from the fitted model give the coefficient intervals in the figure. [LogisticRegression reference](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).

## Reproduce the analysis in Python

The repository includes the data and script. From a terminal:

```sh
git clone https://github.com/selimyaman/protectbayes-python.git
cd protectbayes-python
python -m pip install "protectbayes==0.1.0.dev2"
python examples/anes_vote.py
```

[Analysis script](https://github.com/selimyaman/protectbayes-python/blob/main/examples/anes_vote.py) · [Other language](https://selimyaman.github.io/protectBayes/docs/anes-vote.html) · [Figure script](https://github.com/selimyaman/protectbayes-python/blob/main/examples/plot_anes_vote.py)

## Data and method

The tab-separated file is the public-domain [ANES 1996 subset distributed with statsmodels 0.14.5](https://github.com/statsmodels/statsmodels/tree/v0.14.5/statsmodels/datasets/anes96). See the [variable definitions](https://www.statsmodels.org/stable/datasets/generated/anes96.html). The unchanged input has SHA-256 `c124d8556d6f8c4329b1fea61e3dc6891c5e663f15b7fe5791235963420ba896`.

The elastic net prior is described in [Atalan, Yaman and Gill (2026)](https://doi.org/10.1080/02664763.2025.2559025). This worked example uses the package's Bernoulli likelihood extension and its own data specification.
