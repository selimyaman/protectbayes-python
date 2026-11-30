# protectBayes field notes

Seven worked analyses in R and Python. Each begins with a predictor an analyst could name before seeing the test outcomes. Start with the election returns for an example of a simple benchmark winning, or the DAX series for a time-ordered forecast. The Python scripts recreate every figure.

## Political science

[Can a state forecast beat the last presidential election?](https://selimyaman.github.io/protectbayes-python/docs/field-elections.html). Use two lagged state returns to forecast three subsequent elections. Carrying the last result forward is a hard benchmark.

## Economics

[When cross-validation chooses no growth predictors](https://selimyaman.github.io/protectBayes/docs/field-growth.html). Fit 61 candidate growth predictors on 67 training records and see why a tuned Lasso can legitimately select none.

## Epidemiology

[Two prespecified slopes in a low-birth-weight model](https://selimyaman.github.io/protectbayes-python/docs/field-birth.html). Compare risk probabilities for 189 births, with smoking and hypertension specified in advance.

## Psychology

[Can four personality items predict the fifth?](https://selimyaman.github.io/protectbayes-python/docs/field-psychology.html). Withhold a friendship item before building an extraversion score, then predict responses in 609 new respondents.

## Sociology

[Does a vocabulary model travel to the next survey wave?](https://selimyaman.github.io/protectBayes/docs/field-survey.html). Train through 2010 and use later GSS waves to distinguish individual prediction error from drift in wave means.

## Finance

[Tomorrow’s DAX return has a stubborn benchmark](https://selimyaman.github.io/protectbayes-python/docs/field-finance.html). Compare next-session DAX forecasts against zero over four consecutive hundred-session windows.

## Statistics

[What changes when education comes off the common Lasso penalty?](https://selimyaman.github.io/protectBayes/docs/field-statistics.html). Separate classical penalty tuning from outer evaluation in 47 Swiss provinces, and trace the education slope across fits.

## Reproduce the figures

The figures and tables come from Python 3.12 with protectbayes 0.1.0.dev2. Each article includes the command for its case. Start with a clean environment:

```sh
git clone https://github.com/selimyaman/protectbayes-python.git
cd protectbayes-python
python -m venv .venv
. .venv/bin/activate
python -m pip install -r examples/fieldnotes/requirements.txt
```

On Windows PowerShell activate the environment with `.venv\Scripts\Activate.ps1`. Each analysis downloads its public data at a pinned revision, verifies its SHA-256 checksum, and writes results into `fieldnotes-output/`. The plotting command reads those results. Individual records from the surveys are not included in the repositories.

For an independent fit in R, clone the R repository and run the script from its root. These examples were checked against the public development implementation at the revision in the install command.

```sh
git clone https://github.com/selimyaman/protectBayes.git
cd protectBayes
Rscript -e 'install.packages(c("remotes", "digest"), repos="https://cloud.r-project.org")'
Rscript -e 'remotes::install_url("https://github.com/selimyaman/protectBayes/archive/3ecd2a313e3c0e908142d56a31ad1a1398d98169.tar.gz", upgrade="never")'
Rscript examples/fieldnotes/run.R elections
```

Both implementations use the same outcomes, design columns and test records. The R script reproduces the common and protected Bayesian fits. The Python scripts also generate the figures and fit the conventional Lasso benchmarks where used.

## What protection changes

In the hierarchical Lasso, a named slope keeps a separate local-variance prior (exponential, rate 1) while the other slopes share a learned shrinkage rate. In the elastic net examples, protected standardized slopes receive a normal prior with mean 0 and SD 2.5. The remaining slopes use fixed L1 rate 1 and L2 precision 1. A protected slope can still be close to zero.

All continuous outcomes are centred and scaled using each outer training sample, then returned to their original units for prediction and scoring. Both packages standardize predictors within each fit. The binary model uses the 0/1 response directly. Random splits use seed 421. The R scripts read the same held-out row assignments for the randomized designs. Scores can differ slightly across implementations because the Markov chains are independent.
