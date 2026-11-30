# Visualizations

<div class="gallery-intro">
<p class="eyebrow">PROTECTBAYES · PYTHON FIGURE GALLERY</p>
<p>See what the model learned, what it predicts, and where the chains need a closer look.</p>
</div>

These figures are generated with <code>ProtectedFit.plot()</code> from simulated
a single simulated nonlinear dose-response dataset. The coefficient and
diagnostic displays use protected Lasso; the prediction and trace displays
use protected elastic net. They illustrate the API, not evidence that
protection improves prediction. Install the optional plotting extra:

```sh
python -m pip install "protectbayes[plot] @ git+https://github.com/selimyaman/protectbayes-python.git"
```

<div class="gallery-nav" aria-label="Figure sections">
<a href="#coefficients">01 Coefficients</a>
<a href="#prediction">02 Predictions</a>
<a href="#trace">03 Chain traces</a>
<a href="#diagnostics">04 Diagnostics</a>
</div>

## Coefficients

<figure class="gallery-figure">
<a href="figures/coefficients.svg"><img src="figures/coefficients.svg" alt="Posterior means and credible intervals shown on a horizontal scale with a zero reference; protected and exploratory terms have distinct styling"></a>
<figcaption><strong>Compare posterior intervals.</strong> Protection identifies a prior choice. It does not imply significance, causality, or exact selection. Slopes use the original predictor units.</figcaption>
</figure>

```python
fig = fit.plot(type="intervals", level=0.95)
fig.savefig("coefficients.svg", bbox_inches="tight")
```

## Prediction

<figure class="gallery-figure">
<a href="figures/prediction.svg"><img src="figures/prediction.svg" loading="lazy" alt="Fitted response curve with inner credible and outer predictive uncertainty bands"></a>
<figcaption><strong>Separate two uncertainties.</strong> The inner band describes the conditional mean; the outer band describes a new observation. Each band is pointwise, not simultaneous.</figcaption>
</figure>

```python
fig = fit.plot(type="prediction", newdata=grid, index=grid["Dose"], level=0.9)
```

## Trace

<figure class="gallery-figure">
<a href="figures/trace.svg"><img src="figures/trace.svg" loading="lazy" alt="Retained MCMC draws for one parameter, using a different colour for each chain"></a>
<figcaption><strong>Inspect the trajectory.</strong> Look for sustained separation or drift across chains; a trace is a visual check, not a convergence guarantee.</figcaption>
</figure>

```python
fig = fit.plot(type="trace", parameter="Dose")
```

## Diagnostics

<figure class="gallery-figure">
<a href="figures/diagnostics.svg"><img src="figures/diagnostics.svg" loading="lazy" alt="Parameter-wise convergence and effective sample size diagnostics with reference guides"></a>
<figcaption><strong>Find parameters to examine first.</strong> Use R-hat and effective sample size together with trace plots, posterior predictive checks and sensitivity analysis.</figcaption>
</figure>

```python
fig = fit.plot(type="diagnostics")
```

## Reproduce these figures

From a checkout of the [Python repository](https://github.com/selimyaman/protectbayes-python):

```sh
python -m pip install -e '.[plot]'
python tools/build_gallery.py
```

The [gallery script](https://github.com/selimyaman/protectbayes-python/blob/main/tools/build_gallery.py)
simulates the data, fits the models, and saves the figures. See also the
[Python API](api.md) and the [R edition](https://selimyaman.github.io/protectBayes/).
