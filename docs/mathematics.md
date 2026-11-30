# Statistical specification and derivation

The Gaussian samplers implement the two published partially protected priors
with the parameterizations below. Bernoulli-logistic and Poisson-log are
separate extensions. See the [migration guide](migration.md) for API changes.

## Data and intercept (Gaussian)

Let $W$ be the raw design, with $n$ retained observations and $p$ slopes.
The known offsets are $o_i$ (by default zero), and the relative observation
precisions are $w_i>0$ (by default one). Complete-case fitting is opt-in;
missing values are not imputed. The raw likelihood is

$$
y_i\sim\mathcal N\left(o_i+\alpha_{\mathrm{raw}}+W_i b_{\mathrm{raw}},\,s/w_i\right).
$$

With an intercept, let $c$ be the weighted column means and $a$ the weighted
mean of $y-o$. Without an intercept, $c=0$ and $a=0$. Let $h_j$ be the
unweighted training sample standard deviation, or one when standardization
is disabled. The whitened design and response used below are

$$
X_{ij}=\sqrt{w_i}\,\frac{W_{ij}-c_j}{h_j},
\qquad
(y_c)_i=\sqrt{w_i}\,(y_i-o_i-a).
$$

Priors apply to scaled slopes $b_j$; original-scale slopes are $b_j/h_j$.
Training transformations are retained for prediction. Encode categorical columns
before passing a numeric array or DataFrame.

With an intercept, the prior is $p(\alpha)\propto1$. Integrating it gives
a likelihood proportional to

$$
s^{-(n-1)/2}\exp\left(-\frac{\lVert y_c-Xb\rVert^2}{2s}\right).
$$

Write $m=n-1$ with an intercept and $m=n$ without one. The variance shape
parameter depends on the number of independent rows, not the sum of
precisions. For each retained draw, sample and back-transform the intercept:

$$
\alpha_c\sim\mathcal N\left(a,\,\frac{s}{\sum_i w_i}\right),
\qquad
\alpha_{\mathrm{raw}}=\alpha_c-\sum_j c_j b_j/h_j.
$$

In both models, $s\sim\operatorname{InvGamma}(a_s,b_s)$, with density
proportional to $s^{-a_s-1}\exp(-b_s/s)$. The API's
`variance_prior = (a_s, b_s)` uses **shape and scale**, not a Gamma rate
for $s$. The default $(2,1)$ implies prior mean 1 in squared response units.
Choose a scientifically suitable scale and assess sensitivity. Both
parameters must be positive; improper variance priors are not accepted.

## BPL: residual-scaled hierarchical Lasso

All slopes have $b_j\mid v_j,s\sim\mathcal N(0,sv_j)$. For unprotected
columns $\mathcal U$ and protected columns $\mathcal P$, the prior is

$$
\begin{aligned}
v_j\mid\lambda^2 &\sim\operatorname{Exp}(\lambda^2/2),
\quad j\in\mathcal U,\\
v_j &\sim\operatorname{Exp}(r_P), \quad j\in\mathcal P,\\
\lambda^2 &\sim\operatorname{Gamma}(a_\lambda,b_\lambda)
\quad\text{(shape, rate)}.
\end{aligned}
$$

Default $r_P=1$ is Gamma$(1,1)$ on the protected local **variance** $v_j$.
Marginally, protected coefficients have a Laplace prior with rate
$\sqrt{2r_P}/\sqrt{s}$. They remain shrunk, but independently of the learned
global Lasso rate. Their posterior can still change when other predictors
change, and protection does not always shrink less. The all-protected case
is not flat-prior regression. We do not report $\lambda$ when $\mathcal U$
is empty.

With $A=X^\top X+\operatorname{diag}(1/v_j)$, the Gibbs conditionals are

$$
\begin{aligned}
b\mid\cdots &\sim\mathcal N(A^{-1}X^\top y_c,\,s A^{-1}),\\
1/v_j\mid\cdots &\sim\operatorname{IG}
\left(\sqrt{k_j^2s/b_j^2},\,k_j^2\right),\\
k_j^2 &=
\begin{cases}
\lambda^2,& j\in\mathcal U,\\
2r_P,& j\in\mathcal P,
\end{cases}\\
s\mid\cdots &\sim\operatorname{InvGamma}
\left(a_s+\frac{m+p}{2},\,
b_s+\frac{\lVert y_c-Xb\rVert^2+\sum_j b_j^2/v_j}{2}\right),\\
\lambda^2\mid\cdots &\sim\operatorname{Gamma}
\left(a_\lambda+|\mathcal U|,\,
b_\lambda+\tfrac12\sum_{j\in\mathcal U}v_j\right).
\end{aligned}
$$

Here $\operatorname{IG}$ is the **inverse Gaussian**, not inverse-gamma.
With mean $\mu$ and shape $\kappa$, its density is proportional to

$$
z^{-3/2}\exp\left(-\frac{\kappa(z-\mu)^2}{2\mu^2z}\right).
$$

At $b_j=0$ exactly, draw
$v_j\sim\operatorname{Gamma}(1/2,\ \text{rate}=k_j^2/2)$.
The stable reciprocal-root implementation uses this exact limit without
clipping coefficients. Protected variances do not enter either parameter
of the global-rate update.

These updates follow directly from the normal-exponential hierarchy. They
correct the variance/precision confusion and dimensionally invalid printed
beta conditional. They do not implement the Gamma prior on precision or
the bounded uniform residual-variance prior in the earlier paper; those
would be different models.

## BPEN: fixed normal-Laplace prior

For $j\in\mathcal U$, the prior is proportional to
$\exp(-\ell|b_j|-rb_j^2/2)$. Here $\ell$ (`lasso`) and $r$ (`ridge`)
are nonnegative and at least one is positive. For $j\in\mathcal P$,
$b_j\sim\mathcal N(0,\sigma_P^2)$ independently of $s$, where
$\sigma_P$ is `protected_sd`. In Appendix 2 of the JAS paper, the
Laplace scale $\lambda_1$ maps to $\ell=1/\lambda_1$, the ridge
parameter $\lambda_2$ maps to $r=\lambda_2$, and protected variance
10,000 maps to `protected_sd = 100`.

For $r>0$, the integral of the unnormalized density is

$$
\sqrt{\frac{2\pi}{r}}\,\exp\left(\frac{\ell^2}{2r}\right)
\operatorname{erfc}\left(\frac{\ell}{\sqrt{2r}}\right).
$$

For $r=0$ and $\ell>0$, it is $2/\ell$. The normalizer would matter if
the penalties were sampled. Here they are fixed (or chosen by CV), so it
cancels from the conditionals. There is no Gamma update for BPEN penalties.

For $\ell>0$, introduce $v_j$ for unprotected coefficients via the joint kernel

$$
\mathcal N(b_j\mid0,v_j)\,
\operatorname{Exp}(v_j\mid\ell^2/2)\,\exp(-rb_j^2/2).
$$

Integrating out $v_j$ gives the desired normal-Laplace kernel. Substituting
a normalized $\mathcal N(0,(1/v_j+r)^{-1})$ while leaving the mixing
density unchanged would instead change the joint model. The conditionals are

$$
\begin{aligned}
Q &= X^\top X/s+\operatorname{diag}(d_j),\\
d_j &=
\begin{cases}
1/v_j+r,& j\in\mathcal U,\\
1/\sigma_P^2,& j\in\mathcal P,
\end{cases}\\
b\mid\cdots &\sim\mathcal N(Q^{-1}X^\top y_c/s,\,Q^{-1}),\\
1/v_j\mid\cdots &\sim\operatorname{IG}(\ell/|b_j|,\,\ell^2),
\quad j\in\mathcal U,\\
s\mid\cdots &\sim\operatorname{InvGamma}
\left(a_s+\frac m2,\, b_s+\frac{\lVert y_c-Xb\rVert^2}{2}\right).
\end{aligned}
$$

At $b_j=0$, draw
$v_j\sim\operatorname{Gamma}(1/2,\ \text{rate}=\ell^2/2)$.
For $\ell=0$ and $r>0$, omit the latent variance and use $d_j=r$ for
unprotected slopes. With $r=0$ and $\ell>0$, this is a residual-independent
Lasso, not hierarchical BPL. With all slopes protected, BPEN is Gaussian
regression with proper weak normal slope priors. Proper priors allow
collinearity, but weak identification still requires careful interpretation.

## Discrete likelihood extensions

Here $X$ is the **unwhitened** standardized design, and the linear
predictor is $\eta_i=\alpha_c+X_i b+o_i$. Choose one likelihood:

$$
\begin{aligned}
Y_i &\sim\operatorname{Bernoulli}\left(\frac{1}{1+\exp(-\eta_i)}\right),
\quad\text{or}\\
Y_i &\sim\operatorname{Poisson}\left(\exp(\eta_i)\right).
\end{aligned}
$$

Offsets are on the link scale. A positive integer frequency $w_i$ raises
the row likelihood to power $w_i$, equivalent to replicating the row if
the design transformation is held fixed. Discrete design scaling is not
frequency-weighted. A grouped log-likelihood contribution is not a separate
LOO contribution for each replicate.

There is no residual variance. If present, the intercept at the training
predictor centres has an independent $\mathcal N(0,\sigma_\alpha^2)$ prior,
where $\sigma_\alpha$ is `intercept_sd`; the reported intercept is
back-transformed. BPL uses $b_j\mid v_j\sim\mathcal N(0,v_j)$ and keeps the
same protected and unprotected mixing distributions. BPEN keeps the fixed
normal-Laplace and protected normal priors. Its protected SD defaults to
2.5 on the discrete link scale; choose a plausible scale for the log-odds
or log-counts.

Given local scales, the sampler sweeps the coefficients with univariate
[slice sampling](https://doi.org/10.1214/aos/1056562461) (Neal, 2003).
Each coordinate targets its log likelihood plus its conditional normal
log prior. A fixed training-information scale and the conditional prior
precision set the bracket width independently of the coordinate being
updated. The finite stepping-out budget is randomly split between the two
ends, and the bracket shrinks around the slice. Latent scales and the
global rate use the corresponding Gibbs conditionals above with $s=1$
where it appears. These models are extensions, not validated by the
original papers. Very informative likelihoods, large designs or broad
priors may mix slowly; inspect the chain diagnostics.

## Computation

For Gaussian models with $p\le n$, factorize the precision $Q=U^\top U$.
Triangular solves give the mean and a covariance draw $U^{-1}z$,
where $z\sim\mathcal N(0,I)$. No explicit matrix inverse or eigensolve is
used. For $p>n$, set $D=\operatorname{diag}(1/d_j)$ and independently draw
$u\sim\mathcal N(0,D)$ and $\delta\sim\mathcal N(0,sI)$. Solve and update:

$$
(X D X^\top+sI)q=y_c-Xu-\delta,
\qquad b=u+D X^\top q.
$$

This draw has mean $Q^{-1}X^\top y_c/s$ and covariance $Q^{-1}$.
The BPL call uses $d_j=1/(sv_j)$. The smaller solve costs roughly
$O(n^2p+n^3)$ rather than $O(p^3)$; dense matrices and posterior storage
still limit very large problems. There is no sparse-matrix support.

The fit records settings, chain seeds, and runtime versions. A fixed seed is
reproducible in a fixed environment; exact bitwise agreement across BLAS,
platforms, NumPy versions or R and Python is not promised. Independent chains
use separate recorded seeds. Default thinning is one; thinning reduces
storage, not convergence problems.

## Interpretation and checks

Continuous priors almost surely produce nonzero draws. Interval exclusion of
zero is descriptive, not a posterior inclusion probability. Protection
does not guarantee significance, calibration, causality or better prediction.
Choose protected variables before examining outcomes, document the rationale,
and check sensitivity to protection and prior scales. Inspect split
rank-normalized R-hat, bulk and tail ESS, MCSE, traces and posterior
predictive behaviour. No single diagnostic proves convergence.

`posterior_epred()` gives draws of the conditional mean. `posterior_predict()`
adds Gaussian noise using the draw's residual scale and observation precision,
or samples from the chosen discrete likelihood. `log_lik()` gives
observation-level log likelihoods. CV uses MSE for Gaussian fits and negative
log posterior predictive density for discrete fits, averaging each held-out
density across draws before weighting its score. Both fit preprocessing
within each training fold. The selected score is optimistic after tuning;
use untouched data or nested CV for final evaluation.
