"""Matplotlib charts for fitted partially protected regressions."""

import numpy as np

_INK = "#182b44"
_MUTED = "#4c6277"
_PAPER = "#fbfcfe"
_GRID = "#dde6ee"
_TEAL = "#006a63"
_TERRA = "#a24a32"
_BLUE = "#294d8b"
_CHAINS = (_TEAL, _TERRA, _BLUE, "#865279", "#82611f", "#374151")
_KIND = ("intervals", "prediction", "trace", "diagnostics")


def _choice(terms, names):
    if terms is None:
        return list(range(len(names)))
    chosen = [terms] if isinstance(terms, str) else list(terms)
    if not chosen or len(set(chosen)) != len(chosen) or set(chosen) - set(names):
        raise ValueError("terms must be unique names from the fitted coefficients")
    return [names.index(term) for term in chosen]


def _style(ax, title, subtitle):
    ax.set_facecolor(_PAPER)
    ax.figure.set_facecolor(_PAPER)
    ax.set_axisbelow(True)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(_GRID)
    ax.tick_params(axis="both", which="both", colors=_MUTED, length=0, pad=7, labelsize=9)
    ax.xaxis.label.set_color(_MUTED)
    ax.yaxis.label.set_color(_MUTED)
    ax.set_title(title, loc="left", pad=25, color=_INK, fontsize=17, fontweight="bold")
    ax.text(0, 1.025, subtitle, transform=ax.transAxes, color=_MUTED,
            fontsize=9, ha="left", va="bottom")


def _legend(ax, handles, *, columns=2):
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.19),
              ncol=columns, frameon=False, labelcolor=_MUTED,
              fontsize=9, borderaxespad=0, columnspacing=1.6)


def _striped(ax, rows):
    for k in range(0, rows, 2):
        ax.axhspan(k - 0.43, k + 0.43, color="#eef3f8", zorder=0, linewidth=0)


def _colors(fit, j):
    at = int(fit.design["intercept"])
    if j < at:
        return _MUTED, "s"
    return (_TEAL, "D") if fit.design["protected"][j - at] else (_TERRA, "o")


def _intervals(ax, fit, chosen, level, title, xlabel, ylabel):
    from matplotlib.lines import Line2D

    names = fit.coefficient_names
    beta = fit.beta[:, :, chosen].reshape(-1, len(chosen))
    tail = (1 - level) / 2
    inner = 0.5 if level > 0.5 else level / 2
    inner_tail = (1 - inner) / 2
    lo, center_lo, mid, center_hi, hi = np.quantile(
        beta, [tail, inner_tail, 0.5, 1 - inner_tail, 1 - tail], axis=0
    )
    n = len(chosen)
    _style(ax, title or "Coefficient posteriors",
           f"Posterior median  /  central {inner:.0%}  /  central {level:.0%} interval")
    _striped(ax, n)
    ax.grid(axis="x", color=_GRID, linewidth=0.8)
    ax.axvline(0, color="#899cad", linestyle=(0, (3, 4)), linewidth=1.1, zorder=1)
    for i, j in enumerate(chosen):
        color, glyph = _colors(fit, j)
        ax.hlines(i, lo[i], hi[i], color=color, linewidth=1.55)
        ax.hlines(i, center_lo[i], center_hi[i], color=color, linewidth=4.4)
        ax.scatter(mid[i], i, s=39, marker=glyph, color=color, edgecolors=_PAPER,
                   linewidth=0.85, zorder=5)
    unit = {"binomial": "Log-odds coefficient", "poisson": "Log-rate coefficient"}.get(
        getattr(fit, "family", "gaussian"), "Coefficient (original units)"
    )
    ax.set(xlabel=xlabel or unit, ylabel=ylabel, yticks=range(n),
           yticklabels=[names[j] for j in chosen], ylim=(n - 0.4, -0.6))
    ax.margins(x=0.10)
    present = {_colors(fit, j)[1] for j in chosen}
    handles = [
        Line2D([], [], marker=mark, color=color, linewidth=0,
               markersize=6.5, label=label)
        for mark, color, label in (("D", _TEAL, "Protected"),
                                  ("o", _TERRA, "Exploratory"),
                                  ("s", _MUTED, "Intercept"))
        if mark in present
    ]
    _legend(ax, handles, columns=len(handles))


def _vector(x, n, name):
    try:
        v = np.asarray(x, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a finite numeric vector with one value per row") from exc
    if v.shape != (n,) or not np.isfinite(v).all():
        raise ValueError(f"{name} must be a finite numeric vector with one value per row")
    return v


def _prediction(ax, fit, newdata, index, observed, level, seed, offset,
                weights, title, xlabel, ylabel):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    # Omit unused keywords so even a legacy Gaussian fit can supply draws.
    epred_kw = {} if offset is None else {"offset": offset}
    pred_kw = {} if weights is None else {"weights": weights}
    em = fit.posterior_epred(newdata, **epred_kw)
    pp = fit.posterior_predict(newdata, seed=seed, **epred_kw, **pred_kw)
    n = em.shape[1]
    if index is None:
        z = np.arange(1, n + 1)
    else:
        z = _vector(index, n, "index")
    if observed is not None:
        observed = _vector(observed, n, "observed")
    order = np.argsort(z, kind="stable")
    z = z[order]
    center = em.mean(0)[order]
    p = [(1 - level) / 2, (1 + level) / 2]
    lo_m, hi_m = np.quantile(em, p, axis=0)[:, order]
    family = getattr(fit, "family", "gaussian")
    lo_y, hi_y = np.quantile(
        pp, p, axis=0, method="linear" if family == "gaussian" else "inverted_cdf"
    )[:, order]
    yname = {"poisson": "Count", "binomial": "Outcome / probability"}.get(
        family, "Response"
    )
    _style(ax, title or "Posterior prediction",
           f"Expected response and replicated observations  /  {level:.0%} intervals")
    ax.grid(axis="y", color=_GRID, linewidth=0.8)
    # Tied (or singleton) coordinates get intervals rather than a misleading path.
    if n > 1 and len(np.unique(z)) == n:
        ax.fill_between(z, lo_y, hi_y, color="#dce8f5", linewidth=0, zorder=1)
        ax.fill_between(z, lo_m, hi_m, color="#a7dbd0", linewidth=0, zorder=2)
        ax.plot(z, center, color=_TEAL, linewidth=2.4, zorder=4)
    else:
        ax.vlines(z, lo_y, hi_y, color="#bfd1e6", linewidth=5, zorder=1)
        ax.vlines(z, lo_m, hi_m, color="#72bfb0", linewidth=3, zorder=2)
        ax.scatter(z, center, color=_TEAL, s=26, zorder=4)
    handles = [
        Line2D([], [], color=_TEAL, linewidth=2.4, label="Posterior mean"),
        Patch(facecolor="#a7dbd0", label="Mean credible interval"),
        Patch(facecolor="#dce8f5", label="Predictive interval"),
    ]
    if observed is not None:
        ax.scatter(z, observed[order], s=22, facecolors="none", edgecolors=_TERRA,
                   linewidth=1.0, alpha=0.85, zorder=5)
        handles.append(Line2D([], [], marker="o", markersize=5,
                              markerfacecolor="none", color=_TERRA, linewidth=0,
                              label="Observed"))
    ax.set(xlabel=xlabel or ("Observation" if index is None else "Predictor"),
           ylabel=ylabel or yname)
    ax.margins(x=0.035)
    _legend(ax, handles, columns=2)


def _trace(ax, fit, parameter, title, xlabel, ylabel):
    from matplotlib.lines import Line2D

    names = fit.coefficient_names
    parameter = parameter if parameter is not None else names[0]
    if parameter in names:
        values = fit.beta[:, :, names.index(parameter)]
    elif parameter == "sigma" and fit.sigma is not None:
        values = fit.sigma
    elif parameter == "lambda" and fit.lambda_ is not None:
        values = fit.lambda_
    else:
        raise ValueError("parameter must name a coefficient or available sigma/lambda")
    n, c = values.shape
    _style(ax, title or f"Trace · {parameter}",
           f"{c} independent {'chain' if c == 1 else 'chains'}  /  {n:,} retained draws each")
    ax.grid(axis="y", color=_GRID, linewidth=0.8)
    ax.axhline(np.median(values), color="#9babbc", linestyle=(0, (3, 4)), linewidth=1)
    handles = []
    for i in range(c):
        color = _CHAINS[i % len(_CHAINS)]
        pattern = ("-", "--", ":", "-.")[(i // len(_CHAINS)) % 4]
        if n == 1:
            ax.plot([1], values[:, i], color=color, marker="o", markersize=4)
        else:
            ax.plot(np.arange(1, n + 1), values[:, i], color=color,
                    alpha=0.76, linewidth=0.85, linestyle=pattern)
        if c <= 12 or i < 5:
            handles.append(Line2D([], [], color=color, label=f"Chain {i + 1}",
                                  linewidth=1.5, linestyle=pattern))
    if c > 12:
        handles.append(Line2D([], [], color=_MUTED, linewidth=0, label=f"+ {c - 5} chains"))
    ax.set(xlabel=xlabel or "Retained draw", ylabel=ylabel or parameter)
    _legend(ax, handles, columns=min(4, len(handles)))


def _diagnostics(ax, fit, chosen, title, xlabel, ylabel):
    names = fit.coefficient_names
    dg = fit.diagnostics()
    # Match by coefficient key, not by dataframe/ArviZ variable ordering.
    dg = dg.reindex([f"beta:{names[j]}" for j in chosen])
    rh = np.asarray(dg["r_hat"], dtype=float)
    bulk = np.asarray(dg["ess_bulk"], dtype=float)
    tail = np.asarray(dg["ess_tail"], dtype=float)
    n = len(chosen)
    _style(ax, title or "Chain diagnostics",
           "Rank-normalized R-hat  /  bulk and tail effective sample size")
    _striped(ax, n)
    ref = 1.01
    minimum = min(0.995, rh[np.isfinite(rh)].min(initial=0.995))
    maximum = max(1.015, rh[np.isfinite(rh)].max(initial=1.015))
    extent = maximum - minimum
    left, right = minimum - extent * 0.05, maximum + extent * 0.08
    # Reserve right-most plotting area for ESS as a clear table, with equal rows.
    span = right - left
    table_left = left + span * 1.10
    bulk_x = left + span * 1.28
    tail_x = left + span * 1.58
    ax.axvline(ref, color="#9babbc", linestyle=(0, (3, 4)), linewidth=1)
    ax.axvline(table_left, color=_GRID, linewidth=1)
    ax.text(bulk_x, -0.73, "Bulk ESS", ha="center", va="center",
            color=_MUTED, fontsize=8, weight="bold")
    ax.text(tail_x, -0.73, "Tail ESS", ha="center", va="center",
            color=_MUTED, fontsize=8, weight="bold")
    for i in range(n):
        if np.isfinite(rh[i]):
            color = _TERRA if rh[i] > ref else _TEAL
            ax.hlines(i, 1.0, rh[i], color=color, linewidth=1.65)
            ax.scatter(rh[i], i, color=color, marker="D" if rh[i] > ref else "o",
                       s=37, zorder=4)
        else:
            ax.text(1, i, "n/a", color=_MUTED, va="center", ha="center", fontsize=8)
        for x, v in ((bulk_x, bulk[i]), (tail_x, tail[i])):
            ax.text(x, i, f"{v:,.0f}" if np.isfinite(v) else "n/a",
                    color=_INK, ha="center", va="center", fontsize=9)
    ticks = np.linspace(minimum, maximum, 4)
    ax.set(xlabel=xlabel or "R-hat  /  dashed reference at 1.01",
           ylabel=ylabel, yticks=range(n), yticklabels=[names[j] for j in chosen],
           xlim=(left, left + span * 1.75), ylim=(n - 0.42, -1.20),
           xticks=ticks, xticklabels=[f"{t:.3f}" for t in ticks])


def plot_fit(
    fit, type="intervals", *, newdata=None, index=None, observed=None,
    terms=None, parameter=None, level=0.95, seed=123, offset=None, weights=None,
    title=None, xlabel=None, ylabel=None, ax=None,
):
    """Plot a fitted posterior; see :meth:`ProtectedFit.plot` for arguments."""
    if type not in _KIND:
        raise ValueError("type must be 'intervals', 'prediction', 'trace' or 'diagnostics'")
    if not isinstance(level, (int, float, np.integer, np.floating)) or not 0 < level < 1:
        raise ValueError("level must be greater than zero and less than one")
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("Plotting requires Matplotlib; install protectbayes[plot]") from exc

    names = fit.coefficient_names
    if terms is not None and type not in ("intervals", "diagnostics"):
        raise ValueError("terms applies only to intervals and diagnostics")
    if parameter is not None and type != "trace":
        raise ValueError("parameter applies only to trace")
    if type != "prediction" and any(
        v is not None for v in (newdata, index, observed, offset, weights)
    ):
        raise ValueError("prediction data, index and weights apply only to prediction")
    chosen = _choice(terms, names)
    created = ax is None
    if created:
        height = max(4.1, 2.0 + 0.38 * len(chosen)) if type in (
            "intervals", "diagnostics"
        ) else 4.65
        _, ax = plt.subplots(figsize=(8.8, height), layout="constrained")
    try:
        if type == "intervals":
            _intervals(ax, fit, chosen, level, title, xlabel, ylabel)
        elif type == "prediction":
            _prediction(ax, fit, newdata, index, observed, level, seed, offset,
                        weights, title, xlabel, ylabel)
        elif type == "trace":
            _trace(ax, fit, parameter, title, xlabel, ylabel)
        else:
            _diagnostics(ax, fit, chosen, title, xlabel, ylabel)
    except Exception:
        if created:
            plt.close(ax.figure)
        raise
    return ax.figure
