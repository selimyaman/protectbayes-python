"""Regenerate the plot gallery with real, deterministically seeded model output."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from protectbayes import protect_elastic_net, protect_lasso  # noqa: E402

FILES = Path(__file__).resolve().parents[1] / "docs" / "figures"


def fixtures():
    """Synthetic continuous outcome with two prespecified, protected terms."""
    rng = np.random.default_rng(287)
    n = 112
    dose = rng.uniform(-1.75, 1.75, n)
    baseline = rng.normal(size=n)
    campaign = rng.standard_normal(n)
    season = rng.standard_normal(n)
    noise_a, noise_b, noise_c = rng.normal(size=(3, n))
    x = pd.DataFrame({
        "Dose": dose,
        "Baseline": baseline,
        "Dose squared": dose ** 2,
        "Campaign": campaign,
        "Season": season,
        "Signal A": noise_a,
        "Signal B": noise_b,
        "Signal C": noise_c,
    })
    y = (
        2 + 1.05 * dose + .66 * baseline - .41 * dose ** 2
        + .30 * campaign - .13 * season + rng.normal(scale=.58, size=n)
    )
    grid = pd.DataFrame(np.zeros((102, len(x.columns))), columns=x.columns)
    grid["Dose"] = np.linspace(-1.75, 1.75, len(grid))
    grid["Dose squared"] = grid["Dose"] ** 2
    return x, y, grid


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=FILES)
    parser.add_argument("--format", choices=("svg", "png"), default="svg")
    args = parser.parse_args()
    matplotlib.rcParams.update({"svg.hashsalt": "protectbayes-gallery-v1"})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    x, y, grid = fixtures()
    kwargs = dict(protected=["Dose", "Baseline"], seed=709, warmup=350, draws=500, chains=4)
    lasso = protect_lasso(x, y, **kwargs)
    elastic = protect_elastic_net(x, y, lasso=1.5, ridge=0.5, **kwargs)

    def save(name, fit, **options):
        fig = fit.plot(**options)
        metadata = {"Title": options["title"]}
        if args.format == "svg":
            metadata["Date"] = None
        fig.savefig(args.output_dir / f"{name}.{args.format}", bbox_inches="tight",
                    pad_inches=.25, dpi=150, metadata=metadata)
        plt.close(fig)

    save("coefficients", lasso, type="intervals", terms=x.columns.tolist(),
         title="Protected Lasso · Coefficient posteriors")
    save("prediction", elastic, type="prediction", newdata=grid, index=grid["Dose"],
         level=.9, title="Protected elastic net · Posterior prediction", xlabel="Dose")
    save("trace", elastic, type="trace", parameter="Dose",
         title="Protected elastic net · Dose trace")
    save("diagnostics", lasso, type="diagnostics", terms=x.columns.tolist(),
         title="Protected Lasso · Chain diagnostics")


if __name__ == "__main__":
    main()
