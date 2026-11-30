"""Draw an article figure using the held-out predictions and training-fit summaries."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

BLUE = "#245785"
RUST = "#a94228"
GREY = "#65726e"
COLORS = {"baseline": GREY, "common": BLUE, "protected": RUST, "lasso_cv": "#624c76"}
MARKS = {"baseline": "s", "common": "o", "protected": "D", "lasso_cv": "^"}


def rmse(g, model):
    return np.sqrt(np.mean((g[model] - g.observed) ** 2))


def by_group(ax, d, labels, xlabel, ylabel):
    for j, (model, label) in enumerate(labels.items()):
        scores = [rmse(g, model) for _, g in d.groupby("group")]
        x = np.arange(len(scores)) + (j - (len(labels) - 1) / 2) * 0.12
        ax.plot(x, scores, color=COLORS[model], marker=MARKS[model], label=label, lw=1.2)
    ticks = list(d.groupby("group").groups)
    ax.set(xticks=np.arange(len(ticks)), xticklabels=ticks, xlabel=xlabel, ylabel=ylabel)
    ax.legend(loc="best", ncol=2)


def draw(case, directory, path):
    d = pd.read_csv(directory / f"{case}-predictions.csv")
    terms = pd.read_csv(directory / f"{case}-coefficients.csv")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#8a908b",
            "axes.labelcolor": "#293b41",
            "text.color": "#293b41",
            "legend.frameon": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "protectBayes-field-notes",
        }
    )
    fig, ax = plt.subplots(figsize=(7.6, 4.3), layout="constrained")
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)
    if case == "elections":
        by_group(
            ax,
            d,
            {"baseline": "Last election", "common": "Common prior", "protected": "Protected lag"},
            "Held-out election",
            "RMSE in state vote-share points",
        )
        title = "Can a fitted model beat last election’s return?"
    elif case == "growth":
        t = terms.query("model == 'protected'").copy()
        t["effect"] = t["mean"] * t.x_sd
        chosen = list(
            dict.fromkeys(
                [
                    "gdpsh465",
                    *t.nlargest(7, "effect").term.head(3),
                    *t.nsmallest(7, "effect").term.head(4),
                ]
            )
        )
        t = t.set_index("term").loc[chosen].sort_values("effect")
        ax.axvline(0, color=GREY, lw=1)
        for i, (name, row) in enumerate(t.iterrows()):
            color = RUST if name == "gdpsh465" else BLUE
            ax.plot([row.lower * row.x_sd, row.upper * row.x_sd], [i, i], color=color, lw=2)
            ax.scatter(row.effect, i, color=color, zorder=3)
        ax.set(
            yticks=range(len(t)),
            yticklabels=t.index,
            xlabel="Growth difference per training SD of predictor (95% posterior interval)",
        )
        title = "Initial income among 61 candidate slopes"
    elif case in {"birth", "psychology"}:
        d["bin"] = pd.qcut(d.protected, 4 if case == "birth" else 5, duplicates="drop")
        g = d.groupby("bin", observed=True)
        pred, obs = g["protected"].mean(), g["observed"].mean()
        if case == "birth":
            lim = [0, 1]
            ax.set(
                xlabel="Mean out-of-fold predicted probability", ylabel="Fraction born below 2.5 kg"
            )
            title = "Four groups of predicted low-birth-weight risk"
        else:
            lim = [1, 6]
            ax.set(xlabel="Mean held-out prediction", ylabel="Mean recorded item response")
            title = "Predicting one excluded personality item"
        ax.plot(lim, lim, ls="--", color=GREY, lw=1, label="Equal predicted and observed means")
        ax.scatter(pred, obs, s=60, color=RUST, zorder=3)
        for xx, yy, n in zip(pred, obs, g.size(), strict=True):
            ax.annotate(f"n={n}", (xx, yy), xytext=(7, -12), textcoords="offset points", fontsize=9)
        ax.set(xlim=lim, ylim=lim)
        ax.legend(loc="upper left")
    elif case == "survey":
        g = d.groupby("group")[["observed", "protected"]].mean()
        for year, row in g.iterrows():
            ax.plot([year, year], [row.observed, row.protected], color=GREY)
        ax.scatter(g.index, g.observed, color=BLUE, s=65, label="Survey responses")
        ax.scatter(g.index, g.protected, marker="D", color=RUST, s=48, label="Protected model")
        ax.set(
            xticks=g.index, xlabel="Held-out survey year", ylabel="Mean correct answers out of 10"
        )
        ax.legend()
        title = "The size of the vocabulary overprediction varies by wave"
    elif case == "finance":
        d["group"] = np.arange(len(d)) // 100 + 1
        by_group(
            ax,
            d,
            {"baseline": "Forecast zero", "protected": "Protected elastic net"},
            "Successive 100-session test blocks",
            "RMSE in daily log-return percentage points",
        )
        title = "Four windows on the same 400-day forecast experiment"
    else:
        d["group"] = d.fold + 1
        by_group(
            ax,
            d,
            {
                "lasso_cv": "CV-tuned Lasso",
                "common": "Common prior",
                "protected": "Protected education",
            },
            "Outer test fold",
            "RMSE in fertility-index points",
        )
        title = "The ranking depends on which provinces are held out"
    ax.set_title(title, loc="left", fontsize=14, pad=13)
    if case != "growth":
        ax.yaxis.set_major_locator(MaxNLocator(6))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--output", type=Path, default=Path("fieldnotes-output"))
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    draw(args.case, args.output, args.figure or args.output / f"{args.case}.svg")
