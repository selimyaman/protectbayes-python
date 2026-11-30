"""Recreate the figure from fresh fits: python examples/plot_anes_vote.py."""
from pathlib import Path

import matplotlib.pyplot as plt
from anes_vote import compare_priors

if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(7.8, 3.5), layout="constrained")
    for (label, table, _), color, offset, marker in zip(
        compare_priors(), ["#526574", "#a74318"], [0.11, -0.11], ["o", "s"], strict=True
    ):
        rows = table.set_index("term").loc[["PID", "selfLR"]]
        ax.errorbar(
            rows["mean"], [1 + offset, offset], fmt=marker, color=color,
            xerr=[rows["mean"] - rows["lower"], rows["upper"] - rows["mean"]],
            capsize=4, linewidth=2.1, markersize=6,
            label="Common prior" if label == "Common" else "Two protected slopes",
        )
    ax.set(yticks=[1, 0], yticklabels=["Party identification", "Left–right placement"],
           xlim=(0, 1.35), ylim=(-0.45, 1.45),
           xlabel="Change in log odds of expecting to vote for Dole, per scale point")
    ax.set_title("How much do the two slopes move?", loc="left", weight="bold", pad=13)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dde3e5")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False)
    destination = Path(__file__).resolve().parents[1] / "docs/figures/anes-vote.png"
    fig.savefig(destination, dpi=155, bbox_inches="tight", facecolor="white")
