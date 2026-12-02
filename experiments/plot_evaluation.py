"""Plot model-held-out references and predictions from an evaluation export."""

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Plotting requires [reports]") from exc
    frame = pd.read_csv(args.predictions)
    args.output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    for condition, group in frame.groupby("condition"):
        ax.scatter(group.measured_j, group.predicted_j, label=condition)
    upper = max(frame.measured_j.max(), frame.predicted_j.max()) * 1.05
    ax.plot([0, upper], [0, upper], color="0.5", linestyle="--")
    ax.set(
        xlabel="Measured reference (J)",
        ylabel="Held-out prediction (J)",
        xlim=(0, upper),
        ylim=(0, upper),
    )
    ax.legend(fontsize=7)
    fig.tight_layout()
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(args.output / f"held_out_energy.{suffix}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
