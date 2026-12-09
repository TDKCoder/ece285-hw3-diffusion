"""Plot the training loss curve from <run>/loss.csv to <run>/loss.pdf and loss.png."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="runs/ddpm64")
    p.add_argument("--window", type=int, default=11, help="log-interval points in the centered trend window")
    args = p.parse_args()

    run = Path(args.run)
    with open(run / "loss.csv") as f:
        rows = list(csv.DictReader(f))
    steps = [int(r["step"]) for r in rows]
    loss = [float(r["loss"]) for r in rows]
    # Centered moving average of log-loss (geometric mean), shrinking at the ends. A trailing EMA lags
    # by thousands of steps here because the loss drops ~30x within the first few hundred steps.
    half = args.window // 2
    logs = [math.log(v) for v in loss]
    smooth = []
    for i in range(len(logs)):
        w = logs[max(0, i - half): i + half + 1]
        smooth.append(math.exp(sum(w) / len(w)))

    fig, ax = plt.subplots(figsize=(4.5, 2.6))
    ax.plot(steps, loss, color="#9ab", lw=0.8, label="loss (mean per log interval)")
    ax.plot(steps, smooth, color="#246", lw=1.5, label="smoothed")
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel(r"$\|\epsilon - \epsilon_\theta(x_t, t)\|^2$")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(run / f"loss.{ext}", dpi=200)
    print(f"wrote {run / 'loss.pdf'}")


if __name__ == "__main__":
    main()
