"""Plot the training loss curve from <run>/loss.csv to <run>/loss.pdf and loss.png."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", default="runs/ddpm64")
    p.add_argument("--smooth", type=float, default=0.9, help="EMA smoothing factor for the trend line")
    args = p.parse_args()

    run = Path(args.run)
    with open(run / "loss.csv") as f:
        rows = list(csv.DictReader(f))
    steps = [int(r["step"]) for r in rows]
    loss = [float(r["loss"]) for r in rows]
    smooth, s = [], loss[0]
    for v in loss:
        s = args.smooth * s + (1 - args.smooth) * v
        smooth.append(s)

    fig, ax = plt.subplots(figsize=(4.5, 3))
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
