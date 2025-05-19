import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from scipy.ndimage import gaussian_filter
from pathlib import Path


def main():
    plt.style.use("seaborn-v0_8-whitegrid")
    font_size = 10
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.size": font_size,
        "axes.labelsize": font_size,
        "axes.titlesize": font_size,
        "legend.fontsize": font_size,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "figure.dpi": 250,  # high-res output
        "lines.linewidth": 2.0,
        "lines.markersize": 8,
    })

    output_dir = Path("./plot_outputs")
    output_dir.mkdir(exist_ok=True)
    log_dir = Path("/data/scratch/pduan/ald-vi/sine_toy/loss_log")
    mdn_loss_logs = []
    adaptive_loss_logs = []
    for file_path in log_dir.rglob("run-mdn*"):
        mdn_loss_logs.append(pd.read_csv(file_path)[["Step", "Value"]].to_numpy())
    for file_path in log_dir.rglob("run-adaptive*"):
        adaptive_loss_logs.append(pd.read_csv(file_path)[["Step", "Value"]].to_numpy())

    fig, ax = plt.subplots(figsize=(2.75, 2), constrained_layout=True)
    for i, losses in enumerate(mdn_loss_logs):
        label = "MDN" if i == 0 else None
        ax.plot(losses[:, 0], gaussian_filter(losses[:, 1], sigma=20.0), 
                alpha=0.5, color="coral", label=label)
    # ax.axhline(y=0.425, color="dodgerblue", linestyle="dashed")
    # ax.axhline(y=0.165, color="red", linestyle="dashed")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Negative Log Likelihood")
    ax.set_ylim(bottom=0.15, top=0.6)
    ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6])
    ax.set_xticks([0, 10_000, 20_000, 30_000, 40_000, 50_000],
                  labels=["0", "10k", "20k", "30k", "40k", "50k"])
    # ax.legend()
    ax.set_title("MDN")
    fig.savefig(output_dir / "mdn_loss.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(2.75, 2), constrained_layout=True)
    for i, losses in enumerate(adaptive_loss_logs):
        label = "Our Method" if i == 0 else None
        ax.plot(losses[:, 0], gaussian_filter(losses[:, 1], sigma=20.0), 
                alpha=0.2, color="purple", label=label)
    # ax.axhline(y=0.185, color="red", linestyle="dashed")
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Negative Log Likelihood")
    ax.set_ylim(bottom=0.17, top=0.6)
    ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6])
    ax.set_xticks([0, 10_000, 20_000, 30_000, 40_000, 50_000],
                  labels=["0", "10k", "20k", "30k", "40k", "50k"])
    # ax.legend()
    ax.set_title("CN-VI (ours)")
    fig.savefig(output_dir / "adaptive_loss.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
