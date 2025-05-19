import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from pathlib import Path


def main():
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
        "figure.dpi": 300,  # high-res output
        "lines.linewidth": 2.0,
        "lines.markersize": 8,
    })

    output_dir = Path("./plot_outputs")
    output_dir.mkdir(exist_ok=True)

    out_dicts = {
        "Bands": np.load("./plot_outputs/bands_out_dicts.npz"),
        "Ring": np.load("./plot_outputs/ring_out_dicts.npz"),
        "Spiral": np.load("./plot_outputs/spiral_out_dicts.npz")
    }

    fig, axes = plt.subplots(nrows=3, 
                             ncols=4, 
                             figsize=(4.2, 2.5),
                             constrained_layout=True)
    for (task, out_dict), row_axes in zip(out_dicts.items(), axes):
        adaptive_pred_d = out_dict["adaptive"][0]  # (n_pts, n_pts)
        adaptive_pred_d = adaptive_pred_d / adaptive_pred_d.sum()
        nf_pred_d = out_dict["nf"][0]
        nf_pred_d = nf_pred_d / nf_pred_d.sum()
        mdn_pred_d = out_dict["mdn"][0]
        mdn_pred_d = mdn_pred_d / mdn_pred_d.sum()
        true_d = out_dict["true_densities"][0]
        true_d = true_d / true_d.sum()

        X, Y = out_dict["X"], out_dict["Y"]
        row_axes[1].pcolormesh(X, Y, gaussian_filter(adaptive_pred_d, sigma=0.01))
        row_axes[2].pcolormesh(X, Y, gaussian_filter(nf_pred_d, sigma=0.01))
        row_axes[3].pcolormesh(X, Y, gaussian_filter(mdn_pred_d, sigma=0.01))
        row_axes[0].pcolormesh(X, Y, true_d)

        for ax in row_axes:
            ax.set_xticks([])
            ax.set_yticks([])
        row_axes[0].set_ylabel(f"{task}")

    axes[0, 1].set_title("ACN-VI (ours)")
    axes[0, 2].set_title("Normalizing Flow")
    axes[0, 3].set_title("MDN")
    axes[0, 0].set_title("Truth")
    
    fig.savefig(output_dir / f"main_text_posterior_comp.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
