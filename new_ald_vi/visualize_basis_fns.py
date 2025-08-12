from pathlib import Path
import sys
sys.path.insert(0, f"{Path.home()}/ald-vi/")

import hydra
import matplotlib.pyplot as plt
import jax.numpy as jnp
import jax.random as jr
import einops
import math

from pathlib import Path

from new_ald_vi.simulate_data import BandsSimulator, RingSimulator, SpiralSimulator, StarImageSimulator
from new_ald_vi.ckpt_manager import load_model
from new_ald_vi.setup import Adaptive2DTrainer, AdaptiveObjectDetectionTrainer


@hydra.main(version_base=None, config_path="./configs", config_name=None)
def main(cfg):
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

    adaptive_coeff_model = hydra.utils.instantiate(cfg.coeff_model)
    adaptive_suff_model = hydra.utils.instantiate(cfg.suff_model)

    log_dir = Path(cfg.log_dir)
    adaptive_coeff_model = load_model(adaptive_coeff_model, filename=log_dir / cfg.adaptive_coeff_ckpt_name)
    adaptive_suff_model = load_model(adaptive_suff_model, filename=log_dir / cfg.adaptive_suff_ckpt_name)

    task = cfg.task
    if task == "bands":
        data_simulator = BandsSimulator(sigma=0.1)
    elif task == "ring":
        data_simulator = RingSimulator(sigma=0.1)
    elif task == "spiral":
        data_simulator = SpiralSimulator(sigma=0.01)
    elif task == "object_detection":
        data_simulator = StarImageSimulator(img_slen=16, 
                                            max_objects=2, 
                                            psf_stdev=1.0, 
                                            background_intensity=100.0)
    else:
        raise NotImplementedError()

    val_dummy_grid = jnp.linspace(cfg.val_grid_start_point, 
                                  cfg.val_grid_end_point,
                                  cfg.val_grid_n_pts)
    val_n_pts = val_dummy_grid.shape[0]
    eval_pts = jnp.stack(
                    jnp.meshgrid(val_dummy_grid, val_dummy_grid, indexing="ij"), 
                    axis=-1)  # (n_pts, n_pts, 2)
    eval_pts = einops.rearrange(eval_pts, 
                                "n_pts1 n_pts2 two -> (n_pts1 n_pts2) two")
    
    _latent_variables, y = data_simulator.generate_data_favi(1, seed=jr.key(7272))
    match task:
        case "bands" | "ring" | "spiral":
            infer_dict = Adaptive2DTrainer.run_infer(adaptive_coeff_model, 
                                                        adaptive_suff_model, 
                                                        eval_pts=eval_pts, 
                                                        y=y, 
                                                        key=None)
        case "object_detection":
            infer_dict = AdaptiveObjectDetectionTrainer.run_infer(adaptive_coeff_model, 
                                                                    adaptive_suff_model, 
                                                                    eval_pts=eval_pts, 
                                                                    y=y, 
                                                                    key=None)
        case _:
            raise NotImplementedError()
    
    bvec = infer_dict["bvec"]
    b_fn_max = jnp.max(bvec).item()
    b_fn_min = jnp.min(bvec).item()
    bvec = bvec.T.reshape(-1, val_n_pts, val_n_pts)  # (b_fn, n_pts, n_pts)
    n_b_fn = bvec.shape[0]

    if n_b_fn < 20:
        b_fn_plot_ncols = math.floor(math.sqrt(n_b_fn))
        b_fn_plot_nrows = b_fn_plot_ncols
        if b_fn_plot_ncols * b_fn_plot_nrows != n_b_fn:
            b_fn_plot_ncols += 1
        assert b_fn_plot_ncols * b_fn_plot_nrows >= n_b_fn
        fig, axes = plt.subplots(ncols=b_fn_plot_ncols, nrows=b_fn_plot_nrows, 
                                figsize=(b_fn_plot_ncols * 1.1, b_fn_plot_nrows * 1.0)
                                        if b_fn_plot_nrows >= 2
                                        else (b_fn_plot_ncols * 1.1, b_fn_plot_nrows * 2.0),
                                constrained_layout=True)
        for b_fn_index, ax in enumerate(axes.flatten()):
            if b_fn_index >= n_b_fn:
                break
            im = ax.imshow(jnp.rot90(bvec[b_fn_index]), vmin=b_fn_min, vmax=b_fn_max)
            ax.set_xticks([])
            ax.set_yticks([])
            # ax.set_title(f"Dim: {b_fn_index + 1}", fontsize=font_size * 0.6)
            ax.text(0.05, 0.95, f"{b_fn_index + 1}", 
                    transform=ax.transAxes, 
                    fontsize=8,
                    verticalalignment="top",
                    horizontalalignment="left",
                    bbox=dict(boxstyle="square", 
                              facecolor="white", 
                              edgecolor="black", 
                              alpha=0.8))
        cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.07)
        cbar.set_label("Basis Function Value")
        cbar.minorticks_on()
    else: # draw a sub plot if there are too many basis functions
        fig, axes = plt.subplots(ncols=5, nrows=4, 
                                figsize=(5 * 1.1, 4 * 1.0),
                                constrained_layout=True)
        for b_fn_index, ax in enumerate(axes.flatten()):
            if b_fn_index >= 20:
                break
            im = ax.imshow(jnp.rot90(bvec[b_fn_index]), vmin=b_fn_min, vmax=b_fn_max)
            ax.set_xticks([])
            ax.set_yticks([])
            # ax.set_title(f"Dim: {b_fn_index + 1}", fontsize=font_size * 0.6)
            ax.text(0.05, 0.95, f"{b_fn_index + 1}", 
                    transform=ax.transAxes, 
                    fontsize=8,
                    verticalalignment="top",
                    horizontalalignment="left",
                    bbox=dict(boxstyle="square", 
                              facecolor="white", 
                              edgecolor="black", 
                              alpha=0.8))
        cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.07)
        cbar.set_label("Basis Function Value")
        cbar.minorticks_on()

    fig.savefig(output_dir / f"{task}_basis_fns.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
