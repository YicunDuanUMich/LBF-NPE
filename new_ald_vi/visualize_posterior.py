from pathlib import Path
import sys
sys.path.insert(0, f"{Path.home()}/ald-vi/")

import hydra
import matplotlib.pyplot as plt
import jax.numpy as jnp
import einops

from pathlib import Path
from scipy.ndimage import gaussian_filter

from new_ald_vi.simulate_data import BandsSimulator, RingSimulator, SpiralSimulator
from new_ald_vi.ckpt_manager import load_model
from new_ald_vi.setup import Adaptive2DTrainer, MDN2DTrainer, NF2DTrainer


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
    mdn_model = hydra.utils.instantiate(cfg.mdn_model)
    nf_model = hydra.utils.instantiate(cfg.nf_model)

    log_dir = Path(cfg.log_dir)
    adaptive_coeff_model = load_model(adaptive_coeff_model, filename=log_dir / cfg.adaptive_coeff_ckpt_name)
    adaptive_suff_model = load_model(adaptive_suff_model, filename=log_dir / cfg.adaptive_suff_ckpt_name)
    mdn_model = load_model(mdn_model, filename=log_dir / cfg.mdn_ckpt_name)
    nf_model = load_model(nf_model, filename=log_dir / cfg.nf_ckpt_name)

    task = cfg.task
    if task == "bands":
        data_simulator = BandsSimulator(sigma=0.1)
    elif task == "ring":
        data_simulator = RingSimulator(sigma=0.1)
    elif task == "spiral":
        data_simulator = SpiralSimulator(sigma=0.01)
    else:
        raise NotImplementedError()

    num_obs = 10
    if task == "bands":
        y = jnp.linspace(0.05, 1.95, num_obs).reshape(-1, 1)
    elif task == "ring":
        y = jnp.linspace(0.05, 0.95, num_obs).reshape(-1, 1)
    elif task == "spiral":
        y = jnp.linspace(0.1, 0.5, num_obs).reshape(-1, 1)
    else:
        raise NotImplementedError()

    val_dummy_grid = jnp.linspace(cfg.val_grid_start_point, 
                                  cfg.val_grid_end_point,
                                  cfg.val_grid_n_pts)
    eval_pts = jnp.stack(
                    jnp.meshgrid(val_dummy_grid, val_dummy_grid, indexing="ij"), 
                    axis=-1)  # (n_pts, n_pts, 2)
    eval_pts = einops.rearrange(eval_pts, 
                                "n_pts1 n_pts2 two -> (n_pts1 n_pts2) two")
    eval_pts_mask = data_simulator.grid_mask(eval_pts)

    adaptive_out_dict = Adaptive2DTrainer.run_infer(adaptive_coeff_model, 
                                                    adaptive_suff_model, 
                                                    eval_pts=eval_pts, 
                                                    y=y, 
                                                    key=None)
    mdn_out_dict = MDN2DTrainer.run_infer(mdn_model, 
                                          eval_pts=eval_pts, 
                                          y=y, 
                                          key=None)
    nf_out_dict = NF2DTrainer.run_infer(nf_model, 
                                        eval_pts=eval_pts, 
                                        eval_pts_mask=eval_pts_mask, 
                                        y=y)
    
    fig, axes = plt.subplots(nrows=num_obs, 
                             ncols=4, 
                             figsize=(5.5, 8.8),
                             constrained_layout=True)
    X, Y = jnp.meshgrid(val_dummy_grid, val_dummy_grid, indexing="ij")  # (n_pts, n_pts)
    for i, (adaptive_pred_d, nf_pred_d, mdn_pred_d, sub_y, row_axes) in enumerate(zip(adaptive_out_dict["pred_densities"],
                                                                                        nf_out_dict["pred_densities"],
                                                                                        mdn_out_dict["pred_densities"],
                                                                                        y,
                                                                                        axes,
                                                                                        strict=True)):
        def plot_sub(pred_d, true_d, method_name, tag_name):
            sub_fig, sub_axes = plt.subplots(nrows=1, ncols=2, figsize=(2.75, 1.75), constrained_layout=True)
            sub_axes[0].pcolormesh(X, Y, gaussian_filter(pred_d, sigma=0.01))
            sub_axes[1].pcolormesh(X, Y, true_d)
            sub_axes[0].set_xticks([])
            sub_axes[0].set_yticks([])
            sub_axes[1].set_xticks([])
            sub_axes[1].set_yticks([])
            sub_axes[0].set_title(method_name)
            sub_axes[1].set_title("Truth")
            sub_fig.savefig(output_dir / f"{task}_obs_{i + 1}_{tag_name}_subplot.png")
            plt.close(sub_fig)
        
        adaptive_pred_d = adaptive_pred_d / adaptive_pred_d.sum()
        nf_pred_d = nf_pred_d / nf_pred_d.sum()
        mdn_pred_d = mdn_pred_d / mdn_pred_d.sum()
        
        true_lps = data_simulator.log_post(sub_y, eval_pts)  # (n_pts * n_pts)
        true_lps = einops.rearrange(true_lps, 
                                    "(n_pts1 n_pts2) -> n_pts1 n_pts2", 
                                    n_pts1=val_dummy_grid.shape[0])
        true_d = jnp.exp(true_lps)
        true_d = true_d / true_d.sum()

        row_axes[0].pcolormesh(X, Y, gaussian_filter(adaptive_pred_d, sigma=0.01))
        row_axes[1].pcolormesh(X, Y, gaussian_filter(nf_pred_d, sigma=0.01))
        row_axes[2].pcolormesh(X, Y, gaussian_filter(mdn_pred_d, sigma=0.01))
        row_axes[3].pcolormesh(X, Y, true_d)

        plot_sub(pred_d=adaptive_pred_d, true_d=true_d, method_name="Our Method", tag_name="adaptive")
        plot_sub(pred_d=nf_pred_d, true_d=true_d, method_name="Normalizing Flow", tag_name="nf")
        plot_sub(pred_d=mdn_pred_d, true_d=true_d, method_name="MDN", tag_name="mdn")

        for ax in row_axes:
            ax.set_xticks([])
            ax.set_yticks([])
        row_axes[0].set_ylabel(f"Obs: {sub_y.flatten().item():.2f}")
    
    axes[0, 0].set_title("Our Method")
    axes[0, 1].set_title("Normalizing Flow")
    axes[0, 2].set_title("MDN")
    axes[0, 3].set_title("Truth")

    fig.savefig(output_dir / f"{task}_posterior_comp.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
