from pathlib import Path
import sys
sys.path.insert(0, f"{Path.home()}/ald-vi/")

import hydra
import matplotlib.pyplot as plt
import jax.numpy as jnp
import jax.random as jr
import einops

from pathlib import Path
from scipy.ndimage import gaussian_filter

from new_ald_vi.simulate_data import RingSimulator
from new_ald_vi.ckpt_manager import load_model
from new_ald_vi.setup import Adaptive2DTrainer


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

    log_dir = Path(cfg.log_dir)
    model_dims = [2, 4, 9, 20]
    adaptive_coeff_models = {}
    for i, model_dim in enumerate(model_dims):
        cfg.coeff_model.num_classes = model_dim
        adaptive_coeff_models[model_dim] = hydra.utils.instantiate(cfg.coeff_model)
        adaptive_coeff_models[model_dim] = load_model(adaptive_coeff_models[model_dim], 
                                                      filename=log_dir / cfg[f"adaptive_coeff_ckpt_{i + 1}_name"])
    adaptive_suff_models = {}
    for i, model_dim in enumerate(model_dims):
        cfg.suff_model.num_classes = model_dim
        adaptive_suff_models[model_dim] = hydra.utils.instantiate(cfg.suff_model)
        adaptive_suff_models[model_dim] = load_model(adaptive_suff_models[model_dim], 
                                                      filename=log_dir / cfg[f"adaptive_suff_ckpt_{i + 1}_name"])

    task = cfg.task
    assert task == "ring"
    data_simulator = RingSimulator(sigma=0.1)
    num_obs = 4
    y = jnp.linspace(0.05, 1.95, num_obs).reshape(-1, 1)

    val_dummy_grid = jnp.linspace(cfg.val_grid_start_point, 
                                  cfg.val_grid_end_point,
                                  cfg.val_grid_n_pts)
    eval_pts = jnp.stack(
                    jnp.meshgrid(val_dummy_grid, val_dummy_grid, indexing="ij"), 
                    axis=-1)  # (n_pts, n_pts, 2)
    eval_pts = einops.rearrange(eval_pts, 
                                "n_pts1 n_pts2 two -> (n_pts1 n_pts2) two")

    adaptive_outs_dict = {}
    for k, v in adaptive_coeff_models.items():
        adaptive_outs_dict[k] = Adaptive2DTrainer.run_infer(v, 
                                                            adaptive_suff_models[k], 
                                                            eval_pts=eval_pts, 
                                                            y=y, 
                                                            key=None)
    adaptive_pred_densities = jnp.stack([v["pred_densities"] 
                                         for v in adaptive_outs_dict.values()],
                                        axis=1)  # (b, k, n_pts, n_pts)
    assert adaptive_pred_densities.shape[1] == len(model_dims)
    
    fig, axes = plt.subplots(nrows=num_obs, 
                             ncols=len(model_dims) + 1, 
                             figsize=(5.5, 4.0),
                             constrained_layout=True)
    X, Y = jnp.meshgrid(val_dummy_grid, val_dummy_grid, indexing="ij")  # (n_pts, n_pts)
    for i, (adaptive_pred_d, sub_y, row_axes) in enumerate(zip(adaptive_pred_densities, y, axes, strict=True)):
        adaptive_pred_d = adaptive_pred_d / adaptive_pred_d.sum(axis=(1, 2), keepdims=True)

        true_lps = data_simulator.log_post(sub_y, eval_pts)  # (n_pts * n_pts)
        true_lps = einops.rearrange(true_lps, 
                                    "(n_pts1 n_pts2) -> n_pts1 n_pts2", 
                                    n_pts1=val_dummy_grid.shape[0])
        true_d = jnp.exp(true_lps)
        true_d = true_d / true_d.sum()

        row_axes[0].pcolormesh(X, Y, gaussian_filter(adaptive_pred_d[0], sigma=0.01))
        row_axes[1].pcolormesh(X, Y, gaussian_filter(adaptive_pred_d[1], sigma=0.01))
        row_axes[2].pcolormesh(X, Y, gaussian_filter(adaptive_pred_d[2], sigma=0.01))
        row_axes[3].pcolormesh(X, Y, gaussian_filter(adaptive_pred_d[3], sigma=0.01))
        row_axes[4].pcolormesh(X, Y, true_d)
        for ax in row_axes:
            ax.set_xticks([])
            ax.set_yticks([])
        row_axes[0].set_ylabel(f"Obs: {sub_y.flatten().item():.2f}")
    
    for i, md in enumerate(model_dims):
        axes[0, i].set_title(f"{md}-dim")
    axes[0, -1].set_title("Truth")

    fig.savefig(output_dir / "ring_dim_effect.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
