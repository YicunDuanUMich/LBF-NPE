from pathlib import Path
import sys
sys.path.insert(0, f"{Path.home()}/ald-vi/")

import hydra
import matplotlib.pyplot as plt
import jax.numpy as jnp
import jax.random as jr
import tqdm
import random
import itertools


from pathlib import Path
from scipy.ndimage import gaussian_filter

from new_ald_vi.simulate_data import HighDimRingSimulator
from new_ald_vi.ckpt_manager import load_model
from new_ald_vi.setup import AdaptiveHighDTrainer


@hydra.main(version_base=None, config_path="./configs", config_name="high_dim_ring")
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

    assert cfg.method == "adaptive"
    adaptive_coeff_model = hydra.utils.instantiate(cfg.coeff_model)
    adaptive_suff_model = hydra.utils.instantiate(cfg.suff_model)

    log_dir = Path(cfg.log_dir)
    adaptive_coeff_model = load_model(adaptive_coeff_model, 
                                      filename=log_dir / cfg.adaptive_coeff_ckpt_name)
    adaptive_suff_model = load_model(adaptive_suff_model, 
                                     filename=log_dir / cfg.adaptive_suff_ckpt_name)
    
    trainer = AdaptiveHighDTrainer.create(cfg)
    trainer.val_grid_one_side_n_pts = 100
    trainer.model = adaptive_coeff_model
    trainer.suff_model = adaptive_suff_model

    task = cfg.task
    assert task == "high_dim_ring"
    data_simulator = HighDimRingSimulator(sigma=0.1, dim=cfg.coord_dim)
    num_obs = 4
    _latents, y = data_simulator.generate_data_favi(num_obs, seed=jr.key(7272))
    y = jnp.sort(y, axis=0)

    dim_comb = list(itertools.combinations(range(cfg.coord_dim), 2))
    if len(dim_comb) > 10:
        dim_comb = random.Random(7272).sample(dim_comb, 10)
    val_dummy_grid = jnp.linspace(cfg.val_grid_start_point, 
                                  cfg.val_grid_end_point,
                                  100)
    X, Y = jnp.meshgrid(val_dummy_grid, val_dummy_grid, indexing="ij")  # (n_pts, n_pts)
    for fixed_dim1, fixed_dim2 in tqdm.tqdm(dim_comb):
        val_eval_pts = trainer.get_val_eval_pts(fixed_dim1, fixed_dim2,
                                                repeats_per_pt=1000,
                                                key=jr.key(7272))   # (r, n_pts * n_pts, coord_dim)
        pred_densities = trainer.get_val_pred_densities(y, val_eval_pts)
        true_densities = trainer.get_val_true_densities(None, y, data_simulator.log_post, val_eval_pts)

        fig, axes = plt.subplots(nrows=num_obs, 
                                ncols=4, 
                                figsize=(4.5, 4.0),
                                constrained_layout=True)
        for pred_d, true_d, row_axes, sub_y in zip(pred_densities, true_densities, axes, y, strict=True):
            assert pred_d.shape == X.shape
            pred_norm_d = pred_d / jnp.sum(pred_d)
            pred_norm_d1 = jnp.sum(pred_norm_d, axis=-1)
            pred_norm_d2 = jnp.sum(pred_norm_d, axis=-2)

            assert true_d.shape == X.shape
            true_norm_d = true_d / jnp.sum(true_d)
            true_norm_d1 = jnp.sum(true_norm_d, axis=-1)
            true_norm_d2 = jnp.sum(true_norm_d, axis=-2)

            row_axes[0].pcolormesh(X, Y, true_d)
            row_axes[1].pcolormesh(X, Y, gaussian_filter(pred_d, sigma=0.01))
            row_axes[2].plot(val_dummy_grid, pred_norm_d1, c="green", alpha=0.4, label="Est")
            row_axes[2].plot(val_dummy_grid, true_norm_d1, c="blue", alpha=0.2, label="True")
            row_axes[3].plot(val_dummy_grid, pred_norm_d2, c="green", alpha=0.4, label="Est")
            row_axes[3].plot(val_dummy_grid, true_norm_d2, c="blue", alpha=0.2, label="True")

            for ax in row_axes:
                ax.set_xticks([])
                ax.set_yticks([])
            row_axes[0].set_ylabel(f"Obs: {sub_y.flatten().item():.1f}")
        axes[0, 0].set_title("Truth")
        axes[0, 1].set_title("Estimated")
        axes[0, 2].set_title(f"Density (dim {fixed_dim1})")
        axes[0, 3].set_title(f"Density (dim {fixed_dim2})")
        axes[0, 3].legend(fontsize=4)

        fig.savefig(output_dir / f"high_dim_ring_post_dim_{fixed_dim1}_{fixed_dim2}.png")
        plt.close(fig)

if __name__ == "__main__":
    main()
