from pathlib import Path
import sys
sys.path.insert(0, f"{Path.home()}/ald-vi/")

import hydra
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import jax.random as jr
import einops
import equinox as eqx
import tqdm

from pathlib import Path
from scipy.ndimage import gaussian_filter

from new_ald_vi.simulate_data import BandsSimulator, RingSimulator, SpiralSimulator
from new_ald_vi.ckpt_manager import load_model
from new_ald_vi.setup import Adaptive2DTrainer


@eqx.filter_jit
def log_q_theta_given_y(theta, y, coeff_model, suff_model, key):
    bvec = jax.vmap(suff_model.__call__, in_axes=(0, None))(theta, key)  # (n_pts, b_fn)
    coeffs = coeff_model(y, key).reshape(1, -1)  # (1, b_fn)
    return (coeffs @ bvec.T).sum()  # (1, n_pts) -> ()


@eqx.filter_jit
def log_q_theta_given_y_ori_output(theta, y, coeff_model, suff_model, key):
    bvec = jax.vmap(suff_model.__call__, in_axes=(0, None))(theta, key)  # (n_pts, b_fn)
    coeffs = coeff_model(y, key).reshape(1, -1)  # (1, b_fn)
    return (coeffs @ bvec.T).squeeze(0)  # (n_pts, )


def draw_hist(ax, samples, num_bins, scale_f, color, range):
    counts, bins = jnp.histogram(samples, bins=num_bins, range=range)
    normalized_counts = (counts / counts.sum()) * scale_f
    bin_centers = (bins[:-1] + bins[1:]) / 2
    bin_widths = jnp.diff(bins)
    ax.bar(bin_centers, 
           normalized_counts, 
           width=bin_widths, 
           align="center", 
           alpha=0.4,
           color=color)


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

    assert cfg.method == "adaptive"
    adaptive_coeff_model = hydra.utils.instantiate(cfg.coeff_model)
    adaptive_suff_model = hydra.utils.instantiate(cfg.suff_model)

    log_dir = Path(cfg.log_dir)
    adaptive_coeff_model = load_model(adaptive_coeff_model, 
                                      filename=log_dir / cfg.adaptive_coeff_ckpt_name)
    adaptive_suff_model = load_model(adaptive_suff_model, 
                                     filename=log_dir / cfg.adaptive_suff_ckpt_name)

    task = cfg.task
    if task == "bands":
        data_simulator = BandsSimulator(sigma=0.1)
    elif task == "ring":
        data_simulator = RingSimulator(sigma=0.1)
    elif task == "spiral":
        data_simulator = SpiralSimulator(sigma=0.01)
    else:
        raise NotImplementedError()

    num_obs = 3
    if task == "bands":
        y = jnp.linspace(0.05, 1.5, num_obs).reshape(-1, 1)
    elif task == "ring":
        y = jnp.linspace(0.5, 0.95, num_obs).reshape(-1, 1)
    elif task == "spiral":
        y = jnp.linspace(0.1, 0.5, num_obs).reshape(-1, 1)
    else:
        raise NotImplementedError()
    
    n_samples = 10_000
    n_steps = 1000
    step_size = 0.001
    key = jr.key(cfg.seed)
    ld_s_pts = jr.uniform(key, 
                            (num_obs, n_samples, 2),
                            minval=cfg.val_grid_start_point + 1e-3, 
                            maxval=cfg.val_grid_end_point - 1e-3)
    keys = jr.split(key, n_steps)
    grad_fn = eqx.filter_value_and_grad(log_q_theta_given_y)
    grad_fn = jax.vmap(grad_fn, 
                       in_axes=(0, 0, None, None, None),
                       out_axes=(0, 0))
    for _, cur_key in tqdm.tqdm(list(zip(range(n_steps), keys))):
        _log_q, grads = grad_fn(ld_s_pts, 
                                y, 
                                adaptive_coeff_model, 
                                adaptive_suff_model, 
                                cur_key)  # (num_obs, n_samples, 2)
        noise = jr.normal(cur_key, ld_s_pts.shape)
        ld_s_pts = ld_s_pts + step_size * grads + jnp.sqrt(2 * step_size) * noise
        ld_s_pts = jnp.clip(ld_s_pts, 
                            min=cfg.val_grid_start_point, 
                            max=cfg.val_grid_end_point)

    val_dummy_grid = jnp.linspace(cfg.val_grid_start_point, 
                                  cfg.val_grid_end_point,
                                  cfg.val_grid_n_pts)
    eval_pts = jnp.stack(
                    jnp.meshgrid(val_dummy_grid, val_dummy_grid, indexing="ij"), 
                    axis=-1)  # (n_pts, n_pts, 2)
    eval_pts = einops.rearrange(eval_pts, 
                                "n_pts1 n_pts2 two -> (n_pts1 n_pts2) two")
    grid_d_fn = jax.vmap(log_q_theta_given_y_ori_output, in_axes=(None, 0, None, None, None))
    grid_d = grid_d_fn(eval_pts, y, adaptive_coeff_model, adaptive_suff_model, key)  # (num_obs, n_pts * n_pts)
    grid_d = jnp.exp(grid_d)
    grid_d = grid_d / jnp.sum(grid_d, axis=-1, keepdims=True)
    grid_d = einops.rearrange(grid_d, 
                              "num_obs (n_pts1 n_pts2) -> num_obs n_pts1 n_pts2", 
                              n_pts1=val_dummy_grid.shape[0],
                              n_pts2=val_dummy_grid.shape[0])
    grid_d1_cdf = jnp.cumsum(jnp.sum(grid_d, axis=-1), axis=-1)
    small_key_arrary = jr.split(key, 2)
    unif_pts_d1 = jr.uniform(small_key_arrary[0],
                                    (num_obs, n_samples, 1),
                                    minval=0.0,
                                    maxval=1.0)
    grid_d1_diff = jnp.abs(
        einops.rearrange(grid_d1_cdf, "num_obs n_pts -> num_obs 1 n_pts") - unif_pts_d1
    )  # (num_obs, n_samples, n_pts)
    grid_s_d1_index = jnp.argmin(grid_d1_diff, axis=-1)  # (num_obs, n_samples)
    d_gather_fn = jax.vmap(lambda index, d: d[index], in_axes=(0, 0))
    grid_d2_cdf_given_d1_s = d_gather_fn(grid_s_d1_index, grid_d)  # (num_obs, n_samples, n_pts)
    grid_d2_cdf_given_d1_s = grid_d2_cdf_given_d1_s / jnp.sum(grid_d2_cdf_given_d1_s, axis=-1, keepdims=True)
    grid_d2_cdf_given_d1_s = jnp.cumsum(grid_d2_cdf_given_d1_s, axis=-1)
    unif_pts_d2 = jr.uniform(small_key_arrary[1],
                             (num_obs, n_samples, 1),
                             minval=0.0,
                             maxval=1.0)
    grid_d2_diff = jnp.abs(
        grid_d2_cdf_given_d1_s - unif_pts_d2
    )
    grid_s_d2_index = jnp.argmin(grid_d2_diff, axis=-1)  # (num_obs, n_samples)
    grid_s_pts = jnp.stack([grid_s_d1_index, grid_s_d2_index], axis=-1) / (val_dummy_grid.shape[0] - 1)
    assert grid_s_pts.max() <= 1.0 and grid_s_pts.min() >= 0.0
    grid_s_pts = grid_s_pts * (cfg.val_grid_end_point - cfg.val_grid_start_point) + cfg.val_grid_start_point
    
    adaptive_out_dict = Adaptive2DTrainer.run_infer(adaptive_coeff_model, 
                                                    adaptive_suff_model, 
                                                    eval_pts=eval_pts, 
                                                    y=y, 
                                                    key=None)
    
    X, Y = jnp.meshgrid(val_dummy_grid, val_dummy_grid, indexing="ij")  # (n_pts, n_pts)
    select_obs_index = 1
    adaptive_pred_d = adaptive_out_dict["pred_densities"][select_obs_index]
    sub_ld_s_pts = ld_s_pts[select_obs_index]
    sub_grid_s_pts = grid_s_pts[select_obs_index]
    sub_y = y[select_obs_index]
    adaptive_pred_d = adaptive_pred_d / adaptive_pred_d.sum()
    true_lps = data_simulator.log_post(sub_y, eval_pts)  # (n_pts * n_pts)
    true_lps = einops.rearrange(true_lps, 
                                "(n_pts1 n_pts2) -> n_pts1 n_pts2", 
                                n_pts1=val_dummy_grid.shape[0])
    true_d = jnp.exp(true_lps)
    true_d = true_d / true_d.sum()


    fig, axes = plt.subplots(nrows=2, 
                             ncols=2, 
                             figsize=(2.7, 2.5),
                             constrained_layout=True)
    axes[0, 0].pcolormesh(X, Y, true_d)
    axes[0, 1].pcolormesh(X, Y, gaussian_filter(adaptive_pred_d, sigma=0.01))
    axes[1, 0].scatter(sub_ld_s_pts[:, 0], sub_ld_s_pts[:, 1], 
                        s=5, 
                        alpha=0.01, 
                        color="deepskyblue")
    axes[1, 1].scatter(sub_grid_s_pts[:, 0], sub_grid_s_pts[:, 1], 
                        s=5, 
                        alpha=0.01, 
                        color="orange")
    axes[1, 0].set_xlim(left=cfg.val_grid_start_point, right=cfg.val_grid_end_point)
    axes[1, 0].set_ylim(bottom=cfg.val_grid_start_point, top=cfg.val_grid_end_point)
    axes[1, 1].set_xlim(left=cfg.val_grid_start_point, right=cfg.val_grid_end_point)
    axes[1, 1].set_ylim(bottom=cfg.val_grid_start_point, top=cfg.val_grid_end_point)
    for ax in axes.flatten():
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_title("Truth")
    axes[0, 1].set_title("Estimated")
    axes[1, 0].set_title("Samples (LD)")
    axes[1, 1].set_title("Samples (Inv)")
    fig.savefig(output_dir / f"{task}_sampling_2x2.png")
    plt.close(fig)


    fig, axes = plt.subplots(nrows=2, 
                             ncols=2, 
                             figsize=(2.7, 2.5),
                             constrained_layout=True)
    data_range = (cfg.val_grid_start_point, cfg.val_grid_end_point)
    # axes[0, 0].plot(val_dummy_grid, jnp.sum(adaptive_pred_d, axis=-1), color="blue")
    axes[0, 0].plot(val_dummy_grid, jnp.sum(true_d, axis=-1), color="green")
    draw_hist(axes[0, 0], sub_ld_s_pts[:, 0], num_bins=25, scale_f=1 / 4, 
              color="deepskyblue", range=data_range)
    # axes[0, 1].plot(val_dummy_grid, jnp.sum(adaptive_pred_d, axis=-2), color="blue")
    axes[0, 1].plot(val_dummy_grid, jnp.sum(true_d, axis=-2), color="green")
    draw_hist(axes[0, 1], sub_ld_s_pts[:, 1], num_bins=25, scale_f=1 / 4, 
              color="deepskyblue", range=data_range)
    # axes[1, 0].plot(val_dummy_grid, jnp.sum(adaptive_pred_d, axis=-1), color="blue")
    axes[1, 0].plot(val_dummy_grid, jnp.sum(true_d, axis=-1), color="green")
    draw_hist(axes[1, 0], sub_grid_s_pts[:, 0], num_bins=25, scale_f=1 / 4, 
              color="orange", range=data_range)
    # axes[1, 1].plot(val_dummy_grid, jnp.sum(adaptive_pred_d, axis=-2), color="blue")
    axes[1, 1].plot(val_dummy_grid, jnp.sum(true_d, axis=-2), color="green")
    draw_hist(axes[1, 1], sub_grid_s_pts[:, 1], num_bins=25, scale_f=1 / 4, 
              color="orange", range=data_range)
    for ax in axes.flatten():
        ax.set_xticks([])
        if task == "bands":
            ax.set_yticks([0.005, 0.01, 0.015], labels=["5.0e-3", "1.0e-2", "1.5e-2"])
            ax.set_ylim(bottom=0.004)
        elif task == "ring":
            ax.set_yticks([0.0, 0.01, 0.02], labels=["0.0", "1.0e-2", "2.0e-2"])
        elif task == "spiral":
            ax.set_yticks([0.0, 0.04, 0.08], labels=["0.0", "4.0e-2", "8.0e-2"])
        ax.tick_params(axis="both", which="major", labelsize=font_size * 0.5)
        ax.tick_params(axis="both", which="minor", labelsize=font_size * 0.4)
    axes[0, 0].set_title("LD; dim 1", fontsize=font_size * 0.8)
    axes[0, 1].set_title("LD; dim 2", fontsize=font_size * 0.8)
    axes[1, 0].set_title("Inv; dim 1", fontsize=font_size * 0.8)
    axes[1, 1].set_title("Inv; dim 2", fontsize=font_size * 0.8)
    fig.savefig(output_dir / f"{task}_sampling_density_2x2.png")
    plt.close(fig)


    fig, axes = plt.subplots(nrows=num_obs, 
                             ncols=4, 
                             figsize=(4.5, 3.0),
                             constrained_layout=True)    
    for i, (adaptive_pred_d, sub_ld_s_pts, sub_grid_s_pts, sub_y, row_axes) in enumerate(zip(
                                                                              adaptive_out_dict["pred_densities"], 
                                                                              ld_s_pts, 
                                                                              grid_s_pts, 
                                                                              y, 
                                                                              axes, strict=True)):
        
        adaptive_pred_d = adaptive_pred_d / adaptive_pred_d.sum()
        true_lps = data_simulator.log_post(sub_y, eval_pts)  # (n_pts * n_pts)
        true_lps = einops.rearrange(true_lps, 
                                    "(n_pts1 n_pts2) -> n_pts1 n_pts2", 
                                    n_pts1=val_dummy_grid.shape[0])
        true_d = jnp.exp(true_lps)
        true_d = true_d / true_d.sum()
        row_axes[0].pcolormesh(X, Y, true_d)
        row_axes[1].pcolormesh(X, Y, gaussian_filter(adaptive_pred_d, sigma=0.01))
        row_axes[2].scatter(sub_ld_s_pts[:, 0], sub_ld_s_pts[:, 1], 
                            s=5, 
                            alpha=0.01, 
                            color="orange")
        row_axes[3].scatter(sub_grid_s_pts[:, 0], sub_grid_s_pts[:, 1], 
                            s=5, 
                            alpha=0.01, 
                            color="green")
        for ax in row_axes:
            ax.set_xticks([])
            ax.set_yticks([])
        row_axes[0].set_ylabel(f"Obs: {sub_y.flatten().item():.2f}")
    axes[0, 0].set_title("Truth")
    axes[0, 1].set_title("ACN-VI (ours)")
    axes[0, 2].set_title("Samples (LD)")
    axes[0, 3].set_title("Samples (Inv)")
    fig.savefig(output_dir / f"{task}_sampling.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
