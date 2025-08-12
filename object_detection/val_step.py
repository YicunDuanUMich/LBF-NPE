import functools
import math

import einops
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import torch

from object_detection.simulate_data import generate_data_favi, log_post

def kl_div(p: torch.Tensor, q: torch.Tensor, eps=1e-5):
    return (p * ((p + eps).log() - (q + eps).log())).sum()

def jnp_to_tensor(jnp_array):
    return torch.from_numpy(np.array(jnp_array))

def adaptive_val_step(tr_dict, batch_size, seed, log_writer, global_step):
    true_locs, images = generate_data_favi(batch_size, seed=seed)

    n_pts = 200
    dummy_grid = torch.linspace(2, 14, n_pts)  # (n_pts, )
    eval_pts = jnp.array(torch.cartesian_prod(dummy_grid, dummy_grid).numpy())  # (n_pts * n_pts, )

    to_vmap = functools.partial(tr_dict["suff_model"].__call__, key=tr_dict["key"])
    bvec = jax.vmap(to_vmap)(eval_pts)  # (n_pts * n_pts, b_fn)
    to_vmap2 = functools.partial(tr_dict["model"].__call__, key=tr_dict["key"])
    coeffs = jax.vmap(to_vmap2)(images)  # (b, b_fn)
    dotted = coeffs @ bvec.T
    dotted = jnp.clip(dotted, min=-10.0, max=10.0)
    pred_densities = jnp.exp(dotted)
    pred_densities = einops.rearrange(
        pred_densities, "b (dim1 dim2) -> b dim1 dim2", dim1=n_pts, dim2=n_pts
    )
    
    b_fn_max = jnp.max(bvec).item()
    b_fn_min = jnp.min(bvec).item()

    bvec = jnp_to_tensor(bvec).T.view(-1, n_pts, n_pts)  # (b_fn, n_pts, n_pts)

    n_b_fn = bvec.shape[0]
    b_fn_plot_ncols = math.floor(math.sqrt(n_b_fn))
    if b_fn_plot_ncols ** 2 < n_b_fn:
        b_fn_plot_ncols += 1
    assert n_b_fn % b_fn_plot_ncols == 0
    b_fn_plot_nrows = n_b_fn // b_fn_plot_ncols
    fig, axes = plt.subplots(ncols=b_fn_plot_ncols, nrows=b_fn_plot_nrows, 
                             figsize=(b_fn_plot_ncols * 4, b_fn_plot_nrows * 4),
                             constrained_layout=True)
    for b_fn_index, ax in enumerate(axes.flatten()):
        if b_fn_index >= n_b_fn:
            break
        im = ax.imshow(bvec[b_fn_index], vmin=b_fn_min, vmax=b_fn_max)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"Basis Function: {b_fn_index + 1}")
    cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.07)
    cbar.set_label("Basis Function Value")
    # fig.tight_layout()
    log_writer.add_figure(f"val/full_basis_fn_plot", fig, global_step=global_step)
    plt.close(fig)

    if n_b_fn > 20:  # draw a sub plot if there are too many basis functions
        fig, axes = plt.subplots(ncols=5, nrows=4, 
                                figsize=(5 * 3, 4 * 3),
                                constrained_layout=True)
        for b_fn_index, ax in enumerate(axes.flatten()):
            if b_fn_index >= 20:
                break
            im = ax.imshow(bvec[b_fn_index], vmin=b_fn_min, vmax=b_fn_max)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"Basis Function: {b_fn_index + 1}")
        cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.07)
        cbar.set_label("Basis Function Value")
        # fig.tight_layout()
        log_writer.add_figure(f"val/sub_basis_fn_plot", fig, global_step=global_step)
        plt.close(fig)

    X, Y = torch.meshgrid(dummy_grid, dummy_grid, indexing="ij")  # (n_pts, n_pts)
    eval_pts = torch.cartesian_prod(dummy_grid, dummy_grid)  # (n_pts * n_pts, 2)
    kl_div_dict = {
        "forward_kl_div": [],
        "reverse_kl_div": [],
        "forward_kl_div_d1": [],
        "reverse_kl_div_d1": [],
        "forward_kl_div_d2": [],
        "reverse_kl_div_d2": [],
    }
    for i in range(pred_densities.shape[0]):
        pred_d = jnp_to_tensor(pred_densities[i])
        assert pred_d.shape == X.shape
        pred_norm_d = pred_d / pred_d.sum()
        pred_norm_d1 = pred_norm_d.sum(dim=-1)
        pred_norm_d2 = pred_norm_d.sum(dim=-2)

        true_lps = log_post(jnp_to_tensor(true_locs[i]), eval_pts)  # (n_pts * n_pts, )
        true_lps = true_lps.view(X.shape)
        true_d = true_lps.exp()
        true_norm_d = true_d / true_d.sum()
        true_norm_d1 = true_norm_d.sum(dim=-1)
        true_norm_d2 = true_norm_d.sum(dim=-2)

        kl_div_dict["forward_kl_div"].append(kl_div(p=true_norm_d, q=pred_norm_d))
        kl_div_dict["reverse_kl_div"].append(kl_div(p=pred_norm_d, q=true_norm_d))
        kl_div_dict["forward_kl_div_d1"].append(kl_div(p=true_norm_d1, q=pred_norm_d1))
        kl_div_dict["reverse_kl_div_d1"].append(kl_div(p=pred_norm_d1, q=true_norm_d1))
        kl_div_dict["forward_kl_div_d2"].append(kl_div(p=true_norm_d2, q=pred_norm_d2))
        kl_div_dict["reverse_kl_div_d2"].append(kl_div(p=pred_norm_d2, q=true_norm_d2))

        if i < 50:  # only record the first 50 
            fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
            ax[0, 1].pcolormesh(Y, X, pred_norm_d)
            ax[0, 0].plot(pred_norm_d1, dummy_grid, c="g")
            ax[0, 0].invert_xaxis()
            ax[1, 1].plot(dummy_grid, pred_norm_d2, c="g")
            ax[1, 1].invert_yaxis()
            ax[1, 0].remove()
            
            ax[0, 2].imshow(
                images[i][0], 
                interpolation="nearest", 
                origin="lower", 
                extent=[0, 16, 0, 16]
            )
            ax[0, 3].plot(true_norm_d1, dummy_grid, c="b")
            ax[1, 2].plot(dummy_grid, true_norm_d2, c="b")
            ax[1, 2].invert_yaxis()
            ax[1, 3].remove()

            loc1 = true_locs[i][:, 0]
            loc2 = true_locs[i][:, 1]
            ax[0, 1].scatter(loc2, loc1, c="r", s=10, label="True Object Locations")
            ax[0, 2].scatter(loc2, loc1, c="r", s=10, label="True Object Locations")

            log_writer.add_figure(f"val/obs_{i:02d}_density_fig", fig, global_step=global_step)
            plt.close(fig)

    for k, v in kl_div_dict.items():
        log_writer.add_scalar(f"val/avg_{k}", sum(v).item() / len(v), global_step=global_step)
