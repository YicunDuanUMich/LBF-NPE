import functools
import math
import tqdm

import einops
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from numpyro import distributions as dist
from scipy.ndimage import gaussian_filter

from two_dim_examples.spiral.simulate_data import TwoDimSimulator


def kl_div(p: torch.Tensor, q: torch.Tensor, eps=1e-5):
    return (p * ((p + eps).log() - (q + eps).log())).sum()

def jnp_to_tensor(jnp_array):
    return torch.from_numpy(np.array(jnp_array))

def tensor_to_jnp(tensor: torch.Tensor):
    return jnp.array(tensor.numpy())

def adaptive_infer(coeff_model, suff_model, eval_pts, y, key):
    assert math.floor(math.sqrt(eval_pts.shape[0])) ** 2 == eval_pts.shape[0]
    n_pts = math.floor(math.sqrt(eval_pts.shape[0]))
    to_vmap = functools.partial(suff_model.__call__, key=key)
    bvec = jax.vmap(to_vmap)(eval_pts)  # (n_pts * n_pts, b_fn)
    to_vmap2 = functools.partial(coeff_model.__call__, key=key)
    coeffs = jax.vmap(to_vmap2)(y)  # (b, b_fn)
    dotted = coeffs @ bvec.T
    dotted = jnp.clip(dotted, min=-10.0, max=10.0)
    pred_densities = jnp.exp(dotted)
    pred_densities = einops.rearrange(
        pred_densities, "b (dim1 dim2) -> b dim1 dim2", dim1=n_pts, dim2=n_pts
    )
    return {
        "bvec": bvec,
        "coeffs": coeffs,
        "pred_densities": pred_densities,
    }

def adaptive_val_step(tr_dict, 
                      global_step, 
                      data_simulator: TwoDimSimulator,
                      batch_size, 
                      seed, 
                      val_dummy_grid: torch.Tensor,
                      log_writer):
    latent_variables, y = data_simulator.generate_data_favi(batch_size, seed=seed)
    theta = latent_variables["theta"]

    assert val_dummy_grid.ndim == 1
    n_pts = val_dummy_grid.shape[0]
    eval_pts = torch.cartesian_prod(val_dummy_grid, val_dummy_grid)  # (n_pts * n_pts, 2)

    out_dict = adaptive_infer(tr_dict["model"], 
                              tr_dict["suff_model"], 
                              eval_pts=tensor_to_jnp(eval_pts), 
                              y=y, 
                              key=tr_dict["key"])
    bvec = out_dict["bvec"]
    coeffs = out_dict["coeffs"]
    pred_densities = out_dict["pred_densities"]

    b_fn_max = jnp.max(bvec).item()
    b_fn_min = jnp.min(bvec).item()
    coeffs_max = jnp.max(coeffs).item()
    coeffs_min = jnp.min(coeffs).item()
    log_writer.add_scalar(f"val/b_fn_min", b_fn_min, global_step=global_step)
    log_writer.add_scalar(f"val/b_fn_max", b_fn_max, global_step=global_step)
    log_writer.add_scalar(f"val/coeffs_min", coeffs_min, global_step=global_step)
    log_writer.add_scalar(f"val/coeffs_max", coeffs_max, global_step=global_step)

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
        im = ax.imshow(torch.rot90(bvec[b_fn_index]), vmin=b_fn_min, vmax=b_fn_max)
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
            im = ax.imshow(torch.rot90(bvec[b_fn_index]), vmin=b_fn_min, vmax=b_fn_max)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"Basis Function: {b_fn_index + 1}")
        cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.07)
        cbar.set_label("Basis Function Value")
        # fig.tight_layout()
        log_writer.add_figure(f"val/sub_basis_fn_plot", fig, global_step=global_step)
        plt.close(fig)

    X, Y = torch.meshgrid(val_dummy_grid, val_dummy_grid, indexing="ij")  # (n_pts, n_pts)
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

        true_lps = data_simulator.log_post(jnp_to_tensor(y[i]), eval_pts)  # (n_pts * n_pts)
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

        if i < 20:  # only record the first 20 
            fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
            ax[0, 1].pcolormesh(X, Y, gaussian_filter(pred_norm_d, sigma=0.01))
            ax[0, 0].plot(pred_norm_d2, val_dummy_grid, c="g")
            ax[0, 0].invert_xaxis()
            ax[1, 1].plot(val_dummy_grid, pred_norm_d1, c="g")
            ax[1, 1].invert_yaxis()
            ax[0, 0].axhline(theta[i][1], c="r")
            ax[1, 1].axvline(theta[i][0], c="r")
            ax[0, 1].axhline(theta[i][1], c="r")
            ax[0, 1].axvline(theta[i][0], c="r")
            ax[1, 0].remove()
            
            ax[0, 2].pcolormesh(X, Y, true_norm_d)
            ax[0, 3].plot(true_norm_d2, val_dummy_grid, c="b")
            ax[1, 2].plot(val_dummy_grid, true_norm_d1, c="b")
            ax[1, 2].invert_yaxis()
            ax[1, 3].remove()
            
            log_writer.add_figure(f"val/obs_{i:02d}_density_fig", fig, global_step=global_step)
            plt.close(fig)

            cur_batch_coeffs = coeffs[i].reshape(b_fn_plot_nrows, b_fn_plot_ncols)
            fig, ax = plt.subplots(figsize=(b_fn_plot_ncols * 2, b_fn_plot_nrows * 2))
            sns.heatmap(cur_batch_coeffs, cmap="RdBu", center=0.0, annot=True, fmt=".1e", ax=ax,
                        vmin=coeffs_min, vmax=coeffs_max, linewidths=0.5, linecolor="white")
            fig.tight_layout()
            log_writer.add_figure(f"val/obs_{i:02d}_coeffs_fig", fig, global_step=global_step)
            plt.close(fig)
                
    for k, v in kl_div_dict.items():
        log_writer.add_scalar(f"val/avg_{k}", sum(v).item() / len(v), global_step=global_step)

    return sum(kl_div_dict["forward_kl_div"]).item() / len(kl_div_dict["forward_kl_div"])


def mdn_infer(mdn_model, eval_pts, y, key):
    assert math.floor(math.sqrt(eval_pts.shape[0])) ** 2 == eval_pts.shape[0]
    n_pts = math.floor(math.sqrt(eval_pts.shape[0]))

    to_vmap = functools.partial(mdn_model.__call__, key=key)
    params = jax.vmap(to_vmap)(y)
    n_comp = params.shape[-1] // 5
    mus = params[..., : 2 * n_comp]
    sigmas = jnp.exp(params[..., 2 * n_comp : 4 * n_comp])
    pis = jax.nn.softmax(params[..., 4 * n_comp :])
    mus = mus.reshape(-1, n_comp, 2)
    sigmas = sigmas.reshape(-1, n_comp, 2)
    pis = pis.reshape(-1, n_comp)

    reshaped = einops.rearrange(sigmas, "b n_comp d -> (b n_comp) d")
    cov_matrices = jax.vmap(lambda x: jnp.diag(x))(reshaped)
    cov_matrices = einops.rearrange(
        cov_matrices, "(b n_comp) d1 d2 -> b n_comp d1 d2", n_comp=n_comp
    )

    mixing_dist = dist.Categorical(probs=pis)
    component_dist = dist.MultivariateNormal(loc=mus, scale_tril=cov_matrices)
    mixture = dist.MixtureSameFamily(mixing_dist, component_dist)
    eval_pts = einops.repeat(
        eval_pts, "n_pts dim -> n_pts b dim", b=params.shape[0]
    )
    lps = mixture.log_prob(eval_pts)
    pred_densities = jnp.exp(lps)
    pred_densities = einops.rearrange(
        pred_densities, "(n_pts1 n_pts2) b -> b n_pts1 n_pts2", n_pts1=n_pts, n_pts2=n_pts
    )
    return {
        "pred_densities": pred_densities,
    }


def mdn_val_step(tr_dict, 
                global_step, 
                data_simulator: TwoDimSimulator,
                batch_size, 
                seed, 
                val_dummy_grid: torch.Tensor,
                log_writer):
    latent_variables, y = data_simulator.generate_data_favi(batch_size, seed=seed)
    theta = latent_variables["theta"]

    assert val_dummy_grid.ndim == 1
    eval_pts = torch.cartesian_prod(val_dummy_grid, val_dummy_grid)  # (n_pts * n_pts, 2)

    out_dict = mdn_infer(tr_dict["model"], 
                         eval_pts=tensor_to_jnp(eval_pts), 
                         y=y, 
                         key=tr_dict["key"])
    pred_densities = out_dict["pred_densities"]

    X, Y = torch.meshgrid(val_dummy_grid, val_dummy_grid, indexing="ij")  # (n_pts, n_pts)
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

        true_lps = data_simulator.log_post(jnp_to_tensor(y[i]), eval_pts)  # (n_pts * n_pts)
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

        if i < 20:  # only record the first 20 
            fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
            ax[0, 1].pcolormesh(X, Y, gaussian_filter(pred_norm_d, sigma=0.01))
            ax[0, 0].plot(pred_norm_d2, val_dummy_grid, c="g")
            ax[0, 0].invert_xaxis()
            ax[1, 1].plot(val_dummy_grid, pred_norm_d1, c="g")
            ax[1, 1].invert_yaxis()
            ax[0, 0].axhline(theta[i][1], c="r")
            ax[1, 1].axvline(theta[i][0], c="r")
            ax[0, 1].axhline(theta[i][1], c="r")
            ax[0, 1].axvline(theta[i][0], c="r")
            ax[1, 0].remove()
            
            ax[0, 2].pcolormesh(X, Y, true_norm_d)
            ax[0, 3].plot(true_norm_d2, val_dummy_grid, c="b")
            ax[1, 2].plot(val_dummy_grid, true_norm_d1, c="b")
            ax[1, 2].invert_yaxis()
            ax[1, 3].remove()
            
            log_writer.add_figure(f"val/obs_{i:02d}_density_fig", fig, global_step=global_step)
            plt.close(fig)
                
    for k, v in kl_div_dict.items():
        log_writer.add_scalar(f"val/avg_{k}", sum(v).item() / len(v), global_step=global_step)

    return sum(kl_div_dict["forward_kl_div"]).item() / len(kl_div_dict["forward_kl_div"])


def nf_infer(nf_model, eval_pts, eval_pts_mask, y):
    assert math.floor(math.sqrt(eval_pts.shape[0])) ** 2 == eval_pts.shape[0]
    n_pts = math.floor(math.sqrt(eval_pts.shape[0]))

    pred_densities = []
    for sub_y in tqdm.tqdm(y):
        pred_densities.append(nf_model.post_log_prob(sub_y, eval_pts))
    pred_densities = jnp.stack(pred_densities, axis=0) * eval_pts_mask  # (b, n_pts * n_pts)
    pred_densities = jnp.exp(pred_densities) * eval_pts_mask
    pred_densities = einops.rearrange(
        pred_densities, "b (dim1 dim2) -> b dim1 dim2", dim1=n_pts, dim2=n_pts
    )
    return {
        "pred_densities": pred_densities,
    }


def nf_val_step(tr_dict, 
                global_step, 
                data_simulator: TwoDimSimulator,
                batch_size, 
                seed, 
                val_dummy_grid: torch.Tensor,
                log_writer):
    latent_variables, y = data_simulator.generate_data_favi(batch_size, seed=seed)
    theta = latent_variables["theta"]

    assert val_dummy_grid.ndim == 1
    eval_pts = torch.cartesian_prod(val_dummy_grid, val_dummy_grid)  # (n_pts * n_pts, 2)
    eval_pts_mask = data_simulator.grid_mask(eval_pts)  # (n_pts * n_pts)

    out_dict = nf_infer(tr_dict["model"], 
                        eval_pts=tensor_to_jnp(eval_pts), 
                        eval_pts_mask=tensor_to_jnp(eval_pts_mask), 
                        y=y)
    pred_densities = out_dict["pred_densities"]

    X, Y = torch.meshgrid(val_dummy_grid, val_dummy_grid, indexing="ij")  # (n_pts, n_pts)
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

        true_lps = data_simulator.log_post(jnp_to_tensor(y[i]), eval_pts)  # (n_pts * n_pts)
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

        if i < 20:  # only record the first 20 
            fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
            ax[0, 1].pcolormesh(X, Y, gaussian_filter(pred_norm_d, sigma=0.01))
            ax[0, 0].plot(pred_norm_d2, val_dummy_grid, c="g")
            ax[0, 0].invert_xaxis()
            ax[1, 1].plot(val_dummy_grid, pred_norm_d1, c="g")
            ax[1, 1].invert_yaxis()
            ax[0, 0].axhline(theta[i][1], c="r")
            ax[1, 1].axvline(theta[i][0], c="r")
            ax[0, 1].axhline(theta[i][1], c="r")
            ax[0, 1].axvline(theta[i][0], c="r")
            ax[1, 0].remove()
            
            ax[0, 2].pcolormesh(X, Y, true_norm_d)
            ax[0, 3].plot(true_norm_d2, val_dummy_grid, c="b")
            ax[1, 2].plot(val_dummy_grid, true_norm_d1, c="b")
            ax[1, 2].invert_yaxis()
            ax[1, 3].remove()
            
            log_writer.add_figure(f"val/obs_{i:02d}_density_fig", fig, global_step=global_step)
            plt.close(fig)
                
    for k, v in kl_div_dict.items():
        log_writer.add_scalar(f"val/avg_{k}", sum(v).item() / len(v), global_step=global_step)

    return sum(kl_div_dict["forward_kl_div"]).item() / len(kl_div_dict["forward_kl_div"])
