import functools
import math

import einops
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from numpyro import distributions as dist
from scipy.ndimage import gaussian_filter

from two_dim_examples.spiral.simulate_data import log_post, generate_data_favi


def kl_div(p: torch.Tensor, q: torch.Tensor, eps=1e-5):
    return (p * ((p + eps).log() - (q + eps).log())).sum()

def jnp_to_tensor(jnp_array):
    return torch.from_numpy(np.array(jnp_array))

def adaptive_val_step(tr_dict, batch_size, seed, log_writer, global_step):
    latent_variables, y = generate_data_favi(batch_size, seed=seed, angle_repeat=1)
    theta = latent_variables["theta"].squeeze(0)

    n_pts = 100
    dummy_grid = torch.linspace(-3, 3, n_pts)  # (n_pts, )
    eval_pts = jnp.array(torch.cartesian_prod(dummy_grid, dummy_grid).numpy())  # (n_pts * n_pts, )

    to_vmap = functools.partial(tr_dict["suff_model"].__call__, key=tr_dict["key"])
    bvec = jax.vmap(to_vmap)(eval_pts)  # (n_pts * n_pts, b_fn)
    to_vmap2 = functools.partial(tr_dict["model"].__call__, key=tr_dict["key"])
    coeffs = jax.vmap(to_vmap2)(y)  # (b, b_fn)
    dotted = coeffs @ bvec.T
    dotted = jnp.clip(dotted, min=-10.0, max=10.0)
    pred_densities = jnp.exp(dotted)
    pred_densities = einops.rearrange(
        pred_densities, "b (dim1 dim2) -> b dim1 dim2", dim1=n_pts, dim2=n_pts
    )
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
                             figsize=(b_fn_plot_ncols * 4, b_fn_plot_nrows * 4))
    for b_fn_index, ax in enumerate(axes.flatten()):
        if b_fn_index >= n_b_fn:
            break
        ax.imshow(bvec[b_fn_index], vmin=b_fn_min, vmax=b_fn_max)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"b_fn: {b_fn_index}")
    fig.tight_layout()
    log_writer.add_figure(f"val/basis_fn_plot", fig, global_step=global_step)
    plt.close(fig)

    X, Y = torch.meshgrid(dummy_grid, dummy_grid, indexing="ij")  # (n_pts, n_pts)
    eval_pts = torch.cartesian_prod(dummy_grid, dummy_grid)  # (n_pts * n_pts)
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

        true_lps = log_post(jnp_to_tensor(y[i]), eval_pts)  # (n_pts * n_pts)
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
            ax[0, 0].plot(pred_norm_d2, dummy_grid, c="g")
            ax[0, 0].invert_xaxis()
            ax[1, 1].plot(dummy_grid, pred_norm_d1, c="g")
            ax[1, 1].invert_yaxis()
            ax[0, 0].axhline(theta[i][1], c="r")
            ax[1, 1].axvline(theta[i][0], c="r")
            ax[0, 1].axhline(theta[i][1], c="r")
            ax[0, 1].axvline(theta[i][0], c="r")
            ax[1, 0].remove()
            
            ax[0, 2].pcolormesh(X, Y, true_norm_d)
            ax[0, 3].plot(true_norm_d2, dummy_grid, c="b")
            ax[1, 2].plot(dummy_grid, true_norm_d1, c="b")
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

def mdn_val_step(tr_dict, batch_size, seed, log_writer, global_step):
    latent_variables, y = generate_data_favi(batch_size, seed=seed)
    theta = latent_variables["theta"]

    n_pts = 100
    dummy_grid = torch.linspace(-1, 1, n_pts)  # (n_pts, )
    eval_pts = jnp.array(torch.cartesian_prod(dummy_grid, dummy_grid).numpy())  # (n_pts * n_pts, )

    to_vmap = functools.partial(tr_dict["model"].__call__, key=tr_dict["key"])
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

    X, Y = torch.meshgrid(dummy_grid, dummy_grid, indexing="ij")  # (n_pts, n_pts)
    eval_pts = torch.cartesian_prod(dummy_grid, dummy_grid)  # (n_pts * n_pts)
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

        true_lps = log_post(jnp_to_tensor(y[i]), eval_pts)  # (n_pts * n_pts)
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
            ax[0, 0].plot(pred_norm_d2, dummy_grid, c="g")
            ax[0, 0].invert_xaxis()
            ax[1, 1].plot(dummy_grid, pred_norm_d1, c="g")
            ax[1, 1].invert_yaxis()
            ax[0, 0].axhline(theta[i][1], c="r")
            ax[1, 1].axvline(theta[i][0], c="r")
            ax[0, 1].axhline(theta[i][1], c="r")
            ax[0, 1].axvline(theta[i][0], c="r")
            ax[1, 0].remove()
            
            ax[0, 2].pcolormesh(X, Y, true_norm_d)
            ax[0, 3].plot(true_norm_d2, dummy_grid, c="b")
            ax[1, 2].plot(dummy_grid, true_norm_d1, c="b")
            ax[1, 2].invert_yaxis()
            ax[1, 3].remove()
            
            log_writer.add_figure(f"val/obs_{i:02d}_density_fig", fig, global_step=global_step)
            plt.close(fig)
                
    for k, v in kl_div_dict.items():
        log_writer.add_scalar(f"val/avg_{k}", sum(v).item() / len(v), global_step=global_step)

def val_step(tr_dict, method, batch_size, seed, log_writer, global_step):
    if method == "adaptive":
        adaptive_val_step(tr_dict, batch_size, seed, log_writer, global_step)
    elif method == "mdn":
        mdn_val_step(tr_dict, batch_size, seed, log_writer, global_step)
    else:
        raise NotImplementedError()
