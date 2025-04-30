import functools
import math

import einops
import jax
import jax.numpy as jnp
import jaxwt
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributions as D
from numpyro import distributions as dist
from scipy.ndimage import gaussian_filter
from setup import chunk_array


def log_post(x, theta):
    """vectorized version of the above in theta for fixed x"""
    assert (
        theta.shape[1] == 2
    ), "not yet implemented for evaluation on multiple points at once"
    squared = torch.abs(theta[:, 0] - theta[:, 1])
    sigma = 0.1
    res = D.Normal(x, sigma).log_prob(squared)
    return res


def plot_point(
    theta, y, model, suff_model, key, breaks, n_grid_points, method, eval_pts, **kwargs
):
    n_pts = n_grid_points
    dummy_grid = jnp.linspace(-1, 1, n_pts)
    vals = torch.tensor(np.array(dummy_grid))
    all_vals = torch.cartesian_prod(vals, vals)
    all_vals = jnp.array(all_vals.numpy())
    logger_string = kwargs["logger_string"]
    if method == "adaptive":
        eval_pts = all_vals
        to_vmap = functools.partial(suff_model.__call__, key=key)
        bvec = jax.vmap(to_vmap)(eval_pts)
        # bvec = jnp.clip(bvec, min=0.0, max=1e4)
        to_vmap2 = functools.partial(model.__call__, key=key)
        coeffs = jax.vmap(to_vmap2)(y)
        dotted = coeffs @ bvec.T
        dotted = jnp.clip(dotted, min=-10.0, max=10.0)
        exped = jnp.exp(dotted)
        exped = einops.rearrange(
            exped, "b (dim1 dim2) -> b dim1 dim2", dim1=n_pts, dim2=n_pts
        )
    elif method == "mdn":
        to_vmap = functools.partial(model.__call__, key=key)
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
        eval_pts = all_vals
        eval_pts = einops.repeat(
            eval_pts, "n_pts dim -> n_pts b dim", b=params.shape[0]
        )
        lps = mixture.log_prob(eval_pts)
        exped = jnp.exp(lps)
        exped = einops.rearrange(
            exped, "(n_pts1 n_pts2) b -> b n_pts1 n_pts2", n_pts1=n_pts, n_pts2=n_pts
        )

    for i in range(exped.shape[0]):
        densities = exped[i]
        X, Y = torch.meshgrid(vals, vals)
        Z = densities.reshape(X.shape)
        Z = Z / Z.sum()
        sigma = 0.01
        smoothed_image = gaussian_filter(Z, sigma=sigma)

        # Plot with marginals
        fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
        ax[0, 1].pcolormesh(X.cpu().numpy(), Y.cpu().numpy(), smoothed_image)

        e1 = densities.sum(-1)
        e2 = densities.sum(-2)
        ax[0, 0].plot(e2, dummy_grid, c="g")
        ax[0, 0].invert_xaxis()
        ax[1, 1].plot(dummy_grid, e1, c="g")
        ax[1, 1].invert_yaxis()
        ax[0, 0].axhline(theta[i][1], c="r")
        ax[1, 1].axvline(theta[i][0], c="r")
        ax[0, 1].axhline(theta[i][1], c="r")
        ax[0, 1].axvline(theta[i][0], c="r")
        ax[1, 0].remove()

        eval_pts = torch.cartesian_prod(vals, vals)
        lps = log_post(torch.tensor(np.array(y[i])), eval_pts)
        X, Y = torch.meshgrid(vals, vals)
        Z = lps.view(X.shape)
        ax[0, 2].pcolormesh(X.numpy(), Y.numpy(), Z.exp().numpy())
        dim1_values = Z.exp().sum(dim=0) / Z.exp().sum()
        dim2_values = Z.exp().sum(dim=1) / Z.exp().sum()
        ax[0, 3].plot(dim1_values, dummy_grid, c="b")
        # ax[0,3].invert_xaxis()
        ax[1, 2].plot(dummy_grid, dim2_values, c="b")
        ax[1, 2].invert_yaxis()
        # ax[0,3].axhline(true_theta[i][1], c='r')
        # ax[1,2].axvline(true_theta[i][0], c='r')
        # ax[0,2].axhline(true_theta[i][1], c='r')
        # ax[0,2].axvline(true_theta[i][0], c='r')

        ax[1, 3].remove()
        plt.savefig("figs/bands_{}_plot_{}_marginals.png".format(logger_string, i))

        # Plot without marginals
        fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(20, 10))
        ax[0].pcolormesh(X.cpu().numpy(), Y.cpu().numpy(), smoothed_image)

        eval_pts = torch.cartesian_prod(vals, vals)
        lps = log_post(torch.tensor(np.array(y[i])), eval_pts)
        X, Y = torch.meshgrid(vals, vals)
        Z = lps.view(X.shape)
        ax[1].pcolormesh(X.numpy(), Y.numpy(), Z.exp().numpy())

        ax[0].set_xticks([])
        ax[0].set_yticks([])
        ax[1].set_xticks([])
        ax[1].set_yticks([])
        plt.savefig(
            "figs/bands_{}_plot_{}.png".format(logger_string, i), bbox_inches="tight"
        )


#     n_pts = n_grid_points
#     dummy_grid = jnp.linspace(-1, 1, n_pts)

#     # Compute the integral first
#     eval_pts = einops.repeat(eval_pts, "b d -> b 1 r d", r=2)
#     bvec = jax.vmap(suff_model)(eval_pts)
#     # bvec = jnp.clip(bvec, min=0.0, max=1e4)
#     coeffs = jax.vmap(model)(y)
#     dotted = coeffs @ bvec.T
#     dotted = jnp.clip(dotted, min=-10.0, max=10.0)
#     exped = jnp.exp(dotted)
#     exped = einops.rearrange(
#         exped, "b (dim1 dim2) -> b dim1 dim2", dim1=n_pts, dim2=n_pts
#     )

#     densities = exped[i]
#     vals = torch.tensor(np.array(dummy_grid))
#     X, Y = torch.meshgrid(vals, vals)
#     Z = densities.reshape(X.shape)
#     Z = Z / Z.sum()
#     sigma = 0.01
#     smoothed_image = gaussian_filter(Z, sigma=sigma)
#     fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
#     ax[0, 1].pcolormesh(X.cpu().numpy(), Y.cpu().numpy(), smoothed_image)

#     e1 = densities.sum(-1)
#     e2 = densities.sum(-2)
#     ax[0, 0].plot(e2, dummy_grid, c="g")
#     ax[0, 0].invert_xaxis()
#     ax[1, 1].plot(dummy_grid, e1, c="g")
#     ax[1, 1].invert_yaxis()
#     ax[0, 0].axhline(theta[i][1], c="r")
#     ax[1, 1].axvline(theta[i][0], c="r")
#     ax[0, 1].axhline(theta[i][1], c="r")
#     ax[0, 1].axvline(theta[i][0], c="r")
#     ax[1, 0].remove()

#     eval_pts = torch.cartesian_prod(vals, vals)
#     lps = log_post(torch.tensor(np.array(y[i][0][0][0])), eval_pts)
#     X, Y = torch.meshgrid(vals, vals)
#     Z = lps.view(X.shape)
#     ax[0, 2].pcolormesh(X.numpy(), Y.numpy(), Z.exp().numpy())
#     dim1_values = Z.exp().sum(dim=0) / Z.exp().sum()
#     dim2_values = Z.exp().sum(dim=1) / Z.exp().sum()
#     ax[0, 3].plot(dim1_values, dummy_grid, c="b")
#     # ax[0,3].invert_xaxis()
#     ax[1, 2].plot(dummy_grid, dim2_values, c="b")
#     ax[1, 2].invert_yaxis()
#     # ax[0,3].axhline(true_theta[i][1], c='r')
#     # ax[1,2].axvline(true_theta[i][0], c='r')
#     # ax[0,2].axhline(true_theta[i][1], c='r')
#     # ax[0,2].axvline(true_theta[i][0], c='r')

#     ax[1, 3].remove()
#     plt.savefig("figs/two_moons2d_plot_{}.png".format(i))
#     plt.show()


# from scipy.ndimage import zoom


# def plot_point_smooth(i, theta, y, model, breaks, n_grid_points, **kwargs):
#     n_pts = n_grid_points
#     dummy_grid = jnp.linspace(-1, 1, n_pts)
#     vals = torch.tensor(np.array(dummy_grid))
#     all_vals = torch.cartesian_prod(vals, vals)
#     all_vals = jnp.array(all_vals.numpy())
#     coeffs = jax.vmap(model)(y)
#     split = chunk_array(coeffs, breaks)
#     recon = jaxwt.waverec2(split, "db1")
#     exped = jnp.exp(recon)

#     densities = exped[i]
#     vals_fine = torch.tensor(np.array(jnp.linspace(-1, 1, 100)))
#     X, Y = torch.meshgrid(vals, vals)
#     Xfine, Yfine = torch.meshgrid(vals_fine, vals_fine)
#     Z = densities.reshape(X.shape)
#     Z = Z / Z.sum()
#     Z = np.array(Z)

#     # Z_fine = zoom(Z, (5, 5), order=3)
#     # Z_fine = Z
#     sigma = 1
#     smoothed_image = gaussian_filter(Z, sigma=sigma)
#     fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
#     ax[0, 1].pcolormesh(Xfine.cpu().numpy(), Yfine.cpu().numpy(), Z_fine)

#     e1 = exped[i].sum(-1)
#     e2 = exped[i].sum(-2)
#     ax[0, 0].plot(e2, dummy_grid, c="g")
#     ax[0, 0].invert_xaxis()
#     ax[1, 1].plot(dummy_grid, e1, c="g")
#     ax[1, 1].invert_yaxis()
#     ax[0, 0].axhline(theta[i][1], c="r")
#     ax[1, 1].axvline(theta[i][0], c="r")
#     ax[0, 1].axhline(theta[i][1], c="r")
#     ax[0, 1].axvline(theta[i][0], c="r")
#     ax[1, 0].remove()

#     eval_pts = torch.cartesian_prod(vals, vals)
#     lps = log_post(torch.tensor(np.array(y[i][0][0])), eval_pts)
#     Z = lps.view(Xfine.shape)
#     ax[0, 2].pcolormesh(Xfine.numpy(), Yfine.numpy(), Z.exp().numpy())
#     dim1_values = Z.exp().sum(dim=0) / Z.exp().sum()
#     dim2_values = Z.exp().sum(dim=1) / Z.exp().sum()
#     ax[0, 3].plot(dim1_values, vals_fine, c="b")
#     # ax[0,3].invert_xaxis()
#     ax[1, 2].plot(vals_fine, dim2_values, c="b")
#     ax[1, 2].invert_yaxis()
#     # ax[0,3].axhline(true_theta[i][1], c='r')
#     # ax[1,2].axvline(true_theta[i][0], c='r')
#     # ax[0,2].axhline(true_theta[i][1], c='r')
#     # ax[0,2].axvline(true_theta[i][0], c='r')

#     ax[1, 3].remove()
#     plt.savefig("sigs/two_moons2d_dense_plot_{}.png".format(i))
#     plt.show()
