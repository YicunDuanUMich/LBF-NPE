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


def log_post(b, latent_grid):
    """vectorized version of the above in theta for fixed x"""

    r_vals = torch.sqrt(torch.sum(torch.square(latent_grid), dim=-1))
    angle = torch.atan2(latent_grid[:, 1], latent_grid[:, 0])
    theta_vals = angle + 2 * torch.pi * (angle < 0).float()
    b_hats = r_vals / (theta_vals)
    sigma = 1e-2
    res = D.Normal(b, sigma).log_prob(b_hats)
    return res


def plot_point(
    i, theta, y, model, suff_model, breaks, n_grid_points, method, eval_pts, **kwargs
):
    n_pts = n_grid_points
    dummy_grid = jnp.linspace(-3, 3, n_pts)
    key = jax.random.PRNGKey(479853)
    # Compute the integral first
    # eval_pts = einops.repeat(eval_pts, "b d -> b 1 r d", r=2)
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

    densities = exped[i]
    vals = torch.tensor(np.array(dummy_grid))
    X, Y = torch.meshgrid(vals, vals)
    Z = densities.reshape(X.shape)
    Z = Z / Z.sum()
    sigma = 0.01
    smoothed_image = gaussian_filter(Z, sigma=sigma)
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
    lps = log_post(torch.tensor(np.array(y[i][0])), eval_pts)
    X, Y = torch.meshgrid(vals, vals)
    Z = lps.view(X.shape)
    ax[0, 2].pcolormesh(X.numpy(), Y.numpy(), Z.exp().numpy())
    dim1_values = Z.exp().sum(dim=0) / Z.exp().sum()
    dim2_values = Z.exp().sum(dim=1) / Z.exp().sum()
    ax[0, 3].plot(dim1_values, dummy_grid, c="b")
    # ax[0,3].invert_xaxis()
    ax[1, 2].plot(dummy_grid, dim2_values, c="b")
    ax[1, 2].invert_yaxis()
    true_theta = theta
    ax[0, 3].axhline(true_theta[i][1], c="r")
    ax[1, 2].axvline(true_theta[i][0], c="r")
    ax[0, 2].axhline(true_theta[i][1], c="r")
    ax[0, 2].axvline(true_theta[i][0], c="r")

    ax[1, 3].remove()
    plt.savefig("figs/spiral_plot_{}.png".format(i))
    plt.show()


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
