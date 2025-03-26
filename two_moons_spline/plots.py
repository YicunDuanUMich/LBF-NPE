import math

import einops
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributions as D
from numpyro import distributions as dist


def log_post(x, theta):
    """vectorized version of the above in theta for fixed x"""
    assert (
        theta.shape[1] == 2
    ), "not yet implemented for evaluation on multiple points at once"
    r_dist = r_dist = D.Normal(0.1, 0.01)
    new1 = -1 * torch.sum(theta, 1).abs() / math.sqrt(2)
    new2 = (-1 * theta[:, 0] + theta[:, 1]) / math.sqrt(2)
    new = torch.stack([new1, new2]).T
    p = x - new
    u = p[:, 0] - 0.25
    v = p[:, 1]
    r = torch.sqrt(u**2 + v**2)  # note the angle distribution is uniform
    to_adjust = r_dist.log_prob(r)
    adjusted = torch.where(u < 0.0, -torch.inf, to_adjust.double())
    return adjusted


def plot_point(i, true_theta, true_x, my_spline, model_dim1, model_dim2):
    vals = torch.tensor(np.array(my_spline.t_values))
    coeffs1 = jax.vmap(model_dim1)(true_x)
    spline_curve_vals1, _, _ = my_spline(coeffs1.T)
    exped1 = jnp.exp(spline_curve_vals1)
    coeffs2 = jax.vmap(model_dim2)(true_x)
    spline_curve_vals2, _, _ = my_spline(coeffs2.T)
    exped2 = jnp.exp(spline_curve_vals2)

    e1 = exped1[:, i] / exped1[:, i].sum()
    e2 = exped2[:, i] / exped2[:, i].sum()
    e1r = einops.repeat(e1, "k1 -> (k1 k2)", k2=200)
    e2r = einops.repeat(e2, "k1 -> (k2 k1)", k2=200)
    densities = jnp.multiply(e1r, e2r)  # jnp.stack([e1r, e2r], axis=-1)
    X, Y = torch.meshgrid(vals, vals)
    Z = densities.reshape(X.shape)
    Z = Z / Z.sum()
    fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
    ax[0, 1].pcolormesh(X.cpu().numpy(), Y.cpu().numpy(), Z)
    ax[0, 0].plot(e2, my_spline.t_values, c="g")
    ax[0, 0].invert_xaxis()
    ax[1, 1].plot(my_spline.t_values, e1, c="g")
    ax[1, 1].invert_yaxis()
    ax[0, 0].axhline(true_theta[i][1], c="r")
    ax[1, 1].axvline(true_theta[i][0], c="r")
    ax[0, 1].axhline(true_theta[i][1], c="r")
    ax[0, 1].axvline(true_theta[i][0], c="r")
    ax[1, 0].remove()

    eval_pts = torch.cartesian_prod(vals, vals)
    lps = log_post(torch.tensor(np.array(true_x[i])), eval_pts)
    X, Y = torch.meshgrid(vals, vals)
    Z = lps.view(X.shape)
    ax[0, 2].pcolormesh(X.numpy(), Y.numpy(), Z.exp().numpy(), vmax=50.0)
    dim1_values = Z.exp().sum(dim=0) / Z.exp().sum()
    dim2_values = Z.exp().sum(dim=1) / Z.exp().sum()
    ax[0, 3].plot(dim1_values, my_spline.t_values, c="b")
    # ax[0,3].invert_xaxis()
    ax[1, 2].plot(my_spline.t_values, dim2_values, c="b")
    ax[1, 2].invert_yaxis()
    ax[0, 3].axhline(true_theta[i][1], c="r")
    ax[1, 2].axvline(true_theta[i][0], c="r")
    ax[0, 2].axhline(true_theta[i][1], c="r")
    ax[0, 2].axvline(true_theta[i][0], c="r")

    ax[1, 3].remove()
    plt.savefig("two_moons_plot_{}.png".format(i))
    plt.show()


def plot_point_mdn(
    i,
    true_theta,
    true_x,
    my_spline,
    model_dim1,
    model_dim2,
    min_val,
    max_val,
    n_grid_points,
    **kwargs
):
    theta_grid = jnp.linspace(min_val, max_val, n_grid_points)
    params1 = jax.vmap(model_dim1)(true_x)
    params2 = jax.vmap(model_dim2)(true_x)
    n_comp = params1.shape[-1] // 3
    mus1 = params1[..., :n_comp]
    sigmas1 = jnp.exp(params1[..., n_comp : 2 * n_comp])
    pis1 = jax.nn.softmax(params1[..., 2 * n_comp :])

    mus2 = params2[..., :n_comp]
    sigmas2 = jnp.exp(params2[..., n_comp : 2 * n_comp])
    pis2 = jax.nn.softmax(params2[..., 2 * n_comp :])

    mixing_dist1 = dist.Categorical(probs=pis1)
    component_dist1 = dist.Normal(loc=mus1, scale=sigmas1)
    mixture1 = dist.MixtureSameFamily(mixing_dist1, component_dist1)
    lps1 = mixture1.log_prob(theta_grid.reshape(-1, 1))

    mixing_dist2 = dist.Categorical(probs=pis2)
    component_dist2 = dist.Normal(loc=mus2, scale=sigmas2)
    mixture2 = dist.MixtureSameFamily(mixing_dist2, component_dist2)
    lps2 = mixture2.log_prob(theta_grid.reshape(-1, 1))

    exped1 = jnp.exp(lps1)
    exped2 = jnp.exp(lps2)

    e1 = exped1[:, i] / exped1[:, i].sum()
    e2 = exped2[:, i] / exped2[:, i].sum()
    e1r = einops.repeat(e1, "k1 -> (k1 k2)", k2=200)
    e2r = einops.repeat(e2, "k1 -> (k2 k1)", k2=200)
    densities = jnp.multiply(e1r, e2r)  # jnp.stack([e1r, e2r], axis=-1)

    densities = torch.tensor(np.array(densities))
    vals = torch.tensor(np.array(theta_grid))
    X, Y = torch.meshgrid(vals, vals)
    Z = densities.reshape(X.shape)
    Z = Z / Z.sum()
    fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
    ax[0, 1].pcolormesh(X.cpu().numpy(), Y.cpu().numpy(), Z)
    ax[0, 0].plot(e2, my_spline.t_values, c="g")
    ax[0, 0].invert_xaxis()
    ax[1, 1].plot(my_spline.t_values, e1, c="g")
    ax[1, 1].invert_yaxis()
    ax[0, 0].axhline(true_theta[i][1], c="r")
    ax[1, 1].axvline(true_theta[i][0], c="r")
    ax[0, 1].axhline(true_theta[i][1], c="r")
    ax[0, 1].axvline(true_theta[i][0], c="r")
    ax[1, 0].remove()

    eval_pts = torch.cartesian_prod(vals, vals)
    lps = log_post(torch.tensor(np.array(true_x[i])), eval_pts)
    X, Y = torch.meshgrid(vals, vals)
    Z = lps.view(X.shape)
    ax[0, 2].pcolormesh(X.numpy(), Y.numpy(), Z.exp().numpy(), vmax=50.0)
    dim1_values = Z.exp().sum(dim=0) / Z.exp().sum()
    dim2_values = Z.exp().sum(dim=1) / Z.exp().sum()
    ax[0, 3].plot(dim1_values, my_spline.t_values, c="b")
    # ax[0,3].invert_xaxis()
    ax[1, 2].plot(my_spline.t_values, dim2_values, c="b")
    ax[1, 2].invert_yaxis()
    ax[0, 3].axhline(true_theta[i][1], c="r")
    ax[1, 2].axvline(true_theta[i][0], c="r")
    ax[0, 2].axhline(true_theta[i][1], c="r")
    ax[0, 2].axvline(true_theta[i][0], c="r")

    ax[1, 3].remove()
