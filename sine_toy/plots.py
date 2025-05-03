import math

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro.distributions as dist


def exact_posterior(theta_grid, y, sigma=0.1):
    """
    The posterior is proportional to the likelihood.
    """
    likelihood = jnp.exp(-0.5 * (y - jnp.sin(2 * theta_grid)) ** 2 / sigma**2)
    posterior = likelihood / jnp.sum(likelihood, axis=0)
    return posterior


def plot_point_spline(
    i,
    true_theta,
    true_y,
    my_spline,
    model,
    sigma=0.1,
    min_val=0.0,
    max_val=2 * math.pi,
    n_grid_points=100,
    logger_string="",
    **kwargs
):
    theta_grid = jnp.linspace(min_val, max_val, n_grid_points)
    posterior = exact_posterior(theta_grid, true_y[i], sigma)
    coeffs = jax.vmap(model)(true_y)
    spline_curve_vals, _, _ = my_spline(coeffs.T)
    exped = jnp.exp(spline_curve_vals)
    # integrals = jax.numpy.trapezoid(exped, my_spline.t_values, axis=0)
    # exped = exped / integrals
    exped = exped / exped.sum(axis=0)
    # i = 14
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    ax.plot(theta_grid, exped[:, i], label="Approximation", c="g")
    ax.plot(theta_grid, posterior, label="Exact", c="b")
    ax.axvline(true_theta[i], c="r")
    ax.legend()
    plt.savefig("figs/bspline_post_plot_{}_{}.png".format(i, logger_string))


def plot_point_mdn(
    i,
    true_theta,
    true_y,
    my_spline,
    model,
    sigma=0.1,
    min_val=0.0,
    max_val=2 * math.pi,
    n_grid_points=100,
):
    theta_grid = jnp.linspace(min_val, max_val, n_grid_points)
    posterior = exact_posterior(theta_grid, true_y[i], sigma)
    params = jax.vmap(model)(true_y)
    n_comp = params.shape[-1] // 3
    mus = params[..., :n_comp]
    sigmas = jnp.exp(params[..., n_comp : 2 * n_comp])
    pis = jax.nn.softmax(params[..., 2 * n_comp :])

    mixing_dist = dist.Categorical(probs=pis)
    component_dist = dist.Normal(loc=mus, scale=sigmas)
    mixture = dist.MixtureSameFamily(mixing_dist, component_dist)
    lps = mixture.log_prob(theta_grid.reshape(-1, 1))
    mixture = jnp.exp(lps)[:, i]
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    ax.plot(theta_grid, mixture, label="Approximation", c="g")
    ax.plot(theta_grid, posterior, label="Exact", c="b")
    ax.axvline(true_theta[i], c="r")
    ax.legend()
    plt.savefig("figs/mdn_post_plot_{}.png".format(i))
