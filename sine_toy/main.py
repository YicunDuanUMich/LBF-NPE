import functools
import sys

import einops
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.interpolate import BSpline
from torch.distributions import (
    LogisticNormal,
    MultivariateNormal,
    Normal,
    RelaxedOneHotCategorical,
)
from torch.distributions.multinomial import Multinomial

sys.path.append("../../")
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import optax
from network import MLP, DeepDenseResidualNN, DenseResidualNN, UNet
from scipy.interpolate import BSpline as ScipyBSpline

from splinex.splinex import BSpline, DeclanBSpline
from splinex.splinex.utils import clamp_ctrls, compute_knots


def generate(batch_size, sigma=0.1, theta_min=0.0, theta_max=2 * math.pi, device="cpu"):
    theta = (
        torch.rand(batch_size) * (theta_max - theta_min) + theta_min
    )  # Shape: [batch_size]
    epsilon = torch.randn(batch_size) * sigma  # Shape: [batch_size]
    y = torch.sin(2 * theta) + epsilon  # Shape: [batch_size]
    return jnp.array(theta).reshape(-1, 1), jnp.array(y).reshape(-1, 1)


def exact_posterior(theta_grid, y, sigma=0.1):
    """
    The posterior is proportional to the likelihood.
    """
    likelihood = jnp.exp(-0.5 * (y - jnp.sin(2 * theta_grid)) ** 2 / sigma**2)
    posterior = likelihood / jnp.sum(likelihood, axis=0)
    return posterior


def plot_point(i, true_theta, true_y, my_spline, model, sigma=0.1):
    theta_grid = my_spline.t_values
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
    plt.savefig("post_plot_{}.png".format(i))
    # plt.plot(my_spline.t_values, exped[:,i])
    # plt.axvline(theta[i], c='r')


@eqx.filter_jit
def one_hot_nearest_index(grid: jnp.ndarray, values: jnp.ndarray) -> jnp.ndarray:
    diff = jnp.abs(grid[:, None] - values[None, :])  # (len(grid), len(values))
    closest_indices = jnp.argmin(diff, axis=0)  # Shape: (len(values),)
    one_hot = jax.nn.one_hot(
        closest_indices, grid.shape[0]
    )  # Shape: (len(values), len(grid))
    return one_hot


@eqx.filter_jit
def vmap_gradient_computation(model, theta, y, my_spline):
    coeffs = jax.vmap(model)(y)
    spline_curve_vals, _, _ = my_spline(coeffs.T)
    exped = jnp.exp(spline_curve_vals)

    integrals = jax.numpy.trapezoid(exped, my_spline.t_values, axis=0)

    one_hotted = one_hot_nearest_index(my_spline.t_values, theta.reshape(-1))
    nums = jnp.diag(jnp.matmul(one_hotted, spline_curve_vals))
    return (-1 * nums + jnp.log(integrals)).mean()


@eqx.filter_jit
def make_step(model, theta, y, my_spline, optimizer, opt_state):
    loss_value, grads = eqx.filter_value_and_grad(vmap_gradient_computation)(
        model, theta, y, my_spline
    )
    updates, opt_state = optimizer.update(
        grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss_value


# @hydra.main(version_base=None, config_path="conf", config_name="mnist")
def main():
    seed = 123
    device = "cuda"
    key = jr.key(seed)
    key, model_key = jax.random.split(key)

    min_val = 0.0
    max_val = 2 * math.pi
    nknots = 10
    degree = 3
    n_grid_points = 100

    layers = [1, 128, 128, nknots]
    model = MLP(layers, model_key)

    my_spline = DeclanBSpline(
        min_val=min_val,
        max_val=max_val,
        nknots=nknots,
        n_grid_points=n_grid_points,
        degree=degree,
    )
    optimizer = optax.adabelief(1e-3)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    losses = []
    for i in range(100000):
        theta, y = generate(32)
        model, opt_state, loss = make_step(
            model, theta, y, my_spline, optimizer, opt_state
        )
        losses.append(loss)

        if i % 500 == 0:
            print(f"Step {i}, Loss: {loss}")

    for j in range(10):
        plot_point(j, theta, y, my_spline, model)
        plt.show()


if __name__ == "__main__":
    main()
