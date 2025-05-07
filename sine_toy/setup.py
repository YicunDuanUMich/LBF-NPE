import math
import os
from functools import partial

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro.distributions as dist
import optax
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from network import MLP
from omegaconf import DictConfig, OmegaConf

from splinex.splinex import DeclanBSpline


def generate(
    key, batch_size, sigma=0.1, theta_min=0.0, theta_max=2 * math.pi, device="cpu"
):
    theta_key, epsilon_key = jr.split(key, 2)
    theta = jax.random.uniform(
        theta_key,
        shape=(batch_size,),
        minval=theta_min,
        maxval=theta_max,
        dtype=jnp.float32,
    )
    epsilon = (
        jax.random.normal(
            epsilon_key,
            shape=(batch_size,),
            dtype=jnp.float32,
        )
        * sigma
    )
    y = jnp.sin(2 * theta) + epsilon  # + epsilon
    return theta.reshape(-1, 1), y.reshape(-1, 1)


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
    spline_curve_vals = jnp.clip(spline_curve_vals, -20.0, 20.0)
    exped = jnp.exp(spline_curve_vals)

    integrals = jax.numpy.trapezoid(exped, my_spline.t_values, axis=0)

    one_hotted = one_hot_nearest_index(my_spline.t_values, theta.reshape(-1))
    nums = jnp.diag(jnp.matmul(one_hotted, spline_curve_vals))
    return (-1 * nums + jnp.log(integrals)).mean()


@eqx.filter_jit
def vmap_gradient_computation_mdn(model, theta, y, my_spline):
    params = jax.vmap(model)(y)
    n_comp = params.shape[-1] // 3
    mus = params[..., :n_comp]
    sigmas = jnp.exp(params[..., n_comp : 2 * n_comp])
    pis = jax.nn.softmax(params[..., 2 * n_comp :])
    # jax.debug.print("{}", mus)

    mixing_dist = dist.Categorical(probs=pis)
    component_dist = dist.Normal(loc=mus, scale=sigmas)
    mixture = dist.MixtureSameFamily(mixing_dist, component_dist)
    # jax.debug.breakpoint()
    return -1 * mixture.log_prob(theta.reshape(-1)).mean()


@eqx.filter_jit
def make_step(model, theta, y, my_spline, optimizer, opt_state, method="bspline"):
    if method == "bspline":
        loss_value, grads = eqx.filter_value_and_grad(vmap_gradient_computation)(
            model, theta, y, my_spline
        )
    elif method == "mdn":
        loss_value, grads = eqx.filter_value_and_grad(vmap_gradient_computation_mdn)(
            model, theta, y, my_spline
        )
    else:
        raise ValueError

    updates, opt_state = optimizer.update(
        grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss_value


def step_method(key, model, my_spline, optimizer, opt_state, device, method):
    theta, y = generate(key, 32)
    model, opt_state, loss = make_step(
        model, theta, y, my_spline, optimizer, opt_state, method
    )
    key = jr.split(key)[0]
    return key, model, my_spline, optimizer, opt_state, device, loss, theta, y


def setup(cfg: DictConfig):
    seed = cfg.seed
    device = cfg.device
    key = jr.key(seed)
    key, model_key = jax.random.split(key)
    method = cfg.method
    lr = cfg.lr
    min_val = 0.0
    max_val = 2 * math.pi
    n_grid_points = cfg.n_grid_points
    logger_string = cfg.logger_string
    log_dir = cfg.log_dir
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    if method == "bspline":
        nknots = cfg.n_knots
        degree = 3
        layers = [1, 128, 128, nknots]
        model = MLP(layers, model_key)

        my_spline = DeclanBSpline(
            min_val=min_val,
            max_val=max_val,
            nknots=nknots,
            n_grid_points=n_grid_points,
            degree=degree,
        )
    elif method == "mdn":
        ncomp = 5
        layers = [1, 128, 128, 3 * ncomp]
        model = MLP(layers, model_key)
        my_spline = None
    else:
        raise ValueError

    optimizer = optax.adabelief(lr)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    if method == "bspline":
        step_fn = partial(step_method, method="bspline")
    elif method == "mdn":
        step_fn = partial(step_method, method="mdn")

    kwargs = {
        "min_val": min_val,
        "max_val": max_val,
        "n_grid_points": n_grid_points,
        "method": method,
        "logger_string": logger_string,
        "log_dir": log_dir,
    }
    return step_fn, key, model, my_spline, optimizer, opt_state, device, kwargs
