import functools
import math
import sys

import einops
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributions as D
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
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import optax
from network import MLP, DeepDenseResidualNN, DenseResidualNN, UNet
from numpyro import distributions as dist
from scipy.interpolate import BSpline as ScipyBSpline

from splinex.splinex import BSpline, DeclanBSpline
from splinex.splinex.utils import clamp_ctrls, compute_knots


def get_p(r, a):
    one = r * torch.cos(a) + 0.25
    two = r * torch.sin(a)
    return torch.stack([one, two])


def get_x(r, a, theta):
    p_val = get_p(r, a)
    new1 = -1 * torch.sum(theta, -1).abs() / math.sqrt(2)
    new2 = (-1 * theta[..., 0] + theta[..., 1]) / math.sqrt(2)
    new = torch.stack([new1, new2])
    return (p_val + new).T


def generate_data(n_pts, return_theta=False):
    prior = D.Uniform(torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 1.0]))
    a_dist = D.Uniform(-math.pi / 2, math.pi / 2)
    r_dist = D.Normal(0.1, 0.01)

    theta, a, r = (
        prior.sample((n_pts,)),
        a_dist.sample((n_pts,)),
        r_dist.sample((n_pts,)),
    )
    x = get_x(r, a, theta)
    if return_theta:
        return theta, x
    else:
        return x


def generate_data_favi(n_pts, return_theta=False, **kwargs):
    kwargs["device"] = "cpu"
    prior = D.Uniform(torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 1.0]))
    a_dist = D.Uniform(-math.pi / 2, math.pi / 2)
    r_dist = D.Normal(0.1, 0.01)

    theta, a, r = (
        prior.sample((n_pts,)),
        a_dist.sample((n_pts,)),
        r_dist.sample((n_pts,)),
    )
    x = get_x(r, a, theta)
    theta = theta.to(kwargs["device"])
    x = x.to(kwargs["device"])
    if return_theta:
        return jnp.array(theta), jnp.array(x)
    else:
        return x


@eqx.filter_jit
def one_hot_nearest_index(grid: jnp.ndarray, values: jnp.ndarray) -> jnp.ndarray:
    diff = jnp.abs(grid[:, None] - values[None, :])  # (len(grid), len(values))
    closest_indices = jnp.argmin(diff, axis=0)  # Shape: (len(values),)
    one_hot = jax.nn.one_hot(
        closest_indices, grid.shape[0]
    )  # Shape: (len(values), len(grid))
    return one_hot


@eqx.filter_jit
def vmap_gradient_computation1(model, theta, y, my_spline):
    coeffs = jax.vmap(model)(y)
    spline_curve_vals, _, _ = my_spline(coeffs.T)
    exped = jnp.exp(spline_curve_vals)

    integrals = jax.numpy.trapezoid(exped, my_spline.t_values, axis=0)

    one_hotted = one_hot_nearest_index(my_spline.t_values, theta[:, 0].reshape(-1))
    nums = jnp.diag(jnp.matmul(one_hotted, spline_curve_vals))
    return (-1 * nums + jnp.log(integrals)).mean()


@eqx.filter_jit
def vmap_gradient_computation2(model, theta, y, my_spline):
    coeffs = jax.vmap(model)(y)
    spline_curve_vals, _, _ = my_spline(coeffs.T)
    exped = jnp.exp(spline_curve_vals)

    integrals = jax.numpy.trapezoid(exped, my_spline.t_values, axis=0)

    one_hotted = one_hot_nearest_index(my_spline.t_values, theta[:, 1].reshape(-1))
    nums = jnp.diag(jnp.matmul(one_hotted, spline_curve_vals))
    return (-1 * nums + jnp.log(integrals)).mean()


@eqx.filter_jit
def vmap_gradient_computation1_mdn(model, theta, y, my_spline):
    params = jax.vmap(model)(y)
    n_comp = params.shape[-1] // 3
    mus = params[..., :n_comp]
    sigmas = jnp.exp(params[..., n_comp : 2 * n_comp])
    pis = jax.nn.softmax(params[..., 2 * n_comp :])

    mixing_dist = dist.Categorical(probs=pis)
    component_dist = dist.Normal(loc=mus, scale=sigmas)
    mixture = dist.MixtureSameFamily(mixing_dist, component_dist)
    eval_pts = theta[:, 0].reshape(-1)
    # jax.debug.breakpoint()
    return -1 * mixture.log_prob(eval_pts).mean()


@eqx.filter_jit
def vmap_gradient_computation2_mdn(model, theta, y, my_spline):
    params = jax.vmap(model)(y)
    n_comp = params.shape[-1] // 3
    mus = params[..., :n_comp]
    sigmas = jnp.exp(params[..., n_comp : 2 * n_comp])
    pis = jax.nn.softmax(params[..., 2 * n_comp :])

    mixing_dist = dist.Categorical(probs=pis)
    component_dist = dist.Normal(loc=mus, scale=sigmas)
    mixture = dist.MixtureSameFamily(mixing_dist, component_dist)
    eval_pts = theta[:, 1].reshape(-1)
    # jax.debug.breakpoint()
    return -1 * mixture.log_prob(eval_pts).mean()


@eqx.filter_jit
def make_step(
    model1,
    model2,
    theta,
    y,
    my_spline,
    optimizer1,
    opt_state1,
    optimizer2,
    opt_state2,
    method="bspline",
):
    if method == "bspline":
        loss_value1, grads1 = eqx.filter_value_and_grad(vmap_gradient_computation1)(
            model1, theta, y, my_spline
        )

        loss_value2, grads2 = eqx.filter_value_and_grad(vmap_gradient_computation2)(
            model2, theta, y, my_spline
        )
    elif method == "mdn":
        loss_value1, grads1 = eqx.filter_value_and_grad(vmap_gradient_computation1_mdn)(
            model1, theta, y, my_spline
        )

        loss_value2, grads2 = eqx.filter_value_and_grad(vmap_gradient_computation2_mdn)(
            model2, theta, y, my_spline
        )

    updates1, opt_state1 = optimizer1.update(
        grads1, opt_state1, eqx.filter(model1, eqx.is_array)
    )
    model1 = eqx.apply_updates(model1, updates1)

    updates2, opt_state2 = optimizer2.update(
        grads2, opt_state2, eqx.filter(model2, eqx.is_array)
    )
    model2 = eqx.apply_updates(model2, updates2)
    return model1, model2, opt_state1, opt_state2, loss_value1, loss_value2


def step_method(
    key,
    model_dim1,
    model_dim2,
    my_spline,
    optimizer_dim1,
    opt_state_dim1,
    optimizer_dim2,
    opt_state_dim2,
    method,
):
    theta, y = generate_data_favi(32, True)
    # jax.debug.breakpoint()
    model_dim1, model_dim2, opt_state_dim1, opt_state_dim2, loss1, loss2 = make_step(
        model_dim1,
        model_dim2,
        theta,
        y,
        my_spline,
        optimizer_dim1,
        opt_state_dim1,
        optimizer_dim2,
        opt_state_dim2,
        method,
    )
    key = jr.split(key)[0]
    return (
        key,
        model_dim1,
        model_dim2,
        my_spline,
        optimizer_dim1,
        opt_state_dim1,
        optimizer_dim2,
        opt_state_dim2,
        loss1,
        loss2,
        theta,
        y,
    )


def setup(cfg):
    seed = cfg.seed
    device = cfg.device
    key = jr.key(seed)
    key, model1_key, model2_key = jax.random.split(key, 3)

    min_val = cfg.min_val
    max_val = cfg.max_val
    nknots = cfg.nknots
    degree = cfg.degree
    n_grid_points = cfg.n_grid_points
    method = cfg.method

    if method == "bspline":
        layers = [2, 512, 512, 512, nknots]
        model_dim1 = MLP(layers, model1_key)
        model_dim2 = MLP(layers, model2_key)

        my_spline = DeclanBSpline(
            min_val=min_val,
            max_val=max_val,
            nknots=nknots,
            n_grid_points=n_grid_points,
            degree=degree,
        )

    elif method == "mdn":
        layers = [2, 512, 512, 512, 3 * 2]
        model_dim1 = MLP(layers, model1_key)
        model_dim2 = MLP(layers, model2_key)

        my_spline = DeclanBSpline(
            min_val=min_val,
            max_val=max_val,
            nknots=nknots,
            n_grid_points=n_grid_points,
            degree=degree,
        )
    else:
        raise ValueError

    optimizer_dim1 = optax.adabelief(1e-3)
    opt_state_dim1 = optimizer_dim1.init(eqx.filter(model_dim1, eqx.is_inexact_array))
    optimizer_dim2 = optax.adabelief(1e-3)
    opt_state_dim2 = optimizer_dim2.init(eqx.filter(model_dim2, eqx.is_inexact_array))

    if method == "bspline":
        step_fn = partial(step_method, method="bspline")
    elif method == "mdn":
        step_fn = partial(step_method, method="mdn")

    kwargs = {
        "min_val": min_val,
        "max_val": max_val,
        "n_grid_points": n_grid_points,
        "method": method,
    }
    return (
        step_fn,
        key,
        model_dim1,
        model_dim2,
        my_spline,
        optimizer_dim1,
        opt_state_dim1,
        optimizer_dim2,
        opt_state_dim2,
        device,
        kwargs,
    )
