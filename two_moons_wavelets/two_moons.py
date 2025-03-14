import math

import jaxwt
import torch
import torch.distributions as D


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
import itertools
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jaxwt
import matplotlib.pyplot as plt
import optax
from network import MLP, DeepDenseResidualNN, DenseResidualNN, UNet
from pywt import wavedec, waverec

n_pts = 100
dummy_grid = jnp.linspace(-1, 1, n_pts)
dummy_coeffs = wavedec(np.arange(n_pts), "db1", level=3)
dummy_shapes = [coeff.shape[0] for coeff in dummy_coeffs]

total = sum(dummy_shapes)
breaks = itertools.accumulate(dummy_shapes)

batch_size = 32
key = jax.random.PRNGKey(0)
test = [
    jax.random.uniform(shape=(batch_size, shape), key=key) for shape in dummy_shapes
]
out = jaxwt.waverec(test, "db1")


@eqx.filter_jit
def chunk_array(arr):
    # Compute the split indices along the last axis
    # sizes = jnp.array([4, 4, 7, 13, 25, 50])
    # indices = jnp.cumsum(sizes)[:-1]
    # indices = indices.astype(int)
    # Split the array using the computed indices
    return jnp.split(arr, [13, 26, 51], axis=-1)


# # Example usage
# arr = jnp.ones((32, 103))  # Example array of shape (32, 103)
# sizes = [30, 30, 43]  # Example chunk sizes


@eqx.filter_jit
def one_hot_nearest_index(grid: jnp.ndarray, values: jnp.ndarray) -> jnp.ndarray:
    diff = jnp.abs(grid[:, None] - values[None, :])  # (len(grid), len(values))
    closest_indices = jnp.argmin(diff, axis=0)  # Shape: (len(values),)
    one_hot = jax.nn.one_hot(
        closest_indices, grid.shape[0]
    )  # Shape: (len(values), len(grid))
    return one_hot


@eqx.filter_jit
def vmap_gradient_computation1(model, theta, y):
    n_pts = 100
    dummy_grid = jnp.linspace(-1, 1, n_pts)
    coeffs = jax.vmap(model)(y)
    split = chunk_array(coeffs)
    recon = jaxwt.waverec(split, "db1")
    exped = jnp.exp(recon)
    integrals = jax.numpy.trapezoid(exped, dummy_grid, axis=-1)

    one_hotted = one_hot_nearest_index(dummy_grid, theta[:, 0].reshape(-1))
    nums = jnp.diag(jnp.matmul(one_hotted, recon.T))
    return (-1 * nums + jnp.log(integrals)).mean()


@eqx.filter_jit
def vmap_gradient_computation2(model, theta, y):
    n_pts = 100
    dummy_grid = jnp.linspace(-1, 1, n_pts)
    coeffs = jax.vmap(model)(y)
    split = chunk_array(coeffs)
    recon = jaxwt.waverec(split, "db1")
    exped = jnp.exp(recon)
    integrals = jax.numpy.trapezoid(exped, dummy_grid, axis=-1)

    one_hotted = one_hot_nearest_index(dummy_grid, theta[:, 1].reshape(-1))
    nums = jnp.diag(jnp.matmul(one_hotted, recon.T))
    return (-1 * nums + jnp.log(integrals)).mean()


@eqx.filter_jit
def make_step(model1, model2, theta, y, optimizer1, opt_state1, optimizer2, opt_state2):
    loss_value1, grads1 = eqx.filter_value_and_grad(vmap_gradient_computation1)(
        model1, theta, y
    )

    loss_value2, grads2 = eqx.filter_value_and_grad(vmap_gradient_computation2)(
        model2, theta, y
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


# @hydra.main(version_base=None, config_path="conf", config_name="mnist")
def main():
    # with initialize(version_base=None, config_path="conf"):
    #     cfg = compose(config_name="mnist")
    seed = 123
    device = "cuda"
    # os.environ["CUDA_VISIBLE_DEVICES"] = str("7")  # comment this out if on CPU

    key = jr.key(seed)
    key, model1_key, model2_key = jax.random.split(key, 3)

    # min_val = -1.0
    # max_val = 1.0
    nknots = 101
    # degree = 3
    n_grid_points = 200

    layers = [2, 512, 512, 512, nknots]
    model_dim1 = MLP(layers, model1_key)
    model_dim2 = MLP(layers, model2_key)

    optimizer_dim1 = optax.adabelief(1e-3)
    opt_state_dim1 = optimizer_dim1.init(eqx.filter(model_dim1, eqx.is_inexact_array))
    optimizer_dim2 = optax.adabelief(1e-3)
    opt_state_dim2 = optimizer_dim2.init(eqx.filter(model_dim2, eqx.is_inexact_array))

    losses1 = []
    losses2 = []
    for i in range(100000):
        theta, y = generate_data_favi(32, True)
        model_dim1, model_dim2, opt_state_dim1, opt_state_dim2, loss1, loss2 = (
            make_step(
                model_dim1,
                model_dim2,
                theta,
                y,
                optimizer_dim1,
                opt_state_dim1,
                optimizer_dim2,
                opt_state_dim2,
            )
        )
        losses1.append(loss1)
        losses2.append(loss2)

        if i % 500 == 0:
            print(f"Step {i}, Loss: {loss1+loss2}")

    for j in range(10):
        plot_point(j, theta, y, model_dim1, model_dim2)
        plt.show()

    # # Example
    n_pts = 100
    dummy_grid = jnp.linspace(-1, 1, n_pts)
    coeffs = jax.vmap(model_dim1)(y)
    split = chunk_array(coeffs)
    recon = jaxwt.waverec(split, "db1")
    exped = jnp.exp(recon)
    i = 19
    plt.plot(jnp.linspace(-1, 1, n_pts), exped[i, :])
    plt.axvline(theta[i][0], c="r")

    # vals = torch.tensor(np.array(my_spline.t_values))
    # coeffs1 = jax.vmap(model_dim1)(y)
    # spline_curve_vals1, _, _ = my_spline(coeffs1.T)
    # exped1 = jnp.exp(spline_curve_vals1)
    # coeffs2 = jax.vmap(model_dim2)(y)
    # spline_curve_vals2, _, _ = my_spline(coeffs2.T)
    # exped2 = jnp.exp(spline_curve_vals2)
    # i = 9
    # e1 = exped1[:,i]
    # e2 = exped2[:,i]

    # e1r = einops.repeat(e1, 'k1 -> (k1 k2)', k2=200)
    # e2r = einops.repeat(e2, 'k1 -> (k2 k1)', k2=200)
    # densities = jnp.multiply(e1r, e2r) # jnp.stack([e1r, e2r], axis=-1)
    # X, Y = torch.meshgrid(vals, vals)
    # Z = densities.reshape(X.shape)
    # fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(20,10))
    # ax[0].pcolormesh(
    #     X.cpu().numpy(), Y.cpu().numpy(), Z
    # )

    # eval_pts = torch.cartesian_prod(vals, vals)
    # lps = log_post(torch.tensor(np.array(y[i])), eval_pts)
    # X, Y = torch.meshgrid(vals, vals)
    # Z = lps.view(X.shape)
    # ax[1].pcolormesh(
    #     X.numpy(), Y.numpy(), Z.exp().numpy(), vmax=50.0
    # )
    # plt.show()
    # fig, ax = plt.subplots()
    # vals = torch.tensor(np.array(my_spline.t_values))
    # eval_pts = torch.cartesian_prod(vals, vals)

    # X, Y = torch.meshgrid(vals, vals)
    # Z = lps.view(X.shape)
    # row, col = j // ncol, j % ncol
    # ax[row, col].pcolormesh(
    #     X.cpu().numpy(), Y.cpu().numpy(), Z.cpu().exp().numpy()
    # )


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


def plot_point(i, true_theta, true_x, model_dim1, model_dim2):
    n_pts = 100
    dummy_grid = jnp.linspace(-1, 1, n_pts)
    vals = torch.tensor(np.array(dummy_grid))
    coeffs1 = jax.vmap(model_dim1)(true_x)
    split1 = chunk_array(coeffs1)
    recon1 = jaxwt.waverec(split1, "db1")
    exped1 = jnp.exp(recon1)
    coeffs2 = jax.vmap(model_dim2)(true_x)
    split2 = chunk_array(coeffs2)
    recon2 = jaxwt.waverec(split2, "db1")
    exped2 = jnp.exp(recon2)

    e1 = exped1[i, :] / exped1[i, :].sum()
    e2 = exped2[i, :] / exped2[i, :].sum()
    e1r = einops.repeat(e1, "k1 -> (k1 k2)", k2=100)
    e2r = einops.repeat(e2, "k1 -> (k2 k1)", k2=100)
    densities = jnp.multiply(e1r, e2r)  # jnp.stack([e1r, e2r], axis=-1)
    X, Y = torch.meshgrid(vals, vals)
    Z = densities.reshape(X.shape)
    Z = Z / Z.sum()
    fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
    ax[0, 1].pcolormesh(X.cpu().numpy(), Y.cpu().numpy(), Z)
    ax[0, 0].plot(e2, dummy_grid, c="g")
    ax[0, 0].invert_xaxis()
    ax[1, 1].plot(dummy_grid, e1, c="g")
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
    ax[0, 3].plot(dim1_values, dummy_grid, c="b")
    # ax[0,3].invert_xaxis()
    ax[1, 2].plot(dummy_grid, dim2_values, c="b")
    ax[1, 2].invert_yaxis()
    ax[0, 3].axhline(true_theta[i][1], c="r")
    ax[1, 2].axvline(true_theta[i][0], c="r")
    ax[0, 2].axhline(true_theta[i][1], c="r")
    ax[0, 2].axvline(true_theta[i][0], c="r")

    ax[1, 3].remove()
    plt.savefig("two_moons_plot_{}.png".format(i))
    plt.show()


if __name__ == "__main__":
    main()
