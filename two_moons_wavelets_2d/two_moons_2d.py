import os

os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import functools
import math
import sys

import einops
import jax
import jax.numpy as jnp
import jaxwt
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
import itertools
import math
from math import prod

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import jax.random as jr
import jaxwt
import matplotlib.pyplot as plt
import optax
from hydra import compose, initialize
from network import MLP, UNet
from pywt import wavedec, waverec
from setup import setup


@hydra.main(version_base=None, config_path=".", config_name="two_moons_wavelet")
def main():
    with initialize(config_path="."):
        cfg = compose(config_name="two_moons_wavelet")

    out = setup(cfg)
    losses = []
    for i in range(100000):
        theta, y = generate_data_favi(32, True)
        model, opt_state, loss, key = make_step(
            model, theta, y, optimizer, opt_state, key
        )
        losses.append(loss)

        if i % 1 == 0:
            print(f"Step {i}, Loss: {loss}")

    for j in range(10):
        plot_point_smooth(j, theta, y, model)
        plt.show()

    # # Example
    # n_pts = 100
    # dummy_grid = jnp.linspace(-1, 1, n_pts)
    # coeffs = jax.vmap(model_dim1)(y)

    # split = chunk_array(coeffs)
    # recon = jaxwt.waverec(split, 'haar')
    # exped = jnp.exp(recon)
    # i = 19
    # plt.plot(jnp.linspace(-1, 1, n_pts), exped[i,:])
    # plt.axvline(theta[i][0], c='r')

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


from scipy.ndimage import gaussian_filter


def plot_point(i, theta, y, model):
    n_pts = 100
    dummy_grid = jnp.linspace(-1, 1, n_pts)
    vals = torch.tensor(np.array(dummy_grid))
    all_vals = torch.cartesian_prod(vals, vals)
    all_vals = jnp.array(all_vals.numpy())
    # to_vmap = functools.partial(model.__call__, key=key)
    # coeffs = jax.vmap(to_vmap)(y)
    coeffs = jax.vmap(model)(y)
    # coeffs = jax.vmap(model)(y)
    split = chunk_array(coeffs)
    recon = jaxwt.waverec2(split, "haar")
    exped = jnp.exp(recon)

    densities = exped[i]
    X, Y = torch.meshgrid(vals, vals)
    Z = densities.reshape(X.shape)
    Z = Z / Z.sum()
    sigma = 0.01
    smoothed_image = gaussian_filter(Z, sigma=sigma)
    fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
    ax[0, 1].pcolormesh(X.cpu().numpy(), Y.cpu().numpy(), smoothed_image)

    e1 = exped[i].sum(-1)
    e2 = exped[i].sum(-2)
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
    lps = log_post(torch.tensor(np.array(y[i][0][0])), eval_pts)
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
    plt.savefig("two_moons2d_plot_{}.png".format(i))
    plt.show()


from scipy.ndimage import zoom


def plot_point_smooth(i, theta, y, model):
    n_pts = 20
    dummy_grid = jnp.linspace(-1, 1, n_pts)
    vals = torch.tensor(np.array(dummy_grid))
    all_vals = torch.cartesian_prod(vals, vals)
    all_vals = jnp.array(all_vals.numpy())
    coeffs = jax.vmap(model)(y)
    split = chunk_array(coeffs)
    recon = jaxwt.waverec2(split, "db1")
    exped = jnp.exp(recon)

    densities = exped[i]
    vals_fine = torch.tensor(np.array(jnp.linspace(-1, 1, 100)))
    X, Y = torch.meshgrid(vals, vals)
    Xfine, Yfine = torch.meshgrid(vals_fine, vals_fine)
    Z = densities.reshape(X.shape)
    Z = Z / Z.sum()
    Z = np.array(Z)

    Z_fine = zoom(Z, (5, 5), order=3)
    # Z_fine = Z
    # sigma = 1
    # smoothed_image = gaussian_filter(Z_fine, sigma=sigma)
    fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
    ax[0, 1].pcolormesh(Xfine.cpu().numpy(), Yfine.cpu().numpy(), Z_fine)

    e1 = exped[i].sum(-1)
    e2 = exped[i].sum(-2)
    ax[0, 0].plot(e2, dummy_grid, c="g")
    ax[0, 0].invert_xaxis()
    ax[1, 1].plot(dummy_grid, e1, c="g")
    ax[1, 1].invert_yaxis()
    ax[0, 0].axhline(theta[i][1], c="r")
    ax[1, 1].axvline(theta[i][0], c="r")
    ax[0, 1].axhline(theta[i][1], c="r")
    ax[0, 1].axvline(theta[i][0], c="r")
    ax[1, 0].remove()

    eval_pts = torch.cartesian_prod(vals_fine, vals_fine)
    lps = log_post(torch.tensor(np.array(y[i][0][0])), eval_pts)
    Z = lps.view(Xfine.shape)
    ax[0, 2].pcolormesh(Xfine.numpy(), Yfine.numpy(), Z.exp().numpy())
    dim1_values = Z.exp().sum(dim=0) / Z.exp().sum()
    dim2_values = Z.exp().sum(dim=1) / Z.exp().sum()
    ax[0, 3].plot(dim1_values, vals_fine, c="b")
    # ax[0,3].invert_xaxis()
    ax[1, 2].plot(vals_fine, dim2_values, c="b")
    ax[1, 2].invert_yaxis()
    # ax[0,3].axhline(true_theta[i][1], c='r')
    # ax[1,2].axvline(true_theta[i][0], c='r')
    # ax[0,2].axhline(true_theta[i][1], c='r')
    # ax[0,2].axvline(true_theta[i][0], c='r')

    ax[1, 3].remove()
    plt.savefig("two_moons2d_dense_plot_{}.png".format(i))
    plt.show()


if __name__ == "__main__":
    main()
