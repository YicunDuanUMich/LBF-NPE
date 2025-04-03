import os

os.environ["CUDA_VISIBLE_DEVICES"] = "6"  #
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

sys.path.append("../")
import math

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import optax
from hydra import compose, initialize
from network import MLP, DeepDenseResidualNN, DenseResidualNN, UNet
from plots import plot_point, plot_point_mdn
from scipy.interpolate import BSpline as ScipyBSpline
from setup import setup

from splinex.splinex import BSpline, DeclanBSpline
from splinex.splinex.utils import clamp_ctrls, compute_knots


def seed_everything(seed: int):
    import os
    import random

    import numpy as np
    import torch

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


@hydra.main(version_base=None, config_path=".", config_name="two_moons_spline")
def main(cfg):
    with initialize(version_base=None, config_path="."):
        cfg = compose(config_name="two_moons_spline")
    cfg.method = "mdn"
    cfg.seed = 789
    seed_everything(cfg.seed)
    (
        step_fn,
        key,
        model_dim1,
        model_dim2,
        my_spline,
        optimizer1,
        opt_state1,
        optimizer2,
        opt_state2,
        device,
        kwargs,
    ) = setup(cfg)
    losses1 = []
    losses2 = []
    for i in range(100000):
        (
            key,
            model_dim1,
            model_dim2,
            my_spline,
            optimizer1,
            opt_state1,
            optimizer2,
            opt_state2,
            loss1,
            loss2,
            theta,
            y,
        ) = step_fn(
            key,
            model_dim1,
            model_dim2,
            my_spline,
            optimizer1,
            opt_state1,
            optimizer2,
            opt_state2,
        )
        losses1.append(loss1)
        losses2.append(loss2)

        if i % 500 == 0:
            print(f"Step {i}, Loss: {loss1+loss2}")

    for j in range(10):
        plot_point_mdn(j, theta, y, my_spline, model_dim1, model_dim2, **kwargs)
        plt.show()

    # # Example
    # coeffs1 = jax.vmap(model_dim1)(y)
    # spline_curve_vals1, _, _ = my_spline(coeffs1.T)
    # exped1 = jnp.exp(spline_curve_vals1)
    # i = 11
    # plt.plot(my_spline.t_values, exped1[:,i])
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


if __name__ == "__main__":
    main()
