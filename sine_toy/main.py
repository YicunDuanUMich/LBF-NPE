import os

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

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
from plots import plot_point_mdn, plot_point_spline
from scipy.interpolate import BSpline as ScipyBSpline
from setup import generate, setup, step_method
from utils import load_model, load_opt_state, save_model, save_opt_state

from splinex.splinex import BSpline, DeclanBSpline
from splinex.splinex.utils import clamp_ctrls, compute_knots


@hydra.main(version_base=None, config_path=".", config_name="sine")
def main(cfg):
    # with initialize(config_path="."):
    #     cfg = compose(config_name="sine")
    # cfg.method = "mdn"

    step_fn, key, model, my_spline, optimizer, opt_state, device, kwargs = setup(cfg)
    losses = []
    log_dir = kwargs["log_dir"]
    logger_string = kwargs["logger_string"]
    for i in range(100000):
        key, model, my_spline, optimizer, opt_state, device, loss, theta, y = step_fn(
            key, model, my_spline, optimizer, opt_state, device
        )
        losses.append(loss)

        if i % 500 == 0:
            print(f"Step {i}, Loss: {loss}")

        # Log the model
        if (i + 1) % 10000 == 0:
            np.save(f"{log_dir}/{logger_string}_losses.npy", np.array(losses))
            save_model(model, f"{log_dir}/{logger_string}_model.obj")
            save_opt_state(
                optimizer, opt_state, i, f"{log_dir}/{logger_string}_state.obj"
            )

    # Create fixed batch for plotting
    key = jax.random.PRNGKey(0)
    theta, y = generate(key, 32)

    # Create some plots for visualization
    for j in range(theta.shape[0]):
        if kwargs["method"] == "bspline":
            plot_point_spline(j, theta, y, my_spline, model, **kwargs)
        elif kwargs["method"] == "mdn":
            plot_point_mdn(j, theta, y, my_spline, model, **kwargs)
        plt.show()


if __name__ == "__main__":
    main()
