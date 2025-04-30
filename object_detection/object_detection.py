import os

os.environ["CUDA_VISIBLE_DEVICES"] = "6"
import functools
import sys

import einops
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

# from scipy.interpolate import BSpline
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from hydra import compose, initialize
from images import ImageAttributes
from prior import CatalogPrior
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
from network import UNet, VisionTransformer
from plots import plot_point
from setup import setup
from utils import save_model, save_opt_state

# from scipy.interpolate import BSpline as ScipyBSpline
from splinex.splinex import BSpline, DeclanBSpline
from splinex.splinex.utils import clamp_ctrls, compute_knots

# jax.config.update("jax_disable_jit", True)


@hydra.main(version_base=None, config_path=".", config_name="object_detection")
def main(cfg):
    # with initialize(version_base=None, config_path="."):
    #     cfg = compose(config_name="object_detection")

    # cfg.method = "adaptive"

    (
        step_function,
        key,
        model,
        optimizer,
        opt_state,
        suff_model,
        suff_optimizer,
        suff_opt_state,
        kwargs,
    ) = setup(cfg)

    losses = []
    log_dir = kwargs["log_dir"]
    logger_string = kwargs["logger_string"]
    log_freq = kwargs["log_freq"]

    for i in range(100000):
        (
            key,
            model,
            optimizer,
            opt_state,
            suff_model,
            suff_optimizer,
            suff_opt_state,
            loss_value,
            theta,
            y,
        ) = step_function(
            key,
            model,
            optimizer,
            opt_state,
            suff_model,
            suff_optimizer,
            suff_opt_state,
        )
        losses.append(loss_value)

        if i % 1 == 0:
            print(f"Step {i}, Loss: {loss_value}")

        # Log the model
        if (i + 1) % log_freq == 0:
            np.save(f"{log_dir}/{logger_string}_losses.npy", np.array(losses))
            save_model(model, f"{log_dir}/{logger_string}_model.obj")
            save_opt_state(
                optimizer, opt_state, i, f"{log_dir}/{logger_string}_state.obj"
            )

            plot_point(theta, y, model, suff_model, key, **kwargs)


if __name__ == "__main__":
    main()
