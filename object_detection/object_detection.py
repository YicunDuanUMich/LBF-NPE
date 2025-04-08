import os

os.environ["CUDA_VISIBLE_DEVICES"] = "2"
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
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import optax
from network import UNet, VisionTransformer
from setup import setup

# from scipy.interpolate import BSpline as ScipyBSpline
from splinex.splinex import BSpline, DeclanBSpline
from splinex.splinex.utils import clamp_ctrls, compute_knots

# jax.config.update("jax_disable_jit", True)


def main():
    with initialize(version_base=None, config_path="."):
        cfg = compose(config_name="object_detection")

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
    for i in range(100000):
        (
            model,
            optimizer,
            opt_state,
            suff_model,
            suff_optimizer,
            suff_opt_state,
            loss_value,
            key,
        ) = step_function(
            model,
            optimizer,
            opt_state,
            suff_model,
            suff_optimizer,
            suff_opt_state,
            None,
            key,
        )
        losses.append(loss_value)

        if i % 1 == 0:
            print(f"Step {i}, Loss: {loss_value}")


if __name__ == "__main__":
    main()
