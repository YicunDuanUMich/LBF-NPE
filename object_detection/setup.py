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

# from scipy.interpolate import BSpline as ScipyBSpline
from splinex.splinex import BSpline, DeclanBSpline
from splinex.splinex.utils import clamp_ctrls, compute_knots


def generate(num_images):
    img_dim = 16  # Needs to be square for now
    img_width = img_dim
    img_height = img_dim
    max_objects = 4
    psf_stdev = 1
    background_intensity = 100.0
    device = "cuda"

    prior = CatalogPrior(
        max_objects=max_objects,
        img_height=img_height,
        img_width=img_width,
        min_flux=2 * background_intensity,
        device=device,
    )

    image_attributes = ImageAttributes(
        img_height=img_height,
        img_width=img_width,
        max_objects=max_objects,
        psf_stdev=psf_stdev,
        background_intensity=background_intensity,
        device=device,
    )

    true_counts, true_fluxes, true_locs, true_total_intensities, images = (
        image_attributes.generate(prior, num_images)
    )

    locs, images = jnp.array(true_locs.cpu()), jnp.array(images.unsqueeze(1).cpu())
    num = images - jnp.min(images, axis=(1, 2, 3))[:, None, None, None]
    denom = (jnp.max(images, axis=(1, 2, 3)) - jnp.min(images, axis=(1, 2, 3)))[
        :, None, None, None
    ]
    return locs, num / denom


# example_locs, example_images = generate(32)
# Hyperparameters


@eqx.filter_jit
def one_hot_nearest_index(grid: jnp.ndarray, values: jnp.ndarray) -> jnp.ndarray:
    diff = jnp.abs(grid[:, None] - values[None, :])  # (len(grid), len(values))
    closest_indices = jnp.argmin(diff, axis=0)  # Shape: (len(values),)
    one_hot = jax.nn.one_hot(
        closest_indices, grid.shape[0]
    )  # Shape: (len(values), len(grid))
    return one_hot


@eqx.filter_jit
def vmap_gradient_computation1(model, theta, y, my_spline, key):
    to_vmap = functools.partial(model.__call__, key=key)
    coeffs = jax.vmap(to_vmap)(y)
    # coeffs = jax.vmap(model)(y, False, key)
    dividing_line = 60
    chunk1 = coeffs[:, :dividing_line]
    chunk2 = coeffs[:, dividing_line:]
    # chunk2 = coeffs[:, dividing_line:2*dividing_line]
    # chunk3 = coeffs[:, 2*dividing_line:3*dividing_line]
    # chunk4 = coeffs[:, 3*dividing_line:]
    spline_curve_vals1, _, _ = my_spline(chunk1.T)
    spline_curve_vals2, _, _ = my_spline(chunk2.T)
    exped1 = jnp.exp(spline_curve_vals1)
    exped2 = jnp.exp(spline_curve_vals2)
    integrals1 = jax.numpy.trapezoid(exped1, my_spline.t_values, axis=0)
    integrals2 = jax.numpy.trapezoid(exped2, my_spline.t_values, axis=0)

    theta = einops.rearrange(theta, "b d1 d2 -> b (d1 d2)")
    one_hotted1 = one_hot_nearest_index(my_spline.t_values, theta[:, 0].reshape(-1))
    one_hotted2 = one_hot_nearest_index(my_spline.t_values, theta[:, 1].reshape(-1))

    nums1 = jnp.diag(jnp.matmul(one_hotted1, spline_curve_vals1))
    nums2 = jnp.diag(jnp.matmul(one_hotted2, spline_curve_vals2))
    return (-1 * nums1 + jnp.log(integrals1)).mean() + (
        -1 * nums2 + jnp.log(integrals2)
    ).mean()


@eqx.filter_jit
def make_step(model, theta, y, my_spline, optimizer, opt_state, key):
    loss_value, grads = eqx.filter_value_and_grad(vmap_gradient_computation1)(
        model, theta, y, my_spline, key
    )

    updates, opt_state = optimizer.update(
        grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)

    key, _ = jax.random.split(key)

    return model, opt_state, loss_value, key


@eqx.filter_jit
def step_fn(model, optimizer, opt_state, my_spline, key):
    locs, images = generate(32)
    model, opt_state, loss, key = make_step(
        model, locs, images, my_spline, optimizer, opt_state, key
    )
    return model, opt_state, loss, key


def setup(cfg):

    seed = cfg.seed
    # os.environ["CUDA_VISIBLE_DEVICES"] = str("7")  # comment this out if on CPU

    key = jr.key(seed)
    key, model_key = jax.random.split(key, 2)

    min_val = 0.0
    max_val = cfg.n_pixel
    nknots = 60
    degree = 3
    n_grid_points = 1600

    data_shape = (1, 16, 16)
    is_biggan = False
    dim_mults = [1, 1, 1]
    hidden_size = 32
    out_dim = 2 * nknots
    heads = 4
    dim_head = 64
    dropout_rate = 0.3
    num_res_blocks = 2
    attn_resolutions = [4, 8, 16]
    final_activation = None

    model = UNet(
        data_shape,
        is_biggan,
        dim_mults,
        hidden_size,
        out_dim,
        heads,
        dim_head,
        dropout_rate,
        num_res_blocks,
        attn_resolutions,
        key=key,
    )

    lr = cfg.lr
    # dropout_rate = 0.1
    beta1 = cfg.beta1
    beta2 = cfg.beta2

    optimizer = optax.adamw(
        learning_rate=lr,
        b1=beta1,
        b2=beta2,
    )

    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    my_spline = DeclanBSpline(
        min_val=min_val,
        max_val=max_val,
        nknots=nknots,
        n_grid_points=n_grid_points,
        degree=degree,
    )

    kwargs = {
        "min_val": min_val,
        "max_val": max_val,
        "nknots": nknots,
        "degree": degree,
        "n_grid_points": n_grid_points,
    }

    return (model, step_fn, optimizer, opt_state, my_spline, key, kwargs)
