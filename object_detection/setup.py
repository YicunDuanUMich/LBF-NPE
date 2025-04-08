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
import hydra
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
    max_objects = 2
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
def vmap_gradient_computation(
    model, suff_model, theta_raw, y, my_spline, key, n_pts, eval_pts=None
):
    # Eval pts for Monte Carlo integration
    n_eval_pts = 10000
    eval_pts = jax.random.uniform(key, (n_eval_pts, 4), minval=0.0, maxval=16.0)

    theta = einops.rearrange(theta_raw, "b dim1 dim2 -> b (dim1 dim2)")
    perm = jnp.array([1, 0])
    theta_perm = theta_raw[:, perm, :]
    theta_perm = einops.rearrange(theta_perm, "b dim1 dim2 -> b (dim1 dim2)")

    to_vmap = functools.partial(suff_model.__call__, key=key)
    bvec = jax.vmap(to_vmap)(eval_pts)

    to_vmap2 = functools.partial(model.__call__, key=key)
    coeffs = jax.vmap(to_vmap2)(y)

    dotted = coeffs @ bvec.T
    dotted = jnp.clip(dotted, min=-10.0, max=10.0)
    exped = jnp.exp(dotted)
    integrals = exped.sum(-1)

    to_vmap3 = functools.partial(suff_model.__call__, key=key)
    bvec_true = jax.vmap(to_vmap3)(theta)
    bvec_true_perm = jax.vmap(to_vmap3)(theta_perm)
    # bvec_true = jax.vmap(suff_model)(theta)
    # bvec_true = jnp.clip(bvec_true, min=0.0, max=1e4)
    nums = jnp.sum(bvec_true * coeffs, axis=1)
    nums = jnp.clip(nums, min=-10.0, max=10.0)
    loss = (-1 * nums + jnp.log(integrals)).mean()

    nums_perm = jnp.sum(bvec_true_perm * coeffs, axis=1)
    nums_perm = jnp.clip(nums_perm, min=-10.0, max=10.0)
    loss_perm = (-1 * nums_perm + jnp.log(integrals)).mean()
    return loss + loss_perm


@eqx.filter_jit
def vmap_gradient_computation_suff(
    suff_model, model, theta_raw, y, my_spline, key, n_pts, eval_pts=None
):

    # Eval pts for Monte Carlo integration
    n_eval_pts = 10000
    eval_pts = jax.random.uniform(key, (n_eval_pts, 4), minval=0.0, maxval=16.0)

    theta = einops.rearrange(theta_raw, "b dim1 dim2 -> b (dim1 dim2)")
    perm = jnp.array([1, 0])
    theta_perm = theta_raw[:, perm, :]
    theta_perm = einops.rearrange(theta_perm, "b dim1 dim2 -> b (dim1 dim2)")

    to_vmap = functools.partial(suff_model.__call__, key=key)
    bvec = jax.vmap(to_vmap)(eval_pts)

    to_vmap2 = functools.partial(model.__call__, key=key)
    coeffs = jax.vmap(to_vmap2)(y)

    dotted = coeffs @ bvec.T
    dotted = jnp.clip(dotted, min=-10.0, max=10.0)
    exped = jnp.exp(dotted)
    exped = jnp.exp(dotted)
    integrals = exped.sum(-1)

    to_vmap3 = functools.partial(suff_model.__call__, key=key)
    bvec_true = jax.vmap(to_vmap3)(theta)
    bvec_true_perm = jax.vmap(to_vmap3)(theta_perm)
    # bvec_true = jax.vmap(suff_model)(theta)
    # bvec_true = jnp.clip(bvec_true, min=0.0, max=1e4)
    nums = jnp.sum(bvec_true * coeffs, axis=1)
    nums = jnp.clip(nums, min=-10.0, max=10.0)
    loss = (-1 * nums + jnp.log(integrals)).mean()

    nums_perm = jnp.sum(bvec_true_perm * coeffs, axis=1)
    nums_perm = jnp.clip(nums_perm, min=-10.0, max=10.0)
    loss_perm = (-1 * nums_perm + jnp.log(integrals)).mean()
    return loss + loss_perm


@eqx.filter_jit
def make_step(
    model,
    suff_model,
    theta,
    y,
    my_spline,
    optimizer,
    opt_state,
    suff_optimizer,
    suff_opt_state,
    key,
    n_pts,
    eval_pts=None,
):
    loss_value, grads = eqx.filter_value_and_grad(vmap_gradient_computation)(
        model, suff_model, theta, y, my_spline, key, n_pts, eval_pts
    )

    updates, opt_state = optimizer.update(
        grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)

    key, _ = jax.random.split(key)

    return model, suff_model, opt_state, suff_opt_state, loss_value, key


@eqx.filter_jit
def make_step_suff(
    model,
    suff_model,
    theta,
    y,
    my_spline,
    optimizer,
    opt_state,
    suff_optimizer,
    suff_opt_state,
    key,
    n_pts,
    eval_pts=None,
):
    loss_value, grads = eqx.filter_value_and_grad(vmap_gradient_computation_suff)(
        suff_model, model, theta, y, my_spline, key, n_pts, eval_pts
    )

    updates, suff_opt_state = suff_optimizer.update(
        grads, suff_opt_state, eqx.filter(suff_model, eqx.is_array)
    )
    suff_model = eqx.apply_updates(suff_model, updates)

    key, _ = jax.random.split(key)

    return model, suff_model, opt_state, suff_opt_state, loss_value, key


@eqx.filter_jit
def step_fn(
    model,
    optimizer,
    opt_state,
    suff_model,
    suff_optimizer,
    suff_opt_state,
    my_spline,
    key,
    n_pts,
    eval_pts,
):

    k1 = 1
    k2 = 1

    for _ in range(k1):
        locs, images = generate(32)
        model, suff_model, opt_state, suff_opt_state, loss_value, key = make_step(
            model,
            suff_model,
            locs,
            images,
            None,  # my_spline,
            optimizer,
            opt_state,
            suff_optimizer,
            suff_opt_state,
            key,
            n_pts,
            eval_pts,
        )
        key = jr.split(key)[0]
        print(loss_value)

    for _ in range(k2):
        locs, images = generate(32)
        model, suff_model, opt_state, suff_opt_state, loss_value, key = make_step_suff(
            model,
            suff_model,
            locs,
            images,
            None,  # my_spline,
            optimizer,
            opt_state,
            suff_optimizer,
            suff_opt_state,
            key,
            n_pts,
            eval_pts,
        )
        key = jr.split(key)[0]
        print(loss_value)

    # model, opt_state, loss, key = make_step(
    #     model, locs, images, my_spline, optimizer, opt_state, key
    # )
    return (
        model,
        optimizer,
        opt_state,
        suff_model,
        suff_optimizer,
        suff_opt_state,
        loss_value,
        key,
    )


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
    n_basis_fcns = 20

    data_shape = (1, 16, 16)
    is_biggan = False
    dim_mults = [1, 1, 1]
    hidden_size = 32
    out_dim = n_basis_fcns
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

    suff_model = hydra.utils.instantiate(cfg.my_transformer)

    lr = cfg.lr
    # dropout_rate = 0.1
    beta1 = cfg.beta1
    beta2 = cfg.beta2

    dummy_grid = jnp.linspace(0, 16, n_grid_points)
    vals = torch.tensor(np.array(dummy_grid))
    all_vals = torch.cartesian_prod(vals, vals)
    all_vals = jnp.array(all_vals.numpy())
    eval_pts = all_vals

    optimizer = optax.adamw(
        learning_rate=lr,
        b1=beta1,
        b2=beta2,
    )
    suff_optimizer = optax.adamw(1e-4)

    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    suff_opt_state = suff_optimizer.init(eqx.filter(suff_model, eqx.is_inexact_array))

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
        "eval_pts": eval_pts,
    }

    adj_step_fn = functools.partial(step_fn, n_pts=n_grid_points, eval_pts=eval_pts)

    return (
        adj_step_fn,
        key,
        model,
        optimizer,
        opt_state,
        suff_model,
        suff_optimizer,
        suff_opt_state,
        kwargs,
    )
