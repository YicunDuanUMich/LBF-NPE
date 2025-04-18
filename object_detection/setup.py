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
import torch.distributions as dist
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

# from scipy.interpolate import BSpline as ScipyBSpline
from functools import partial

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import optax
from network import UNet, VisionTransformer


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
    model, suff_model, theta_raw, y, key, n_pts, eval_pts=None
):
    # Eval pts for Monte Carlo integration
    n_eval_pts = 20000
    eval_pts = jax.random.uniform(key, (n_eval_pts, 2), minval=0.0, maxval=16.0)

    first_theta = theta_raw[:, 0, :]
    second_theta = theta_raw[:, 1, :]

    to_vmap = functools.partial(suff_model.__call__, key=key)
    bvec = jax.vmap(to_vmap)(eval_pts)

    to_vmap2 = functools.partial(model.__call__, key=key)
    coeffs = jax.vmap(to_vmap2)(y)

    dotted = coeffs @ bvec.T
    dotted = jnp.clip(dotted, min=-10.0, max=10.0)
    exped = jnp.exp(dotted)
    integrals = exped.sum(-1)

    to_vmap3 = functools.partial(suff_model.__call__, key=key)
    bvec_true_first = jax.vmap(to_vmap3)(first_theta)
    bvec_true_second = jax.vmap(to_vmap3)(second_theta)
    # bvec_true = jax.vmap(suff_model)(theta)
    # bvec_true = jnp.clip(bvec_true, min=0.0, max=1e4)
    nums_first = jnp.sum(bvec_true_first * coeffs, axis=1)
    nums_second = jnp.sum(bvec_true_second * coeffs, axis=1)
    nums_first = jnp.clip(nums_first, min=-10.0, max=10.0)
    nums_second = jnp.clip(nums_first, min=-10.0, max=10.0)
    loss_first = (-1 * nums_first + jnp.log(integrals)).mean()
    loss_second = (-1 * nums_second + jnp.log(integrals)).mean()

    return loss_first + loss_second


@eqx.filter_jit
def vmap_gradient_computation_suff(
    suff_model, model, theta_raw, y, key, n_pts, eval_pts=None
):

    # Eval pts for Monte Carlo integration
    n_eval_pts = 20000
    eval_pts = jax.random.uniform(key, (n_eval_pts, 2), minval=0.0, maxval=16.0)

    first_theta = theta_raw[:, 0, :]
    second_theta = theta_raw[:, 1, :]

    to_vmap = functools.partial(suff_model.__call__, key=key)
    bvec = jax.vmap(to_vmap)(eval_pts)

    to_vmap2 = functools.partial(model.__call__, key=key)
    coeffs = jax.vmap(to_vmap2)(y)

    dotted = coeffs @ bvec.T
    dotted = jnp.clip(dotted, min=-10.0, max=10.0)
    exped = jnp.exp(dotted)
    integrals = exped.sum(-1)

    to_vmap3 = functools.partial(suff_model.__call__, key=key)
    bvec_true_first = jax.vmap(to_vmap3)(first_theta)
    bvec_true_second = jax.vmap(to_vmap3)(second_theta)
    # bvec_true = jax.vmap(suff_model)(theta)
    # bvec_true = jnp.clip(bvec_true, min=0.0, max=1e4)
    nums_first = jnp.sum(bvec_true_first * coeffs, axis=1)
    nums_second = jnp.sum(bvec_true_second * coeffs, axis=1)
    nums_first = jnp.clip(nums_first, min=-10.0, max=10.0)
    nums_second = jnp.clip(nums_first, min=-10.0, max=10.0)
    loss_first = (-1 * nums_first + jnp.log(integrals)).mean()
    loss_second = (-1 * nums_second + jnp.log(integrals)).mean()

    return loss_first + loss_second


@eqx.filter_jit
def vmap_gradient_computation_mdn(model, suff_model, theta, y, *args, **kwargs):
    key = kwargs["key"]
    to_vmap = functools.partial(model.__call__, key=key)
    params = jax.vmap(to_vmap)(y)
    n_comp = params.shape[-1] // 5
    mus = params[..., : 2 * n_comp]
    sigmas = jnp.exp(params[..., 2 * n_comp : 4 * n_comp])
    pis = jax.nn.softmax(params[..., 4 * n_comp :])
    mus = mus.reshape(-1, n_comp, 2)
    sigmas = sigmas.reshape(-1, n_comp, 2)
    pis = pis.reshape(-1, n_comp)

    # jax.debug.breakpoint()
    # pis = einops.rearrange(pis, "b n_comp -> (b n_comp)")
    # mus = einops.rearrange(mus, "b n_comp d -> (b n_comp) d")
    # log_sigmas = einops.rearrange(sigmas, "b n_comp d -> (b n_comp) d")
    # sigmas = jnp.clip(jnp.exp(sigmas), min=1e-6, max=1e6)
    reshaped = einops.rearrange(sigmas, "b n_comp d -> (b n_comp) d")
    cov_matrices = jax.vmap(lambda x: jnp.diag(x))(reshaped)
    cov_matrices = einops.rearrange(
        cov_matrices, "(b n_comp) d1 d2 -> b n_comp d1 d2", n_comp=n_comp
    )

    mixing_dist = dist.Categorical(probs=pis)
    component_dist = dist.MultivariateNormal(loc=mus, scale_tril=cov_matrices)
    mixture = dist.MixtureSameFamily(mixing_dist, component_dist)
    eval_pts = theta
    # jax.debug.breakpoint()
    return -1 * mixture.log_prob(eval_pts).mean()


@eqx.filter_jit
def make_step(
    model,
    suff_model,
    theta,
    y,
    optimizer,
    opt_state,
    suff_optimizer,
    suff_opt_state,
    key,
    n_pts,
    eval_pts=None,
):
    loss_value, grads = eqx.filter_value_and_grad(vmap_gradient_computation)(
        model, suff_model, theta, y, key, n_pts, eval_pts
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
    optimizer,
    opt_state,
    suff_optimizer,
    suff_opt_state,
    key,
    n_pts,
    eval_pts=None,
):
    loss_value, grads = eqx.filter_value_and_grad(vmap_gradient_computation_suff)(
        suff_model, model, theta, y, key, n_pts, eval_pts
    )

    updates, suff_opt_state = suff_optimizer.update(
        grads, suff_opt_state, eqx.filter(suff_model, eqx.is_array)
    )
    suff_model = eqx.apply_updates(suff_model, updates)

    key, _ = jax.random.split(key)

    return model, suff_model, opt_state, suff_opt_state, loss_value, key


@eqx.filter_jit
def make_step_mdn(
    model,
    suff_model,
    theta,
    y,
    optimizer,
    opt_state,
    suff_optimizer,
    suff_opt_state,
    key,
    method="mdn",
    n_pts=20,
    eval_pts=None,
):

    assert method == "mdn", "Method must be 'mdn' for this function."
    # Take a gradient step for the parameter model
    loss_value, grads = eqx.filter_value_and_grad(vmap_gradient_computation_mdn)(
        model,
        suff_model,
        theta,
        y,
        key=key,
        n_pts=n_pts,
        eval_pts=eval_pts,
    )

    updates, opt_state = optimizer.update(
        grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)
    key = jr.split(key)[0]

    return model, suff_model, opt_state, suff_opt_state, loss_value, 0.0, key


# @eqx.filter_jit
def step_method(
    key,
    model,
    optimizer,
    opt_state,
    suff_model,
    suff_optimizer,
    suff_opt_state,
    method="mdn",
    n_pts=20,
    eval_pts=None,
):

    k1 = 1000
    k2 = 1000

    for _ in range(k1):
        locs, images = generate(32)
        model, suff_model, opt_state, suff_opt_state, loss_value, key = make_step(
            model,
            suff_model,
            locs,
            images,
            optimizer,
            opt_state,
            suff_optimizer,
            suff_opt_state,
            key,
            method,
            n_pts,
            eval_pts,
        )
        key = jr.split(key)[0]
        print(f"Step, Loss: {loss_value}")

    for _ in range(k2):
        locs, images = generate(32)
        model, suff_model, opt_state, suff_opt_state, loss_value, key = make_step_suff(
            model,
            suff_model,
            locs,
            images,
            optimizer,
            opt_state,
            suff_optimizer,
            suff_opt_state,
            key,
            method,
            n_pts,
            eval_pts,
        )
        key = jr.split(key)[0]
        print(f"Step, Loss: {loss_value}")

    return (
        key,
        model,
        optimizer,
        opt_state,
        suff_model,
        suff_optimizer,
        suff_opt_state,
        loss_value,
        locs,
        images,
    )


def step_method_mdn(
    key,
    model,
    optimizer,
    opt_state,
    suff_model,
    suff_optimizer,
    suff_opt_state,
    method="mdn",
    n_pts=20,
    eval_pts=None,
):

    locs, images = generate(32)
    model, suff_model, opt_state, suff_opt_state, loss_value, key = make_step(
        model,
        suff_model,
        locs,
        images,
        optimizer,
        opt_state,
        suff_optimizer,
        suff_opt_state,
        key,
        method,
        n_pts,
        eval_pts,
    )
    key = jr.split(key)[0]
    print(loss_value)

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
    n_pts_integral = 1600
    n_basis_fcns = 50
    method = cfg.method

    logger_string = cfg.logger_string
    log_dir = cfg.log_dir
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    if cfg.model == "unet":
        if method == "adaptive":
            cfg.unet.out_dim = n_basis_fcns
            unet_dict = cfg.my_image_net
            unet_dict.num_classes = n_basis_fcns
        elif method == "mdn":
            cfg.unet.out_dim = 5 * cfg.mdn_num_components
            unet_dict = cfg.my_image_net
            unet_dict.num_classes = 5 * cfg.mdn_num_components
        model = hydra.utils.instantiate(unet_dict)
        suff_net_dict = cfg.my_transformer
        suff_net_dict.out_dim = n_basis_fcns
        suff_net_dict.num_classes = n_basis_fcns
        suff_model = hydra.utils.instantiate(suff_net_dict)
    else:
        raise ValueError("Model not supported")

    dummy_grid = jnp.linspace(0, 16, n_pts_integral)
    vals = torch.tensor(np.array(dummy_grid))
    all_vals = torch.cartesian_prod(vals, vals)
    all_vals = jnp.array(all_vals.numpy())
    eval_pts = all_vals

    optimizer = optax.adamw(learning_rate=1e-5)
    suff_optimizer = optax.adamw(1e-5)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    suff_opt_state = suff_optimizer.init(eqx.filter(suff_model, eqx.is_inexact_array))

    if method == "adaptive":
        step_fn = partial(
            step_method,
            method="adaptive",
            breaks=None,
            n_pts=n_pts_integral,
            eval_pts=eval_pts,
        )
    elif method == "mdn":
        step_fn = partial(
            step_method_mdn,
            method="mdn",
            breaks=None,
            n_pts=n_pts_integral,
            eval_pts=eval_pts,
        )

    log_freq = 5000 if method == "mdn" else 5

    kwargs = {
        "min_val": min_val,
        "max_val": max_val,
        "nknots": nknots,
        "degree": degree,
        "n_pts_integral": n_pts_integral,
        "eval_pts": eval_pts,
        "logger_string": logger_string,
        "log_dir": log_dir,
        "log_freq": log_freq,
    }

    adj_step_fn = functools.partial(step_fn, n_pts=n_pts_integral, eval_pts=eval_pts)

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
