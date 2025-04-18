import os

os.environ["JAX_DEBUG"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "4"
import math
import sys

import einops
import hydra
import jax
import jax.numpy as jnp
import jaxwt
import numpy as np
import torch
import torch.distributions as D

sys.path.append("../")
import functools
import itertools
import math
from functools import partial
from math import prod

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jaxwt
import matplotlib.pyplot as plt
import optax
from network import MLP, UNet
from numpyro import distributions as dist
from pywt import wavedec, waverec


def generate_data_favi(n_pts, return_theta=False, **kwargs):
    kwargs["device"] = "cpu"
    prior = D.Uniform(torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 1.0]))
    theta = prior.sample((n_pts,))

    r = torch.abs(theta[:, 0] - theta[:, 1])
    sigma = 0.1
    x = D.Normal(r, sigma).sample()
    if return_theta:
        # x = einops.repeat(x, "b -> b 1 r d", r=2, d=2)
        x = einops.rearrange(x, "b -> b 1")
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
def vmap_gradient_computation(
    model, suff_model, theta, y, breaks, key, n_pts, eval_pts=None
):
    dummy_grid = jnp.linspace(-1, 1, n_pts)

    # Compute the integral first
    # eval_pts = einops.repeat(eval_pts, "b d -> b 1 r d", r=2)
    to_vmap = functools.partial(suff_model.__call__, key=key)
    bvec = jax.vmap(to_vmap)(eval_pts)
    # bvec = jnp.clip(bvec, min=0.0, max=1e4)
    to_vmap2 = functools.partial(model.__call__, key=key)
    coeffs = jax.vmap(to_vmap2)(y)
    dotted = coeffs @ bvec.T
    dotted = jnp.clip(dotted, min=-10.0, max=10.0)
    exped = jnp.exp(dotted)
    exped = einops.rearrange(
        exped, "b (dim1 dim2) -> b dim1 dim2", dim1=n_pts, dim2=n_pts
    )
    integrated_temp = jnp.trapezoid(exped, dummy_grid, axis=-1)
    integrals = jax.numpy.trapezoid(integrated_temp, dummy_grid, axis=-1)
    # integrals = jnp.clip(integrals, min=1e-3, max=1e3)
    # if jnp.any(jnp.isnan(integrals)):
    #     print('debug')
    # if jnp.any(jnp.isnan(jnp.log(integrals))):
    #     print('debug')
    # if jnp.any(jnp.isinf(jnp.log(integrals))):
    #     print('debug')
    # Compute the dot product next
    # theta = einops.repeat(theta, "b d -> b 1 r d", r=2)
    to_vmap3 = functools.partial(suff_model.__call__, key=key)
    bvec_true = jax.vmap(to_vmap3)(theta)
    # bvec_true = jax.vmap(suff_model)(theta)
    # bvec_true = jnp.clip(bvec_true, min=0.0, max=1e4)
    nums = jnp.sum(bvec_true * coeffs, axis=1)
    nums = jnp.clip(nums, min=-10.0, max=10.0)
    loss = (-1 * nums + jnp.log(integrals)).mean()
    # if jnp.isnan(loss):
    #     print('debug here')
    # if loss < -10.0:
    #     print('debug')
    return loss


@eqx.filter_jit
def vmap_suff_gradient_computation(
    suff_model, model, theta, y, breaks, key, n_pts, eval_pts=None
):
    dummy_grid = jnp.linspace(-1, 1, n_pts)

    # Compute the integral first
    # eval_pts = einops.repeat(eval_pts, "b d -> b 1 r d", r=2)
    to_vmap = functools.partial(suff_model.__call__, key=key)
    bvec = jax.vmap(to_vmap)(eval_pts)
    # bvec = jnp.clip(bvec, min=0.0, max=1e4)
    to_vmap2 = functools.partial(model.__call__, key=key)
    coeffs = jax.vmap(to_vmap2)(y)
    dotted = coeffs @ bvec.T
    dotted = jnp.clip(dotted, min=-10.0, max=10.0)
    exped = jnp.exp(dotted)
    exped = einops.rearrange(
        exped, "b (dim1 dim2) -> b dim1 dim2", dim1=n_pts, dim2=n_pts
    )
    integrated_temp = jnp.trapezoid(exped, dummy_grid, axis=-1)
    integrals = jax.numpy.trapezoid(integrated_temp, dummy_grid, axis=-1)
    # integrals = jnp.clip(integrals, min=1e-3, max=1e3)
    # if jnp.any(jnp.isnan(integrals)):
    #     print('debug')
    # if jnp.any(jnp.isnan(jnp.log(integrals))):
    #     print('debug')
    # if jnp.any(jnp.isinf(jnp.log(integrals))):
    #     print('debug')
    # Compute the dot product next
    # theta = einops.repeat(theta, "b d -> b 1 r d", r=2)
    to_vmap3 = functools.partial(suff_model.__call__, key=key)
    bvec_true = jax.vmap(to_vmap3)(theta)
    # bvec_true = jax.vmap(suff_model)(theta)
    # bvec_true = jnp.clip(bvec_true, min=0.0, max=1e4)
    nums = jnp.sum(bvec_true * coeffs, axis=1)
    nums = jnp.clip(nums, min=-10.0, max=10.0)
    loss = (-1 * nums + jnp.log(integrals)).mean()
    # if jnp.isnan(loss):
    #     print('debug here')
    # if loss < -10.0:
    #     print('debug')
    return loss


# @eqx.filter_jit
# def vmap_gradient_computation_mdn(model, theta, y):
#     params = jax.vmap(model)(y)
#     n_comp = params.shape[-1] // 5
#     mus = params[..., : 2 * n_comp]
#     sigmas = jnp.exp(params[..., 2 * n_comp : 4 * n_comp])
#     pis = jax.nn.softmax(params[..., 4 * n_comp :])
#     mus = mus.reshape(-1, n_comp, 2)
#     sigmas = sigmas.reshape(-1, n_comp, 2)
#     pis = pis.reshape(-1, n_comp)

#     # jax.debug.breakpoint()
#     # pis = einops.rearrange(pis, "b n_comp -> (b n_comp)")
#     # mus = einops.rearrange(mus, "b n_comp d -> (b n_comp) d")
#     # log_sigmas = einops.rearrange(sigmas, "b n_comp d -> (b n_comp) d")
#     # sigmas = jnp.clip(jnp.exp(sigmas), min=1e-6, max=1e6)
#     reshaped = einops.rearrange(sigmas, "b n_comp d -> (b n_comp) d")
#     cov_matrices = jax.vmap(lambda x: jnp.diag(x))(reshaped)
#     cov_matrices = einops.rearrange(
#         cov_matrices, "(b n_comp) d1 d2 -> b n_comp d1 d2", n_comp=n_comp
#     )

#     mixing_dist = dist.Categorical(probs=pis)
#     component_dist = dist.MultivariateNormal(loc=mus, scale_tril=cov_matrices)
#     mixture = dist.MixtureSameFamily(mixing_dist, component_dist)
#     eval_pts = theta
#     # jax.debug.breakpoint()
#     return -1 * mixture.log_prob(eval_pts).mean()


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
    method="wavelet",
    breaks=None,
    n_pts=20,
    eval_pts=None,
):
    # Take a gradient step for the parameter model
    loss_value1, grads = eqx.filter_value_and_grad(vmap_gradient_computation)(
        model, suff_model, theta, y, breaks, key, n_pts, eval_pts
    )
    # if jnp.isnan(grads):
    #     print('debug here')
    updates, opt_state = optimizer.update(
        grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)
    key = jr.split(key)[0]
    loss_value2 = 0.0
    # loss_value2=0.0
    # elif method == "mdn":
    #     loss_value, grads = eqx.filter_value_and_grad(vmap_gradient_computation_mdn)(
    #         model, theta, y
    #     )
    # else:
    #     raise ValueError("Invalid method. Choose 'wavelet' or 'mdn'.")

    # updates, opt_state = optimizer.update(
    #     grads, opt_state, eqx.filter(model, eqx.is_array)
    # )
    # model = eqx.apply_updates(model, updates)
    # key = jr.split(key)[0]
    return model, suff_model, opt_state, suff_opt_state, loss_value1, loss_value2, key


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
    method="adaptive",
    breaks=None,
    n_pts=20,
    eval_pts=None,
):
    assert method == "adaptive", "Method must be 'adaptive' for this function."
    # Take a gradient step for the sufficient statistic model
    loss_value2, grads = eqx.filter_value_and_grad(vmap_suff_gradient_computation)(
        suff_model, model, theta, y, breaks, key, n_pts, eval_pts
    )
    # if jnp.isnan(grads):
    #     print('debug here')
    updates, suff_opt_state = suff_optimizer.update(
        grads, suff_opt_state, eqx.filter(suff_model, eqx.is_array)
    )
    suff_model = eqx.apply_updates(suff_model, updates)
    key = jr.split(key)[0]
    loss_value1 = 0.0
    # loss_value2=0.0
    # elif method == "mdn":
    #     loss_value, grads = eqx.filter_value_and_grad(vmap_gradient_computation_mdn)(
    #         model, theta, y
    #     )
    # else:
    #     raise ValueError("Invalid method. Choose 'wavelet' or 'mdn'.")

    # updates, opt_state = optimizer.update(
    #     grads, opt_state, eqx.filter(model, eqx.is_array)
    # )
    # model = eqx.apply_updates(model, updates)
    # key = jr.split(key)[0]
    return model, suff_model, opt_state, suff_opt_state, loss_value1, loss_value2, key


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
    breaks=None,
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
        breaks=breaks,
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
# def make_step_suff(
#     model, suff_model, theta, y, suff_optimizer, suff_opt_state, key, method="wavelet", breaks=None, n_pts=20, eval_pts=None
# ):
#     if method == "wavelet":
#         loss_value, grads = eqx.filter_value_and_grad(vmap_suff_gradient_computation)(
#             model, suff_model, theta, y, breaks, key, n_pts, eval_pts
#         )
#     else:
#         raise ValueError("Invalid method. Choose 'wavelet' or 'mdn'.")

#     updates, suff_opt_state = suff_optimizer.update(
#         grads, suff_opt_state, eqx.filter(suff_model, eqx.is_array)
#     )
#     suff_model = eqx.apply_updates(suff_model, updates)
#     key = jr.split(key)[0]
#     return suff_model, suff_opt_state, loss_value, key


def step_method(
    key,
    model,
    optimizer,
    opt_state,
    suff_model,
    suff_optimizer,
    suff_opt_state,
    method="adaptive",
    breaks=None,
    n_pts=20,
    eval_pts=None,
):
    k1 = 1000
    k2 = 1000
    for _ in range(k1):
        theta, y = generate_data_favi(32, True)

        model, suff_model, opt_state, suff_opt_state, loss_value1, loss_value2, key = (
            make_step(
                model,
                suff_model,
                theta,
                y,
                optimizer,
                opt_state,
                suff_optimizer,
                suff_opt_state,
                key,
                method,
                breaks,
                n_pts,
                eval_pts,
            )
        )

        # suff_model, suff_opt_state, loss, key = make_step_suff(
        #     model, suff_model, theta, y, suff_optimizer, suff_opt_state, key, method, breaks, n_pts, eval_pts
        # )

        key = jr.split(key)[0]
        print(f"Step, Loss: {loss_value1+loss_value2}")

    for _ in range(k2):
        theta, y = generate_data_favi(32, True)

        model, suff_model, opt_state, suff_opt_state, loss_value1, loss_value2, key = (
            make_step_suff(
                model,
                suff_model,
                theta,
                y,
                optimizer,
                opt_state,
                suff_optimizer,
                suff_opt_state,
                key,
                method,
                breaks,
                n_pts,
                eval_pts,
            )
        )
        key = jr.split(key)[0]
        print(f"Step, Loss: {loss_value1+loss_value2}")

    return (
        key,
        model,
        optimizer,
        opt_state,
        suff_model,
        suff_optimizer,
        suff_opt_state,
        loss_value1,
        loss_value2,
        theta,
        y,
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
    breaks=None,
    n_pts=20,
    eval_pts=None,
):

    theta, y = generate_data_favi(32, True)

    model, suff_model, opt_state, suff_opt_state, loss_value1, loss_value2, key = (
        make_step_mdn(
            model,
            suff_model,
            theta,
            y,
            optimizer,
            opt_state,
            suff_optimizer,
            suff_opt_state,
            key,
            method,
            breaks,
            n_pts,
            eval_pts,
        )
    )

    key = jr.split(key)[0]
    return (
        key,
        model,
        optimizer,
        opt_state,
        suff_model,
        suff_optimizer,
        suff_opt_state,
        loss_value1,
        loss_value2,
        theta,
        y,
    )


@eqx.filter_jit
def chunk_array(arr, breaks):
    splitter = breaks[:-1]
    split_up = jnp.split(arr, splitter, axis=-1)
    res = []
    for i in range(4):
        slen = int(math.sqrt(split_up[i].shape[-1]))
        res.append(split_up[i].reshape(-1, slen, slen))
    to_return = [res[0], (res[1], res[2], res[3])]
    return to_return


def setup(cfg):
    seed = cfg.seed
    # device = "cuda:0"
    method = cfg.method
    key = jr.key(seed)
    key, model_key1, model_key2 = jax.random.split(key, 3)

    # Compute output dimension.
    n_pts_integral = cfg.interval_partition_size
    n_basis_fcns = 20
    eval_pts = jax.random.uniform(key, shape=(1, n_pts_integral, n_pts_integral))
    logger_string = cfg.logger_string
    log_dir = cfg.log_dir
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    if cfg.model == "unet":
        if method == "adaptive":
            cfg.unet.out_dim = n_basis_fcns
            unet_dict = cfg.my_transformer
            unet_dict.num_classes = n_basis_fcns
        elif method == "mdn":
            cfg.unet.out_dim = 5 * cfg.mdn_num_components
            unet_dict = cfg.my_transformer
            unet_dict.num_classes = 5 * cfg.mdn_num_components
        model = hydra.utils.instantiate(unet_dict)
        unet_dict.key = 456
        unet_dict.in_dim = 2
        suff_model = hydra.utils.instantiate(unet_dict)
    else:
        layer_sizes = cfg.mlp.layer_sizes
        if method == "adaptive":
            layer_sizes.append(n_basis_fcns)
        elif method == "mdn":
            layer_sizes.append(5 * cfg.mdn_num_components)

        model = MLP(layer_sizes, key=model_key1)
        layer_sizes[0] = 2
        suff_model = MLP(layer_sizes, key=model_key2)

    dummy_grid = jnp.linspace(-1, 1, n_pts_integral)
    vals = torch.tensor(np.array(dummy_grid))
    all_vals = torch.cartesian_prod(vals, vals)
    all_vals = jnp.array(all_vals.numpy())
    eval_pts = all_vals

    optimizer = optax.adamw(1e-5)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    suff_optimizer = optax.adamw(1e-5)
    suff_opt_state = optimizer.init(eqx.filter(suff_model, eqx.is_inexact_array))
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
        "n_grid_points": n_pts_integral,
        "n_basis_fcns": n_basis_fcns,
        "method": method,
        "breaks": None,
        "eval_pts": eval_pts,
        "logger_string": logger_string,
        "log_dir": log_dir,
        "log_freq": log_freq,
    }

    return (
        step_fn,
        key,
        model,
        optimizer,
        opt_state,
        suff_model,
        suff_optimizer,
        suff_opt_state,
        kwargs,
    )
