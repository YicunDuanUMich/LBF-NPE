import os
import random
import copy

import einops
import hydra
import numpy as np
import torch

import functools

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

from numpyro import distributions as dist

from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

from two_dim_examples.spiral.network import MLP
from two_dim_examples.spiral.val_step import val_step
from two_dim_examples.spiral.utils import save_model, save_opt_state
from two_dim_examples.spiral.simulate_data import generate_data_favi


@eqx.filter_jit
def adaptive_vmap_grad_comp(model, theta, y, tr_dict, n_pts, eval_pts, dummy_grid):
    # Compute the integral first
    to_vmap = functools.partial(tr_dict["suff_model"].__call__, key=tr_dict["key"])
    bvec = jax.vmap(to_vmap)(eval_pts)  # (n_pts * n_pts, b_fn)
    to_vmap2 = functools.partial(model.__call__, key=tr_dict["key"])
    coeffs = jax.vmap(to_vmap2)(y)  # (b, b_fn)
    dotted = coeffs @ bvec.T  # (b, n_pts * n_pts)
    dotted = jnp.clip(dotted, min=-10.0, max=10.0)
    exped = jnp.exp(dotted)
    exped = einops.rearrange(
        exped, "b (dim1 dim2) -> b dim1 dim2", dim1=n_pts, dim2=n_pts
    )
    integrated_temp = jnp.trapezoid(exped, dummy_grid, axis=-1)
    integrals = jnp.trapezoid(integrated_temp, dummy_grid, axis=-1)  # (b, )

    # assert not jnp.any(jnp.isnan(integrals))
    # assert not jnp.any(jnp.isnan(jnp.log(integrals)))
    # assert not jnp.any(jnp.isinf(jnp.log(integrals)))

    # Compute the dot product next
    to_vmap3 = functools.partial(tr_dict["suff_model"].__call__, key=tr_dict["key"])
    dist_loss_weight = 1 + 200 * jnp.sqrt((theta ** 2).sum(axis=-1))  # (angle_repeat, b)
    theta = einops.rearrange(theta, "a b two -> (a b) two")
    bvec_true = jax.vmap(to_vmap3)(theta)  # (angle_repeat * b, b_fn)
    bvec_true = einops.rearrange(bvec_true, "(a b) b_fn -> a b b_fn", b=coeffs.shape[0])
    nums = jnp.sum(bvec_true * coeffs, axis=-1)  # (angle_repeat, b)
    nums = jnp.clip(nums, min=-10.0, max=10.0)
    loss = (dist_loss_weight * (-1 * nums + jnp.log(integrals))).mean()
    # assert not jnp.isnan(loss)
    return loss


@eqx.filter_jit
def adaptive_vmap_suff_grad_comp(suff_model, theta, y, tr_dict, n_pts, eval_pts, dummy_grid):
    # Compute the integral first
    to_vmap = functools.partial(suff_model.__call__, key=tr_dict["key"])
    bvec = jax.vmap(to_vmap)(eval_pts)  # (n_pts * n_pts, b_fn)
    to_vmap2 = functools.partial(tr_dict["model"].__call__, key=tr_dict["key"])
    coeffs = jax.vmap(to_vmap2)(y)
    dotted = coeffs @ bvec.T  # (b, n_pts * n_pts)
    dotted = jnp.clip(dotted, min=-10.0, max=10.0)
    exped = jnp.exp(dotted)
    exped = einops.rearrange(
        exped, "b (dim1 dim2) -> b dim1 dim2", dim1=n_pts, dim2=n_pts
    )
    integrated_temp = jnp.trapezoid(exped, dummy_grid, axis=-1)
    integrals = jnp.trapezoid(integrated_temp, dummy_grid, axis=-1)
    # assert not jnp.any(jnp.isnan(integrals))
    # assert not jnp.any(jnp.isnan(jnp.log(integrals)))
    # assert not jnp.any(jnp.isinf(jnp.log(integrals)))

    # Compute the dot product next
    to_vmap3 = functools.partial(suff_model.__call__, key=tr_dict["key"])
    dist_loss_weight = 1 + 200 * jnp.sqrt((theta ** 2).sum(axis=-1))  # (angle_repeat, b)
    theta = einops.rearrange(theta, "a b b_fn -> (a b) b_fn")
    bvec_true = jax.vmap(to_vmap3)(theta)
    bvec_true = einops.rearrange(bvec_true, "(a b) b_fn -> a b b_fn", b=coeffs.shape[0])
    nums = jnp.sum(bvec_true * coeffs, axis=-1)
    nums = jnp.clip(nums, min=-10.0, max=10.0)
    loss = (dist_loss_weight * (-1 * nums + jnp.log(integrals))).mean()
    # assert not jnp.isnan(loss)
    return loss


@eqx.filter_jit
def mdn_vmap_grad_comp(model, theta, y, tr_dict):
    to_vmap = functools.partial(model.__call__, key=tr_dict["key"])
    params = jax.vmap(to_vmap)(y)
    n_comp = params.shape[-1] // 5
    mus = params[..., : 2 * n_comp]
    sigmas = jnp.exp(params[..., 2 * n_comp : 4 * n_comp])
    pis = jax.nn.softmax(params[..., 4 * n_comp :])
    mus = mus.reshape(-1, n_comp, 2)
    sigmas = sigmas.reshape(-1, n_comp, 2)
    pis = pis.reshape(-1, n_comp)

    reshaped = einops.rearrange(sigmas, "b n_comp d -> (b n_comp) d")
    cov_matrices = jax.vmap(lambda x: jnp.diag(x))(reshaped)
    cov_matrices = einops.rearrange(
        cov_matrices, "(b n_comp) d1 d2 -> b n_comp d1 d2", n_comp=n_comp
    )

    mixing_dist = dist.Categorical(probs=pis)
    component_dist = dist.MultivariateNormal(loc=mus, scale_tril=cov_matrices)
    mixture = dist.MixtureSameFamily(mixing_dist, component_dist)
    loss = -1 * mixture.log_prob(theta).mean()
    # assert not jnp.isnan(loss)
    return loss


@eqx.filter_jit
def adaptive_make_step(
    theta,
    y,
    tr_dict,
    n_pts,
    eval_pts,
    dummy_grid
):
    new_tr_dict = {}
    loss_value, grads = eqx.filter_value_and_grad(adaptive_vmap_grad_comp)(
        tr_dict["model"], theta, y, tr_dict, n_pts, eval_pts, dummy_grid
    )
    # assert not jnp.isnan(grads)
    model_updates, new_tr_dict["opt_state"] = tr_dict["optimizer"].update(
        grads, tr_dict["opt_state"], eqx.filter(tr_dict["model"], eqx.is_array)
    )
    new_tr_dict["model"] = eqx.apply_updates(tr_dict["model"], model_updates)
    new_tr_dict["key"] = jr.split(tr_dict["key"])[0]
    for k, v in tr_dict.items():
        if k not in new_tr_dict:
            new_tr_dict[k] = v
    return new_tr_dict, loss_value


@eqx.filter_jit
def adaptive_make_step_suff(
    theta,
    y,
    tr_dict,
    n_pts,
    eval_pts,
    dummy_grid
):
    new_tr_dict = {}
    # Take a gradient step for the sufficient statistic model
    loss_value, grads = eqx.filter_value_and_grad(adaptive_vmap_suff_grad_comp)(
        tr_dict["suff_model"], theta, y, tr_dict, n_pts, eval_pts, dummy_grid
    )
    # assert not jnp.isnan(grads)
    suff_model_updates, new_tr_dict["suff_opt_state"] = tr_dict["suff_optimizer"].update(
        grads, tr_dict["suff_opt_state"], eqx.filter(tr_dict["suff_model"], eqx.is_array)
    )
    new_tr_dict["suff_model"] = eqx.apply_updates(tr_dict["suff_model"], suff_model_updates)
    new_tr_dict["key"] = jr.split(tr_dict["key"])[0]
    for k, v in tr_dict.items():
        if k not in new_tr_dict:
            new_tr_dict[k] = v
    return new_tr_dict, loss_value


@eqx.filter_jit
def mdn_make_step(
    theta,
    y,
    tr_dict,
):
    new_tr_dict = {}
    # Take a gradient step for the parameter model
    loss_value, grads = eqx.filter_value_and_grad(mdn_vmap_grad_comp)(
        tr_dict["model"], theta, y, tr_dict,
    )

    model_updates, new_tr_dict["opt_state"] = tr_dict["optimizer"].update(
        grads, tr_dict["opt_state"], eqx.filter(tr_dict["model"], eqx.is_array)
    )
    new_tr_dict["model"] = eqx.apply_updates(tr_dict["model"], model_updates)
    new_tr_dict["key"] = jr.split(tr_dict["key"])[0]
    for k, v in tr_dict.items():
        if k not in new_tr_dict:
            new_tr_dict[k] = v
    return new_tr_dict, loss_value


def adaptive_step_method(
    tr_dict,
    global_steps_record,
    batch_size,
    k1, 
    k2,
    n_pts,
    eval_pts,
    dummy_grid,
    log_writer: SummaryWriter,
):  
    global_steps_record = copy.deepcopy(global_steps_record)
    for _ in range(k1):
        latent_variables, y = generate_data_favi(batch_size)
        tr_dict, loss_value = adaptive_make_step(latent_variables["theta"], 
                                                    y, 
                                                    tr_dict, 
                                                    n_pts, 
                                                    eval_pts,
                                                    dummy_grid)
        log_writer.add_scalar("loss/train_model", loss_value.item(), global_step=global_steps_record["k1_steps"])
        global_steps_record["k1_steps"] += 1

    for _ in range(k2):
        latent_variables, y = generate_data_favi(batch_size)
        tr_dict, loss_value = adaptive_make_step_suff(latent_variables["theta"], 
                                                        y, 
                                                        tr_dict, 
                                                        n_pts, 
                                                        eval_pts,
                                                        dummy_grid)
        log_writer.add_scalar("loss/train_suff_model", loss_value.item(), global_step=global_steps_record["k2_steps"])
        global_steps_record["k2_steps"] += 1
    
    return tr_dict, global_steps_record

def mdn_step_method(
    tr_dict,
    global_steps_record,
    batch_size,
    log_writer: SummaryWriter,
):  
    global_steps_record = copy.deepcopy(global_steps_record)
    latent_variables, y = generate_data_favi(batch_size)
    tr_dict, loss_value = mdn_make_step(latent_variables["theta"],
                                        y,
                                        tr_dict)
    log_writer.add_scalar("loss/train_mdn_model", loss_value.item(), global_step=global_steps_record["mdn_steps"])
    global_steps_record["mdn_steps"] += 1

    return tr_dict, global_steps_record


def setup(cfg):
    seed = cfg.seed
    batch_size = cfg.batch_size
    val_batch_size = cfg.val_batch_size
    total_steps = cfg.total_steps
    method = cfg.method

    key = jr.key(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    key, model_key1, model_key2 = jax.random.split(key, 3)

    # Compute output dimension.
    adaptive_n_pts_integral = cfg.adaptive_interval_partition_size
    adaptive_n_basis_fcns = cfg.adaptive_n_basis_fcns
    adaptive_k1 = cfg.adaptive_k1
    adaptive_k2 = cfg.adaptive_k2
    mdn_num_components = cfg.mdn_num_components

    logger_string = cfg.logger_string
    log_dir = cfg.log_dir
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    exp_name = cfg.exp_name
    log_freq = cfg.log_freq

    model = None
    suff_model = None
    if cfg.model == "transformer":
        transformer_dict = cfg.my_transformer
        suff_transformer_dict = cfg.my_suff_transformer
        if method == "adaptive":
            transformer_dict.num_classes = adaptive_n_basis_fcns
            suff_transformer_dict.num_classes = adaptive_n_basis_fcns
            model = hydra.utils.instantiate(transformer_dict)
            suff_model = hydra.utils.instantiate(suff_transformer_dict)
        elif method == "mdn":
            transformer_dict.num_classes = 5 * mdn_num_components
            model = hydra.utils.instantiate(transformer_dict)
        else:
            raise NotImplementedError()
    elif cfg.model == "mlp":
        layer_sizes = cfg.my_mlp.layer_sizes
        suff_layer_sizes = cfg.my_suff_mlp.layer_sizes
        if method == "adaptive":
            layer_sizes.append(adaptive_n_basis_fcns)
            suff_layer_sizes.append(adaptive_n_basis_fcns)
            model = MLP(layer_sizes, key=model_key1)
            suff_model = MLP(suff_layer_sizes, key=model_key2)
        elif method == "mdn":
            layer_sizes.append(5 * mdn_num_components)
            model = MLP(layer_sizes, key=model_key1)
        else:
            raise NotImplementedError()
        
    else:
        raise NotImplementedError()

    dummy_grid = torch.linspace(-3, 3, adaptive_n_pts_integral)
    eval_pts = jnp.array(torch.cartesian_prod(dummy_grid, dummy_grid).numpy())  # (n_pts * n_pts, 2)

    if cfg.model_optimizer_type == "adamw":
        optimizer = optax.adamw(**cfg.model_optimizer_kwargs)
    elif cfg.model_optimizer_type == "sgd":
        optimizer = optax.sgd(**cfg.model_optimizer_kwargs)
    else:
        raise NotImplementedError()
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    if cfg.suff_model_optimizer_type == "adamw":
        suff_optimizer = optax.adamw(**cfg.suff_model_optimizer_kwargs)
    elif cfg.suff_model_optimizer_type == "sgd":
        suff_optimizer = optax.sgd(**cfg.suff_model_optimizer_kwargs)
    else:
        raise NotImplementedError()
    suff_opt_state = optimizer.init(eqx.filter(suff_model, eqx.is_inexact_array))

    log_writer = SummaryWriter(log_dir=Path(log_dir) / exp_name)

    if method == "adaptive":
        step_fn = functools.partial(
            adaptive_step_method,
            batch_size=batch_size,
            k1=adaptive_k1,
            k2=adaptive_k2,
            n_pts=adaptive_n_pts_integral,
            eval_pts=eval_pts,
            dummy_grid=jnp.array(dummy_grid.numpy()),
            log_writer=log_writer,
        )
    elif method == "mdn":
        step_fn = functools.partial(
            mdn_step_method,
            batch_size=batch_size,
            log_writer=log_writer,
        )
    else:
        raise NotImplementedError()

    val_step_fn = functools.partial(
        val_step,
        method=method,
        batch_size=val_batch_size,
        seed=seed,
        log_writer=log_writer,
    )
    save_model_fn = functools.partial(
        save_model,
        filename=f"{log_dir}/{logger_string}_model.obj"
    )
    save_opt_state_fn = functools.partial(
        save_opt_state,
        filename=f"{log_dir}/{logger_string}_state.obj"
    )

    return {
        "method": method,
        "step_fn": step_fn,
        "val_step_fn": val_step_fn,
        "save_model_fn": save_model_fn,
        "save_opt_state_fn": save_opt_state_fn,
        "total_steps": total_steps,
        "training_state_dict": {
            "key": key,
            "model": model,
            "optimizer": optimizer,
            "opt_state": opt_state,
            "suff_model": suff_model,
            "suff_optimizer": suff_optimizer,
            "suff_opt_state": suff_opt_state,
        },
        "log_freq": log_freq,
        "log_writer": log_writer,
    }
