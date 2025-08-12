import functools
import os
import random
import copy

import numpy as np
import torch

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

from object_detection.utils import save_model, save_opt_state
from object_detection.simulate_data import generate_data_favi
from object_detection.val_step import adaptive_val_step


@eqx.filter_jit
def adaptive_vmap_grad_comp(model, theta, y, tr_dict):
    # Eval pts for Monte Carlo integration
    n_eval_pts = 20_000
    eval_pts = jax.random.uniform(tr_dict["key"], 
                                  (n_eval_pts, 2), 
                                  minval=0.0, 
                                  maxval=16.0)

    first_theta = theta[:, 0, :]
    second_theta = theta[:, 1, :]

    to_vmap = functools.partial(tr_dict["suff_model"].__call__, key=tr_dict["key"])
    bvec = jax.vmap(to_vmap)(eval_pts)  # (n_eval_pts, b_fn)

    to_vmap2 = functools.partial(model.__call__, key=tr_dict["key"])
    coeffs = jax.vmap(to_vmap2)(y)  # (b, b_fn)

    dotted = coeffs @ bvec.T  # (b, n_eval_pts)
    dotted = jnp.clip(dotted, min=-10.0, max=10.0)
    exped = jnp.exp(dotted)
    integrals = exped.sum(-1)

    to_vmap3 = functools.partial(tr_dict["suff_model"].__call__, key=tr_dict["key"])
    bvec_true_first = jax.vmap(to_vmap3)(first_theta)
    bvec_true_second = jax.vmap(to_vmap3)(second_theta)

    nums_first = jnp.sum(bvec_true_first * coeffs, axis=1)
    nums_second = jnp.sum(bvec_true_second * coeffs, axis=1)
    nums_first = jnp.clip(nums_first, min=-10.0, max=10.0)
    nums_second = jnp.clip(nums_first, min=-10.0, max=10.0)

    loss_first = (-1 * nums_first + jnp.log(integrals)).mean()
    loss_second = (-1 * nums_second + jnp.log(integrals)).mean()
    return loss_first + loss_second


@eqx.filter_jit
def adaptive_vmap_suff_grad_comp(suff_model, theta, y, tr_dict):
    # Eval pts for Monte Carlo integration
    n_eval_pts = 20_000
    eval_pts = jax.random.uniform(tr_dict["key"], 
                                  (n_eval_pts, 2), 
                                  minval=0.0, 
                                  maxval=16.0)

    first_theta = theta[:, 0, :]
    second_theta = theta[:, 1, :]

    to_vmap = functools.partial(suff_model.__call__, key=tr_dict["key"])
    bvec = jax.vmap(to_vmap)(eval_pts)

    to_vmap2 = functools.partial(tr_dict["model"].__call__, key=tr_dict["key"])
    coeffs = jax.vmap(to_vmap2)(y)

    dotted = coeffs @ bvec.T
    dotted = jnp.clip(dotted, min=-10.0, max=10.0)
    exped = jnp.exp(dotted)
    integrals = exped.sum(-1)

    to_vmap3 = functools.partial(suff_model.__call__, key=tr_dict["key"])
    bvec_true_first = jax.vmap(to_vmap3)(first_theta)
    bvec_true_second = jax.vmap(to_vmap3)(second_theta)
    nums_first = jnp.sum(bvec_true_first * coeffs, axis=1)
    nums_second = jnp.sum(bvec_true_second * coeffs, axis=1)
    nums_first = jnp.clip(nums_first, min=-10.0, max=10.0)
    nums_second = jnp.clip(nums_first, min=-10.0, max=10.0)

    loss_first = (-1 * nums_first + jnp.log(integrals)).mean()
    loss_second = (-1 * nums_second + jnp.log(integrals)).mean()
    return loss_first + loss_second


@eqx.filter_jit
def adaptive_make_step(
    theta,
    y,
    tr_dict,
):
    new_tr_dict = {}
    loss_value, grads = eqx.filter_value_and_grad(adaptive_vmap_grad_comp)(
        tr_dict["model"], theta, y, tr_dict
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
):
    new_tr_dict = {}
    # Take a gradient step for the sufficient statistic model
    loss_value, grads = eqx.filter_value_and_grad(adaptive_vmap_suff_grad_comp)(
        tr_dict["suff_model"], theta, y, tr_dict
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


def adaptive_step_method(
    tr_dict,
    global_steps_record,
    batch_size,
    k1, 
    k2,
    log_writer: SummaryWriter,
):  
    global_steps_record = copy.deepcopy(global_steps_record)
    for _ in range(k1):
        theta, images = generate_data_favi(batch_size)
        tr_dict, loss_value = adaptive_make_step(theta, images, tr_dict)
        log_writer.add_scalar("loss/train_model", loss_value.item(), global_step=global_steps_record["k1_steps"])
        global_steps_record["k1_steps"] += 1

    for _ in range(k2):
        theta, images = generate_data_favi(batch_size)
        tr_dict, loss_value = adaptive_make_step_suff(theta, images, tr_dict)
        log_writer.add_scalar("loss/train_suff_model", loss_value.item(), global_step=global_steps_record["k2_steps"])
        global_steps_record["k2_steps"] += 1
    return tr_dict, global_steps_record


def setup(cfg):
    seed = cfg.seed
    batch_size = cfg.batch_size
    val_batch_size = cfg.val_batch_size
    total_steps = cfg.total_steps

    key = jr.key(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    adaptive_k1 = cfg.adaptive_k1
    adaptive_k2 = cfg.adaptive_k2

    logger_string = cfg.logger_string
    log_dir = cfg.log_dir
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    exp_name = cfg.exp_name
    log_freq = cfg.log_freq
    log_writer = SummaryWriter(log_dir=Path(log_dir) / exp_name)

    coeff_model = hydra.utils.instantiate(cfg.coeff_model)
    suff_model = hydra.utils.instantiate(cfg.suff_model)

    if cfg.model_optimizer_type == "adamw":
        optimizer = optax.adamw(**cfg.model_optimizer_kwargs)
    elif cfg.model_optimizer_type == "sgd":
        optimizer = optax.sgd(**cfg.model_optimizer_kwargs)
    else:
        raise NotImplementedError()
    opt_state = optimizer.init(eqx.filter(coeff_model, eqx.is_inexact_array))

    if cfg.suff_model_optimizer_type == "adamw":
        suff_optimizer = optax.adamw(**cfg.suff_model_optimizer_kwargs)
    elif cfg.suff_model_optimizer_type == "sgd":
        suff_optimizer = optax.sgd(**cfg.suff_model_optimizer_kwargs)
    else:
        raise NotImplementedError()
    suff_opt_state = optimizer.init(eqx.filter(suff_model, eqx.is_inexact_array))

    step_fn = functools.partial(
        adaptive_step_method,
        batch_size=batch_size,
        k1=adaptive_k1,
        k2=adaptive_k2,
        log_writer=log_writer,
    )
    
    val_step_fn = functools.partial(
        adaptive_val_step,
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

    save_suff_model_fn = functools.partial(
        save_model,
        filename=f"{log_dir}/{logger_string}_suff_model.obj"
    )
    save_suff_opt_state_fn = functools.partial(
        save_opt_state,
        filename=f"{log_dir}/{logger_string}_suff_state.obj"
    )

    return {
        "step_fn": step_fn,
        "val_step_fn": val_step_fn,
        "save_model_fn": save_model_fn,
        "save_opt_state_fn": save_opt_state_fn,
        "save_suff_model_fn": save_suff_model_fn,
        "save_suff_opt_state_fn": save_suff_opt_state_fn,
        "total_steps": total_steps,
        "training_state_dict": {
            "key": key,
            "model": coeff_model,
            "optimizer": optimizer,
            "opt_state": opt_state,
            "suff_model": suff_model,
            "suff_optimizer": suff_optimizer,
            "suff_opt_state": suff_opt_state,
        },
        "log_freq": log_freq,
        "log_writer": log_writer,
    }
