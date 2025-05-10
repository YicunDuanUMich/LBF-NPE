import os
import random
import copy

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

from new_sine_toy.val_step import adaptive_val_step, mdn_val_step, nf_val_step
from new_sine_toy.utils import save_model, save_opt_state
from new_sine_toy.simulate_data import OneDimSimulator, SineSimulator

from splinex.splinex import DeclanBSpline


def tensor_to_jnp(tensor: torch.Tensor):
    return jnp.array(tensor.numpy())

@eqx.filter_jit
def one_hot_nearest_index(grid: jnp.ndarray, values: jnp.ndarray) -> jnp.ndarray:
    diff = jnp.abs(grid[:, None] - values[None, :])  # (len(grid), len(values))
    closest_indices = jnp.argmin(diff, axis=0)  # Shape: (len(values),)
    return jax.nn.one_hot(
        closest_indices, grid.shape[0]
    )  # Shape: (len(values), len(grid))


@eqx.filter_jit
def adaptive_vmap_grad_comp(model, theta, y, b_spline):
    coeffs = jax.vmap(model)(y)
    spline_curve_vals = b_spline(coeffs.T)[0]
    exped = jnp.exp(spline_curve_vals)

    integrals = jax.numpy.trapezoid(exped, b_spline.t_values, axis=0)

    one_hotted = one_hot_nearest_index(b_spline.t_values, theta.reshape(-1))
    nums = jnp.diag(jnp.matmul(one_hotted, spline_curve_vals))
    return (-1 * nums + jnp.log(integrals)).mean()


@eqx.filter_jit
def mdn_vmap_grad_comp(model, theta, y):
    params = jax.vmap(model)(y)
    n_comp = params.shape[-1] // 3
    mus = params[..., :n_comp]
    sigmas = jnp.exp(params[..., n_comp : 2 * n_comp])
    pis = jax.nn.softmax(params[..., 2 * n_comp :])

    mixing_dist = dist.Categorical(probs=pis)
    component_dist = dist.Normal(loc=mus, scale=sigmas)
    mixture = dist.MixtureSameFamily(mixing_dist, component_dist)
    return -1 * mixture.log_prob(theta.reshape(-1)).mean()


@eqx.filter_jit
def nf_vmap_grad_comp(model, theta, y):
    log_prob = jax.vmap(model.log_prob, in_axes=(0, 0))(theta, y)
    return -1 * log_prob.mean()


@eqx.filter_jit
def adaptive_make_step(
    theta,
    y,
    tr_dict,
    b_spline,
):
    new_tr_dict = {}
    loss_value, grads = eqx.filter_value_and_grad(adaptive_vmap_grad_comp)(
        tr_dict["model"], theta, y, b_spline,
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
def mdn_make_step(
    theta,
    y,
    tr_dict,
):
    new_tr_dict = {}
    # Take a gradient step for the parameter model
    loss_value, grads = eqx.filter_value_and_grad(mdn_vmap_grad_comp)(
        tr_dict["model"], theta, y,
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


@eqx.filter_jit
def nf_make_step(
    theta,
    y,
    tr_dict,
):
    new_tr_dict = {}
    # Take a gradient step for the parameter model
    theta_w_dummy = jnp.concat([theta, jr.normal(tr_dict["key"], theta.shape)], axis=-1)
    loss_value, grads = eqx.filter_value_and_grad(nf_vmap_grad_comp)(
        tr_dict["model"], theta_w_dummy, y,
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
    data_simulator: OneDimSimulator,
    batch_size,
    k, 
    b_spline,
    log_writer: SummaryWriter,
):  
    global_steps_record = copy.deepcopy(global_steps_record)
    for _ in range(k):
        latent_variables, y = data_simulator.generate_data_favi(batch_size)
        tr_dict, loss_value = adaptive_make_step(latent_variables["theta"], 
                                                    y, 
                                                    tr_dict, 
                                                    b_spline)
        log_writer.add_scalar("loss/train_model", 
                              loss_value.item(), 
                              global_step=global_steps_record["steps"])
        global_steps_record["steps"] += 1
    return tr_dict, global_steps_record


def mdn_step_method(
    tr_dict,
    global_steps_record,
    data_simulator: OneDimSimulator,
    batch_size,
    k,
    log_writer: SummaryWriter,
):  
    global_steps_record = copy.deepcopy(global_steps_record)
    for _ in range(k):
        latent_variables, y = data_simulator.generate_data_favi(batch_size)
        tr_dict, loss_value = mdn_make_step(latent_variables["theta"],
                                            y,
                                            tr_dict)
        log_writer.add_scalar("loss/train_mdn_model", loss_value.item(), global_step=global_steps_record["steps"])
        global_steps_record["steps"] += 1
    return tr_dict, global_steps_record


def nf_step_method(
    tr_dict,
    global_steps_record,
    data_simulator: OneDimSimulator,
    batch_size,
    k,
    log_writer: SummaryWriter,
):  
    global_steps_record = copy.deepcopy(global_steps_record)
    for _ in range(k):
        latent_variables, y = data_simulator.generate_data_favi(batch_size)
        tr_dict, loss_value = nf_make_step(latent_variables["theta"],
                                            y,
                                            tr_dict)
        log_writer.add_scalar("loss/train_nf_model", loss_value.item(), global_step=global_steps_record["steps"])
        global_steps_record["steps"] += 1
    return tr_dict, global_steps_record


def adaptive_checkpoint_fn(tr_dict, i, filename_prefix):
    save_model(tr_dict["model"], filename=filename_prefix + "_coeff_model.obj")
    save_opt_state(
        tr_dict["optimizer"], 
        tr_dict["opt_state"], 
        i, 
        filename=filename_prefix + "_coeff_opt_state.obj"
    )


def mdn_checkpoint_fn(tr_dict, i, filename_prefix):
    save_model(tr_dict["model"], filename=filename_prefix + "_mdn_model.obj")
    save_opt_state(
        tr_dict["optimizer"], 
        tr_dict["opt_state"], 
        i, 
        filename=filename_prefix + "_mdn_opt_state.obj"
    )


def nf_checkpoint_fn(tr_dict, i, filename_prefix):
    save_model(tr_dict["model"], filename=filename_prefix + "_nf_model.obj")
    save_opt_state(
        tr_dict["optimizer"], 
        tr_dict["opt_state"], 
        i, 
        filename=filename_prefix + "_nf_opt_state.obj"
    )


def adaptive_setup(cfg):
    coeff_model = hydra.utils.instantiate(cfg.coeff_model)
    b_spline = DeclanBSpline(
                    min_val=cfg.val_grid_start_point,
                    max_val=cfg.val_grid_end_point,
                    nknots=cfg.adaptive_n_basis_fcns,
                    n_grid_points=cfg.val_grid_n_pts,
                    degree=3, 
                    order=2,
                )
    step_fn = functools.partial(
                adaptive_step_method,
                batch_size=cfg.batch_size,
                k=cfg.adaptive_k,
                b_spline=b_spline
            )
    
    if cfg.coeff_model_optimizer_type == "adamw":
        optimizer = optax.adamw
    elif cfg.coeff_model_optimizer_type == "sgd":
        optimizer = optax.sgd
    elif cfg.coeff_model_optimizer_type == "adabelief":
        optimizer = optax.adabelief
    else:
        raise NotImplementedError()
    optimizer = optimizer(**cfg.coeff_model_optimizer_kwargs)
    opt_state = optimizer.init(eqx.filter(coeff_model, eqx.is_inexact_array))

    val_step = functools.partial(
        adaptive_val_step,
        batch_size=cfg.val_batch_size,
        seed=cfg.seed,
        b_spline=b_spline,
    )
    return {
        "model": coeff_model,
        "optimizer": optimizer,
        "opt_state": opt_state,
    }, step_fn, val_step, adaptive_checkpoint_fn


def mdn_setup(cfg):
    mdn_model = hydra.utils.instantiate(cfg.mdn_model)
    step_fn = functools.partial(
                mdn_step_method,
                batch_size=cfg.batch_size,
                k=cfg.mdn_k,
              )
    if cfg.mdn_model_optimizer_type == "adamw":
        optimizer = optax.adamw
    elif cfg.mdn_model_optimizer_type == "sgd":
        optimizer = optax.sgd
    elif cfg.mdn_model_optimizer_type == "adabelief":
        optimizer = optax.adabelief
    else:
        raise NotImplementedError()
    optimizer = optimizer(**cfg.mdn_model_optimizer_kwargs)
    opt_state = optimizer.init(eqx.filter(mdn_model, eqx.is_inexact_array))

    val_dummy_grid = torch.linspace(cfg.val_grid_start_point, 
                                    cfg.val_grid_end_point,
                                    cfg.val_grid_n_pts)
    val_step = functools.partial(
        mdn_val_step,
        batch_size=cfg.val_batch_size,
        seed=cfg.seed,
        val_dummy_grid=val_dummy_grid
    )
    return {
        "model": mdn_model,
        "optimizer": optimizer,
        "opt_state": opt_state,
    }, step_fn, val_step, mdn_checkpoint_fn


def normalizing_flow_setup(cfg):
    nf_model = hydra.utils.instantiate(cfg.nf_model)
    step_fn = functools.partial(
                nf_step_method,
                batch_size=cfg.batch_size,
                k=cfg.nf_k,
              )
    if cfg.nf_model_optimizer_type == "adamw":
        optimizer = optax.adamw
    elif cfg.nf_model_optimizer_type == "sgd":
        optimizer = optax.sgd
    elif cfg.nf_model_optimizer_type == "adabelief":
        optimizer = optax.adabelief
    else:
        raise NotImplementedError()
    optimizer = optimizer(**cfg.nf_model_optimizer_kwargs)
    opt_state = optimizer.init(eqx.filter(nf_model, eqx.is_inexact_array))

    val_dummy_grid = torch.linspace(cfg.val_grid_start_point, 
                                    cfg.val_grid_end_point,
                                    cfg.val_grid_n_pts)
    val_step = functools.partial(
        nf_val_step,
        batch_size=cfg.val_batch_size,
        seed=cfg.seed,
        val_dummy_grid=val_dummy_grid
    )
    return {
        "model": nf_model,
        "optimizer": optimizer,
        "opt_state": opt_state,
    }, step_fn, val_step, nf_checkpoint_fn


def setup(cfg):
    seed = cfg.seed
    method = cfg.method

    data_simulator = SineSimulator(sigma=0.1)

    key = jr.key(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    logger_string = cfg.logger_string
    log_dir = cfg.log_dir
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    exp_name = cfg.exp_name
    log_freq = cfg.log_freq
    log_writer = SummaryWriter(log_dir=Path(log_dir) / exp_name)

    if method == "adaptive":
        tr_dict, step_fn, val_step, checkpoint_fn = adaptive_setup(cfg)
    elif method == "mdn":
        tr_dict, step_fn, val_step, checkpoint_fn = mdn_setup(cfg)
    elif method == "nf":
        tr_dict, step_fn, val_step, checkpoint_fn = normalizing_flow_setup(cfg)
    else:
        raise NotImplementedError()
    step_fn = functools.partial(step_fn, 
                                log_writer=log_writer,
                                data_simulator=data_simulator)
    checkpoint_fn = functools.partial(checkpoint_fn, filename_prefix=f"{log_dir}/{logger_string}")
    val_step_fn = functools.partial(
        val_step,
        data_simulator=data_simulator,
        log_writer=log_writer,
    )
    return {
        "step_fn": step_fn,
        "val_step_fn": val_step_fn,
        "checkpoint_fn": checkpoint_fn,
        "total_epochs": cfg.total_epochs,
        "training_state_dict": {
            "key": key,
            **tr_dict,
        },
        "log_freq": log_freq,
        "log_writer": log_writer,
    }
