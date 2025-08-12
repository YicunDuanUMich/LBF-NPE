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

from two_dim_examples.spiral.val_step import adaptive_val_step, mdn_val_step, nf_val_step
from two_dim_examples.spiral.ckpt_manager import AdaptiveCKPTManager, MDNCKPTManager, NFCKPTManager
from two_dim_examples.spiral.simulate_data import TwoDimSimulator, BandsSimulator, RingSimulator, SpiralSimulator


def tensor_to_jnp(tensor: torch.Tensor):
    return jnp.array(tensor.numpy())


@eqx.filter_jit
def adaptive_vmap_grad_comp(model, theta, y, tr_dict, dummy_grid, use_loss_weight):
    assert dummy_grid.ndim == 1
    eval_pts = tensor_to_jnp(torch.cartesian_prod(dummy_grid, dummy_grid))  # (n_pts * n_pts, 2)
    n_pts = dummy_grid.shape[0]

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
    integrated_temp = jnp.trapezoid(exped, tensor_to_jnp(dummy_grid), axis=-1)
    integrals = jnp.trapezoid(integrated_temp, tensor_to_jnp(dummy_grid), axis=-1)  # (b, )

    # assert not jnp.any(jnp.isnan(integrals))
    # assert not jnp.any(jnp.isnan(jnp.log(integrals)))
    # assert not jnp.any(jnp.isinf(jnp.log(integrals)))

    # Compute the dot product next
    to_vmap3 = functools.partial(tr_dict["suff_model"].__call__, key=tr_dict["key"])
    if use_loss_weight:
        dist_loss_weight = 1 + 200 * jnp.sqrt((theta ** 2).sum(axis=-1))  # (b, )
    else:
        dist_loss_weight = jnp.ones_like(theta[..., 0])
    bvec_true = jax.vmap(to_vmap3)(theta)  # (b, b_fn)
    nums = jnp.sum(bvec_true * coeffs, axis=-1)  # (b, )
    nums = jnp.clip(nums, min=-10.0, max=10.0)
    loss = (dist_loss_weight * (-1 * nums + jnp.log(integrals))).mean()
    # assert not jnp.isnan(loss)
    return loss


@eqx.filter_jit
def adaptive_vmap_suff_grad_comp(suff_model, theta, y, tr_dict, dummy_grid, use_loss_weight):
    assert dummy_grid.ndim == 1
    eval_pts = tensor_to_jnp(torch.cartesian_prod(dummy_grid, dummy_grid))  # (n_pts * n_pts, 2)
    n_pts = dummy_grid.shape[0]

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
    integrated_temp = jnp.trapezoid(exped, tensor_to_jnp(dummy_grid), axis=-1)
    integrals = jnp.trapezoid(integrated_temp, tensor_to_jnp(dummy_grid), axis=-1)
    # assert not jnp.any(jnp.isnan(integrals))
    # assert not jnp.any(jnp.isnan(jnp.log(integrals)))
    # assert not jnp.any(jnp.isinf(jnp.log(integrals)))

    # Compute the dot product next
    to_vmap3 = functools.partial(suff_model.__call__, key=tr_dict["key"])
    if use_loss_weight:
        dist_loss_weight = 1 + 200 * jnp.sqrt((theta ** 2).sum(axis=-1))  # (b, )
    else:
        dist_loss_weight = jnp.ones_like(theta[..., 0])
    bvec_true = jax.vmap(to_vmap3)(theta)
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
def nf_vmap_grad_comp(model, theta, y, use_loss_weight):
    log_prob = jax.vmap(model.log_prob, in_axes=(0, 0))(theta, y)
    if use_loss_weight:
        dist_loss_weight = 1 + 200 * jnp.sqrt((theta ** 2).sum(axis=-1))  # (b, )
    else:
        dist_loss_weight = jnp.ones_like(theta[..., 0])
    return -1 * (dist_loss_weight * log_prob).mean()


@eqx.filter_jit
def adaptive_make_step(
    theta,
    y,
    tr_dict,
    dummy_grid,
    use_loss_weight,
):
    new_tr_dict = {}
    loss_value, grads = eqx.filter_value_and_grad(adaptive_vmap_grad_comp)(
        tr_dict["model"], theta, y, tr_dict, dummy_grid, use_loss_weight,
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
    dummy_grid,
    use_loss_weight,
):
    new_tr_dict = {}
    # Take a gradient step for the sufficient statistic model
    loss_value, grads = eqx.filter_value_and_grad(adaptive_vmap_suff_grad_comp)(
        tr_dict["suff_model"], theta, y, tr_dict, dummy_grid, use_loss_weight,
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


@eqx.filter_jit
def nf_make_step(
    theta,
    y,
    tr_dict,
    use_loss_weight
):
    new_tr_dict = {}
    # Take a gradient step for the parameter model
    loss_value, grads = eqx.filter_value_and_grad(nf_vmap_grad_comp)(
        tr_dict["model"], theta, y, use_loss_weight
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
    data_simulator: TwoDimSimulator,
    batch_size,
    k1, 
    k2,
    dummy_grid,
    use_loss_weight,
    log_writer: SummaryWriter,
):  
    global_steps_record = copy.deepcopy(global_steps_record)
    for _ in range(k1):
        latent_variables, y = data_simulator.generate_data_favi(batch_size)
        tr_dict, loss_value = adaptive_make_step(latent_variables["theta"], 
                                                    y, 
                                                    tr_dict, 
                                                    dummy_grid,
                                                    use_loss_weight)
        log_writer.add_scalar("loss/train_model", loss_value.item(), global_step=global_steps_record["k1_steps"])
        global_steps_record["k1_steps"] += 1

    for _ in range(k2):
        latent_variables, y = data_simulator.generate_data_favi(batch_size)
        tr_dict, loss_value = adaptive_make_step_suff(latent_variables["theta"], 
                                                        y, 
                                                        tr_dict, 
                                                        dummy_grid,
                                                        use_loss_weight)
        log_writer.add_scalar("loss/train_suff_model", loss_value.item(), global_step=global_steps_record["k2_steps"])
        global_steps_record["k2_steps"] += 1

    return tr_dict, global_steps_record


def mdn_step_method(
    tr_dict,
    global_steps_record,
    data_simulator: TwoDimSimulator,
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
        log_writer.add_scalar("loss/train_mdn_model", loss_value.item(), global_step=global_steps_record["k1_steps"])
        global_steps_record["k1_steps"] += 1
    return tr_dict, global_steps_record


def nf_step_method(
    tr_dict,
    global_steps_record,
    data_simulator: TwoDimSimulator,
    batch_size,
    k,
    use_loss_weight,
    log_writer: SummaryWriter,
):  
    global_steps_record = copy.deepcopy(global_steps_record)
    for _ in range(k):
        latent_variables, y = data_simulator.generate_data_favi(batch_size)
        tr_dict, loss_value = nf_make_step(latent_variables["theta"],
                                            y,
                                            tr_dict,
                                            use_loss_weight)
        log_writer.add_scalar("loss/train_nf_model", loss_value.item(), global_step=global_steps_record["k1_steps"])
        global_steps_record["k1_steps"] += 1
    return tr_dict, global_steps_record


def adaptive_setup(cfg):
    coeff_model = hydra.utils.instantiate(cfg.coeff_model)
    suff_model = hydra.utils.instantiate(cfg.suff_model)

    dummy_grid = torch.linspace(cfg.adaptive_train_grid_start_point, 
                                cfg.adaptive_train_grid_end_point, 
                                cfg.adaptive_train_grid_n_pts)
    step_fn = functools.partial(
                adaptive_step_method,
                batch_size=cfg.batch_size,
                k1=cfg.adaptive_k1,
                k2=cfg.adaptive_k2,
                dummy_grid=dummy_grid,
                use_loss_weight=cfg.adaptive_use_loss_weight,
            )
    
    if cfg.coeff_model_optimizer_type == "adamw":
        optimizer = optax.adamw
    elif cfg.coeff_model_optimizer_type == "sgd":
        optimizer = optax.sgd
    else:
        raise NotImplementedError()
    optimizer = optimizer(**cfg.coeff_model_optimizer_kwargs)
    opt_state = optimizer.init(eqx.filter(coeff_model, eqx.is_inexact_array))

    if cfg.suff_model_optimizer_type == "adamw":
        suff_optimizer = optax.adamw(**cfg.suff_model_optimizer_kwargs)
    elif cfg.suff_model_optimizer_type == "sgd":
        suff_optimizer = optax.sgd(**cfg.suff_model_optimizer_kwargs)
    else:
        raise NotImplementedError()
    suff_opt_state = optimizer.init(eqx.filter(suff_model, eqx.is_inexact_array))

    val_dummy_grid = torch.linspace(cfg.val_grid_start_point, 
                                    cfg.val_grid_end_point,
                                    cfg.val_grid_n_pts)
    val_step = functools.partial(
        adaptive_val_step,
        batch_size=cfg.val_batch_size,
        seed=cfg.seed,
        val_dummy_grid=val_dummy_grid
    )
    return {
        "model": coeff_model,
        "optimizer": optimizer,
        "opt_state": opt_state,
        "suff_model": suff_model,
        "suff_optimizer": suff_optimizer,
        "suff_opt_state": suff_opt_state,
    }, step_fn, val_step, AdaptiveCKPTManager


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
    }, step_fn, val_step, MDNCKPTManager


def normalizing_flow_setup(cfg):
    nf_model = hydra.utils.instantiate(cfg.nf_model)
    step_fn = functools.partial(
                nf_step_method,
                batch_size=cfg.batch_size,
                k=cfg.nf_k,
                use_loss_weight=cfg.nf_use_loss_weight,
              )
    if cfg.nf_model_optimizer_type == "adamw":
        optimizer = optax.adamw
    elif cfg.nf_model_optimizer_type == "sgd":
        optimizer = optax.sgd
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
    }, step_fn, val_step, NFCKPTManager


def setup(cfg):
    task = cfg.task
    seed = cfg.seed
    method = cfg.method

    if task == "bands":
        data_simulator = BandsSimulator(sigma=0.1)
    elif task == "ring":
        data_simulator = RingSimulator(sigma=0.1)
    elif task == "spiral":
        data_simulator = SpiralSimulator(sigma=0.01)
    else:
        raise NotImplementedError()

    key = jr.key(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    log_dir = cfg.log_dir
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    exp_name = cfg.exp_name
    log_freq = cfg.log_freq
    log_writer = SummaryWriter(log_dir=Path(log_dir) / exp_name)

    if method == "adaptive":
        tr_dict, step_fn, val_step, ckpt_manager = adaptive_setup(cfg)
    elif method == "mdn":
        tr_dict, step_fn, val_step, ckpt_manager = mdn_setup(cfg)
    elif method == "nf":
        tr_dict, step_fn, val_step, ckpt_manager = normalizing_flow_setup(cfg)
    else:
        raise NotImplementedError()
    step_fn = functools.partial(step_fn, 
                                log_writer=log_writer,
                                data_simulator=data_simulator)
    checkpoint_fn = ckpt_manager(log_path=log_dir, exp_name=exp_name, best_metric_lower_better=True).save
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
