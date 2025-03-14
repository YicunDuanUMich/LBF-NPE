import jax
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.optim as optim
from data import CachedSimulatedDataModule

jax.config.update("jax_enable_x64", False)
import sys

import einops
import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import optax
from network import UNet

sys.path.append("../")
import functools

import cloudpickle
import matplotlib.pyplot as plt

# from scipy.interpolate import BSpline as ScipyBSpline
from splinex.splinex import BSpline, DeclanBSpline
from splinex.splinex.utils import clamp_ctrls, compute_knots


def load_model(model, filename):
    model = eqx.tree_deserialise_leaves(filename, model)
    return model


def save_model(model, filename):
    eqx.tree_serialise_leaves(filename, model)


def save_opt_state(opt, opt_state, i, filename="state.obj"):
    """Save an optimiser and its state for a model, to train later"""
    state = {"opt": opt, "opt_state": opt_state, "step": i}
    f = open(filename, "wb")
    cloudpickle.dump(state, f)
    f.close()


def load_opt_state(filename="state.obj"):
    f = open(filename, "rb")
    state = cloudpickle.load(f)
    f.close()
    return state


from functools import partial

from jax import custom_vjp


@custom_vjp
def clip_gradient(lo, hi, x):
    return x  # identity function


def clip_gradient_fwd(lo, hi, x):
    return x, (lo, hi)  # save bounds as residuals


def clip_gradient_bwd(res, g):
    lo, hi = res
    return (
        None,
        None,
        jnp.clip(g, lo, hi),
    )  # use None to indicate zero cotangents for lo and hi


clip_gradient.defvjp(clip_gradient_fwd, clip_gradient_bwd)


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
    temp = functools.partial(model.__call__, key=key)

    def to_vmap(y):
        y = clip_gradient(-10.0, 10.0, y)
        return temp(y)

    coeffs = jax.vmap(to_vmap)(y)
    spline_curve_vals, _, _ = my_spline(coeffs.T)
    exped = jnp.exp(spline_curve_vals)
    integrals = jax.numpy.trapezoid(exped, my_spline.t_values, axis=0)

    theta = einops.rearrange(theta, "b d 1 -> b d")
    to_one_hot = theta[:, 0].reshape(-1)
    one_hotted = one_hot_nearest_index(my_spline.t_values, to_one_hot)

    nums = jnp.diag(jnp.matmul(one_hotted, spline_curve_vals))
    results = -1 * nums + jnp.log(integrals)
    mask = to_one_hot != 0
    res = results * mask
    non_zero = jnp.count_nonzero(mask)
    return res.sum() / non_zero


@eqx.filter_jit
def make_step(model, theta, y, my_spline, optimizer, opt_state, key):
    loss_value, grads = eqx.filter_value_and_grad(vmap_gradient_computation1)(
        model, theta, y, my_spline, key
    )

    # if jnp.isnan(grads).any():
    #     print("Whoa! Nan in Gradients!")

    updates, opt_state = optimizer.update(
        grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)

    key, _ = jax.random.split(key)

    return model, opt_state, loss_value, key


def main():

    seed = 123
    device = "cuda"

    key = jr.key(seed)
    key, model_key = jax.random.split(key, 2)

    min_val = 0.0
    max_val = 3.0
    nknots = 60
    degree = 3
    n_grid_points = 300

    data_shape = (6, 4, 4)
    is_biggan = False
    dim_mults = [1, 1, 1]
    hidden_size = 32
    out_dim = nknots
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

    lr = 0.0001
    beta1 = 0.9
    beta2 = 0.999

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

    losses = []
    my_loader = CachedSimulatedDataModule(
        splits="0:80/80:90/90:100",
        batch_size=4,
        num_workers=4,
        cached_data_path="/data/scratch/declan/redshift/dc2/processed_dc2",
        train_transforms=[],
        nontrain_transforms=[],
    )

    my_loader._load_file_paths_and_slices()
    my_loader.setup("fit")
    train_loader = my_loader.train_dataloader()
    n_epochs = 2

    for i in range(n_epochs):
        j = 0
        for batch_idx, batch in enumerate(train_loader):
            j += 1
            slen = 4
            batch_images = einops.rearrange(
                batch["images"],
                "b c (l s1) (w s2) -> (b l w) c s1 s2",
                s1=slen,
                s2=slen,
            )
            batch_redshifts = batch["tile_catalog"]["redshifts"]
            batch_redshifts = einops.rearrange(
                batch_redshifts, "b n1 n2 max_obj d ->  (b n1 n2) max_obj d"
            )

            y = jnp.array(batch_images)
            theta = jnp.array(batch_redshifts)
            if j >= 40:
                break

            model, opt_state, loss, key = make_step(
                model, theta, y, my_spline, optimizer, opt_state, key
            )
            losses.append(loss)

            if batch_idx % 100 == 0:
                print(f"Epoch {i} Step {batch_idx}, Loss: {loss}")

        print("Saving model and state after epoch {}".format(i))
        save_model(model, "model.obj")
        save_opt_state(optimizer, opt_state, i, "state.obj")

    # Example

    model = load_model(model, "model.obj")
    to_vmap = functools.partial(model.__call__, key=key)
    coeffs = jax.vmap(to_vmap)(y)
    spline_curve_vals, _, _ = my_spline(coeffs.T)
    exped = jnp.exp(spline_curve_vals)
    theta = einops.rearrange(theta, "b d 1 -> b d")
    to_one_hot = theta[:, 0].reshape(-1)
    indices_to_check = jnp.where(to_one_hot != 0)[0]
    one_hotted = one_hot_nearest_index(my_spline.t_values, to_one_hot)
    for i in range(100):
        try:
            this_index = indices_to_check[i]
            plt.plot(my_spline.t_values, exped[:, this_index])
            plt.axvline(to_one_hot[this_index], c="r")
            plt.savefig("redshift_tile_{}.png".format(this_index))
            plt.clf()
        except:
            pass


if __name__ == "__main__":
    main()
