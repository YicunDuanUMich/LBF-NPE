import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import math
import jaxwt
import torch
import torch.distributions as D
import einops


def get_p(r, a):
    one = r * torch.cos(a) + 0.25
    two = r * torch.sin(a)
    return torch.stack([one, two])


def get_x(r, a, theta):
    p_val = get_p(r, a)
    new1 = -1 * torch.sum(theta, -1).abs() / math.sqrt(2)
    new2 = (-1 * theta[..., 0] + theta[..., 1]) / math.sqrt(2)
    new = torch.stack([new1, new2])
    return (p_val + new).T


def generate_data(n_pts, return_theta=False):
    prior = D.Uniform(torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 1.0]))
    a_dist = D.Uniform(-math.pi / 2, math.pi / 2)
    r_dist = D.Normal(0.1, 0.01)

    theta, a, r = (
        prior.sample((n_pts,)),
        a_dist.sample((n_pts,)),
        r_dist.sample((n_pts,)),
    )
    x = get_x(r, a, theta)
    if return_theta:
        return theta, x
    else:
        return x


def generate_data_favi(n_pts, return_theta=False, **kwargs):
    kwargs['device'] = 'cpu'
    prior = D.Uniform(torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 1.0]))
    a_dist = D.Uniform(-math.pi / 2, math.pi / 2)
    r_dist = D.Normal(0.1, 0.01)

    theta, a, r = (
        prior.sample((n_pts,)),
        a_dist.sample((n_pts,)),
        r_dist.sample((n_pts,)),
    )
    x = get_x(r, a, theta)
    theta = theta.to(kwargs["device"])
    x = x.to(kwargs["device"])
    if return_theta:
        x = einops.repeat(x, 'b d -> b 1 r d', r=2)
        return jnp.array(theta), jnp.array(x)
    else:
        return x
    

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions.multinomial import Multinomial
from scipy.interpolate import BSpline
import numpy as np
from torch.distributions import MultivariateNormal, Normal, RelaxedOneHotCategorical
import matplotlib.pyplot as plt
import functools
from torch.distributions import LogisticNormal
import einops
import jax.numpy as jnp
import jax
import numpy as np
import sys
sys.path.append('../../')
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from network import UNet
import math
import equinox as eqx
import jax.random as jr
import optax
from network import MLP
from pywt import wavedec, waverec
import itertools
import jaxwt
from math import prod

n_pts = 100
# vals = torch.tensor(np.array(jnp.linspace(-1, 1, n_pts)))
# eval_pts = torch.cartesian_prod(vals, vals)
key = jax.random.PRNGKey(0)
eval_pts = jax.random.uniform(key, shape=(1, n_pts, n_pts))
# eval_pts = jnp.array(eval_pts.numpy())
dummy_coeffs = jaxwt.wavedec2(eval_pts, 'haar', level=1)
back = jaxwt.waverec2(dummy_coeffs, 'haar')
shapes = []
for x in dummy_coeffs:
    if isinstance(x, tuple):
        for y in x:
            shapes.append(y.shape)
    else:
        shapes.append(x.shape)
prods = [prod(x) for x in shapes]
breaks = list(itertools.accumulate(prods))
total = sum(prods)


# dummy_shapes = [coeff.shape[0] for coeff in dummy_coeffs]

# total = sum(dummy_shapes)
# breaks = itertools.accumulate(dummy_shapes)

# batch_size = 32
# key = jax.random.PRNGKey(0)
# test = [jax.random.uniform(shape=(batch_size, shape), key=key) for shape in dummy_shapes]
# out = jaxwt.waverec(test, 'db1')


@eqx.filter_jit
def chunk_array(arr):
    # split_up = jnp.split(arr, [625, 1250, 1875, 2500, 5000, 7500], axis=-1)
    # res = []
    # for i in range(7):
    #     if i <= 3:
    #         res.append(split_up[i].reshape(-1,25,25))
    #     else:
    #         res.append(split_up[i].reshape(-1,50,50))
    # to_return = [res[0], (res[1], res[2], res[3]), (res[4], res[5], res[6])]
    # return to_return

    split_up = jnp.split(arr, [2500, 5000, 7500], axis=-1)
    res = []
    for i in range(4):
        res.append(split_up[i].reshape(-1,50,50))
    to_return = [res[0], (res[1], res[2], res[3])]
    return to_return
    


@eqx.filter_jit
def one_hot_nearest_index(grid: jnp.ndarray, values: jnp.ndarray) -> jnp.ndarray:
    diff = jnp.abs(grid[:, None] - values[None, :])  # (len(grid), len(values))
    closest_indices = jnp.argmin(diff, axis=0)  # Shape: (len(values),)
    one_hot = jax.nn.one_hot(closest_indices, grid.shape[0])  # Shape: (len(values), len(grid))
    return one_hot

@eqx.filter_jit
def vmap_gradient_computation(model, theta, y, key):
    n_pts = 100
    dummy_grid = jnp.linspace(-1, 1, n_pts)
    to_vmap = functools.partial(model.__call__, key=key)
    coeffs = jax.vmap(to_vmap)(y)
    # coeffs = jax.vmap(model)(y)
    split = chunk_array(coeffs)
    recon = jaxwt.waverec2(split, 'haar')
    exped = jnp.exp(recon)

    integrated_temp = jnp.trapezoid(exped, dummy_grid, axis=-1)
    integrals = jax.numpy.trapezoid(integrated_temp, dummy_grid, axis=-1)

    one_hotted1 = one_hot_nearest_index(dummy_grid, theta[:,0].reshape(-1))
    one_hotted2 = one_hot_nearest_index(dummy_grid, theta[:,1].reshape(-1))
    one_hot_matrix_batch = jnp.einsum('bi,bj->bij', one_hotted1, one_hotted2)
    nums = jnp.multiply(recon, one_hot_matrix_batch).sum(axis=(-1,-2))
    return (-1*nums + jnp.log(integrals)).mean()


@eqx.filter_jit
def make_step(model,theta, y, optimizer, opt_state, key):
    loss_value, grads = eqx.filter_value_and_grad(vmap_gradient_computation)(
        model, theta, y, key
    )
    updates, opt_state = optimizer.update(
        grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)
    key = jr.split(key)[0]
    return model, opt_state, loss_value, key


# @hydra.main(version_base=None, config_path="conf", config_name="mnist")
def main():
    # with initialize(version_base=None, config_path="conf"):
    #     cfg = compose(config_name="mnist")
    seed = 456
    device = 'cuda'
    # os.environ["CUDA_VISIBLE_DEVICES"] = str("7")  # comment this out if on CPU

    key = jr.key(seed)
    key, model_key = jax.random.split(key, 2)

    data_shape = (1,2,2)
    is_biggan = False
    dim_mults = [1,1,1]
    hidden_size = 32
    out_dim = 10000
    heads = 4
    dim_head = 64
    dropout_rate = 0.3
    num_res_blocks = 2
    attn_resolutions = [4,8,16]
    final_activation = None

    model = UNet(data_shape, is_biggan, dim_mults, hidden_size, out_dim, heads, dim_head, dropout_rate, num_res_blocks, attn_resolutions,key=model_key)
    # theta, y = generate_data_favi(32, True)
    # test = y[0]
    # out = model(test, key=key)

    # return

    
    # layers = [2, 512, 512, 512, nknots]
    # model = MLP(layers, model1_key)
    optimizer = optax.adabelief(1e-3)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    losses = []
    for i in range(100000):
        theta, y = generate_data_favi(32, True)
        model, opt_state, loss, key = make_step(
            model, theta, y, optimizer, opt_state, key
        )
        losses.append(loss)

        if i % 1 == 0:
            print(f"Step {i}, Loss: {loss}")

    for j in range(10):
        plot_point(j, theta, y, model)
        plt.show()

    # # Example
    # n_pts = 100
    # dummy_grid = jnp.linspace(-1, 1, n_pts)
    # coeffs = jax.vmap(model_dim1)(y)
    




    # split = chunk_array(coeffs)
    # recon = jaxwt.waverec(split, 'haar')
    # exped = jnp.exp(recon)
    # i = 19
    # plt.plot(jnp.linspace(-1, 1, n_pts), exped[i,:])
    # plt.axvline(theta[i][0], c='r')


    # vals = torch.tensor(np.array(my_spline.t_values))
    # coeffs1 = jax.vmap(model_dim1)(y)
    # spline_curve_vals1, _, _ = my_spline(coeffs1.T)
    # exped1 = jnp.exp(spline_curve_vals1)
    # coeffs2 = jax.vmap(model_dim2)(y)
    # spline_curve_vals2, _, _ = my_spline(coeffs2.T)
    # exped2 = jnp.exp(spline_curve_vals2)
    # i = 9
    # e1 = exped1[:,i]
    # e2 = exped2[:,i]

    
    # e1r = einops.repeat(e1, 'k1 -> (k1 k2)', k2=200)
    # e2r = einops.repeat(e2, 'k1 -> (k2 k1)', k2=200)
    # densities = jnp.multiply(e1r, e2r) # jnp.stack([e1r, e2r], axis=-1)
    # X, Y = torch.meshgrid(vals, vals)
    # Z = densities.reshape(X.shape)
    # fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(20,10))
    # ax[0].pcolormesh(
    #     X.cpu().numpy(), Y.cpu().numpy(), Z
    # )


    # eval_pts = torch.cartesian_prod(vals, vals)
    # lps = log_post(torch.tensor(np.array(y[i])), eval_pts)
    # X, Y = torch.meshgrid(vals, vals)
    # Z = lps.view(X.shape)
    # ax[1].pcolormesh(
    #     X.numpy(), Y.numpy(), Z.exp().numpy(), vmax=50.0
    # )
    # plt.show()
    # fig, ax = plt.subplots()
    # vals = torch.tensor(np.array(my_spline.t_values))
    # eval_pts = torch.cartesian_prod(vals, vals)
    
    # X, Y = torch.meshgrid(vals, vals)
    # Z = lps.view(X.shape)
    # row, col = j // ncol, j % ncol
    # ax[row, col].pcolormesh(
    #     X.cpu().numpy(), Y.cpu().numpy(), Z.cpu().exp().numpy()
    # )

def log_post(x, theta):
    """vectorized version of the above in theta for fixed x"""
    assert (
        theta.shape[1] == 2
    ), "not yet implemented for evaluation on multiple points at once"
    r_dist = r_dist = D.Normal(0.1, 0.01)
    new1 = -1 * torch.sum(theta, 1).abs() / math.sqrt(2)
    new2 = (-1 * theta[:, 0] + theta[:, 1]) / math.sqrt(2)
    new = torch.stack([new1, new2]).T
    p = x - new
    u = p[:, 0] - 0.25
    v = p[:, 1]
    r = torch.sqrt(u**2 + v**2)  # note the angle distribution is uniform
    to_adjust = r_dist.log_prob(r)
    adjusted = torch.where(u < 0.0, -torch.inf, to_adjust.double())
    return adjusted

from scipy.ndimage import gaussian_filter

def plot_point(i, theta, y, model):
    n_pts = 100
    dummy_grid = jnp.linspace(-1, 1, n_pts)
    vals = torch.tensor(np.array(dummy_grid))
    all_vals = torch.cartesian_prod(vals, vals)
    all_vals = jnp.array(all_vals.numpy())
    to_vmap = functools.partial(model.__call__, key=key)
    coeffs = jax.vmap(to_vmap)(y)
    # coeffs = jax.vmap(model)(y)
    split = chunk_array(coeffs)
    recon = jaxwt.waverec2(split, 'haar')
    exped = jnp.exp(recon)

    densities = exped[i]
    X, Y = torch.meshgrid(vals, vals)
    Z = densities.reshape(X.shape)
    Z = Z/Z.sum()
    sigma = 0.3
    smoothed_image = gaussian_filter(Z, sigma=sigma)
    fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20,10))
    ax[0,1].pcolormesh(
        X.cpu().numpy(), Y.cpu().numpy(), smoothed_image
    )

    e1 = exped[i].sum(-1)
    e2 = exped[i].sum(-2)
    ax[0,0].plot(e2, dummy_grid, c='g')
    ax[0,0].invert_xaxis()
    ax[1,1].plot(dummy_grid, e1, c='g')
    ax[1,1].invert_yaxis()
    ax[0,0].axhline(theta[i][1], c='r')
    ax[1,1].axvline(theta[i][0], c='r')
    ax[0,1].axhline(theta[i][1], c='r')
    ax[0,1].axvline(theta[i][0], c='r')
    ax[1,0].remove()


    


    eval_pts = torch.cartesian_prod(vals, vals)
    lps = log_post(torch.tensor(np.array(y[i][0][0])), eval_pts)
    X, Y = torch.meshgrid(vals, vals)
    Z = lps.view(X.shape)
    ax[0,2].pcolormesh(
        X.numpy(), Y.numpy(), Z.exp().numpy()
    )
    dim1_values = Z.exp().sum(dim=0)/Z.exp().sum()
    dim2_values = Z.exp().sum(dim=1)/Z.exp().sum()
    ax[0,3].plot(dim1_values, dummy_grid, c='b')
    # ax[0,3].invert_xaxis()
    ax[1,2].plot(dummy_grid, dim2_values, c='b')
    ax[1,2].invert_yaxis()
    # ax[0,3].axhline(true_theta[i][1], c='r')
    # ax[1,2].axvline(true_theta[i][0], c='r')
    # ax[0,2].axhline(true_theta[i][1], c='r')
    # ax[0,2].axvline(true_theta[i][0], c='r')


    ax[1,3].remove()
    plt.savefig("two_moons_plot_{}.png".format(i))
    plt.show()

from scipy.ndimage import zoom
def plot_point_dense(i, theta, y, model):
    n_pts = 20
    dummy_grid = jnp.linspace(-1, 1, n_pts)
    vals = torch.tensor(np.array(dummy_grid))
    all_vals = torch.cartesian_prod(vals, vals)
    all_vals = jnp.array(all_vals.numpy())
    coeffs = jax.vmap(model)(y)
    split = chunk_array(coeffs)
    recon = jaxwt.waverec2(split, 'db1')
    exped = jnp.exp(recon)

    densities = exped[i]
    vals_fine = torch.tensor(np.array(jnp.linspace(-1, 1, 100)))
    X, Y = torch.meshgrid(vals, vals)
    Xfine, Yfine = torch.meshgrid(vals_fine, vals_fine)
    Z = densities.reshape(X.shape)
    Z = Z/Z.sum()
    Z = np.array(Z)

    Z_fine = zoom(Z, (5, 5), order=3)
    fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20,10))
    ax[0,1].pcolormesh(
        Xfine.cpu().numpy(), Yfine.cpu().numpy(), Z_fine
    )

    e1 = exped[i].sum(-1)
    e2 = exped[i].sum(-2)
    ax[0,0].plot(e2, dummy_grid, c='g')
    ax[0,0].invert_xaxis()
    ax[1,1].plot(dummy_grid, e1, c='g')
    ax[1,1].invert_yaxis()
    ax[0,0].axhline(theta[i][1], c='r')
    ax[1,1].axvline(theta[i][0], c='r')
    ax[0,1].axhline(theta[i][1], c='r')
    ax[0,1].axvline(theta[i][0], c='r')
    ax[1,0].remove()


    eval_pts = torch.cartesian_prod(vals_fine, vals_fine)
    lps = log_post(torch.tensor(np.array(y[i])), eval_pts)
    Z = lps.view(Xfine.shape)
    ax[0,2].pcolormesh(
        Xfine.numpy(), Yfine.numpy(), Z.exp().numpy()
    )
    dim1_values = Z.exp().sum(dim=0)/Z.exp().sum()
    dim2_values = Z.exp().sum(dim=1)/Z.exp().sum()
    ax[0,3].plot(dim1_values, dummy_grid, c='b')
    # ax[0,3].invert_xaxis()
    ax[1,2].plot(dummy_grid, dim2_values, c='b')
    ax[1,2].invert_yaxis()
    # ax[0,3].axhline(true_theta[i][1], c='r')
    # ax[1,2].axvline(true_theta[i][0], c='r')
    # ax[0,2].axhline(true_theta[i][1], c='r')
    # ax[0,2].axvline(true_theta[i][0], c='r')


    ax[1,3].remove()
    plt.savefig("two_moons_plot_{}.png".format(i))
    plt.show()
    
    

if __name__ == "__main__":
    main()
