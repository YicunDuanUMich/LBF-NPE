import os

os.environ["JAX_DEBUG"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "4"
# import jax
# jax.config.update("jax_disable_jit", True)

import sys

sys.path.append("../")
import functools
import math

import einops
import hydra
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributions as D
from hydra import compose, initialize
from plots import plot_point
from setup import generate_data_favi, setup

# jax.config.update("jax_disable_jit", True)

# with initialize(config_path="."):
#         cfg = compose(config_name="two_moons_wavelet")

# def generate_data_favi(n_pts, return_theta=False, **kwargs):
#     kwargs["device"] = "cpu"
#     prior = D.Uniform(0.0, 2 * math.pi)
#     theta = prior.sample((n_pts,))
#     b = D.Uniform(0.1, 0.5).sample((n_pts,))
#     r = b * theta

#     obs = D.Normal(b, 1e-2).sample()
#     # sigma = 0.01
#     # x = D.Normal(obs, sigma).sample()
#     latent = torch.stack([r * torch.cos(theta), r * torch.sin(theta)]).T
#     # observed = b
#     if return_theta:
#         return jnp.array(theta), jnp.array(b), jnp.array(r), jnp.array(latent), jnp.array(obs)
#     else:
#         return obs


# true_angle, true_b, true_r, true_latent, y = generate_data_favi(32, True)
# j = 0
# n_pts_integral = cfg.interval_partition_size
# dummy_grid = jnp.linspace(-3, 3, n_pts_integral)
# vals = torch.tensor(np.array(dummy_grid))
# all_vals = torch.cartesian_prod(vals, vals)
# all_vals = jnp.array(all_vals.numpy())
# eval_pts = all_vals
# latent_grid = torch.tensor(np.array(eval_pts))

# latent_grid = torch.tensor(np.array(true_latent[j].reshape(-1,2)))

# def log_post(b, latent_grid):
#     """vectorized version of the above in theta for fixed x"""

#     r_vals = torch.sqrt(torch.sum(torch.square(latent_grid), dim=-1))
#     angle = torch.atan2(latent_grid[:, 1], latent_grid[:, 0])
#     theta_vals = angle + 2 * torch.pi * (angle < 0).float()
#     b_hats = r_vals / (theta_vals)
#     sigma = 1e-2
#     res = D.Normal(b, sigma).log_prob(b_hats)
#     return res


# n_pts = n_pts_integral
# dummy_grid = jnp.linspace(-3, 3, n_pts)
# key = jax.random.PRNGKey(479853)
# Compute the integral first
# eval_pts = einops.repeat(eval_pts, "b d -> b 1 r d", r=2)
# to_vmap = functools.partial(suff_model.__call__, key=key)
# bvec = jax.vmap(to_vmap)(eval_pts)
# # bvec = jnp.clip(bvec, min=0.0, max=1e4)
# to_vmap2 = functools.partial(model.__call__, key=key)
# coeffs = jax.vmap(to_vmap2)(y)
# dotted = coeffs @ bvec.T
# dotted = jnp.clip(dotted, min=-10.0, max=10.0)
# exped = jnp.exp(dotted)
# exped = einops.rearrange(
#     exped, "b (dim1 dim2) -> b dim1 dim2", dim1=n_pts, dim2=n_pts
# )

# densities = exped[i]
# vals = torch.tensor(np.array(dummy_grid))
# X, Y = torch.meshgrid(vals, vals)
# Z = densities.reshape(X.shape)
# Z = Z / Z.sum()
# sigma = 0.01
# smoothed_image = Z
# fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
# ax[0, 1].pcolormesh(X.cpu().numpy(), Y.cpu().numpy(), smoothed_image)

# e1 = densities.sum(-1)
# e2 = densities.sum(-2)
# ax[0, 0].plot(e2, dummy_grid, c="g")
# ax[0, 0].invert_xaxis()
# ax[1, 1].plot(dummy_grid, e1, c="g")
# ax[1, 1].invert_yaxis()
# ax[0, 0].axhline(theta[i][1], c="r")
# ax[1, 1].axvline(theta[i][0], c="r")
# ax[0, 1].axhline(theta[i][1], c="r")
# ax[0, 1].axvline(theta[i][0], c="r")
# ax[1, 0].remove()

# eval_pts = torch.cartesian_prod(vals, vals)
# lps = log_post(torch.tensor(np.array(y[j])), eval_pts)
# X, Y = torch.meshgrid(vals, vals)
# Z = lps.view(X.shape)
# ax[0, 2].pcolormesh(X.numpy(), Y.numpy(), Z.exp().numpy())
# dim1_values = Z.exp().sum(dim=0) / Z.exp().sum()
# dim2_values = Z.exp().sum(dim=1) / Z.exp().sum()
# ax[0, 3].plot(dim1_values, dummy_grid, c="b")
# # ax[0,3].invert_xaxis()
# ax[1, 2].plot(dummy_grid, dim2_values, c="b")
# ax[1, 2].invert_yaxis()
# true_theta = true_latent
# i = j
# ax[0,3].axhline(true_theta[i][1], c='r')
# ax[1,2].axvline(true_theta[i][0], c='r')
# ax[0,2].axhline(true_theta[i][1], c='r')
# ax[0,2].axvline(true_theta[i][0], c='r')

# ax[1, 3].remove()
# plt.show()


# @hydra.main(version_base=None, config_path=".", config_name="two_moons_wavelet")
def main():
    with initialize(config_path="."):
        cfg = compose(config_name="two_moons_wavelet")

    (
        step_fn,
        key,
        model,
        optimizer,
        opt_state,
        suff_model,
        suff_optimizer,
        suff_opt_state,
        kwargs,
    ) = setup(cfg)

    losses = []
    for i in range(100000):
        (
            key,
            model,
            optimizer,
            opt_state,
            suff_model,
            suff_optimizer,
            suff_opt_state,
            loss1,
            loss2,
            theta,
            y,
        ) = step_fn(
            key,
            model,
            optimizer,
            opt_state,
            suff_model,
            suff_optimizer,
            suff_opt_state,
        )
        losses.append(loss1 + loss2)

        if i % 1 == 0:
            print(f"Step {i}, Loss: {loss1+loss2}")

    for j in range(10):
        plot_point(j, theta, y, model, suff_model, **kwargs)
        # plt.show()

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


if __name__ == "__main__":
    main()
