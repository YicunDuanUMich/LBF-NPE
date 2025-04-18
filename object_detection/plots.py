import functools

import einops
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import torch
from numpyro import distributions as dist

# def plot_point(i, theta, y, my_spline, model, dividing_line, key):
#     to_vmap = functools.partial(model.__call__, key=key)
#     coeffs = jax.vmap(to_vmap)(y)
#     dividing_line = 60
#     chunk1 = coeffs[:, :dividing_line]
#     chunk2 = coeffs[:, dividing_line : 2 * dividing_line]
#     spline_curve_vals1, _, _ = my_spline(chunk1.T)
#     spline_curve_vals2, _, _ = my_spline(chunk2.T)
#     exped1 = jnp.exp(spline_curve_vals1)
#     exped2 = jnp.exp(spline_curve_vals2)
#     theta = einops.rearrange(theta, "b d1 d2 -> b (d1 d2)")

#     fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(10, 10))
#     ax[0, 1].imshow(
#         y[i][0], interpolation="nearest", origin="upper", extent=[0, 16, 16, 0]
#     )
#     ax[0, 0].plot(exped1[:, i], my_spline.t_values, c="g")
#     ax[0, 0].axhline(theta[i][0], c="r")
#     ax[0, 0].axhline(theta[i][2], c="r")
#     ax[0, 0].invert_xaxis()
#     ax[1, 1].plot(my_spline.t_values, exped2[:, i], c="g")
#     ax[1, 1].axvline(theta[i][1], c="r")
#     ax[1, 1].axvline(theta[i][3], c="r")

#     ax[0, 1].axhline(theta[i][0], c="r")
#     ax[0, 1].axvline(theta[i][1], c="r")
#     ax[0, 1].axhline(theta[i][2], c="r")
#     ax[0, 1].axvline(theta[i][3], c="r")

#     ax[1, 0].remove()
#     ax[0, 1].set_xlim(0, 16)
#     ax[0, 1].set_ylim(0, 16)
#     plt.savefig(f"detection_{i}.png")


def plot_point(i, theta, y, model, suff_model, key, **kwargs):
    method = kwargs["method"]
    n_grid_points = 200
    dummy_grid = jnp.linspace(0, 16, n_grid_points)
    vals = torch.tensor(np.array(dummy_grid))
    all_vals = torch.cartesian_prod(vals, vals)
    all_vals = jnp.array(all_vals.numpy())
    eval_pts = all_vals

    if method == "mdn":
        to_vmap = functools.partial(model.__call__, key=key)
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

        reshaped_eval_pts = einops.repeat(
            eval_pts, "all_pts d -> all_pts b d", b=mus.shape[0]
        )

        densities = mixture.log_prob(reshaped_eval_pts)
        densities = jnp.exp(densities).T
    elif method == "adaptive":
        # First object
        # repeated_eval_points = jnp.concatenate([eval_pts, eval_pts], axis=-1)
        to_vmap = functools.partial(suff_model.__call__, key=key)
        # bvec = jax.vmap(to_vmap)(repeated_eval_points)
        bvec = jax.vmap(to_vmap)(eval_pts)

        to_vmap2 = functools.partial(model.__call__, key=key)
        coeffs = jax.vmap(to_vmap2)(y)

        dotted = coeffs @ bvec.T
        dotted = jnp.clip(dotted, min=-10.0, max=10.0)
        exped = jnp.exp(dotted)
        exped = einops.rearrange(
            exped, "b (d1 d2) -> b d1 d2", d1=n_grid_points, d2=n_grid_points
        )
        densities = exped[i]

    for i in range(densities.shape[0]):
        density = densities[i]
        vals_fine = torch.tensor(np.array(dummy_grid))
        X, Y = torch.meshgrid(vals, vals)
        Xfine, Yfine = torch.meshgrid(vals_fine, vals_fine)
        Z = density.reshape(X.shape)
        Z = Z / Z.sum()
        Z = np.array(Z).T

        fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(10, 10))
        ax[0, 1].imshow(
            y[i][0], interpolation="nearest", origin="lower", extent=[0, 16, 0, 16]
        )
        ax[0, 0].pcolormesh(X.cpu().numpy(), Y.cpu().numpy(), Z)

        # Plot the true object locations
        loc1 = theta[i][:, 0]
        loc2 = theta[i][:, 1]
        ax[0, 0].scatter(loc2, loc1, c="r", s=100, label="True Object Locations")
        ax[0, 1].scatter(loc2, loc1, c="r", s=100, label="True Object Locations")

    plt.savefig(f"detection_{i}.png")
