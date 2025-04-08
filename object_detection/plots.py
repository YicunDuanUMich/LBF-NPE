import functools

import einops
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt


def plot_point(i, theta, y, my_spline, model, dividing_line, key):
    to_vmap = functools.partial(model.__call__, key=key)
    coeffs = jax.vmap(to_vmap)(y)
    dividing_line = 60
    chunk1 = coeffs[:, :dividing_line]
    chunk2 = coeffs[:, dividing_line : 2 * dividing_line]
    spline_curve_vals1, _, _ = my_spline(chunk1.T)
    spline_curve_vals2, _, _ = my_spline(chunk2.T)
    exped1 = jnp.exp(spline_curve_vals1)
    exped2 = jnp.exp(spline_curve_vals2)
    theta = einops.rearrange(theta, "b d1 d2 -> b (d1 d2)")

    fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(10, 10))
    ax[0, 1].imshow(
        y[i][0], interpolation="nearest", origin="upper", extent=[0, 16, 16, 0]
    )
    ax[0, 0].plot(exped1[:, i], my_spline.t_values, c="g")
    ax[0, 0].axhline(theta[i][0], c="r")
    ax[0, 0].axhline(theta[i][2], c="r")
    ax[0, 0].invert_xaxis()
    ax[1, 1].plot(my_spline.t_values, exped2[:, i], c="g")
    ax[1, 1].axvline(theta[i][1], c="r")
    ax[1, 1].axvline(theta[i][3], c="r")

    ax[0, 1].axhline(theta[i][0], c="r")
    ax[0, 1].axvline(theta[i][1], c="r")
    ax[0, 1].axhline(theta[i][2], c="r")
    ax[0, 1].axvline(theta[i][3], c="r")

    ax[1, 0].remove()
    ax[0, 1].set_xlim(0, 16)
    ax[0, 1].set_ylim(0, 16)
    plt.savefig(f"detection_{i}.png")
