import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"
import torch
from images import ImageAttributes
from prior import CatalogPrior
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions.multinomial import Multinomial
# from scipy.interpolate import BSpline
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
sys.path.append('../')
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
# from scipy.interpolate import BSpline as ScipyBSpline
from splinex.splinex import BSpline, DeclanBSpline
from splinex.splinex.utils import clamp_ctrls, compute_knots
import math
import equinox as eqx
import jax.random as jr
import optax
from network import VisionTransformer, UNet


def generate(num_images):
    img_dim = 16 # Needs to be square for now
    img_width = img_dim
    img_height = img_dim
    max_objects = 2
    psf_stdev = 1
    background_intensity = 100.
    device = 'cuda'

    prior = CatalogPrior(max_objects = max_objects,
                        img_height = img_height,
                        img_width = img_width,
                        min_flux = 2*background_intensity,
                        device=device)

    image_attributes = ImageAttributes(img_height = img_height,
                                    img_width = img_width,
                                    max_objects = max_objects,
                                    psf_stdev = psf_stdev,
                                    background_intensity = background_intensity,
                                    device=device)

    true_counts, true_fluxes, true_locs, true_total_intensities, images = image_attributes.generate(prior, num_images)

    locs, images = jnp.array(true_locs.cpu()), jnp.array(images.unsqueeze(1).cpu())
    num = images - jnp.min(images, axis=(1,2,3))[:, None, None, None]
    denom = (jnp.max(images, axis=(1,2,3)) - jnp.min(images, axis=(1,2,3)))[:, None, None, None]
    return locs, num/denom


# example_locs, example_images = generate(32)
# Hyperparameters

@eqx.filter_jit
def one_hot_nearest_index(grid: jnp.ndarray, values: jnp.ndarray) -> jnp.ndarray:
    diff = jnp.abs(grid[:, None] - values[None, :])  # (len(grid), len(values))
    closest_indices = jnp.argmin(diff, axis=0)  # Shape: (len(values),)
    one_hot = jax.nn.one_hot(closest_indices, grid.shape[0])  # Shape: (len(values), len(grid))
    return one_hot

@eqx.filter_jit
def vmap_gradient_computation1(model, theta, y, my_spline, key):
    to_vmap = functools.partial(model.__call__, key=key)
    coeffs = jax.vmap(to_vmap)(y)
    # coeffs = jax.vmap(model)(y, False, key)
    dividing_line = 60
    chunk1 = coeffs[:, :dividing_line]
    chunk2 = coeffs[:, dividing_line:]
    # chunk2 = coeffs[:, dividing_line:2*dividing_line]
    # chunk3 = coeffs[:, 2*dividing_line:3*dividing_line]
    # chunk4 = coeffs[:, 3*dividing_line:]
    spline_curve_vals1, _, _ = my_spline(chunk1.T)
    spline_curve_vals2, _, _ = my_spline(chunk2.T)
    exped1 = jnp.exp(spline_curve_vals1)
    exped2 = jnp.exp(spline_curve_vals2)
    integrals1 = jax.numpy.trapezoid(exped1, my_spline.t_values, axis=0)
    integrals2 = jax.numpy.trapezoid(exped2, my_spline.t_values, axis=0)

    theta = einops.rearrange(theta, 'b d1 d2 -> b (d1 d2)')
    one_hotted1 = one_hot_nearest_index(my_spline.t_values, theta[:,0].reshape(-1))
    one_hotted2 = one_hot_nearest_index(my_spline.t_values, theta[:,1].reshape(-1))

    nums1 = jnp.diag(jnp.matmul(one_hotted1, spline_curve_vals1))
    nums2 = jnp.diag(jnp.matmul(one_hotted2, spline_curve_vals2))
    return (-1*nums1 + jnp.log(integrals1)).mean() + (-1*nums2 + jnp.log(integrals2)).mean()


@eqx.filter_jit
def make_step(model, theta, y, my_spline, optimizer, opt_state, key):
    loss_value, grads = eqx.filter_value_and_grad(vmap_gradient_computation1)(
        model, theta, y, my_spline, key
    )

    updates, opt_state = optimizer.update(
        grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)

    key, _ = jax.random.split(key)

    return model, opt_state, loss_value, key



def main():
    # with initialize(version_base=None, config_path="conf"):
    #     cfg = compose(config_name="mnist")
    seed = 123
    device = 'cuda'
    # os.environ["CUDA_VISIBLE_DEVICES"] = str("7")  # comment this out if on CPU

    key = jr.key(seed)
    key, model_key = jax.random.split(key, 2)

    min_val = 0.0
    max_val = 16.0
    nknots = 60
    degree = 3
    n_grid_points = 1600

    data_shape = (1,16,16)
    is_biggan = False
    dim_mults = [1,1,1]
    hidden_size = 32
    out_dim = 2*nknots
    heads = 4
    dim_head = 64
    dropout_rate = 0.3
    num_res_blocks = 2
    attn_resolutions = [4,8,16]
    final_activation = None

    model = UNet(data_shape, is_biggan, dim_mults, hidden_size, out_dim, heads, dim_head, dropout_rate, num_res_blocks, attn_resolutions,key=key)

    lr = 0.0001
    # dropout_rate = 0.1
    beta1 = 0.9
    beta2 = 0.999
    # batch_size = 64
    # patch_size = 2
    # num_patches = 64
    # num_steps = 100000
    # image_size = (16, 16, 1)
    # embedding_dim = 512
    # hidden_dim = 256
    # num_heads = 8
    # num_layers = 6
    # height, width, channels = image_size
    # num_classes = 2*nknots

    # model = VisionTransformer(
    #     embedding_dim=embedding_dim,
    #     hidden_dim=hidden_dim,
    #     num_heads=num_heads,
    #     num_layers=num_layers,
    #     dropout_rate=dropout_rate,
    #     patch_size=patch_size,
    #     num_patches=num_patches,
    #     num_classes=num_classes,
    #     key=key,
    # )

    optimizer = optax.adamw(
        learning_rate=lr,
        b1=beta1,
        b2=beta2,
    )

    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    my_spline = DeclanBSpline(min_val = min_val, max_val = max_val, nknots = nknots, n_grid_points = n_grid_points, degree = degree)
    
    losses = []
    for i in range(100000):
        locs, images = generate(32)
        model, opt_state, loss, key = make_step(
            model, locs, images, my_spline, optimizer, opt_state, key
        )
        losses.append(loss)

        if i % 1 == 0:
            print(f"Step {i}, Loss: {loss}")


    for i in range(10):
        plot_point(i, locs, images, my_spline, model, 60, key)
        plt.show()

    # Example
    # to_vmap = functools.partial(model.__call__, key=key)
    # coeffs = jax.vmap(to_vmap)(images)
    # dividing_line = 60
    # chunk1 = coeffs[:, :dividing_line]
    # chunk2 = coeffs[:, dividing_line:2*dividing_line]
    # # chunk3 = coeffs[:, 2*dividing_line:3*dividing_line]
    # # chunk4 = coeffs[:, 3*dividing_line:]
    # spline_curve_vals1, _, _ = my_spline(chunk1.T)
    # spline_curve_vals2, _, _ = my_spline(chunk2.T)
    # # spline_curve_vals3, _, _ = my_spline(chunk3.T)
    # # spline_curve_vals4, _, _ = my_spline(chunk4.T)
    # exped1 = jnp.exp(spline_curve_vals1)
    # exped2 = jnp.exp(spline_curve_vals2)
    # # exped3 = jnp.exp(spline_curve_vals3)
    # # exped4 = jnp.exp(spline_curve_vals4)
    # theta = einops.rearrange(locs, 'b d1 d2 -> b (d1 d2)')
    # i = 11
    # plt.plot(my_spline.t_values, exped1[:,i])
    # plt.axvline(theta[i][0], c='r')
    # plt.plot(my_spline.t_values, exped2[:,i])
    # plt.axvline(theta[i][1], c='r')
    # plt.imshow(images[i][0])


def plot_point(i, theta, y, my_spline, model, dividing_line, key):
    to_vmap = functools.partial(model.__call__, key=key)
    coeffs = jax.vmap(to_vmap)(y)
    dividing_line = 60
    chunk1 = coeffs[:, :dividing_line]
    chunk2 = coeffs[:, dividing_line:2*dividing_line]
    spline_curve_vals1, _, _ = my_spline(chunk1.T)
    spline_curve_vals2, _, _ = my_spline(chunk2.T)
    exped1 = jnp.exp(spline_curve_vals1)
    exped2 = jnp.exp(spline_curve_vals2)
    theta = einops.rearrange(theta, 'b d1 d2 -> b (d1 d2)')

    fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(10, 10))
    ax[0,1].imshow(y[i][0], interpolation='nearest', origin='upper', extent=[0, 16, 16, 0])
    ax[0,0].plot(exped1[:,i],my_spline.t_values, c='g')
    ax[0,0].axhline(theta[i][0], c='r')
    ax[0,0].axhline(theta[i][2], c='r')
    ax[0,0].invert_xaxis()
    ax[1,1].plot(my_spline.t_values, exped2[:,i], c='g')
    ax[1,1].axvline(theta[i][1], c='r')
    ax[1,1].axvline(theta[i][3], c='r')

    ax[0,1].axhline(theta[i][0], c='r')
    ax[0,1].axvline(theta[i][1], c='r')
    ax[0,1].axhline(theta[i][2], c='r')
    ax[0,1].axvline(theta[i][3], c='r')

    ax[1,0].remove()
    ax[0,1].set_xlim(0, 16)
    ax[0,1].set_ylim(0, 16)
    plt.savefig(f'detection_{i}.png')
    


if __name__ == "__main__":
    main()


