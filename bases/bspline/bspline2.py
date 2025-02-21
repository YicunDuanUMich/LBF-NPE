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
from scipy.interpolate import BSpline as ScipyBSpline
from network import UNet
from splinex.splinex import BSpline, DeclanBSpline
from splinex.splinex.utils import clamp_ctrls, compute_knots
import math
import equinox as eqx
import jax.random as jr
import optax
from network import DeepDenseResidualNN, DenseResidualNN, MLP


def generate(batch_size, sigma=0.1, theta_min=0.0, theta_max=2*math.pi, device='cpu'):
    """
    Generates samples from the sine-based generative model.

    Parameters:
    - batch_size (int): Number of samples to generate.
    - sigma (float, optional): Standard deviation of the Gaussian noise. Default is 0.1.
    - theta_min (float, optional): Lower bound of theta. Default is 0.0.
    - theta_max (float, optional): Upper bound of theta. Default is math.pi.

    Returns:
    - theta (torch.Tensor): Tensor of shape [batch_size] containing the sampled theta values.
    - y (torch.Tensor): Tensor of shape [batch_size] containing the generated observations y.
    """
    # Sample theta from a uniform prior over [theta_min, theta_max)
    theta = torch.rand(batch_size) * (theta_max - theta_min) + theta_min  # Shape: [batch_size]

    # Generate Gaussian noise epsilon ~ N(0, sigma^2)
    epsilon = torch.randn(batch_size) * sigma  # Shape: [batch_size]

    # Generate observations y_i = sin(2 * theta_i) + epsilon_i
    y = torch.sin(2 * theta) + epsilon  # Shape: [batch_size]

    return jnp.array(theta).reshape(-1,1), jnp.array(y).reshape(-1,1)

def exact_posterior(theta_grid, y, sigma=0.1):
    """
    The posterior is proportional to the likelihood.
    """
    likelihood = jnp.exp(-0.5 * (y - jnp.sin(2 * theta_grid))**2 / sigma**2)
    posterior = likelihood / jnp.sum(likelihood, axis=0)
    return posterior

def plot_point(i, true_theta, true_y, my_spline, model, sigma=0.1):
    theta_grid = my_spline.t_values
    posterior = exact_posterior(theta_grid, true_y[i], sigma)
    coeffs = jax.vmap(model)(true_y)
    spline_curve_vals, _, _ = my_spline(coeffs.T)
    exped = jnp.exp(spline_curve_vals)
    # integrals = jax.numpy.trapezoid(exped, my_spline.t_values, axis=0)
    # exped = exped / integrals
    exped = exped/exped.sum(axis=0)
    # i = 14
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    ax.plot(theta_grid, exped[:,i], label="Approximation", c='g')
    ax.plot(theta_grid, posterior, label="Exact", c='b')
    ax.axvline(true_theta[i], c='r')
    ax.legend()
    plt.savefig("post_plot_{}.png".format(i))
    # plt.plot(my_spline.t_values, exped[:,i])
    # plt.axvline(theta[i], c='r')


@eqx.filter_jit
def one_hot_nearest_index(grid: jnp.ndarray, values: jnp.ndarray) -> jnp.ndarray:
    diff = jnp.abs(grid[:, None] - values[None, :])  # (len(grid), len(values))
    closest_indices = jnp.argmin(diff, axis=0)  # Shape: (len(values),)
    one_hot = jax.nn.one_hot(closest_indices, grid.shape[0])  # Shape: (len(values), len(grid))
    return one_hot

@eqx.filter_jit
def vmap_gradient_computation(model, theta, y, my_spline):
    coeffs = jax.vmap(model)(y)
    spline_curve_vals, _, _ = my_spline(coeffs.T)
    exped = jnp.exp(spline_curve_vals)

    integrals = jax.numpy.trapezoid(exped, my_spline.t_values, axis=0)

    one_hotted = one_hot_nearest_index(my_spline.t_values, theta.reshape(-1))
    nums = jnp.diag(jnp.matmul(one_hotted, spline_curve_vals))
    return (-1*nums + jnp.log(integrals)).mean()


@eqx.filter_jit
def make_step(model, theta, y, my_spline, optimizer, opt_state):
    loss_value, grads = eqx.filter_value_and_grad(vmap_gradient_computation)(
        model, theta, y, my_spline
    )
    updates, opt_state = optimizer.update(
        grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss_value


# @hydra.main(version_base=None, config_path="conf", config_name="mnist")
def main():
    # with initialize(version_base=None, config_path="conf"):
    #     cfg = compose(config_name="mnist")
    seed = 123
    device = 'cuda'
    # os.environ["CUDA_VISIBLE_DEVICES"] = str("7")  # comment this out if on CPU

    key = jr.key(seed)
    key, model_key = jax.random.split(key)

    min_val = 0.0
    max_val = 2*math.pi
    nknots = 10
    degree = 3
    n_grid_points = 100

    
    layers = [1, 128, 128, nknots]
    model = MLP(layers, model_key)

    # theta, y = generate(32)
    # # out = model(y[0].reshape(-1,1))
    # out = model(y[0])
    # out = jax.vmap(model)(y)
    my_spline = DeclanBSpline(min_val = min_val, max_val = max_val, nknots = nknots, n_grid_points = n_grid_points, degree = degree)
    
    optimizer = optax.adabelief(1e-3)
    opt_state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))

    losses = []
    for i in range(100000):
        theta, y = generate(32)
        model, opt_state, loss = make_step(
            model, theta, y, my_spline, optimizer, opt_state
        )
        losses.append(loss)

        if i % 500 == 0:
            print(f"Step {i}, Loss: {loss}")

    for j in range(10):
        plot_point(j, theta, y, my_spline, model)
        plt.show()

    # Example
    # i = 10
    # res = plot_point(i, theta, y, my_spline, model)


    # coeffs = jax.vmap(model)(y)
    # spline_curve_vals, _, _ = my_spline(coeffs.T)
    # exped = jnp.exp(spline_curve_vals)
    # i = 14
    # plt.plot(my_spline.t_values, exped[:,i])
    # plt.axvline(theta[i], c='r')


if __name__ == "__main__":
    main()



# model = DenseResidualNN(out_dim=nknots, hidden_size=128, key=model_key)

# score_model = UNet(
#         data_shape=(1, 1, 1),
#         is_biggan=False,
#         dim_mults=[1, 1, 1],
#         hidden_size=32,
#         heads=4,
#         dim_head=64,?
#         dropout_rate=0.3,
#         num_res_blocks=2,
#         attn_resolutions=[8,16,32],
#         final_activation=None,
#         q_dim=None,
#         a_dim=None,
#         key=model_key,
#     )





# out = model(jnp.array([0.5]), y[0].reshape(1,1,1),key=model_key)





# def one_gradient_computation(one_coeff_vector, min_val, max_val, n_knots, deg):
#     base_interval_knots = jnp.linspace(min_val, max_val, n_knots)
#     t = jnp.concatenate([jnp.repeat(min_val, deg), 
#                                  base_interval_knots, 
#                                  jnp.repeat(max_val, deg)])
        
#     coeff_dim = len(t) - deg - 1
#     spline_evaluator = BSpline(t, one_coeff_vector, deg, extrapolate=False)
#     eval_pts_integral = jnp.linspace(min_val, max_val, 1000)
#     gridded_vals = spline_evaluator(eval_pts_integral)
#     weights = jax.nn.softmax(gridded_vals, axis=-1)
#     return weights

# def vmap_gradient_computation(batch_coeff_vectors, min_val, max_val, n_knots, deg):
    
#     partial_fn = functools.partial(one_gradient_computation, min_val=min_val, max_val=max_val, n_knots=n_knots, deg=deg)
#     vmap_weight_fn = jax.vmap(partial_fn)
#     batch_of_weights = vmap_weight_fn(batch_coeff_vectors)

#     batch_size = batch_coeff_vectors.shape[0]
#     eval_pts_integral = np.linspace(min_val, max_val, 1000)
#     r_eval_pts = einops.repeat(eval_pts_integral, 'n -> (b n)', b=batch_size)

#     return



# # Dummy points for interpolation
# tau = .1
# degree = 3
# points = jax.random.uniform(jax.random.PRNGKey(123), (7, 2), minval=0, maxval=8)
# n_pts = points.shape[0]
# sim_steps = int(n_pts // tau)

# # scipy -- only included for comparison
# sim_steps = int(points.shape[-2] // tau)
# knots = compute_knots(n_pts, degree)
# ctrls = clamp_ctrls(points)
# times = jnp.linspace(0., 1., sim_steps, True)
# bspl = ScipyBSpline(knots, ctrls, degree, extrapolate=False)
# scipy_curve = bspl(times)

# # splinex
# splinex_bspl = BSpline(n_pts, sim_steps)
# splinex_curve, _, _ = splinex_bspl(points)

# # my splinex
# my_splinex_bspl = DeclanBSpline(min_val = 0., max_val = 8., nknots = 10, n_grid_points = 100, degree = degree)
# my_points = jax.random.uniform(jax.random.PRNGKey(123), (10, 2), minval=0, maxval=8)
# splinex_curve, _, _ = my_splinex_bspl(my_points)

# # Plotting
# plt.plot(*scipy_curve.T, "bd-", label="B-spline scipy")
# plt.plot(*splinex_curve.T, "yo-", label="B-spline jax", alpha=.5)
# plt.plot(*points.T, "ro:", label="Ctrl points")
# plt.legend()

# # Examining splinex
# knots # selected automatically between zero and 1, I can set these
# ctrls # these are the (batched?) coeffs of the splines
# times # a grid between 0 and 1, in accordance with knots
# degree # 3, hence the prepending and appending of the 3 knots
# new_ctrls = np.zeros_like(ctrls)
# new_ctrls[0][0] = 1
# new_ctrls[1][1] = 1
# bspl = ScipyBSpline(knots, new_ctrls, degree, extrapolate=False)
# scipy_curve = bspl(times)






