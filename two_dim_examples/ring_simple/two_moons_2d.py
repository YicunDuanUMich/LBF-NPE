import os

os.environ["JAX_DEBUG"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "4"
# import jax
# jax.config.update("jax_disable_jit", True)

import sys

sys.path.append("../")
import hydra
import jax
from hydra import compose, initialize
from plots import plot_point, plot_point_smooth
from setup import setup

# jax.config.update("jax_disable_jit", True)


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
