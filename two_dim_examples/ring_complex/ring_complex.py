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
from utils import load_model, load_opt_state, save_model, save_opt_state


# @hydra.main(version_base=None, config_path=".", config_name="two_moons_wavelet")
def main():
    with initialize(config_path="."):
        cfg = compose(config_name="ring_complex")

    cfg.method = "adaptive"
    cfg.model = "mlp"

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


if __name__ == "__main__":
    main()
