import os

os.environ["JAX_DEBUG"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "7"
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
from utils import save_model, save_opt_state


@hydra.main(version_base=None, config_path=".", config_name="transformer")
def main(cfg):
    # with initialize(config_path="."):
    #     cfg = compose(config_name="spiral")

    # cfg.method = "adaptive"
    # cfg.model = "transformer"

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
    log_dir = kwargs["log_dir"]
    logger_string = kwargs["logger_string"]
    log_freq = kwargs["log_freq"]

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

        # Log the model
        if (i + 1) % log_freq == 0:
            np.save(f"{log_dir}/{logger_string}_losses.npy", np.array(losses))
            save_model(model, f"{log_dir}/{logger_string}_model.obj")
            save_opt_state(
                optimizer, opt_state, i, f"{log_dir}/{logger_string}_state.obj"
            )

            plot_point(theta, y, model, suff_model, key, **kwargs)


if __name__ == "__main__":
    main()
