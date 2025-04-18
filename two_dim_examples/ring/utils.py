import cloudpickle
import einops
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr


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
