import cloudpickle
import equinox as eqx


def load_model(model, filename):
    model = eqx.tree_deserialise_leaves(filename, model)
    return model


def save_model(model, filename):
    eqx.tree_serialise_leaves(filename, model)


def save_opt_state(opt, opt_state, i, filename):
    """Save an optimiser and its state for a model, to train later"""
    state = {"opt": opt, "opt_state": opt_state, "step": i}
    with open(filename, "wb") as f:
        cloudpickle.dump(state, f)


def load_opt_state(filename):
    with open(filename, "rb") as f:
        state = cloudpickle.load(f)
    return state
