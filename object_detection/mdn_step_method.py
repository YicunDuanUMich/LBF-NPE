import functools
import copy
import einops

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

from numpyro import distributions as dist
from torch.utils.tensorboard import SummaryWriter

from object_detection.simulate_data import generate_data_favi



@eqx.filter_jit
def mdn_vmap_grad_comp(theta, y, tr_dict):
    first_theta = theta[:, 0, :]
    second_theta = theta[:, 1, :]

    to_vmap = functools.partial(tr_dict["model"].__call__, key=tr_dict["key"])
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

    loss_first = -1 * mixture.log_prob(first_theta).mean()
    loss_second = -1 * mixture.log_prob(second_theta).mean()
    return loss_first + loss_second


@eqx.filter_jit
def mdn_make_step(
    theta,
    y,
    tr_dict,
):
    new_tr_dict = {}
    # Take a gradient step for the parameter model
    loss_value, grads = eqx.filter_value_and_grad(mdn_vmap_grad_comp)(
        tr_dict["model"], theta, y, tr_dict,
    )

    model_updates, new_tr_dict["opt_state"] = tr_dict["optimizer"].update(
        grads, tr_dict["opt_state"], eqx.filter(tr_dict["model"], eqx.is_array)
    )
    new_tr_dict["model"] = eqx.apply_updates(tr_dict["model"], model_updates)
    new_tr_dict["key"] = jr.split(tr_dict["key"])[0]
    for k, v in tr_dict.items():
        if k not in new_tr_dict:
            new_tr_dict[k] = v
    return new_tr_dict, loss_value


def mdn_step_method(
    tr_dict,
    global_steps_record,
    batch_size,
    log_writer: SummaryWriter,
):  
    global_steps_record = copy.deepcopy(global_steps_record)
    locs, images = generate_data_favi(batch_size)
    tr_dict, loss_value = mdn_make_step(locs, images, tr_dict)
    log_writer.add_scalar("loss/train_mdn_model", loss_value.item(), global_step=global_steps_record["mdn_steps"])
    global_steps_record["mdn_steps"] += 1
    return tr_dict, global_steps_record