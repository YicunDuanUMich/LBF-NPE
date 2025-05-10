import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import torch
import tqdm
from numpyro import distributions as dist
from scipy.ndimage import gaussian_filter
import einops

from new_sine_toy.simulate_data import OneDimSimulator


def kl_div(p: torch.Tensor, q: torch.Tensor, eps=1e-5):
    return (p * ((p + eps).log() - (q + eps).log())).sum()

def jnp_to_tensor(jnp_array):
    return torch.from_numpy(np.array(jnp_array))

def tensor_to_jnp(tensor: torch.Tensor):
    return jnp.array(tensor.numpy())

def adaptive_val_step(tr_dict, 
                      global_step, 
                      data_simulator: OneDimSimulator,
                      batch_size, 
                      seed, 
                      b_spline,
                      log_writer):
    latent_variables, y = data_simulator.generate_data_favi(batch_size, seed=seed)
    theta = latent_variables["theta"]

    theta_grid = jnp_to_tensor(b_spline.t_values)

    coeffs = jax.vmap(tr_dict["model"])(y)
    spline_curve_vals = b_spline(coeffs.T)[0]
    pred_densities = jnp.exp(spline_curve_vals.T)

    coeffs_max = jnp.max(coeffs).item()
    coeffs_min = jnp.min(coeffs).item()
    log_writer.add_scalar(f"val/coeffs_min", coeffs_min, global_step=global_step)
    log_writer.add_scalar(f"val/coeffs_max", coeffs_max, global_step=global_step)

    kl_div_dict = {
        "forward_kl_div": [],
        "reverse_kl_div": [],
    }
    for i in range(pred_densities.shape[0]):
        pred_d = jnp_to_tensor(pred_densities[i])
        pred_norm_d = pred_d / pred_d.sum()

        true_lps = data_simulator.log_post(jnp_to_tensor(y[i]), theta_grid)
        true_d = true_lps.exp()
        true_norm_d = true_d / true_d.sum()

        kl_div_dict["forward_kl_div"].append(kl_div(p=true_norm_d, q=pred_norm_d))
        kl_div_dict["reverse_kl_div"].append(kl_div(p=pred_norm_d, q=true_norm_d))

        if i < 20:  # only record the first 20 
            fig, ax = plt.subplots(1, 1, figsize=(10, 10))
            ax.plot(theta_grid, pred_norm_d, label="Approx", c="#ff7f0e")
            ax.plot(theta_grid, true_norm_d, label="Exact", c="#1E90FF")
            ax.axvline(theta[i], c="r")
            ax.legend(loc="best")
                    
            log_writer.add_figure(f"val/obs_{i:02d}_density_fig", fig, global_step=global_step)
            plt.close(fig)
                
    for k, v in kl_div_dict.items():
        log_writer.add_scalar(f"val/avg_{k}", sum(v).item() / len(v), global_step=global_step)

def mdn_val_step(tr_dict, 
                global_step, 
                data_simulator: OneDimSimulator,
                batch_size, 
                seed, 
                val_dummy_grid: torch.Tensor,
                log_writer):
    latent_variables, y = data_simulator.generate_data_favi(batch_size, seed=seed)
    theta = latent_variables["theta"]

    params = jax.vmap(tr_dict["model"])(y)
    n_comp = params.shape[-1] // 3
    mus = params[..., :n_comp]
    sigmas = jnp.exp(params[..., n_comp : 2 * n_comp])
    pis = jax.nn.softmax(params[..., 2 * n_comp :])

    mixing_dist = dist.Categorical(probs=pis)
    component_dist = dist.Normal(loc=mus, scale=sigmas)
    mixture = dist.MixtureSameFamily(mixing_dist, component_dist)
    lps = mixture.log_prob(tensor_to_jnp(val_dummy_grid.reshape(-1, 1))).T
    pred_densities = jnp.exp(lps)

    kl_div_dict = {
        "forward_kl_div": [],
        "reverse_kl_div": [],
    }
    for i in range(pred_densities.shape[0]):
        pred_d = jnp_to_tensor(pred_densities[i])
        pred_norm_d = pred_d / pred_d.sum()

        true_lps = data_simulator.log_post(jnp_to_tensor(y[i]), val_dummy_grid)
        true_d = true_lps.exp()
        true_norm_d = true_d / true_d.sum()

        kl_div_dict["forward_kl_div"].append(kl_div(p=true_norm_d, q=pred_norm_d))
        kl_div_dict["reverse_kl_div"].append(kl_div(p=pred_norm_d, q=true_norm_d))

        if i < 20:  # only record the first 20 
            fig, ax = plt.subplots(1, 1, figsize=(10, 10))
            ax.plot(val_dummy_grid, pred_norm_d, label="Approx", c="#ff7f0e")
            ax.plot(val_dummy_grid, true_norm_d, label="Exact", c="#1E90FF")
            ax.axvline(theta[i], c="r")
            ax.legend(loc="best")
                    
            log_writer.add_figure(f"val/obs_{i:02d}_density_fig", fig, global_step=global_step)
            plt.close(fig)
                
    for k, v in kl_div_dict.items():
        log_writer.add_scalar(f"val/avg_{k}", sum(v).item() / len(v), global_step=global_step)


def nf_val_step(tr_dict, 
                global_step, 
                data_simulator: OneDimSimulator,
                batch_size, 
                seed, 
                val_dummy_grid: torch.Tensor,
                log_writer):
    latent_variables, y = data_simulator.generate_data_favi(batch_size, seed=seed)
    theta = latent_variables["theta"]

    pred_densities = []
    repeat_times = 30
    vmap_post_log_prob = jax.vmap(tr_dict["model"].post_log_prob, in_axes=(None, 0))
    for sub_y in tqdm.tqdm(y):
        r_val_grid = einops.repeat(val_dummy_grid, "pts -> r pts", r=repeat_times)
        theta_grid = torch.stack([r_val_grid, torch.randn_like(r_val_grid)], dim=-1)  # (r, n_pts, 2)
        pred_densities.append(vmap_post_log_prob(sub_y, tensor_to_jnp(theta_grid)))
    pred_densities = jnp.stack(pred_densities, axis=0).mean(axis=1)  # (b, n_pts)
    pred_densities = jnp.exp(pred_densities)

    kl_div_dict = {
        "forward_kl_div": [],
        "reverse_kl_div": [],
    }
    for i in range(pred_densities.shape[0]):
        pred_d = jnp_to_tensor(pred_densities[i])
        pred_d = torch.from_numpy(gaussian_filter(pred_d.numpy(), sigma=0.1))
        pred_norm_d = pred_d / pred_d.sum()

        true_lps = data_simulator.log_post(jnp_to_tensor(y[i]), val_dummy_grid)
        true_d = true_lps.exp()
        true_norm_d = true_d / true_d.sum()

        kl_div_dict["forward_kl_div"].append(kl_div(p=true_norm_d, q=pred_norm_d))
        kl_div_dict["reverse_kl_div"].append(kl_div(p=pred_norm_d, q=true_norm_d))

        if i < 20:  # only record the first 20 
            fig, ax = plt.subplots(1, 1, figsize=(10, 10))
            ax.plot(val_dummy_grid, pred_norm_d, label="Approx", c="#ff7f0e")
            ax.plot(val_dummy_grid, true_norm_d, label="Exact", c="#1E90FF")
            ax.axvline(theta[i], c="r")
            ax.legend(loc="best")
                    
            log_writer.add_figure(f"val/obs_{i:02d}_density_fig", fig, global_step=global_step)
            plt.close(fig)
                
    for k, v in kl_div_dict.items():
        log_writer.add_scalar(f"val/avg_{k}", sum(v).item() / len(v), global_step=global_step)
