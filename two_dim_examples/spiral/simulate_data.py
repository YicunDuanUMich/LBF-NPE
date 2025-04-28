import math
import torch
import torch.distributions as D
import jax.numpy as jnp


def generate_data_favi(n_pts, *, seed=None, angle_repeat=1):
    def simulate_data():
        prior = D.Uniform(0.0, 2 * math.pi)
        angle = prior.sample((angle_repeat, n_pts,))
        b = D.Uniform(0.1, 0.5).sample((n_pts,))
        obs = D.Normal(b, 1e-2).sample()
        return angle, b, obs

    if seed is not None:
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            angle, b, obs = simulate_data()
    else:
        angle, b, obs = simulate_data()
    
    r = b * angle  # (angle_repeat, n_pts)
    theta = torch.stack([r * torch.cos(angle), 
                         r * torch.sin(angle)], dim=-1)  # (angle_repeat, n_pts, 2)
    return {
        "angle": jnp.array(angle),
        "b": jnp.array(b),
        "r": jnp.array(r),
        "theta": jnp.array(theta),
    }, jnp.array(obs).reshape(-1, 1)


def log_post(b, latent_grid):
    r_vals = torch.sqrt(torch.sum(torch.square(latent_grid), dim=-1))
    angle = torch.atan2(latent_grid[:, 1], latent_grid[:, 0])
    theta_vals = angle + 2 * torch.pi * (angle < 0).float()
    b_hats = r_vals / theta_vals
    res = D.Normal(b, 1e-2).log_prob(b_hats)
    return res
