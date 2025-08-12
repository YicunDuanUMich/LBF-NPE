import math
import torch
import torch.distributions as D
import jax.numpy as jnp


class TwoDimSimulator:
    def __init__(self, name, sigma):
        self.name = name
        self.epsilon = 1e-5
        self.sigma = sigma

    def generate_data_favi(self, n_pts, *, seed=None):
        raise NotImplementedError()
    
    def log_post(self, obs, theta_grid):
        raise NotImplementedError()
    
    def grid_mask(self, theta_grid):
        raise NotImplementedError()


class BandsSimulator(TwoDimSimulator):
    def __init__(self, sigma):
        super().__init__(name="bands", sigma=sigma)

    def generate_data_favi(self, n_pts, *, seed=None):
        def simulate_data():
            prior = D.Uniform(torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 1.0]))
            theta = prior.sample((n_pts,))
            r = torch.abs(theta[:, 0] - theta[:, 1])
            x = D.Normal(r, self.sigma).sample()
            return theta, x
        if seed is not None:
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                theta, x = simulate_data()
        else:
            theta, x = simulate_data()
        return {"theta": jnp.array(theta)}, jnp.array(x.unsqueeze(-1))

    def log_post(self, obs, theta_grid):
        r = torch.abs(theta_grid[:, 0] - theta_grid[:, 1])
        return D.Normal(obs, self.sigma).log_prob(r)
    
    def grid_mask(self, theta_grid):
        return torch.all((theta_grid > -1.0 - self.epsilon) & \
                         (theta_grid < 1.0 + self.epsilon), axis=-1)


class RingSimulator(TwoDimSimulator):
    def __init__(self, sigma):
        super().__init__(name="ring", sigma=sigma)

    def generate_data_favi(self, n_pts, *, seed=None):
        def simulate_data():
            prior = D.Uniform(torch.tensor([-1.0, -1.0]), torch.tensor([1.0, 1.0]))
            theta = prior.sample((n_pts,))
            r = torch.sum(torch.square(theta), dim=-1)
            x = D.Normal(r, self.sigma).sample()
            return theta, x
        if seed is not None:
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                theta, x = simulate_data()
        else:
            theta, x = simulate_data()
        return {"theta": jnp.array(theta)}, jnp.array(x.unsqueeze(-1))
    
    def log_post(self, obs, theta_grid):
        r = torch.sum(torch.square(theta_grid), dim=-1)
        return D.Normal(obs, self.sigma).log_prob(r)
    
    def grid_mask(self, theta_grid):
        return torch.all((theta_grid > -1.0 - self.epsilon) & \
                         (theta_grid < 1.0 + self.epsilon), axis=-1)
    

class SpiralSimulator(TwoDimSimulator):
    def __init__(self, sigma):
        super().__init__(name="spiral", sigma=sigma)

    def generate_data_favi(self, n_pts, *, seed=None):
        def simulate_data():
            prior = D.Uniform(0.0, 2 * math.pi)
            angle = prior.sample((n_pts,))
            b = D.Uniform(0.1, 0.5).sample((n_pts,))
            obs = D.Normal(b, self.sigma).sample()
            return angle, b, obs
        if seed is not None:
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                angle, b, obs = simulate_data()
        else:
            angle, b, obs = simulate_data()
        
        r = b * angle  # (n_pts, )
        theta = torch.stack([r * torch.cos(angle), 
                            r * torch.sin(angle)], dim=-1)  # (n_pts, 2)
        return {
            "angle": jnp.array(angle),
            "b": jnp.array(b),
            "r": jnp.array(r),
            "theta": jnp.array(theta),
        }, jnp.array(obs.unsqueeze(-1))

    def log_post(self, obs, theta_grid):
        r_vals = torch.sqrt(torch.sum(torch.square(theta_grid), dim=-1))
        angle = torch.atan2(theta_grid[:, 1], theta_grid[:, 0])
        theta_vals = angle + 2 * torch.pi * (angle < 0).float()
        b_hats = r_vals / theta_vals
        return D.Normal(obs, self.sigma).log_prob(b_hats)
    
    def grid_mask(self, theta_grid):
        r_vals = torch.sqrt(torch.sum(torch.square(theta_grid), dim=-1))
        angle = torch.atan2(theta_grid[:, 1], theta_grid[:, 0])
        theta_vals = angle + 2 * torch.pi * (angle < 0).float()
        b_hats = r_vals / theta_vals
        return (b_hats > 0.1 - self.epsilon) & (b_hats < 0.5 + self.epsilon)
