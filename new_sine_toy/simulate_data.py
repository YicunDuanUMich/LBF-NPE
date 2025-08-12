import torch
import jax
import jax.numpy as jnp


class OneDimSimulator:
    def __init__(self, name, sigma):
        self.name = name
        self.sigma = sigma

    def generate_data_favi(self, n_pts, *, seed=None):
        raise NotImplementedError()
    
    def log_post(self, obs, theta_grid):
        raise NotImplementedError()


class SineSimulator(OneDimSimulator):
    def __init__(self, sigma):
        super().__init__(name="sine", sigma=sigma)

    def generate_data_favi(self, n_pts, *, seed=None):
        def simulate_data():
            theta = torch.rand(n_pts) * 2 * torch.pi
            epsilon = torch.randn(n_pts) * self.sigma
            x = torch.sin(2 * theta) + epsilon
            return theta, x
        if seed is not None:
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                theta, x = simulate_data()
        else:
            theta, x = simulate_data()
        return {"theta": jnp.array(theta.unsqueeze(-1))}, jnp.array(x.unsqueeze(-1))

    def log_post(self, obs, theta_grid):
        log_lik = -0.5 * (obs - torch.sin(2 * theta_grid)) ** 2 / self.sigma ** 2
        return log_lik - torch.logsumexp(log_lik, axis=0)
