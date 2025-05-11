import jax.numpy as jnp
import jax.random as jr
import distrax


class TwoDimSimulator:
    def __init__(self, name, sigma):
        self.name = name
        self.epsilon = 1e-5
        self.sigma = sigma

    def generate_data_favi(self, n_pts, *, seed):
        raise NotImplementedError()
    
    def log_post(self, obs, theta_grid):
        raise NotImplementedError()
    
    def grid_mask(self, theta_grid):
        raise NotImplementedError()


class BandsSimulator(TwoDimSimulator):
    def __init__(self, sigma):
        super().__init__(name="bands", sigma=sigma)

    def generate_data_favi(self, n_pts, *, seed):
        seeds = jr.split(seed, 2)
        theta = distrax.Uniform(jnp.array([-1.0, -1.0]), 
                                jnp.array([1.0, 1.0])).sample(seed=seeds[0], sample_shape=(n_pts,))
        r = jnp.abs(theta[:, 0] - theta[:, 1])
        y = distrax.Normal(r, self.sigma).sample(seed=seeds[1]).reshape(-1, 1)
        return {"theta": theta}, y

    def log_post(self, obs, theta_grid):
        r = jnp.abs(theta_grid[:, 0] - theta_grid[:, 1])
        return distrax.Normal(obs, self.sigma).log_prob(r)
    
    def grid_mask(self, theta_grid):
        return jnp.all((theta_grid > -1.0 - self.epsilon) & \
                       (theta_grid < 1.0 + self.epsilon), axis=-1)


class RingSimulator(TwoDimSimulator):
    def __init__(self, sigma):
        super().__init__(name="ring", sigma=sigma)

    def generate_data_favi(self, n_pts, *, seed):
        seeds = jr.split(seed, 2)
        theta = distrax.Uniform(jnp.array([-1.0, -1.0]), 
                                jnp.array([1.0, 1.0])).sample(seed=seeds[0], sample_shape=(n_pts,))
        r = jnp.sum(jnp.square(theta), axis=-1)
        y = distrax.Normal(r, self.sigma).sample(seed=seeds[1]).reshape(-1, 1)
        return {"theta": theta}, y
    
    def log_post(self, obs, theta_grid):
        r = jnp.sum(jnp.square(theta_grid), axis=-1)
        return distrax.Normal(obs, self.sigma).log_prob(r)
    
    def grid_mask(self, theta_grid):
        return jnp.all((theta_grid > -1.0 - self.epsilon) & \
                       (theta_grid < 1.0 + self.epsilon), axis=-1)
    

class SpiralSimulator(TwoDimSimulator):
    def __init__(self, sigma):
        super().__init__(name="spiral", sigma=sigma)

    def generate_data_favi(self, n_pts, *, seed):
        seeds = jr.split(seed, 3)
        angle = distrax.Uniform(0.0, 2 * jnp.pi).sample(seed=seeds[0], sample_shape=(n_pts,))
        b = distrax.Uniform(0.1, 0.5).sample(seed=seeds[1], sample_shape=(n_pts,))
        y = distrax.Normal(b, self.sigma).sample(seed=seeds[2]).reshape(-1, 1)
        
        r = b * angle  # (n_pts, )
        theta = jnp.stack([r * jnp.cos(angle), 
                           r * jnp.sin(angle)], axis=-1)  # (n_pts, 2)
        return {
            "angle": angle,
            "b": b,
            "r": r,
            "theta": theta,
        }, y

    def log_post(self, obs, theta_grid):
        r_vals = jnp.sqrt(jnp.sum(jnp.square(theta_grid), axis=-1))
        angle = jnp.atan2(theta_grid[:, 1], theta_grid[:, 0])
        theta_vals = angle + 2 * jnp.pi * (angle < 0).astype(angle.dtype)
        b_hats = r_vals / theta_vals
        return distrax.Normal(obs, self.sigma).log_prob(b_hats)
    
    def grid_mask(self, theta_grid):
        r_vals = jnp.sqrt(jnp.sum(jnp.square(theta_grid), axis=-1))
        angle = jnp.atan2(theta_grid[:, 1], theta_grid[:, 0])
        theta_vals = angle + 2 * jnp.pi * (angle < 0).astype(angle.dtype)
        b_hats = r_vals / theta_vals
        return (b_hats > 0.1 - self.epsilon) & (b_hats < 0.5 + self.epsilon)
