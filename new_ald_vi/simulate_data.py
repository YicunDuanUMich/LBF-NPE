import jax
import jax.numpy as jnp
import jax.random as jr
import distrax
import einops
import math
from dataclasses import dataclass, field
import equinox as eqx

from new_ald_vi.image_simulator import ImageAttributes


class DataSimulator:
    def generate_data_favi(self, batch_size, *, seed):
        raise NotImplementedError()
    
    def _log_post(self, *, obs, theta_grid):
        raise NotImplementedError()
    
    def log_post(self, obs_or_theta, theta_grid):
        return self._log_post(obs=obs_or_theta, theta_grid=theta_grid)
    
    def grid_mask(self, theta_grid):
        raise NotImplementedError()

@jax.tree_util.register_dataclass
@dataclass(kw_only=True)
class DataSimulatorDataClass(DataSimulator):
    epsilon: float = field(default=1e-5, metadata=dict(static=True))
    sigma: float = field(metadata=dict(static=True))


@jax.tree_util.register_dataclass
@dataclass(kw_only=True)
class BandsSimulator(DataSimulatorDataClass):
    def generate_data_favi(self, batch_size, *, seed):
        seeds = jr.split(seed, 2)
        theta = distrax.Uniform(jnp.array([-1.0, -1.0]), 
                                jnp.array([1.0, 1.0])).sample(seed=seeds[0], sample_shape=(batch_size,))
        r = jnp.abs(theta[:, 0] - theta[:, 1])
        y = distrax.Normal(r, self.sigma).sample(seed=seeds[1]).reshape(-1, 1)
        return {"theta": theta}, y

    def _log_post(self, *, obs, theta_grid):
        r = jnp.abs(theta_grid[:, 0] - theta_grid[:, 1])
        return distrax.Normal(obs, self.sigma).log_prob(r)
    
    def grid_mask(self, theta_grid):
        return jnp.all((theta_grid > -1.0 - self.epsilon) & \
                       (theta_grid < 1.0 + self.epsilon), axis=-1)


@jax.tree_util.register_dataclass
@dataclass(kw_only=True)
class RingSimulator(DataSimulatorDataClass):
    def generate_data_favi(self, batch_size, *, seed):
        seeds = jr.split(seed, 2)
        theta = distrax.Uniform(jnp.array([-1.0, -1.0]), 
                                jnp.array([1.0, 1.0])).sample(seed=seeds[0], sample_shape=(batch_size,))
        r = jnp.sum(jnp.square(theta), axis=-1)
        y = distrax.Normal(r, self.sigma).sample(seed=seeds[1]).reshape(-1, 1)
        return {"theta": theta}, y
    
    def _log_post(self, *, obs, theta_grid):
        r = jnp.sum(jnp.square(theta_grid), axis=-1)
        return distrax.Normal(obs, self.sigma).log_prob(r)
    
    def grid_mask(self, theta_grid):
        return jnp.all((theta_grid > -1.0 - self.epsilon) & \
                       (theta_grid < 1.0 + self.epsilon), axis=-1)
    

@jax.tree_util.register_dataclass
@dataclass(kw_only=True)
class HighDimRingSimulator(DataSimulatorDataClass):
    dim: int = field(metadata=dict(static=True))

    def generate_data_favi(self, batch_size, *, seed):
        seeds = jr.split(seed, 2)
        theta = distrax.Uniform(jnp.array([0.0] * self.dim), 
                                jnp.array([1.0] * self.dim)).sample(seed=seeds[0], 
                                                                    sample_shape=(batch_size,))
        r = jnp.sum(jnp.square(theta), axis=-1)
        y = distrax.Normal(r, self.sigma).sample(seed=seeds[1]).reshape(-1, 1)
        return {"theta": theta}, y
    
    def _log_post(self, *, obs, theta_grid):
        r = jnp.sum(jnp.square(theta_grid), axis=-1)
        return distrax.Normal(obs, self.sigma).log_prob(r)
    
    def grid_mask(self, theta_grid):
        return jnp.all((theta_grid > 0.0 - self.epsilon) & \
                       (theta_grid < 1.0 + self.epsilon), axis=-1)
    

@jax.tree_util.register_dataclass
@dataclass(kw_only=True)
class SpiralSimulator(DataSimulatorDataClass):
    def generate_data_favi(self, batch_size, *, seed):
        seeds = jr.split(seed, 3)
        angle = distrax.Uniform(0.0, 2 * jnp.pi).sample(seed=seeds[0], sample_shape=(batch_size,))
        b = distrax.Uniform(0.1, 0.5).sample(seed=seeds[1], sample_shape=(batch_size,))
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

    def _log_post(self, *, obs, theta_grid):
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


@jax.tree_util.register_dataclass
@dataclass(kw_only=True)
class UniformSpiralSimulator(SpiralSimulator):
    @classmethod
    @eqx.filter_jit
    def spiral_len(cls, b, angle):
        return 0.5 * b * (angle * jnp.sqrt(1 + angle ** 2) + jnp.arcsinh(angle))
    
    # @classmethod
    # @eqx.filter_jit
    # def find_angle(cls, b, s, u):
    #         u = jnp.clip(u, min=1e-3, max=1 - 1e-3)
    #         return jax.scipy.optimize.minimize(lambda x: jnp.square(cls.spiral_len(b, angle=x) - s)[0],
    #                                            x0=jnp.array([u * 2 * jnp.pi]),
    #                                            method="BFGS")

    def generate_data_favi(self, batch_size, *, seed):
        seeds = jr.split(seed, 3)
        u = distrax.Uniform(0.0, 1.0).sample(seed=seeds[0], sample_shape=(batch_size,))
        b = distrax.Uniform(0.1, 0.5).sample(seed=seeds[1], sample_shape=(batch_size,))
        y = distrax.Normal(b, self.sigma).sample(seed=seeds[2]).reshape(-1, 1)
        
        L = self.spiral_len(b, jnp.ones_like(b) * 2 * jnp.pi)
        s = u * L  # (batch_size, )
        n_s_pts = 1000  # setting to 5000 will give the same result
        s_pts = self.spiral_len(b, jnp.linspace(0.0, 2 * jnp.pi, n_s_pts).reshape(-1, 1))  # (n_s_pts, batch_size)
        angle = (jnp.argmin(jnp.abs(s_pts - s), axis=0) + 0.5) / n_s_pts * 2 * jnp.pi   # (batch_size, )
        
        # optimizer fails somtimes (don't use it)
        # angle = jax.vmap(self.find_angle, in_axes=(0, 0, 0))(b, s, u)
        
        r = b * angle  # (batch_size, )
        theta = jnp.stack([r * jnp.cos(angle), 
                           r * jnp.sin(angle)], axis=-1)  # (batch_size, 2)
        return {
            "angle": angle,
            "b": b,
            "r": r,
            "theta": theta,
        }, y
    

class StarImageSimulator(DataSimulator):
    def __init__(self, 
                 img_slen, 
                 max_objects, 
                 psf_stdev, 
                 background_intensity):
        self.image_attributes = ImageAttributes(
            img_height=img_slen,
            img_width=img_slen,
            max_objects=max_objects,
            psf_stdev=psf_stdev,
            background_intensity=background_intensity,
        )

    def generate_data_favi(self, batch_size, *, seed):
        true_catalog, images = self.image_attributes.generate(batch_size, seed=seed)
        locs = true_catalog["locs"]
        images = einops.rearrange(images, "b h w -> b 1 h w")
        img_above_min = images - jnp.min(images, axis=(1, 2, 3), keepdims=True)
        img_norm_factor = (jnp.max(images, axis=(1, 2, 3), keepdims=True) - \
                           jnp.min(images, axis=(1, 2, 3), keepdims=True))
        return {"theta": locs}, img_above_min / img_norm_factor

    def log_post(self, obs_or_theta, theta_grid):
        theta = obs_or_theta
        log_prob1 = distrax.Independent(distrax.Normal(theta[0, :], 0.1), 
                                        reinterpreted_batch_ndims=1).log_prob(theta_grid)
        log_prob2 = distrax.Independent(distrax.Normal(theta[1, :], 0.1), 
                                        reinterpreted_batch_ndims=1).log_prob(theta_grid)
        return jax.nn.logsumexp(jnp.stack([math.log(0.5) + log_prob1, 
                                           math.log(0.5) + log_prob2], axis=0), 
                                axis=0)
