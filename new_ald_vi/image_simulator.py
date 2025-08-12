import jax
import jax.numpy as jnp
import jax.random as jr
import distrax
import einops


class CatalogPrior:
    def __init__(
        self,
        max_objects: int,
        img_height: int,
        img_width: int,
        min_flux: float,
        pad,
    ):

        self.max_objects = max_objects
        self.count_dim = self.max_objects + 1

        self.img_height = img_height
        self.img_width = img_width
        self.pad = pad

        self.min_flux = jnp.array(min_flux)

        # self.count_prior = Categorical((1/self.D) * torch.ones(self.D).to(device))
        self.count_prior = distrax.Categorical(probs=jnp.eye(self.count_dim)[-1])
        self.flux_prior = distrax.Normal(10 * self.min_flux, 2 * self.min_flux)
        self.loc_prior = distrax.Uniform(
            jnp.zeros(2) + self.pad * jnp.ones(2),
            jnp.array([self.img_height, self.img_width])
            - self.pad * jnp.ones(2),
        )

    def sample(self, batch_size, *, seed):
        dim = self.count_dim
        seeds = jr.split(seed, 3)

        counts = self.count_prior.sample(seed=seeds[0], sample_shape=[batch_size])
        count_indicator = jnp.arange(1, dim).reshape(1, -1) <= counts.reshape(-1, 1)  # (b, m)
        fluxes = self.flux_prior.sample(
            seed=seeds[1], 
            sample_shape=[batch_size, self.max_objects]
        ) * count_indicator  # (b, m)
        locs = self.loc_prior.sample(
            seed=seeds[2], 
            sample_shape=[batch_size, self.max_objects]
        ) * einops.rearrange(count_indicator, "b m -> b m 1")  # (b, m, 2)

        return {
            "counts": counts, 
            "fluxes": fluxes, 
            "locs": locs,
        }


class ImageAttributes:
    def __init__(
        self,
        img_height: int,
        img_width: int,
        max_objects: int,
        psf_stdev: float,
        background_intensity: float,
    ):
        self.img_height = img_height
        self.img_width = img_width
        self.psf_marginal_h = einops.rearrange(1 + jnp.arange(self.img_height, dtype=jnp.float32), 
                                               "h -> 1 h 1 1")
        self.psf_marginal_w = einops.rearrange(1 + jnp.arange(self.img_width, dtype=jnp.float32),
                                               "w -> 1 1 w 1")

        self.max_objects = max_objects
        self.max_count = self.max_objects + 1

        self.psf_stdev = psf_stdev
        self.background_intensity = background_intensity

        self.catalog_prior = CatalogPrior(
            max_objects=self.max_objects,
            img_height=self.img_height,
            img_width=self.img_width,
            min_flux=2 * self.background_intensity,
            pad=2
        )

    def psf(self, loc_h, loc_w):
        loc_h = einops.rearrange(loc_h, "b m -> b 1 1 m")
        loc_w = einops.rearrange(loc_w, "b m -> b 1 1 m")
        logpsf = -(
            (self.psf_marginal_h - loc_h) ** 2
            + (self.psf_marginal_w - loc_w) ** 2
        ) / (2 * self.psf_stdev ** 2)  # (b, h, w, m)
        norm_factor = jax.nn.logsumexp(logpsf, axis=[1, 2], keepdims=True)  # (b, 1, 1, m)
        psf = jnp.exp(logpsf - norm_factor)
        return psf

    def generate(self, batch_size, *, seed):
        seeds = jr.split(seed, 2)
        catalogs = self.catalog_prior.sample(batch_size=batch_size, seed=seeds[0])

        source_intensities = (
            einops.rearrange(catalogs["fluxes"], "b m -> b 1 1 m")
            * self.psf(catalogs["locs"][:, :, 0], catalogs["locs"][:, :, 1])
        ).sum(axis=3)  # (b, h, w)
        total_intensities = source_intensities + self.background_intensity
        images = jr.poisson(key=seeds[1], lam=total_intensities)
        return {
            **catalogs,
            "total_intensities": total_intensities,
        }, images
