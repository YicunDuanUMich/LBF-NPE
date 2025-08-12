import jax.numpy as jnp
import torch
import torch.distributions as D
from torch.distributions.independent import Independent
import math

from object_detection.images import ImageAttributes
from object_detection.prior import CatalogPrior


def generate_data_favi(num_images, *, seed=None):
    img_dim = 16  # Needs to be square for now
    img_width = img_dim
    img_height = img_dim
    max_objects = 2
    psf_stdev = 1
    background_intensity = 100.0
    device = "cuda"

    prior = CatalogPrior(
        max_objects=max_objects,
        img_height=img_height,
        img_width=img_width,
        min_flux=2 * background_intensity,
        device=device,
        pad=2,
    )

    image_attributes = ImageAttributes(
        img_height=img_height,
        img_width=img_width,
        max_objects=max_objects,
        psf_stdev=psf_stdev,
        background_intensity=background_intensity,
        device=device,
    )

    if seed is not None:
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            image_true_params, images = image_attributes.generate(prior, num_images)
    else:
        image_true_params, images = image_attributes.generate(prior, num_images)

    locs = image_true_params["locs"]
    locs = jnp.array(locs.cpu())
    images = jnp.array(images.unsqueeze(1).cpu())
    num = images - jnp.min(images, axis=(1, 2, 3))[:, None, None, None]
    denom = (jnp.max(images, axis=(1, 2, 3)) - jnp.min(images, axis=(1, 2, 3)))[
        :, None, None, None
    ]
    return locs, num / denom


def log_post(true_locs, latent_grid):
    log_prob1 = Independent(D.Normal(true_locs[0, :], 0.1), reinterpreted_batch_ndims=1).log_prob(latent_grid)
    log_prob2 = Independent(D.Normal(true_locs[1, :], 0.1), reinterpreted_batch_ndims=1).log_prob(latent_grid)
    return torch.logsumexp(torch.stack([math.log(0.5) + log_prob1, 
                                        math.log(0.5) + log_prob2], dim=0), dim=0)
