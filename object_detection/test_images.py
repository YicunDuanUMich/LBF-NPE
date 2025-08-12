import torch
import jax.numpy as jnp
from torch.distributions import Poisson, Categorical, Normal
import matplotlib.pyplot as plt

from einops import repeat


class ImageAttributes:
    def __init__(
        self,
        img_height: int,
        img_width: int,
        max_objects: int,
        psf_stdev: float,
        background_intensity: float,
        device,
    ):
        self.img_height = img_height
        self.img_width = img_width
        self.PSF_marginal_H = (
            (1 + torch.arange(self.img_height, dtype=torch.float32))
            .view(1, self.img_height, 1, 1)
            .to(device)
        )
        self.PSF_marginal_W = (
            (1 + torch.arange(self.img_width, dtype=torch.float32))
            .view(1, 1, self.img_width, 1)
            .to(device)
        )

        self.max_objects = max_objects
        self.max_count = self.max_objects + 1

        self.psf_stdev = psf_stdev
        self.background_intensity = background_intensity
        self.device = device

    def psf(self, num_layers, loc_H, loc_W):
        logpsf = (
            -((self.PSF_marginal_H - loc_H.view(-1, 1, 1, num_layers)) ** 2)
              - (self.PSF_marginal_W - loc_W.view(-1, 1, 1, num_layers)) ** 2
        ) / (2 * self.psf_stdev**2)
        psf = (
            logpsf.to(self.device)
            - logpsf.logsumexp([1, 2]).view(-1, 1, 1, num_layers).to(self.device)
        ).exp()
        return psf

    def generate(self, prior, num=1):
        catalogs = prior.sample(num_catalogs=num)
        counts, fluxes, locs = catalogs

        source_intensities = (
            fluxes.view(num, 1, 1, self.max_objects).to(self.device)
            * self.psf(self.max_objects, locs[:, :, 0], locs[:, :, 1]).to(self.device)
        ).sum(3)
        total_intensities = source_intensities + self.background_intensity

        images = Poisson(total_intensities).sample()

        return [counts, fluxes, locs, total_intensities, images]
    

class ConstantLocsPrior:
    def __init__(self, low, high):
        self.low = low
        self.high = high

    def sample(self, sample_shape):
        mid_point = (self.low + self.high) / 2
        sample_shape_dict = {f"s{i}": s 
                             for i, s in enumerate(sample_shape)}
        return repeat(mid_point, "... ->" + " ".join([f"s{i}" for i in range(len(sample_shape))]) + " ...",
                      **sample_shape_dict)


class CatalogPrior:
    def __init__(
        self,
        max_objects: int,
        img_height: int,
        img_width: int,
        min_flux: float,
        device,
        pad=0,
    ):
        self.max_objects = max_objects
        self.count_dim = self.max_objects + 1

        self.img_height = img_height
        self.img_width = img_width
        self.pad = pad

        self.min_flux = torch.tensor(min_flux).to(device)

        # self.count_prior = Categorical((1/self.D) * torch.ones(self.D).to(device))
        self.count_prior = Categorical(torch.eye(self.count_dim)[-1].to(device))
        self.flux_prior = Normal(10 * self.min_flux, 2 * self.min_flux)
        self.loc_prior = ConstantLocsPrior(
            torch.zeros(2).to(device) - self.pad * torch.ones(2).to(device),
            torch.tensor((self.img_height, self.img_width)).to(device)
            + self.pad * torch.ones(2).to(device),
        )
        self.device = device

    def sample(
        self,
        num_catalogs=1,
    ):
        counts = self.count_prior.sample([num_catalogs])
        count_indicator = torch.arange(1, self.count_dim).unsqueeze(0).to(
            self.device
        ) <= counts.unsqueeze(1)

        fluxes = (
            self.flux_prior.sample([num_catalogs, self.max_objects])
            * count_indicator
        )
        locs = self.loc_prior.sample(
            [num_catalogs, self.max_objects]
        ) * count_indicator.unsqueeze(2)

        return [counts, fluxes, locs]


def generate(num_images):
    img_dim = 4  # Needs to be square for now
    img_width = img_dim
    img_height = img_dim
    max_objects = 1
    psf_stdev = 1
    background_intensity = 100.0
    device = "cuda:0"

    prior = CatalogPrior(
        max_objects=max_objects,
        img_height=img_height,
        img_width=img_width,
        min_flux=2 * background_intensity,
        device=device,
    )

    image_attributes = ImageAttributes(
        img_height=img_height,
        img_width=img_width,
        max_objects=max_objects,
        psf_stdev=psf_stdev,
        background_intensity=background_intensity,
        device=device,
    )

    true_counts, true_fluxes, true_locs, true_total_intensities, images = (
        image_attributes.generate(prior, num_images)
    )

    locs, images = jnp.array(true_locs.cpu()), jnp.array(images.unsqueeze(1).cpu())
    # num = images - jnp.min(images, axis=(1, 2, 3))[:, None, None, None]
    # denom = (jnp.max(images, axis=(1, 2, 3)) - jnp.min(images, axis=(1, 2, 3)))[
    #     :, None, None, None
    # ]
    return locs, images


if __name__ == "__main__":
    locs, images = generate(16)
    image_max = jnp.max(images)
    image_min = jnp.min(images)
    for i, sub_img in enumerate(images):
        sub_img = sub_img.squeeze(0)
        fig, ax = plt.subplots(1, 1, figsize=(3, 3))
        ax.imshow(sub_img, vmin=image_min, vmax=image_max)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(f"./output_images/image_{i:03d}.jpg")
        plt.close(fig)
