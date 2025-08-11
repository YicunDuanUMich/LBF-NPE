import os
import random
import math

import einops
import hydra
import numpy as np
import itertools
import tqdm

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
import matplotlib.pyplot as plt
from dataclasses import dataclass, field, fields
from einops import rearrange
from optax.assignment import hungarian_algorithm

from numpyro import distributions as dist
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from typing import Union
from jaxtyping import PyTree
from scipy.ndimage import gaussian_filter

from new_ald_vi.ckpt_manager import AdaptiveCKPTManager, MDNCKPTManager, NFCKPTManager
from new_ald_vi.simulate_data import (DataSimulator, 
                                      BandsSimulator, 
                                      RingSimulator, 
                                      SpiralSimulator, 
                                      UniformSpiralSimulator,
                                      StarImageSimulator,
                                      HighDimRingSimulator)


def kl_div(p: jax.Array, q: jax.Array, eps=1e-5):
    return jnp.sum(p * (jnp.log(p + eps) - jnp.log(q + eps)))


class TwoDTrainer:
    def train_step(self, 
                   data_simulator: DataSimulator, 
                   log_writer: SummaryWriter): 
        raise NotImplementedError()
    
    def val_step(self, 
                 seed: jax.Array,
                 data_simulator: DataSimulator,
                 log_writer: SummaryWriter):
        raise NotImplementedError()
    
    @property
    def val_n_pts(self):
        assert self.val_dummy_grid.ndim == 1
        return self.val_dummy_grid.shape[0]
    
    @property
    def val_eval_pts(self):
        assert self.val_dummy_grid.ndim == 1
        n_pts = self.val_dummy_grid.shape[0]
        eval_pts = jnp.stack(
            jnp.meshgrid(self.val_dummy_grid, self.val_dummy_grid, indexing="ij"), 
            axis=-1)  # (n_pts, n_pts, 2)
        eval_pts = einops.rearrange(eval_pts, 
                                    "n_pts1 n_pts2 two -> (n_pts1 n_pts2) two",
                                    n_pts1=n_pts, n_pts2=n_pts)
        return eval_pts
    
    def get_val_true_densities(self, theta, y, log_post_fn):
        true_lps = jax.vmap(log_post_fn, in_axes=(0, None))(y, self.val_eval_pts)  # (b, n_pts * n_pts)
        true_densities = jnp.exp(true_lps)
        true_densities = einops.rearrange(true_densities,
                                          "b (n_pts1 n_pts2) -> b n_pts1 n_pts2",
                                          n_pts1=self.val_n_pts, n_pts2=self.val_n_pts)
        return true_densities
    
    def val_draw_postd_calc_kl(self, 
                                pred_densities, 
                                true_densities, 
                                theta,
                                log_writer: SummaryWriter):
        X, Y = jnp.meshgrid(self.val_dummy_grid, self.val_dummy_grid, indexing="ij")  # (n_pts, n_pts)
        kl_div_dict = {
            "forward_kl_div": [],
            "reverse_kl_div": [],
            "forward_kl_div_d1": [],
            "reverse_kl_div_d1": [],
            "forward_kl_div_d2": [],
            "reverse_kl_div_d2": [],
        }
        for i in range(pred_densities.shape[0]):
            pred_d = pred_densities[i]
            assert pred_d.shape == X.shape
            pred_norm_d = pred_d / jnp.sum(pred_d)
            pred_norm_d1 = jnp.sum(pred_norm_d, axis=-1)
            pred_norm_d2 = jnp.sum(pred_norm_d, axis=-2)

            true_d = true_densities[i]
            assert true_d.shape == X.shape
            true_norm_d = true_d / jnp.sum(true_d)
            true_norm_d1 = jnp.sum(true_norm_d, axis=-1)
            true_norm_d2 = jnp.sum(true_norm_d, axis=-2)

            kl_div_dict["forward_kl_div"].append(kl_div(p=true_norm_d, q=pred_norm_d))
            kl_div_dict["reverse_kl_div"].append(kl_div(p=pred_norm_d, q=true_norm_d))
            kl_div_dict["forward_kl_div_d1"].append(kl_div(p=true_norm_d1, q=pred_norm_d1))
            kl_div_dict["reverse_kl_div_d1"].append(kl_div(p=pred_norm_d1, q=true_norm_d1))
            kl_div_dict["forward_kl_div_d2"].append(kl_div(p=true_norm_d2, q=pred_norm_d2))
            kl_div_dict["reverse_kl_div_d2"].append(kl_div(p=pred_norm_d2, q=true_norm_d2))

            if i < 20:  # only record the first 20 
                fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
                ax[0, 1].pcolormesh(X, Y, gaussian_filter(pred_norm_d, sigma=0.01))
                ax[0, 0].plot(pred_norm_d2, self.val_dummy_grid, c="g")
                ax[0, 0].invert_xaxis()
                ax[1, 1].plot(self.val_dummy_grid, pred_norm_d1, c="g")
                ax[1, 1].invert_yaxis()
                if theta.ndim == 2:
                    ax[0, 0].axhline(theta[i][1], c="r")
                    ax[1, 1].axvline(theta[i][0], c="r")
                    ax[0, 1].axhline(theta[i][1], c="r")
                    ax[0, 1].axvline(theta[i][0], c="r")
                elif theta.ndim == 3:
                    ax[0, 1].scatter(theta[i][:, 0], theta[i][:, 1], c="r", s=10)
                    ax[0, 2].scatter(theta[i][:, 0], theta[i][:, 1], c="r", s=10)
                else:
                    raise NotImplementedError()
                ax[1, 0].remove()
                
                ax[0, 2].pcolormesh(X, Y, true_norm_d)
                ax[0, 3].plot(true_norm_d2, self.val_dummy_grid, c="b")
                ax[1, 2].plot(self.val_dummy_grid, true_norm_d1, c="b")
                ax[1, 2].invert_yaxis()
                ax[1, 3].remove()
                
                log_writer.add_figure(f"val/obs_{i:02d}_density_fig", fig, global_step=self.global_steps_record["k1_steps"].item())
                plt.close(fig)
        
        avg_kl_div_dict = {
            k: sum(v).item() / len(v)
            for k, v in kl_div_dict.items()
        }
        for k, v in avg_kl_div_dict.items():
            log_writer.add_scalar(f"val/avg_{k}", v, global_step=self.global_steps_record["k1_steps"].item())
        return avg_kl_div_dict
    

@jax.tree_util.register_dataclass
@dataclass(kw_only=True)
class Adaptive2DTrainer(TwoDTrainer):
    model: eqx.Module
    suff_model: eqx.Module
    key: jax.Array
    batch_size: int = field(metadata=dict(static=True))
    val_batch_size: int = field(metadata=dict(static=True))
    k1: int = field(metadata=dict(static=True))
    k2: int = field(metadata=dict(static=True))
    use_loss_weight: bool = field(metadata=dict(static=True))
    optimizer: Union[optax.GradientTransformationExtraArgs, optax.GradientTransformation]
    opt_state: PyTree
    suff_optimizer: Union[optax.GradientTransformationExtraArgs, optax.GradientTransformation]
    suff_opt_state: PyTree
    dummy_grid: jax.Array
    val_dummy_grid: jax.Array
    global_steps_record: dict[jax.Array]

    @classmethod
    def create(cls, cfg):
        self_dict = {f.name: None for f in fields(cls)}

        self_dict["model"] = hydra.utils.instantiate(cfg.coeff_model)
        self_dict["suff_model"] = hydra.utils.instantiate(cfg.suff_model)

        self_dict["key"] = jr.key(cfg.seed)

        self_dict["batch_size"] = cfg.batch_size
        self_dict["val_batch_size"] = cfg.val_batch_size
        self_dict["k1"] = cfg.adaptive_k1
        self_dict["k2"] = cfg.adaptive_k2
        self_dict["use_loss_weight"] = cfg.adaptive_use_loss_weight
        
        if cfg.coeff_model_optimizer_type == "adamw":
            optimizer = optax.adamw
        elif cfg.coeff_model_optimizer_type == "sgd":
            optimizer = optax.sgd
        else:
            raise NotImplementedError()
        self_dict["optimizer"] = optimizer(**cfg.coeff_model_optimizer_kwargs)
        self_dict["opt_state"] = self_dict["optimizer"].init(eqx.filter(self_dict["model"], 
                                                                        eqx.is_inexact_array))

        if cfg.suff_model_optimizer_type == "adamw":
            suff_optimizer = optax.adamw
        elif cfg.suff_model_optimizer_type == "sgd":
            suff_optimizer = optax.sgd
        else:
            raise NotImplementedError()
        self_dict["suff_optimizer"] = suff_optimizer(**cfg.suff_model_optimizer_kwargs)
        self_dict["suff_opt_state"] = self_dict["suff_optimizer"].init(eqx.filter(self_dict["suff_model"], 
                                                                                  eqx.is_inexact_array))

        self_dict["dummy_grid"] = jnp.linspace(cfg.adaptive_train_grid_start_point, 
                                                cfg.adaptive_train_grid_end_point, 
                                                cfg.adaptive_train_grid_n_pts)
        self_dict["val_dummy_grid"] = jnp.linspace(cfg.val_grid_start_point, 
                                                cfg.val_grid_end_point,
                                                cfg.val_grid_n_pts)
        self_dict["global_steps_record"] = {
            "k1_steps": jnp.zeros(1, dtype=jnp.int32),
            "k2_steps": jnp.zeros(1, dtype=jnp.int32),
        }
        return cls(**self_dict)

    @property
    @eqx.filter_jit
    def train_eval_pts(self):
        assert self.dummy_grid.ndim == 1
        n_pts = self.dummy_grid.shape[0]
        eval_pts = jnp.stack(
            jnp.meshgrid(self.dummy_grid, self.dummy_grid, indexing="ij"), 
            axis=-1)  # (n_pts, n_pts, 2)
        eval_pts = einops.rearrange(eval_pts, 
                                    "n_pts1 n_pts2 two -> (n_pts1 n_pts2) two",
                                    n_pts1=n_pts, n_pts2=n_pts)
        return eval_pts

    def train_step(self, 
                   data_simulator: DataSimulator, 
                   log_writer: SummaryWriter):  
        for _ in range(self.k1):
            latent_variables, y = data_simulator.generate_data_favi(self.batch_size, seed=self.key)
            tr_dict, loss_value = self.make_step(latent_variables["theta"], y)
            self.model = tr_dict["model"]
            self.opt_state = tr_dict["opt_state"]
            self.key = tr_dict["key"]
            log_writer.add_scalar("loss/train_model", 
                                  loss_value.item(), 
                                  global_step=self.global_steps_record["k1_steps"].item())
            self.global_steps_record["k1_steps"] += 1

        for _ in range(self.k2):
            latent_variables, y = data_simulator.generate_data_favi(self.batch_size, seed=self.key)
            tr_dict, loss_value = self.make_step_suff(latent_variables["theta"], y)
            self.suff_model = tr_dict["suff_model"]
            self.suff_opt_state = tr_dict["suff_opt_state"]
            self.key = tr_dict["key"]
            log_writer.add_scalar("loss/train_suff_model", 
                                  loss_value.item(), 
                                  global_step=self.global_steps_record["k2_steps"].item())
            self.global_steps_record["k2_steps"] += 1

    @eqx.filter_jit
    def make_step(self, theta, y):
        new_tr_dict = {}
        loss_value, grads = eqx.filter_value_and_grad(self.loss_comp)(self.model, theta, y)
        # assert not jnp.isnan(grads)
        model_updates, new_tr_dict["opt_state"] = self.optimizer.update(
            grads, self.opt_state, eqx.filter(self.model, eqx.is_array)
        )
        new_tr_dict["model"] = eqx.apply_updates(self.model, model_updates)
        new_tr_dict["key"] = jr.split(self.key)[0]
        return new_tr_dict, loss_value
    
    @eqx.filter_jit
    def make_step_suff(self, theta, y):
        new_tr_dict = {}
        loss_value, grads = eqx.filter_value_and_grad(self.suff_loss_comp)(self.suff_model, theta, y)
        # assert not jnp.isnan(grads)
        suff_model_updates, new_tr_dict["suff_opt_state"] = self.suff_optimizer.update(
            grads, 
            self.suff_opt_state, 
            eqx.filter(self.suff_model, eqx.is_array)
        )
        new_tr_dict["suff_model"] = eqx.apply_updates(self.suff_model, suff_model_updates)
        new_tr_dict["key"] = jr.split(self.key)[0]
        return new_tr_dict, loss_value
    
    @eqx.filter_jit
    def loss_comp(self, model, theta, y):
        # compute the integral first
        infer_dict = self.run_infer(model, self.suff_model, self.train_eval_pts, y, self.key)
        integrated_temp = jnp.trapezoid(infer_dict["pred_densities"], self.dummy_grid, axis=-1)
        integrals = jnp.trapezoid(integrated_temp, self.dummy_grid, axis=-1)  # (b, )

        # compute the dot product next
        bvec_true = jax.vmap(self.suff_model.__call__, in_axes=(0, None))(theta, self.key)  # (b, b_fn)
        nums = jnp.sum(bvec_true * infer_dict["coeffs"], axis=-1)  # (b, )
        nums = jnp.clip(nums, min=-10.0, max=10.0)

        if self.use_loss_weight:
            r = jnp.sqrt((theta ** 2).sum(axis=-1))
            angle = jnp.atan2(theta[:, 1], theta[:, 0])
            angle = angle + 2 * jnp.pi * (angle < 0).astype(angle.dtype)
            dist_loss_weight = 0.8 * jnp.pi * angle * r
            # dist_loss_weight = 1 + 200 * jnp.sqrt((theta ** 2).sum(axis=-1))  # (b, )
        else:
            dist_loss_weight = jnp.ones_like(theta[..., 0])
        return (dist_loss_weight * (-1 * nums + jnp.log(integrals))).mean()
    
    @eqx.filter_jit
    def suff_loss_comp(self, suff_model, theta, y):
        # compute the integral first
        infer_dict = self.run_infer(self.model, suff_model, self.train_eval_pts, y, self.key)
        integrated_temp = jnp.trapezoid(infer_dict["pred_densities"], self.dummy_grid, axis=-1)
        integrals = jnp.trapezoid(integrated_temp, self.dummy_grid, axis=-1)

        # compute the dot product next
        bvec_true = jax.vmap(suff_model.__call__, in_axes=(0, None))(theta, self.key)
        nums = jnp.sum(bvec_true * infer_dict["coeffs"], axis=-1)
        nums = jnp.clip(nums, min=-10.0, max=10.0)

        if self.use_loss_weight:
            r = jnp.sqrt((theta ** 2).sum(axis=-1))
            angle = jnp.atan2(theta[:, 1], theta[:, 0])
            angle = angle + 2 * jnp.pi * (angle < 0).astype(angle.dtype)
            dist_loss_weight = 0.8 * jnp.pi * angle * r
            # dist_loss_weight = 1 + 200 * jnp.sqrt((theta ** 2).sum(axis=-1))  # (b, )
        else:
            dist_loss_weight = jnp.ones_like(theta[..., 0])
        return (dist_loss_weight * (-1 * nums + jnp.log(integrals))).mean()
    
    # the checkpoint can only contain models and use this function to do infer
    @classmethod
    @eqx.filter_jit
    def run_infer(cls, coeff_model, suff_model, eval_pts, y, key):
        n_pts = math.floor(math.sqrt(eval_pts.shape[0]))
        bvec = jax.vmap(suff_model.__call__, in_axes=(0, None))(eval_pts, key)  # (n_pts * n_pts, b_fn)
        coeffs = jax.vmap(coeff_model.__call__, in_axes=(0, None))(y, key)  # (b, b_fn)
        dotted = coeffs @ bvec.T
        dotted = jnp.clip(dotted, min=-10.0, max=10.0)
        pred_densities = jnp.exp(dotted)
        pred_densities = einops.rearrange(
            pred_densities, "b (dim1 dim2) -> b dim1 dim2", dim1=n_pts, dim2=n_pts
        )
        return {
            "bvec": bvec,
            "coeffs": coeffs,
            "pred_densities": pred_densities,
        }

    def val_step(self, 
                 seed: jax.Array,
                 data_simulator: DataSimulator,
                 log_writer: SummaryWriter):
        latent_variables, y = data_simulator.generate_data_favi(self.val_batch_size, seed=seed)
        theta = latent_variables["theta"]

        infer_dict = self.run_infer(self.model, 
                                    self.suff_model, 
                                    eval_pts=self.val_eval_pts, 
                                    y=y, 
                                    key=seed)
        bvec = infer_dict["bvec"]
        coeffs = infer_dict["coeffs"]
        pred_densities = infer_dict["pred_densities"]

        b_fn_max = jnp.max(bvec).item()
        b_fn_min = jnp.min(bvec).item()
        coeffs_max = jnp.max(coeffs).item()
        coeffs_min = jnp.min(coeffs).item()
        log_writer.add_scalar(f"val/b_fn_min", b_fn_min, global_step=self.global_steps_record["k1_steps"].item())
        log_writer.add_scalar(f"val/b_fn_max", b_fn_max, global_step=self.global_steps_record["k1_steps"].item())
        log_writer.add_scalar(f"val/coeffs_min", coeffs_min, global_step=self.global_steps_record["k1_steps"].item())
        log_writer.add_scalar(f"val/coeffs_max", coeffs_max, global_step=self.global_steps_record["k1_steps"].item())

        bvec = bvec.T.reshape(-1, self.val_n_pts, self.val_n_pts)  # (b_fn, n_pts, n_pts)

        n_b_fn = bvec.shape[0]
        b_fn_plot_ncols = math.floor(math.sqrt(n_b_fn))
        if b_fn_plot_ncols ** 2 < n_b_fn:
            b_fn_plot_ncols += 1
        assert n_b_fn % b_fn_plot_ncols == 0
        b_fn_plot_nrows = n_b_fn // b_fn_plot_ncols
        fig, axes = plt.subplots(ncols=b_fn_plot_ncols, nrows=b_fn_plot_nrows, 
                                figsize=(b_fn_plot_ncols * 4, b_fn_plot_nrows * 4),
                                constrained_layout=True)
        for b_fn_index, ax in enumerate(axes.flatten()):
            if b_fn_index >= n_b_fn:
                break
            im = ax.imshow(jnp.rot90(bvec[b_fn_index]), vmin=b_fn_min, vmax=b_fn_max)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"Basis Function: {b_fn_index + 1}")
        cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.07)
        cbar.set_label("Basis Function Value")
        # fig.tight_layout()
        log_writer.add_figure(f"val/full_basis_fn_plot", fig, global_step=self.global_steps_record["k1_steps"].item())
        plt.close(fig)

        if n_b_fn > 20:  # draw a sub plot if there are too many basis functions
            fig, axes = plt.subplots(ncols=5, nrows=4, 
                                    figsize=(5 * 3, 4 * 3),
                                    constrained_layout=True)
            for b_fn_index, ax in enumerate(axes.flatten()):
                if b_fn_index >= 20:
                    break
                im = ax.imshow(jnp.rot90(bvec[b_fn_index]), vmin=b_fn_min, vmax=b_fn_max)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"Basis Function: {b_fn_index + 1}")
            cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.07)
            cbar.set_label("Basis Function Value")
            # fig.tight_layout()
            log_writer.add_figure(f"val/sub_basis_fn_plot", fig, global_step=self.global_steps_record["k1_steps"].item())
            plt.close(fig)

        true_densities = self.get_val_true_densities(theta, y, data_simulator.log_post)
        return self.val_draw_postd_calc_kl(pred_densities, true_densities, theta, log_writer)
    

@jax.tree_util.register_dataclass
@dataclass(kw_only=True)
class AdaptiveHighDTrainer(Adaptive2DTrainer):
    train_grid_start_point: float = field(metadata=dict(static=True))
    train_grid_end_point: float = field(metadata=dict(static=True))
    train_grid_n_pts: int = field(metadata=dict(static=True))
    val_grid_start_point: float = field(metadata=dict(static=True))
    val_grid_end_point: float = field(metadata=dict(static=True))
    val_grid_one_side_n_pts: int = field(metadata=dict(static=True))
    coord_dim: int = field(metadata=dict(static=True))

    @classmethod
    def create(cls, cfg):
        new_obj = super().create(cfg)
        assert not new_obj.use_loss_weight
        new_obj.train_grid_start_point = cfg.adaptive_train_grid_start_point
        new_obj.train_grid_end_point = cfg.adaptive_train_grid_end_point
        new_obj.train_grid_n_pts = cfg.adaptive_train_grid_n_pts
        new_obj.val_grid_start_point = cfg.val_grid_start_point
        new_obj.val_grid_end_point = cfg.val_grid_end_point
        new_obj.val_grid_one_side_n_pts = cfg.val_grid_one_side_n_pts
        new_obj.coord_dim = cfg.coord_dim
        assert new_obj.coord_dim > 2
        new_obj.dummy_grid = None
        new_obj.val_dummy_grid = None
        return new_obj
    
    @property
    @eqx.filter_jit
    def train_eval_pts(self):
        raise NotImplementedError()
    
    @eqx.filter_jit
    def get_train_eval_pts(self):
        return jr.uniform(self.key,
                            (self.train_grid_n_pts, self.coord_dim),
                            minval=self.train_grid_start_point,
                            maxval=self.train_grid_end_point)
    
    @eqx.filter_jit
    def loss_comp(self, model, theta, y):
        eval_pts = self.get_train_eval_pts()
    
        # compute the integral first
        infer_dict = self.run_infer(model, self.suff_model, eval_pts, y, self.key)
        integrals = infer_dict["pred_densities"].sum(axis=(-1, -2))  # (b, )

        # compute the dot product next
        bvec_true = jax.vmap(self.suff_model.__call__, in_axes=(0, None))(theta, self.key)  # (b, b_fn)
        nums = jnp.sum(bvec_true * infer_dict["coeffs"], axis=-1)  # (b, )
        nums = jnp.clip(nums, min=-10.0, max=10.0)
        return (-1 * nums + jnp.log(integrals)).mean()
    
    @eqx.filter_jit
    def suff_loss_comp(self, suff_model, theta, y):
        eval_pts = self.get_train_eval_pts()
    
        # compute the integral first
        infer_dict = self.run_infer(self.model, suff_model, eval_pts, y, self.key)
        integrals = infer_dict["pred_densities"].sum(axis=(-1, -2))  # (b, )

        # compute the dot product next
        bvec_true = jax.vmap(suff_model.__call__, in_axes=(0, None))(theta, self.key)  # (b, b_fn)
        nums = jnp.sum(bvec_true * infer_dict["coeffs"], axis=-1)  # (b, )
        nums = jnp.clip(nums, min=-10.0, max=10.0)
        return (-1 * nums + jnp.log(integrals)).mean()

    @property
    def val_n_pts(self):
        raise NotImplementedError()

    @property
    def val_eval_pts(self):
        raise NotImplementedError()
    
    # jitting this function will cause muliple compilations; it's a tradeoff
    @eqx.filter_jit
    def get_val_eval_pts(self, fixed_dim1: int, fixed_dim2: int, repeats_per_pt: int, key: jax.Array):
        val_dummy_grid = jnp.linspace(self.val_grid_start_point, 
                                      self.val_grid_end_point,
                                      self.val_grid_one_side_n_pts)
        eval_pts = jnp.stack(
            jnp.meshgrid(val_dummy_grid, val_dummy_grid, indexing="ij"), 
            axis=-1)  # (n_pts, n_pts, 2)
        eval_pts = einops.repeat(eval_pts, 
                                "n_pts1 n_pts2 two -> r (n_pts1 n_pts2) two",
                                r=repeats_per_pt)
        full_eval_pts = jr.uniform(key,
                                    (repeats_per_pt, eval_pts.shape[1], self.coord_dim),
                                    minval=self.val_grid_start_point,
                                    maxval=self.val_grid_end_point)
        full_eval_pts = full_eval_pts.at[:, :, fixed_dim1].set(eval_pts[:, :, 0])
        full_eval_pts = full_eval_pts.at[:, :, fixed_dim2].set(eval_pts[:, :, 1])
        return full_eval_pts  # (r, n_pts * n_pts, coord_dim)
    
    def get_val_true_densities(self, theta, y, log_post_fn):
        raise NotImplementedError()
    
    @eqx.filter_jit
    def get_val_true_densities(self, theta, y, log_post_fn, val_eval_pts):
        vmap_log_post_fn = jax.vmap(
            jax.vmap(log_post_fn, in_axes=(None, 0)), 
            in_axes=(0, None))
        true_lps = vmap_log_post_fn(y, val_eval_pts)  # (b, r, n_pts * n_pts)
        true_densities = jnp.exp(true_lps).sum(axis=1)  # (b, n_pts * n_pts)
        true_densities = einops.rearrange(true_densities,
                                          "b (n_pts1 n_pts2) -> b n_pts1 n_pts2",
                                          n_pts1=self.val_grid_one_side_n_pts, 
                                          n_pts2=self.val_grid_one_side_n_pts)
        return true_densities

    @eqx.filter_jit
    def get_val_pred_densities(self, y, val_eval_pts):
        if val_eval_pts.shape[0] > 20:  # avoid out of memory
            def scan_fn(sum_pd, sub_val_eval_pts):
                output = self.run_infer(self.model, 
                                        self.suff_model, 
                                        sub_val_eval_pts, 
                                        y, 
                                        self.key)
                return sum_pd + output["pred_densities"], None
            return jax.lax.scan(scan_fn, 
                                jnp.zeros((y.shape[0], 
                                            self.val_grid_one_side_n_pts, 
                                            self.val_grid_one_side_n_pts)), 
                                val_eval_pts)[0]

        vmap_run_infer = jax.vmap(self.run_infer, 
                                  in_axes=(None, None, 0, None, None),
                                  out_axes={
                                      "bvec": 1,
                                      "coeffs": 1,
                                      "pred_densities": 1,
                                  })
        out_dict = vmap_run_infer(self.model, 
                                  self.suff_model, 
                                  val_eval_pts, 
                                  y, 
                                  self.key)
        return out_dict["pred_densities"].sum(axis=1)
    
    def val_draw_postd_calc_kl(self, 
                                pred_densities, 
                                true_densities, 
                                theta,
                                log_writer: SummaryWriter):
        raise NotImplementedError()
    
    def val_draw_postd_calc_kl(self, 
                                pred_densities, 
                                true_densities, 
                                fixed_dim1,
                                fixed_dim2,
                                theta,
                                log_writer: SummaryWriter,
                                num_record_obs: int):
        val_dummy_grid = jnp.linspace(self.val_grid_start_point, 
                                      self.val_grid_end_point,
                                      self.val_grid_one_side_n_pts)
        X, Y = jnp.meshgrid(val_dummy_grid, val_dummy_grid, indexing="ij")  # (n_pts, n_pts)
        kl_div_dict = {
            "forward_kl_div": [],
            "reverse_kl_div": [],
            "forward_kl_div_d1": [],
            "reverse_kl_div_d1": [],
            "forward_kl_div_d2": [],
            "reverse_kl_div_d2": [],
        }
        for i in range(pred_densities.shape[0]):
            pred_d = pred_densities[i]
            assert pred_d.shape == X.shape
            pred_norm_d = pred_d / jnp.sum(pred_d)
            pred_norm_d1 = jnp.sum(pred_norm_d, axis=-1)
            pred_norm_d2 = jnp.sum(pred_norm_d, axis=-2)

            true_d = true_densities[i]
            assert true_d.shape == X.shape
            true_norm_d = true_d / jnp.sum(true_d)
            true_norm_d1 = jnp.sum(true_norm_d, axis=-1)
            true_norm_d2 = jnp.sum(true_norm_d, axis=-2)

            kl_div_dict["forward_kl_div"].append(kl_div(p=true_norm_d, q=pred_norm_d))
            kl_div_dict["reverse_kl_div"].append(kl_div(p=pred_norm_d, q=true_norm_d))
            kl_div_dict["forward_kl_div_d1"].append(kl_div(p=true_norm_d1, q=pred_norm_d1))
            kl_div_dict["reverse_kl_div_d1"].append(kl_div(p=pred_norm_d1, q=true_norm_d1))
            kl_div_dict["forward_kl_div_d2"].append(kl_div(p=true_norm_d2, q=pred_norm_d2))
            kl_div_dict["reverse_kl_div_d2"].append(kl_div(p=pred_norm_d2, q=true_norm_d2))

            if i < num_record_obs:
                fig, ax = plt.subplots(nrows=2, ncols=4, figsize=(20, 10))
                ax[0, 1].pcolormesh(X, Y, gaussian_filter(pred_norm_d, sigma=0.01))
                ax[0, 0].plot(pred_norm_d2, val_dummy_grid, c="g")
                ax[0, 0].invert_xaxis()
                ax[1, 1].plot(val_dummy_grid, pred_norm_d1, c="g")
                ax[1, 1].invert_yaxis()
                ax[0, 0].axhline(theta[i][fixed_dim2], c="r")
                ax[1, 1].axvline(theta[i][fixed_dim1], c="r")
                ax[0, 1].axhline(theta[i][fixed_dim2], c="r")
                ax[0, 1].axvline(theta[i][fixed_dim1], c="r")
                ax[1, 0].remove()
                
                ax[0, 2].pcolormesh(X, Y, true_norm_d)
                ax[0, 3].plot(true_norm_d2, val_dummy_grid, c="b")
                ax[1, 2].plot(val_dummy_grid, true_norm_d1, c="b")
                ax[1, 2].invert_yaxis()
                ax[1, 3].remove()
                
                log_writer.add_figure(f"val/obs_{i:02d}_density_dim_{fixed_dim1:02d}_{fixed_dim2:02d}_fig", 
                                      fig, 
                                      global_step=self.global_steps_record["k1_steps"].item())
                plt.close(fig)
        
        avg_kl_div_dict = {
            k: sum(v).item() / len(v)
            for k, v in kl_div_dict.items()
        }
        for k, v in avg_kl_div_dict.items():
            log_writer.add_scalar(f"val/avg_{k}_dim_{fixed_dim1:02d}_{fixed_dim2:02d}", 
                                  v, 
                                  global_step=self.global_steps_record["k1_steps"].item())
        return avg_kl_div_dict
    
    def val_step(self, 
                 seed: jax.Array,
                 data_simulator: DataSimulator,
                 log_writer: SummaryWriter):
        latent_variables, y = data_simulator.generate_data_favi(self.val_batch_size, seed=seed)
        theta = latent_variables["theta"]

        kl_div_dict = {
            "forward_kl_div": [],
            "reverse_kl_div": [],
            "forward_kl_div_d1": [],
            "reverse_kl_div_d1": [],
            "forward_kl_div_d2": [],
            "reverse_kl_div_d2": [],
        }
        print("val:", end="")
        dim_comb = list(itertools.combinations(range(self.coord_dim), 2))
        if len(dim_comb) > 10:
            dim_comb = random.Random(7272).sample(dim_comb, 10)
        for fixed_dim1, fixed_dim2 in tqdm.tqdm(dim_comb):
            val_eval_pts = self.get_val_eval_pts(fixed_dim1, 
                                                 fixed_dim2, 
                                                 repeats_per_pt=1000,
                                                 key=self.key)  # (1000, n_pts * n_pts, coord_dim)
            pred_densities = self.get_val_pred_densities(y, val_eval_pts)
            true_densities = self.get_val_true_densities(theta, y, data_simulator.log_post, val_eval_pts)
            cur_kl_div_dict = self.val_draw_postd_calc_kl(pred_densities, 
                                                            true_densities,
                                                            fixed_dim1,
                                                            fixed_dim2,
                                                            theta,
                                                            log_writer,
                                                            num_record_obs=3)
            for k, v in cur_kl_div_dict.items():
                kl_div_dict[k].append(v)

        avg_kl_div_dict = {
            k: sum(v) / len(v)
            for k, v in kl_div_dict.items()
        }
        for k, v in avg_kl_div_dict.items():
            log_writer.add_scalar(f"val/avg_{k}", 
                                  v, 
                                  global_step=self.global_steps_record["k1_steps"].item())
        return avg_kl_div_dict
    
    

@jax.tree_util.register_dataclass
@dataclass(kw_only=True)
class AdaptiveObjectDetectionTrainer(Adaptive2DTrainer):
    train_grid_start_point: float = field(metadata=dict(static=True))
    train_grid_end_point: float = field(metadata=dict(static=True))
    train_grid_n_pts: int = field(metadata=dict(static=True))

    @classmethod
    def create(cls, cfg):
        new_obj = super().create(cfg)
        assert not new_obj.use_loss_weight
        new_obj.train_grid_start_point = cfg.adaptive_train_grid_start_point
        new_obj.train_grid_end_point = cfg.adaptive_train_grid_end_point
        new_obj.train_grid_n_pts = cfg.adaptive_train_grid_n_pts
        new_obj.dummy_grid = None
        return new_obj

    @property
    @eqx.filter_jit
    def train_eval_pts(self):
        raise NotImplementedError()
    
    @eqx.filter_jit
    def loss_comp(self, model, theta, y):
        eval_pts = jr.uniform(self.key,
                              (self.train_grid_n_pts, 2),
                              minval=self.train_grid_start_point,
                              maxval=self.train_grid_end_point)
    
        # compute the integral first
        infer_dict = self.run_infer(model, self.suff_model, eval_pts, y, self.key)
        integrals = infer_dict["pred_densities"].sum(axis=(-1, -2))  # (b, )

        # compute the dot product next
        theta1 = theta[:, 0, :]
        theta2 = theta[:, 1, :]
        bvec_true1 = jax.vmap(self.suff_model.__call__, in_axes=(0, None))(theta1, self.key)  # (b, b_fn)
        nums1 = jnp.sum(bvec_true1 * infer_dict["coeffs"], axis=-1)  # (b, )
        nums1 = jnp.clip(nums1, min=-10.0, max=10.0)
        bvec_true2 = jax.vmap(self.suff_model.__call__, in_axes=(0, None))(theta2, self.key)  # (b, b_fn)
        nums2 = jnp.sum(bvec_true2 * infer_dict["coeffs"], axis=-1)  # (b, )
        nums2 = jnp.clip(nums2, min=-10.0, max=10.0)

        loss1 = (-1 * nums1 + jnp.log(integrals)).mean()
        loss2 = (-1 * nums2 + jnp.log(integrals)).mean()
        return loss1 + loss2
    
    @eqx.filter_jit
    def suff_loss_comp(self, suff_model, theta, y):
        eval_pts = jr.uniform(self.key,
                              (self.train_grid_n_pts, 2),
                              minval=self.train_grid_start_point,
                              maxval=self.train_grid_end_point)
    
        # compute the integral first
        infer_dict = self.run_infer(self.model, suff_model, eval_pts, y, self.key)
        integrals = infer_dict["pred_densities"].sum(axis=(-1, -2))  # (b, )

        # compute the dot product next
        theta1 = theta[:, 0, :]
        theta2 = theta[:, 1, :]
        bvec_true1 = jax.vmap(suff_model.__call__, in_axes=(0, None))(theta1, self.key)  # (b, b_fn)
        nums1 = jnp.sum(bvec_true1 * infer_dict["coeffs"], axis=-1)  # (b, )
        nums1 = jnp.clip(nums1, min=-10.0, max=10.0)
        bvec_true2 = jax.vmap(suff_model.__call__, in_axes=(0, None))(theta2, self.key)  # (b, b_fn)
        nums2 = jnp.sum(bvec_true2 * infer_dict["coeffs"], axis=-1)  # (b, )
        nums2 = jnp.clip(nums2, min=-10.0, max=10.0)

        loss1 = (-1 * nums1 + jnp.log(integrals)).mean()
        loss2 = (-1 * nums2 + jnp.log(integrals)).mean()
        return loss1 + loss2
    
    def get_val_true_densities(self, theta, y, log_post_fn):
        true_lps = jax.vmap(log_post_fn, in_axes=(0, None))(theta, self.val_eval_pts)  # (b, n_pts * n_pts)
        true_densities = jnp.exp(true_lps)
        true_densities = einops.rearrange(true_densities,
                                          "b (n_pts1 n_pts2) -> b n_pts1 n_pts2",
                                          n_pts1=self.val_n_pts, n_pts2=self.val_n_pts)
        return true_densities
    

@jax.tree_util.register_dataclass
@dataclass(kw_only=True)
class MDN2DTrainer(TwoDTrainer):
    model: eqx.Module
    key: jax.Array
    batch_size: int = field(metadata=dict(static=True))
    val_batch_size: int = field(metadata=dict(static=True))
    k: int = field(metadata=dict(static=True))
    optimizer: Union[optax.GradientTransformationExtraArgs, optax.GradientTransformation]
    opt_state: PyTree
    val_dummy_grid: jax.Array
    global_steps_record: dict[jax.Array]

    @classmethod
    def create(cls, cfg):
        self_dict = {f.name: None for f in fields(cls)}

        self_dict["model"] = hydra.utils.instantiate(cfg.mdn_model)

        self_dict["key"] = jr.key(cfg.seed)

        self_dict["batch_size"] = cfg.batch_size
        self_dict["val_batch_size"] = cfg.val_batch_size
        self_dict["k"] = cfg.mdn_k

        if cfg.mdn_model_optimizer_type == "adamw":
            optimizer = optax.adamw
        elif cfg.mdn_model_optimizer_type == "sgd":
            optimizer = optax.sgd
        else:
            raise NotImplementedError()
        self_dict["optimizer"] = optimizer(**cfg.mdn_model_optimizer_kwargs)
        self_dict["opt_state"] = self_dict["optimizer"].init(eqx.filter(self_dict["model"], eqx.is_inexact_array))

        self_dict["val_dummy_grid"] = jnp.linspace(cfg.val_grid_start_point, 
                                                    cfg.val_grid_end_point,
                                                    cfg.val_grid_n_pts)
        self_dict["global_steps_record"] = {
            "k1_steps": jnp.zeros(1, dtype=jnp.int32),
        }
        return cls(**self_dict)
        
    def train_step(
        self,
        data_simulator: DataSimulator,
        log_writer: SummaryWriter,
    ):  
        for _ in range(self.k):
            latent_variables, y = data_simulator.generate_data_favi(self.batch_size, seed=self.key)
            tr_dict, loss_value = self.make_step(latent_variables["theta"],
                                                y,
                                                tr_dict)
            self.model = tr_dict["model"]
            self.opt_state = tr_dict["opt_state"]
            self.key = tr_dict["key"]
            log_writer.add_scalar("loss/train_mdn_model", 
                                  loss_value.item(), 
                                  global_step=self.global_steps_record["k1_steps"].item())
            self.global_steps_record["k1_steps"] += 1

    @eqx.filter_jit
    def make_step(self, theta, y):
        new_tr_dict = {}
        # take a gradient step for the parameter model
        loss_value, grads = eqx.filter_value_and_grad(self.loss_comp)(self.model, theta, y)

        model_updates, new_tr_dict["opt_state"] = self.optimizer.update(
            grads, 
            self.opt_state, 
            eqx.filter(self.model, eqx.is_array)
        )
        new_tr_dict["model"] = eqx.apply_updates(self.model, model_updates)
        new_tr_dict["key"] = jr.split(self.key)[0]
        return new_tr_dict, loss_value

    @eqx.filter_jit
    def loss_comp(self, model, theta, y):
        params = jax.vmap(model.__call__, in_axes=(0, None))(y, self.key)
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
        return -1 * mixture.log_prob(theta).mean()

    @classmethod
    @eqx.filter_jit
    def run_infer(cls, mdn_model, eval_pts, y, key):
        n_pts = math.floor(math.sqrt(eval_pts.shape[0]))

        params = jax.vmap(mdn_model.__call__, in_axes=(0, None))(y, key)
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
        eval_pts = einops.repeat(
            eval_pts, "n_pts dim -> n_pts b dim", b=params.shape[0]
        )
        lps = mixture.log_prob(eval_pts)
        pred_densities = jnp.exp(lps)
        pred_densities = einops.rearrange(
            pred_densities, "(n_pts1 n_pts2) b -> b n_pts1 n_pts2", n_pts1=n_pts, n_pts2=n_pts
        )
        return {
            "pred_densities": pred_densities,
        }
    
    def val_step(self, 
                 seed: jax.Array,
                 data_simulator: DataSimulator,
                 log_writer: SummaryWriter):
        latent_variables, y = data_simulator.generate_data_favi(self.val_batch_size, seed=seed)
        theta = latent_variables["theta"]

        infer_dict = self.run_infer(self.model, 
                                    eval_pts=self.val_eval_pts, 
                                    y=y, 
                                    key=seed)
        pred_densities = infer_dict["pred_densities"]  # (b, n_pts, n_pts)
        true_densities = self.get_val_true_densities(theta, y, data_simulator.log_post)  # (b, n_pts, n_pts)
        return self.val_draw_postd_calc_kl(pred_densities, true_densities, theta, log_writer)
    

@jax.tree_util.register_dataclass
@dataclass(kw_only=True)
class NF2DTrainer(TwoDTrainer):
    model: eqx.Module
    key: jax.Array
    batch_size: int = field(metadata=dict(static=True))
    val_batch_size: int = field(metadata=dict(static=True))
    k: int = field(metadata=dict(static=True))
    use_loss_weight: bool = field(metadata=dict(static=True))
    optimizer: Union[optax.GradientTransformationExtraArgs, optax.GradientTransformation]
    opt_state: PyTree
    val_dummy_grid: jax.Array
    global_steps_record: dict[jax.Array]

    @classmethod
    def create(cls, cfg):
        self_dict = {f.name: None for f in fields(cls)}

        self_dict["model"] = hydra.utils.instantiate(cfg.nf_model)
        
        self_dict["key"] = jr.key(cfg.seed)

        self_dict["batch_size"] = cfg.batch_size
        self_dict["val_batch_size"] = cfg.val_batch_size
        self_dict["k"] = cfg.nf_k
        self_dict["use_loss_weight"] = cfg.nf_use_loss_weight

        if cfg.nf_model_optimizer_type == "adamw":
            optimizer = optax.adamw
        elif cfg.nf_model_optimizer_type == "sgd":
            optimizer = optax.sgd
        else:
            raise NotImplementedError()
        self_dict["optimizer"] = optimizer(**cfg.nf_model_optimizer_kwargs)
        self_dict["opt_state"] = self_dict["optimizer"].init(eqx.filter(self_dict["model"], eqx.is_inexact_array))

        self_dict["val_dummy_grid"] = jnp.linspace(cfg.val_grid_start_point, 
                                                    cfg.val_grid_end_point,
                                                    cfg.val_grid_n_pts)
        self_dict["global_steps_record"] = {
            "k1_steps": jnp.zeros(1, dtype=jnp.int32),
        }
        return cls(**self_dict)

    def train_step(
        self,
        data_simulator: DataSimulator,
        log_writer: SummaryWriter,
    ):  
        for _ in range(self.k):
            latent_variables, y = data_simulator.generate_data_favi(self.batch_size, seed=self.key)
            tr_dict, loss_value = self.make_step(latent_variables["theta"], y)
            self.model = tr_dict["model"]
            self.opt_state = tr_dict["opt_state"]
            self.key = tr_dict["key"]
            log_writer.add_scalar("loss/train_nf_model", 
                                  loss_value.item(), 
                                  global_step=self.global_steps_record["k1_steps"].item())
            self.global_steps_record["k1_steps"] += 1

    @eqx.filter_jit
    def make_step(self, theta, y):
        new_tr_dict = {}
        # take a gradient step for the parameter model
        loss_value, grads = eqx.filter_value_and_grad(self.loss_comp)(self.model, theta, y)

        model_updates, new_tr_dict["opt_state"] = self.optimizer.update(
            grads, 
            self.opt_state, 
            eqx.filter(self.model, eqx.is_array)
        )
        new_tr_dict["model"] = eqx.apply_updates(self.model, model_updates)
        new_tr_dict["key"] = jr.split(self.key)[0]
        return new_tr_dict, loss_value
    
    @eqx.filter_jit
    def loss_comp(self, model, theta, y):
        log_prob = jax.vmap(model.log_prob, in_axes=(0, 0))(theta, y)
        if self.use_loss_weight:
            r = jnp.sqrt((theta ** 2).sum(axis=-1))
            angle = jnp.atan2(theta[:, 1], theta[:, 0])
            angle = angle + 2 * jnp.pi * (angle < 0).astype(angle.dtype)
            dist_loss_weight = 0.1 + 0.8 * jnp.pi * angle * r
            # dist_loss_weight = 1 + 200 * jnp.sqrt((theta ** 2).sum(axis=-1))  # (b, )
        else:
            dist_loss_weight = jnp.ones_like(theta[..., 0])
        return -1 * (dist_loss_weight * log_prob).mean()

    @classmethod
    # @eqx.filter_jit
    def run_infer(cls, nf_model, eval_pts, eval_pts_mask, y):
        n_pts = math.floor(math.sqrt(eval_pts.shape[0]))
        pred_densities = []
        for sub_y in y:
            pred_densities.append(nf_model.post_log_prob(sub_y, eval_pts))
        pred_densities = jnp.stack(pred_densities, axis=0) * eval_pts_mask  # (b, n_pts * n_pts)
        pred_densities = jnp.exp(pred_densities) * eval_pts_mask
        pred_densities = einops.rearrange(
            pred_densities, "b (dim1 dim2) -> b dim1 dim2", dim1=n_pts, dim2=n_pts
        )
        return {
            "pred_densities": pred_densities,
        }
    
    def val_step(self,
                 seed: jax.Array,
                 data_simulator: DataSimulator,
                 log_writer: SummaryWriter):
        latent_variables, y = data_simulator.generate_data_favi(self.val_batch_size, seed=seed)
        theta = latent_variables["theta"]

        eval_pts = self.val_eval_pts
        eval_pts_mask = data_simulator.grid_mask(eval_pts)  # (n_pts * n_pts)

        infer_dict = self.run_infer(self.model, 
                                    eval_pts=eval_pts, 
                                    eval_pts_mask=eval_pts_mask, 
                                    y=y)
        pred_densities = infer_dict["pred_densities"]  # (b, n_pts, n_pts)
        true_densities = self.get_val_true_densities(theta, y, data_simulator.log_post)
        return self.val_draw_postd_calc_kl(pred_densities, true_densities, theta, log_writer)


@jax.tree_util.register_dataclass
@dataclass(kw_only=True)
class AdaptiveRanking2DTrainer(Adaptive2DTrainer):
    train_grid_start_point: float = field(metadata=dict(static=True))
    train_grid_end_point: float = field(metadata=dict(static=True))
    train_grid_n_pts: int = field(metadata=dict(static=True))
    val_grid_start_point: float = field(metadata=dict(static=True))
    val_grid_end_point: float = field(metadata=dict(static=True))
    val_grid_n_pts: int = field(metadata=dict(static=True))
    n_ranking: int = field(metadata=dict(static=True))
    n_basis_fcns: int = field(metadata=dict(static=True))
    output_scale: float = field(metadata=dict(static=True))

    @classmethod
    def create(cls, cfg):
        new_obj = super().create(cfg)
        assert not new_obj.use_loss_weight
        new_obj.train_grid_start_point = cfg.adaptive_train_grid_start_point
        new_obj.train_grid_end_point = cfg.adaptive_train_grid_end_point
        new_obj.train_grid_n_pts = cfg.adaptive_train_grid_n_pts
        new_obj.val_grid_start_point = cfg.val_grid_start_point
        new_obj.val_grid_end_point = cfg.val_grid_end_point
        new_obj.val_grid_n_pts = cfg.val_grid_n_pts
        
        new_obj.n_ranking = cfg.adaptive_n_ranking
        new_obj.n_basis_fcns = cfg.adaptive_n_basis_fcns
        new_obj.output_scale = cfg.adaptive_output_scale

        return new_obj
    
    @property
    @eqx.filter_jit
    def train_eval_pts(self):
        raise NotImplementedError()
    
    @eqx.filter_jit
    def generate_n_ranking_tensors(self, true_theta: jax.Array):
        keys = jr.split(self.key)
        loc_pts = jr.uniform(keys[0], (self.batch_size, self.n_ranking - 1, 2),
                              minval=self.train_grid_start_point,
                              maxval=self.train_grid_end_point)
        loc_pts = jnp.concat([loc_pts, jnp.expand_dims(true_theta, axis=1)],
                             axis=1)
        sphere_pts = jr.normal(keys[1], (self.batch_size, self.n_ranking, self.n_basis_fcns), 
                               dtype=jnp.float64)
        sphere_pts = sphere_pts / jnp.clip(jnp.linalg.norm(sphere_pts, axis=-1, keepdims=True), 
                                           min=1e-8) * self.output_scale
        sphere_pts = sphere_pts.astype(jnp.float32)
        return sphere_pts, loc_pts
        
    @eqx.filter_jit
    def loss_comp(self, model, theta, y):
        sphere_pts, loc_pts = self.generate_n_ranking_tensors(theta)  # (b, n_ranking, b_fn), (b, n_ranking, 2)
        ranking_logP = jax.vmap(self.suff_model.__call__, in_axes=(0, 0, None))(sphere_pts, loc_pts, self.key)  # (b, n_ranking, n_ranking)
        max_ranking_logp_index = jnp.argmax(ranking_logP[:, :, -1], axis=1, keepdims=True)  # (b, 1)
        max_ranking_logp_index = jnp.expand_dims(max_ranking_logp_index, axis=-1)  # (b, 1, 1)
        max_ranking_sphere_pts = jnp.take_along_axis(sphere_pts, indices=max_ranking_logp_index, axis=1).squeeze(1)  # (b, b_fn)
        coeffs = jax.vmap(model.__call__, in_axes=(0, None))(y, self.key)  # (b, b_fn)
        logp = jnp.sum(max_ranking_sphere_pts * coeffs, axis=1)  # (b, )
        return -1 * logp.mean()
    
    @eqx.filter_jit
    def suff_loss_comp(self, suff_model, theta, y):
        sphere_pts, loc_pts = self.generate_n_ranking_tensors(theta)  # (b, n_ranking, b_fn), (b, n_ranking, 2)
        ranking_logP = jax.vmap(suff_model.__call__, in_axes=(0, 0, None))(sphere_pts, loc_pts, self.key)  # (b, n_ranking, n_ranking)
        coeffs = jax.vmap(self.model.__call__, in_axes=(0, None))(y, self.key)  # (b, b_fn)
        logp = jnp.sum(sphere_pts * jnp.expand_dims(coeffs, axis=1), axis=2)
        max_logp_index = jnp.argmax(logp, axis=1, keepdims=True)  # (b, 1)
        ranking_logp = jnp.take_along_axis(ranking_logP[:, :, -1], indices=max_logp_index, axis=1)  # (b, 1)
        return -1 * ranking_logp.mean()
    
    @classmethod
    @eqx.filter_jit
    def _to_perm(cls, rows, cols):
        B, K = rows.shape
        P = jnp.zeros((B, K, K), dtype=jnp.int32)
        b = jnp.repeat(jnp.arange(B)[:, None], K, axis=1)
        return P.at[b, rows, cols].set(1)
    
    @classmethod
    @eqx.filter_jit
    def run_infer(cls, 
                  coeff_model, 
                  suff_model, 
                  eval_pts, 
                  y, 
                  key, 
                  *, 
                  n_ranking: int, 
                  n_basis_fcns: int,
                  output_scale: float,
                  ranking_p_acc: int):
        n_pts = math.floor(math.sqrt(eval_pts.shape[0]))
        keys = jr.split(key)
        r_perm_indexes = jr.permutation(keys[0], eval_pts.shape[0])  # (n_eval_pts, )
        inv_perm_indexes = jnp.argsort(r_perm_indexes)
        assert eval_pts.shape[0] % n_ranking == 0
        r_perm_eval_pts = eval_pts[r_perm_indexes, :].reshape(-1, n_ranking, 2)  # (bb, n_ranking, 2)
        coeffs = jax.vmap(coeff_model.__call__, in_axes=(0, None))(y, keys[1])  # (b, b_fn)
        def run_one_infer(i, p):
            sub_keys = jr.split(jr.key(i))
            sphere_pts = jr.normal(sub_keys[0], r_perm_eval_pts.shape[:-1] + (n_basis_fcns, ), dtype=jnp.float64)
            sphere_pts = sphere_pts / jnp.clip(jnp.linalg.norm(sphere_pts, axis=-1, keepdims=True), 
                                            min=1e-8) * output_scale  # (bb, n_ranking, b_fn)
            sphere_pts = sphere_pts.astype(jnp.float32)
            ranking_C = jax.vmap(suff_model.get_C, in_axes=(0, 0))(sphere_pts, r_perm_eval_pts)  # (bb, n_ranking, n_ranking)
            h_sphere, h_loc = jax.vmap(hungarian_algorithm, out_axes=(0, 0))(ranking_C)  # (bb, n_ranking)
            hungarian_assign = cls._to_perm(h_loc, h_sphere)  # (bb, n_ranking, n_ranking)
            assigned_sphere_pts = jnp.matmul(hungarian_assign, sphere_pts)  # (bb, n_ranking, b_fn)
            assigned_sphere_pts = assigned_sphere_pts.reshape(-1, n_basis_fcns)  # (n_eval_pts, b_fn)
            assigned_sphere_pts = assigned_sphere_pts[inv_perm_indexes, :]  # (n_eval_pts, b_fn)
            logp = coeffs @ assigned_sphere_pts.T  # (b, n_eval_pts)
            return p + jnp.exp(logp)
        p = jax.lax.fori_loop(0, ranking_p_acc, run_one_infer, jnp.zeros((y.shape[0], eval_pts.shape[0])))  # (b, n_eval_pts)
        p = p / jnp.sum(p, axis=1, keepdims=True)
        return rearrange(p, "b (dim1 dim2) -> b dim1 dim2", dim1=n_pts, dim2=n_pts)

    def val_step(self, 
                 seed: jax.Array,
                 data_simulator: DataSimulator,
                 log_writer: SummaryWriter):
        latent_variables, y = data_simulator.generate_data_favi(self.val_batch_size, seed=seed)
        theta = latent_variables["theta"]

        pred_densities = self.run_infer(self.model, 
                                        self.suff_model, 
                                        eval_pts=self.val_eval_pts, 
                                        y=y, 
                                        key=seed,
                                        n_ranking=self.n_ranking,
                                        n_basis_fcns=self.n_basis_fcns,
                                        output_scale=self.output_scale,
                                        ranking_p_acc=100)
        true_densities = self.get_val_true_densities(theta, y, data_simulator.log_post)
        return self.val_draw_postd_calc_kl(pred_densities, true_densities, theta, log_writer)


def select_2d_trainer(method, cfg):
    if method == "adaptive":
        trainer, ckpt_manager = Adaptive2DTrainer.create(cfg), AdaptiveCKPTManager
    elif method == "mdn":
        trainer, ckpt_manager = MDN2DTrainer.create(cfg), MDNCKPTManager
    elif method == "nf":
        trainer, ckpt_manager = NF2DTrainer.create(cfg), NFCKPTManager
    elif method == "adaptive_ranking":
        trainer, ckpt_manager = AdaptiveRanking2DTrainer.create(cfg), AdaptiveCKPTManager
    else:
        raise NotImplementedError()
    return trainer, ckpt_manager


def setup(cfg):
    task = cfg.task
    seed = cfg.seed
    method = cfg.method

    np.random.seed(seed)
    random.seed(seed)

    if task == "bands":
        data_simulator = BandsSimulator(sigma=0.1)
        trainer, ckpt_manager = select_2d_trainer(method, cfg)
    elif task == "ring":
        data_simulator = RingSimulator(sigma=0.1)
        trainer, ckpt_manager = select_2d_trainer(method, cfg)
    elif task == "spiral":
        data_simulator = SpiralSimulator(sigma=0.01)
        # data_simulator = UniformSpiralSimulator(sigma=0.01)
        trainer, ckpt_manager = select_2d_trainer(method, cfg)
    elif task == "object_detection":
        data_simulator = StarImageSimulator(img_slen=16, 
                                            max_objects=2, 
                                            psf_stdev=1.0, 
                                            background_intensity=100.0)
        assert method == "adaptive"
        trainer, ckpt_manager = AdaptiveObjectDetectionTrainer.create(cfg), AdaptiveCKPTManager
    elif task == "high_dim_ring":
        data_simulator = HighDimRingSimulator(sigma=0.1, dim=cfg.coord_dim)
        assert method == "adaptive"
        trainer, ckpt_manager = AdaptiveHighDTrainer.create(cfg), AdaptiveCKPTManager
    else:
        raise NotImplementedError()
    
    log_dir = cfg.log_dir
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    exp_name = cfg.exp_name
    log_freq = cfg.log_freq
    log_writer = SummaryWriter(log_dir=Path(log_dir) / exp_name)
    
    ckpt_manager = ckpt_manager(log_path=log_dir, 
                                exp_name=exp_name, 
                                best_metric_name="forward_kl_div",
                                best_metric_lower_better=True)

    return {
        "seed": seed,
        "trainer": trainer,
        "ckpt_manager": ckpt_manager,
        "total_epochs": cfg.total_epochs,
        "data_simulator": data_simulator,
        "log_freq": log_freq,
        "log_writer": log_writer,
    }
