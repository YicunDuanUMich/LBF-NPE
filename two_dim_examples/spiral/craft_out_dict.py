from pathlib import Path
import sys
sys.path.insert(0, f"{Path.home()}/ald-vi/")

import hydra
import torch
import jax.numpy as jnp
import numpy as np

from pathlib import Path

from two_dim_examples.spiral.simulate_data import BandsSimulator, RingSimulator, SpiralSimulator
from two_dim_examples.spiral.ckpt_manager import load_model
from two_dim_examples.spiral.val_step import adaptive_infer, mdn_infer, nf_infer, tensor_to_jnp, jnp_to_tensor


@hydra.main(version_base=None, config_path="./configs", config_name=None)
def main(cfg):
    output_dir = Path("./plot_outputs")
    output_dir.mkdir(exist_ok=True)

    adaptive_coeff_model = hydra.utils.instantiate(cfg.coeff_model)
    adaptive_suff_model = hydra.utils.instantiate(cfg.suff_model)
    mdn_model = hydra.utils.instantiate(cfg.mdn_model)
    nf_model = hydra.utils.instantiate(cfg.nf_model)

    log_dir = Path(cfg.log_dir)
    adaptive_coeff_model = load_model(adaptive_coeff_model, filename=log_dir / cfg.adaptive_coeff_ckpt_name)
    adaptive_suff_model = load_model(adaptive_suff_model, filename=log_dir / cfg.adaptive_suff_ckpt_name)
    mdn_model = load_model(mdn_model, filename=log_dir / cfg.mdn_ckpt_name)
    nf_model = load_model(nf_model, filename=log_dir / cfg.nf_ckpt_name)

    task = cfg.task
    if task == "bands":
        data_simulator = BandsSimulator(sigma=0.1)
    elif task == "ring":
        data_simulator = RingSimulator(sigma=0.1)
    elif task == "spiral":
        data_simulator = SpiralSimulator(sigma=0.01)
    else:
        raise NotImplementedError()

    if task == "bands":
        # y = jnp.linspace(0.05, 1.95, num_obs).reshape(-1, 1)
        y = jnp.array([0.7, 0.8]).reshape(-1, 1)
    elif task == "ring":
        # y = jnp.linspace(0.05, 0.95, num_obs).reshape(-1, 1)
        y = jnp.array([0.7, 0.8]).reshape(-1, 1)
    elif task == "spiral":
        # y = jnp.linspace(0.1, 0.5, num_obs).reshape(-1, 1)
        y = jnp.array([0.35, 0.4]).reshape(-1, 1)
    else:
        raise NotImplementedError()
    

    val_dummy_grid = torch.linspace(cfg.val_grid_start_point, 
                                    cfg.val_grid_end_point,
                                    cfg.val_grid_n_pts)
    eval_pts = torch.cartesian_prod(val_dummy_grid, val_dummy_grid)
    eval_pts_mask = data_simulator.grid_mask(eval_pts)

    adaptive_out_dict = adaptive_infer(adaptive_coeff_model, 
                                       adaptive_suff_model, 
                                       eval_pts=tensor_to_jnp(eval_pts), 
                                       y=y, 
                                       key=None)
    mdn_out_dict = mdn_infer(mdn_model, 
                             eval_pts=tensor_to_jnp(eval_pts), 
                             y=y, 
                             key=None)
    nf_out_dict = nf_infer(nf_model, 
                            eval_pts=tensor_to_jnp(eval_pts), 
                            eval_pts_mask=tensor_to_jnp(eval_pts_mask), 
                            y=y)
    
    X, Y = torch.meshgrid(val_dummy_grid, val_dummy_grid, indexing="ij")  # (n_pts, n_pts)
    true_lps = []
    for sub_y in y:
        true_lps.append(data_simulator.log_post(jnp_to_tensor(sub_y), eval_pts).view(X.shape))
    true_lps = torch.stack(true_lps, dim=0)
    true_d = true_lps.exp()
    save_dict = {
        "adaptive": np.array(adaptive_out_dict["pred_densities"]),
        "mdn": np.array(mdn_out_dict["pred_densities"]),
        "nf": np.array(nf_out_dict["pred_densities"]),
        "X": X.numpy(),
        "Y": Y.numpy(),
        "true_densities": true_d.numpy(),
    }
    with open(output_dir / f"{task}_out_dicts.npz", "wb") as f:
        np.savez(f, **save_dict)


if __name__ == "__main__":
    main()
