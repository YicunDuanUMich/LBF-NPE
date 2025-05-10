from pathlib import Path
import sys
sys.path.insert(0, f"{Path.home()}/ald-vi/")

import matplotlib.pyplot as plt

# import os
# os.environ["JAX_DEBUG"] = "1"
# os.environ["CUDA_VISIBLE_DEVICES"] = "7"
# import jax
# jax.config.update("jax_disable_jit", True)

# import os
# os.environ["JAX_LOG_COMPILES"] = "1"  # log each compilation

import hydra
import tqdm

from new_sine_toy.setup import setup


@hydra.main(version_base=None, config_path="./configs", config_name=None)
def main(cfg):
    print("package path:", sys.path)

    font_size = 20
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.size": font_size,
        "axes.labelsize": font_size,
        "axes.titlesize": font_size,
        "legend.fontsize": font_size,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "figure.dpi": 250,  # high-res output
        "lines.linewidth": 2.0,
        "lines.markersize": 8,
    })

    setup_dict = setup(cfg)
    step_fn = setup_dict["step_fn"]
    val_step_fn = setup_dict["val_step_fn"]
    checkpoint_fn = setup_dict["checkpoint_fn"]
    total_epochs = setup_dict["total_epochs"]

    tr_dict = setup_dict["training_state_dict"]
    
    log_freq = setup_dict["log_freq"]
    log_writer = setup_dict["log_writer"]
    
    global_steps_record = {
        "steps": 0,
    }
    for i in tqdm.tqdm(list(range(total_epochs))):
        tr_dict, global_steps_record = step_fn(tr_dict, global_steps_record)
        # log and test
        if (i + 1) % log_freq == 0:
            checkpoint_fn(tr_dict, i=i)
            val_step_fn(tr_dict, global_step=global_steps_record["steps"])
    log_writer.close()


if __name__ == "__main__":
    main()
