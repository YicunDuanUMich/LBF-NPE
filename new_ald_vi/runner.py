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
import jax
jax.config.update("jax_enable_x64", True)
import jax.random as jr

from new_ald_vi.setup import setup


@hydra.main(version_base=None, config_path="./configs", config_name=None)
def main(cfg):
    print("package path:", sys.path)

    font_size = 20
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
    seed = setup_dict["seed"]
    trainer = setup_dict["trainer"]
    ckpt_manager = setup_dict["ckpt_manager"]
    total_epochs = setup_dict["total_epochs"]
    data_simulator = setup_dict["data_simulator"]
    log_freq = setup_dict["log_freq"]
    log_writer = setup_dict["log_writer"]
    
    for i in tqdm.tqdm(list(range(total_epochs))):
        trainer.train_step(data_simulator, log_writer)
        # log and test
        if (i + 1) % log_freq == 0:
            cur_metrics = trainer.val_step(jr.key(seed), data_simulator, log_writer)
            ckpt_manager.save(metrics=cur_metrics, trainer=trainer, epoch=i)
    log_writer.close()


if __name__ == "__main__":
    main()
