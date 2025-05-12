import cloudpickle
import equinox as eqx
from pathlib import Path


def load_model(model, filename):
    model = eqx.tree_deserialise_leaves(filename, model)
    return model


def load_opt_state(filename):
    with open(filename, "rb") as f:
        state = cloudpickle.load(f)
    return state


class CheckpointManager:
    def __init__(self, 
                 log_path, 
                 exp_name, 
                 best_metric_name,
                 best_metric_lower_better):
        self.log_path = Path(log_path)
        self.exp_name = exp_name
        self.best_metric_name = best_metric_name
        self.best_metric = None
        self.best_metric_lower_better = best_metric_lower_better


    def save(self, metrics, trainer, epoch):
        metric = metrics[self.best_metric_name]
        if self.best_metric is None:
            self.best_metric = metric
            self._save(trainer, epoch)
            return None
        
        if self.best_metric_lower_better:
            if metric < self.best_metric:
                self.best_metric = metric
                self._save(trainer, epoch)
        else:
            if metric > self.best_metric:
                self.best_metric = metric
                self._save(trainer, epoch)
    
    def _save(self, trainer, epoch):
        raise NotImplementedError()
    
    @classmethod
    def save_model(cls, model, path):
        eqx.tree_serialise_leaves(path, model)

    @classmethod
    def save_opt_state(cls, opt, opt_state, epoch, path):
        state = {
             "opt": opt, 
             "opt_state": opt_state, 
             "epoch": epoch
        }
        with open(path, "wb") as f:
            cloudpickle.dump(state, f)


class AdaptiveCKPTManager(CheckpointManager):
    def _save(self, trainer, epoch):
        self.save_model(trainer.model, path=self.log_path / (self.exp_name + "_coeff_model.obj"))
        self.save_opt_state(
            trainer.optimizer, 
            trainer.opt_state, 
            epoch=epoch, 
            path=self.log_path / (self.exp_name + "_coeff_opt_state.obj")
        )

        self.save_model(trainer.suff_model, path=self.log_path / (self.exp_name + "_suff_model.obj"))
        self.save_opt_state(
            trainer.suff_optimizer, 
            trainer.suff_opt_state, 
            epoch=epoch, 
            path=self.log_path / (self.exp_name + "_suff_opt_state.obj")
        )


class MDNCKPTManager(CheckpointManager):
    def _save(self, trainer, epoch):
        self.save_model(trainer.model, path=self.log_path / (self.exp_name + "_mdn_model.obj"))
        self.save_opt_state(
            trainer.optimizer, 
            trainer.opt_state, 
            epoch=epoch, 
            path=self.log_path / (self.exp_name + "_mdn_opt_state.obj")
        )


class NFCKPTManager(CheckpointManager):
    def _save(self, trainer, epoch):
        self.save_model(trainer.model, path=self.log_path / (self.exp_name + "_nf_model.obj"))
        self.save_opt_state(
            trainer.optimizer, 
            trainer.opt_state, 
            epoch=epoch, 
            path=self.log_path / (self.exp_name + "_nf_opt_state.obj")
        )
