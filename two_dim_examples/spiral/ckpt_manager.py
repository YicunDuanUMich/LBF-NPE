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
    def __init__(self, log_path, exp_name, best_metric_lower_better):
        self.log_path = Path(log_path)
        self.exp_name = exp_name
        self.best_metric = None
        self.best_metric_lower_better = best_metric_lower_better


    def save(self, metric, tr_dict, epoch):
        if self.best_metric is None:
            self.best_metric = metric
            self._save(tr_dict, epoch)
            return None
        
        if self.best_metric_lower_better:
            if metric < self.best_metric:
                self.best_metric = metric
                self._save(tr_dict, epoch)
        else:
            if metric > self.best_metric:
                self.best_metric = metric
                self._save(tr_dict, epoch)
    
    def _save(self, tr_dict, epoch):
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
    def _save(self, tr_dict, epoch):
        self.save_model(tr_dict["model"], path=self.log_path / (self.exp_name + "_coeff_model.obj"))
        self.save_opt_state(
            tr_dict["optimizer"], 
            tr_dict["opt_state"], 
            epoch=epoch, 
            path=self.log_path / (self.exp_name + "_coeff_opt_state.obj")
        )

        self.save_model(tr_dict["suff_model"], path=self.log_path / (self.exp_name + "_suff_model.obj"))
        self.save_opt_state(
            tr_dict["suff_optimizer"], 
            tr_dict["suff_opt_state"], 
            epoch=epoch, 
            path=self.log_path / (self.exp_name + "_suff_opt_state.obj")
        )


class MDNCKPTManager(CheckpointManager):
    def _save(self, tr_dict, epoch):
        self.save_model(tr_dict["model"], path=self.log_path / (self.exp_name + "_mdn_model.obj"))
        self.save_opt_state(
            tr_dict["optimizer"], 
            tr_dict["opt_state"], 
            epoch=epoch, 
            path=self.log_path / (self.exp_name + "_mdn_opt_state.obj")
        )


class NFCKPTManager(CheckpointManager):
    def _save(self, tr_dict, epoch):
        self.save_model(tr_dict["model"], path=self.log_path / (self.exp_name + "_nf_model.obj"))
        self.save_opt_state(
            tr_dict["optimizer"], 
            tr_dict["opt_state"], 
            epoch=epoch, 
            path=self.log_path / (self.exp_name + "_nf_opt_state.obj")
        )
