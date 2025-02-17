import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions.multinomial import Multinomial
from scipy.interpolate import BSpline
import numpy as np
from torch.distributions import MultivariateNormal, Normal, RelaxedOneHotCategorical
import tqdm
import matplotlib.pyplot as plt
import functools
from torch.distributions import LogisticNormal
import einops
import jax.numpy as jnp
import jax

class BSplineBasis(object):
    def __init__(self, min_val, max_val, n_knots, deg):
        self.min_val = min_val
        self.max_val = max_val
        self.n_knots = n_knots
        self.deg = deg

        base_interval_knots = np.linspace(min_val, max_val, n_knots)
        self.t = np.concatenate([np.repeat(min_val, deg), 
                                 base_interval_knots, 
                                 np.repeat(max_val, deg)])
        
        self.coeff_dim = len(self.t) - deg - 1
        self.basis_vecs = [BSpline(self.t, c, deg, extrapolate=False) for c in np.eye(self.coeff_dim)]


    def get_at_coeff(self, c):
        assert len(c) == self.coeff_dim, "c must have the same length as the number of coefficients"
        return BSpline(self.t, c, self.deg, extrapolate=False)
    
    def get_vector_of_basis_evals(self, theta):
        return np.stack([b(theta) for b in self.basis_vecs], axis=-1)
    

class BSplineVaritionalDist(torch.distributions.Distribution):
    def __init__(self, coeff_vector, min_val=0., max_val=1., n_knots=10, deg=3):
        self.min_val = min_val
        self.max_val = max_val
        self.n_knots = n_knots
        self.deg = deg
        self.basis = BSplineBasis(min_val, max_val, n_knots, deg)
        self.bspline_evaluator = self.basis.get_at_coeff(coeff_vector)
        self.eval_pts_integral = np.linspace(min_val, max_val, 1000)
        self.coeff_vector = coeff_vector

    def sample(self, *args, **kwargs):
        raise NotImplementedError

    def _untransformed_linear_combination(self, theta):
        return self.bspline_evaluator(theta)
    
    def _softmax_weighting_fn(self):
        gridded_vals = torch.tensor(self.bspline_evaluator(self.eval_pts_integral))
        weights = F.softmax(gridded_vals, dim=-1)
        return weights
    
    def _gradient_log_integral(self):
        weights = self._softmax_weighting_fn()
        basis_vals = self.basis.get_vector_of_basis_evals(self.eval_pts_integral)
        return torch.sum(weights[:, None] * basis_vals, dim=0)
    
    def log_prob(self, *args, **kwargs):
        raise NotImplementedError
    
    def density_grid(self):
        lc = self._untransformed_linear_combination(self.eval_pts_integral)
        exped = torch.exp(torch.tensor(lc))
        return exped / torch.sum(exped)
    
    def _gradient(self, *args, **kwargs):
        return self.coeff_vector - self._gradient_log_integral()
    
# def one_gradient_computation(one_coeff_vector, min_val, max_val, n_knots, deg):
#     base_interval_knots = np.linspace(min_val, max_val, n_knots)
#     t = np.concatenate([np.repeat(min_val, deg), 
#                                  base_interval_knots, 
#                                  np.repeat(max_val, deg)])
        
#     coeff_dim = len(t) - deg - 1
#     spline_evaluator = BSpline(t, one_coeff_vector, deg, extrapolate=False)
#     eval_pts_integral = np.linspace(min_val, max_val, 1000)
#     gridded_vals = torch.tensor(spline_evaluator(eval_pts_integral))
#     weights = F.softmax(gridded_vals, dim=-1)
#     return weights

# def vmap_gradient_computation(batch_coeff_vectors, min_val, max_val, n_knots, deg):
    
#     partial_fn = functools.partial(one_gradient_computation, min_val=min_val, max_val=max_val, n_knots=n_knots, deg=deg)
#     vmap_weight_fn = torch.vmap(partial_fn)
#     batch_of_weights = vmap_weight_fn(batch_coeff_vectors)

#     batch_size = batch_coeff_vectors.shape[0]
#     eval_pts_integral = np.linspace(min_val, max_val, 1000)
#     r_eval_pts = einops.repeat(eval_pts_integral, 'n -> (b n)', b=batch_size)

#     return

def one_gradient_computation(one_coeff_vector, min_val, max_val, n_knots, deg):
    base_interval_knots = jnp.linspace(min_val, max_val, n_knots)
    t = jnp.concatenate([jnp.repeat(min_val, deg), 
                                 base_interval_knots, 
                                 jnp.repeat(max_val, deg)])
        
    coeff_dim = len(t) - deg - 1
    spline_evaluator = BSpline(t, one_coeff_vector, deg, extrapolate=False)
    eval_pts_integral = jnp.linspace(min_val, max_val, 1000)
    gridded_vals = spline_evaluator(eval_pts_integral)
    weights = jax.nn.softmax(gridded_vals, axis=-1)
    return weights

def vmap_gradient_computation(batch_coeff_vectors, min_val, max_val, n_knots, deg):
    
    partial_fn = functools.partial(one_gradient_computation, min_val=min_val, max_val=max_val, n_knots=n_knots, deg=deg)
    vmap_weight_fn = jax.vmap(partial_fn)
    batch_of_weights = vmap_weight_fn(batch_coeff_vectors)

    batch_size = batch_coeff_vectors.shape[0]
    eval_pts_integral = np.linspace(min_val, max_val, 1000)
    r_eval_pts = einops.repeat(eval_pts_integral, 'n -> (b n)', b=batch_size)

    return




# class BSplineVariationalFamily(nn.module):
#     def __init__(self, n_basis, n_knots, deg, n_samples, device):
#         super(BSplineVariationalFamily, self).__init__()
#         self.n_basis = n_basis
#         self.n_knots = n_knots
#         self.deg = deg
#         self.n_samples = n_samples
#         self.device = device

#         self.basis = [BSplineBasis(0, 1, n_knots, deg) for _ in range(n_basis)]
#         self.basis_integral = [b.get_at_coeff(np.zeros(b.coeff_dim)).integrate(0, 1) for b in self.basis]
#         self.basis_mcmc = [self.bspline_mcmc(b, n_samples) for b in self.basis]

#         self.basis_integral = torch.tensor(self.basis_integral, dtype=torch.float32, device=device)
#         self.basis_mcmc = torch.tensor(self.basis_mcmc, dtype=torch.float32, device=device)

#     def 


# self.init_bspline_mcmc()
# self.init_bspline_penalty()

# # initial network layers and components
# self.z_dim = z_dim

# self.encoder_layers = nn.ModuleList([nn.Linear(input_dim, hidden_dim[0])])
# self.decoder_layers = nn.ModuleList([nn.Linear(hidden_dim[0], input_dim)])
# self.decoder_layers_var = nn.ModuleList([nn.Linear(hidden_dim[0], input_dim)])
        
# if len(hidden_dim)>1:
#     for i in range(len(hidden_dim)-1):
#         self.encoder_layers.append(nn.Linear(hidden_dim[i], hidden_dim[i+1]))
#         self.decoder_layers.insert(0, nn.Linear(hidden_dim[i+1], hidden_dim[i]))
#         self.decoder_layers_var.insert(0, nn.Linear(hidden_dim[i+1], 
#                                                     hidden_dim[i]))
        
# self.encoder_layers.append(nn.Linear(hidden_dim[-1], (self.n_spl_basis + 2) * z_dim))
# self.decoder_layers.insert(0, nn.Linear(z_dim, hidden_dim[-1]))
# self.decoder_layers_var.insert(0, nn.Linear(z_dim, hidden_dim[-1]))

# self.to(device)
    
# def init_bspline_mcmc(self):
#     self.basis_func = []
#     self.basis_integral = []
#     self.basis_mcmc = []
#     for i in range(self.n_spl_basis):
#         tmp_spl = self.bspline_basis(i=i)
        
#         self.basis_func.append(tmp_spl)
#         self.basis_integral.append(tmp_spl.integrate(0, 1))
#         self.basis_mcmc.append(self.bspline_mcmc(tmp_spl, self.n_mcmc))
    
#     self.basis_integral = np.array(self.basis_integral, dtype="float32")
#     self.basis_mcmc = np.array(self.basis_mcmc, dtype="float32")


# def init_bspline_penalty(self, n_approx = 100):
#     xx = np.linspace(0, 1., n_approx+1)
#     UU2 = np.zeros((n_approx+1, 
#                             len(self.t) - self.k - 1))
#     for idx, spl in enumerate(self.basis_func):
#         UU2[:,idx] = spl.derivative(2)(xx)

#     self.spline_penalty_matrix = torch.tensor(0.01 * UU2.T @ UU2,
#                                         device=self.device)

# def bspline_basis(self, i) -> BSpline:
#     c = [0]*(len(self.t) - self.k - 1)
#     c[i] = 1

#     return BSpline(self.t, c, self.k, extrapolate=False)