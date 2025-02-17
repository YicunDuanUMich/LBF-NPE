from posteriordb import PosteriorDatabase
pdb_path = "../../posteriordb/posterior_database"
my_pdb = PosteriorDatabase(pdb_path)

posterior = my_pdb.posterior("arma-arma11")
with open(os.path.join(cmdstanpy.cmdstan_path(), 'declan_test', 'arma11.stan'), "w") as f:
    f.write(posterior.model.code('stan'))
posterior.model.code('stan')

import os
import cmdstanpy
import numpy as np
from cmdstanpy import set_cmdstan_path
from cmdstanpy import CmdStanModel
print(cmdstanpy.cmdstan_path())

# cmdstanpy.install_cmdstan()

stan_file = os.path.join(cmdstanpy.cmdstan_path(), 'examples', 'bernoulli', 'bernoulli.stan')
model = CmdStanModel(stan_file=stan_file)



# set_cmdstan_path('/home/declan/current/spline_vi/.cmdstan/cmdstan-2.36.0')

# Define Stan model file
stan_model_file = os.path.join(cmdstanpy.cmdstan_path(), 'declan_test', 'arma11.stan')

# Compile the model
model = cmdstanpy.CmdStanModel(stan_file=stan_model_file)

# Prepare the data
N = 10   # Number of data points
M = 1000 # Number of synthetic datasets
x = np.random.normal(size=N)  # Simulated x-values

data = {
    'N': N,
    'M': M,
    'x': x
}

# Run the model to generate synthetic data from the priors
fit = model.sample(data=data, iter_sampling=0, iter_warmup=0, chains=0)

# Extract the results
y_pred = fit.stan_variable('y_pred')  # Synthetic data
beta_0_vals = fit.stan_variable('beta_0_vals')  # Values of beta_0
beta_1_vals = fit.stan_variable('beta_1_vals')  # Values of beta_1

# Now y_pred contains M synthetic datasets with N data points each
# beta_0_vals and beta_1_vals contain the corresponding beta_0 and beta_1 values

# For example, let's print the first synthetic dataset and its corresponding beta values
print("First synthetic dataset:", y_pred[0])
print("Beta_0 used:", beta_0_vals[0])
print("Beta_1 used:", beta_1_vals[0])
