import torch

def sample_arma_pytorch_with_constraints(T, n_samples=1000):
    # Set the device to CPU or GPU
    device = "cpu"
    
    # Sample priors using PyTorch Distributions
    mu_prior = torch.normal(0, 10, size=(n_samples,)).to(device)  # mu ~ normal(0, 10)
    phi_prior = torch.normal(0, 2, size=(n_samples,)).to(device)  # phi ~ normal(0, 2)
    theta_prior = torch.normal(0, 2, size=(n_samples,)).to(device)  # theta ~ normal(0, 2)
    
    # Cauchy prior for sigma, constrained to be positive
    sigma_prior = torch.distributions.Cauchy(torch.tensor(0.0).to(device), torch.tensor(2.5).to(device)).sample((n_samples,)).to(device)
    sigma_prior = torch.abs(sigma_prior)  # Enforcing the non-negative constraint on sigma
    
    # Initialize tensors for synthetic data (y), predictions (nu), and errors (err)
    y = torch.zeros(n_samples, T, device=device)  # Observed time series
    nu = torch.zeros(n_samples, T, device=device)  # Predictions for time t
    err = torch.zeros(n_samples, T, device=device)  # Errors for time t

    # Generate synthetic data
    for i in range(n_samples):
        # Initialize the first time point (assuming err[0] == 0)
        nu[i, 0] = mu_prior[i] + phi_prior[i] * mu_prior[i]  # nu[1] = mu + phi * mu
        err[i, 0] = 0  # Assume the first error is 0
        
        # Generate synthetic y[0] (the first observed value)
        y[i, 0] = nu[i, 0] + torch.normal(0, sigma_prior[i], size=(1,)).to(device)  # y[1] = nu[1] + noise

        # Generate synthetic data for t = 2 to T
        for t in range(1, T):
            nu[i, t] = mu_prior[i] + phi_prior[i] * y[i, t-1] + theta_prior[i] * err[i, t-1]
            err[i, t] = y[i, t] - nu[i, t]  # Update the error
            y[i, t] = nu[i, t] + torch.normal(0, sigma_prior[i], size=(1,)).to(device)  # Add noise to get y[t]

    return {
        'mu': mu_prior,
        'phi': phi_prior,
        'theta': theta_prior,
        'sigma': sigma_prior,
        'y': y,
        'nu': nu,
        'err': err
    }

# Example Usage
# T = 100  # Number of time points (e.g., 100 observations)
# n_samples = 32  # Number of synthetic datasets to generate
# samples = sample_arma_pytorch_with_constraints(T, n_samples)

# # Extract the sampled quantities
# mu_samples = samples['mu']
# phi_samples = samples['phi']
# theta_samples = samples['theta']
# sigma_samples = samples['sigma']
# y_samples = samples['y']  # Synthetic time series data
# nu_samples = samples['nu']
# err_samples = samples['err']

# # Print some results from the first set of samples
# print("First set of samples:")
# print("mu:", mu_samples[0])
# print("phi:", phi_samples[0])
# print("theta:", theta_samples[0])
# print("sigma:", sigma_samples[0])
# print("First synthetic time series:", y_samples[0])


