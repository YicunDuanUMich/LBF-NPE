import torch
import math
import numpy as np

from models.arma11.arma11 import sample_arma_pytorch_with_constraints
import torch
import torch.nn as nn
import torch.nn.functional as F
from bases.bspline.bspline import BSplineBasis, BSplineVaritionalDist

class ResNet1D(nn.Module):
    def __init__(self, output_dim=10):
        super(ResNet1D, self).__init__()
        
        # CNN head to extract initial features
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1)  # Input: (batch, 1, 2) -> Output: (batch, 64, 2)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)  # Output: (batch, 128, 2)
        
        # Residual block with Conv1D and ReLU
        self.residual_conv = nn.Conv1d(128, 128, kernel_size=3, padding=1)
        
        # Flatten layer to prepare for fully connected layers
        self.flatten = nn.Flatten()  # Output: (batch, 128 * 2 = 256)
        
        # Fully connected layers to expand to 10,000 dimensions
        self.fc1 = nn.Linear(3200, 256)  # Expanding features
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, output_dim)  # Output layer

    def forward(self, x):
        # Initial convolutional layers
        x = x.unsqueeze(1)  # Reshape (batch, 2) -> (batch, 1, 2)
        
        x = F.relu(self.conv1(x))  # (batch, 1, 2) -> (batch, 64, 2)
        x = F.relu(self.conv2(x))  # (batch, 64, 2) -> (batch, 128, 2)

        # Flattening for fully connected layers
        x = self.flatten(x)  # (batch, 128, 2) -> (batch, 256)

        # Fully connected layers
        x = F.relu(self.fc1(x))  # (batch, 256) -> (batch, 1024)
        x = F.relu(self.fc2(x))  # (batch, 1024) -> (batch, 4096)
        x = self.fc3(x)          # (batch, 4096) -> (batch, 10000)
        return x
    

def favi_helper(encoder):
    T = 100
    n_samples = 32
    samples = sample_arma_pytorch_with_constraints(T, n_samples)
    mu_samples = samples['mu']
    y_samples = samples['y']

    etas = encoder(y_samples)
    loss = 0
    vdist = BSplineVaritionalDist(etas.reshape(-1).detach(), min_val=-20, max_val=20, n_knots=100, deg=3)
    return etas, vdist

model = ResNet1D(102)
optimizer = torch.optim.SGD(model.parameters(), lr=1e-4)
n_steps = 10000

grads = []

for i in range(n_steps):
    optimizer.zero_grad()
    etas, vdist = favi_helper(model)
    grad = vdist._gradient()
    if grad.isnan().any():
        continue
    else:
        etas = etas.reshape(-1)
        etas.retain_grad()
        etas.backward(grad)
        optimizer.step()
        grads.append(grad)
    

    if i % 1000 == 0:
        print(f"Step {i}")



# # Example input and target
# x = torch.randn(32, 10)  # 32 samples, 10 features
# target = torch.randn(32, 1)  # 32 target values

# # Forward pass: compute network output
# y = model(x)

# # Suppose you have an analytical gradient for the loss w.r.t. y
# # For example, for MSE loss, dL/dy = 2 * (y - target)
# grad_loss_y = 2 * (y - target)  # Example gradient (dL/dy)

# # Retain gradients of y with respect to model parameters
# y.retain_grad()

# # Manually backpropagate using the precomputed gradient (grad_loss_y)
# optimizer.zero_grad()  # Zero the gradients before the backward pass
# y.backward(grad_tensors=grad_loss_y)  # Use the precomputed gradient

# # Update parameters using optimizer
# optimizer.step()




