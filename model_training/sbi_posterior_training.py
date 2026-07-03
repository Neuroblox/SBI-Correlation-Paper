# Run in coupled_ou_2 environment
# Plotting and visualization of SBI results

import json
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import sys
import os
from sbi.inference import NPE
from sbi.analysis import pairplot

# Get model name from environment variable or use default
model_name = os.getenv("MODEL_NAME", "exponential_ic_811")
data_file = f'Data/cncr2_band2_{model_name}.json'

print(f"Loading data from: {data_file}", flush=True)

# Load the data from cncr2.json
with open(data_file, 'r') as file:
    data = json.load(file)

input_data = np.array(data['theta'])
output_data = np.array(data['x'])

# Prepare data
input_data_logged = np.hstack((np.log(input_data[:, :7]), input_data[:, 7:]))
theta = torch.tensor(input_data_logged[0:500000], dtype=torch.float32)
x = output_data[0:500000]
x = [i[0:7] for i in x]  # Select only the first 7 parameters
x = torch.tensor(x, dtype=torch.float32)
theta = torch.tensor(theta, dtype=torch.float32)

# Train the posterior using NPE
inference = NPE()
inference = inference.append_simulations(theta, x)
print("Added to inference.", flush=True)
density_estimator = inference.train()
posterior = inference.build_posterior(density_estimator)

# Save the posterior
posterior_path = f"Models/posterior_cncr2_band2_{model_name}.pt"
torch.save(posterior, posterior_path)
print(f"Posterior saved to {posterior_path}", flush=True)

# Load the posterior
posterior = torch.load(posterior_path, weights_only=False)

'''
# Find the index of the value closest to -1 in true_correlation
true_correlation = [i[7] for i in output_data[0:500000]]
true_correlation_array = np.array(true_correlation)
closest_index = np.argmin(np.abs(true_correlation_array + 1))
print("Index of the value closest to -1:", closest_index, flush=True)
print("Value at that index:", true_correlation_array[closest_index], flush=True)

# Sample from the posterior
index = closest_index
posterior_samples = posterior.sample((100000,), x=x[index])
means = torch.mean(posterior_samples, dim=0)
print("Means of posterior_samples:", means, flush=True)
print("True Latent Variable:", theta[index], flush=True)
print("True Correlation:", true_correlation[index], flush=True)

# Plot pairplot
_ = pairplot(
    posterior_samples,
    points=theta[index].unsqueeze(0),
    figsize=(10, 10)
)

# Load the trained network
model_path = "/home/simon/Code/Sbi_analysis/Models/net_full_cncr2.pth"
model = torch.jit.load(model_path)
model.eval()
print("Model loaded successfully.", flush=True)
'''

'''
# Compute correlation samples
corr_sample = model(posterior_samples)
corr_sample = np.array(corr_sample.detach().numpy())

# Plot the 1D distribution of corr_sample
plt.figure(figsize=(8, 6))
plt.hist(corr_sample, bins=50, density=True, alpha=0.7, color='blue', edgecolor='black')

# Add a marker for true_correlation[closest_index]
true_value = true_correlation[index]
plt.axvline(true_value, color='red', linestyle='--', linewidth=2, label=f"True Correlation: {true_value}")

# Add labels and legend
plt.xlabel("Sample Value")
plt.ylabel("Density")
plt.title("1D Distribution of corr_sample with True Correlation Marker")
plt.legend()
plt.grid(True)
plt.show()
'''