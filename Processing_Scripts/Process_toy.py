# Run in coupled_ou_2 environment
# Plotting and visualization of SBI results
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sbi.analysis import pairplot
from sbi.inference import NPE


# Resolve project root so paths/imports work regardless of current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils_cnc_ModelLoading import ModelHandler


# Load the data from cncr2.json
with open(PROJECT_ROOT / "Data" / "cncr2_band2_exponential_ic.json", "r") as file:
    data = json.load(file)

input_data = np.array(data["theta"])
output_data = np.array(data["x"])

# Prepare data
input_data_logged = np.hstack((np.log(input_data[:, :7]), input_data[:, 7:]))

# Pick a random 1000 samples
np.random.seed(42)  # For reproducibility
random_indices = np.random.choice(len(input_data_logged), size=1000, replace=False)
input_data_logged = input_data_logged[random_indices]
output_data = output_data[random_indices]

# Convert array of lists to 2D tensor
output_data_tensor = torch.tensor(np.array(output_data), dtype=torch.float32)
output_data_tensor = output_data_tensor[:, :-1]  # Remove last column

mymodel = ModelHandler(
    str(PROJECT_ROOT / "Models" / "net_full_cncr2_band2_exponential_ic.pth"),
    str(PROJECT_ROOT / "Models" / "posterior_cncr2_band2_exponential_ic.pt"),
)

test = mymodel.forward(output_data_tensor, num_samples=10000)

# Save outputs in the Data folder.
np.save(PROJECT_ROOT / "Data" / "toy_sbi_results.npy", test)
np.save(PROJECT_ROOT / "Data" / "random_indices.npy", random_indices)
print("Test results saved to Data/toy_sbi_results.npy")
print("Random indices saved to Data/random_indices.npy")
