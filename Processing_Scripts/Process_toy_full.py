# Run in coupled_ou_2 environment
# Plotting and visualization of SBI results for ALL available samples
import argparse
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run SBI inference on all samples from a specified data file."
    )
    parser.add_argument(
        "model_name",
        nargs="?",
        default="exponential_ic_700",
        help="Model name suffix used to locate data and model files.",
    )
    return parser.parse_args()


ARGS = parse_args()
MODEL_NAME = ARGS.model_name

# Load the data from the specified JSON file
data_file = PROJECT_ROOT / "Data" / f"cncr2_band2_{MODEL_NAME}.json"
if not data_file.exists():
    raise FileNotFoundError(f"Data file not found: {data_file}")

print(f"Loading data from: {data_file}")
with open(data_file, "r") as file:
    data = json.load(file)

input_data = np.array(data["theta"])
output_data = np.array(data["x"])

MAX_DATA_POINTS = 100_000

# Prepare data
input_data_logged = np.hstack((np.log(input_data[:, :7]), input_data[:, 7:]))

if len(input_data_logged) > MAX_DATA_POINTS:
    input_data_logged = input_data_logged[:MAX_DATA_POINTS]
    output_data = output_data[:MAX_DATA_POINTS]

# Use at most 100,000 samples (no random sampling)
print(f"Processing {len(input_data_logged)} samples...")

# Convert array of lists to 2D tensor
output_data_tensor = torch.tensor(np.array(output_data), dtype=torch.float32)
output_data_tensor = output_data_tensor[:, :-1]  # Remove last column

mymodel = ModelHandler(
    str(PROJECT_ROOT / "Models" / f"net_full_cncr2_band2_{MODEL_NAME}.pth"),
    str(PROJECT_ROOT / "Models" / f"posterior_cncr2_band2_{MODEL_NAME}.pt"),
)

test = mymodel.forward(output_data_tensor, num_samples=10000)

# Save outputs in the Data folder.
np.save(PROJECT_ROOT / "Data" / f"toy_sbi_results_full_{MODEL_NAME}.npy", test)
print(f"Test results saved to Data/toy_sbi_results_full_{MODEL_NAME}.npy")
print(f"Total samples processed: {len(test)}")
