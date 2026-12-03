# Summary-statistic ablation (Reviewer 1 minor 6, Reviewer 2): train an NPE posterior on a subset
# of the extended summary statistics produced by
#   julia model_training/generate_validation_sets.jl ablation <n_train> <T>
# Everything else (priors, simulator, log-transform, sbi defaults) is identical to
# sbi_posterior_training.py.
#
# Usage (from project root):  python model_training/train_summary_ablation.py <variant> [T=730]
import json
import sys
import time

import numpy as np
import torch
from sbi.inference import NPE

# Column layout of the extended statistics (see simulate_summary_extended)
ACF_LAGS = [1, 2, 3, 5, 10, 20]
CC_LAGS = [-10, -5, -1, 0, 1, 5, 10]


def columns(acf_lags, cc_lags):
    acf = [ACF_LAGS.index(l) for l in acf_lags]
    return acf + [6 + i for i in acf] + [12 + CC_LAGS.index(l) for l in cc_lags]


VARIANTS = {
    "paper": columns([1, 5, 10], [0]),                         # 7 statistics used in the manuscript
    "lag1": columns([1], [0]),                                 # 3
    "short": columns([1, 2, 3], [0]),                          # 7, short lags only
    "morelags": columns(ACF_LAGS, [0]),                        # 13
    "lagcc": columns([1, 5, 10], CC_LAGS),                     # 13, adds lagged cross-correlations
    "all": columns(ACF_LAGS, CC_LAGS),                         # 19
}

if __name__ == "__main__":
    variant = sys.argv[1]
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 730
    with open(f"Data/cncr2_band2_ablation_{T}.json") as file:
        data = json.load(file)
    theta = np.array(data["theta"])
    theta = torch.tensor(np.hstack((np.log(theta[:, :7]), theta[:, 7:])), dtype=torch.float32)
    x = torch.tensor(np.array(data["x"])[:, VARIANTS[variant]], dtype=torch.float32)
    print(f"variant={variant}: {x.shape[1]} statistics, {len(x)} simulations", flush=True)

    start = time.time()
    inference = NPE()
    density_estimator = inference.append_simulations(theta, x).train()
    posterior = inference.build_posterior(density_estimator)
    path = f"Models/posterior_cncr2_band2_ablation_{T}_{variant}.pt"
    torch.save(posterior, path)
    print(f"\nPosterior saved to {path} after {(time.time() - start) / 60:.1f} min", flush=True)
