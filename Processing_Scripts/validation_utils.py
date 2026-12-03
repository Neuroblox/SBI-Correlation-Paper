# Shared helpers for the reviewer-requested validation analyses
# (toy-model statistics and 1/sqrt(n) scaling validation).
import json
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "Data"
MODEL_DIR = PROJECT_ROOT / "Models"
RESULTS_DIR = PROJECT_ROOT / "Results"

# Colorblind-safe pair used across the validation figures (Okabe-Ito)
C_PEARSON = "#E69F00"
C_SBI = "#0072B2"
C_REF = "#444444"


def load_dataset(name):
    """Load Data/cncr2_band2_<name>.json -> (theta, summary stats, Pearson r, noiseless r)."""
    with open(DATA_DIR / f"cncr2_band2_{name}.json", "r") as file:
        data = json.load(file)
    theta = np.array(data["theta"])
    x = np.array(data["x"])
    return theta, x[:, :7], x[:, 6], x[:, 7]


def load_model(name):
    decoder = torch.jit.load(str(MODEL_DIR / f"net_full_cncr2_band2_{name}.pth"))
    decoder.eval()
    posterior = torch.load(str(MODEL_DIR / f"posterior_cncr2_band2_{name}.pt"), weights_only=False)
    return decoder, posterior


def correlation_posteriors(model_name, summary_stats, num_samples=2000, cache=None):
    """Posterior samples of the noiseless correlation for every row of `summary_stats`.

    Samples the 8 OU parameters from the NPE posterior, maps them through the decoder
    (Fisher-z space) and back-transforms with tanh. Returns (n_obs, num_samples) float32.
    """
    if cache is not None and Path(cache).exists():
        return np.load(cache)
    decoder, posterior = load_model(model_name)
    out = np.empty((len(summary_stats), num_samples), dtype=np.float32)
    x = torch.tensor(np.asarray(summary_stats), dtype=torch.float32)
    with torch.no_grad():
        for i in range(len(x)):
            theta = posterior.sample((num_samples,), x=x[i], show_progress_bars=False)
            out[i] = torch.tanh(decoder(theta).squeeze(-1)).numpy()
            if i % 500 == 0:
                print(f"  [{model_name}] {i}/{len(x)}", flush=True)
    if cache is not None:
        np.save(cache, out)
    return out


def bootstrap_ci(values, stat=np.mean, n_boot=10000, seed=0):
    """Percentile 95% bootstrap CI of `stat` over the rows of `values` (rows resampled jointly)."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    boots = np.array([stat(values[i]) for i in idx])
    return np.percentile(boots, [2.5, 97.5])
