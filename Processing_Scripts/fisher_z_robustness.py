# Fisher-z robustness check (Reviewer 3): does it matter that the decoder predicts the Fisher
# z-transform of the latent correlation (back-transformed with tanh) rather than the correlation
# itself? Both decoders are applied to the SAME posterior parameter samples.
#   decoder z:      Models/net_full_cncr2_band2_<model>.pth    (surrogate_network_training.py)
#   decoder direct: Models/net_direct_cncr2_band2_<model>.pth  (train_decoder_direct.py)
#
# Usage (from project root):  python Processing_Scripts/fisher_z_robustness.py [model=scaling_730] [test=scaling_test_730]
import json
import sys

import numpy as np
import torch

from validation_utils import DATA_DIR, MODEL_DIR, RESULTS_DIR, load_dataset, load_model

model_name = sys.argv[1] if len(sys.argv) > 1 else "scaling_730"
test_name = sys.argv[2] if len(sys.argv) > 2 else "scaling_test_730"
theta_true, summary_stats, pearson, truth = load_dataset(test_name)
decoder_z, posterior = load_model(model_name)
decoder_r = torch.jit.load(str(MODEL_DIR / f"net_direct_cncr2_band2_{model_name}.pth")).eval()

cache = DATA_DIR / f"fisher_z_robustness_{model_name}__{test_name}.npz"
if cache.exists():
    z_samples, r_samples = (np.load(cache)[k] for k in ("z", "r"))
else:
    torch.manual_seed(0)
    x = torch.tensor(summary_stats, dtype=torch.float32)
    z_samples = np.empty((len(x), 2000), dtype=np.float32)   # tanh(decoder_z)
    r_samples = np.empty_like(z_samples)                     # raw output of the direct decoder
    with torch.no_grad():
        for i in range(len(x)):
            theta = posterior.sample((2000,), x=x[i], show_progress_bars=False)
            z_samples[i] = torch.tanh(decoder_z(theta).squeeze(-1)).numpy()
            r_samples[i] = decoder_r(theta).squeeze(-1).numpy()
    np.savez_compressed(cache, z=z_samples, r=r_samples)

# decoder accuracy at the true parameters (no posterior involved)
logged = torch.tensor(np.hstack((np.log(theta_true[:, :7]), theta_true[:, 7:])), dtype=torch.float32)
with torch.no_grad():
    dec_z = torch.tanh(decoder_z(logged).squeeze(-1)).numpy()
    dec_r = decoder_r(logged).squeeze(-1).numpy()


def summarise(samples, point):
    mean, sd = samples.mean(axis=1), samples.std(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=1)
    return {
        "decoder_rmse_at_true_parameters": float(np.sqrt(np.mean((point - truth) ** 2))),
        "decoder_r2_at_true_parameters": float(1 - np.sum((point - truth) ** 2) / np.sum((truth - truth.mean()) ** 2)),
        "rmse_posterior_mean": float(np.sqrt(np.mean((mean - truth) ** 2))),
        "median_posterior_sd": float(np.median(sd)),
        "coverage95": float(np.mean((truth >= lo) & (truth <= hi))),
        "inconclusive": float(np.mean((lo <= 0) & (hi >= 0))),
        "fraction_samples_outside_unit_interval": float(np.mean(np.abs(samples) > 1)),
        "fraction_pairs_with_samples_outside": float(np.mean((np.abs(samples) > 1).any(axis=1))),
    }


report = {"n": int(len(truth)), "fisher_z_decoder": summarise(z_samples, dec_z),
          "direct_decoder": summarise(r_samples, dec_r),
          "direct_decoder_clipped": summarise(np.clip(r_samples, -1, 1), np.clip(dec_r, -1, 1))}
mz, mr = z_samples.mean(axis=1), r_samples.mean(axis=1)
inc = lambda s: (np.percentile(s, 2.5, axis=1) <= 0) & (np.percentile(s, 97.5, axis=1) >= 0)  # noqa: E731
report["agreement"] = {
    "posterior_mean_correlation": float(np.corrcoef(mz, mr)[0, 1]),
    "posterior_mean_mean_abs_difference": float(np.mean(np.abs(mz - mr))),
    "posterior_mean_max_abs_difference": float(np.max(np.abs(mz - mr))),
    "posterior_sd_ratio_median_direct_over_z": float(np.median(r_samples.std(axis=1) / z_samples.std(axis=1))),
    "inconclusive_same_decision": float(np.mean(inc(z_samples) == inc(r_samples))),
}
text = json.dumps(report, indent=2)
print(text)
(RESULTS_DIR / f"fisher_z_robustness_{model_name}.json").write_text(text + "\n")
