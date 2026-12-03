# Summary-statistic ablation (Reviewer 1 minor comment 6; Reviewer 2): how do accuracy, posterior
# width and calibration of the latent-correlation posterior depend on the summary statistics?
# Posteriors are trained by model_training/train_summary_ablation.py on the same simulations;
# the decoder (parameters -> latent correlation) does not depend on the statistics and is shared.
#
# Usage (from project root):  python Processing_Scripts/summary_ablation.py [T=730]
import json
import sys

import numpy as np
import torch

from validation_utils import DATA_DIR, MODEL_DIR, PROJECT_ROOT, RESULTS_DIR, bootstrap_ci

sys.path.insert(0, str(PROJECT_ROOT / "model_training"))
from train_summary_ablation import VARIANTS  # noqa: E402

T = int(sys.argv[1]) if len(sys.argv) > 1 else 730
LABELS = {
    "lag1": "ACF lag 1; $r_{12}$",
    "short": "ACF lags 1, 2, 3; $r_{12}$",
    "paper": "ACF lags 1, 5, 10; $r_{12}$ (manuscript)",
    "morelags": "ACF lags 1, 2, 3, 5, 10, 20; $r_{12}$",
    "lagcc": "ACF lags 1, 5, 10; cross-corr. lags 0, $\\pm$1, $\\pm$5, $\\pm$10",
    "all": "ACF 6 lags; cross-corr. 7 lags",
}

with open(DATA_DIR / f"cncr2_band2_ablation_test_{T}.json") as file:
    data = json.load(file)
x_all = np.array(data["x"])
truth, pearson = x_all[:, 19], x_all[:, 15]          # noiseless correlation, zero-lag cross-correlation
decoder = torch.jit.load(str(MODEL_DIR / f"net_full_cncr2_band2_scaling_{T}.pth")).eval()
strong, null = np.abs(truth) >= 0.2, np.abs(truth) < 0.05


def rmse(e):
    return float(np.sqrt(np.mean(e ** 2)))


rows = {"pearson": {"label": "Pearson correlation", "n_stats": 1, "rmse": rmse(pearson - truth),
                    "rmse_strong": rmse((pearson - truth)[strong])}}
for variant in LABELS:
    path = MODEL_DIR / f"posterior_cncr2_band2_ablation_{T}_{variant}.pt"
    if not path.exists():
        print(f"missing {path.name}, skipped")
        continue
    cache = DATA_DIR / f"corr_posterior_ablation_{T}_{variant}.npy"
    if cache.exists():
        samples = np.load(cache)
    else:
        posterior = torch.load(str(path), weights_only=False)
        x = torch.tensor(x_all[:, VARIANTS[variant]], dtype=torch.float32)
        samples = np.empty((len(x), 2000), dtype=np.float32)
        with torch.no_grad():
            for i in range(len(x)):
                theta = posterior.sample((2000,), x=x[i], show_progress_bars=False)
                samples[i] = torch.tanh(decoder(theta).squeeze(-1)).numpy()
        np.save(cache, samples)
    mean, sd = samples.mean(axis=1), samples.std(axis=1)
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=1)
    err = mean - truth
    rows[variant] = {
        "label": LABELS[variant], "n_stats": len(VARIANTS[variant]),
        "rmse": rmse(err), "rmse_ci95": bootstrap_ci(err, stat=rmse, n_boot=2000).tolist(),
        "rmse_strong": rmse(err[strong]),
        "sd_median": float(np.median(sd)), "coverage95": float(np.mean((truth >= lo) & (truth <= hi))),
        "inconclusive": float(np.mean((lo <= 0) & (hi >= 0))),
        "null_conclusive": float(np.mean(~((lo <= 0) & (hi >= 0))[null])),
    }
    print(f"{variant:<9} done", flush=True)

lines = [f"Summary-statistic ablation, T={T}, {len(truth)} held-out simulations (null pairs: {int(null.sum())})", "",
         f"{'statistics':<62} n   RMSE [95% CI]          RMSE |rho|>=0.2  median SD  cover95  inconcl.  nulls called"]
for key, r in rows.items():
    if key == "pearson":
        lines.append(f"{r['label']:<62} {r['n_stats']:<3} {r['rmse']:.4f}                 {r['rmse_strong']:.4f}")
    else:
        lines.append(f"{r['label']:<62} {r['n_stats']:<3} {r['rmse']:.4f} [{r['rmse_ci95'][0]:.4f},{r['rmse_ci95'][1]:.4f}]  "
                     f"{r['rmse_strong']:.4f}           {r['sd_median']:.4f}     {100 * r['coverage95']:.1f}%    "
                     f"{100 * r['inconclusive']:.1f}%     {100 * r['null_conclusive']:.1f}%")
text = "\n".join(lines)
print(text)
(RESULTS_DIR / f"summary_ablation_{T}.txt").write_text(text + "\n")
with open(RESULTS_DIR / f"summary_ablation_{T}.json", "w") as file:
    json.dump(rows, file, indent=2)
