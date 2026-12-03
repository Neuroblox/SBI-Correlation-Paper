# Empirical validation of the 1/sqrt(n) posterior-contraction rescaling
# (Reviewer 1 major comment 5, Reviewer 2 major comment 3).
#
# For a held-out set of ground-truth parameters, the SAME parameters are simulated at several
# scan lengths T, and a separate NPE posterior + decoder is trained for every T
# (model_training/generate_validation_sets.jl, model_training/train_scaling_models.sh).
# We then compare
#   1. the actual posterior SD at each T with the 1/sqrt(T) prediction,
#   2. the posterior obtained by rescaling the reference-length posterior,
#        theta_lambda = mu + (theta - mu) / sqrt(lambda),   lambda = T / T_ref,
#      with the posterior actually inferred from data of length T, including the
#      "inconclusive pair" count used in the scan-duration figures.
#
# Usage (from project root):
#   python Processing_Scripts/scaling_validation.py [T_ref] [T1 T2 ...]
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from validation_utils import (C_PEARSON, C_REF, C_SBI, DATA_DIR, RESULTS_DIR, bootstrap_ci,
                              correlation_posteriors, load_dataset)

T_REF = int(sys.argv[1]) if len(sys.argv) > 1 else 730
LENGTHS = [int(a) for a in sys.argv[2:]] or [91, 182, 365, 730, 1460, 2920, 5840]
lam = np.array(LENGTHS) / T_REF


def inconclusive(samples):
    """A pair is inconclusive when its central 95% credible interval contains zero."""
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=1)
    return (lo <= 0) & (hi >= 0)


post, truth, pearson = {}, {}, {}
for T in LENGTHS:
    theta_true, summary_stats, pearson[T], truth[T] = load_dataset(f"scaling_test_{T}")
    post[T] = correlation_posteriors(f"scaling_{T}", summary_stats,
                                     cache=DATA_DIR / f"corr_posterior_scaling_{T}__scaling_test_{T}.npy")

sd = np.column_stack([post[T].std(axis=1) for T in LENGTHS])           # (n_pairs, n_lengths)
mean = np.column_stack([post[T].mean(axis=1) for T in LENGTHS])
# Fisher-z scale is where the Gaussian/BvM approximation is most plausible
sd_z = np.column_stack([np.arctanh(np.clip(post[T], -0.9999, 0.9999)).std(axis=1) for T in LENGTHS])
ref = LENGTHS.index(T_REF)
n_pairs = sd.shape[0]

lines = [f"1/sqrt(n) scaling validation: {n_pairs} held-out parameter sets, reference T={T_REF}", ""]
report = {"T_ref": T_REF, "lengths": LENGTHS, "lambda": lam.tolist(), "n_pairs": n_pairs, "per_length": {}}

# Rescaled reference posterior for every lambda (exactly the manuscript's procedure)
mu_ref = post[T_REF].mean(axis=1, keepdims=True)
lines.append(" T      lambda | post SD actual  predicted  ratio [95% CI]      | SD(z) ratio | inconclusive actual  predicted "
             "| RMSE post.mean  Pearson | 95% coverage")
for j, T in enumerate(LENGTHS):
    rescaled = np.clip(mu_ref + (post[T_REF] - mu_ref) / np.sqrt(lam[j]), -1, 1)
    ratio = sd[:, j] / (sd[:, ref] / np.sqrt(lam[j]))
    ratio_ci = bootstrap_ci(ratio, stat=np.median, n_boot=2000)
    ratio_z = np.median(sd_z[:, j] / (sd_z[:, ref] / np.sqrt(lam[j])))
    inc_act, inc_pred = inconclusive(post[T]), inconclusive(rescaled)
    inc_act_ci = bootstrap_ci(inc_act.astype(float), n_boot=2000)
    lo, hi = np.percentile(post[T], [2.5, 97.5], axis=1)
    cov = np.mean((truth[T] >= lo) & (truth[T] <= hi))
    row = {
        "sd_actual_median": float(np.median(sd[:, j])), "sd_predicted_median": float(np.median(sd[:, ref] / np.sqrt(lam[j]))),
        "sd_ratio_median": float(np.median(ratio)), "sd_ratio_ci95": ratio_ci.tolist(), "sd_z_ratio_median": float(ratio_z),
        "inconclusive_actual": float(inc_act.mean()), "inconclusive_actual_ci95": inc_act_ci.tolist(),
        "inconclusive_predicted": float(inc_pred.mean()),
        "inconclusive_agreement": float(np.mean(inc_act == inc_pred)),
        "rmse_post_mean": float(np.sqrt(np.mean((mean[:, j] - truth[T]) ** 2))),
        "rmse_pearson": float(np.sqrt(np.mean((pearson[T] - truth[T]) ** 2))),
        "coverage95": float(cov),
    }
    report["per_length"][str(T)] = row
    lines.append(f"{T:>5} {lam[j]:>8.3f} | {row['sd_actual_median']:.4f}        {row['sd_predicted_median']:.4f}    "
                 f"{row['sd_ratio_median']:.3f} [{ratio_ci[0]:.3f},{ratio_ci[1]:.3f}] | {ratio_z:.3f}       | "
                 f"{100 * row['inconclusive_actual']:.1f}%  [{100 * inc_act_ci[0]:.1f},{100 * inc_act_ci[1]:.1f}]  "
                 f"{100 * row['inconclusive_predicted']:.1f}%  | {row['rmse_post_mean']:.4f}  {row['rmse_pearson']:.4f} | {100 * cov:.1f}%")

# Scaling exponents: log SD = a + b log T  (b = -0.5 under the 1/sqrt(n) assumption)
logT = np.log(LENGTHS)


def exponent(values, sel):
    return stats.linregress(logT[sel], np.log(np.median(values[:, sel], axis=0))).slope


lines += ["", "Scaling exponent b in SD ∝ T^b (−0.5 expected); median posterior SD, 95% bootstrap CI over parameter sets"]
report["exponent"] = {}
ranges = {"all lengths": np.arange(len(LENGTHS)), f"T >= {T_REF}": np.where(np.array(LENGTHS) >= T_REF)[0],
          f"T <= {T_REF}": np.where(np.array(LENGTHS) <= T_REF)[0]}
rng = np.random.default_rng(0)
for label, sel in ranges.items():
    if len(sel) < 2:
        continue
    for name, values in (("correlation", sd), ("Fisher z", sd_z)):
        b = exponent(values, sel)
        boots = [exponent(values[rng.integers(0, n_pairs, n_pairs)], sel) for _ in range(2000)]
        ci = np.percentile(boots, [2.5, 97.5])
        report["exponent"][f"{label} / {name}"] = {"b": float(b), "ci95": ci.tolist()}
        lines.append(f"   {label:<12} {name:<12} b = {b:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")

# Exponent of the actual estimation error (independent of posterior calibration)
rmse = np.array([report["per_length"][str(T)]["rmse_post_mean"] for T in LENGTHS])
b_rmse = stats.linregress(logT, np.log(rmse)).slope
report["exponent"]["rmse_post_mean"] = float(b_rmse)
lines.append(f"   RMSE of posterior mean vs truth: b = {b_rmse:+.3f}")

# Does the exponent depend on correlation strength?
lines += ["", "Exponent by true correlation strength (correlation scale, all lengths)"]
abs_truth = np.abs(truth[T_REF])
for label, m in (("|rho|<0.2", abs_truth < 0.2), ("0.2<=|rho|<0.6", (abs_truth >= 0.2) & (abs_truth < 0.6)), ("|rho|>=0.6", abs_truth >= 0.6)):
    b = exponent(sd[m], np.arange(len(LENGTHS)))
    report["exponent"][f"by strength {label}"] = float(b)
    lines.append(f"   {label:<15} n={int(m.sum()):>4}  b = {b:+.3f}")

# Does the exponent depend on the noise level? Expected attenuation factor from the true
# parameters (same index as in toy_validation_stats.py; low = noisy, 1 = noise-free).
sig1 = theta_true[:, 7] ** 2 * theta_true[:, 2] ** 2 / (2 * (theta_true[:, 0] + theta_true[:, 4]))
sig2 = theta_true[:, 3] ** 2 / (2 * (theta_true[:, 1] + theta_true[:, 4]))
noise_index = np.sqrt(sig1 / (sig1 + theta_true[:, 5]) * sig2 / (sig2 + theta_true[:, 6]))
edges = np.quantile(noise_index, [0, 1 / 3, 2 / 3, 1])
lines += ["", "Exponent by noise level (terciles of the expected attenuation factor; low = noisy)"]
for k, label in enumerate(("noisy", "intermediate", "clean")):
    m = (noise_index >= edges[k]) & (noise_index <= edges[k + 1])
    b = exponent(sd[m], np.arange(len(LENGTHS)))
    report["exponent"][f"by noise {label}"] = float(b)
    lines.append(f"   {label:<13} attenuation factor {edges[k]:.2f}-{edges[k + 1]:.2f}  n={int(m.sum()):>4}  b = {b:+.3f}")

# Local exponents between consecutive lengths
lines += ["", "Local exponent between consecutive scan lengths (median posterior SD)"]
med = np.median(sd, axis=0)
report["local_exponent"] = {}
for j in range(len(LENGTHS) - 1):
    b = np.log(med[j + 1] / med[j]) / np.log(LENGTHS[j + 1] / LENGTHS[j])
    report["local_exponent"][f"{LENGTHS[j]}-{LENGTHS[j + 1]}"] = float(b)
    lines.append(f"   {LENGTHS[j]:>5} -> {LENGTHS[j + 1]:<5} b = {b:+.3f}")

# Inconclusive fraction predicted when the rescaling uses the fitted exponent instead of -0.5
b_fit = report["exponent"]["all lengths / correlation"]["b"]
lines += ["", f"Inconclusive pairs predicted by rescaling with the fitted exponent (lambda^{b_fit:.3f}) vs 1/sqrt(lambda)"]
for j, T in enumerate(LENGTHS):
    rescaled = np.clip(mu_ref + (post[T_REF] - mu_ref) * lam[j] ** b_fit, -1, 1)
    val = float(inconclusive(rescaled).mean())
    report["per_length"][str(T)]["inconclusive_predicted_fitted_exponent"] = val
    row = report["per_length"][str(T)]
    lines.append(f"   T={T:>5}: actual {100 * row['inconclusive_actual']:.1f}%   1/sqrt {100 * row['inconclusive_predicted']:.1f}%   fitted {100 * val:.1f}%")

RESULTS_DIR.mkdir(exist_ok=True)
text = "\n".join(lines)
print(text)
(RESULTS_DIR / "scaling_validation.txt").write_text(text + "\n")
with open(RESULTS_DIR / "scaling_validation.json", "w") as file:
    json.dump(report, file, indent=2)

# Figure ---------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))

ax = axes[0]
q25, q50, q75 = np.percentile(sd, [25, 50, 75], axis=0)
ax.fill_between(lam, q25, q75, color=C_SBI, alpha=0.2, lw=0, label="Interquartile range")
ax.plot(lam, q50, "o-", color=C_SBI, lw=2, ms=7, label="Actual posterior SD (median)")
ax.plot(lam, q50[ref] / np.sqrt(lam), "--", color=C_REF, lw=1.5, label=r"$1/\sqrt{\lambda}$ rescaling of $\lambda=1$")
ax.set(xscale="log", yscale="log", xlabel=r"Relative scan length $\lambda$", ylabel="Posterior SD of latent correlation",
       title="Posterior width")
ax.legend(frameon=False)

ax = axes[1]
r = sd / (sd[:, [ref]] / np.sqrt(lam))
q25, q50, q75 = np.percentile(r, [25, 50, 75], axis=0)
ax.axhline(1, color=C_REF, lw=1.5, ls="--")
ax.fill_between(lam, q25, q75, color=C_SBI, alpha=0.2, lw=0)
ax.plot(lam, q50, "o-", color=C_SBI, lw=2, ms=7)
ax.set(xscale="log", xlabel=r"Relative scan length $\lambda$", ylabel="Actual SD / rescaled SD",
       title="Accuracy of the rescaling per pair")

ax = axes[2]
act = np.array([report["per_length"][str(T)]["inconclusive_actual"] for T in LENGTHS]) * 100
act_ci = np.array([report["per_length"][str(T)]["inconclusive_actual_ci95"] for T in LENGTHS]) * 100
pred = np.array([report["per_length"][str(T)]["inconclusive_predicted"] for T in LENGTHS]) * 100
ax.errorbar(lam, act, yerr=[act - act_ci[:, 0], act_ci[:, 1] - act], fmt="o-", color=C_SBI, lw=2, ms=7, capsize=3,
            label="Actual (posterior trained at that length)")
ax.plot(lam, pred, "s--", color=C_PEARSON, lw=2, ms=6, label=r"Predicted by rescaling $\lambda=1$ posterior")
ax.set(xscale="log", xlabel=r"Relative scan length $\lambda$", ylabel="Inconclusive pairs (%)",
       title="Inconclusive pairs")
ax.legend(frameon=False)

for ax, letter in zip(axes, "ABC"):
    ax.text(-0.14, 1.06, letter, transform=ax.transAxes, fontsize=16, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2, which="both")
    ax.set_xticks(lam)
    # scan lengths are (rounded) powers of two times the reference length
    ax.set_xticklabels([f"{2.0 ** round(np.log2(l)):g}" for l in lam])
    ax.minorticks_off()
axes[0].set_yticks([0.1, 0.2, 0.3, 0.4, 0.5])
axes[0].set_yticklabels(["0.1", "0.2", "0.3", "0.4", "0.5"])
fig.tight_layout()
fig.savefig(RESULTS_DIR / "scaling_validation.png", dpi=300)
fig.savefig(RESULTS_DIR / "scaling_validation.pdf")
print("Saved Results/scaling_validation.[txt|json|png|pdf]")
