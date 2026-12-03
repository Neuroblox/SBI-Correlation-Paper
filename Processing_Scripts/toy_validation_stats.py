# Toy-model validation statistics (Reviewer 2 major comment 2, Reviewer 3 major comments 1-2).
#
# Compares the Pearson correlation of the noisy, band-passed signals with the SBI posterior
# mean of the noiseless correlation on simulations with known ground truth, and reports
#   1. error distributions (mean +/- SD), paired tests, effect sizes, bootstrap CIs
#   2. null preservation: do truly uncorrelated pairs stay at zero?
#   3. attenuation: does the correction track the noise level?
#   4. calibration of the credible intervals
#
# Usage (from project root):
#   python Processing_Scripts/toy_validation_stats.py <model_name> <test_dataset_name> [T]
# e.g. python Processing_Scripts/toy_validation_stats.py scaling_730 scaling_test_730 730
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from validation_utils import (C_PEARSON, C_REF, C_SBI, DATA_DIR, RESULTS_DIR, bootstrap_ci,
                              correlation_posteriors, load_dataset)

model_name = sys.argv[1]
test_name = sys.argv[2]
n_timepoints = int(sys.argv[3]) if len(sys.argv) > 3 else 730
max_obs = int(sys.argv[4]) if len(sys.argv) > 4 else None
tag = f"{model_name}__{test_name}"

theta, summary_stats, pearson, truth = load_dataset(test_name)
if max_obs is not None:  # fixed random subset (used when the test set is very large)
    keep = np.random.default_rng(42).choice(len(truth), size=max_obs, replace=False)
    theta, summary_stats, pearson, truth = theta[keep], summary_stats[keep], pearson[keep], truth[keep]

samples = correlation_posteriors(model_name, summary_stats, cache=DATA_DIR / f"corr_posterior_{tag}.npy")
post_mean = samples.mean(axis=1)
post_sd = samples.std(axis=1)
lo95, hi95 = np.percentile(samples, [2.5, 97.5], axis=1)

err_p = pearson - truth
err_s = post_mean - truth
report = {"model": model_name, "test_set": test_name, "n": int(len(truth))}
lines = [f"Toy-model validation: model={model_name}, test set={test_name}, n={len(truth)}", ""]


def describe(mask, label):
    """Error statistics and paired comparison for one stratum of true correlation."""
    ap, a_s = np.abs(err_p[mask]), np.abs(err_s[mask])
    diff = ap - a_s  # > 0 means SBI is closer to the truth
    ci = bootstrap_ci(diff)
    rmse_p, rmse_s = np.sqrt(np.mean(err_p[mask] ** 2)), np.sqrt(np.mean(err_s[mask] ** 2))
    rmse_ci = bootstrap_ci(np.column_stack([err_p[mask], err_s[mask]]),
                           stat=lambda v: 100 * (1 - np.sqrt(np.mean(v[:, 1] ** 2)) / np.sqrt(np.mean(v[:, 0] ** 2))))
    # signed error in magnitude: negative = attenuation toward zero
    mag_p = np.abs(pearson[mask]) - np.abs(truth[mask])
    mag_s = np.abs(post_mean[mask]) - np.abs(truth[mask])
    w = stats.wilcoxon(ap, a_s)
    t = stats.ttest_rel(ap, a_s)
    res = {
        "n": int(mask.sum()),
        "pearson_abs_err_mean": ap.mean(), "pearson_abs_err_sd": ap.std(ddof=1),
        "sbi_abs_err_mean": a_s.mean(), "sbi_abs_err_sd": a_s.std(ddof=1),
        "pearson_rmse": rmse_p, "sbi_rmse": rmse_s,
        "rmse_reduction_pct": 100 * (1 - rmse_s / rmse_p), "rmse_reduction_ci95": rmse_ci.tolist(),
        "mae_reduction_pct": 100 * (1 - a_s.mean() / ap.mean()),
        "paired_diff_mean": diff.mean(), "paired_diff_ci95": ci.tolist(),
        "cohens_dz": diff.mean() / diff.std(ddof=1),
        "wilcoxon_p": w.pvalue, "paired_t": t.statistic, "paired_t_p": t.pvalue,
        "pearson_magnitude_bias": mag_p.mean(), "sbi_magnitude_bias": mag_s.mean(),
    }
    lines.append(
        f"{label:<18} n={res['n']:>5} | |err| Pearson {ap.mean():.4f}±{ap.std(ddof=1):.4f}  "
        f"SBI {a_s.mean():.4f}±{a_s.std(ddof=1):.4f} | diff {diff.mean():+.4f} "
        f"[{ci[0]:+.4f},{ci[1]:+.4f}] dz={res['cohens_dz']:+.2f} Wilcoxon p={w.pvalue:.2e} | "
        f"RMSE {rmse_p:.4f}->{rmse_s:.4f} ({res['rmse_reduction_pct']:+.1f}% "
        f"[{rmse_ci[0]:+.1f},{rmse_ci[1]:+.1f}]) | magnitude bias {mag_p.mean():+.4f}->{mag_s.mean():+.4f}"
    )
    return res


lines.append("1. Estimation error (mean ± SD across simulations; diff = |err|Pearson − |err|SBI, 95% bootstrap CI)")
strata = {
    "all": np.ones_like(truth, dtype=bool),
    "|rho|<0.1": np.abs(truth) < 0.1,
    "0.1<=|rho|<0.2": (np.abs(truth) >= 0.1) & (np.abs(truth) < 0.2),
    "|rho|>=0.2": np.abs(truth) >= 0.2,
    "|rho|>=0.5": np.abs(truth) >= 0.5,
}
report["error"] = {k: describe(m, k) for k, m in strata.items()}

# Regression of estimate on truth: slope < 1 means attenuation
slope_p = stats.linregress(truth, pearson)
slope_s = stats.linregress(truth, post_mean)
report["slope"] = {"pearson": slope_p.slope, "pearson_se": slope_p.stderr, "sbi": slope_s.slope, "sbi_se": slope_s.stderr}
lines += ["", f"Slope of estimate vs truth (1 = no attenuation): Pearson {slope_p.slope:.3f}±{slope_p.stderr:.3f}, "
              f"SBI posterior mean {slope_s.slope:.3f}±{slope_s.stderr:.3f}"]

# 2. Null preservation ------------------------------------------------------------------
null = np.abs(truth) < 0.05
# naive Fisher-z test that treats the T time points as independent
p_naive = 2 * stats.norm.sf(np.abs(np.arctanh(pearson[null])) * np.sqrt(n_timepoints - 3))
excl0 = (lo95[null] > 0) | (hi95[null] < 0)
report["null"] = {
    "n": int(null.sum()),
    "pearson_mean": pearson[null].mean(), "pearson_sd": pearson[null].std(ddof=1),
    "sbi_mean": post_mean[null].mean(), "sbi_sd": post_mean[null].std(ddof=1),
    "pearson_mean_abs": np.abs(pearson[null]).mean(), "sbi_mean_abs": np.abs(post_mean[null]).mean(),
    "sbi_ci_excludes_zero_rate": excl0.mean(), "naive_fisher_p05_rate": (p_naive < 0.05).mean(),
    "levene_p": stats.levene(pearson[null], post_mean[null]).pvalue,
}
n_ = report["null"]
lines += ["", f"2. Null preservation (|rho_true| < 0.05, n={n_['n']})",
          f"   Pearson        mean {n_['pearson_mean']:+.4f}  SD {n_['pearson_sd']:.4f}  mean|r| {n_['pearson_mean_abs']:.4f}",
          f"   SBI post. mean mean {n_['sbi_mean']:+.4f}  SD {n_['sbi_sd']:.4f}  mean|r| {n_['sbi_mean_abs']:.4f}"
          f"   (Levene p={n_['levene_p']:.2e})",
          f"   'Significant' nulls: SBI 95% CI excludes 0 in {100 * n_['sbi_ci_excludes_zero_rate']:.1f}% ; "
          f"naive Fisher-z test (T={n_timepoints} assumed independent) p<0.05 in {100 * n_['naive_fisher_p05_rate']:.1f}%"]

# 3. Attenuation vs noise level -----------------------------------------------------------
# Noise level of each pair from its ground-truth parameters: classical attenuation factor
# sqrt(rel_1 * rel_2), rel_i = signal variance / (signal + noise variance). The signal variance
# uses the uncoupled OU stationary variance sigma^2 / (2 (theta + nu)) as an approximation
# (band-pass filtering is ignored), so it is a noise index rather than an exact prediction.
sig1 = theta[:, 7] ** 2 * theta[:, 2] ** 2 / (2 * (theta[:, 0] + theta[:, 4]))
sig2 = theta[:, 3] ** 2 / (2 * (theta[:, 1] + theta[:, 4]))
noise_index = np.sqrt(sig1 / (sig1 + theta[:, 5]) * sig2 / (sig2 + theta[:, 6]))
strong = np.abs(truth) >= 0.2
atten = np.clip(pearson[strong] / truth[strong], -0.5, 1.5)        # observed attenuation factor
recovered = np.clip(post_mean[strong] / truth[strong], -0.5, 2.0)  # after SBI
index = noise_index[strong]
edges = np.quantile(index, np.linspace(0, 1, 6))
lines += ["", "3. Correction vs noise level (|rho_true| >= 0.2, quintiles of the parameter-based noise index; low = noisy)"]
report["attenuation"] = []
for k in range(5):
    m = (index >= edges[k]) & (index <= edges[k + 1])
    row = {"noise_index_bin": [edges[k], edges[k + 1]], "noise_index_median": float(np.median(index[m])), "n": int(m.sum()),
           "pearson_ratio": float(np.median(atten[m])), "sbi_ratio": float(np.median(recovered[m]))}
    report["attenuation"].append(row)
    lines.append(f"   noise index {edges[k]:.2f}-{edges[k + 1]:.2f}: median r_Pearson/rho {row['pearson_ratio']:.3f} "
                 f"-> median posterior mean/rho {row['sbi_ratio']:.3f}  (n={row['n']})")
needed = np.abs(truth[strong]) - np.abs(pearson[strong])
applied = np.abs(post_mean[strong]) - np.abs(pearson[strong])
rho_corr = stats.spearmanr(needed, applied)
fit_corr = stats.linregress(needed, applied)
report["correction"] = {"spearman": rho_corr.statistic, "slope": fit_corr.slope, "slope_se": fit_corr.stderr}
lines.append(f"   applied correction vs required correction: Spearman {rho_corr.statistic:.3f}, "
             f"slope {fit_corr.slope:.3f}±{fit_corr.stderr:.3f}")

# 4. Calibration ----------------------------------------------------------------------------
lines += ["", "4. Credible-interval calibration (central intervals)"]
report["coverage"] = {}
for level in (50, 68, 90, 95):
    lo, hi = np.percentile(samples, [50 - level / 2, 50 + level / 2], axis=1)
    cov = np.mean((truth >= lo) & (truth <= hi))
    report["coverage"][str(level)] = cov
    lines.append(f"   nominal {level}% -> empirical {100 * cov:.1f}%")
sd_err = stats.spearmanr(post_sd, np.abs(err_s))
report["sd_vs_abs_error_spearman"] = sd_err.statistic
lines.append(f"   posterior SD vs |posterior mean − truth|: Spearman {sd_err.statistic:.3f} (p={sd_err.pvalue:.1e})")
lines.append(f"   mean posterior SD {post_sd.mean():.4f}; RMSE of posterior mean {np.sqrt(np.mean(err_s ** 2)):.4f}")

RESULTS_DIR.mkdir(exist_ok=True)
text = "\n".join(lines)
print(text)
(RESULTS_DIR / f"toy_validation_{tag}.txt").write_text(text + "\n")
with open(RESULTS_DIR / f"toy_validation_{tag}.json", "w") as file:
    json.dump(report, file, indent=2, default=float)

# Figure ---------------------------------------------------------------------------------------
fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2))
lim = [-1, 1]
grid = np.linspace(-1, 1, 400)

# A, B: example posteriors for a strongly and a weakly correlated pair (first matching simulations)
examples = (int(np.where((truth > 0.5) & (truth < 0.7) & (truth - pearson > 0.15))[0][0]),
            int(np.where(np.abs(truth) < 0.05)[0][0]))
for ax, k, title in zip(axes[0, :2], examples, ("Example: strong latent correlation", "Example: latent correlation near zero")):
    dens = stats.gaussian_kde(samples[k])(grid)
    inside = (grid >= lo95[k]) & (grid <= hi95[k])
    ax.fill_between(grid, dens, where=inside, color=C_SBI, alpha=0.25, lw=0, label="95% credible interval")
    ax.plot(grid, dens, color=C_SBI, lw=2, label="Posterior of latent correlation")
    ax.axvline(truth[k], color=C_REF, lw=2, label="Simulated ground truth")
    ax.axvline(pearson[k], color=C_PEARSON, lw=2, ls="--", label="Pearson correlation (noisy signals)")
    ax.axvline(post_mean[k], color=C_SBI, lw=2, ls=":", label="Posterior mean")
    ax.set(xlabel="Correlation", ylabel="Posterior density", title=title, ylim=(0, dens.max() * 1.15), xlim=(-1, 1))
axes[0, 0].legend(frameon=False, loc="upper left", fontsize=9)   # same line styles in panel B

ax = axes[0, 2]
ax.plot(lim, lim, color=C_REF, lw=1, ls="--", zorder=1)
ax.scatter(truth, pearson, s=4, color=C_PEARSON, alpha=0.4, label=f"Pearson (slope {slope_p.slope:.2f})", zorder=2, rasterized=True)
ax.scatter(truth, post_mean, s=4, color=C_SBI, alpha=0.4, label=f"Posterior mean (slope {slope_s.slope:.2f})", zorder=3, rasterized=True)
ax.set(xlabel="Simulated latent correlation", ylabel="Estimate", xlim=lim, ylim=lim, title="Estimates vs ground truth")
ax.legend(frameon=False, markerscale=3, loc="upper left")

ax = axes[1, 0]
bins = np.linspace(-0.4, 0.4, 41)
ax.hist(pearson[null], bins=bins, color=C_PEARSON, alpha=0.6, label=f"Pearson (SD {n_['pearson_sd']:.3f})")
ax.hist(post_mean[null], bins=bins, color=C_SBI, alpha=0.6, label=f"Posterior mean (SD {n_['sbi_sd']:.3f})")
ax.axvline(0, color=C_REF, lw=1, ls="--")
ax.set(xlabel="Estimate", ylabel="Number of simulations", title=rf"Null pairs ($|\rho| < 0.05$, n = {int(null.sum())})")
ax.legend(frameon=False, loc="upper left")

ax = axes[1, 1]
centers = [r["noise_index_median"] for r in report["attenuation"]]
ax.axhline(1, color=C_REF, lw=1, ls="--")
ax.plot(centers, [r["pearson_ratio"] for r in report["attenuation"]], "o-", color=C_PEARSON, lw=2, ms=7, label="Pearson / truth")
ax.plot(centers, [r["sbi_ratio"] for r in report["attenuation"]], "o-", color=C_SBI, lw=2, ms=7, label="Posterior mean / truth")
ax.set(xlabel="Expected attenuation factor from true parameters\n(low = noisy, 1 = noise-free)", ylabel="Median estimate / truth",
       title=r"Correction vs noise level ($|\rho| \geq 0.2$)")
ax.legend(frameon=False)

ax = axes[1, 2]
levels = np.linspace(0.02, 0.98, 49)
cover = [np.mean((truth >= np.percentile(samples, 50 - 50 * l, axis=1)) & (truth <= np.percentile(samples, 50 + 50 * l, axis=1)))
         for l in levels]
ax.plot([0, 1], [0, 1], color=C_REF, lw=1, ls="--")
ax.plot(levels, cover, color=C_SBI, lw=2)
ax.set(xlabel="Nominal credible level", ylabel="Empirical coverage", xlim=(0, 1), ylim=(0, 1), title="Calibration of central credible intervals")

for ax, letter in zip(axes.ravel(), "ABCDEF"):
    ax.text(-0.13, 1.06, letter, transform=ax.transAxes, fontsize=16, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(RESULTS_DIR / f"toy_validation_{tag}.png", dpi=300)
fig.savefig(RESULTS_DIR / f"toy_validation_{tag}.pdf", dpi=300)
print(f"Saved Results/toy_validation_{tag}.[txt|json|png|pdf]")
