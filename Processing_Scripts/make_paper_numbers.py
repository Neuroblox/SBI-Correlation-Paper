# Turn the JSON reports in Results/ into LaTeX for the revised manuscript, so that every number
# quoted in the text comes from a result file and can be regenerated.
#
# Writes (into SBI_Correlation/generated/):
#   numbers.tex            \newcommand macros for numbers quoted in the running text
#   tab_toy.tex            main-text table of the held-out validation
#   tab_supp_scaling.tex   supplementary table, scan-length validation
#   tab_supp_ablation.tex  supplementary table, summary-statistic ablation
#   tab_supp_fisher.tex    supplementary table, Fisher-z versus direct decoder
# and copies the validation figures into SBI_Correlation/Figures/.
#
# Usage (from project root):  python3 Processing_Scripts/make_paper_numbers.py [toy_report_stem]
#   toy_report_stem defaults to the 10,000-simulation held-out run if present, otherwise to the
#   2,000-simulation run.
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "Results"
PAPER = ROOT / "SBI_Correlation"
OUT = PAPER / "generated"
OUT.mkdir(exist_ok=True)

macros = {}


def macro(name, value):
    """Register \\NUM<name>; names may contain letters only (LaTeX restriction)."""
    assert re.fullmatch(r"[A-Za-z]+", name), name
    macros[name] = str(value)


def load(name):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def num(x, digits=3):
    """Fixed-point number with a proper minus sign for text mode."""
    return f"{x:.{digits}f}".replace("-", "$-$")


def pval(p):
    if p >= 0.001:
        return f"{p:.3f}"
    if p < 1e-300:                      # underflow of the test statistic's tail probability
        return "$<10^{-300}$"
    exponent = int(f"{p:e}".split("e")[1])
    return f"$<10^{{{exponent + 1}}}$"


# ------------------------------------------------------------------ held-out validation
candidates = [sys.argv[1]] if len(sys.argv) > 1 else ["toy_validation_scaling_730__toy_test_730",
                                                       "toy_validation_scaling_730__scaling_test_730"]
toy = next((load(c + ".json") for c in candidates if load(c + ".json")), None)
toy_stem = next(c for c in candidates if load(c + ".json"))
print("toy report:", toy_stem, "n =", toy["n"])

macro("toyN", f"{toy['n']:,}".replace(",", "{,}"))
strata = [("all", "All pairs"), ("|rho|<0.1", r"$|\rho| < 0.1$"), ("0.1<=|rho|<0.2", r"$0.1 \leq |\rho| < 0.2$"),
          ("|rho|>=0.2", r"$|\rho| \geq 0.2$"), ("|rho|>=0.5", r"$|\rho| \geq 0.5$")]
rows = []
for key, label in strata:
    e = toy["error"][key]
    lo, hi = e["rmse_reduction_ci95"]
    rows.append(f"{label} & {e['n']:,} & {e['pearson_abs_err_mean']:.3f} $\\pm$ {e['pearson_abs_err_sd']:.3f} & "
                f"{e['sbi_abs_err_mean']:.3f} $\\pm$ {e['sbi_abs_err_sd']:.3f} & {e['pearson_rmse']:.3f} & {e['sbi_rmse']:.3f} & "
                f"{num(e['rmse_reduction_pct'], 1)} [{num(lo, 1)}, {num(hi, 1)}] & {num(e['cohens_dz'], 2)} & {pval(e['wilcoxon_p'])} \\\\")
(OUT / "tab_toy.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{\rev{\textbf{Accuracy of point estimates on held-out simulations (730 time points).}
Absolute error is given as mean $\pm$ SD across simulations. RMSE, root-mean-square error.
The reduction is the relative decrease in RMSE of the posterior mean compared with the Pearson
correlation (negative values: posterior mean less accurate), with 95\% bootstrap confidence
interval. $d_z$, paired effect size of the difference in absolute error (positive: posterior
mean more accurate); $p$, paired Wilcoxon signed-rank test. $\rho$, simulated ground-truth
latent correlation.}}
\label{tab:toy}
\small
\color{blue}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrcccccrc}
\toprule
 & & \multicolumn{2}{c}{Absolute error} & \multicolumn{2}{c}{RMSE} & RMSE reduction & & \\
Pairs & $n$ & Pearson & Post.\ mean & Pearson & Post.\ mean & \% [95\% CI] & $d_z$ & $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")

e = toy["error"]
macro("rmseAll", f"{e['all']['rmse_reduction_pct']:.1f}")
macro("rmseAllCI", "{:.1f}, {:.1f}".format(*e["all"]["rmse_reduction_ci95"]))
macro("rmseAllPearson", f"{e['all']['pearson_rmse']:.3f}")
macro("rmseAllSBI", f"{e['all']['sbi_rmse']:.3f}")
macro("rmseStrong", f"{e['|rho|>=0.2']['rmse_reduction_pct']:.1f}")
macro("rmseStrongCI", "{:.1f}, {:.1f}".format(*e["|rho|>=0.2"]["rmse_reduction_ci95"]))
macro("rmseVeryStrong", f"{e['|rho|>=0.5']['rmse_reduction_pct']:.1f}")
macro("dzStrong", f"{e['|rho|>=0.2']['cohens_dz']:.2f}")
macro("dzVeryStrong", f"{e['|rho|>=0.5']['cohens_dz']:.2f}")
macro("rmseWeakWorse", f"{-e['|rho|<0.1']['rmse_reduction_pct']:.0f}")
macro("rmseWeakPearson", f"{e['|rho|<0.1']['pearson_rmse']:.3f}")
macro("rmseWeakSBI", f"{e['|rho|<0.1']['sbi_rmse']:.3f}")
macro("rmseMidWorse", f"{-e['0.1<=|rho|<0.2']['rmse_reduction_pct']:.0f}")
macro("biasStrongPearson", num(e["|rho|>=0.2"]["pearson_magnitude_bias"], 3))
macro("biasStrongSBI", num(e["|rho|>=0.2"]["sbi_magnitude_bias"], 3))
macro("slopePearson", f"{toy['slope']['pearson']:.2f}")
macro("slopeSBI", f"{toy['slope']['sbi']:.2f}")

null = toy["null"]
macro("nullN", f"{null['n']:,}".replace(",", "{,}"))
macro("nullPearsonSD", f"{null['pearson_sd']:.3f}")
macro("nullSBISD", f"{null['sbi_sd']:.3f}")
macro("nullSBIMean", num(null["sbi_mean"], 3))
macro("nullPearsonMean", num(null["pearson_mean"], 3))
macro("nullSBI", f"{100 * null['sbi_ci_excludes_zero_rate']:.1f}")
macro("nullNaive", f"{100 * null['naive_fisher_p05_rate']:.1f}")

att = toy["attenuation"]
macro("attPearsonNoisy", f"{att[0]['pearson_ratio']:.2f}")
macro("attSBINoisy", f"{att[0]['sbi_ratio']:.2f}")
macro("attPearsonMid", f"{att[2]['pearson_ratio']:.2f}")
macro("attSBIMid", f"{att[2]['sbi_ratio']:.2f}")
macro("attPearsonClean", f"{att[-1]['pearson_ratio']:.2f}")
macro("attSBIClean", f"{att[-1]['sbi_ratio']:.2f}")
macro("overshoot", f"{100 * (att[-1]['sbi_ratio'] - 1):.0f}")

cov = toy["coverage"]
for level, name in (("50", "Fifty"), ("68", "SixtyEight"), ("90", "Ninety"), ("95", "NinetyFive")):
    macro("cov" + name, f"{100 * cov[level]:.1f}")
macro("corrSpearman", f"{toy['correction']['spearman']:.2f}")
macro("sdErrSpearman", f"{toy['sd_vs_abs_error_spearman']:.2f}")

for ext in ("pdf", "png"):
    shutil.copy(RESULTS / f"{toy_stem}.{ext}", PAPER / "Figures" / f"toy_validation.{ext}")

# ------------------------------------------------------------------ scan-length validation
sc = load("scaling_validation.json")
lengths = sc["lengths"]
macro("scalN", f"{sc['n_pairs']:,}".replace(",", "{,}"))
macro("scalLengths", ", ".join(f"{T:,}".replace(",", "{,}") for T in lengths[:-1]) + f" and {lengths[-1]:,}".replace(",", "{,}"))
macro("scalNLengths", {5: "five", 6: "six", 7: "seven"}[len(lengths)])
macro("scalMaxLambda", f"{round(lengths[-1] / sc['T_ref'])}")
ex = sc["exponent"]
macro("exponent", num(ex["all lengths / correlation"]["b"], 2))
macro("exponentCI", "{}, {}".format(*(num(v, 2) for v in ex["all lengths / correlation"]["ci95"])))
macro("exponentLong", num(ex["T >= 730 / correlation"]["b"], 2))
macro("exponentLongCI", "{}, {}".format(*(num(v, 2) for v in ex["T >= 730 / correlation"]["ci95"])))
macro("exponentShort", num(ex["T <= 730 / correlation"]["b"], 2))
macro("exponentShortCI", "{}, {}".format(*(num(v, 2) for v in ex["T <= 730 / correlation"]["ci95"])))
macro("exponentZ", num(ex["all lengths / Fisher z"]["b"], 2))
macro("exponentRMSE", num(ex["rmse_post_mean"], 2))
macro("exponentNoisy", num(ex["by noise noisy"], 2))
macro("exponentClean", num(ex["by noise clean"], 2))
macro("exponentWeak", num(ex["by strength |rho|<0.2"], 2))
macro("exponentStrongRho", num(ex["by strength |rho|>=0.6"], 2))

per = sc["per_length"]
first, last = per[str(lengths[0])], per[str(lengths[-1])]
half, double = per.get("365"), per.get("1460")
macro("ratioShortest", f"{first['sd_ratio_median']:.2f}")
macro("ratioLongest", f"{last['sd_ratio_median']:.2f}")
macro("ratioHalf", f"{half['sd_ratio_median']:.2f}")
macro("ratioDouble", f"{double['sd_ratio_median']:.2f}")
macro("sdRef", f"{per['730']['sd_actual_median']:.3f}")
macro("sdShortest", f"{first['sd_actual_median']:.3f}")
macro("sdLongest", f"{last['sd_actual_median']:.3f}")
macro("sdLongestPredicted", f"{last['sd_predicted_median']:.3f}")
macro("incRef", f"{100 * per['730']['inconclusive_actual']:.1f}")
macro("incShortest", f"{100 * first['inconclusive_actual']:.1f}")
macro("incShortestPredicted", f"{100 * first['inconclusive_predicted']:.1f}")
macro("incQuarter", f"{100 * per['182']['inconclusive_actual']:.1f}")
macro("incQuarterPredicted", f"{100 * per['182']['inconclusive_predicted']:.1f}")
macro("incHalf", f"{100 * half['inconclusive_actual']:.1f}")
macro("incHalfPredicted", f"{100 * half['inconclusive_predicted']:.1f}")
macro("incDouble", f"{100 * double['inconclusive_actual']:.1f}")
macro("incDoublePredicted", f"{100 * double['inconclusive_predicted']:.1f}")
four = per.get("2920")
macro("incFour", f"{100 * four['inconclusive_actual']:.1f}")
macro("incFourPredicted", f"{100 * four['inconclusive_predicted']:.1f}")
macro("ratioFour", f"{four['sd_ratio_median']:.2f}")
macro("incLongest", f"{100 * last['inconclusive_actual']:.1f}")
macro("incLongestPredicted", f"{100 * last['inconclusive_predicted']:.1f}")
agreement = [per[str(T)]["inconclusive_agreement"] for T in lengths if T != sc["T_ref"]]
macro("incAgreeMin", f"{100 * min(agreement):.0f}")
macro("incAgreeMax", f"{100 * max(agreement):.0f}")
coverage = [per[str(T)]["coverage95"] for T in lengths]
macro("scalCovMin", f"{100 * min(coverage):.1f}")
macro("scalCovMax", f"{100 * max(coverage):.1f}")
macro("rmseShortestSBI", f"{first['rmse_post_mean']:.3f}")
macro("rmseShortestPearson", f"{first['rmse_pearson']:.3f}")
macro("rmseLongestSBI", f"{last['rmse_post_mean']:.3f}")
macro("rmseLongestPearson", f"{last['rmse_pearson']:.3f}")

rows = []
for T in lengths:
    r = per[str(T)]
    rows.append(f"{T:,} & {2.0 ** round(__import__('math').log2(T / sc['T_ref'])):g} & {r['sd_actual_median']:.3f} & {r['sd_predicted_median']:.3f} & "
                f"{r['sd_ratio_median']:.2f} [{r['sd_ratio_ci95'][0]:.2f}, {r['sd_ratio_ci95'][1]:.2f}] & "
                f"{100 * r['inconclusive_actual']:.1f} & {100 * r['inconclusive_predicted']:.1f} & {100 * r['inconclusive_agreement']:.0f} & "
                f"{r['rmse_post_mean']:.3f} & {r['rmse_pearson']:.3f} & {100 * r['coverage95']:.1f} \\\\")
(OUT / "tab_supp_scaling.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{\textbf{Scan-length validation.} $T$, number of time points; $\lambda = T/730$.
Posterior SD: median over """ + f"{sc['n_pairs']:,}" + r""" held-out parameter sets of the posterior SD of the latent
correlation, for the estimator trained at that length (actual) and for the $\lambda = 1$
posterior rescaled by $1/\sqrt{\lambda}$ (rescaled); ratio: median of the per-pair ratio
actual/rescaled with 95\% bootstrap confidence interval. Inconclusive: percentage of pairs whose
95\% credible interval includes zero; agreement: percentage of pairs for which the rescaled and
the actual posterior give the same decision. RMSE: root-mean-square error with respect to the
ground truth. Coverage: empirical coverage of the 95\% credible interval of the estimator
trained at that length.}
\label{tab:supp_scaling}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{rrcccccccccc}
\toprule
 & & \multicolumn{3}{c}{Posterior SD} & \multicolumn{3}{c}{Inconclusive (\%)} & \multicolumn{2}{c}{RMSE} & Coverage \\
$T$ & $\lambda$ & actual & rescaled & ratio [95\% CI] & actual & rescaled & agreement & post.\ mean & Pearson & (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")
for ext in ("pdf", "png"):
    shutil.copy(RESULTS / f"scaling_validation.{ext}", PAPER / "Figures" / f"scaling_validation.{ext}")

# ------------------------------------------------------------------ summary-statistic ablation
ab = load("summary_ablation_730.json")
if ab:
    latex_label = {
        "pearson": "Pearson correlation (no inference)",
        "paper": "ACF lags 1, 5, 10; cross-correlation lag 0 (manuscript)",
        "lag1": "ACF lag 1; cross-correlation lag 0",
        "short": "ACF lags 1, 2, 3; cross-correlation lag 0",
        "morelags": "ACF lags 1, 2, 3, 5, 10, 20; cross-correlation lag 0",
        "lagcc": r"ACF lags 1, 5, 10; cross-correlation lags 0, $\pm$1, $\pm$5, $\pm$10",
        "all": r"ACF lags 1, 2, 3, 5, 10, 20; cross-correlation lags 0, $\pm$1, $\pm$5, $\pm$10",
    }
    rows = []
    for key, r in ab.items():
        if key == "pearson":
            rows.append(f"{latex_label[key]} & -- & {r['rmse']:.3f} & {r['rmse_strong']:.3f} & -- & -- & -- & -- \\\\")
        else:
            rows.append(f"{latex_label[key]} & {r['n_stats']} & {r['rmse']:.3f} [{r['rmse_ci95'][0]:.3f}, {r['rmse_ci95'][1]:.3f}] & "
                        f"{r['rmse_strong']:.3f} & {r['sd_median']:.3f} & {100 * r['coverage95']:.1f} & {100 * r['inconclusive']:.1f} & "
                        f"{100 * r['null_conclusive']:.1f} \\\\")
    (OUT / "tab_supp_ablation.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{\textbf{Summary-statistic ablation.} ACF, autocorrelation function (both regions).
$n$, number of summary statistics. RMSE of the posterior mean with respect to the ground truth
for all pairs (with 95\% bootstrap confidence interval) and for pairs with $|\rho| \geq 0.2$;
median posterior SD; empirical coverage of the 95\% credible interval; percentage of
inconclusive pairs; percentage of uncorrelated pairs ($|\rho| < 0.05$) whose interval excludes
zero.}
\label{tab:supp_ablation}
\footnotesize
\resizebox{\textwidth}{!}{%
\begin{tabular}{p{6.2cm}rcccccc}
\toprule
Summary statistics & $n$ & RMSE [95\% CI] & RMSE, $|\rho| \geq 0.2$ & SD & Coverage (\%) & Inconcl.\ (\%) & Nulls excl.\ 0 (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")
    variants = [r for k, r in ab.items() if k != "pearson"]
    macro("ablCovMin", f"{100 * min(r['coverage95'] for r in variants):.1f}")
    macro("ablCovMax", f"{100 * max(r['coverage95'] for r in variants):.1f}")
    macro("ablNullMax", f"{100 * max(r['null_conclusive'] for r in variants):.1f}")
    for key, r in ab.items():
        name = {"pearson": "Pearson", "paper": "Paper", "lag1": "LagOne", "short": "Short", "morelags": "MoreLags",
                "lagcc": "LagCC", "all": "All"}[key]
        macro("abl" + name + "RMSE", f"{r['rmse']:.3f}")
        if key != "pearson":
            macro("abl" + name + "SD", f"{r['sd_median']:.3f}")
            macro("abl" + name + "Cov", f"{100 * r['coverage95']:.1f}")
            macro("abl" + name + "Inc", f"{100 * r['inconclusive']:.1f}")
            macro("abl" + name + "Null", f"{100 * r['null_conclusive']:.1f}")
else:
    print("summary_ablation_730.json not found: ablation table skipped")

# ------------------------------------------------------------------ Fisher z versus direct decoder
fz = load("fisher_z_robustness_scaling_730.json")
if fz:
    names = [("fisher_z_decoder", "Fisher $z$ (manuscript)"), ("direct_decoder", "Direct"),
             ("direct_decoder_clipped", "Direct, clipped to $[-1, 1]$")]
    rows = []
    for key, label in names:
        r = fz[key]
        rows.append(f"{label} & {r['decoder_rmse_at_true_parameters']:.4f} & {r['decoder_r2_at_true_parameters']:.4f} & "
                    f"{r['rmse_posterior_mean']:.3f} & {r['median_posterior_sd']:.3f} & {100 * r['coverage95']:.1f} & "
                    f"{100 * r['inconclusive']:.1f} & {100 * r['fraction_samples_outside_unit_interval']:.2f} \\\\")
    (OUT / "tab_supp_fisher.tex").write_text(r"""\begin{table}[htbp]
\centering
\caption{\textbf{Decoder accuracy with and without the Fisher transform.} Decoder RMSE and
$R^2$: error of the decoder evaluated at the true parameters of """ + f"{fz['n']:,}" + r""" held-out simulations,
relative to the simulated latent correlation (no posterior involved; this error includes the
realization-to-realization variability of the correlation at fixed parameters). The remaining
columns refer to the posterior of the latent correlation obtained by applying each decoder to
the same posterior parameter samples: RMSE of the posterior mean, median posterior SD, coverage
of the 95\% credible interval, percentage of inconclusive pairs, and percentage of posterior
samples outside the interval $[-1, 1]$.}
\label{tab:supp_fisher}
\small
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{2}{c}{Decoder} & \multicolumn{5}{c}{Posterior of the latent correlation} \\
Decoder target & RMSE & $R^2$ & RMSE & SD & Coverage (\%) & Inconcl.\ (\%) & Outside (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
""")
    z, d, a = fz["fisher_z_decoder"], fz["direct_decoder"], fz["agreement"]
    macro("decRMSE", f"{z['decoder_rmse_at_true_parameters']:.3f}")
    macro("decRsq", f"{z['decoder_r2_at_true_parameters']:.3f}")
    macro("decDirectRMSE", f"{d['decoder_rmse_at_true_parameters']:.3f}")
    macro("fzMeanDiff", f"{a['posterior_mean_mean_abs_difference']:.3f}")
    macro("fzMaxDiff", f"{a['posterior_mean_max_abs_difference']:.2f}")
    macro("fzCorr", f"{a['posterior_mean_correlation']:.3f}")
    macro("fzSameDecision", f"{100 * a['inconclusive_same_decision']:.1f}")
    macro("fzSDRatio", f"{a['posterior_sd_ratio_median_direct_over_z']:.2f}")
    macro("fzOutside", f"{100 * d['fraction_samples_outside_unit_interval']:.2f}")
    macro("fzPairsOutside", f"{100 * d['fraction_pairs_with_samples_outside']:.1f}")
    macro("fzDirectCov", f"{100 * d['coverage95']:.1f}")
    macro("fzZRMSE", f"{z['rmse_posterior_mean']:.3f}")
    macro("fzZCov", f"{100 * z['coverage95']:.1f}")
    macro("fzN", f"{fz['n']:,}".replace(",", "{,}"))
    macro("fzDirectRMSE", f"{d['rmse_posterior_mean']:.3f}")
else:
    print("fisher_z_robustness_scaling_730.json not found: Fisher table skipped")

# ------------------------------------------------------------------ inference cost
bench = load("benchmark_inference.json")
if bench:
    ms = bench["ms_per_pair_2000_samples"]["median"]
    macro("msPerPair", f"{ms:.0f}" if ms >= 10 else f"{ms:.1f}")
    macro("msPerPairTenK", f"{bench['ms_per_pair_10000_samples']['median']:.0f}")
    macro("hoursWholeBrain", f"{79800 * ms / 3.6e6:.1f}")
    macro("minDMN", f"{2080 * ms / 60000:.1f}")              # 2,080 pairs of the default mode network
    macro("minWholeBrain", f"{79800 * ms / 60000:.0f}")      # 400-region parcellation
    macro("benchThreads", str(bench["torch_threads"]))
else:
    print("benchmark_inference.json not found: cost macros skipped")

(OUT / "numbers.tex").write_text(
    "% Generated by Processing_Scripts/make_paper_numbers.py -- do not edit by hand.\n"
    + "\n".join(f"\\newcommand{{\\NUM{k}}}{{{v}}}" for k, v in sorted(macros.items())) + "\n")
print(f"wrote {len(macros)} macros to {OUT / 'numbers.tex'}")
