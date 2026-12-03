# Workflow schematic for the manuscript (Reviewer 2, major comment 1).
# Every inset is drawn from real output of the pipeline: one held-out simulation, its summary
# statistics, samples from the trained neural posterior, and the trained decoder.
#
# Usage (from project root):  python Figures/make_pipeline_figure.py
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy import signal, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Processing_Scripts"))
from validation_utils import load_dataset, load_model  # noqa: E402

OUT = ROOT / "SBI_Correlation" / "Figures"
MODEL, TEST, T, TR = "scaling_730", "scaling_test_730", 730, 0.8

INK, GREY, LIGHT = "#222222", "#8a8a8a", "#c9c9c9"
BLUE, ORANGE, PANEL = "#0072B2", "#D55E00", "#f4f4f1"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 6.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
    "axes.labelsize": 6, "axes.labelpad": 1.5, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "pdf.fonttype": 42, "mathtext.fontset": "dejavusans",
})

# ---------------------------------------------------------------------------------------------
# Real pipeline output for one held-out simulation
# ---------------------------------------------------------------------------------------------
theta_all, stats_all, pearson_all, truth_all = load_dataset(TEST)
decoder, posterior = load_model(MODEL)
# an example with clear attenuation: strong latent correlation, noticeably weaker Pearson
candidates = np.where((truth_all > 0.55) & (truth_all < 0.7) & (pearson_all > 0.25) & (pearson_all < 0.4))[0]
idx = int(candidates[0])
theta_true = theta_all[idx]

torch.manual_seed(1)
with torch.no_grad():
    theta_post = posterior.sample((4000,), x=torch.tensor(stats_all[idx], dtype=torch.float32),
                                  show_progress_bars=False)
    rho_post = torch.tanh(decoder(theta_post).squeeze(-1)).numpy()
    logged = np.hstack((np.log(theta_all[:, :7]), theta_all[:, 7:]))
    rho_dec = torch.tanh(decoder(torch.tensor(logged, dtype=torch.float32)).squeeze(-1)).numpy()
theta_post = theta_post.numpy()

# Re-simulate the example pair for display (Euler-Maruyama, fine step, sampled every 1 time unit)
rng = np.random.default_rng(7)
th1, th2, s1, s2, nu, phi1, phi2, gamma = theta_true
sub, n_burn = 50, 200
dt = 1.0 / sub
x = np.zeros(2)
latent = np.empty((T + n_burn, 2))
for k in range((T + n_burn) * sub):
    drift = np.array([-th1 * x[0] + nu * (x[1] - x[0]), -th2 * x[1] + nu * (x[0] - x[1])])
    x = x + drift * dt + np.array([s1, s2]) * np.sqrt(dt) * rng.standard_normal(2)
    if k % sub == 0:
        latent[k // sub] = x
latent = latent[n_burn:] * np.array([gamma, 1.0])
noisy = latent + np.sqrt([phi1, phi2]) * rng.standard_normal((T, 2))
b, a = signal.butter(5, [0.01, 0.1], btype="bandpass", fs=1 / TR)
filtered = signal.lfilter(b, a, noisy, axis=0)
filtered_latent = signal.lfilter(b, a, latent, axis=0)
time = np.arange(T) * TR


def acf(v, max_lag=20):
    v = v - v.mean()
    return np.array([1.0] + [np.sum(v[l:] * v[:-l]) / np.sum(v * v) for l in range(1, max_lag + 1)])


# ---------------------------------------------------------------------------------------------
# Layout helpers (figure coordinates in mm for predictable spacing)
# ---------------------------------------------------------------------------------------------
W, H = 180.0, 118.0
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
canvas = fig.add_axes([0, 0, 1, 1])
canvas.set(xlim=(0, W), ylim=(0, H))
canvas.axis("off")


def panel(x, y, w, h):
    canvas.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=PANEL, ec="none", zorder=0))


def box(x, y, w, h, title, step=None, subtitle=None):
    canvas.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=INK, lw=0.6, zorder=1))
    label = title if step is None else f"{step}  {title}"
    canvas.text(x + 1.6, y + h - 2.0, label, ha="left", va="top", fontsize=6.6, fontweight="bold", color=INK, zorder=3)
    if subtitle:
        canvas.text(x + 1.6, y + h - 5.2, subtitle, ha="left", va="top", fontsize=5.6, color="#555555", zorder=3, linespacing=1.25)


def inset(x, y, w, h):
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.spines[["top", "right"]].set_visible(False)
    ax.patch.set_alpha(0)
    return ax


def arrow(p0, p1, dashed=False, rad=0.0, color=INK):
    canvas.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>,head_length=3.2,head_width=1.8", mutation_scale=1,
                                     lw=0.7, color=color, ls=(0, (3, 2)) if dashed else "-",
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=4))


# geometry
BW, BH, GAP = 30.6, 41.0, 5.0             # box width / height, horizontal gap
X0 = 4.5
xs = [X0 + i * (BW + GAP) for i in range(5)]
YA, YB = 66.5, 8.0                        # bottom of the training / inference rows

panel(1.5, YA - 4.0, W - 3.0, BH + 13.0)
panel(1.5, YB - 4.0, W - 3.0, BH + 13.0)
canvas.text(4.5, YA + BH + 6.2, "a", fontsize=10, fontweight="bold", va="center")
canvas.text(9.5, YA + BH + 6.1, "Training on simulated data  (once per acquisition length)", fontsize=7.6, va="center", color=INK)
canvas.text(4.5, YB + BH + 6.2, "b", fontsize=10, fontweight="bold", va="center")
canvas.text(9.5, YB + BH + 6.1, "Inference on measured data  (amortized: no retraining, one pass per region pair)", fontsize=7.6, va="center", color=INK)

# ------------------------------------------------------------------ row a: training
# a1 prior
box(xs[0], YA, BW, BH, "Prior", "1", "8 parameters  " + r"$\boldsymbol{\theta}\sim p(\boldsymbol{\theta})$")
ax = inset(xs[0] + 4.2, YA + 21.5, BW - 7.5, 9.0)
g = np.linspace(0, 1.5, 200)
ax.fill_between(g, stats.expon(scale=0.2).pdf(g), color=LIGHT, lw=0)
ax.plot(g, stats.expon(scale=0.2).pdf(g), color=INK, lw=0.7)
ax.set(xlim=(0, 1.5), yticks=[], xticks=[0, 0.5, 1, 1.5])
ax.set_xticklabels(["0", "0.5", "1", "1.5"])
ax.set_xlabel(r"coupling $\nu$")
ax.spines["left"].set_visible(False)
ax = inset(xs[0] + 4.2, YA + 7.0, BW - 7.5, 7.0)
ax.fill_between([0.01, 2], [0.5, 0.5], color=LIGHT, lw=0)
ax.plot([0.01, 0.01, 2, 2], [0, 0.5, 0.5, 0], color=INK, lw=0.7)
ax.set(xlim=(-0.15, 2.3), ylim=(0, 0.75), yticks=[], xticks=[0, 1, 2])
ax.set_xlabel(r"noise variance $\phi_i$")
ax.spines["left"].set_visible(False)

# a2 simulator
box(xs[1], YA, BW, BH, "Simulator", "2", "coupled OU pair\n+ measurement noise")
sl = slice(100, 400)
for j, (yy, lab) in enumerate(((YA + 17.0, "$y_1$"), (YA + 5.0, "$y_2$"))):
    ax = inset(xs[1] + 4.0, yy, BW - 6.0, 10.0)
    ax.plot(time[sl], noisy[sl, j], color=LIGHT, lw=0.45)
    ax.plot(time[sl], latent[sl, j], color=INK, lw=0.65)
    ax.set(xticks=[], yticks=[], xlim=(time[sl][0], time[sl][-1]))
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.text(-0.02, 0.5, lab, transform=ax.transAxes, ha="right", va="center", fontsize=6.5)
canvas.plot([xs[1] + 4.0, xs[1] + 4.0 + (BW - 6.0) * 60 / (time[sl][-1] - time[sl][0])], [YA + 3.6] * 2, color=INK, lw=0.8, zorder=3)
canvas.text(xs[1] + 4.0, YA + 3.0, "60 s", fontsize=5.3, va="top", zorder=3)
canvas.text(xs[1] + BW - 1.6, YA + 3.0, "latent", fontsize=5.3, va="top", ha="right", color=INK, zorder=3)
canvas.text(xs[1] + BW - 9.6, YA + 3.0, "observed", fontsize=5.3, va="top", ha="right", color=GREY, zorder=3)

# a3 summary statistics
box(xs[2], YA, BW, BH, "Summary statistics", "3", "band-pass 0.01–0.1 Hz,\nthen 7 statistics  " + r"$\mathbf{s}$")
ax = inset(xs[2] + 8.6, YA + 12.2, BW - 11.2, 15.0)
lags = np.arange(21)
for j, c in enumerate((INK, GREY)):
    r = acf(filtered[:, j])
    ax.plot(lags, r, color=c, lw=0.7)
    ax.plot([1, 5, 10], r[[1, 5, 10]], "o", ms=2.6, mfc="white", mec=c, mew=0.7)
ax.axhline(0, color=LIGHT, lw=0.4, zorder=0)
ax.set(xlim=(0, 20), ylim=(-0.75, 1.05), xticks=[1, 5, 10, 20], yticks=[-0.5, 0, 0.5, 1])
ax.set_yticklabels(["−0.5", "0", "0.5", "1"])
ax.set_xlabel("lag (TR)")
ax.set_ylabel("autocorrelation", labelpad=0.5)
canvas.text(xs[2] + BW / 2, YA + 2.0, r"+ zero-lag cross-correlation $r_{12}$", fontsize=5.5, ha="center", va="bottom", color="#555555", zorder=3)

# a4 neural posterior estimator
box(xs[3], YA, BW, BH, "Neural posterior", "4", "normalizing flow trained on\n" + r"500,000 pairs $(\boldsymbol{\theta}, \mathbf{s})$")
canvas.text(xs[3] + BW / 2, YA + 18.5, r"$q_{\psi}(\boldsymbol{\theta}\mid\mathbf{s})\;\approx\;p(\boldsymbol{\theta}\mid\mathbf{s})$", fontsize=8, ha="center", va="center", zorder=3)
canvas.text(xs[3] + BW / 2, YA + 9.0, "no likelihood evaluations;\nlearned from simulations only", fontsize=5.6, ha="center", va="center", color="#555555", zorder=3, linespacing=1.3)

# a5 decoder
box(xs[4], YA, BW, BH, "Decoder", "5", r"MLP  $g(\boldsymbol{\theta})\rightarrow$ Fisher-$z$ of the" + "\nnoiseless correlation " + r"$\rho$")
ax = inset(xs[4] + 6.6, YA + 7.6, 17.0, 17.0)
ax.plot(truth_all, rho_dec, ".", ms=1.1, color=INK, alpha=0.35, mew=0, rasterized=True)
ax.plot([-1, 1], [-1, 1], color=ORANGE, lw=0.6)
ax.set(xlim=(-1, 1), ylim=(-1, 1), xticks=[-1, 0, 1], yticks=[-1, 0, 1], aspect="equal")
ax.set_xticklabels(["−1", "0", "1"])
ax.set_yticklabels(["−1", "0", "1"])
ax.set_xlabel(r"simulated $\rho$")
ax.set_ylabel(r"$\tanh g(\boldsymbol{\theta})$")

for i in range(3):
    arrow((xs[i] + BW + 0.6, YA + BH / 2), (xs[i + 1] - 0.6, YA + BH / 2))
# simulator also feeds the decoder (theta and noiseless correlation): routed above the boxes
ytop = YA + BH + 2.2
canvas.plot([xs[1] + BW / 2, xs[1] + BW / 2, xs[4] + BW / 2], [YA + BH, ytop, ytop], color=INK, lw=0.7, zorder=4, solid_capstyle="butt")
arrow((xs[4] + BW / 2, ytop), (xs[4] + BW / 2, YA + BH + 0.5))
canvas.text((xs[2] + xs[3] + BW) / 2 + 14, ytop + 0.9, r"$(\boldsymbol{\theta},\ \rho)$ from the noise-free simulated signals", fontsize=5.6, ha="center", va="bottom", color="#555555", zorder=5)

# ------------------------------------------------------------------ row b: inference
# b1 measured data
box(xs[0], YB, BW, BH, "Measured BOLD", "1", "preprocessed time series\nof two regions")
for j, (yy, lab) in enumerate(((YB + 17.0, "ROI $i$"), (YB + 5.0, "ROI $j$"))):
    ax = inset(xs[0] + 6.5, yy, BW - 8.5, 10.0)
    ax.plot(time[sl], filtered[sl, j], color=INK, lw=0.65)
    ax.set(xticks=[], yticks=[], xlim=(time[sl][0], time[sl][-1]))
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.text(-0.03, 0.5, lab, transform=ax.transAxes, ha="right", va="center", fontsize=5.8)
canvas.plot([xs[0] + 6.5, xs[0] + 6.5 + (BW - 8.5) * 60 / (time[sl][-1] - time[sl][0])], [YB + 3.6] * 2, color=INK, lw=0.8, zorder=3)
canvas.text(xs[0] + 6.5, YB + 3.0, "60 s", fontsize=5.3, va="top", zorder=3)

# b2 observed summary statistics
box(xs[1], YB, BW, BH, "Summary statistics", "2", "identical filter and\n" + r"statistics  $\mathbf{s}_{\mathrm{obs}}$")
ax = inset(xs[1] + 5.6, YB + 8.6, BW - 8.2, 16.0)
s_obs = stats_all[idx]
cols = [INK] * 3 + [GREY] * 3 + [ORANGE]
ax.bar(np.arange(7), s_obs, color=cols, width=0.68, lw=0)
ax.axhline(0, color=INK, lw=0.4)
ax.set(xticks=np.arange(7), ylim=(-0.75, 1.0), yticks=[-0.5, 0, 0.5, 1])
ax.set_yticklabels(["−0.5", "0", "0.5", "1"])
ax.set_xticklabels(["1", "5", "10", "1", "5", "10", "$r_{12}$"])
ax.spines["bottom"].set_visible(False)
ax.tick_params(axis="x", length=0)
canvas.text(xs[1] + 5.6 + (BW - 8.2) * 1.5 / 7, YB + 3.0, r"ACF$_i$", fontsize=5.3, ha="center", zorder=3)
canvas.text(xs[1] + 5.6 + (BW - 8.2) * 4.5 / 7, YB + 3.0, r"ACF$_j$", fontsize=5.3, ha="center", color=GREY, zorder=3)

# b3 posterior samples
box(xs[2], YB, BW, BH, "Posterior samples", "3", r"$\boldsymbol{\theta}^{(k)}\sim q_{\psi}(\boldsymbol{\theta}\mid\mathbf{s}_{\mathrm{obs}})$")
ax = inset(xs[2] + 7.0, YB + 8.2, BW - 9.8, 19.5)
lx, ly = theta_post[:, 4], theta_post[:, 5]            # log coupling, log noise variance (region 1)
ax.plot(lx, ly, ".", ms=1.2, color=BLUE, alpha=0.25, mew=0, rasterized=True)
kde = stats.gaussian_kde(np.vstack([lx, ly]))
gx, gy = np.meshgrid(np.linspace(*np.percentile(lx, [0.5, 99.5]), 60), np.linspace(*np.percentile(ly, [0.5, 99.5]), 60))
dens = kde(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
levels = np.quantile(kde(np.vstack([lx, ly])), [0.05, 0.32])
ax.contour(gx, gy, dens, levels=levels, colors=INK, linewidths=0.55)
ax.plot(np.log(nu), np.log(phi1), "+", color=ORANGE, ms=5, mew=1.0)
ax.set(xlim=np.percentile(lx, [0.5, 99.5]), ylim=np.percentile(ly, [0.5, 99.5]))
ax.set_xlabel(r"$\log\,\nu$")
ax.set_ylabel(r"$\log\,\phi_1$")
ax.locator_params(nbins=4)

# b4 decode
box(xs[3], YB, BW, BH, "Decode", "4", "map every sample to the\nlatent correlation")
canvas.text(xs[3] + BW / 2, YB + 18.5, r"$\rho^{(k)}=\tanh\,g\!\left(\boldsymbol{\theta}^{(k)}\right)$", fontsize=8, ha="center", va="center", zorder=3)
canvas.text(xs[3] + BW / 2, YB + 9.0, "noise parameters are\nintegrated out", fontsize=5.6, ha="center", va="center", color="#555555", zorder=3, linespacing=1.3)

# b5 posterior of the latent correlation
box(xs[4], YB, BW, BH, "Posterior of " + r"$\rho$", "5", "estimate with credible interval")
ax = inset(xs[4] + 3.4, YB + 8.2, BW - 6.4, 20.0)
lo, hi = np.percentile(rho_post, [2.5, 97.5])
grid = np.linspace(-0.2, 1, 300)
d = stats.gaussian_kde(rho_post)(grid)
ax.fill_between(grid, d, where=(grid >= lo) & (grid <= hi), color=BLUE, alpha=0.22, lw=0)
ax.plot(grid, d, color=BLUE, lw=0.9)
top = d.max()
ax.plot([truth_all[idx]] * 2, [0, top * 1.08], color=INK, lw=0.8)
ax.plot([pearson_all[idx]] * 2, [0, top * 1.08], color=ORANGE, lw=0.8, ls=(0, (3, 1.5)))
ax.text(truth_all[idx] + 0.02, top * 1.10, "simulated\ntruth", fontsize=5.2, ha="left", va="bottom", linespacing=1.0)
ax.text(pearson_all[idx] - 0.02, top * 1.10, "Pearson $r$", fontsize=5.2, ha="right", va="bottom", color=ORANGE)
ax.annotate("95% CI", xy=(hi - 0.06, top * 0.10), xytext=(0.80, top * 0.55), fontsize=5.2, color=BLUE,
            ha="left", va="center", linespacing=1.0, arrowprops=dict(arrowstyle="-", lw=0.4, color=BLUE, shrinkA=1, shrinkB=0))
ax.set(xlim=(-0.2, 1), ylim=(0, top * 1.5), yticks=[], xticks=[0, 0.5, 1])
ax.set_xticklabels(["0", "0.5", "1"])
ax.set_xlabel(r"latent correlation $\rho$")
ax.spines["left"].set_visible(False)

for i in range(4):
    arrow((xs[i] + BW + 0.6, YB + BH / 2), (xs[i + 1] - 0.6, YB + BH / 2))

# trained networks are reused unchanged in row b
arrow((xs[3] + BW / 2 - 8, YA - 0.5), (xs[2] + BW / 2 + 4, YB + BH + 0.6), dashed=True, color=BLUE)
arrow((xs[4] + BW / 2 - 8, YA - 0.5), (xs[3] + BW / 2 + 4, YB + BH + 0.6), dashed=True, color=BLUE)
canvas.text(xs[4] + BW / 2 - 3.0, (YA + YB + BH) / 2 + 2.2, "trained networks,\nweights fixed", fontsize=5.8, color=BLUE, ha="left", va="center", linespacing=1.2)

OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "pipeline.pdf", dpi=600)
fig.savefig(OUT / "pipeline.png", dpi=400)
print(f"example index {idx}: truth {truth_all[idx]:.3f}, Pearson {pearson_all[idx]:.3f}, "
      f"posterior mean {rho_post.mean():.3f}, 95% CI [{lo:.3f}, {hi:.3f}]")
print("Saved", OUT / "pipeline.pdf")
