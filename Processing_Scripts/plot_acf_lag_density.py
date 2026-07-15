import argparse
import glob
import os
import random
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from acf_plotting import STYLE, autocorr


DEFAULT_PATIENT_DIR = "/shared/datasets/private/bipolar/derivatives/DMN_resting"
DEFAULT_PATIENT_PATTERN = "*_DMN_only.csv"
DEFAULT_SIMULATION_SAMPLES = Path(__file__).resolve().parents[1] / "Figures" / "acf_lag_samples_cncr2_band2_exponential_ic_700.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "Figures" / "acf_lag_density.png"
DEFAULT_HIGHLIGHT_LAGS = STYLE["acf"]["highlight_lags"]
DEFAULT_MAX_LAG = STYLE["acf"]["default_max_lag"]


def load_numeric_frame(csv_path):
    df = pd.read_csv(csv_path)
    region_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not region_cols:
        region_cols = df.columns.tolist()
        df = df.apply(pd.to_numeric, errors="coerce")
    return df, region_cols


def load_random_patient_csv(data_dir, file_pattern, seed=None):
    files = sorted(glob.glob(os.path.join(data_dir, file_pattern)))
    if not files:
        raise FileNotFoundError(f"No files found in {data_dir} matching {file_pattern}")

    rng = random.Random(seed)
    return Path(rng.choice(files))


def load_simulation_samples(sample_path):
    with open(sample_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    if "samples" not in data:
        raise ValueError(f"No samples found in simulation sample file: {sample_path}")

    samples = {}
    for lag_str, values in data["samples"].items():
        samples[int(lag_str)] = [float(value) for value in values]

    return samples


def extract_lag_samples_from_patient(df, region_cols, lags, max_lag):
    samples = {lag: [] for lag in lags if lag <= max_lag}
    for region in region_cols:
        acf = autocorr(df[region].to_numpy(), max_lag=max_lag)
        for lag in samples:
            if lag < len(acf) and not np.isnan(acf[lag]):
                samples[lag].append(float(acf[lag]))
    return samples


def plot_density_panel(ax, samples, title, highlight_lags):
    colors = plt.get_cmap("tab10")(np.linspace(0, 0.75, max(len(highlight_lags), 1)))
    x_grid = np.linspace(-1.05, 1.05, 400)

    for color, lag in zip(colors, highlight_lags):
        values = samples.get(lag, [])
        if not values:
            continue
        values = np.asarray(values, dtype=float)
        if len(values) >= 2 and np.std(values) > 0:
            kde = gaussian_kde(values)
            density = kde(x_grid)
            peak = np.max(density)
            if peak > 0:
                density = density / peak
            ax.plot(x_grid, density, color=color, linewidth=2, label=f"Lag {lag} (n={len(values)})")
            ax.fill_between(x_grid, density, color=color, alpha=0.25)
        else:
            value = float(values[0])
            ax.axvline(value, color=color, linewidth=2, label=f"Lag {lag} (n={len(values)})")

    ax.axvline(0.0, color=STYLE["plot"]["zero_line_color"], linestyle=STYLE["plot"]["zero_line_style"], linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Autocorrelation value")
    ax.set_ylabel("Density")
    ax.set_xlim(-1.05, 1.05)
    ax.grid(alpha=STYLE["plot"]["grid_alpha"])
    ax.legend(loc="upper right")


def main():
    parser = argparse.ArgumentParser(
        description="Plot density curves of autocorrelation values at highlighted lags for a patient and simulated data."
    )
    parser.add_argument("--patient-csv", default=None, help="Path to one patient DMN CSV file.")
    parser.add_argument(
        "--patient-dir",
        default=DEFAULT_PATIENT_DIR,
        help="Directory containing patient DMN CSV files when --patient-csv is not provided.",
    )
    parser.add_argument(
        "--patient-pattern",
        default=DEFAULT_PATIENT_PATTERN,
        help="Glob pattern for patient CSV files when --patient-csv is not provided.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional seed for random patient file selection.")
    parser.add_argument(
        "--simulation-samples",
        default=str(DEFAULT_SIMULATION_SAMPLES),
        help="Path to the Julia-generated simulation lag sample JSON.",
    )
    parser.add_argument(
        "--highlight-lags",
        type=int,
        nargs="+",
        default=DEFAULT_HIGHLIGHT_LAGS,
        help="Lag values to histogram.",
    )
    parser.add_argument(
        "--max-lag",
        type=int,
        default=DEFAULT_MAX_LAG,
        help="Maximum lag to compute for the patient CSV.",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output figure path.")
    parser.add_argument("--no-show", action="store_true", help="Do not display the figure interactively.")
    args = parser.parse_args()

    if args.patient_csv:
        patient_csv = Path(args.patient_csv)
        if not patient_csv.exists():
            print(f"Patient CSV not found: {patient_csv}; falling back to a random patient file.")
            patient_csv = load_random_patient_csv(args.patient_dir, args.patient_pattern, seed=args.seed)
    else:
        patient_csv = load_random_patient_csv(args.patient_dir, args.patient_pattern, seed=args.seed)

    simulation_samples_path = Path(args.simulation_samples)
    if not simulation_samples_path.exists():
        raise FileNotFoundError(
            f"Simulation lag sample file not found: {simulation_samples_path}. Run Processing_Scripts/generate_acf_lag_samples.jl first."
        )

    df, region_cols = load_numeric_frame(patient_csv)
    print(f"Loaded patient file: {patient_csv}")
    print(f"Loaded {len(region_cols)} patient regions, {len(df)} time points")

    max_lag = min(args.max_lag, len(df) - 1)
    if max_lag < min(args.highlight_lags):
        raise ValueError("Patient data does not contain enough time points for the requested lags.")

    patient_samples = extract_lag_samples_from_patient(df, region_cols, args.highlight_lags, max_lag)
    simulated_samples = load_simulation_samples(simulation_samples_path)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6.4), squeeze=False)
    plot_density_panel(
        axes[0, 0],
        patient_samples,
        f"Patient autocorrelation lag distribution: {patient_csv.stem}",
        args.highlight_lags,
    )
    plot_density_panel(
        axes[1, 0],
        simulated_samples,
        "Simulated autocorrelation lag distribution",
        args.highlight_lags,
    )

    fig.tight_layout()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=STYLE["figure"]["dpi"], bbox_inches="tight")
    print(f"Saved figure to: {output_path}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()