import argparse
import glob
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

from acf_plotting import STYLE, autocorr, render_spec


DEFAULT_DATA_DIR = "/shared/datasets/private/bipolar/derivatives/DMN_resting"
DEFAULT_FILE_PATTERN = "*_DMN_only.csv"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "Figures" / "bipolar_dmn_acf.png"

DEFAULT_MAX_LAG = STYLE["acf"]["default_max_lag"]
DEFAULT_HIGHLIGHT_LAGS = STYLE["acf"]["highlight_lags"]
DEFAULT_PLOT_LAG_START = STYLE["acf"]["plot_lag_start"]


def load_random_csv(data_dir, file_pattern, seed=None):
    files = sorted(glob.glob(os.path.join(data_dir, file_pattern)))
    if not files:
        raise FileNotFoundError(f"No files found in {data_dir} matching {file_pattern}")

    rng = random.Random(seed)
    return Path(rng.choice(files))


def load_numeric_frame(csv_path):
    df = pd.read_csv(csv_path)

    region_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not region_cols:
        region_cols = df.columns.tolist()
        df = df.apply(pd.to_numeric, errors="coerce")

    return df, region_cols


def main():
    parser = argparse.ArgumentParser(description="Plot a random bipolar DMN CSV and its autocorrelation.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Directory containing bipolar DMN CSV files.")
    parser.add_argument("--file-pattern", default=DEFAULT_FILE_PATTERN, help="Glob pattern for CSV files.")
    parser.add_argument("--seed", type=int, default=None, help="Optional seed for reproducible file selection.")
    parser.add_argument("--max-lag", type=int, default=DEFAULT_MAX_LAG, help="Maximum autocorrelation lag to compute.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output figure path.")
    parser.add_argument("--no-show", action="store_true", help="Do not display the figure interactively.")
    args = parser.parse_args()

    csv_path = load_random_csv(args.data_dir, args.file_pattern, seed=args.seed)
    print(f"Random file: {csv_path}")

    df, region_cols = load_numeric_frame(csv_path)
    print(f"Loaded {len(region_cols)} regions, {len(df)} time points")

    max_lag = min(args.max_lag, len(df) - 1)
    if max_lag < DEFAULT_PLOT_LAG_START:
        raise ValueError(f"Need at least {DEFAULT_PLOT_LAG_START + 1} time points to plot autocorrelation.")

    acf_results = {region: autocorr(df[region].to_numpy(), max_lag=max_lag) for region in region_cols}
    lags = np.arange(DEFAULT_PLOT_LAG_START, max_lag + 1)

    for region in region_cols[:5]:
        print(f"\n{region} ACF first 10 lags:")
        print(acf_results[region][:10])

    n_plot = min(4, len(region_cols))
    panels = []

    for i in range(n_plot):
        region = region_cols[i]
        acf = acf_results[region][DEFAULT_PLOT_LAG_START : max_lag + 1]
        panels.append(
            {
                "title": f"{region} autocorrelation",
                "x": lags.tolist(),
                "xlim": [DEFAULT_PLOT_LAG_START, max_lag],
                "highlight_lags": DEFAULT_HIGHLIGHT_LAGS,
                "series": [
                    {
                        "y": acf.tolist(),
                        "label": "ACF",
                        "color": STYLE["plot"]["line_color"],
                        "scatter_color": STYLE["plot"]["scatter_color"],
                    }
                ],
            }
        )

    spec = {
        "output": str(Path(args.output)),
        "show": not args.no_show,
        "dpi": STYLE["figure"]["dpi"],
        "panels": panels,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    render_spec(spec, style=STYLE)
    print(f"Saved figure to: {output_path}")

    return acf_results


if __name__ == "__main__":
    main()