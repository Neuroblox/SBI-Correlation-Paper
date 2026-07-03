# Plotting scripts

This folder contains the scripts used to generate the autocorrelation figures in the paper. The plotting happens in Python through [acf_plotting.py](acf_plotting.py), which owns the plot defaults directly.

## What each script does

- [plot_autocorrelation.jl](plot_autocorrelation.jl) simulates a bandpassed time series from a sampled parameter row, writes the autocorrelations to a JSON spec file, and calls the Python renderer.
- [plot_bipolar_dmn_acf.py](plot_bipolar_dmn_acf.py) loads a random bipolar DMN CSV file, computes autocorrelation for the first few regions, and renders the figure through the same Python module.

## Prerequisites

- Julia installed for the Julia plot.
- Python 3 with `numpy`, `pandas`, and `matplotlib` for the Python plot.
- The repo root as the working directory is the simplest way to run both scripts.

## Generate the Julia autocorrelation figure

Run from the project root:

```bash
julia Processing_Scripts/plot_autocorrelation.jl 1
```

The optional integer argument selects the theta row from [Data/cncr2_band2_exponential_ic_700.json](../Data/cncr2_band2_exponential_ic_700.json). If omitted, the script uses row `1`.

Output:

- [Figures/autocorrelation_cncr2_band2_exponential_ic_700.png](../Figures/autocorrelation_cncr2_band2_exponential_ic_700.png)

## Generate the bipolar DMN autocorrelation figure

Run from the project root:

```bash
python Processing_Scripts/plot_bipolar_dmn_acf.py
```

By default, the script searches:

- `--data-dir /shared/datasets/private/bipolar/derivatives/DMN_resting`
- `--file-pattern "*_DMN_only.csv"`

Common useful flags:

- `--seed <int>` for reproducible file selection.
- `--max-lag <int>` to change the plotted lag range.
- `--output <path>` to write the figure somewhere else.
- `--no-show` to save without opening a window.

Output:

- [Figures/bipolar_dmn_acf.png](../Figures/bipolar_dmn_acf.png)

## Plot both figures

If you want to regenerate both figures in one session, run these from the project root:

```bash
julia Processing_Scripts/plot_autocorrelation.jl 1
python Processing_Scripts/plot_bipolar_dmn_acf.py --no-show
```

That will update:

- [Figures/autocorrelation_cncr2_band2_exponential_ic_700.png](../Figures/autocorrelation_cncr2_band2_exponential_ic_700.png)
- [Figures/bipolar_dmn_acf.png](../Figures/bipolar_dmn_acf.png)

If you want a single command, you can wrap those two lines in a small shell script or task later.

## Shared renderer

Both scripts now route through [acf_plotting.py](acf_plotting.py). If you want to change the plot format, edit that file rather than changing the individual scripts.

The Julia script also saves its spec as [Figures/autocorrelation_cncr2_band2_exponential_ic_700.json](../Figures/autocorrelation_cncr2_band2_exponential_ic_700.json), which is what the Python renderer consumes.

## Shared plot defaults

The plotting appearance is centralized in [acf_plotting.py](acf_plotting.py). If you want to change the look of both figures, edit that file first rather than changing the individual scripts separately.
