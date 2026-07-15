# Plotting scripts

This folder contains processing and plotting scripts used to generate the autocorrelation figures and toy SBI outputs in the paper.

## What each script does

- [acf_plotting.py](acf_plotting.py) shared plotting module and JSON-spec renderer used by multiple scripts.
- [plot_autocorrelation.jl](plot_autocorrelation.jl) simulates four bandpassed time series from selected theta rows, writes an autocorrelation JSON spec, and calls the Python renderer.
- [plot_bipolar_dmn_acf.py](plot_bipolar_dmn_acf.py) loads a random bipolar DMN CSV file, computes autocorrelation for up to the first four regions, and renders the figure through the shared Python module.
- [generate_acf_lag_samples.jl](generate_acf_lag_samples.jl) runs many simulations, collects autocorrelation samples for lags `1:60`, and writes a lag-sample JSON file.
- [plot_acf_lag_density.py](plot_acf_lag_density.py) compares lag-value distributions between one patient CSV and the Julia-generated simulation lag samples.
- [Process_toy.py](Process_toy.py) runs the trained surrogate + posterior pipeline on a random subset of the training dataset and writes toy SBI outputs to `Data/`.

## Prerequisites

- Julia with packages used by the scripts (`JSON3`, `DSP`, `StatsBase`, `Random`).
- Python 3 with `numpy`, `pandas`, `matplotlib`, and `scipy` for the processing/plotting scripts.
- For [Process_toy.py](Process_toy.py): `torch` and `sbi` are also required.
- Running from the repo root is the simplest approach.

## Generate the Julia autocorrelation figure

Run from the project root:

```bash
julia Processing_Scripts/plot_autocorrelation.jl 1 2 3 4
```

The script accepts either:

- no arguments (defaults to theta rows `1 2 3 4`), or
- exactly 4 integer theta indices.

The source theta table is [Data/cncr2_band2_exponential_ic_700.json](../Data/cncr2_band2_exponential_ic_700.json).

Output:

- [Figures/autocorrelation_cncr2_band2_exponential_ic_700.png](../Figures/autocorrelation_cncr2_band2_exponential_ic_700.png)
- [Figures/autocorrelation_cncr2_band2_exponential_ic_700.json](../Figures/autocorrelation_cncr2_band2_exponential_ic_700.json)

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

## Generate simulation lag samples

This script runs the Julia simulation 100 times using 100 distinct theta rows and records the autocorrelation values at the highlighted lags.

Run from the project root:

```bash
julia Processing_Scripts/generate_acf_lag_samples.jl 1
```

The optional integer argument is a random seed used to pick the 100 theta rows. If omitted, the script uses seed `1`.

Output:

- [Figures/acf_lag_samples_cncr2_band2_exponential_ic_700.json](../Figures/acf_lag_samples_cncr2_band2_exponential_ic_700.json)

## Plot lag densities for a patient and the simulation

Use this when you want the distribution of autocorrelation values at the highlighted lags for one specific patient, compared with the same lag values from the Julia-generated simulation lag samples.

Run from the project root:

```bash
python Processing_Scripts/plot_acf_lag_density.py --patient-csv /path/to/patient.csv
```

If that path does not exist, the script falls back to picking a random patient file from the default DMN folder.

If you want it to pick a random patient file from the DMN folder instead, omit `--patient-csv` and use:

```bash
 python Processing_Scripts/plot_acf_lag_density.py --seed 42
```

That uses the same default search path and pattern as [plot_bipolar_dmn_acf.py](plot_bipolar_dmn_acf.py):

- `--patient-dir /shared/datasets/private/bipolar/derivatives/DMN_resting`
- `--patient-pattern "*_DMN_only.csv"`

By default, the script reads the Julia-generated simulation lag samples from:

- [Figures/acf_lag_samples_cncr2_band2_exponential_ic_700.json](../Figures/acf_lag_samples_cncr2_band2_exponential_ic_700.json)

Common useful flags:

- `--patient-csv <path>` to use one specific patient CSV.
- `--patient-dir <dir>` and `--patient-pattern <glob>` to select a random patient file.
- `--seed <int>` to make the random selection reproducible.
- `--simulation-samples <path>` to use a different Julia-generated lag sample file.
- `--highlight-lags 1 5 10` to change the lag values being histogrammed.
- `--max-lag <int>` to limit the patient-side autocorrelation computation.
- `--output <path>` to write the figure somewhere else.
- `--no-show` to save without opening a window.

Output:

- [Figures/acf_lag_density.png](../Figures/acf_lag_density.png)

## Generate toy SBI outputs

Run from the project root:

```bash
python Processing_Scripts/Process_toy.py
```

This script loads:

- [Data/cncr2_band2_exponential_ic.json](../Data/cncr2_band2_exponential_ic.json)
- [Models/net_full_cncr2_band2_exponential_ic.pth](../Models/net_full_cncr2_band2_exponential_ic.pth)
- [Models/posterior_cncr2_band2_exponential_ic.pt](../Models/posterior_cncr2_band2_exponential_ic.pt)

and writes:

- [Data/toy_sbi_results.npy](../Data/toy_sbi_results.npy)
- [Data/random_indices.npy](../Data/random_indices.npy)

## Plot both figures

If you want to regenerate both figures in one session, run these from the project root:

```bash
julia Processing_Scripts/plot_autocorrelation.jl 1 2 3 4
python Processing_Scripts/plot_bipolar_dmn_acf.py --no-show
```

That will update:

- [Figures/autocorrelation_cncr2_band2_exponential_ic_700.png](../Figures/autocorrelation_cncr2_band2_exponential_ic_700.png)
- [Figures/bipolar_dmn_acf.png](../Figures/bipolar_dmn_acf.png)

If you want a single command, you can wrap those two lines in a small shell script or task later.

## Shared renderer

Both scripts now route through [acf_plotting.py](acf_plotting.py). If you want to change the plot format, edit that file rather than changing the individual scripts.

The autocorrelation plot Julia script still saves its spec as [Figures/autocorrelation_cncr2_band2_exponential_ic_700.json](../Figures/autocorrelation_cncr2_band2_exponential_ic_700.json), which is what the Python renderer consumes.

## Shared plot defaults

The plotting appearance is centralized in [acf_plotting.py](acf_plotting.py). If you want to change the look of both figures, edit that file first rather than changing the individual scripts separately.
