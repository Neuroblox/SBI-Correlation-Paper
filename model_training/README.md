# SBI data generation and training

This folder contains the two-step workflow:

1. Generate training data with Julia.
2. Train the surrogate + SBI posterior with Python.

## Scripts

- Data generation: `model_training/Noisy_coupled_cor_training.jl`
- Training pipeline: `model_training/full_pipeline_sbi_training.py`
- Phase 1 (surrogate): `model_training/surrogate_network_training.py`
- Phase 2 (SBI): `model_training/sbi_posterior_training.py`

## Prerequisites

### Julia side (data generation)
- Julia installed.
- Packages used by generation script (at least): `Distributions`, `DSP`, `Plots`.

### Python side (training)
- Conda env expected by pipeline: `branesta_probe`.
- Python packages used by training scripts include: `torch`, `numpy`, `matplotlib`, `sbi`.

## 1) Generate dataset (Julia)

Run from project root:

```bash
julia model_training/Noisy_coupled_cor_training.jl
```

### Important: output path + name must match training expectations

The training scripts load:

- `Data/cncr2_band2_<model_name>.json`

where `<model_name>` is controlled by `MODEL_NAME` in `full_pipeline_sbi_training.py` (currently `exponential_ic_700`).

So your generated file must be:

- `Data/cncr2_band2_exponential_ic_700.json` (for current default)

If needed, update the bottom of `Noisy_coupled_cor_training.jl` so `process_and_save(...)` writes into `Data/` with the matching filename.

## 2) Train surrogate + SBI (Python)

Run from project root:

```bash
python model_training/full_pipeline_sbi_training.py exponential_ic_1400
```

To run the pipeline for a specific model, pass the model name as a positional argument:

```bash
python model_training/full_pipeline_sbi_training.py exponential_ic_700
```

If you omit the argument, the script uses the default `MODEL_NAME` defined in `full_pipeline_sbi_training.py`.

What this does:
- Runs phase 1 surrogate training.
- Runs phase 2 SBI posterior training.
- Passes `MODEL_NAME` to both scripts.

## Outputs

With `MODEL_NAME = "exponential_ic_700"`, outputs are:

- Surrogate model:
  - `Models/net_full_cncr2_band2_exponential_ic_700.pth`
- SBI posterior:
  - `Models/posterior_cncr2_band2_exponential_ic_700.pt`

The pipeline also prints these output paths and warns if expected files are missing.

## Changing the model variant

Edit in `full_pipeline_sbi_training.py`:

- `MODEL_NAME = "..."`

Then ensure the input dataset exists as:

- `Data/cncr2_band2_<MODEL_NAME>.json`

Outputs will automatically use the same `<MODEL_NAME>` suffix.

## Quick sanity checklist

- Dataset file exists in `Data/` and matches `MODEL_NAME`.
- `branesta_probe` env exists and has required Python packages.
- Output folder `Models/` exists (or is writable).
