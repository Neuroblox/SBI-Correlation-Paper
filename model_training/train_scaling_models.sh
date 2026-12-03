#!/bin/zsh
# Trains the surrogate (decoder) and the NPE posterior for every scan length used in the
# 1/sqrt(n) scaling validation, re-using the unmodified paper training scripts.
# Usage (from project root): model_training/train_scaling_models.sh 91 182 365 730 1460 2920 5840
PY=${PY:-/Users/hstrey/anaconda3/envs/sbi_env2/bin/python}
export MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
for T in "$@"; do
  # wait until the generator has finished writing this length
  F=Data/cncr2_band2_scaling_${T}.json
  while [[ ! -f $F || $(( $(date +%s) - $(stat -f %m $F) )) -lt 90 ]]; do sleep 20; done
  MODEL_NAME=scaling_${T} $PY -u model_training/surrogate_network_training.py > logs/surrogate_${T}.log 2>&1 &
  MODEL_NAME=scaling_${T} $PY -u model_training/sbi_posterior_training.py > logs/sbi_${T}.log 2>&1 &
done
wait
echo "all training finished"
