#!/bin/zsh
# Waits for the extended-statistics training set, then trains all ablation posteriors in parallel.
PY=${PY:-/Users/hstrey/anaconda3/envs/sbi_env2/bin/python}
T=${1:-730}
f=Data/cncr2_band2_ablation_${T}.json
while [[ ! -f $f || $(( $(date +%s) - $(stat -f %m $f) )) -lt 60 ]]; do /bin/sleep 20; done
for v in paper lag1 short morelags lagcc all; do
  OMP_NUM_THREADS=1 nohup $PY -u model_training/train_summary_ablation.py $v $T > logs/ablation_${T}_$v.log 2>&1 &
done
wait
