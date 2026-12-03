# Inference cost per region pair (Reviewer 1 minor comment 5): time to draw posterior samples
# and decode them into latent correlations, on CPU.
# Usage (from project root):  python Processing_Scripts/benchmark_inference.py [model=scaling_730]
import json
import platform
import sys
import time

import numpy as np
import torch

from validation_utils import RESULTS_DIR, load_dataset, load_model

model_name = sys.argv[1] if len(sys.argv) > 1 else "scaling_730"
_, summary_stats, _, _ = load_dataset("scaling_test_730")
decoder, posterior = load_model(model_name)
x = torch.tensor(summary_stats[:300], dtype=torch.float32)
report = {"model": model_name, "machine": platform.processor() or platform.machine(), "torch_threads": torch.get_num_threads()}
with torch.no_grad():
    for n_samples in (1000, 2000, 10000):
        times = []
        for i in range(len(x)):
            start = time.perf_counter()
            theta = posterior.sample((n_samples,), x=x[i], show_progress_bars=False)
            torch.tanh(decoder(theta).squeeze(-1))
            times.append(time.perf_counter() - start)
        times = np.array(times[20:]) * 1000                      # discard warm-up
        report[f"ms_per_pair_{n_samples}_samples"] = {"median": float(np.median(times)), "p95": float(np.percentile(times, 95))}
        print(n_samples, report[f"ms_per_pair_{n_samples}_samples"], flush=True)
text = json.dumps(report, indent=2)
print(text)
(RESULTS_DIR / "benchmark_inference.json").write_text(text + "\n")
