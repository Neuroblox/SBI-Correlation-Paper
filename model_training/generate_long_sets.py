# Generate a training set for a long scan length in chunks, each in its own Julia process with a
# timeout. For long scans the adaptive SDE solve occasionally hangs on a single parameter draw
# (one thread spins forever and blocks the whole run), so a stalled chunk is killed and redrawn.
#
# Usage (from project root):
#   python3 model_training/generate_long_sets.py <T> [n_sims=500000] [chunk=25000] [timeout_s=900]
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

T = int(sys.argv[1])
n_sims = int(sys.argv[2]) if len(sys.argv) > 2 else 500_000
chunk = int(sys.argv[3]) if len(sys.argv) > 3 else 25_000
timeout = int(sys.argv[4]) if len(sys.argv) > 4 else 900

tmp = Path(".tmp") / f"scaling_{T}"
tmp.mkdir(parents=True, exist_ok=True)
n_chunks = n_sims // chunk
retries = 0
for i in range(n_chunks):
    out = tmp / f"chunk_{i:03d}.json"
    while not out.exists():
        # start_new_session so that a stalled chunk can be killed together with its child processes
        proc = subprocess.Popen(["julia", "-t", "8", "model_training/generate_validation_sets.jl", "chunk",
                                 str(chunk), str(T), str(out)], stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            retries += 1
            out.unlink(missing_ok=True)
            print(f"T={T} chunk {i}: timed out, redrawing (total retries {retries})", flush=True)
    print(f"T={T} chunk {i + 1}/{n_chunks} done", flush=True)

theta, x = [], []
for i in range(n_chunks):
    d = json.loads((tmp / f"chunk_{i:03d}.json").read_text())
    theta += d["theta"]
    x += d["x"]
target = Path("Data") / f"cncr2_band2_scaling_{T}.json"
target.write_text(json.dumps({"theta": theta, "x": x}))
print(f"Saved {len(x)} simulations to {target} ({retries} chunks redrawn)", flush=True)
