# Run in branesta environment
# Simple pipeline runner - activates conda env and runs surrogate then SBI training

import argparse
import os
import subprocess
import sys

print("Running SBI Training Pipeline...", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run surrogate training followed by SBI posterior training."
    )
    parser.add_argument(
        "model_name",
        nargs="?",
        default="exponential_ic_700",
        help="Model name suffix used for training inputs and outputs.",
    )
    return parser.parse_args()


ARGS = parse_args()

# Define the model name once here for both phase scripts.
MODEL_NAME = ARGS.model_name

# Set up conda environment activation command
def run_with_conda(script_name, env_name="branesta_probe", model_name=MODEL_NAME):
    """Run a Python script with conda environment activated"""
    cmd = f"conda run --no-capture-output -n {env_name} python -u {script_name}"
    env = os.environ.copy()
    env["MODEL_NAME"] = model_name
    env["PYTHONUNBUFFERED"] = "1"

    process = subprocess.Popen(
        cmd,
        shell=True,
        text=True,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
    )

    assert process.stdout is not None
    streamed_output = []
    for line in process.stdout:
        streamed_output.append(line)
        print(line, end="", flush=True)

    returncode = process.wait()
    return subprocess.CompletedProcess(cmd, returncode, stdout="".join(streamed_output), stderr=None)

print(f"Using model_name: {MODEL_NAME}", flush=True)

# Run Phase 1: Surrogate Network Training
print("\nRunning Phase 1: Surrogate Network Training...", flush=True)
result1 = run_with_conda("model_training/surrogate_network_training.py")

if result1.returncode != 0:
    print("Phase 1 failed!", flush=True)
    if result1.stdout:
        print("\n--- Phase 1 stdout ---", flush=True)
        print(result1.stdout)
    if result1.stderr:
        print("\n--- Phase 1 stderr ---", flush=True)
        print(result1.stderr)
    sys.exit(1)

print("Phase 1 completed successfully!", flush=True)
phase1_output = f"Models/net_full_cncr2_band2_{MODEL_NAME}.pth"
if os.path.exists(phase1_output):
    print(f"Phase 1 output: {phase1_output}", flush=True)
else:
    print(f"Phase 1 expected output not found: {phase1_output}", flush=True)

# Run Phase 2: SBI Posterior Training
print("\nRunning Phase 2: SBI Posterior Training...", flush=True)
result2 = run_with_conda("model_training/sbi_posterior_training.py")

if result2.returncode != 0:
    print("Phase 2 failed!", flush=True)
    if result2.stdout:
        print("\n--- Phase 2 stdout ---", flush=True)
        print(result2.stdout)
    if result2.stderr:
        print("\n--- Phase 2 stderr ---", flush=True)
        print(result2.stderr)
    sys.exit(1)

print("Phase 2 completed successfully!", flush=True)
phase2_output = f"Models/posterior_cncr2_band2_{MODEL_NAME}.pt"
if os.path.exists(phase2_output):
    print(f"Phase 2 output: {phase2_output}", flush=True)
else:
    print(f"Phase 2 expected output not found: {phase2_output}", flush=True)
print("\nFull pipeline completed!", flush=True)
