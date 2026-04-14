# Run in branesta environment
# Simple pipeline runner - activates conda env and runs surrogate then SBI training

import subprocess
import sys
import os

print("Running SBI Training Pipeline...")

# Define the model name once here for both phase scripts.
MODEL_NAME = "exponential_ic_811"

# Set up conda environment activation command
def run_with_conda(script_name, env_name="branesta_probe", model_name=MODEL_NAME):
    """Run a Python script with conda environment activated"""
    cmd = f"conda run -n {env_name} python {script_name}"
    env = os.environ.copy()
    env["MODEL_NAME"] = model_name
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env)

print(f"Using model_name: {MODEL_NAME}")

# Run Phase 1: Surrogate Network Training
print("\n🔥 Running Phase 1: Surrogate Network Training...")
result1 = run_with_conda("model_training/surrogate_network_training.py")

if result1.returncode != 0:
    print("❌ Phase 1 failed!")
    if result1.stdout:
        print("\n--- Phase 1 stdout ---")
        print(result1.stdout)
    if result1.stderr:
        print("\n--- Phase 1 stderr ---")
        print(result1.stderr)
    sys.exit(1)

print("✅ Phase 1 completed successfully!")
phase1_output = f"Models/net_full_cncr2_band2_{MODEL_NAME}.pth"
if os.path.exists(phase1_output):
    print(f"📦 Phase 1 output: {phase1_output}")
else:
    print(f"⚠️ Phase 1 expected output not found: {phase1_output}")

# Run Phase 2: SBI Posterior Training
print("\n🔥 Running Phase 2: SBI Posterior Training...")
result2 = run_with_conda("model_training/sbi_posterior_training.py")

if result2.returncode != 0:
    print("❌ Phase 2 failed!")
    if result2.stdout:
        print("\n--- Phase 2 stdout ---")
        print(result2.stdout)
    if result2.stderr:
        print("\n--- Phase 2 stderr ---")
        print(result2.stderr)
    sys.exit(1)

print("✅ Phase 2 completed successfully!")
phase2_output = f"Models/posterior_cncr2_band2_{MODEL_NAME}.pt"
if os.path.exists(phase2_output):
    print(f"📦 Phase 2 output: {phase2_output}")
else:
    print(f"⚠️ Phase 2 expected output not found: {phase2_output}")
print("\n🎉 Full pipeline completed!")
