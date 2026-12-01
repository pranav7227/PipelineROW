"""
run_phase1.py – Master runner for Phase 1 of the PipelineROW project.

Runs scripts 00 through 04 in sequence and collects their outputs.
Can also run a single step with:
    python run_phase1.py --step 01

Usage:
    python run_phase1.py            # run all steps
    python run_phase1.py --step 00  # download only
    python run_phase1.py --step 01  # visualise only (requires step 00)
    python run_phase1.py --step 02  # pairs only
    python run_phase1.py --step 03  # preprocess only
    python run_phase1.py --step 04  # seasonal only
"""

import sys
import time
import argparse
import datetime
import subprocess
from pathlib import Path

ROOT    = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"

STEPS = [
    ("00", "Download & Inspect DynamicEarthNet",        "00_download_dynamicearthnet.py"),
    ("01", "Visualise Imagery (bands / composites)",     "01_inspect_visualise.py"),
    ("02", "Select Before-After Pairs",                  "02_before_after_pairs.py"),
    ("03", "Preprocess & Align + Generate Tiles",        "03_preprocess_align.py"),
    ("04", "Seasonal & Environmental Context Analysis",  "04_seasonal_analysis.py"),
]


def run_step(step_id: str, description: str, script: str) -> bool:
    script_path = SCRIPTS / script
    if not script_path.exists():
        print(f"  ✗ Script not found: {script_path}")
        return False

    print(f"\n{'=' * 60}")
    print(f"  STEP {step_id}: {description}")
    print(f"  Script: {script}")
    print(f"  Started: {datetime.datetime.now().isoformat()}")
    print(f"{'=' * 60}")

    t0  = time.time()
    ret = subprocess.run([sys.executable, str(script_path)], cwd=str(ROOT))
    elapsed = time.time() - t0

    if ret.returncode == 0:
        print(f"\n  ✓ Step {step_id} completed in {elapsed:.1f}s")
        return True
    else:
        print(f"\n  ✗ Step {step_id} FAILED (exit code {ret.returncode}) after {elapsed:.1f}s")
        return False


def main():
    parser = argparse.ArgumentParser(description="Phase 1 runner")
    parser.add_argument("--step", default=None,
                        help="Run a single step (00–04). Omit to run all.")
    args = parser.parse_args()

    print("=" * 60)
    print("  PipelineROW — Phase 1: DynamicEarthNet Preparation")
    print(f"  Started: {datetime.datetime.now().isoformat()}")
    print("=" * 60)

    if args.step:
        matching = [(s, d, sc) for s, d, sc in STEPS if s == args.step]
        if not matching:
            print(f"ERROR: Unknown step '{args.step}'. Valid: 00-04")
            sys.exit(1)
        success = run_step(*matching[0])
    else:
        results = {}
        for step_id, description, script in STEPS:
            success = run_step(step_id, description, script)
            results[step_id] = success
            if not success:
                print(f"\n  Stopping at step {step_id} due to failure.")
                break

        print(f"\n{'=' * 60}")
        print("  SUMMARY")
        print(f"{'=' * 60}")
        for s, d, _ in STEPS:
            if s in results:
                icon = "✓" if results[s] else "✗"
                print(f"  {icon} Step {s}: {d}")

    print(f"\nFinished: {datetime.datetime.now().isoformat()}")


if __name__ == "__main__":
    main()

