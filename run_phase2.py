"""
run_phase2.py
Master Orchestrator for Phase 2: Multimodal Satellite Image Understanding and Change Detection.

Pipeline Steps:
  1. Generate Multispectral Visual Assets (RGB, CIR, NDVI, Comparison plates)
  2. Inspect Host Hardware & CPU Resources (Safe memory verification)
  3. Run Gemini 3.1 Pro Multimodal Analysis
  4. Run Qwen3-VL-8B Multimodal Analysis
  5. Run Comparative Model Evaluation & Ground Truth Semantic Alignment
  6. Generate Standalone HTML Reports & Master Index

Usage:
  python run_phase2.py                      # Runs complete Phase 2 pipeline
  python run_phase2.py --dry-run            # Uses mock reference responses for validation
  python run_phase2.py --api-key <KEY>      # Passes specific Gemini API key
  python run_phase2.py --step <1-6>         # Runs a single step
"""

import sys
import time
import argparse
import datetime
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"

PHASE2_STEPS = [
    (1, "Generate Multispectral Visual Assets", "scripts/generate_phase2_visuals.py"),
    (2, "Host Hardware & CPU Resource Check", "qwen_satellite_analysis.py", ["--check-hardware"]),
    (3, "Gemini 3.1 Pro Multimodal Analysis", "gemini_satellite_analysis.py", ["--all-pairs"]),
    (4, "Qwen3-VL-8B Multimodal Analysis", "qwen_satellite_analysis.py", ["--all-pairs"]),
    (5, "Model Comparison & Semantic Transition Evaluation", "compare_model_outputs.py", ["--all-pairs"]),
    (6, "Generate HTML Reports & Index", "scripts/generate_html_reports.py"),
]


def run_command_step(step_num: int, title: str, script: str, extra_args: list = None) -> bool:
    print(f"\n{'=' * 70}")
    print(f"  PHASE 2 - STEP {step_num}: {title}")
    print(f"  Script: {script} {' '.join(extra_args or [])}")
    print(f"  Started: {datetime.datetime.now().isoformat()}")
    print(f"{'=' * 70}")

    cmd = [sys.executable, str(ROOT / script)]
    if extra_args:
        cmd.extend(extra_args)

    t0 = time.time()
    ret = subprocess.run(cmd, cwd=str(ROOT))
    elapsed = time.time() - t0

    if ret.returncode == 0:
        print(f"\n  ✓ Step {step_num} finished successfully in {elapsed:.1f}s")
        return True
    else:
        print(f"\n  ✗ Step {step_num} exited with code {ret.returncode} after {elapsed:.1f}s")
        return False


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Master Pipeline Orchestrator")
    parser.add_argument("--step", type=int, default=None, help="Run single step (1-6)")
    parser.add_argument("--dry-run", action="store_true", help="Run with mock responses for offline validation")
    parser.add_argument("--api-key", type=str, default=None, help="Gemini API Key")
    args = parser.parse_args()

    print("=" * 70)
    print("  PipelineROW — Phase 2: Multimodal Satellite Image Understanding")
    print(f"  Host Architecture: CPU Only | Started: {datetime.datetime.now().isoformat()}")
    if args.dry_run:
        print("  MODE: DRY-RUN / OFFLINE REFERENCE VALIDATION")
    print("=" * 70)

    # Prepare step arguments
    steps = []
    for num, title, script, *rest in PHASE2_STEPS:
        extra = rest[0].copy() if rest else []
        if args.dry_run:
            if "gemini" in script or "qwen" in script:
                if "--check-hardware" not in extra:
                    extra.append("--mock")
        if args.api_key and "gemini" in script:
            extra.extend(["--api-key", args.api_key])
        steps.append((num, title, script, extra))

    if args.step:
        matching = [s for s in steps if s[0] == args.step]
        if not matching:
            print(f"ERROR: Step {args.step} not found. Valid steps: 1-6.")
            sys.exit(1)
        run_command_step(*matching[0])
    else:
        results = {}
        for num, title, script, extra in steps:
            success = run_command_step(num, title, script, extra)
            results[num] = success

        print(f"\n{'=' * 70}")
        print("  PHASE 2 SUMMARY")
        print(f"{'=' * 70}")
        for num, title, _, _ in steps:
            status = "✓ PASSED" if results.get(num) else "✗ ATTENTION"
            print(f"  Step {num}: {title:52} [{status}]")
        print(f"{'=' * 70}")
        print(f"  Outputs directory: {ROOT / 'outputs' / 'phase2'}")
        print(f"  HTML Reports Index: {ROOT / 'outputs' / 'phase2' / 'index.html'}")


if __name__ == "__main__":
    main()

