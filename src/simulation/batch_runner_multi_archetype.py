"""
batch_runner_multi_archetype.py
Unified Command-Line Interface (CLI) for Multi-Archetype Batch Simulation Execution.
Supports:
  1. Micro-batch verification testing (--test-mode): 2 archetypes, 40 scenarios (system, zone, combined).
  2. Full decoupled parallel dataset generation (system-level + canonical zone-level faults).
  3. Legacy system-only parallel generation (--system-only).
"""

import os
import sys
import argparse
import multiprocessing as mp

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Link EnergyPlus API path
if os.path.exists(r'C:\EnergyPlusV26-1-0'):
    sys.path.insert(0, r'C:\EnergyPlusV26-1-0')

from src.simulation.generator_multi_archetype import (
    run_decoupled_batch_simulation,
    run_multi_archetype_dataset_generation,
    DEFAULT_CSV_NAME
)


def main():
    mp.freeze_support()

    parser = argparse.ArgumentParser(
        description="Unified Multi-Archetype Batch Simulation Runner for HVAC Fault Impact Analysis"
    )
    parser.add_argument(
        "--test-mode", action="store_true",
        help="Execute micro-batch test run: exactly 2 archetypes, 40 scenarios mixing system-only, "
             "zone-only, and combined faults, outputting to test_micro_batch_zone.csv"
    )
    parser.add_argument(
        "-a", "--num-archetypes", type=int, default=30,
        help="Number of continuous building archetypes to sample (default: 30; forced to 2 in test-mode)"
    )
    parser.add_argument(
        "-w", "--max-workers", type=int, default=None,
        help="Maximum CPU worker cores (default: total cores - 2)"
    )
    parser.add_argument(
        "-o", "--output-csv", type=str, default=None,
        help="Output CSV filename inside output_sim_data/ directory (default: test_micro_batch_zone.csv in test-mode, "
             "multi_archetype_outputs_final.csv in full mode)"
    )
    parser.add_argument(
        "--system-only", action="store_true",
        help="Execute legacy system-level only batch simulation (bypassing zone-level faults)"
    )
    parser.add_argument(
        "--force-resize", action="store_true",
        help="Force re-generating and autosizing all archetype IDF files even if already cached"
    )
    parser.add_argument(
        "--no-resume", action="store_true",
        help="Do not resume from existing CSV checkpoint; start fresh from run 0"
    )

    args = parser.parse_args()

    # Determine default output CSV name
    output_csv = args.output_csv
    if output_csv is None:
        if args.test_mode:
            output_csv = "test_micro_batch_zone.csv"
        else:
            output_csv = DEFAULT_CSV_NAME

    if args.system_only:
        print("[MODE] Launching System-Only Batch Simulation Pipeline...")
        run_multi_archetype_dataset_generation(
            num_archetypes=args.num_archetypes,
            max_workers=args.max_workers,
            output_csv_name=output_csv,
            resume=not args.no_resume,
            force_resize=args.force_resize
        )
    else:
        print(f"[MODE] Launching Decoupled Batch Simulation Pipeline (test_mode={args.test_mode})...")
        run_decoupled_batch_simulation(
            num_archetypes=args.num_archetypes,
            max_workers=args.max_workers,
            test_mode=args.test_mode,
            output_csv_name=output_csv,
            resume=not args.no_resume,
            force_resize=args.force_resize
        )


if __name__ == "__main__":
    main()
