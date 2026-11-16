"""
runner_single.py
Single simulation execution and validation runner for baseline ASHRAE Guideline 36 sequences,
central system-level fault injections, and localized canonical zone-level fault injections.
"""
import os
import sys
import time
import argparse
import pandas as pd

# Ensure project root is in sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Link the EnergyPlus API path if installed at standard location
if os.path.exists(r'C:\EnergyPlusV26-1-0'):
    sys.path.insert(0, r'C:\EnergyPlusV26-1-0')

from src.core.hvac_controller import HVACController
from src.analysis.post_analysis import (
    calculate_unmet_hours,
    plot_single_simulation_validation,
    extract_yearly_metrics
)

# Define default paths relative to repository root
EPW_FILE = os.path.join('models', 'building', 'CAN_ON_Ottawa.716280_CWEC.epw')
IDF_FILE = os.path.join('models', 'building', '9_zones_API_fixed_V26-1.idf')
TEST_OUTPUT_DIR = os.path.join('output', 'single_run')


def resolve_input_path(path_arg: str, default_dir: str) -> str:
    """Resolves a filename or relative path against the repository root or default directory."""
    if os.path.exists(path_arg):
        return path_arg
    candidate = os.path.join(default_dir, path_arg)
    if os.path.exists(candidate):
        return candidate
    return path_arg


def run_single_simulation(
    epw_file=EPW_FILE,
    idf_file=IDF_FILE,
    output_dir=TEST_OUTPUT_DIR,
    fault_config=None,
    baseline_config=None,
    zone_fault_config=None
):
    """Executes a single simulation with runtime fault injection and metric extraction."""
    if baseline_config is None:
        baseline_config = {'sat_reset': True, 'economizer': True, 'fan_flow_reset': True}
    if fault_config is None:
        fault_config = {}

    os.makedirs(output_dir, exist_ok=True)

    print("Initializing HVAC Controller...")
    simController = HVACController(
        baseline_config=baseline_config,
        fault_config=fault_config,
        zone_fault_config=zone_fault_config
    )

    state = simController.api.state_manager.new_state()
    simController.api.runtime.callback_after_predictor_before_hvac_managers(state, simController.timestep_callback)  # type: ignore[arg-type]
    simController.api.runtime.callback_inside_system_iteration_loop(state, simController.hvac_iteration_callback)  # type: ignore[arg-type]
    simController.api.runtime.set_console_output_status(state, False)

    args = ['-d', output_dir, '-w', epw_file, '-x', idf_file]
    print(f"Running single simulation...")
    print(f"  • IDF Model   : {idf_file}")
    print(f"  • Weather EPW : {epw_file}")
    print(f"  • System Fault: {fault_config if fault_config else 'None (Fault-Free)'}")
    print(f"  • Zone Fault  : {zone_fault_config if zone_fault_config else 'None'}")
    print(f"  • Output Dir  : {output_dir}")

    start_time = time.perf_counter()
    try:
        simReturn = simController.api.runtime.run_energyplus(state, args)
        end_time = time.perf_counter()

        if simReturn == 0:
            print("\nSimulation completed successfully!")
            elapsed_time = end_time - start_time
            print(f"Simulation time: {elapsed_time:.2f} seconds\n")
            metrics = extract_yearly_metrics(output_dir)
            return metrics
        else:
            raise RuntimeError(f"EnergyPlus failed with exit code: {simReturn}")
    finally:
        print("Cleaning up EnergyPlus state...")
        simController.api.state_manager.delete_state(state)


def main():
    parser = argparse.ArgumentParser(
        description="Execute a single annual EnergyPlus HVAC simulation (baseline or fault injection)."
    )
    parser.add_argument(
        "--epw", type=str, default=EPW_FILE,
        help=f"Weather EPW file path or filename in models/building/ (default: {EPW_FILE})"
    )
    parser.add_argument(
        "--idf", type=str, default=IDF_FILE,
        help=f"Building IDF file path or filename in models/building/ (default: {IDF_FILE})"
    )
    parser.add_argument(
        "-o", "--output-dir", type=str, default=TEST_OUTPUT_DIR,
        help=f"Output directory for simulation results (default: {TEST_OUTPUT_DIR})"
    )
    parser.add_argument(
        "--fault", type=str, default=None,
        help="Optional central system-level fault name (e.g. stuck_damper, clg_valve_stuck_open)"
    )
    parser.add_argument(
        "--severity", type=float, default=1.0,
        help="Fault severity in [0.01, 1.00] for system or zone fault (default: 1.0)"
    )
    parser.add_argument(
        "--zone-fault", type=str, default=None,
        help="Optional zone-level fault type (stuck_vav_damper, leaky_vav_damper, stuck_closed_radiant, stuck_open_radiant)"
    )
    parser.add_argument(
        "--faulty-zone", type=str, default="CORE",
        help="Target canonical zone for zone-level fault (e.g. CORE, SOUTH, NORTH, EAST; default: CORE)"
    )
    parser.add_argument(
        "--zone-severity", type=float, default=None,
        help="Optional separate severity for the zone fault when combining system and zone faults"
    )
    parser.add_argument(
        "--occ-hours", type=float, default=12.0,
        help="Daily weekday occupied duration in hours (default: 12.0)"
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Skip generating validation plots after simulation completes"
    )

    args = parser.parse_args()

    epw_path = resolve_input_path(args.epw, os.path.join('models', 'building'))
    idf_path = resolve_input_path(args.idf, os.path.join('models', 'building'))
    if not os.path.exists(idf_path):
        idf_path = resolve_input_path(args.idf, os.path.join('models', 'building', 'archetypes'))

    baseline_cfg = {
        'sat_reset': True,
        'economizer': True,
        'fan_flow_reset': True,
        'occ_hours': args.occ_hours
    }

    faults_cfg = {}
    if args.fault:
        faults_cfg[args.fault.strip()] = float(args.severity)

    zone_fault_cfg = []
    if args.zone_fault:
        z_sev = float(args.zone_severity) if args.zone_severity is not None else float(args.severity)
        zone_fault_cfg.append({
            "fault_type": args.zone_fault.strip(),
            "faulty_zone": args.faulty_zone.strip().upper(),
            "severity": z_sev
        })

    metrics = run_single_simulation(
        epw_file=epw_path,
        idf_file=idf_path,
        output_dir=args.output_dir,
        fault_config=faults_cfg,
        baseline_config=baseline_cfg,
        zone_fault_config=zone_fault_cfg
    )

    print("Parsed Annual Metrics Summary:")
    for k, v in metrics.items():
        if isinstance(v, dict):
            print(f"  - {k}:")
            for zone_k, zone_v in v.items():
                print(f"    * {zone_k}: {zone_v:.2f}")
        else:
            print(f"  - {k}: {v:.2f}")

    print("\nCalculating manual unmet hours for cross-validation...")
    try:
        df_check = pd.read_csv(os.path.join(args.output_dir, 'eplusout.csv'))
        df_check.columns = [c.strip() for c in df_check.columns]
        my_zones = ['SOUTHWEST', 'SOUTH', 'SOUTHEAST', 'CORE', 'EAST', 'NORTHEAST', 'NORTH', 'WEST', 'NORTHWEST']
        manual_metrics = calculate_unmet_hours(
            df=df_check,
            zone_names=my_zones,
            throttling_range=0.5,
            steps_per_hour=4
        )
        print("Manually Calculated Comfort Metrics (ASHRAE 90.1 Any-Zone Logic):")
        for km, vm in manual_metrics.items():
            print(f"  - {km}: {vm:.2f} hours")
    except Exception as e:
        print(f"Error calculating manual unmet hours: {e}")
    print("-" * 50)

    if not args.no_plot:
        print("Generating full-year validation plots and energy balances...")
        plot_single_simulation_validation(args.output_dir, start_row=0, end_row=None)


if __name__ == "__main__":
    main()
