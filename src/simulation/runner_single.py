"""
runner_single.py
Validation script to test a single fault scenario and generate diagnostic plots.
"""
import os
import sys
import pandas as pd
import time

# Link the EnergyPlus API path if installed at standard location
if os.path.exists(r'C:\EnergyPlusV26-1-0'):
    sys.path.insert(0, r'C:\EnergyPlusV26-1-0')

from src.core.hvac_controller import HVACController
from src.analysis.post_analysis import calculate_unmet_hours, plot_single_simulation_validation, extract_yearly_metrics

# Define paths relative to repository root
EPW_FILE = os.path.join('models', 'building', 'CAN_ON_Ottawa.716280_CWEC.epw')
IDF_FILE = os.path.join('models', 'building', '9_zones_API_fixed_V26-1.idf')
TEST_OUTPUT_DIR = os.path.join('output')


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
        baseline_config = {'sat_reset': True, 'economizer': True}
    if fault_config is None:
        fault_config = {}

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
    print(f"Running single validation simulation... Output saving to: {output_dir}")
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
    # 1. Setup configurations
    baseline_cfg = {'sat_reset': True, 'economizer': True}
    faults_cfg = {}
    zone_fault_cfg = {}
    # Example zone fault configuration:
    # zone_fault_cfg = {
    #     "fault_type": "stuck_vav_damper",
    #     "faulty_zone": "CORE",
    #     "severity": 0.50
    # }

    print("Initializing HVAC Controller...")
    simController = HVACController(
        baseline_config=baseline_cfg,
        fault_config=faults_cfg,
        zone_fault_config=zone_fault_cfg
    )

    # 2. Initialize API State
    state = simController.api.state_manager.new_state()

    # Register callback hooks
    simController.api.runtime.callback_after_predictor_before_hvac_managers(state, simController.timestep_callback)  # type: ignore[arg-type]
    simController.api.runtime.callback_inside_system_iteration_loop(state, simController.hvac_iteration_callback)  # type: ignore[arg-type]
    # Enable Quiet Mode (Mute stdout and stderr)
    simController.api.runtime.set_console_output_status(state, False)

    args: list[str | bytes] = ['-d', TEST_OUTPUT_DIR, '-w', EPW_FILE, '-x', IDF_FILE]

    print(f"Running single validation simulation... Output saving to: {TEST_OUTPUT_DIR}")
    start_time = time.perf_counter()
    try:
        simReturn = simController.api.runtime.run_energyplus(state, args)
        end_time = time.perf_counter()

        if simReturn == 0:
            print("\nSimulation completed successfully!")
            elapsed_time = end_time - start_time
            print(f"Simulation time: {elapsed_time:.2f} seconds\n")
            
            # 3. Extract annual metrics check
            print("Testing annual metrics parsing...")
            metrics = extract_yearly_metrics(TEST_OUTPUT_DIR)
            print("Parsed Annual Metrics Summary:")
            for k, v in metrics.items():
                if isinstance(v, dict):
                    print(f"  - {k}:")
                    for zone_k, zone_v in v.items():
                        print(f"    * {zone_k}: {zone_v:.2f}")
                else:
                    print(f"  - {k}: {v:.2f}")

            # Cross-Validate with Manual Unmet Hours
            print("\nCalculating manual unmet hours for cross-validation...")
            try:
                df_check = pd.read_csv(os.path.join(TEST_OUTPUT_DIR, 'eplusout.csv'))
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

            # 4. Generate annual time-series and method verification charts
            print("Generating full-year validation plots and energy balances...")
            plot_single_simulation_validation(TEST_OUTPUT_DIR, start_row=0, end_row=None)
            
        else:
            print(f"EnergyPlus failed with exit code: {simReturn}")
    finally:
        print("Cleaning up EnergyPlus state...")
        simController.api.state_manager.delete_state(state)
        print("State successfully deleted.")


if __name__ == "__main__":
    main()
