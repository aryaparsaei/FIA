"""
test_single.py
Validation script to test a single fault scenario and generate diagnostic plots.
"""
import os
import sys
import pandas as pd
from contextlib import contextmanager
import time

# Link the EnergyPlus API path
sys.path.insert(0, r'C:\EnergyPlusV26-1-0') 

from src.hvac_controller import HVACController
from src.post_analysis import calculate_unmet_hours, plot_single_simulation_validation, extract_yearly_metrics

# Define paths
EPW_FILE = os.path.join('models', 'ON_OTTAWA-INTL-ONT_716280_19.epw')
# IDF_FILE = os.path.join('models', '9_zones_API_fixed.idf')
IDF_FILE = os.path.join('models', '9_zones_API_fixed - copy.idf')
TEST_OUTPUT_DIR = os.path.join('output')

# 1. Setup configurations
baseline_cfg = {'sat_reset': True, 'economizer': True}
faults_cfg = {}
#faults_cfg = {"always_on": 1.0}
  # Test the always_on fault first

print("Initializing HVAC Controller...")
simController = HVACController(baseline_config=baseline_cfg, fault_config=faults_cfg)

# 2. Initialize API State
state = simController.api.state_manager.new_state()

# Register callback hook
simController.api.runtime.callback_after_predictor_before_hvac_managers(state, simController.timestep_callback)
# Enable Quiet Mode (Mute stdout and stderr)
simController.api.runtime.set_console_output_status(state, False)

args = ['-d', TEST_OUTPUT_DIR, '-w', EPW_FILE, '-x', IDF_FILE]

print(f"Running single validation simulation... Output saving to: {TEST_OUTPUT_DIR}")
# Start the high-precision processing clock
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
        # --- NEW: Cross-Validate with Manual Unmet Hours ---
        print("\nCalculating manual unmet hours for cross-validation...")
        
        try:
            # Load the newly created output file
            df_check = pd.read_csv(os.path.join(TEST_OUTPUT_DIR, 'eplusout.csv'))
            df_check.columns = [c.strip() for c in df_check.columns]
            
            # Extract standard zone list prefixes from your controller layout
            my_zones = ['SOUTHWEST', 'SOUTH', 'SOUTHEAST', 'CORE', 'EAST', 'NORTHEAST', 'NORTH', 'WEST', 'NORTHWEST']
            
            # Assuming standard 1 timestep per hour for this check. 
            # If running 15-min intervals, change steps_per_hour to 4.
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
        # Passing end_row=None tells the updated function to process the entire annual dataset
        plot_single_simulation_validation(TEST_OUTPUT_DIR, start_row=0, end_row=None)
        
    else:
        print(f"EnergyPlus failed with exit code: {simReturn}")
finally:
    print("Cleaning up EnergyPlus state...")
    simController.api.state_manager.delete_state(state)
    print("State successfully deleted.")