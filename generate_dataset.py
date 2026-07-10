"""
generate_dataset.py
Sequential simulation driver for Fault Impact Analysis (FIA).
Runs selected fault scenarios one by one and compiles annual aggregated metrics.
"""

import os
import sys
import shutil
import pandas as pd

# Link the EnergyPlus API path
sys.path.insert(0, r'C:\EnergyPlusV26-1-0') 

from src.hvac_controller import HVACController
from src.post_analysis import extract_yearly_metrics, plot_single_simulation_validation

# --- Core Paths ---
EPW_FILE = os.path.join('models', 'ON_OTTAWA-INTL-ONT_716280_19.epw')
IDF_FILE = os.path.join('models', '9_zones_API_fixed.idf')
OUTPUT_ROOT = os.path.join('output')
DATA_DIR = os.path.join('data')

os.makedirs(DATA_DIR, exist_ok=True)

def parse_annual_metrics(output_dir):
    """
    Parses the final EnergyPlus output files (e.g., eplusout.csv) 
    to extract total annual values for your 5 surrogate model metrics.
    """
    csv_path = os.path.join(output_dir, 'eplusout.csv')
    
    # Default fallbacks if the file fails to read or a simulation crashes
    metrics = {
        "heating_energy_mj": 0.0,
        "cooling_energy_mj": 0.0,
        "fan_energy_kwh": 0.0,
        "total_unmet_hours": 0.0,
        "occupied_unmet_hours": 0.0
    }
    
    if not os.path.exists(csv_path):
        print(f"Warning: Output CSV not found at {csv_path}. Using fallback zeros.")
        return metrics

    # Read EnergyPlus output data chunks
    try:
        # EnergyPlus column headers contain exactly the variable name and zone/system name
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns] # Clean column text whitespace
        
        # Example tracking: Adjust these strings to match your exact IDF output variable naming
        # 1. Heating Energy (Sum of Heating Coil + Radiant Panel Energy)
        heating_cols = [c for c in df.columns if 'Heating Coil Energy' in c or 'Radiant Panel Heating Energy' in c]
        if heating_cols:
            metrics["heating_energy_mj"] = df[heating_cols].sum().sum() / 1e6 # Convert Joules to MJ if necessary
            
        # 2. Cooling Energy
        cooling_cols = [c for c in df.columns if 'Cooling Coil Energy' in c]
        if cooling_cols:
            metrics["cooling_energy_mj"] = df[cooling_cols].sum().sum() / 1e6

        # 3. Fan Electricity Use
        fan_cols = [c for c in df.columns if 'Fan Electricity Energy' in c]
        if fan_cols:
            metrics["fan_energy_kwh"] = df[fan_cols].sum().sum() / 3600000.0 # Convert Joules to kWh

        # 4 & 5. Unmet Hours (Can also be read directly from the html/idx summary files)
        unmet_heating = [c for c in df.columns if 'System Node Temperature' in c] # Placeholder logic
        # For precise tracking of unmet hours, it is best practice to parse the 'eplusout.html' 
        # table or log them at the timestep level in hvac_controller.py
        
    except Exception as e:
        print(f"Error parsing simulation results: {e}")
        
    return metrics

def run_scenario(run_id, fault_type, severity, baseline_cfg):
    """Executes a single simulation run sequentially."""
    print(f"\n=========================================")
    print(f"Starting Scenario: {run_id} | Fault: {fault_type} | Severity: {severity}")
    print(f"=========================================")

    # Isolate the output folder to prevent overwriting or locking bugs
    run_output_dir = os.path.join(OUTPUT_ROOT, run_id)
    if os.path.exists(run_output_dir):
        shutil.rmtree(run_output_dir)
    os.makedirs(run_output_dir, exist_ok=True)

    # Configure active fault conditions
    fault_cfg = {}
    if fault_type != "baseline" and severity > 0:
        fault_cfg[fault_type] = severity

    # Initialize Controller & New State instance
    simController = HVACController(baseline_config=baseline_cfg, fault_config=fault_cfg)
    state = simController.api.state_manager.new_state()

    # Register the after predictor runtime hook
    simController.api.runtime.callback_after_predictor_before_hvac_managers(
        state, simController.timestep_callback
    )

    args = ['-w', EPW_FILE, '-d', run_output_dir, '-x', IDF_FILE]

    try:
        sim_return = simController.api.runtime.run_energyplus(state, args)
        if sim_return != 0:
            print(f"Simulation {run_id} finished with errors. Exit code: {sim_return}")
            parsed_results = {}
        else:
            print(f"Simulation {run_id} finished successfully. Parsing annual values...")
            parsed_results = parse_annual_metrics(run_output_dir)
            
    finally:
        # Critical clean-up to prevent RAM leaks between sequential runs
        simController.api.state_manager.delete_state(state)
        
    # Combine input metadata with extracted output metrics
    record = {
        "run_id": run_id,
        "fault_type": fault_type,
        "severity": severity,
        **parsed_results
    }
    return record

def main():
    # Define your operational envelope
    baseline_cfg = {'sat_reset': True, 'economizer': True}

    # Define the precise subset of scenarios you want to run for methodology check
    selected_scenarios = [
        {"run_id": "run_0000_baseline", "fault_type": "baseline", "severity": 0.0},
        {"run_id": "run_0001_leak_damper", "fault_type": "leaky_damper", "severity": 0.15},
        {"run_id": "run_0002_leak_damper", "fault_type": "leaky_damper", "severity": 0.40},
        {"run_id": "run_0003_stuck_valve", "fault_type": "clg_valve_stuck_open", "severity": 1.0},
        {"run_id": "run_0004_always_on", "fault_type": "always_on", "severity": 1.0},
        {"run_id": "run_0005_low_setup", "fault_type": "improper_unocc_clg_sp", "severity": 0.5},
    ]

    compiled_dataset = []

    for scenario in selected_scenarios:
        result_row = run_scenario(
            run_id=scenario["run_id"],
            fault_type=scenario["fault_type"],
            severity=scenario["severity"],
            baseline_cfg=baseline_cfg
        )
        compiled_dataset.append(result_row)

    # Save the master compiled training metrics block inside the data directory
    dataset_df = pd.DataFrame(compiled_dataset)
    dataset_df.to_csv(os.path.join(DATA_DIR, 'fia_surrogate_training_data.csv'), index=False)
    print(f"\nSUCCESS: Dataset generation complete. Summary table saved to data/fia_surrogate_training_data.csv")

if __name__ == "__main__":
    main()