"""
generate_dataset.py
Main orchestration script. Runs parallel EnergyPlus simulations based on LHS fault matrix.
"""
import os
import sys
import pandas as pd
import concurrent.futures

# Link the API
sys.path.insert(0, r'C:\EnergyPlusV26-1-0') 

from scripts.hvac_controller import HVACController
from scripts.data_generator import generate_lhs_matrix

EPW_FILE = os.path.join('models', 'ON_OTTAWA-INTL-ONT_716280_19.epw')
IDF_FILE = os.path.join('models', '9_zones_API_fixed.idf')
BASE_OUTPUT_DIR = os.path.join('data', 'sim_outputs')

def run_single_simulation(scenario_dict):
    """
    Executes a single simulation run in isolated memory.
    """
    run_id = scenario_dict['run_id']
    fault_type = scenario_dict['fault_type']
    severity = scenario_dict['severity']
    
    # 1. Create a unique isolated output directory for this specific run
    run_output_dir = os.path.join(BASE_OUTPUT_DIR, run_id)
    os.makedirs(run_output_dir, exist_ok=True)

    # 2. Configure baseline and fault logic for this specific worker
    baseline_cfg = {'sat_reset': True, 'economizer': True}
    faults_cfg = {fault_type: severity}

    # 3. Initialize Controller and API State
    simController = HVACController(baseline_config=baseline_cfg, fault_config=faults_cfg)
    state = simController.api.state_manager.new_state()

    simController.api.runtime.callback_after_predictor_before_hvac_managers(
        state, simController.timestep_callback
    )

    args = ['-w', EPW_FILE, '-d', run_output_dir, '-x', IDF_FILE]

    # 4. Execute Simulation
    try:
        simReturn = simController.api.runtime.run_energyplus(state, args)
        if simReturn == 0:
            status = "Success"
        else:
            status = "Failed"
    except Exception as e:
        status = f"Error: {e}"
    finally:
        # Crucial for freeing up memory in multi-core execution
        simController.api.state_manager.delete_state(state)

    # Return the metadata so we can compile a master ML index
    return {
        "run_id": run_id,
        "fault_type": fault_type,
        "severity": severity,
        "status": status,
        "output_dir": run_output_dir
    }

def main():
    # 1. Define the faults you want to generate data for
    fault_list = [
        "leaky_damper", "stuck_damper", "clg_valve_stuck_open",
        "no_eco_clg", "improper_unocc_clg_sp", "fixed_sat", "always_on"
    ]
    
    # 2. Generate the LHS Matrix
    print("Generating LHS sample matrix...")
    df_scenarios = generate_lhs_matrix(num_samples=20, fault_list=fault_list)
    scenarios = df_scenarios.to_dict('records')
    
    print(f"Starting {len(scenarios)} simulations...")

    results = []
    # 3. Execute in Parallel (Adjust max_workers based on your CPU cores)
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as executor:
        for result in executor.map(run_single_simulation, scenarios):
            results.append(result)
            print(f"Finished {result['run_id']} - {result['fault_type']} @ {result['severity']} [{result['status']}]")

    # 4. Save the manifest
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join('data', 'simulation_manifest.csv'), index=False)
    print("All simulations complete. Manifest saved.")

if __name__ == "__main__":
    main()