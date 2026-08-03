"""
test_batch.py
Robust process-isolated simulation orchestrator featuring category-safe 
combinatorial fault sampling and automatic annual metrics extraction.
"""

import os
import sys
import shutil
import traceback
import itertools
import pandas as pd
from multiprocessing import Process, Queue

# Link the EnergyPlus API path
sys.path.insert(0, r'C:\EnergyPlusV26-1-0') 

from src.hvac_controller import HVACController
from src.post_analysis import extract_yearly_metrics

# --- Configuration Paths ---
EPW_FILE = os.path.join('models', 'ON_OTTAWA-INTL-ONT_716280_19.epw')
IDF_FILE = os.path.join('models', '9_zones_API_fixed_V26-1.idf')
BATCH_OUTPUT_ROOT = os.path.join('output')
DATA_DIR = os.path.join('data')
FAULT_CSV_PATH = 'fault_manifest.csv'


# ==============================================================================
# 1. Isolated Worker Simulation Logic
# ==============================================================================

def _worker_process_simulation(EPW_FILE, IDF_FILE, fault_config, output_dir, queue):
    """
    Runs strictly inside an isolated background process to prevent 
    C++ memory locks from hijacking Python's main Thread/SIGINT signals.
    """
    try:
        # Standard baseline setup
        baseline_cfg = {'sat_reset': True, 'economizer': True}
        
        # Initialize API and controller with the explicit fault configuration dictionary
        simController = HVACController(baseline_config=baseline_cfg, fault_config=fault_config)
        state = simController.api.state_manager.new_state()
        
        # Register simulation runtime step callbacks
        simController.api.runtime.callback_after_predictor_before_hvac_managers(
            state, simController.timestep_callback
        )
        
        # Silence native EnergyPlus output streams
        simController.api.runtime.set_console_output_status(state, False)

        args = ['-w', EPW_FILE, '-d', output_dir, '-x', IDF_FILE]
        
        # Run execution
        rc = simController.api.runtime.run_energyplus(state, args)
        
        if rc == 0:
            parsed = extract_yearly_metrics(output_dir)
            metrics = {
                "total_cooling_energy_transfer": parsed["annual_cooling_coil_energy_gj"],
                "total_heating_energy_transfer": parsed["annual_heating_total_energy_gj"],
                "total_fan_energy_use": parsed["annual_fan_electricity_gj"],
                "unmet_occupied_hours": parsed["total_occupied_unmet_hours"]
            }
            queue.put(("SUCCESS", metrics))
        else:
            queue.put(("FAILED", f"EnergyPlus exited with status code: {rc}"))
            
        simController.api.state_manager.delete_state(state)
        
    except Exception as e:
        tb_str = traceback.format_exc()
        queue.put(("ERROR", f"{str(e)}\nTraceback:\n{tb_str}"))


def run_simulation(EPW_FILE, IDF_FILE, fault_config, output_dir):
    """
    Spawns the process-isolated worker and monitors its health.
    Supports clean Ctrl+C termination during execution.
    """
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    queue = Queue()
    p = Process(
        target=_worker_process_simulation, 
        args=(EPW_FILE, IDF_FILE, fault_config, output_dir, queue)
    )
    p.start()

    try:
        # Periodically poll child process health so the main thread remains responsive to Ctrl+C
        while p.is_alive():
            p.join(timeout=0.1)
            
        if not queue.empty():
            status, data = queue.get()
            if status == "SUCCESS":
                return data
            else:
                print(f"  [ERROR] Simulation failed:\n{data}")
        else:
            print(f"  [ERROR] Worker terminated abruptly. Exit code: {p.exitcode}")
            
    except KeyboardInterrupt:
        print("\n[INTERRUPT] Gracefully terminating background simulation task...")
        p.terminate()
        p.join()
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir)
        print("[CLEANUP] Lock files freed. Safe exit accomplished.")
        sys.exit(0)

    # Fallback structure for aborted or crashed simulation runs
    return {
        "total_cooling_energy_transfer": None,
        "total_heating_energy_transfer": None,
        "total_fan_energy_use": None,
        "unmet_occupied_hours": None
    }


# ==============================================================================
# 2. Category-Safe Combinatorial Sampler
# ==============================================================================

def fault_sampling(fault_list_csv, max_concurrent_faults=1):
    """
    Reads the fault manifest and generates combinatorial test scenarios.
    Enforces that concurrent faults cannot belong to matching categories.
    """
    df = pd.read_csv(fault_list_csv)
    # Strip any trailing spaces from the columns
    df.columns = [c.strip() for c in df.columns]
    
    scenarios = []

    # --- Phase 1: Compile all Single-Fault Scenarios ---
    for _, row in df.iterrows():
        scenarios.append({
            "category": str(row['Category']),
            "fault_name": str(row['Fault_Name']),
            "severity": float(row['Severity']),
            "fault_config": {str(row['Fault_Name']): float(row['Severity'])}
        })

    # --- Phase 2: Compile Concurrent Scenarios (Only if max_concurrent_faults > 1) ---
    if max_concurrent_faults > 1:
        # Generate combinations of all rows for sizes from 2 up to max_concurrent_faults
        for r in range(2, max_concurrent_faults + 1):
            for combo in itertools.combinations(df.to_dict('records'), r):
                # Verify Category Independence Constraint
                categories_in_combo = [item['Category'] for item in combo]
                
                # Check if all categories in this combination are unique
                if len(categories_in_combo) == len(set(categories_in_combo)):
                    # Merge independent variables using a standard delimiter
                    joined_category = "|".join([str(item['Category']) for item in combo])
                    joined_fault = "|".join([str(item['Fault_Name']) for item in combo])
                    joined_severity = "|".join([str(item['Severity']) for item in combo])
                    
                    # Merge into a single concurrent controller dict mapping
                    merged_config = {str(item['Fault_Name']): float(item['Severity']) for item in combo}
                    
                    scenarios.append({
                        "category": joined_category,
                        "fault_name": joined_fault,
                        "severity": joined_severity,
                        "fault_config": merged_config
                    })

    return scenarios


# ==============================================================================
# 3. Batch Process Orchestrator
# ==============================================================================

def batch_run(EPW_FILE, IDF_FILE, fault_list_csv, output_dir, sim_data_dir, max_concurrent_faults=2):
    """
    Coordinates baseline execution and loops through the sampled scenarios sequentially.
    """
    os.makedirs(sim_data_dir, exist_ok=True)
    output_csv_path = os.path.join(sim_data_dir, 'test_batch_outputs.csv')
    
    # 1. Sample Scenarios (Modify max_concurrent_faults here to generate combinations)
    sampled_scenarios = fault_sampling(fault_list_csv, max_concurrent_faults=max_concurrent_faults)
    
    results_record = []
    
    # 2. Establish Baseline (Run 0000)
    print("[1/1] Simulating Run 0000_baseline...")
    baseline_metrics = run_simulation(
        EPW_FILE=EPW_FILE, 
        IDF_FILE=IDF_FILE, 
        fault_config={}, 
        output_dir=output_dir
    )
    
    baseline_record = {
        "run_id": "run_0000_baseline",
        "category": "baseline",
        "fault_name": "baseline",
        "severity": "0.0",
        **baseline_metrics
    }
    results_record.append(baseline_record)
    
    # Save baseline immediately
    pd.DataFrame(results_record).to_csv(output_csv_path, index=False)
    print("  -> Baseline logged.")

    # 3. Execute Fault Manifest Loops
    for idx, scenario in enumerate(sampled_scenarios):
        run_number = idx + 1
        run_id = f"run_{run_number:04d}_{scenario['fault_name']}"
        
        print(f"\n[{run_number+1}/{len(sampled_scenarios)+1}] Simulating {run_id}...")
        
        metrics = run_simulation(
            EPW_FILE=EPW_FILE, 
            IDF_FILE=IDF_FILE, 
            fault_config=scenario["fault_config"], 
            output_dir=output_dir
        )
        
        # Save flat details
        flat_row = {
            "run_id": run_id,
            "category": scenario["category"],
            "fault_name": scenario["fault_name"],
            "severity": str(scenario["severity"]),
            **metrics
        }
        results_record.append(flat_row)
        
        # Save progress incrementally so data is never lost
        pd.DataFrame(results_record).to_csv(output_csv_path, index=False)
        print(f"  -> Progress written to {output_csv_path}")

    print(f"\n[SUCCESS] Batch completed. File written to: {output_csv_path}")


# ==============================================================================
# 4. Bulletproof Main Execution
# ==============================================================================

def main():
    print("=" * 60)
    print("BIM-SURROGATE RESEARCH PIPELINE: SEQUENTIAL BATCH GENERATOR")
    print("=" * 60)
    
    try:
        batch_run(
            EPW_FILE=EPW_FILE,
            IDF_FILE=IDF_FILE,
            fault_list_csv=FAULT_CSV_PATH,
            output_dir=BATCH_OUTPUT_ROOT,
            sim_data_dir=DATA_DIR,
            max_concurrent_faults=1
        )
    except Exception as e:
        print(f"\n[FATAL ERROR IN PIPELINE MAIN]: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    main()