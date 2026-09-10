"""
runner_batch.py
Process-isolated simulation orchestrator featuring category-safe 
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
if os.path.exists(r'C:\EnergyPlusV26-1-0'):
    sys.path.insert(0, r'C:\EnergyPlusV26-1-0')

from src.core.hvac_controller import HVACController
from src.analysis.post_analysis import extract_yearly_metrics

# --- Configuration Paths ---
EPW_FILE = os.path.join('models', 'building', 'ON_OTTAWA-INTL-ONT_716280_19.epw')
IDF_FILE = os.path.join('models', 'building', '9_zones_API_fixed_V26-1.idf')
BATCH_OUTPUT_ROOT = os.path.join('output')
DATA_DIR = os.path.join('data')
FAULT_CSV_PATH = os.path.join('config', 'fault_manifest.csv')


# ==============================================================================
# 1. Isolated Worker Simulation Logic
# ==============================================================================

def _worker_process_simulation(epw_file, idf_file, fault_config, output_dir, queue):
    try:
        baseline_cfg = {'sat_reset': True, 'economizer': True}
        simController = HVACController(baseline_config=baseline_cfg, fault_config=fault_config)
        state = simController.api.state_manager.new_state()
        
        simController.api.runtime.callback_after_predictor_before_hvac_managers(
            state, simController.timestep_callback  # type: ignore[arg-type]
        )
        simController.api.runtime.set_console_output_status(state, False)

        args = ['-w', epw_file, '-d', output_dir, '-x', idf_file]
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


def run_simulation(epw_file, idf_file, fault_config, output_dir):
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    queue = Queue()
    p = Process(
        target=_worker_process_simulation, 
        args=(epw_file, idf_file, fault_config, output_dir, queue)
    )
    p.start()

    try:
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
    df = pd.read_csv(fault_list_csv)
    df.columns = [c.strip() for c in df.columns]
    
    scenarios = []

    for _, row in df.iterrows():
        scenarios.append({
            "category": str(row['Category']),
            "fault_name": str(row['Fault_Name']),
            "severity": float(row['Severity']),
            "fault_config": {str(row['Fault_Name']): float(row['Severity'])}
        })

    if max_concurrent_faults > 1:
        for r in range(2, max_concurrent_faults + 1):
            for combo in itertools.combinations(df.to_dict('records'), r):
                categories_in_combo = [item['Category'] for item in combo]
                if len(categories_in_combo) == len(set(categories_in_combo)):
                    joined_category = "|".join([str(item['Category']) for item in combo])
                    joined_fault = "|".join([str(item['Fault_Name']) for item in combo])
                    joined_severity = "|".join([str(item['Severity']) for item in combo])
                    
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

def batch_run(epw_file, idf_file, fault_list_csv, output_dir, sim_data_dir, max_concurrent_faults=2):
    os.makedirs(sim_data_dir, exist_ok=True)
    output_csv_path = os.path.join(sim_data_dir, 'test_batch_outputs.csv')
    
    sampled_scenarios = fault_sampling(fault_list_csv, max_concurrent_faults=max_concurrent_faults)
    results_record = []
    
    print("[1/1] Simulating Run 0000_baseline...")
    baseline_metrics = run_simulation(
        epw_file=epw_file, 
        idf_file=idf_file, 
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
    
    pd.DataFrame(results_record).to_csv(output_csv_path, index=False)
    print("  -> Baseline logged.")

    for idx, scenario in enumerate(sampled_scenarios):
        run_number = idx + 1
        run_id = f"run_{run_number:04d}_{scenario['fault_name']}"
        
        print(f"\n[{run_number+1}/{len(sampled_scenarios)+1}] Simulating {run_id}...")
        
        metrics = run_simulation(
            epw_file=epw_file, 
            idf_file=idf_file, 
            fault_config=scenario["fault_config"], 
            output_dir=output_dir
        )
        
        flat_row = {
            "run_id": run_id,
            "category": scenario["category"],
            "fault_name": scenario["fault_name"],
            "severity": str(scenario["severity"]),
            **metrics
        }
        results_record.append(flat_row)
        pd.DataFrame(results_record).to_csv(output_csv_path, index=False)
        print(f"  -> Progress written to {output_csv_path}")

    print(f"\n[SUCCESS] Batch completed. File written to: {output_csv_path}")


def main():
    print("=" * 60)
    print("BIM-SURROGATE RESEARCH PIPELINE: SEQUENTIAL BATCH GENERATOR")
    print("=" * 60)
    
    try:
        batch_run(
            epw_file=EPW_FILE,
            idf_file=IDF_FILE,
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
