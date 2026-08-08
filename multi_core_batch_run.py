"""
test_batch_parallel.py
Multi-core parallel simulation orchestrator with LHS fault sampling,
process isolation, ML-ready feature matrix output, and immediate disk cleanup.
"""

import os
import sys
import shutil
import time
import traceback
import itertools
import pandas as pd
from scipy.stats import qmc
import multiprocessing as mp

# Link the EnergyPlus API path
sys.path.insert(0, r'C:\EnergyPlusV26-1-0') 

from src.hvac_controller import HVACController
from src.post_analysis import extract_yearly_metrics

# --- Configuration Paths ---
EPW_FILE = os.path.join('models', 'ON_OTTAWA-INTL-ONT_716280_19.epw')
IDF_FILE = os.path.join('models', '9_zones_API_fixed_V26-1.idf')
BATCH_OUTPUT_ROOT = os.path.join('output')
DATA_DIR = os.path.join('data')
FAULT_CSV_PATH = 'fault_types.csv'

# Set CPU Core Budget (Leave 1-2 cores free for system stability)
NUM_CORES = max(1, mp.cpu_count() - 2)


# ==============================================================================
# 1. Disk Cleanup & Parallel Worker Logic
# ==============================================================================

def safe_rmtree(directory_path, retries=3, delay=0.2):
    """
    Safely deletes a simulation directory, retrying if EnergyPlus C++ 
    file locks momentarily delay file deletion on Windows.
    """
    if not os.path.exists(directory_path):
        return
    for _ in range(retries):
        try:
            shutil.rmtree(directory_path)
            return
        except PermissionError:
            time.sleep(delay)
        except Exception:
            break
    # Final fallback attempt with error suppression
    if os.path.exists(directory_path):
        shutil.rmtree(directory_path, ignore_errors=True)


def worker_run_single_simulation(task_tuple):
    """
    Executes a single simulation inside an isolated process worker.
    Extracts metrics immediately and deletes the temporary output directory.
    """
    run_id, scenario_desc, fault_config, features, epw_path, idf_path, root_output_dir = task_tuple
    
    # Isolated output folder for this specific run
    run_output_dir = os.path.join(root_output_dir, run_id)
    safe_rmtree(run_output_dir)
    os.makedirs(run_output_dir, exist_ok=True)
    
    metrics = {
        "total_cooling_energy_transfer": None,
        "total_heating_energy_transfer": None,
        "total_fan_energy_use": None,
        "unmet_occupied_hours": None
    }
    
    state = None
    simController = None
    
    try:
        baseline_cfg = {'sat_reset': True, 'economizer': True}
        
        simController = HVACController(baseline_config=baseline_cfg, fault_config=fault_config)
        state = simController.api.state_manager.new_state()
        
        simController.api.runtime.callback_after_predictor_before_hvac_managers(
            state, simController.timestep_callback
        )
        simController.api.runtime.set_console_output_status(state, False)

        args = ['-w', epw_path, '-d', run_output_dir, '-x', idf_path]
        rc = simController.api.runtime.run_energyplus(state, args)
        
        if rc == 0:
            # 1. Extract summary KPIs into memory
            parsed = extract_yearly_metrics(run_output_dir)
            metrics = {
                "total_cooling_energy_transfer": parsed["annual_cooling_coil_energy_gj"],
                "total_heating_energy_transfer": parsed["annual_heating_total_energy_gj"],
                "total_fan_energy_use": parsed["annual_fan_electricity_gj"],
                "unmet_occupied_hours": parsed["total_occupied_unmet_hours"]
            }
            
    except Exception as e:
        print(f"\n[ERROR in {run_id}]: {e}")
    finally:
        # 2. Release EnergyPlus C++ state handle first
        if state is not None and simController is not None:
            try:
                simController.api.state_manager.delete_state(state)
            except Exception:
                pass
                
        # 3. IMMEDIATELY PURGE raw simulation files (.eso, .sql, .csv, .audit, .err)
        safe_rmtree(run_output_dir)

    return {
        "run_id": run_id,
        "scenario_type": scenario_desc,
        **features,
        **metrics
    }


# ==============================================================================
# 2. LHS Sampler Logic
# ==============================================================================

def generate_lhs_scenarios(fault_list_csv, max_concurrent=2):
    df = pd.read_csv(fault_list_csv)
    df.columns = [c.strip() for c in df.columns]
    df['is_continuous'] = df['is_continuous'].astype(str).str.lower().isin(['true', '1', 't', 'y'])
    
    faults = df.to_dict('records')
    fault_names = [f['fault_name'] for f in faults]

    def base_feature_row():
        return {name: 0.0 for name in fault_names}

    scenarios = []

    # Phase 1: Single Fault Sweeps
    for f in faults:
        n1 = f['fault_name']
        if f['is_continuous']:
            sampler = qmc.LatinHypercube(d=1)
            samples = sampler.random(n=15).flatten()
            for s in samples:
                val = max(0.01, float(s))
                features = base_feature_row()
                features[n1] = val
                scenarios.append({"desc": f"single_{n1}", "config": {n1: val}, "features": features})
        else:
            sampler = qmc.LatinHypercube(d=1)
            random_s = float(sampler.random(n=1)[0][0])
            features = base_feature_row()
            features[n1] = 1.0
            scenarios.append({"desc": f"single_{n1}", "config": {n1: random_s}, "features": features})

    # Phase 2: Category-Safe Dual Pairs
    if max_concurrent >= 2:
        for pair in itertools.combinations(faults, 2):
            f1, f2 = pair
            if f1['category'] == f2['category']:
                continue 
                
            n1, n2 = f1['fault_name'], f2['fault_name']
            is_c1, is_c2 = f1['is_continuous'], f2['is_continuous']

            if is_c1 and is_c2:
                sampler = qmc.LatinHypercube(d=2)
                samples = sampler.random(n=25)
                for s in samples:
                    v1, v2 = max(0.01, float(s[0])), max(0.01, float(s[1]))
                    features = base_feature_row()
                    features[n1], features[n2] = v1, v2
                    scenarios.append({"desc": f"dual_{n1}_{n2}", "config": {n1: v1, n2: v2}, "features": features})
                    
            elif not is_c1 and not is_c2:
                sampler = qmc.LatinHypercube(d=2)
                s = sampler.random(n=1)[0]
                features = base_feature_row()
                features[n1], features[n2] = 1.0, 1.0
                scenarios.append({"desc": f"dual_{n1}_{n2}", "config": {n1: float(s[0]), n2: float(s[1])}, "features": features})
                
            else:
                sampler = qmc.LatinHypercube(d=2)
                samples = sampler.random(n=15)
                for s in samples:
                    v1 = max(0.01, float(s[0])) if is_c1 else float(s[0])
                    v2 = max(0.01, float(s[1])) if is_c2 else float(s[1])
                    features = base_feature_row()
                    features[n1] = v1 if is_c1 else 1.0
                    features[n2] = v2 if is_c2 else 1.0
                    scenarios.append({"desc": f"dual_{n1}_{n2}", "config": {n1: v1, n2: v2}, "features": features})

    return scenarios, fault_names


# ==============================================================================
# 3. Parallel Batch Orchestrator
# ==============================================================================

def batch_run_parallel(EPW_FILE, IDF_FILE, fault_list_csv, output_dir, sim_data_dir, max_concurrent_faults=2):
    os.makedirs(sim_data_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    output_csv_path = os.path.join(sim_data_dir, 'test_batch_outputs.csv')
    
    # 1. Generate LHS Scenarios
    print("Generating LHS Scenarios...")
    sampled_scenarios, fault_names = generate_lhs_scenarios(fault_list_csv, max_concurrent=max_concurrent_faults)
    
    # 2. Build Task Queue
    tasks = []
    
    # Task 0: Baseline
    base_features = {name: 0.0 for name in fault_names}
    tasks.append(("run_0000_baseline", "baseline", {}, base_features, EPW_FILE, IDF_FILE, output_dir))
    
    # Tasks 1..N: Fault Scenarios
    for idx, sc in enumerate(sampled_scenarios):
        run_id = f"run_{idx+1:04d}"
        tasks.append((run_id, sc["desc"], sc["config"], sc["features"], EPW_FILE, IDF_FILE, output_dir))

    total_tasks = len(tasks)
    print(f"Total simulations planned: {total_tasks}")
    print(f"Distributing tasks across {NUM_CORES} parallel CPU workers...\n")

    results_record = []

    # 3. Parallel Execution via Process Pool
    with mp.Pool(processes=NUM_CORES) as pool:
        for completed_count, result in enumerate(pool.imap_unordered(worker_run_single_simulation, tasks), 1):
            results_record.append(result)
            
            run_id = result["run_id"]
            scenario = result["scenario_type"]
            cooling = result["total_cooling_energy_transfer"]
            
            status_str = f"Cooling: {cooling:.2f} GJ" if cooling is not None else "FAILED"
            print(f"[{completed_count}/{total_tasks}] Finished {run_id} ({scenario}) -> {status_str}")
            
            # Write progress to CSV every 10 finished runs
            if completed_count % 10 == 0 or completed_count == total_tasks:
                df_out = pd.DataFrame(results_record).sort_values("run_id")
                df_out.to_csv(output_csv_path, index=False)

    # Final cleanup of root output directory
    safe_rmtree(output_dir)

    print(f"\n[SUCCESS] Parallel batch complete. Output saved to: {output_csv_path}")


# ==============================================================================
# 4. Main Execution Entry Point
# ==============================================================================

if __name__ == "__main__":
    mp.freeze_support()
    
    print("=" * 60)
    print(f"PARALLEL LHS BATCH GENERATOR ({NUM_CORES} CPU CORES - AUTO CLEANUP)")
    print("=" * 60)
    
    batch_run_parallel(
        EPW_FILE=EPW_FILE,
        IDF_FILE=IDF_FILE,
        fault_list_csv=FAULT_CSV_PATH,
        output_dir=BATCH_OUTPUT_ROOT,
        sim_data_dir=DATA_DIR,
        max_concurrent_faults=2
    )