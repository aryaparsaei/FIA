"""
generator_seq.py
Process-isolated simulation orchestrator featuring category-safe 
LHS fault sampling and ML-ready feature matrix extraction (Single Core).
"""

import os
import sys
import shutil
import traceback
import itertools
import pandas as pd
from scipy.stats import qmc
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
FAULT_CSV_PATH = os.path.join('config', 'fault_types.csv')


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
                val = max(0.01, s)
                features = base_feature_row()
                features[n1] = val
                scenarios.append({
                    "desc": f"single_{n1}",
                    "config": {n1: val},
                    "features": features
                })
        else:
            sampler = qmc.LatinHypercube(d=1)
            random_s = sampler.random(n=1)[0][0]
            features = base_feature_row()
            features[n1] = 1.0
            scenarios.append({
                "desc": f"single_{n1}",
                "config": {n1: random_s},
                "features": features
            })

    # Phase 2: Concurrent Scenarios (Category-Safe Pairs)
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
                    v1, v2 = max(0.01, s[0]), max(0.01, s[1])
                    features = base_feature_row()
                    features[n1], features[n2] = v1, v2
                    scenarios.append({
                        "desc": f"dual_{n1}_{n2}",
                        "config": {n1: v1, n2: v2},
                        "features": features
                    })
                    
            elif not is_c1 and not is_c2:
                sampler = qmc.LatinHypercube(d=2)
                s = sampler.random(n=1)[0]
                features = base_feature_row()
                features[n1], features[n2] = 1.0, 1.0
                scenarios.append({
                    "desc": f"dual_{n1}_{n2}",
                    "config": {n1: s[0], n2: s[1]},
                    "features": features
                })
                
            else:
                sampler = qmc.LatinHypercube(d=2)
                samples = sampler.random(n=15)
                for s in samples:
                    v1 = max(0.01, s[0]) if is_c1 else s[0]
                    v2 = max(0.01, s[1]) if is_c2 else s[1]
                    features = base_feature_row()
                    features[n1] = v1 if is_c1 else 1.0
                    features[n2] = v2 if is_c2 else 1.0
                    scenarios.append({
                        "desc": f"dual_{n1}_{n2}",
                        "config": {n1: v1, n2: v2},
                        "features": features
                    })

    return scenarios, fault_names


def batch_run(epw_file, idf_file, fault_list_csv, output_dir, sim_data_dir, max_concurrent_faults=2):
    os.makedirs(sim_data_dir, exist_ok=True)
    output_csv_path = os.path.join(sim_data_dir, 'test_batch_outputs.csv')
    
    print("Generating LHS Scenarios...")
    sampled_scenarios, fault_names = generate_lhs_scenarios(fault_list_csv, max_concurrent=max_concurrent_faults)
    print(f"Total scenarios planned: {len(sampled_scenarios) + 1} (including baseline)")
    
    results_record = []
    
    print("\n[1] Simulating Run 0000_baseline...")
    baseline_metrics = run_simulation(
        epw_file=epw_file, 
        idf_file=idf_file, 
        fault_config={}, 
        output_dir=output_dir
    )
    
    baseline_record = {
        "run_id": "run_0000_baseline",
        "scenario_type": "baseline",
        **{name: 0.0 for name in fault_names},
        **baseline_metrics
    }
    results_record.append(baseline_record)
    pd.DataFrame(results_record).to_csv(output_csv_path, index=False)

    for idx, scenario in enumerate(sampled_scenarios):
        run_number = idx + 1
        run_id = f"run_{run_number:04d}"
        
        print(f"[{run_number+1}/{len(sampled_scenarios)+1}] Simulating {run_id} ({scenario['desc']})...")
        
        metrics = run_simulation(
            epw_file=epw_file, 
            idf_file=idf_file, 
            fault_config=scenario["config"], 
            output_dir=output_dir
        )
        
        flat_row = {
            "run_id": run_id,
            "scenario_type": scenario["desc"],
            **scenario["features"],
            **metrics
        }
        
        results_record.append(flat_row)
        pd.DataFrame(results_record).to_csv(output_csv_path, index=False)

    print(f"\n[SUCCESS] Batch completed. ML Feature Matrix saved to: {output_csv_path}")


def main():
    print("=" * 60)
    print("BIM-SURROGATE RESEARCH PIPELINE: LHS BATCH GENERATOR")
    print("=" * 60)
    
    try:
        batch_run(
            epw_file=EPW_FILE,
            idf_file=IDF_FILE,
            fault_list_csv=FAULT_CSV_PATH,
            output_dir=BATCH_OUTPUT_ROOT,
            sim_data_dir=DATA_DIR,
            max_concurrent_faults=2
        )
    except Exception as e:
        print(f"\n[FATAL ERROR IN PIPELINE MAIN]: {e}")
        traceback.print_exc()

if __name__ == "__main__":
    main()
