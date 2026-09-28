"""
generator_parallel.py
Parallel multi-core simulation orchestrator featuring category-safe 
LHS fault sampling, worker-dedicated output directory isolation, 
immediate disk cleanup, and incremental ML-ready feature matrix extraction.
"""

import os
import sys
import shutil
import time
import argparse
import traceback
import itertools
import pandas as pd
from scipy.stats import qmc
import multiprocessing as mp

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

# Global variable initialized per worker process in the pool
WORKER_ID = 0


def _init_worker(counter):
    global WORKER_ID
    with counter.get_lock():
        WORKER_ID = counter.value
        counter.value += 1


def clean_directory(dir_path):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path, exist_ok=True)
        return
    for filename in os.listdir(dir_path):
        file_path = os.path.join(dir_path, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception:
            pass


def _worker_task_simulation(task_args):
    global WORKER_ID
    run_id, scenario, epw_file, idf_file, output_root = task_args
    
    worker_dir = os.path.join(output_root, f"worker_{WORKER_ID:02d}")
    worker_dir_abs = os.path.abspath(worker_dir)
    epw_abs = os.path.abspath(epw_file)
    idf_abs = os.path.abspath(idf_file)
    
    clean_directory(worker_dir_abs)
    
    metrics = {
        "total_cooling_energy_transfer": None,
        "total_heating_energy_transfer": None,
        "total_fan_energy_use": None,
        "unmet_occupied_hours": None
    }
    status = "SUCCESS"
    error_msg = ""

    orig_cwd = os.getcwd()

    try:
        os.chdir(worker_dir_abs)

        baseline_cfg = {'sat_reset': True, 'economizer': True}
        simController = HVACController(baseline_config=baseline_cfg, fault_config=scenario["config"])
        state = simController.api.state_manager.new_state()
        
        simController.api.runtime.callback_after_predictor_before_hvac_managers(
            state, simController.timestep_callback  # type: ignore[arg-type]
        )
        simController.api.runtime.set_console_output_status(state, False)

        args = ['-w', epw_abs, '-d', worker_dir_abs, '-x', idf_abs]
        rc = simController.api.runtime.run_energyplus(state, args)
        
        if rc == 0:
            parsed = extract_yearly_metrics(worker_dir_abs)
            metrics = {
                "total_cooling_energy_transfer": parsed["annual_cooling_coil_energy_gj"],
                "total_heating_energy_transfer": parsed["annual_heating_total_energy_gj"],
                "total_fan_energy_use": parsed["annual_fan_electricity_gj"],
                "unmet_occupied_hours": parsed["total_occupied_unmet_hours"]
            }
        else:
            status = "FAILED"
            error_msg = f"EnergyPlus exited with status code: {rc}"
            
        simController.api.state_manager.delete_state(state)
        
    except Exception as e:
        status = "ERROR"
        error_msg = f"{str(e)}\nTraceback:\n{traceback.format_exc()}"
    finally:
        os.chdir(orig_cwd)
        clean_directory(worker_dir_abs)
        
    result_record = {
        "run_id": run_id,
        "scenario_type": scenario["desc"],
        **scenario["features"],
        **metrics,
        "_status": status,
        "_error": error_msg
    }
    return result_record


def generate_lhs_scenarios(fault_list_csv, max_concurrent=2):
    df = pd.read_csv(fault_list_csv)
    df.columns = [c.strip() for c in df.columns]
    
    df['is_continuous'] = df['is_continuous'].astype(str).str.lower().isin(['true', '1', 't', 'y'])
    
    faults = df.to_dict('records')
    fault_names = [f['fault_name'] for f in faults]

    def base_feature_row():
        return {name: 0.0 for name in fault_names}

    scenarios = []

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


def batch_run_parallel(epw_file, idf_file, fault_list_csv, output_root, sim_data_dir, 
                       max_workers=None, test_limit=None, output_csv_name='test_batch_outputs.csv'):
    
    total_cpus = os.cpu_count() or 4
    if max_workers is None or max_workers <= 0:
        max_workers = max(1, total_cpus - 2)
    else:
        max_workers = min(max_workers, total_cpus)

    os.makedirs(sim_data_dir, exist_ok=True)
    os.makedirs(output_root, exist_ok=True)
    output_csv_path = os.path.join(sim_data_dir, output_csv_name)

    print("=" * 60)
    print("FIA RESEARCH PIPELINE: MULTI-CORE PARALLEL DATASET GENERATOR")
    print("=" * 60)
    print(f"System CPU Count    : {total_cpus} Cores")
    print(f"Allocated Workers   : {max_workers} Cores (Leaving {max(0, total_cpus - max_workers)} cores free for system stability)")
    print(f"Output Matrix CSV   : {output_csv_path}")
    print(f"Worker Output Root  : {output_root}")
    print("-" * 60)

    for w_idx in range(max_workers):
        w_dir = os.path.join(output_root, f"worker_{w_idx:02d}")
        clean_directory(w_dir)

    print("\nGenerating LHS Fault Scenarios...")
    sampled_scenarios, fault_names = generate_lhs_scenarios(fault_list_csv, max_concurrent=2)
    
    if test_limit and test_limit > 0:
        print(f"[TEST RUN MODE] Truncating scenario pool from {len(sampled_scenarios)} to {test_limit} scenarios.")
        sampled_scenarios = sampled_scenarios[:test_limit]

    tasks = []
    
    baseline_scenario = {
        "desc": "baseline",
        "config": {},
        "features": {name: 0.0 for name in fault_names}
    }
    tasks.append(("run_0000_baseline", baseline_scenario, epw_file, idf_file, output_root))
    
    for idx, sc in enumerate(sampled_scenarios):
        run_id = f"run_{idx+1:04d}"
        tasks.append((run_id, sc, epw_file, idf_file, output_root))

    total_sims = len(tasks)
    print(f"Total simulations queued: {total_sims} (1 Baseline + {len(sampled_scenarios)} Fault scenarios)\n")

    results_record = []
    start_time = time.perf_counter()
    completed_count = 0
    success_count = 0

    counter = mp.Value('i', 0)
    
    try:
        with mp.Pool(processes=max_workers, initializer=_init_worker, initargs=(counter,)) as pool:
            for res in pool.imap_unordered(_worker_task_simulation, tasks):
                completed_count += 1
                
                status = res.pop("_status", "SUCCESS")
                error = res.pop("_error", "")
                
                if status == "SUCCESS":
                    success_count += 1
                else:
                    print(f"\n  [WARNING] Run {res['run_id']} ({res['scenario_type']}) failed: {error}")

                results_record.append(res)
                
                df_out = pd.DataFrame(results_record)
                if "run_id" in df_out.columns:
                    df_out = df_out.sort_values("run_id")
                
                df_out.to_csv(output_csv_path, index=False)
                
                elapsed = time.perf_counter() - start_time
                sims_per_sec = completed_count / elapsed if elapsed > 0 else 0
                remaining_sec = (total_sims - completed_count) / sims_per_sec if sims_per_sec > 0 else 0
                
                rem_min, rem_sec = divmod(int(remaining_sec), 60)
                rem_hr, rem_min = divmod(rem_min, 60)
                eta_str = f"{rem_hr:02d}h:{rem_min:02d}m:{rem_sec:02d}s" if rem_hr > 0 else f"{rem_min:02d}m:{rem_sec:02d}s"
                
                pct = (completed_count / total_sims) * 100
                print(f"\rProgress: [{completed_count}/{total_sims}] ({pct:5.1f}%) | "
                      f"Successful: {success_count} | Speed: {sims_per_sec*60:.1f} sims/min | ETA: {eta_str}  ", 
                      end="", flush=True)

    except KeyboardInterrupt:
        print("\n\n[INTERRUPT] Gracefully terminating multi-core background pool...")
        print("[CLEANUP] Purging worker workspace folders...")
        for w_idx in range(max_workers):
            w_dir = os.path.join(output_root, f"worker_{w_idx:02d}")
            clean_directory(w_dir)
        print("[CLEANUP] All worker directories cleared. Progress saved to CSV. Exiting.")
        sys.exit(0)

    total_time = time.perf_counter() - start_time
    tot_min, tot_sec = divmod(int(total_time), 60)
    tot_hr, tot_min = divmod(tot_min, 60)
    time_str = f"{tot_hr}h {tot_min}m {tot_sec}s" if tot_hr > 0 else f"{tot_min}m {tot_sec}s"

    for w_idx in range(max_workers):
        w_dir = os.path.join(output_root, f"worker_{w_idx:02d}")
        clean_directory(w_dir)

    print(f"\n\n{'=' * 60}")
    print(f"[SUCCESS] PARALLEL BATCH GENERATION COMPLETED!")
    print(f"Total Executed Sims  : {completed_count}/{total_sims}")
    print(f"Successful Runs      : {success_count}")
    print(f"Total Execution Time : {time_str}")
    print(f"Average Rate         : {(completed_count / total_time)*60:.2f} simulations/minute")
    print(f"Final Feature Matrix : {output_csv_path}")
    print(f"{'=' * 60}\n")


def main():
    parser = argparse.ArgumentParser(description="Multi-Core Parallel HVAC Fault Dataset Generator")
    parser.add_argument("-w", "--max-workers", type=int, default=None, 
                        help="Maximum CPU worker cores to allocate (default: total_cpus - 2)")
    parser.add_argument("-t", "--test-limit", type=int, default=None, 
                        help="Optional limit on total scenarios to run for quick testing")
    parser.add_argument("-o", "--output-csv", type=str, default="test_batch_outputs.csv",
                        help="Filename for the output CSV feature matrix inside data/ directory")

    args = parser.parse_args()

    batch_run_parallel(
        epw_file=EPW_FILE,
        idf_file=IDF_FILE,
        fault_list_csv=FAULT_CSV_PATH,
        output_root=BATCH_OUTPUT_ROOT,
        sim_data_dir=DATA_DIR,
        max_workers=args.max_workers,
        test_limit=args.test_limit,
        output_csv_name=args.output_csv
    )


if __name__ == "__main__":
    main()
