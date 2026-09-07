"""
runner_limited_test.py
Executes a limited multi-weather batch simulation matrix (60 simulations):
4 Canadian weather files x (1 baseline + 14 single faults) to verify G36 logic,
fault configurations, controller synchronization, and dataset generation pipelines.
"""

import os
import sys
import time
import shutil
import traceback
import pandas as pd
import multiprocessing as mp

sys.path.insert(0, os.path.abspath('.'))
if os.path.exists(r'C:\EnergyPlusV26-1-0'):
    sys.path.insert(0, r'C:\EnergyPlusV26-1-0')

from src.core.hvac_controller import HVACController
from src.analysis.post_analysis import extract_yearly_metrics
from src.simulation.idf_modifier import create_and_size_archetype_idf

BUILDING_DIR = os.path.join('models', 'building')
BASE_IDF_PATH = os.path.join('models', 'building', '9_zones_API_fixed_V26-1.idf')
OUTPUT_ROOT = os.path.join('output', 'limited_test')
ARCHETYPES_DIR = os.path.join('output', 'limited_test', 'archetypes')
OUTPUT_CSV_PATH = os.path.join('output', 'limited_batch_results.csv')
DATA_CSV_PATH = os.path.join('data', 'limited_batch_results.csv')

WEATHER_FILES = [
    {"city": "Ottawa", "filename": "ON_OTTAWA-INTL-ONT_716280_19.epw"},
    {"city": "Toronto", "filename": "CAN_ON_Toronto.716240_CWEC.epw"},
    {"city": "Calgary", "filename": "CAN_AB_Calgary.718770_CWEC.epw"},
    {"city": "Vancouver", "filename": "CAN_BC_Vancouver.718920_CWEC.epw"}
]

FAULT_DEFINITIONS = [
    {"fault_name": "baseline", "category": "baseline", "severity": 0.0, "config": {}},
    {"fault_name": "leaky_damper", "category": "mixing_box", "severity": 0.30, "config": {"leaky_damper": 0.30}},
    {"fault_name": "stuck_damper", "category": "mixing_box", "severity": 0.50, "config": {"stuck_damper": 0.50}},
    {"fault_name": "clg_valve_stuck_open", "category": "cooling_coil", "severity": 1.0, "config": {"clg_valve_stuck_open": 1.0}},
    {"fault_name": "clg_valve_stuck_closed", "category": "cooling_coil", "severity": 1.0, "config": {"clg_valve_stuck_closed": 1.0}},
    {"fault_name": "htg_valve_stuck_open", "category": "heating_coil", "severity": 1.0, "config": {"htg_valve_stuck_open": 1.0}},
    {"fault_name": "htg_valve_stuck_closed", "category": "heating_coil", "severity": 1.0, "config": {"htg_valve_stuck_closed": 1.0}},
    {"fault_name": "no_eco_clg", "category": "state_of_operation", "severity": 1.0, "config": {"no_eco_clg": 1.0}},
    {"fault_name": "high_htg_limit_tmp", "category": "state_of_operation", "severity": 0.50, "config": {"high_htg_limit_tmp": 0.50}},
    {"fault_name": "manual_sat_reset", "category": "sat_reset", "severity": 1.0, "config": {"manual_sat_reset": 1.0}},
    {"fault_name": "fixed_sat", "category": "sat_reset", "severity": 0.50, "config": {"fixed_sat": 0.50}},
    {"fault_name": "always_on", "category": "mode_of_operation", "severity": 1.0, "config": {"always_on": 1.0}},
    {"fault_name": "no_setup", "category": "mode_of_operation", "severity": 1.0, "config": {"no_setup": 1.0}},
    {"fault_name": "unocc_clg_sp_too_low", "category": "mode_of_operation", "severity": 0.50, "config": {"unocc_clg_sp_too_low": 0.50}},
    {"fault_name": "unocc_clg_sp_too_high", "category": "mode_of_operation", "severity": 0.50, "config": {"unocc_clg_sp_too_high": 0.50}},
]


def safe_rmtree(dir_path: str, max_retries: int = 5, delay: float = 0.2):
    if not os.path.exists(dir_path):
        return
    for _ in range(max_retries):
        try:
            shutil.rmtree(dir_path)
            break
        except Exception:
            time.sleep(delay)


def worker_run_simulation(task_tuple) -> dict:
    run_id, city, epw_path, idf_path, fault_info, output_root = task_tuple
    
    worker_dir = os.path.join(output_root, run_id)
    worker_dir_abs = os.path.abspath(worker_dir)
    epw_abs = os.path.abspath(epw_path)
    idf_abs = os.path.abspath(idf_path)

    safe_rmtree(worker_dir_abs)
    os.makedirs(worker_dir_abs, exist_ok=True)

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
        baseline_cfg = {
            'sat_reset': True,
            'economizer': True,
            'fan_flow_reset': True,
            'occ_hours': 10.0,
            'occ_hsp': 21.0,
            'occ_csp': 24.0,
            'unocc_hsp': 18.0,
            'unocc_csp': 27.0
        }
        simController = HVACController(baseline_config=baseline_cfg, fault_config=fault_info["config"])
        state = simController.api.state_manager.new_state()

        simController.api.runtime.callback_after_predictor_before_hvac_managers(
            state, lambda s: simController.timestep_callback(s)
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
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
    finally:
        os.chdir(orig_cwd)
        safe_rmtree(worker_dir_abs)

    return {
        "run_id": run_id,
        "city": city,
        "epw_filename": os.path.basename(epw_path),
        "fault_name": fault_info["fault_name"],
        "category": fault_info["category"],
        "severity": fault_info["severity"],
        **metrics,
        "_status": status,
        "_error": error_msg
    }


def compute_deltas(results: list[dict]) -> list[dict]:
    # Group by city and find baseline
    baselines = {}
    for r in results:
        if r["fault_name"] == "baseline" and r.get("total_cooling_energy_transfer") is not None:
            baselines[r["city"]] = r

    enhanced = []
    for r in results:
        city = r["city"]
        base = baselines.get(city)
        if base and r.get("total_cooling_energy_transfer") is not None:
            base_clg = base["total_cooling_energy_transfer"]
            base_htg = base["total_heating_energy_transfer"]
            base_fan = base["total_fan_energy_use"]
            base_unmet = base["unmet_occupied_hours"]

            clg_val = r["total_cooling_energy_transfer"]
            htg_val = r["total_heating_energy_transfer"]
            fan_val = r["total_fan_energy_use"]
            unmet_val = r["unmet_occupied_hours"]

            pct_clg = ((clg_val - base_clg) / base_clg * 100.0) if base_clg > 0 else 0.0
            pct_htg = ((htg_val - base_htg) / base_htg * 100.0) if base_htg > 0 else 0.0
            pct_fan = ((fan_val - base_fan) / base_fan * 100.0) if base_fan > 0 else 0.0
            delta_unmet = unmet_val - base_unmet

            enhanced.append({
                **r,
                "pct_delta_cooling": round(pct_clg, 2),
                "pct_delta_heating": round(pct_htg, 2),
                "pct_delta_fan": round(pct_fan, 2),
                "delta_unmet_hours": round(delta_unmet, 2)
            })
        else:
            enhanced.append({
                **r,
                "pct_delta_cooling": None,
                "pct_delta_heating": None,
                "pct_delta_fan": None,
                "delta_unmet_hours": None
            })
    return enhanced


def main():
    total_cpus = os.cpu_count() or 4
    workers = max(1, total_cpus - 2)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    os.makedirs(ARCHETYPES_DIR, exist_ok=True)
    os.makedirs('data', exist_ok=True)

    print("=" * 75)
    print("STEP 1: Sizing & Generating Fixed Archetype IDFs for 4 Cities")
    print("=" * 75)
    city_idf_paths = {}
    for w in WEATHER_FILES:
        city = w["city"]
        epw_path = os.path.join(BUILDING_DIR, w["filename"])
        city_idf = os.path.join(ARCHETYPES_DIR, f"arch_{city.lower()}_fixed.idf")
        print(f"  Pre-sizing archetype for {city:10s} -> {city_idf}")
        create_and_size_archetype_idf(
            base_idf_path=BASE_IDF_PATH,
            final_idf_path=city_idf,
            epw_path=epw_path,
            wwr=0.33,
            occ_hours=10.0,
            temp_dir=os.path.join(OUTPUT_ROOT, f"temp_sizing_{city.lower()}")
        )
        city_idf_paths[city] = city_idf

    tasks = []
    for w in WEATHER_FILES:
        city = w["city"]
        epw_path = os.path.join(BUILDING_DIR, w["filename"])
        city_idf = city_idf_paths[city]
        for idx, f in enumerate(FAULT_DEFINITIONS):
            run_id = f"{city.lower()}_run_{idx:02d}_{f['fault_name']}"
            tasks.append((run_id, city, epw_path, city_idf, f, OUTPUT_ROOT))

    print("\n" + "=" * 75)
    print("STEP 2: LIMITED MULTI-WEATHER BATCH SIMULATION TEST (60 RUNS)")
    print("=" * 75)
    print(f"Weather Files  : {len(WEATHER_FILES)} cities ({', '.join([w['city'] for w in WEATHER_FILES])})")
    print(f"Scenarios/City : {len(FAULT_DEFINITIONS)} (1 baseline + 14 single faults)")
    print(f"Total Runs     : {len(tasks)}")
    print(f"Parallel Cores : {workers}")
    print("-" * 75)

    start_time = time.perf_counter()
    completed = 0
    successful = 0
    raw_results = []

    with mp.Pool(processes=workers) as pool:
        for res in pool.imap_unordered(worker_run_simulation, tasks):
            completed += 1
            status = res.get("_status", "SUCCESS")
            if status == "SUCCESS":
                successful += 1
            else:
                print(f"\n  [FAILURE] {res['run_id']}: {res.get('_error')}")

            raw_results.append(res)
            elapsed = time.perf_counter() - start_time
            rate = completed / elapsed if elapsed > 0 else 0
            pct = (completed / len(tasks)) * 100
            print(f"\rProgress: [{completed}/{len(tasks)}] ({pct:5.1f}%) | Success: {successful} | Speed: {rate*60:.1f} runs/min  ", end="", flush=True)

    print(f"\n\nAll {completed} simulations completed in {time.perf_counter() - start_time:.2f}s.")

    # Calculate 1:1 relative metrics
    clean_results = compute_deltas(raw_results)
    df = pd.DataFrame(clean_results)
    
    # Sort nicely
    df = df.sort_values(["city", "fault_name"]).reset_index(drop=True)
    
    # Save outputs
    df.to_csv(OUTPUT_CSV_PATH, index=False)
    df.to_csv(DATA_CSV_PATH, index=False)
    print(f"Saved results to:\n  - {OUTPUT_CSV_PATH}\n  - {DATA_CSV_PATH}")

    # Summary table
    print("\n" + "=" * 95)
    print(f"{'City':<10} | {'Fault Name':<24} | {'Cooling (GJ)':<12} | {'% dClg':<8} | {'Heating (GJ)':<12} | {'% dHtg':<8} | {'Fan (GJ)':<8} | {'dUnmet(h)':<8}")
    print("-" * 95)
    for _, row in df.iterrows():
        clg = f"{row['total_cooling_energy_transfer']:.2f}" if pd.notnull(row['total_cooling_energy_transfer']) else "N/A"
        htg = f"{row['total_heating_energy_transfer']:.2f}" if pd.notnull(row['total_heating_energy_transfer']) else "N/A"
        fan = f"{row['total_fan_energy_use']:.2f}" if pd.notnull(row['total_fan_energy_use']) else "N/A"
        d_clg = f"{row['pct_delta_cooling']:+.1f}%" if pd.notnull(row['pct_delta_cooling']) else "N/A"
        d_htg = f"{row['pct_delta_heating']:+.1f}%" if pd.notnull(row['pct_delta_heating']) else "N/A"
        d_unmet = f"{row['delta_unmet_hours']:+.1f}" if pd.notnull(row['delta_unmet_hours']) else "N/A"
        
        print(f"{row['city']:<10} | {row['fault_name']:<24} | {clg:<12} | {d_clg:<8} | {htg:<12} | {d_htg:<8} | {fan:<8} | {d_unmet:<8}")
    print("=" * 95)


if __name__ == "__main__":
    mp.freeze_support()
    main()
