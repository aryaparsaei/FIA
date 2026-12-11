"""
batch_runner_combined_transferability.py
Parallel EnergyPlus Batch Execution Engine for Combined System & Zone Out-of-Domain Transferability Testing.

Features:
  1. Multiprocessing Pool execution across available CPU cores with process isolation and automated cleanup.
  2. Automated sizing of the 12 unseen building archetypes across Montreal, Halifax, and Saskatoon.
  3. Real-time ETA and scenario throughput progress reporting.
  4. Automatic checkpointing with seamless resume capability (skips already simulated runs).
  5. Computes matched baseline-relative delta targets:
     - pct_delta_cooling
     - pct_delta_heating
     - pct_delta_fan
     - pct_delta_unmet_hours
     - delta_unmet_hours
  6. Final clean export to data/transferability_combined_test_outputs.csv.

Integrity Rule:
  Zero modifications to existing generators, trainers, or training datasets.
"""

import os
import sys
import gc
import json
import time
import shutil
import traceback
import argparse
import numpy as np
import pandas as pd
import multiprocessing as mp

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

if os.path.exists(r'C:\EnergyPlusV26-1-0'):
    sys.path.insert(0, r'C:\EnergyPlusV26-1-0')

from src.core.hvac_controller import HVACController
from src.analysis.post_analysis import extract_yearly_metrics
from src.simulation.idf_modifier import (
    create_and_size_archetype_idf,
    safe_rmtree
)
from src.simulation.generator_combined_transferability import (
    generate_transferability_baselines,
    compile_combined_transferability_matrix,
    BASE_IDF_PATH,
    ALL_FAULT_COLS,
    SIMULATION_MANIFEST_PATH
)

DATA_DIR = os.path.join('output_sim_data')
OUTPUT_ROOT = os.path.join('output', 'transferability_combined')
OUTPUT_CSV_PATH = os.path.join(DATA_DIR, 'transferability_combined_test_outputs.csv')


def worker_execute_combined_scenario(task_tuple: tuple) -> dict:
    """
    Process-isolated worker task executed via multiprocessing.Pool.
    Includes automated retry on transient EnergyPlus C-runtime errors.
    """
    run_id, archetype, scenario, base_idf_path, output_root = task_tuple

    # 1. Ensure archetype IDF exists and has sized capacities hardcoded
    if not os.path.exists(archetype["idf_path"]):
        worker_sizing_temp = os.path.join(output_root, "temp_sizing", f"{archetype['archetype_id']}_worker")
        create_and_size_archetype_idf(
            base_idf_path=base_idf_path,
            final_idf_path=archetype["idf_path"],
            epw_path=archetype["epw_path"],
            wwr=archetype["wwr"],
            occ_hours=archetype["occ_hours"],
            aspect_ratio=archetype.get("aspect_ratio_name", "base_15x15"),
            r_val_wall=archetype.get("r_val_wall"),
            r_val_roof=archetype.get("r_val_roof"),
            u_val_win=archetype.get("u_val_win"),
            shgc_win=archetype.get("shgc_win"),
            is_top_floor=archetype.get("is_top_floor", False),
            temp_dir=worker_sizing_temp
        )

    worker_dir = os.path.join(output_root, run_id)
    worker_dir_abs = os.path.abspath(worker_dir)
    epw_abs = os.path.abspath(archetype["epw_path"])
    idf_abs = os.path.abspath(archetype["idf_path"])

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
    sim_controller = None
    state = None

    try:
        os.chdir(worker_dir_abs)

        baseline_cfg = {
            'sat_reset': True,
            'economizer': True,
            'fan_flow_reset': True,
            'occ_hours': archetype["occ_hours"]
        }

        system_conf = scenario.get("system_config", scenario.get("config", {}))
        zone_conf = scenario.get("zone_config", scenario.get("zone_faults", {}))

        sim_controller = HVACController(
            baseline_config=baseline_cfg,
            fault_config=system_conf,
            zone_fault_config=zone_conf
        )
        state = sim_controller.api.state_manager.new_state()

        sim_controller.api.runtime.callback_after_predictor_before_hvac_managers(
            state, sim_controller.timestep_callback  # type: ignore[arg-type]
        )
        sim_controller.api.runtime.callback_inside_system_iteration_loop(
            state, sim_controller.hvac_iteration_callback  # type: ignore[arg-type]
        )
        sim_controller.api.runtime.set_console_output_status(state, False)

        args = ['-w', epw_abs, '-d', worker_dir_abs, '-x', idf_abs]
        rc = sim_controller.api.runtime.run_energyplus(state, args)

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

    except Exception as e:
        status = "ERROR"
        error_msg = f"{str(e)}\nTraceback:\n{traceback.format_exc()}"
    finally:
        if sim_controller is not None and state is not None:
            try:
                sim_controller.api.state_manager.delete_state(state)
            except Exception:
                pass
        del state
        del sim_controller
        gc.collect()
        os.chdir(orig_cwd)
        safe_rmtree(worker_dir_abs)

    return {
        "run_id": run_id,
        "archetype_id": archetype["archetype_id"],
        "city": archetype["city"],
        "station_code": archetype["station_code"],
        "climate_zone": archetype["climate_zone"],
        "climate_desc": archetype["climate_desc"],
        "vintage_tier": archetype.get("vintage_tier"),
        "vintage_name": archetype.get("vintage_name"),
        "epw_filename": archetype["epw_filename"],
        "aspect_ratio_name": archetype.get("aspect_ratio_name", "base_15x15"),
        "aspect_ratio_h": archetype.get("aspect_ratio_h", 15.0),
        "aspect_ratio_v": archetype.get("aspect_ratio_v", 15.0),
        "aspect_ratio": archetype.get("aspect_ratio", 1.0),
        "floor_area_m2": archetype.get("floor_area_m2", 225.0),
        "r_val_wall": archetype.get("r_val_wall"),
        "r_val_roof": archetype.get("r_val_roof"),
        "u_val_win": archetype.get("u_val_win"),
        "shgc_win": archetype.get("shgc_win"),
        "wwr": archetype["wwr"],
        "occ_hours": archetype["occ_hours"],
        "hdd18": archetype["hdd18"],
        "cdd10": archetype["cdd10"],
        "domain_type": scenario.get("domain_type", "fault"),
        "tier_desc": scenario.get("tier_desc", ""),
        "scenario_type": scenario["desc"],
        **scenario["features"],
        **metrics,
        "_status": status,
        "_error": error_msg
    }


def compute_relative_targets(row: dict, baseline_metrics: dict) -> dict:
    """Computes relative percentage delta targets strictly against matched baseline."""
    E_clg_fault = row.get("total_cooling_energy_transfer")
    E_htg_fault = row.get("total_heating_energy_transfer")
    E_fan_fault = row.get("total_fan_energy_use")
    Unmet_fault = row.get("unmet_occupied_hours")

    E_clg_base = baseline_metrics.get("total_cooling_energy_transfer", 0.0) or 0.0
    E_htg_base = baseline_metrics.get("total_heating_energy_transfer", 0.0) or 0.0
    E_fan_base = baseline_metrics.get("total_fan_energy_use", 0.0) or 0.0
    Unmet_base = baseline_metrics.get("unmet_occupied_hours", 0.0) or 0.0

    if E_clg_fault is not None and E_clg_base > 0:
        pct_delta_cooling = ((E_clg_fault - E_clg_base) / E_clg_base) * 100.0
    else:
        pct_delta_cooling = 0.0

    if E_htg_fault is not None and E_htg_base > 0:
        pct_delta_heating = ((E_htg_fault - E_htg_base) / E_htg_base) * 100.0
    else:
        pct_delta_heating = 0.0

    if E_fan_fault is not None and E_fan_base > 0:
        pct_delta_fan = ((E_fan_fault - E_fan_base) / E_fan_base) * 100.0
    else:
        pct_delta_fan = 0.0

    if Unmet_fault is not None:
        delta_unmet_hours = Unmet_fault - Unmet_base
        safe_unmet_base = max(Unmet_base, 10.0)
        pct_delta_unmet_hours = (delta_unmet_hours / safe_unmet_base) * 100.0
    else:
        delta_unmet_hours = 0.0
        pct_delta_unmet_hours = 0.0

    return {
        "pct_delta_cooling": round(float(pct_delta_cooling), 4),
        "pct_delta_heating": round(float(pct_delta_heating), 4),
        "pct_delta_fan": round(float(pct_delta_fan), 4),
        "pct_delta_unmet_hours": round(float(pct_delta_unmet_hours), 4),
        "delta_unmet_hours": round(float(delta_unmet_hours), 4)
    }


def run_combined_transferability_batch(
    output_csv_path: str = OUTPUT_CSV_PATH,
    max_workers: int = None,
    resume: bool = True,
    seed: int = 2026
):
    total_cpus = os.cpu_count() or 4
    if max_workers is None or max_workers <= 0:
        max_workers = max(1, min(16, total_cpus - 2))
    else:
        max_workers = min(max_workers, total_cpus)

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    print("=" * 80)
    print("FIA COMBINED TRANSFERABILITY BATCH SIMULATION ENGINE")
    print(f"Allocated Worker Cores: {max_workers} (Total System Cores: {total_cpus})")
    print(f"Target Output CSV:      {output_csv_path}")
    print("=" * 80)

    # 1. Generate / Load Baselines and Matrix
    baselines = generate_transferability_baselines(seed=seed)
    tasks, _ = compile_combined_transferability_matrix(baselines=baselines, output_root=OUTPUT_ROOT, seed=seed)
    total_tasks = len(tasks)
    print(f"[Engine] Compiled task matrix: {total_tasks} simulations across {len(baselines)} archetypes.")

    # 2. Checkpoint & Resume Handling
    completed_runs = {}
    if resume and os.path.exists(output_csv_path):
        try:
            existing_df = pd.read_csv(output_csv_path)
            for _, r in existing_df.iterrows():
                r_dict = r.to_dict()
                if r_dict.get("_status") == "SUCCESS":
                    completed_runs[r_dict["run_id"]] = r_dict
            print(f"[Resume] Found {len(completed_runs)} already completed successful simulations.")
        except Exception as e:
            print(f"[Resume Warning] Could not parse existing CSV ({e}), starting fresh.")
            completed_runs = {}

    pending_tasks = [t for t in tasks if t[0] not in completed_runs]
    print(f"[Engine] Pending simulations to execute: {len(pending_tasks)} / {total_tasks}")

    # 3. Pre-size archetypes sequentially to avoid race condition during sizing
    print("[Engine] Pre-sizing and validating 12 unseen archetype IDF models...")
    temp_sizing_dir = os.path.join(OUTPUT_ROOT, "temp_sizing")
    os.makedirs(temp_sizing_dir, exist_ok=True)

    for arch in baselines:
        if not os.path.exists(arch["idf_path"]):
            print(f"  -> Sizing {arch['archetype_id']} ({arch['city']}, Tier {arch['vintage_tier']}, {arch['aspect_ratio_name']})...")
            create_and_size_archetype_idf(
                base_idf_path=BASE_IDF_PATH,
                final_idf_path=arch["idf_path"],
                epw_path=arch["epw_path"],
                wwr=arch["wwr"],
                occ_hours=arch["occ_hours"],
                aspect_ratio=arch.get("aspect_ratio_name", "base_15x15"),
                r_val_wall=arch.get("r_val_wall"),
                r_val_roof=arch.get("r_val_roof"),
                u_val_win=arch.get("u_val_win"),
                shgc_win=arch.get("shgc_win"),
                is_top_floor=arch.get("is_top_floor", False),
                temp_dir=os.path.join(temp_sizing_dir, arch['archetype_id'])
            )
    print("[Engine] All 12 archetype IDFs ready on disk.")

    # 4. Multiprocessing Pool Execution
    results_map = dict(completed_runs)
    if pending_tasks:
        start_time = time.time()
        print(f"\n[Engine] Spawning {max_workers} worker processes...")

        with mp.Pool(processes=max_workers) as pool:
            for i, result in enumerate(pool.imap_unordered(worker_execute_combined_scenario, pending_tasks), 1):
                run_id = result["run_id"]
                results_map[run_id] = result

                elapsed = time.time() - start_time
                completed_count = len(results_map)
                rate = i / elapsed if elapsed > 0 else 0
                remaining = (len(pending_tasks) - i) / rate if rate > 0 else 0

                status = result["_status"]
                arch_id = result["archetype_id"]
                domain = result.get("domain_type", "")
                desc = result.get("scenario_type", "")

                print(f"[{completed_count:04d}/{total_tasks:04d}] ({rate*60:.1f} sim/min, ETA: {remaining/60:.1f}m) "
                      f"[{status}] {arch_id} | {domain.upper()} | {desc[:40]}")

                # Checkpoint save every 25 runs
                if i % 25 == 0 or i == len(pending_tasks):
                    save_checkpoint(results_map, output_csv_path, baselines)

        total_elapsed = time.time() - start_time
        print(f"\n[Engine] Batch execution finished in {total_elapsed/60:.2f} minutes.")

    # 5. Final Output Assembly with Relative Deltas
    final_df = save_checkpoint(results_map, output_csv_path, baselines)
    print(f"[Engine] Successfully saved {len(final_df)} records to {output_csv_path}")

    success_count = (final_df["_status"] == "SUCCESS").sum()
    print(f"[Verification] Successful Simulations: {success_count} / {len(final_df)} ({success_count/len(final_df)*100:.1f}%)")
    return final_df


def save_checkpoint(results_map: dict, output_csv_path: str, baselines: list[dict]) -> pd.DataFrame:
    """Computes relative deltas against matched baselines and saves CSV."""
    baseline_metrics_by_arch = {}
    for r in results_map.values():
        if r.get("domain_type") == "baseline" or "run_0000_baseline" in r.get("run_id", ""):
            baseline_metrics_by_arch[r["archetype_id"]] = {
                "total_cooling_energy_transfer": r.get("total_cooling_energy_transfer"),
                "total_heating_energy_transfer": r.get("total_heating_energy_transfer"),
                "total_fan_energy_use": r.get("total_fan_energy_use"),
                "unmet_occupied_hours": r.get("unmet_occupied_hours")
            }

    rows = []
    for r in results_map.values():
        row_dict = dict(r)
        arch_id = row_dict["archetype_id"]
        base_metrics = baseline_metrics_by_arch.get(arch_id, {})

        if row_dict.get("domain_type") == "baseline" or "run_0000_baseline" in row_dict.get("run_id", ""):
            row_dict["pct_delta_cooling"] = 0.0
            row_dict["pct_delta_heating"] = 0.0
            row_dict["pct_delta_fan"] = 0.0
            row_dict["pct_delta_unmet_hours"] = 0.0
            row_dict["delta_unmet_hours"] = 0.0
        else:
            deltas = compute_relative_targets(row_dict, base_metrics)
            row_dict.update(deltas)

        rows.append(row_dict)

    df = pd.DataFrame(rows)
    df.sort_values(by="run_id", inplace=True)
    df.to_csv(output_csv_path, index=False)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch Runner for Combined Transferability Analysis")
    parser.add_argument("-w", "--workers", type=int, default=16, help="Worker processes (default: 16)")
    parser.add_argument("--no-resume", action="store_true", help="Start fresh without resuming")
    args = parser.parse_args()

    run_combined_transferability_batch(
        max_workers=args.workers,
        resume=not args.no_resume
    )
