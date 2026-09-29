"""
batch_runner_transferability.py
Parallel EnergyPlus Batch Execution Engine for Out-of-Domain Transferability Testing.

Mirrors the battle-tested multiprocessing pool architecture and live ETA/scenario
logging of generator_multi_archetype.py to eliminate transient Windows subprocess/DLL
crashes, ensure clean CSV formatting without traceback pollution, and provide real-time
progress visibility.

Integrity Rule:
  Zero modifications to existing generators, trainers, or training datasets.
"""

import os
import sys
import time
import shutil
import argparse
import traceback
import multiprocessing as mp
import pandas as pd
import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Link EnergyPlus API path
if os.path.exists(r'C:\EnergyPlusV26-1-0'):
    sys.path.insert(0, r'C:\EnergyPlusV26-1-0')

from src.core.hvac_controller import HVACController
from src.analysis.post_analysis import extract_yearly_metrics
from src.simulation.idf_modifier import (
    create_and_size_archetype_idf,
    safe_rmtree
)
from src.simulation.generator_transferability_test import (
    generate_transferability_baselines,
    generate_transferability_fault_matrix,
    compile_simulation_manifest,
    BASE_IDF_PATH,
    BASELINE_MANIFEST_PATH,
    SCENARIOS_MANIFEST_PATH
)

DATA_DIR = os.path.join('data')
OUTPUT_ROOT = os.path.join('output', 'transferability')
OUTPUT_CSV_PATH = os.path.join(DATA_DIR, 'transferability_test_outputs_15arch.csv')

FAULT_COLUMNS = [
    'leaky_damper', 'stuck_damper', 'clg_valve_stuck_open', 'clg_valve_stuck_closed',
    'htg_valve_stuck_open', 'htg_valve_stuck_closed', 'no_eco_clg', 'high_htg_limit_tmp',
    'manual_sat_reset', 'fixed_sat', 'always_on', 'no_setup',
    'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high'
]


def worker_execute_simulation(task: dict, max_retries: int = 2) -> dict:
    """
    Process-isolated worker task executed via multiprocessing.Pool.
    Includes automated retry on transient EnergyPlus C-runtime errors.
    """
    run_id = task["run_id"]
    output_root = task.get("output_root", OUTPUT_ROOT)
    worker_dir = os.path.join(output_root, run_id)
    worker_dir_abs = os.path.abspath(worker_dir)
    epw_abs = os.path.abspath(task["epw_path"])
    idf_abs = os.path.abspath(task["idf_path"])

    fault_cfg = {}
    for f in FAULT_COLUMNS:
        val = float(task.get(f, 0.0) or 0.0)
        if val > 0:
            fault_cfg[f] = val

    baseline_cfg = {
        'sat_reset': True,
        'economizer': True,
        'fan_flow_reset': True,
        'occ_hours': float(task["occ_hours"])
    }

    last_error = ""
    for attempt in range(max_retries + 1):
        safe_rmtree(worker_dir_abs)
        os.makedirs(worker_dir_abs, exist_ok=True)
        orig_cwd = os.getcwd()

        try:
            os.chdir(worker_dir_abs)
            sim_controller = HVACController(baseline_config=baseline_cfg, fault_config=fault_cfg)
            state = sim_controller.api.state_manager.new_state()

            sim_controller.api.runtime.callback_after_predictor_before_hvac_managers(
                state, sim_controller.timestep_callback  # type: ignore[arg-type]
            )
            sim_controller.api.runtime.set_console_output_status(state, False)

            args = ['-w', epw_abs, '-d', worker_dir_abs, '-x', idf_abs]
            rc = sim_controller.api.runtime.run_energyplus(state, args)

            sim_controller.api.state_manager.delete_state(state)

            if rc == 0:
                parsed = extract_yearly_metrics(worker_dir_abs)
                os.chdir(orig_cwd)
                safe_rmtree(worker_dir_abs)
                return {
                    **task,
                    "total_cooling_energy_transfer": parsed["annual_cooling_coil_energy_gj"],
                    "total_heating_energy_transfer": parsed["annual_heating_total_energy_gj"],
                    "total_fan_energy_use": parsed["annual_fan_electricity_gj"],
                    "unmet_occupied_hours": parsed["total_occupied_unmet_hours"],
                    "_status": "SUCCESS",
                    "_error": ""
                }
            else:
                last_error = f"EnergyPlus returned exit code {rc}"

        except Exception as e:
            last_error = f"{type(e).__name__}: {str(e)}"
        finally:
            os.chdir(orig_cwd)
            safe_rmtree(worker_dir_abs)

        if attempt < max_retries:
            time.sleep(0.5 * (attempt + 1))

    return {
        **task,
        "total_cooling_energy_transfer": None,
        "total_heating_energy_transfer": None,
        "total_fan_energy_use": None,
        "unmet_occupied_hours": None,
        "_status": "FAILED",
        "_error": last_error
    }


def compute_relative_targets(fault_row: dict, base_metrics: dict) -> dict:
    """
    Computes percentage delta targets relative to the matched baseline.
    Applies denominator clamping >= 10.0 hrs on unmet occupied hours.
    """
    E_clg_f = fault_row.get("total_cooling_energy_transfer")
    E_htg_f = fault_row.get("total_heating_energy_transfer")
    E_fan_f = fault_row.get("total_fan_energy_use")
    H_unmet_f = fault_row.get("unmet_occupied_hours")

    E_clg_b = base_metrics.get("total_cooling_energy_transfer", 0.0) or 0.0
    E_htg_b = base_metrics.get("total_heating_energy_transfer", 0.0) or 0.0
    E_fan_b = base_metrics.get("total_fan_energy_use", 0.0) or 0.0
    H_unmet_b = base_metrics.get("unmet_occupied_hours", 0.0) or 0.0

    pct_clg = ((E_clg_f - E_clg_b) / E_clg_b * 100.0) if (E_clg_f is not None and E_clg_b > 0) else 0.0
    pct_htg = ((E_htg_f - E_htg_b) / E_htg_b * 100.0) if (E_htg_f is not None and E_htg_b > 0) else 0.0
    pct_fan = ((E_fan_f - E_fan_b) / E_fan_b * 100.0) if (E_fan_f is not None and E_fan_b > 0) else 0.0

    if H_unmet_f is not None:
        delta_unmet = H_unmet_f - H_unmet_b
        safe_base_unmet = max(H_unmet_b, 10.0)
        pct_unmet = (delta_unmet / safe_base_unmet) * 100.0
    else:
        delta_unmet = 0.0
        pct_unmet = 0.0

    return {
        "base_cooling_energy": round(float(E_clg_b), 4),
        "base_heating_energy": round(float(E_htg_b), 4),
        "base_fan_energy": round(float(E_fan_b), 4),
        "base_unmet_hours": round(float(H_unmet_b), 2),
        "pct_delta_cooling": round(float(pct_clg), 4),
        "pct_delta_heating": round(float(pct_htg), 4),
        "pct_delta_fan": round(float(pct_fan), 4),
        "pct_delta_unmet_hours": round(float(pct_unmet), 4),
        "delta_unmet_hours": round(float(delta_unmet), 4),
        "status": "SUCCESS"
    }


def run_batch_transferability(
    manifest_csv: str = SCENARIOS_MANIFEST_PATH,
    output_csv: str = OUTPUT_CSV_PATH,
    max_workers: int | None = None,
    max_runs: int | None = None,
    resume: bool = True
):
    """
    Main batch runner orchestrator matching generator_multi_archetype multiprocessing pool.
    """
    total_cpus = os.cpu_count() or 4
    if max_workers is None or max_workers <= 0:
        max_workers = max(1, min(8, total_cpus - 1))
    else:
        max_workers = min(max_workers, total_cpus)

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    print("=" * 80)
    print("FIA RESEARCH PIPELINE: TRANSFERABILITY PARALLEL BATCH RUNNER")
    print("=" * 80)
    print(f"System CPU Cores    : {total_cpus}")
    print(f"Allocated Workers   : {max_workers} Cores")
    print(f"Manifest Path       : {manifest_csv}")
    print(f"Output Dataset Path : {output_csv}")

    # 1. Load or Generate Simulation Manifest
    if not os.path.exists(manifest_csv):
        print("\nManifest not found. Generating fresh transferability manifest...")
        baselines = generate_transferability_baselines()
        singles, slices, _ = generate_transferability_fault_matrix()
        df_manifest = compile_simulation_manifest(baselines, singles, slices)
    else:
        df_manifest = pd.read_csv(manifest_csv)

    total_manifest_runs = len(df_manifest)

    # 2. Verify Baseline Archetype IDFs exist
    print("\n[Phase 1] Verifying Baseline Archetype IDFs...")
    df_base = pd.read_csv(BASELINE_MANIFEST_PATH)
    for _, b_row in df_base.iterrows():
        arch_id = b_row["archetype_id"]
        idf_path = b_row["idf_path"]
        if not os.path.exists(idf_path):
            print(f"  • Sizing {arch_id} ({b_row['city']}, Tier {b_row['vintage_tier']})...")
            create_and_size_archetype_idf(
                base_idf_path=BASE_IDF_PATH,
                final_idf_path=idf_path,
                epw_path=b_row["epw_path"],
                wwr=float(b_row["wwr"]),
                occ_hours=float(b_row["occ_hours"]),
                aspect_ratio=b_row.get("aspect_ratio_name", "base_15x15"),
                r_val_wall=float(b_row["r_val_wall"]),
                r_val_roof=float(b_row["r_val_roof"]),
                u_val_win=float(b_row["u_val_win"]),
                shgc_win=float(b_row["shgc_win"]),
                is_top_floor=True,
                temp_dir=os.path.join(OUTPUT_ROOT, "temp_sizing", arch_id)
            )
        else:
            print(f"  • {arch_id} IDF verified -> {idf_path}")

    # 3. Check for Existing Checkpoint (Resume)
    already_done_run_ids = set()
    completed_records = []
    baseline_cache = {}

    if resume and os.path.exists(output_csv) and os.path.getsize(output_csv) > 0:
        try:
            df_existing = pd.read_csv(output_csv)
            # Only keep valid SUCCESS runs
            if "status" in df_existing.columns:
                df_existing = df_existing[df_existing["status"] == "SUCCESS"]

            for _, r in df_existing.iterrows():
                r_dict = r.to_dict()
                run_id = str(r_dict["run_id"])
                already_done_run_ids.add(run_id)
                completed_records.append(r_dict)
                if r_dict["scenario_type"] == "baseline":
                    baseline_cache[r_dict["archetype_id"]] = r_dict

            print(f"\n[Resume Checkpoint Detected]")
            print(f"  • Completed Valid Simulations : {len(already_done_run_ids)}")
            print(f"  • Pre-loaded Baseline References: {len(baseline_cache)} archetypes")
        except Exception as e:
            print(f"[Resume Warning] Could not parse existing CSV: {e}")

    # 4. Prepare Task Queue
    # Order: Baseline runs first across all baselines, then fault scenarios
    manifest_records = df_manifest.to_dict("records")
    if max_runs and max_runs > 0:
        manifest_records = manifest_records[:max_runs]

    baseline_tasks = [r for r in manifest_records if r["scenario_type"] == "baseline" and str(r["run_id"]) not in already_done_run_ids]
    fault_tasks = [r for r in manifest_records if r["scenario_type"] != "baseline" and str(r["run_id"]) not in already_done_run_ids]

    tasks_to_run = baseline_tasks + fault_tasks
    for t in tasks_to_run:
        t["output_root"] = OUTPUT_ROOT

    already_completed = len(already_done_run_ids)
    total_sims = total_manifest_runs if not max_runs else (already_completed + len(tasks_to_run))
    completed_count = already_completed
    success_count = completed_count

    print(f"\nTotal Matrix Simulations    : {total_manifest_runs}")
    print(f"Already Completed           : {already_completed}")
    print(f"Pending Simulations to Run  : {len(tasks_to_run)}")
    print("-" * 80)

    if not tasks_to_run:
        print("[SUCCESS] All simulations in matrix have already been completed!")
        return

    # Master Column Schema (Clean and structured)
    meta_cols = [
        "run_id", "archetype_id", "city", "station_code", "climate_zone", "vintage_tier",
        "slice_id", "scenario_id", "scenario_type", "scenario_desc",
        "aspect_ratio_name", "aspect_ratio", "floor_area_m2", "wwr", "occ_hours",
        "r_val_wall", "r_val_roof", "u_val_win", "shgc_win",
        "epw_filename", "epw_path", "idf_path", "hdd18", "cdd10"
    ]
    raw_energy_cols = ["total_cooling_energy_transfer", "total_heating_energy_transfer", "total_fan_energy_use", "unmet_occupied_hours"]
    base_ref_cols = ["base_cooling_energy", "base_heating_energy", "base_fan_energy", "base_unmet_hours"]
    relative_target_cols = ["pct_delta_cooling", "pct_delta_heating", "pct_delta_fan", "pct_delta_unmet_hours", "delta_unmet_hours", "status"]
    all_ordered_cols = meta_cols + FAULT_COLUMNS + raw_energy_cols + base_ref_cols + relative_target_cols

    def save_checkpoint():
        if completed_records:
            df_out = pd.DataFrame(completed_records)
            existing_cols = [c for c in all_ordered_cols if c in df_out.columns]
            df_out = df_out.reindex(columns=existing_cols)
            temp_csv = output_csv + ".tmp"
            df_out.to_csv(temp_csv, index=False)
            if os.path.exists(output_csv):
                os.replace(temp_csv, output_csv)
            else:
                os.rename(temp_csv, output_csv)

    start_time = time.perf_counter()
    new_completed = 0
    new_success = 0
    pending_fault_results = []
    last_save_time = time.perf_counter()
    save_batch_size = 15
    save_interval_sec = 20.0
    new_since_save = 0

    try:
        with mp.Pool(processes=max_workers) as pool:
            for res in pool.imap_unordered(worker_execute_simulation, tasks_to_run):
                completed_count += 1
                new_completed += 1
                new_since_save += 1

                status = res.pop("_status", "SUCCESS")
                error = res.pop("_error", "")
                arch_id = res["archetype_id"]
                scen_type = res["scenario_type"]
                scen_desc = res["scenario_desc"]

                if status == "SUCCESS":
                    success_count += 1
                    new_success += 1

                    if scen_type == "baseline":
                        baseline_cache[arch_id] = res
                        rel_targets = compute_relative_targets(res, res)
                        clean_row = {**res, **rel_targets}
                        completed_records.append(clean_row)

                        # Flush any pending fault runs for this archetype
                        still_pending = []
                        for p in pending_fault_results:
                            if p["archetype_id"] == arch_id:
                                p_targets = compute_relative_targets(p, baseline_cache[arch_id])
                                completed_records.append({**p, **p_targets})
                            else:
                                still_pending.append(p)
                        pending_fault_results = still_pending
                    else:
                        if arch_id in baseline_cache:
                            rel_targets = compute_relative_targets(res, baseline_cache[arch_id])
                            clean_row = {**res, **rel_targets}
                            completed_records.append(clean_row)
                        else:
                            pending_fault_results.append(res)
                else:
                    print(f"\n  [WARNING] Run {res['run_id']} ({arch_id} - {scen_desc}) failed: {error}")

                # Progress & ETA calculation
                now = time.perf_counter()
                elapsed = now - start_time
                sims_per_sec = new_completed / elapsed if elapsed > 0 else 0
                rem_sec = (len(tasks_to_run) - new_completed) / sims_per_sec if sims_per_sec > 0 else 0

                rem_m, rem_s = divmod(int(rem_sec), 60)
                rem_h, rem_m = divmod(rem_m, 60)
                eta_str = f"{rem_h:02d}h:{rem_m:02d}m:{rem_s:02d}s" if rem_h > 0 else f"{rem_m:02d}m:{rem_s:02d}s"
                pct = (completed_count / total_sims) * 100

                # Live progress bar with running details
                status_short = f"[{arch_id}] {scen_desc[:25]}"
                print(
                    f"\rProgress: [{completed_count}/{total_sims}] ({pct:5.1f}%) | "
                    f"Success: {success_count} | Speed: {sims_per_sec*60:4.1f} sims/min | ETA: {eta_str} | {status_short:<32} ",
                    end="", flush=True
                )

                # Periodic atomic checkpoint save
                if new_since_save >= save_batch_size or (now - last_save_time) > save_interval_sec:
                    save_checkpoint()
                    new_since_save = 0
                    last_save_time = now

    except KeyboardInterrupt:
        print("\n\n[INTERRUPT] Terminating simulation pool and flushing completed records...")
        save_checkpoint()
        print(f"[CHECKPOINT] Saved {len(completed_records)} completed runs to {output_csv}.")
        sys.exit(0)

    # Final checkpoint save
    save_checkpoint()
    total_wall_time = time.perf_counter() - start_time
    print("\n\n" + "=" * 80)
    print("FIA TRANSFERABILITY BATCH SIMULATION COMPLETED!")
    print(f"Total Simulations Saved: {len(completed_records)}")
    print(f"Successful Simulations : {success_count}")
    print(f"Total Wall-Clock Time  : {total_wall_time/60:.2f} minutes")
    print(f"Output Dataset Saved To: {output_csv}")
    print("=" * 80)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Transferability EnergyPlus Batch Runner")
    parser.add_argument('--manifest', type=str, default=SCENARIOS_MANIFEST_PATH, help="Simulation manifest CSV")
    parser.add_argument('--output', type=str, default=OUTPUT_CSV_PATH, help="Output results CSV")
    parser.add_argument('--num-workers', type=int, default=None, help="Number of concurrent worker processes")
    parser.add_argument('--max-runs', type=int, default=None, help="Limit number of runs for testing/pilot")
    parser.add_argument('--no-resume', action='store_true', help="Disable resume and overwrite")
    args = parser.parse_args()

    run_batch_transferability(
        manifest_csv=args.manifest,
        output_csv=args.output,
        max_workers=args.num_workers,
        max_runs=args.max_runs,
        resume=(not args.no_resume)
    )
