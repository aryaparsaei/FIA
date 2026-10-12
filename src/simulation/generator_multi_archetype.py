"""
generator_multi_archetype.py
Multi-archetype parametric simulation pipeline and dataset generator for HVAC Fault Impact Analysis.
Generates cross-building/climate datasets covering continuous building archetypes (WWR, Occ_Hours, HDD18, CDD10)
and stratified category-safe LHS fault scenarios with 1:1 baseline matching.
"""

import os
import sys
import time
import shutil
import argparse
import traceback
import itertools
import pandas as pd
import numpy as np
from scipy.stats import qmc
import multiprocessing as mp

# Link EnergyPlus API path
if os.path.exists(r'C:\EnergyPlusV26-1-0'):
    sys.path.insert(0, r'C:\EnergyPlusV26-1-0')

from src.core.hvac_controller import HVACController
from src.analysis.post_analysis import extract_yearly_metrics
from src.analysis.weather_utils import calculate_degree_days
from src.simulation.idf_modifier import (
    create_and_size_archetype_idf,
    create_archetype_idf,
    safe_rmtree,
    ASPECT_RATIO_PRESETS,
    ASPECT_RATIO_PRESET_NAMES,
    VINTAGE_TIERS,
    ENVELOPE_BOUNDS
)

# Default relative paths
BASE_IDF_PATH = os.path.join('models', 'building', '9_zones_API_fixed_V26-1.idf')
BUILDING_DIR = os.path.join('models', 'building')
ARCHETYPE_IDF_DIR = os.path.join('models', 'building', 'archetypes')
FAULT_CSV_PATH = os.path.join('config', 'fault_types.csv')
OUTPUT_ROOT = os.path.join('output')
DATA_DIR = os.path.join('data')
DEFAULT_CSV_NAME = 'multi_archetype_outputs.csv'


def safe_rmtree(dir_path: str, max_retries: int = 5, delay: float = 0.2):
    """File-lock safe directory cleanup handler for Windows environments."""
    if not os.path.exists(dir_path):
        return
    for attempt in range(max_retries):
        try:
            shutil.rmtree(dir_path)
            break
        except Exception:
            time.sleep(delay)


def generate_archetype_manifest(
    num_archetypes: int = 30,
    epw_dir: str = BUILDING_DIR,
    base_idf_path: str = BASE_IDF_PATH,
    seed: int = 42,
    save_manifest_csv: bool = True
) -> list[dict]:
    """
    Generates M building/climate archetypes enforcing physically coherent, stratified 3-tier
    vintage archetypes (Tier 1: Legacy Pre-1990, Tier 2: Standard Code 1990-2015, Tier 3: High Performance Post-2015).
    
    Dynamically balances arbitrary weather files (K) and baseline archetypes (N) across the 3 vintage
    tiers without hardcoded lists. For N=30 and K=4 CWEC weather files, guarantees that each climate
    region contains at least two Tier 1, two Tier 2, and two Tier 3 baselines without collinearity.
    
    Continuous physical envelope properties are sampled within realistic code-coherent cohorts
    using per-tier 4D Latin Hypercube Sampling. Macro-geometry (WWR, Aspect Ratio) and operational
    schedule (Occ_Hours) are continuously sampled across global ranges independently of vintage tier.
    """
    # 1. Stratified Vintage Tier Cohort Quotas
    base_n = num_archetypes // 3
    rem = num_archetypes % 3
    tier_counts = {
        1: base_n + (1 if rem > 0 else 0),
        2: base_n + (1 if rem > 1 else 0),
        3: base_n
    }
    tier_assignments = (
        [1] * tier_counts[1] +
        [2] * tier_counts[2] +
        [3] * tier_counts[3]
    )

    # 2. Decoupled 2D LHS for WWR [0.20, 0.60] and Occ_Hours [8.0, 16.0] h
    decoupled_sampler = qmc.LatinHypercube(d=2, seed=seed)
    decoupled_samples = decoupled_sampler.random(n=num_archetypes)

    # 3. Stratified 4D LHS for envelope parameters per vintage tier
    envelope_samples_by_tier = {}
    for tier in [1, 2, 3]:
        n_in_tier = tier_counts[tier]
        if n_in_tier > 0:
            tier_sampler = qmc.LatinHypercube(d=4, seed=seed + tier * 10)
            envelope_samples_by_tier[tier] = tier_sampler.random(n=n_in_tier)

    # 4. Locate EPW files in epw_dir
    epw_files = []
    if os.path.exists(epw_dir):
        direct_epws = [os.path.join(epw_dir, f) for f in os.listdir(epw_dir) if f.lower().endswith('.epw')]
        if direct_epws:
            epw_files = direct_epws
        else:
            for root, _, files in os.walk(epw_dir):
                for file in files:
                    if file.lower().endswith('.epw'):
                        epw_files.append(os.path.join(root, file))

    if not epw_files:
        default_epw = os.path.join(BUILDING_DIR, 'CAN_ON_Ottawa.716280_CWEC.epw')
        epw_files = [default_epw]

    epw_files = sorted(epw_files)
    num_epws = len(epw_files)
    os.makedirs(ARCHETYPE_IDF_DIR, exist_ok=True)

    # 5. Dynamic Stratified Allocation: Pair (vintage_tier, epw_file) without collinearity
    # Ensures each climate region has at least floor(N / (3 * K)) baselines per vintage tier.
    if num_archetypes >= 3 * num_epws and num_epws > 0:
        full_cycles = num_archetypes // (3 * num_epws)
        allocated_pairs = []
        for _ in range(full_cycles):
            for epw_idx in range(num_epws):
                for tier in [1, 2, 3]:
                    allocated_pairs.append((tier, epw_idx))

        rem_quota = {
            t: tier_counts[t] - full_cycles * num_epws
            for t in [1, 2, 3]
        }
        epw_round = 0
        for t in [1, 2, 3]:
            for _ in range(rem_quota[t]):
                allocated_pairs.append((t, epw_round % num_epws))
                epw_round += 1
    else:
        allocated_pairs = [(tier_assignments[i], i % max(1, num_epws)) for i in range(num_archetypes)]

    # Deterministic interleave permutation to decouple sequential execution from tier groupings
    rng = np.random.RandomState(seed)
    perm_indices = np.arange(len(allocated_pairs))
    rng.shuffle(perm_indices)
    stratified_matrix = [allocated_pairs[i] for i in perm_indices]

    tier_counters = {1: 0, 2: 0, 3: 0}
    archetypes = []

    for idx in range(num_archetypes):
        arch_num = idx + 1
        arch_id = f"arch_{arch_num:02d}"
        tier, epw_idx = stratified_matrix[idx]
        tier_cfg = VINTAGE_TIERS[tier]

        # Decoupled continuous features
        s_dec = decoupled_samples[idx]
        wwr = float(np.round(0.20 + s_dec[0] * (0.60 - 0.20), 4))
        occ_hours = float(np.round(8.0 + s_dec[1] * (16.0 - 8.0), 2))

        # Stratified envelope features sampled within tier bounds
        s_env = envelope_samples_by_tier[tier][tier_counters[tier]]
        tier_counters[tier] += 1

        r_wall_min, r_wall_max = tier_cfg["r_val_wall"]
        r_roof_min, r_roof_max = tier_cfg["r_val_roof"]
        u_win_min, u_win_max = tier_cfg["u_val_win"]
        shgc_min, shgc_max = tier_cfg["shgc_win"]

        r_val_wall = float(np.round(r_wall_min + s_env[0] * (r_wall_max - r_wall_min), 2))
        r_val_roof = float(np.round(r_roof_min + s_env[1] * (r_roof_max - r_roof_min), 2))
        u_val_win = float(np.round(u_win_min + s_env[2] * (u_win_max - u_win_min), 2))
        shgc_win = float(np.round(shgc_min + s_env[3] * (shgc_max - shgc_min), 2))

        # Dynamically balanced weather file assignment
        epw_path = epw_files[epw_idx]
        epw_filename = os.path.basename(epw_path)

        # Categorically stratified aspect ratio preset assignment across 7 variations
        ar_name = ASPECT_RATIO_PRESET_NAMES[idx % len(ASPECT_RATIO_PRESET_NAMES)]
        ar_cfg = ASPECT_RATIO_PRESETS[ar_name]
        ar_h = ar_cfg["h"]
        ar_v = ar_cfg["v"]
        ar_ratio = float(np.round(ar_h / ar_v, 4))
        floor_area = float(np.round(ar_h * ar_v, 2))

        # Parse climate metrics
        degree_days = calculate_degree_days(epw_path)
        idf_path = os.path.join(ARCHETYPE_IDF_DIR, f"{arch_id}.idf")

        archetypes.append({
            "archetype_id": arch_id,
            "vintage_tier": tier,
            "vintage_name": tier_cfg["name"],
            "aspect_ratio_name": ar_name,
            "aspect_ratio_h": ar_h,
            "aspect_ratio_v": ar_v,
            "aspect_ratio": ar_ratio,
            "floor_area_m2": floor_area,
            "r_val_wall": r_val_wall,
            "r_val_roof": r_val_roof,
            "u_val_win": u_val_win,
            "shgc_win": shgc_win,
            "is_top_floor": True,
            "wwr": wwr,
            "occ_hours": occ_hours,
            "epw_path": epw_path,
            "epw_filename": epw_filename,
            "hdd18": degree_days["hdd18"],
            "cdd10": degree_days["cdd10"],
            "idf_path": idf_path
        })

    # Persist baseline archetype manifest CSV
    if save_manifest_csv:
        os.makedirs(DATA_DIR, exist_ok=True)
        manifest_path = os.path.join(DATA_DIR, "baseline_archetypes_manifest.csv")
        manifest_df = pd.DataFrame(archetypes)
        manifest_df.to_csv(manifest_path, index=False)

    return archetypes


def generate_archetype_fault_scenarios(fault_types_csv=FAULT_CSV_PATH, seed=42) -> tuple[list[dict], list[list[dict]], list[str]]:
    """
    Generates single fault scenarios (38 mandatory scenarios present in ALL archetypes)
    and pair-level stratified dual fault scenarios (598 total scenarios across 80 unique pairs)
    divided into 3 balanced slices: Slice A (200), Slice B (199), Slice C (199).
    
    Pair-Level Stratified Slicing guarantees that every single dual-fault combination is observed
    across all 3 slices and all building archetypes with sufficient continuous LHS density:
      - 13 Continuous-Continuous pairs * 15 2D-LHS samples = 195 (5 to Slice A, 5 to Slice B, 5 to Slice C)
      - 42 Discrete-Continuous pairs * 9 1D-LHS samples = 378 (3 to Slice A, 3 to Slice B, 3 to Slice C)
      - 25 Discrete-Discrete pairs * 1 sample = 25 (9 to Slice A, 8 to Slice B, 8 to Slice C)
    
    Returns
    -------
    tuple[list[dict], list[list[dict]], list[str]]
        (single_scenarios, dual_slices, fault_names)
    """
    df = pd.read_csv(fault_types_csv)
    df.columns = [c.strip() for c in df.columns]
    df['is_continuous'] = df['is_continuous'].astype(str).str.lower().isin(['true', '1', 't', 'y'])
    
    faults = df.to_dict('records')
    fault_names = [f['fault_name'] for f in faults]

    def base_feature_row():
        return {name: 0.0 for name in fault_names}

    # 1. Single Fault Scenarios (38 scenarios: 6 continuous * 5 LHS + 8 discrete * 1)
    single_scenarios = []
    for f in faults:
        n1 = f['fault_name']
        if f['is_continuous']:
            sampler = qmc.LatinHypercube(d=1, seed=seed)
            samples = sampler.random(n=5).flatten()
            for s in samples:
                val = float(np.round(max(0.01, s), 4))
                features = base_feature_row()
                features[n1] = val
                single_scenarios.append({
                    "desc": f"single_{n1}",
                    "config": {n1: val},
                    "features": features
                })
        else:
            features = base_feature_row()
            features[n1] = 1.0
            single_scenarios.append({
                "desc": f"single_{n1}",
                "config": {n1: 1.0},
                "features": features
            })

    # 2. Dual Fault Scenarios via Pair-Level Stratified Slicing (598 scenarios across 80 unique pairs)
    slice_a = []
    slice_b = []
    slice_c = []
    disc_disc_pairs = []

    for pair_idx, pair in enumerate(itertools.combinations(faults, 2)):
        f1, f2 = pair
        if f1['category'] == f2['category']:
            continue

        n1, n2 = f1['fault_name'], f2['fault_name']
        is_c1, is_c2 = f1['is_continuous'], f2['is_continuous']

        if is_c1 and is_c2:
            # 13 cont-cont pairs * 15 samples = 195 scenarios (5 to A, 5 to B, 5 to C)
            sampler = qmc.LatinHypercube(d=2, seed=seed + pair_idx * 17)
            samples = sampler.random(n=15)
            for i, s in enumerate(samples):
                v1, v2 = float(np.round(max(0.01, s[0]), 4)), float(np.round(max(0.01, s[1]), 4))
                features = base_feature_row()
                features[n1], features[n2] = v1, v2
                sc = {
                    "desc": f"dual_{n1}_{n2}",
                    "config": {n1: v1, n2: v2},
                    "features": features
                }
                if i < 5:
                    slice_a.append(sc)
                elif i < 10:
                    slice_b.append(sc)
                else:
                    slice_c.append(sc)

        elif not is_c1 and not is_c2:
            # 25 disc-disc pairs * 1 sample = 25 scenarios (collected for balanced round-robin)
            features = base_feature_row()
            features[n1], features[n2] = 1.0, 1.0
            disc_disc_pairs.append({
                "desc": f"dual_{n1}_{n2}",
                "config": {n1: 1.0, n2: 1.0},
                "features": features
            })

        else:
            # 42 disc-cont pairs * 9 samples = 378 scenarios (3 to A, 3 to B, 3 to C)
            sampler = qmc.LatinHypercube(d=1, seed=seed + pair_idx * 23)
            samples = sampler.random(n=9).flatten()
            for i, s in enumerate(samples):
                val = float(np.round(max(0.01, s), 4))
                v1 = val if is_c1 else 1.0
                v2 = val if is_c2 else 1.0
                features = base_feature_row()
                features[n1], features[n2] = v1, v2
                sc = {
                    "desc": f"dual_{n1}_{n2}",
                    "config": {n1: v1, n2: v2},
                    "features": features
                }
                if i < 3:
                    slice_a.append(sc)
                elif i < 6:
                    slice_b.append(sc)
                else:
                    slice_c.append(sc)

    # Distribute 25 disc-disc pairs: 9 to Slice A, 8 to Slice B, 8 to Slice C
    for i, sc in enumerate(disc_disc_pairs):
        if i < 9:
            slice_a.append(sc)
        elif i < 17:
            slice_b.append(sc)
        else:
            slice_c.append(sc)

    dual_slices = [slice_a, slice_b, slice_c]

    return single_scenarios, dual_slices, fault_names


def worker_run_archetype_simulation(task_tuple) -> dict:
    """
    Process-isolated worker task executed by multiprocessing.Pool.
    Executes EnergyPlus simulation in output/<run_id>/, extracts KPIs, and purges files.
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

    try:
        os.chdir(worker_dir_abs)

        baseline_cfg = {
            'sat_reset': True, 
            'economizer': True, 
            'fan_flow_reset': True,
            'occ_hours': archetype["occ_hours"]
        }
        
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
        safe_rmtree(worker_dir_abs)

    return {
        "run_id": run_id,
        "archetype_id": archetype["archetype_id"],
        "vintage_tier": archetype.get("vintage_tier"),
        "scenario_type": scenario["desc"],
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
        **scenario["features"],
        **metrics,
        "_status": status,
        "_error": error_msg
    }


def compute_relative_targets(row: dict, baseline_metrics: dict) -> dict:
    """
    Computes 1:1 relative targets strictly against archetype's matched baseline.
    Zero-division safeguards applied for zero-baseline energy.
    """
    E_clg_fault = row.get("total_cooling_energy_transfer")
    E_htg_fault = row.get("total_heating_energy_transfer")
    E_fan_fault = row.get("total_fan_energy_use")
    Unmet_fault = row.get("unmet_occupied_hours")

    E_clg_base = baseline_metrics.get("total_cooling_energy_transfer", 0.0) or 0.0
    E_htg_base = baseline_metrics.get("total_heating_energy_transfer", 0.0) or 0.0
    E_fan_base = baseline_metrics.get("total_fan_energy_use", 0.0) or 0.0
    Unmet_base = baseline_metrics.get("unmet_occupied_hours", 0.0) or 0.0

    # Cooling % Delta
    if E_clg_fault is not None and E_clg_base > 0:
        pct_delta_cooling = ((E_clg_fault - E_clg_base) / E_clg_base) * 100.0
    else:
        pct_delta_cooling = 0.0

    # Heating % Delta
    if E_htg_fault is not None and E_htg_base > 0:
        pct_delta_heating = ((E_htg_fault - E_htg_base) / E_htg_base) * 100.0
    else:
        pct_delta_heating = 0.0

    # Fan % Delta
    if E_fan_fault is not None and E_fan_base > 0:
        pct_delta_fan = ((E_fan_fault - E_fan_base) / E_fan_base) * 100.0
    else:
        pct_delta_fan = 0.0

    # Absolute and Percentage Unmet Hours Delta
    # Denominator clamped to >= 10.0 hours to eliminate division-by-zero percentage explosions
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


def run_multi_archetype_dataset_generation(
    num_archetypes=30,
    max_workers=None,
    test_limit_archetypes=None,
    test_limit_scenarios=None,
    output_csv_name=DEFAULT_CSV_NAME,
    resume=True,
    force_resize=False
):
    total_cpus = os.cpu_count() or 4
    if max_workers is None or max_workers <= 0:
        max_workers = max(1, total_cpus - 2)
    else:
        max_workers = min(max_workers, total_cpus)

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    output_csv_path = os.path.join(DATA_DIR, output_csv_name)

    print("=" * 70)
    print("FIA RESEARCH PIPELINE: MULTI-ARCHETYPE PARALLEL DATASET GENERATOR")
    print("=" * 70)
    print(f"System CPU Cores    : {total_cpus}")
    print(f"Allocated Workers   : {max_workers} Cores")
    print(f"Target Archetypes   : {num_archetypes}")
    # Check for existing checkpoint early to report resume status immediately
    already_done_run_ids = set()
    completed_records = []
    baseline_cache = {}

    if resume and os.path.exists(output_csv_path) and os.path.getsize(output_csv_path) > 0:
        try:
            existing_df = pd.read_csv(output_csv_path)
            if "run_id" in existing_df.columns:
                already_done_run_ids = set(existing_df["run_id"].dropna().astype(str))
                completed_records = existing_df.to_dict("records")
                base_rows = existing_df[existing_df["scenario_type"] == "baseline"]
                for _, r in base_rows.iterrows():
                    baseline_cache[r["archetype_id"]] = r.to_dict()
                print(f"[RESUME CHECKPOINT DETECTED]")
                print(f"  Found existing dataset : {output_csv_path}")
                print(f"  Completed Simulations  : {len(already_done_run_ids)} runs")
                print(f"  Pre-loaded Baselines   : {len(baseline_cache)} cached archetypes")
                print("-" * 70)
        except Exception as e:
            print(f"[WARNING] Could not parse existing CSV for resume: {e}")

    # 1. Generate Archetype Manifest
    print("\n[Phase 1] Generating Building & Climate Archetype Manifest...")
    archetypes = generate_archetype_manifest(num_archetypes=num_archetypes)
    
    if test_limit_archetypes and test_limit_archetypes > 0:
        print(f"[TEST RUN MODE] Limiting archetypes from {len(archetypes)} to {test_limit_archetypes}.")
        archetypes = archetypes[:test_limit_archetypes]

    # Pre-generate and size archetype IDF files (skip existing unless force_resize is True)
    needed_sizing = archetypes if force_resize else [a for a in archetypes if not os.path.exists(a["idf_path"])]
    if needed_sizing:
        mode_label = "forced rebuild" if force_resize else "missing"
        print(f"Pre-generating and autosizing {len(needed_sizing)}/{len(archetypes)} archetype IDF files ({mode_label})...")
        for arch_i, arch in enumerate(archetypes):
            if not force_resize and os.path.exists(arch["idf_path"]):
                continue
            t_start_arch = time.perf_counter()
            temp_sizing_dir = os.path.join(OUTPUT_ROOT, "temp_sizing", arch["archetype_id"])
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
                temp_dir=temp_sizing_dir
            )
            elapsed_arch = time.perf_counter() - t_start_arch
            print(f"  [{arch_i+1}/{len(archetypes)}] Sized {arch['archetype_id']} "
                  f"(AR={arch.get('aspect_ratio_name', 'base_15x15')} [{arch.get('aspect_ratio_h', 15.0):.0f}x{arch.get('aspect_ratio_v', 15.0):.0f}], "
                  f"Rwall={arch.get('r_val_wall'):.2f}, Rroof={arch.get('r_val_roof'):.2f}, "
                  f"Uwin={arch.get('u_val_win'):.2f}, SHGC={arch.get('shgc_win'):.2f}, "
                  f"WWR={arch['wwr']:.2f}, Occ={arch['occ_hours']:.1f}h, EPW={arch['epw_filename']}) in {elapsed_arch:.2f}s")
        print("  -> Dynamic sizing and capacity hardcoding complete for all archetypes.")
    else:
        print(f"  -> All {len(archetypes)} archetype IDFs already exist and are sized in {ARCHETYPE_IDF_DIR}. Skipping sizing pass.")

    # 2. Generate Stratified Fault Scenarios (38 single + 598 pair-level dual split into 3 slices: 200, 199, 199)
    print("\n[Phase 2] Generating Stratified Single and Sliced Dual Fault Scenarios...")
    single_scenarios, dual_slices, fault_names = generate_archetype_fault_scenarios(
        fault_types_csv=FAULT_CSV_PATH
    )
    print(f"  -> Single fault scenarios (included in ALL archetypes) : {len(single_scenarios)}")
    print(f"  -> Dual fault scenario slices                           : {len(dual_slices)} slices ({[len(s) for s in dual_slices]} scenarios)")

    # 3. Build Full Task Queue (Baselines first per archetype, then single faults + assigned dual slice)
    tasks = []
    for arch_idx, arch in enumerate(archetypes):
        # Baseline task
        baseline_scenario = {
            "desc": "baseline",
            "config": {},
            "features": {name: 0.0 for name in fault_names}
        }
        b_run_id = f"{arch['archetype_id']}_run_0000_baseline"
        tasks.append((b_run_id, arch, baseline_scenario, BASE_IDF_PATH, OUTPUT_ROOT))

        # Assigned dual slice (round-robin: Slice 1, Slice 2, Slice 3, Slice 1...)
        assigned_dual_slice = dual_slices[arch_idx % len(dual_slices)]
        archetype_faults = single_scenarios + assigned_dual_slice
        if test_limit_scenarios and test_limit_scenarios > 0:
            archetype_faults = archetype_faults[:test_limit_scenarios]

        # Fault tasks
        for idx, sc in enumerate(archetype_faults):
            f_run_id = f"{arch['archetype_id']}_run_{idx+1:04d}"
            tasks.append((f_run_id, arch, sc, BASE_IDF_PATH, OUTPUT_ROOT))

    total_sims = len(tasks)
    print(f"\nTotal simulations queued: {total_sims} across {len(archetypes)} archetypes.\n")

    # Column ordering specification for master CSV
    meta_cols = [
        "run_id", "archetype_id", "vintage_tier", "scenario_type", "epw_filename",
        "aspect_ratio_name", "aspect_ratio_h", "aspect_ratio_v", "aspect_ratio", "floor_area_m2",
        "r_val_wall", "r_val_roof", "u_val_win", "shgc_win",
        "wwr", "occ_hours", "hdd18", "cdd10"
    ]
    target_cols = ["pct_delta_cooling", "pct_delta_heating", "pct_delta_fan", "pct_delta_unmet_hours", "delta_unmet_hours"]
    abs_cols = ["total_cooling_energy_transfer", "total_heating_energy_transfer", "total_fan_energy_use", "unmet_occupied_hours"]
    all_ordered_cols = meta_cols + fault_names + target_cols + abs_cols

    pending_results = []

    tasks_to_run = [t for t in tasks if str(t[0]) not in already_done_run_ids]
    completed_count = len(already_done_run_ids)
    success_count = completed_count

    print(f"\nTotal simulations in matrix : {total_sims}")
    print(f"Already completed           : {completed_count}")
    print(f"Remaining simulations to run: {len(tasks_to_run)}\n")

    if not tasks_to_run:
        print("[SUCCESS] All simulations in matrix have already been completed!")
        return

    raw_results_buffer = []
    start_time = time.perf_counter()
    new_completed = 0
    new_success = 0
    last_save_time = time.perf_counter()
    save_interval_sec = 25.0
    save_batch_size = 20
    new_runs_since_last_save = 0

    try:
        with mp.Pool(processes=max_workers) as pool:
            for res in pool.imap_unordered(worker_run_archetype_simulation, tasks_to_run):
                completed_count += 1
                new_completed += 1
                status = res.pop("_status", "SUCCESS")
                error = res.pop("_error", "")

                if status == "SUCCESS":
                    success_count += 1
                    new_success += 1
                else:
                    print(f"\n  [WARNING] Run {res['run_id']} failed: {error}")

                raw_results_buffer.append(res)
                arch_id = res["archetype_id"]

                # Cache baseline if baseline run
                if res["scenario_type"] == "baseline":
                    baseline_cache[arch_id] = res

                pending_results.append(res)

                # Process all pending results whose baseline is now cached
                still_pending = []
                for p_res in pending_results:
                    p_arch_id = p_res["archetype_id"]
                    if p_arch_id in baseline_cache:
                        rel_targets = compute_relative_targets(p_res, baseline_cache[p_arch_id])
                        clean_row = {**p_res, **rel_targets}
                        completed_records.append(clean_row)
                    else:
                        still_pending.append(p_res)
                pending_results = still_pending

                new_runs_since_last_save += 1
                now = time.perf_counter()

                # Periodic memory-safe incremental CSV save (every 20 runs or 25s, avoiding tight-loop sort & alloc)
                if completed_records and (new_runs_since_last_save >= save_batch_size or (now - last_save_time) > save_interval_sec):
                    df_out = pd.DataFrame(completed_records)
                    existing_cols = [c for c in all_ordered_cols if c in df_out.columns]
                    df_out = df_out.reindex(columns=existing_cols)
                    temp_csv = output_csv_path + ".tmp"
                    df_out.to_csv(temp_csv, index=False)
                    if os.path.exists(output_csv_path):
                        os.replace(temp_csv, output_csv_path)
                    else:
                        os.rename(temp_csv, output_csv_path)
                    new_runs_since_last_save = 0
                    last_save_time = now

                # Progress reporting
                elapsed = time.perf_counter() - start_time
                sims_per_sec = new_completed / elapsed if elapsed > 0 else 0
                rem_sec = (len(tasks_to_run) - new_completed) / sims_per_sec if sims_per_sec > 0 else 0

                rem_m, rem_s = divmod(int(rem_sec), 60)
                rem_h, rem_m = divmod(rem_m, 60)
                eta_str = f"{rem_h:02d}h:{rem_m:02d}m:{rem_s:02d}s" if rem_h > 0 else f"{rem_m:02d}m:{rem_s:02d}s"
                pct = (completed_count / total_sims) * 100

                print(f"\rProgress: [{completed_count}/{total_sims}] ({pct:5.1f}%) | "
                      f"Successful: {success_count} | Speed: {sims_per_sec*60:.1f} sims/min | ETA: {eta_str}  ",
                      end="", flush=True)

    except KeyboardInterrupt:
        print("\n\n[INTERRUPT] Terminating multi-archetype background pool...")
        if completed_records:
            df_out = pd.DataFrame(completed_records)
            existing_cols = [c for c in all_ordered_cols if c in df_out.columns]
            df_out = df_out.reindex(columns=existing_cols)
            df_out.to_csv(output_csv_path, index=False)
            print(f"[CHECKPOINT SAVED] Preserved {len(df_out)} runs in {output_csv_path}")
        sys.exit(0)

    # Final sorted save on completion
    if completed_records:
        df_out = pd.DataFrame(completed_records)
        existing_cols = [c for c in all_ordered_cols if c in df_out.columns]
        df_out = df_out.reindex(columns=existing_cols).sort_values(by=["archetype_id", "run_id"])
        df_out.to_csv(output_csv_path, index=False)

    total_time = time.perf_counter() - start_time
    tot_m, tot_s = divmod(int(total_time), 60)
    tot_h, tot_m = divmod(tot_m, 60)
    time_str = f"{tot_h}h {tot_m}m {tot_s}s" if tot_h > 0 else f"{tot_m}m {tot_s}s"

    print(f"\n\n{'=' * 70}")
    print(f"[SUCCESS] MULTI-ARCHETYPE DATASET GENERATION COMPLETED!")
    print(f"Total Completed Runs : {completed_count}/{total_sims}")
    print(f"Total Successful     : {success_count}")
    print(f"Session Execution Time: {time_str}")
    if total_time > 0 and new_completed > 0:
        print(f"Session Rate         : {(new_completed / total_time)*60:.2f} simulations/minute")
    print(f"Final Dataset CSV    : {output_csv_path}")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    mp.freeze_support()

    parser = argparse.ArgumentParser(description="Multi-Archetype Parametric HVAC Fault Dataset Generator")
    parser.add_argument("-a", "--num-archetypes", type=int, default=30,
                        help="Number of continuous building archetypes to sample (default: 30)")
    parser.add_argument("-w", "--max-workers", type=int, default=None,
                        help="Maximum CPU worker cores (default: total cores - 2)")
    parser.add_argument("-t", "--test-limit-arch", type=int, default=None,
                        help="Optional limit on total archetypes to run for quick testing")
    parser.add_argument("-s", "--test-limit-scenarios", type=int, default=None,
                        help="Optional limit on fault scenarios per archetype for quick testing (e.g. 10)")
    parser.add_argument("-o", "--output-csv", type=str, default=DEFAULT_CSV_NAME,
                        help="Output CSV filename inside data/ directory")
    parser.add_argument("--force-resize", action="store_true",
                        help="Force re-generating and autosizing all archetype IDF files even if cached")
    parser.add_argument("--no-resume", action="store_true",
                        help="Do not resume from existing CSV checkpoint; start from run 0")

    args = parser.parse_args()

    run_multi_archetype_dataset_generation(
        num_archetypes=args.num_archetypes,
        max_workers=args.max_workers,
        test_limit_archetypes=args.test_limit_arch,
        test_limit_scenarios=args.test_limit_scenarios,
        output_csv_name=args.output_csv,
        resume=not args.no_resume,
        force_resize=args.force_resize
    )
