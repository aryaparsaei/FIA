"""
generator_transferability_test.py
Dedicated Out-of-Domain Transferability Testing Dataset & Archetype Generator for HVAC Fault Impact Analysis.

Generates:
  1. 15 unseen building/climate baseline archetypes across 3 new climatic locations (Montreal, Halifax, Saskatoon)
     with balanced 3-tier vintage cohorts (5 Tier 1, 5 Tier 2, 5 Tier 3).
  2. Streamlined fault library (26 single faults, 216 dual faults across 80 category-safe pairs).
  3. Pair-level stratified 3-slice partitioning (Slice A: 72, Slice B: 72, Slice C: 72).
  4. Balanced round-robin scenario assignment yielding exactly 99 simulations per baseline (Total = 1,485 runs).

Integrity Rule:
  Zero modifications to existing generators, trainers, or simulation datasets.
"""

import os
import sys
import argparse
import itertools
import pandas as pd
import numpy as np
from scipy.stats import qmc

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Link EnergyPlus API path if available
if os.path.exists(r'C:\EnergyPlusV26-1-0'):
    sys.path.insert(0, r'C:\EnergyPlusV26-1-0')

from src.analysis.weather_utils import calculate_degree_days
from src.simulation.idf_modifier import (
    create_and_size_archetype_idf,
    ASPECT_RATIO_PRESETS,
    ASPECT_RATIO_PRESET_NAMES,
    VINTAGE_TIERS,
    safe_rmtree
)

# Relative file & directory paths
BASE_IDF_PATH = os.path.join('models', 'building', '9_zones_API_fixed_V26-1.idf')
TEST_WEATHERS_DIR = os.path.join('models', 'building', 'TestWeathers')
FAULT_CSV_PATH = os.path.join('config', 'fault_types.csv')
ARCHETYPE_IDF_DIR = os.path.join('models', 'building', 'archetypes')
DATA_DIR = os.path.join('data')
BASELINE_MANIFEST_PATH = os.path.join(DATA_DIR, 'transferability_baseline_manifest.csv')
SCENARIOS_MANIFEST_PATH = os.path.join(DATA_DIR, 'transferability_scenarios_manifest.csv')

# City specifications and EPW files in TestWeathers
TEST_CITIES = [
    {
        "city": "Montreal",
        "station_code": "YUL",
        "climate_zone": "6A",
        "climate_desc": "Mixed-Humid",
        "epw_filename": "CAN_PQ_Montreal.Intl.AP.716270_CWEC.epw",
        # Balance: 2 Tier 1, 2 Tier 2, 1 Tier 3
        "tier_allocation": [1, 1, 2, 2, 3]
    },
    {
        "city": "Halifax",
        "station_code": "YHZ",
        "climate_zone": "6A",
        "climate_desc": "Maritime-Cold",
        "epw_filename": "CAN_NS_Halifax.Dockyard.713280_CWEC2020.epw",
        # Balance: 1 Tier 1, 2 Tier 2, 2 Tier 3
        "tier_allocation": [1, 2, 2, 3, 3]
    },
    {
        "city": "Saskatoon",
        "station_code": "YXE",
        "climate_zone": "7A",
        "climate_desc": "Semi-Arid Severe Cold",
        "epw_filename": "CAN_SK_Saskatoon.718660_CWEC.epw",
        # Balance: 2 Tier 1, 1 Tier 2, 2 Tier 3
        "tier_allocation": [1, 1, 2, 3, 3]
    }
]


def generate_transferability_baselines(
    test_weathers_dir: str = TEST_WEATHERS_DIR,
    base_idf_path: str = BASE_IDF_PATH,
    seed: int = 101,
    save_csv: bool = True
) -> list[dict]:
    """
    Generates 15 unseen building baselines strictly balanced across:
      - 3 Cities: Montreal (5), Halifax (5), Saskatoon (5)
      - 3 Vintage Tiers: Tier 1 (5), Tier 2 (5), Tier 3 (5)
      - 4D LHS Envelope Properties per vintage tier
      - 2D LHS Macro Properties (WWR [0.20, 0.60], Occ_Hours [8.0, 16.0] h)
      - Orthogonal Aspect Ratio Presets
    """
    num_baselines = 15
    os.makedirs(ARCHETYPE_IDF_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)

    # 1. Verify weather files exist in TestWeathers
    for c in TEST_CITIES:
        epw_path = os.path.join(test_weathers_dir, c["epw_filename"])
        if not os.path.exists(epw_path):
            raise FileNotFoundError(f"Required test weather file not found: {epw_path}")

    # 2. Continuous 2D LHS for Macro features (WWR, Occ_Hours)
    decoupled_sampler = qmc.LatinHypercube(d=2, seed=seed)
    decoupled_samples = decoupled_sampler.random(n=num_baselines)

    # 3. Stratified 4D LHS for envelope parameters per tier (5 baselines per tier)
    envelope_samples_by_tier = {}
    for tier in [1, 2, 3]:
        tier_sampler = qmc.LatinHypercube(d=4, seed=seed + tier * 37)
        envelope_samples_by_tier[tier] = tier_sampler.random(n=5)

    # 4. Construct baselines table
    # Slices will be assigned in round-robin fashion:
    # 5 baselines -> Slice A, 5 baselines -> Slice B, 5 baselines -> Slice C
    slice_cycle = ['Slice_A', 'Slice_B', 'Slice_C']
    tier_counters = {1: 0, 2: 0, 3: 0}
    baselines = []
    baseline_idx = 0

    for city_info in TEST_CITIES:
        epw_path = os.path.join(test_weathers_dir, city_info["epw_filename"])
        degree_days = calculate_degree_days(epw_path)

        for tier in city_info["tier_allocation"]:
            baseline_num = baseline_idx + 1
            arch_id = f"test_arch_{baseline_num:02d}"
            tier_cfg = VINTAGE_TIERS[tier]

            # Macro features
            s_dec = decoupled_samples[baseline_idx]
            wwr = float(np.round(0.20 + s_dec[0] * (0.60 - 0.20), 4))
            occ_hours = float(np.round(8.0 + s_dec[1] * (16.0 - 8.0), 2))

            # Micro envelope features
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

            # Aspect ratio preset
            ar_name = ASPECT_RATIO_PRESET_NAMES[baseline_idx % len(ASPECT_RATIO_PRESET_NAMES)]
            ar_cfg = ASPECT_RATIO_PRESETS[ar_name]
            ar_h, ar_v = ar_cfg["h"], ar_cfg["v"]
            ar_ratio = float(np.round(ar_h / ar_v, 4))
            floor_area = float(np.round(ar_h * ar_v, 2))

            # Slice assignment (A, B, or C)
            assigned_slice = slice_cycle[baseline_idx % 3]

            idf_path = os.path.join(ARCHETYPE_IDF_DIR, f"{arch_id}.idf")

            baselines.append({
                "archetype_id": arch_id,
                "city": city_info["city"],
                "station_code": city_info["station_code"],
                "climate_zone": city_info["climate_zone"],
                "climate_desc": city_info["climate_desc"],
                "vintage_tier": tier,
                "vintage_name": tier_cfg["name"],
                "assigned_slice": assigned_slice,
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
                "epw_filename": city_info["epw_filename"],
                "hdd18": float(np.round(degree_days["hdd18"], 1)),
                "cdd10": float(np.round(degree_days["cdd10"], 1)),
                "idf_path": idf_path
            })
            baseline_idx += 1

    if save_csv:
        manifest_df = pd.DataFrame(baselines)
        manifest_df.to_csv(BASELINE_MANIFEST_PATH, index=False)
        print(f"[Generator] Baseline manifest saved ({len(baselines)} archetypes) -> {BASELINE_MANIFEST_PATH}")

    return baselines


def generate_transferability_fault_matrix(
    fault_csv_path: str = FAULT_CSV_PATH,
    seed: int = 101
) -> tuple[list[dict], dict[str, list[dict]], list[str]]:
    """
    Generates:
      - 26 Single fault scenarios (8 discrete * 1 + 6 continuous * 3 severities [25%, 50%, 75%])
      - 216 Dual fault scenarios across 80 category-safe pairs:
          * 25 Disc-Disc * 1 = 25
          * 42 Disc-Cont * 3 = 126
          * 13 Cont-Cont * 5 = 65
      - Stratified 3-slice partitioning:
          * Slice A: 72 scenarios (42 Disc-Cont + 21 Cont-Cont + 9 Disc-Disc)
          * Slice B: 72 scenarios (42 Disc-Cont + 22 Cont-Cont + 8 Disc-Disc)
          * Slice C: 72 scenarios (42 Disc-Cont + 22 Cont-Cont + 8 Disc-Disc)
    """
    df = pd.read_csv(fault_csv_path)
    df.columns = [c.strip() for c in df.columns]
    df['is_continuous'] = df['is_continuous'].astype(str).str.lower().isin(['true', '1', 't', 'y'])
    faults = df.to_dict('records')
    fault_names = [f['fault_name'] for f in faults]

    def base_feature_row():
        return {name: 0.0 for name in fault_names}

    # 1. Single Fault Scenarios (26 scenarios)
    single_scenarios = []
    cont_severities = [0.25, 0.50, 0.75]

    for f in faults:
        name = f['fault_name']
        if f['is_continuous']:
            for sev in cont_severities:
                features = base_feature_row()
                features[name] = sev
                single_scenarios.append({
                    "scenario_id": f"single_{name}_{int(sev*100)}pct",
                    "desc": f"single_{name}",
                    "scenario_type": "single",
                    "config": {name: sev},
                    "features": features
                })
        else:
            features = base_feature_row()
            features[name] = 1.0
            single_scenarios.append({
                "scenario_id": f"single_{name}",
                "desc": f"single_{name}",
                "scenario_type": "single",
                "config": {name: 1.0},
                "features": features
            })

    # 2. Dual Fault Scenarios across 80 Category-Safe Pairs
    category_safe_pairs = []
    for pair in itertools.combinations(faults, 2):
        f1, f2 = pair
        if f1['category'] == f2['category']:
            continue
        category_safe_pairs.append(pair)

    slice_a = []
    slice_b = []
    slice_c = []

    disc_disc_pairs = []
    cont_cont_pairs = []
    disc_cont_pairs = []

    for pair in category_safe_pairs:
        f1, f2 = pair
        is_c1, is_c2 = f1['is_continuous'], f2['is_continuous']
        if not is_c1 and not is_c2:
            disc_disc_pairs.append(pair)
        elif is_c1 and is_c2:
            cont_cont_pairs.append(pair)
        else:
            disc_cont_pairs.append(pair)

    # 2A. Discrete-Continuous Pairs (42 pairs * 3 severities = 126 scenarios)
    # Balanced 1:1:1 partition -> 1 sample to Slice A, 1 to Slice B, 1 to Slice C
    for pair_idx, pair in enumerate(disc_cont_pairs):
        f1, f2 = pair
        n1, n2 = f1['fault_name'], f2['fault_name']
        is_c1 = f1['is_continuous']

        for sev_idx, sev in enumerate(cont_severities):
            v1 = sev if is_c1 else 1.0
            v2 = 1.0 if is_c1 else sev
            features = base_feature_row()
            features[n1], features[n2] = v1, v2
            sc = {
                "scenario_id": f"dual_{n1}_{n2}_{int(sev*100)}pct",
                "desc": f"dual_{n1}_{n2}",
                "scenario_type": "dual",
                "config": {n1: v1, n2: v2},
                "features": features
            }
            if sev_idx == 0:
                slice_a.append(sc)
            elif sev_idx == 1:
                slice_b.append(sc)
            else:
                slice_c.append(sc)

    # 2B. Continuous-Continuous Pairs (13 pairs * 5 2D-LHS samples = 65 scenarios)
    # Target distribution: 21 to Slice A, 22 to Slice B, 22 to Slice C
    for pair_idx, pair in enumerate(cont_cont_pairs):
        f1, f2 = pair
        n1, n2 = f1['fault_name'], f2['fault_name']
        sampler = qmc.LatinHypercube(d=2, seed=seed + pair_idx * 19)
        samples = sampler.random(n=5)

        for s_idx, s in enumerate(samples):
            v1 = float(np.round(0.10 + s[0] * 0.80, 4))
            v2 = float(np.round(0.10 + s[1] * 0.80, 4))
            features = base_feature_row()
            features[n1], features[n2] = v1, v2
            sc = {
                "scenario_id": f"dual_{n1}_{n2}_lhs{s_idx+1}",
                "desc": f"dual_{n1}_{n2}",
                "scenario_type": "dual",
                "config": {n1: v1, n2: v2},
                "features": features
            }
            # Balanced allocation pattern for 13 pairs:
            # Pairs 0-3 (4 pairs): (2 to A, 2 to B, 1 to C) -> 8 A, 8 B, 4 C
            # Pairs 4-7 (4 pairs): (2 to A, 1 to B, 2 to C) -> 8 A, 4 B, 8 C
            # Pairs 8-12 (5 pairs): (1 to A, 2 to B, 2 to C) -> 5 A, 10 B, 10 C
            # Totals: A = 8+8+5 = 21, B = 8+4+10 = 22, C = 4+8+10 = 22. Sum = 65.
            if pair_idx < 4:
                if s_idx in [0, 1]:
                    slice_a.append(sc)
                elif s_idx in [2, 3]:
                    slice_b.append(sc)
                else:
                    slice_c.append(sc)
            elif pair_idx < 8:
                if s_idx in [0, 1]:
                    slice_a.append(sc)
                elif s_idx == 2:
                    slice_b.append(sc)
                else:
                    slice_c.append(sc)
            else:
                if s_idx == 0:
                    slice_a.append(sc)
                elif s_idx in [1, 2]:
                    slice_b.append(sc)
                else:
                    slice_c.append(sc)

    # 2C. Discrete-Discrete Pairs (25 pairs * 1 sample = 25 scenarios)
    # Target distribution: 9 to Slice A, 8 to Slice B, 8 to Slice C (9 + 8 + 8 = 25)
    for pair_idx, pair in enumerate(disc_disc_pairs):
        f1, f2 = pair
        n1, n2 = f1['fault_name'], f2['fault_name']
        features = base_feature_row()
        features[n1], features[n2] = 1.0, 1.0
        sc = {
            "scenario_id": f"dual_{n1}_{n2}",
            "desc": f"dual_{n1}_{n2}",
            "scenario_type": "dual",
            "config": {n1: 1.0, n2: 1.0},
            "features": features
        }
        if pair_idx < 9:
            slice_a.append(sc)
        elif pair_idx < 17:
            slice_b.append(sc)
        else:
            slice_c.append(sc)

    slices = {
        'Slice_A': slice_a,
        'Slice_B': slice_b,
        'Slice_C': slice_c
    }

    return single_scenarios, slices, fault_names


def compile_simulation_manifest(
    baselines: list[dict],
    single_scenarios: list[dict],
    slices: dict[str, list[dict]],
    save_csv: bool = True
) -> pd.DataFrame:
    """
    Combines 15 baselines with their assigned 99 scenarios:
      - 1 Baseline scenario (all faults = 0)
      - 26 Single fault scenarios
      - 72 Dual fault scenarios from assigned slice
    Total runs = 15 * 99 = 1,485 runs.
    """
    all_runs = []
    run_counter = 1

    for arch in baselines:
        arch_id = arch["archetype_id"]
        slice_id = arch["assigned_slice"]
        dual_slice = slices[slice_id]

        # 1. Baseline Run (1 run per archetype)
        base_features = {f: 0.0 for f in [
            'leaky_damper', 'stuck_damper', 'clg_valve_stuck_open', 'clg_valve_stuck_closed',
            'htg_valve_stuck_open', 'htg_valve_stuck_closed', 'no_eco_clg', 'high_htg_limit_tmp',
            'manual_sat_reset', 'fixed_sat', 'always_on', 'no_setup',
            'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high'
        ]}
        all_runs.append({
            "run_id": f"run_{run_counter:04d}",
            "archetype_id": arch_id,
            "city": arch["city"],
            "station_code": arch["station_code"],
            "climate_zone": arch["climate_zone"],
            "vintage_tier": arch["vintage_tier"],
            "slice_id": slice_id,
            "scenario_id": "baseline_nominal",
            "scenario_type": "baseline",
            "scenario_desc": "baseline",
            "aspect_ratio_name": arch["aspect_ratio_name"],
            "aspect_ratio": arch["aspect_ratio"],
            "floor_area_m2": arch["floor_area_m2"],
            "wwr": arch["wwr"],
            "occ_hours": arch["occ_hours"],
            "r_val_wall": arch["r_val_wall"],
            "r_val_roof": arch["r_val_roof"],
            "u_val_win": arch["u_val_win"],
            "shgc_win": arch["shgc_win"],
            "epw_filename": arch["epw_filename"],
            "epw_path": arch["epw_path"],
            "idf_path": arch["idf_path"],
            "hdd18": arch["hdd18"],
            "cdd10": arch["cdd10"],
            **base_features
        })
        run_counter += 1

        # 2. Single Fault Runs (26 runs)
        for sc in single_scenarios:
            all_runs.append({
                "run_id": f"run_{run_counter:04d}",
                "archetype_id": arch_id,
                "city": arch["city"],
                "station_code": arch["station_code"],
                "climate_zone": arch["climate_zone"],
                "vintage_tier": arch["vintage_tier"],
                "slice_id": slice_id,
                "scenario_id": sc["scenario_id"],
                "scenario_type": "single",
                "scenario_desc": sc["desc"],
                "aspect_ratio_name": arch["aspect_ratio_name"],
                "aspect_ratio": arch["aspect_ratio"],
                "floor_area_m2": arch["floor_area_m2"],
                "wwr": arch["wwr"],
                "occ_hours": arch["occ_hours"],
                "r_val_wall": arch["r_val_wall"],
                "r_val_roof": arch["r_val_roof"],
                "u_val_win": arch["u_val_win"],
                "shgc_win": arch["shgc_win"],
                "epw_filename": arch["epw_filename"],
                "epw_path": arch["epw_path"],
                "idf_path": arch["idf_path"],
                "hdd18": arch["hdd18"],
                "cdd10": arch["cdd10"],
                **sc["features"]
            })
            run_counter += 1

        # 3. Dual Fault Runs from assigned slice (72 runs)
        for sc in dual_slice:
            all_runs.append({
                "run_id": f"run_{run_counter:04d}",
                "archetype_id": arch_id,
                "city": arch["city"],
                "station_code": arch["station_code"],
                "climate_zone": arch["climate_zone"],
                "vintage_tier": arch["vintage_tier"],
                "slice_id": slice_id,
                "scenario_id": sc["scenario_id"],
                "scenario_type": "dual",
                "scenario_desc": sc["desc"],
                "aspect_ratio_name": arch["aspect_ratio_name"],
                "aspect_ratio": arch["aspect_ratio"],
                "floor_area_m2": arch["floor_area_m2"],
                "wwr": arch["wwr"],
                "occ_hours": arch["occ_hours"],
                "r_val_wall": arch["r_val_wall"],
                "r_val_roof": arch["r_val_roof"],
                "u_val_win": arch["u_val_win"],
                "shgc_win": arch["shgc_win"],
                "epw_filename": arch["epw_filename"],
                "epw_path": arch["epw_path"],
                "idf_path": arch["idf_path"],
                "hdd18": arch["hdd18"],
                "cdd10": arch["cdd10"],
                **sc["features"]
            })
            run_counter += 1

    df_manifest = pd.DataFrame(all_runs)
    if save_csv:
        df_manifest.to_csv(SCENARIOS_MANIFEST_PATH, index=False)
        print(f"[Generator] Scenarios manifest saved ({len(df_manifest)} runs) -> {SCENARIOS_MANIFEST_PATH}")

    return df_manifest


def run_dry_run_validation():
    """
    Executes a comprehensive dry run verifying all constraints, balances, and counts.
    """
    print("=" * 80)
    print("TRANSFERABILITY TESTING PIPELINE: DRY-RUN VERIFICATION")
    print("=" * 80)

    # 1. Baseline archetypes
    baselines = generate_transferability_baselines(save_csv=True)
    df_base = pd.DataFrame(baselines)

    print(f"\n[Validation 1] Baseline Count: {len(df_base)} (Expected: 15)")
    assert len(df_base) == 15, f"Expected 15 baselines, got {len(df_base)}"

    # City distribution
    city_counts = df_base['city'].value_counts().to_dict()
    print(f"  • City Distribution: {city_counts} (Expected: 5 each)")
    assert all(v == 5 for v in city_counts.values())

    # Vintage tier distribution
    tier_counts = df_base['vintage_tier'].value_counts().to_dict()
    print(f"  • Vintage Tier Distribution: {tier_counts} (Expected: 5 each)")
    assert all(v == 5 for v in tier_counts.values())

    # City x Vintage cross-tabulation
    ct = pd.crosstab(df_base['city'], df_base['vintage_tier'])
    print("\n  • City x Vintage Tier Allocation:")
    print(ct)
    assert ct.loc['Montreal', 1] == 2 and ct.loc['Montreal', 2] == 2 and ct.loc['Montreal', 3] == 1
    assert ct.loc['Halifax', 1] == 1 and ct.loc['Halifax', 2] == 2 and ct.loc['Halifax', 3] == 2
    assert ct.loc['Saskatoon', 1] == 2 and ct.loc['Saskatoon', 2] == 1 and ct.loc['Saskatoon', 3] == 2

    # 2. Fault Matrix & Slicing
    single_scenarios, slices, fault_names = generate_transferability_fault_matrix()
    print(f"\n[Validation 2] Single Scenarios Count: {len(single_scenarios)} (Expected: 26)")
    assert len(single_scenarios) == 26

    print(f"[Validation 3] Dual Fault Slices:")
    for s_name, s_list in slices.items():
        print(f"  • {s_name}: {len(s_list)} scenarios (Expected: 72)")
        assert len(s_list) == 72, f"{s_name} has {len(s_list)} scenarios, expected 72"

    total_dual = sum(len(s) for s in slices.values())
    print(f"  • Total Dual Scenarios across Slices: {total_dual} (Expected: 216)")
    assert total_dual == 216

    # 3. Full Manifest Compilation
    df_manifest = compile_simulation_manifest(baselines, single_scenarios, slices, save_csv=True)
    print(f"\n[Validation 4] Total Simulation Manifest Count: {len(df_manifest)} (Expected: 1,485)")
    assert len(df_manifest) == 1485, f"Expected 1,485 runs, got {len(df_manifest)}"

    # Per baseline verification
    runs_per_arch = df_manifest.groupby('archetype_id').size().to_dict()
    assert all(v == 99 for v in runs_per_arch.values()), "Each baseline must have exactly 99 runs"
    print(f"  • Runs per Baseline: exactly 99 runs across all {len(runs_per_arch)} baselines.")

    # Slice representation across baselines
    slice_arch_counts = df_base['assigned_slice'].value_counts().to_dict()
    print(f"  • Baseline Allocation per Slice: {slice_arch_counts} (Expected: 5 each)")
    assert all(v == 5 for v in slice_arch_counts.values())

    print("\n" + "=" * 80)
    print("ALL DRY-RUN VERIFICATIONS PASSED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Transferability Test Baseline & Scenarios Generator")
    parser.add_argument('--dry-run', action='store_true', help="Run verification without creating IDFs")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run_validation()
    else:
        baselines = generate_transferability_baselines()
        single_scenarios, slices, fault_names = generate_transferability_fault_matrix()
        compile_simulation_manifest(baselines, single_scenarios, slices)
        print("Transferability manifests successfully generated.")
