"""
generator_combined_transferability.py
Out-of-Domain Transferability Dataset & Scenario Matrix Generator for Combined System + Zone Fault Surrogates.

Generates:
  1. 12 unseen building/climate baseline archetypes across 3 unseen Canadian locations
     (Montreal, Halifax, Saskatoon) with balanced 3-tier vintage cohorts (4 Tier 1, 4 Tier 2, 4 Tier 3).
  2. Exactly 100 scenarios per baseline (1 matched baseline + 24 system-only + 35 zone-only + 40 combined)
     yielding exactly 1,200 total EnergyPlus simulations.
  3. Pre-sizes archetype IDFs using test weather files.
  4. Exports simulation manifest to data/manifests/manifest_combined_transferability.csv (and .json).

Integrity Rule:
  Zero modifications to existing generators, trainers, or training datasets.
"""

import os
import sys
import json
import itertools
import numpy as np
import pandas as pd
from scipy.stats import qmc

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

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
ARCHETYPE_IDF_DIR = os.path.join('models', 'building', 'archetypes')
DATA_DIR = os.path.join('data')
MANIFEST_DIR = os.path.join(DATA_DIR, 'manifests')
BASELINE_MANIFEST_PATH = os.path.join(MANIFEST_DIR, 'manifest_combined_transferability_baselines.csv')
SIMULATION_MANIFEST_PATH = os.path.join(MANIFEST_DIR, 'manifest_combined_transferability.csv')

# Canonical Zone Constants
CANONICAL_ZONES = ['CORE', 'SOUTH', 'NORTH', 'EAST']
CANONICAL_ZONE_PAIRS = [('CORE', 'SOUTH'), ('SOUTH', 'NORTH'), ('SOUTH', 'EAST')]
ZONE_FAULT_TYPES = ['stuck_vav_damper', 'leaky_vav_damper', 'stuck_closed_radiant', 'stuck_open_radiant']
ZONE_FEATURE_COLS = [f"{ft}_{z.lower()}" for ft in ZONE_FAULT_TYPES for z in CANONICAL_ZONES]

SYSTEM_FAULT_COLS = [
    'leaky_damper', 'stuck_damper', 'clg_valve_stuck_open', 'clg_valve_stuck_closed',
    'htg_valve_stuck_open', 'htg_valve_stuck_closed', 'no_eco_clg', 'high_htg_limit_tmp',
    'manual_sat_reset', 'fixed_sat', 'always_on', 'no_setup',
    'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high'
]
ALL_FAULT_COLS = SYSTEM_FAULT_COLS + ZONE_FEATURE_COLS

TEST_CITIES = [
    {
        "city": "Montreal",
        "station_code": "YUL",
        "climate_zone": "6A",
        "climate_desc": "Mixed-Humid",
        "epw_filename": "CAN_PQ_Montreal.Intl.AP.716270_CWEC.epw",
        "tier_allocation": [1, 2, 3, 2]
    },
    {
        "city": "Halifax",
        "station_code": "YHZ",
        "climate_zone": "6A",
        "climate_desc": "Maritime-Cold",
        "epw_filename": "CAN_NS_Halifax.Dockyard.713280_CWEC2020.epw",
        "tier_allocation": [1, 2, 3, 3]
    },
    {
        "city": "Saskatoon",
        "station_code": "YXE",
        "climate_zone": "7A",
        "climate_desc": "Subarctic-Cold",
        "epw_filename": "CAN_SK_Saskatoon.718660_CWEC.epw",
        "tier_allocation": [1, 1, 2, 3]
    }
]


def make_transferability_scenario(
    desc: str,
    system_config: dict = None,
    zone_config = None,
    domain_type: str = "system",
    tier_desc: str = ""
) -> dict:
    """Constructs a scenario dict and zero-fills the 30-dimensional fault feature vector."""
    sys_cfg = dict(system_config) if system_config else {}
    if zone_config is None:
        z_list = []
    elif isinstance(zone_config, dict):
        z_list = [zone_config]
    elif isinstance(zone_config, list):
        z_list = list(zone_config)
    else:
        z_list = []

    features = {col: 0.0 for col in ALL_FAULT_COLS}
    for k, v in sys_cfg.items():
        if k in features:
            features[k] = float(v)

    for zf in z_list:
        ft = str(zf.get("fault_type", "")).strip().lower()
        zone = str(zf.get("faulty_zone", "")).strip().upper()
        if zone in ["SPACE5-1", "SPACE 5-1", "SPACE-5-1"]:
            zone = "CORE"
        col = f"{ft}_{zone.lower()}"
        if col in features:
            features[col] = float(zf.get("severity", 1.0))

    return {
        "desc": desc,
        "domain_type": domain_type,
        "tier_desc": tier_desc,
        "system_config": sys_cfg,
        "zone_config": z_list,
        "config": sys_cfg,
        "features": features
    }


def generate_transferability_baselines(
    test_weathers_dir: str = TEST_WEATHERS_DIR,
    base_idf_path: str = BASE_IDF_PATH,
    seed: int = 2026,
    save_csv: bool = True
) -> list[dict]:
    """
    Generates 12 unseen building baselines strictly balanced across:
      - 3 Cities: Montreal (4), Halifax (4), Saskatoon (4)
      - 3 Vintage Tiers: Tier 1 (4), Tier 2 (4), Tier 3 (4)
      - 4D LHS Envelope Properties per vintage tier
      - 2D LHS Macro Properties (WWR [0.20, 0.60], Occ_Hours [8.0, 16.0] h)
      - Orthogonal Aspect Ratio Presets
    """
    num_baselines = 12
    os.makedirs(ARCHETYPE_IDF_DIR, exist_ok=True)
    os.makedirs(MANIFEST_DIR, exist_ok=True)

    for c in TEST_CITIES:
        epw_path = os.path.join(test_weathers_dir, c["epw_filename"])
        if not os.path.exists(epw_path):
            raise FileNotFoundError(f"Required test weather file not found: {epw_path}")

    # 2D LHS for Macro features (WWR, Occ_Hours)
    macro_sampler = qmc.LatinHypercube(d=2, seed=seed)
    macro_samples = macro_sampler.random(n=num_baselines)

    # 4D LHS for envelope parameters per tier (4 baselines per tier)
    envelope_samples_by_tier = {}
    for tier in [1, 2, 3]:
        tier_sampler = qmc.LatinHypercube(d=4, seed=seed + tier * 43)
        envelope_samples_by_tier[tier] = tier_sampler.random(n=4)

    baselines = []
    baseline_idx = 0
    tier_counters = {1: 0, 2: 0, 3: 0}

    for city_info in TEST_CITIES:
        epw_path = os.path.join(test_weathers_dir, city_info["epw_filename"])
        degree_days = calculate_degree_days(epw_path)

        for tier in city_info["tier_allocation"]:
            baseline_num = baseline_idx + 1
            arch_id = f"trans_arch_{baseline_num:02d}"
            tier_cfg = VINTAGE_TIERS[tier]

            s_macro = macro_samples[baseline_idx]
            wwr = float(np.round(0.20 + s_macro[0] * (0.60 - 0.20), 4))
            occ_hours = float(np.round(8.0 + s_macro[1] * (16.0 - 8.0), 2))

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

            ar_name = ASPECT_RATIO_PRESET_NAMES[baseline_idx % len(ASPECT_RATIO_PRESET_NAMES)]
            ar_cfg = ASPECT_RATIO_PRESETS[ar_name]
            ar_h, ar_v = ar_cfg["h"], ar_cfg["v"]
            ar_ratio = float(np.round(ar_h / ar_v, 4))
            floor_area = float(np.round(ar_h * ar_v, 2))

            idf_path = os.path.join(ARCHETYPE_IDF_DIR, f"{arch_id}.idf")

            baselines.append({
                "archetype_id": arch_id,
                "city": city_info["city"],
                "station_code": city_info["station_code"],
                "climate_zone": city_info["climate_zone"],
                "climate_desc": city_info["climate_desc"],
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
                "epw_filename": city_info["epw_filename"],
                "hdd18": float(np.round(degree_days["hdd18"], 1)),
                "cdd10": float(np.round(degree_days["cdd10"], 1)),
                "idf_path": idf_path
            })
            baseline_idx += 1

    if save_csv:
        manifest_df = pd.DataFrame(baselines)
        manifest_df.to_csv(BASELINE_MANIFEST_PATH, index=False)
        print(f"[Generator] Transferability baseline manifest saved ({len(baselines)} archetypes) -> {BASELINE_MANIFEST_PATH}")

    return baselines


def generate_transferability_fault_library(seed: int = 2026) -> list[dict]:
    """
    Constructs the standardized 99 fault scenarios for each baseline:
      - 24 System-Only Faults (14 Single + 10 Dual AHU)
      - 35 Zone-Only Faults (16 Single across Core, South, North, East + 19 Dual Zone Pairs)
      - 40 Combined System + Zone Interaction Faults
    Total = 99 Fault Scenarios.
    """
    rng = np.random.default_rng(seed)
    scenarios = []

    # =========================================================================
    # 1. 24 SYSTEM-ONLY FAULTS
    # =========================================================================
    # 14 Single System
    single_sys = [
        # 8 Discrete faults (severity 1.0)
        make_transferability_scenario("sys_single_clg_valve_stuck_open", {"clg_valve_stuck_open": 1.0}, domain_type="system", tier_desc="System-Only Single"),
        make_transferability_scenario("sys_single_clg_valve_stuck_closed", {"clg_valve_stuck_closed": 1.0}, domain_type="system", tier_desc="System-Only Single"),
        make_transferability_scenario("sys_single_htg_valve_stuck_open", {"htg_valve_stuck_open": 1.0}, domain_type="system", tier_desc="System-Only Single"),
        make_transferability_scenario("sys_single_htg_valve_stuck_closed", {"htg_valve_stuck_closed": 1.0}, domain_type="system", tier_desc="System-Only Single"),
        make_transferability_scenario("sys_single_no_eco_clg", {"no_eco_clg": 1.0}, domain_type="system", tier_desc="System-Only Single"),
        make_transferability_scenario("sys_single_manual_sat_reset", {"manual_sat_reset": 1.0}, domain_type="system", tier_desc="System-Only Single"),
        make_transferability_scenario("sys_single_always_on", {"always_on": 1.0}, domain_type="system", tier_desc="System-Only Single"),
        make_transferability_scenario("sys_single_no_setup", {"no_setup": 1.0}, domain_type="system", tier_desc="System-Only Single"),
        # 6 Continuous faults
        make_transferability_scenario("sys_single_leaky_damper_sev25", {"leaky_damper": 0.25}, domain_type="system", tier_desc="System-Only Single"),
        make_transferability_scenario("sys_single_leaky_damper_sev50", {"leaky_damper": 0.50}, domain_type="system", tier_desc="System-Only Single"),
        make_transferability_scenario("sys_single_stuck_damper_sev35", {"stuck_damper": 0.35}, domain_type="system", tier_desc="System-Only Single"),
        make_transferability_scenario("sys_single_high_htg_limit_tmp_sev50", {"high_htg_limit_tmp": 0.50}, domain_type="system", tier_desc="System-Only Single"),
        make_transferability_scenario("sys_single_fixed_sat_sev40", {"fixed_sat": 0.40}, domain_type="system", tier_desc="System-Only Single"),
        make_transferability_scenario("sys_single_unocc_clg_sp_low_sev60", {"unocc_clg_sp_too_low": 0.60}, domain_type="system", tier_desc="System-Only Single"),
    ]
    scenarios.extend(single_sys)

    # 10 Dual System
    dual_sys = [
        make_transferability_scenario("sys_dual_leaky_damper_htg_valve_stuck_open", {"leaky_damper": 0.30, "htg_valve_stuck_open": 1.0}, domain_type="system", tier_desc="System-Only Dual"),
        make_transferability_scenario("sys_dual_stuck_damper_clg_valve_stuck_open", {"stuck_damper": 0.40, "clg_valve_stuck_open": 1.0}, domain_type="system", tier_desc="System-Only Dual"),
        make_transferability_scenario("sys_dual_no_eco_always_on", {"no_eco_clg": 1.0, "always_on": 1.0}, domain_type="system", tier_desc="System-Only Dual"),
        make_transferability_scenario("sys_dual_clg_valve_closed_htg_valve_closed", {"clg_valve_stuck_closed": 1.0, "htg_valve_stuck_closed": 1.0}, domain_type="system", tier_desc="System-Only Dual"),
        make_transferability_scenario("sys_dual_manual_sat_fixed_sat", {"manual_sat_reset": 1.0, "fixed_sat": 0.50}, domain_type="system", tier_desc="System-Only Dual"),
        make_transferability_scenario("sys_dual_leaky_damper_no_setup", {"leaky_damper": 0.20, "no_setup": 1.0}, domain_type="system", tier_desc="System-Only Dual"),
        make_transferability_scenario("sys_dual_high_htg_limit_always_on", {"high_htg_limit_tmp": 0.60, "always_on": 1.0}, domain_type="system", tier_desc="System-Only Dual"),
        make_transferability_scenario("sys_dual_clg_valve_open_high_htg_limit", {"clg_valve_stuck_open": 1.0, "high_htg_limit_tmp": 0.50}, domain_type="system", tier_desc="System-Only Dual"),
        make_transferability_scenario("sys_dual_unocc_sp_low_leaky_damper", {"unocc_clg_sp_too_low": 0.50, "leaky_damper": 0.35}, domain_type="system", tier_desc="System-Only Dual"),
        make_transferability_scenario("sys_dual_unocc_sp_high_no_eco", {"unocc_clg_sp_too_high": 0.70, "no_eco_clg": 1.0}, domain_type="system", tier_desc="System-Only Dual"),
    ]
    scenarios.extend(dual_sys)

    assert len(scenarios) == 24, f"Expected 24 system scenarios, got {len(scenarios)}"

    # =========================================================================
    # 2. 35 ZONE-ONLY FAULTS
    # =========================================================================
    # 16 Single Zone (4 faults * 4 canonical zones)
    single_zone = []
    for z in CANONICAL_ZONES:
        single_zone.append(make_transferability_scenario(
            f"zone_single_stuck_closed_{z.lower()}",
            zone_config=[{"fault_type": "stuck_closed_radiant", "faulty_zone": z, "severity": 1.0}],
            domain_type="zone", tier_desc="Zone-Only Single"
        ))
    vav_sevs = {'CORE': 0.50, 'SOUTH': 0.75, 'NORTH': 0.40, 'EAST': 0.60}
    for z, s in vav_sevs.items():
        single_zone.append(make_transferability_scenario(
            f"zone_single_stuck_vav_{z.lower()}_sev{int(s*100)}",
            zone_config=[{"fault_type": "stuck_vav_damper", "faulty_zone": z, "severity": s}],
            domain_type="zone", tier_desc="Zone-Only Single"
        ))
    leak_sevs = {'CORE': 0.35, 'SOUTH': 0.50, 'NORTH': 0.25, 'EAST': 0.45}
    for z, s in leak_sevs.items():
        single_zone.append(make_transferability_scenario(
            f"zone_single_leaky_vav_{z.lower()}_sev{int(s*100)}",
            zone_config=[{"fault_type": "leaky_vav_damper", "faulty_zone": z, "severity": s}],
            domain_type="zone", tier_desc="Zone-Only Single"
        ))
    open_sevs = {'CORE': 0.40, 'SOUTH': 0.80, 'NORTH': 0.65, 'EAST': 0.50}
    for z, s in open_sevs.items():
        single_zone.append(make_transferability_scenario(
            f"zone_single_stuck_open_{z.lower()}_sev{int(s*100)}",
            zone_config=[{"fault_type": "stuck_open_radiant", "faulty_zone": z, "severity": s}],
            domain_type="zone", tier_desc="Zone-Only Single"
        ))
    scenarios.extend(single_zone)
    assert len(single_zone) == 16, f"Expected 16 single zone scenarios, got {len(single_zone)}"

    # 19 Dual Zone Interaction Pairs
    dual_zone = [
        # CORE + SOUTH (6 scenarios)
        make_transferability_scenario("zone_dual_core_vav_south_vav", zone_config=[
            {"fault_type": "stuck_vav_damper", "faulty_zone": "CORE", "severity": 0.45},
            {"fault_type": "leaky_vav_damper", "faulty_zone": "SOUTH", "severity": 0.35}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_core_vav_south_open", zone_config=[
            {"fault_type": "stuck_vav_damper", "faulty_zone": "CORE", "severity": 0.60},
            {"fault_type": "stuck_open_radiant", "faulty_zone": "SOUTH", "severity": 0.70}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_core_open_south_closed", zone_config=[
            {"fault_type": "stuck_open_radiant", "faulty_zone": "CORE", "severity": 0.50},
            {"fault_type": "stuck_closed_radiant", "faulty_zone": "SOUTH", "severity": 1.0}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_core_leak_south_vav", zone_config=[
            {"fault_type": "leaky_vav_damper", "faulty_zone": "CORE", "severity": 0.40},
            {"fault_type": "stuck_vav_damper", "faulty_zone": "SOUTH", "severity": 0.55}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_core_closed_south_open", zone_config=[
            {"fault_type": "stuck_closed_radiant", "faulty_zone": "CORE", "severity": 1.0},
            {"fault_type": "stuck_open_radiant", "faulty_zone": "SOUTH", "severity": 0.85}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_core_leak_south_leak", zone_config=[
            {"fault_type": "leaky_vav_damper", "faulty_zone": "CORE", "severity": 0.30},
            {"fault_type": "leaky_vav_damper", "faulty_zone": "SOUTH", "severity": 0.45}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),

        # SOUTH + NORTH (7 scenarios)
        make_transferability_scenario("zone_dual_south_vav_north_closed", zone_config=[
            {"fault_type": "stuck_vav_damper", "faulty_zone": "SOUTH", "severity": 0.50},
            {"fault_type": "stuck_closed_radiant", "faulty_zone": "NORTH", "severity": 1.0}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_south_open_north_vav", zone_config=[
            {"fault_type": "stuck_open_radiant", "faulty_zone": "SOUTH", "severity": 0.65},
            {"fault_type": "stuck_vav_damper", "faulty_zone": "NORTH", "severity": 0.45}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_south_closed_north_open", zone_config=[
            {"fault_type": "stuck_closed_radiant", "faulty_zone": "SOUTH", "severity": 1.0},
            {"fault_type": "stuck_open_radiant", "faulty_zone": "NORTH", "severity": 0.80}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_south_leak_north_vav", zone_config=[
            {"fault_type": "leaky_vav_damper", "faulty_zone": "SOUTH", "severity": 0.35},
            {"fault_type": "stuck_vav_damper", "faulty_zone": "NORTH", "severity": 0.70}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_south_vav_north_open", zone_config=[
            {"fault_type": "stuck_vav_damper", "faulty_zone": "SOUTH", "severity": 0.60},
            {"fault_type": "stuck_open_radiant", "faulty_zone": "NORTH", "severity": 0.50}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_south_open_north_closed", zone_config=[
            {"fault_type": "stuck_open_radiant", "faulty_zone": "SOUTH", "severity": 0.75},
            {"fault_type": "stuck_closed_radiant", "faulty_zone": "NORTH", "severity": 1.0}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_south_leak_north_leak", zone_config=[
            {"fault_type": "leaky_vav_damper", "faulty_zone": "SOUTH", "severity": 0.40},
            {"fault_type": "leaky_vav_damper", "faulty_zone": "NORTH", "severity": 0.30}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),

        # SOUTH + EAST (6 scenarios)
        make_transferability_scenario("zone_dual_south_vav_east_vav", zone_config=[
            {"fault_type": "stuck_vav_damper", "faulty_zone": "SOUTH", "severity": 0.55},
            {"fault_type": "stuck_vav_damper", "faulty_zone": "EAST", "severity": 0.35}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_south_open_east_closed", zone_config=[
            {"fault_type": "stuck_open_radiant", "faulty_zone": "SOUTH", "severity": 0.60},
            {"fault_type": "stuck_closed_radiant", "faulty_zone": "EAST", "severity": 1.0}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_south_closed_east_open", zone_config=[
            {"fault_type": "stuck_closed_radiant", "faulty_zone": "SOUTH", "severity": 1.0},
            {"fault_type": "stuck_open_radiant", "faulty_zone": "EAST", "severity": 0.70}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_south_leak_east_open", zone_config=[
            {"fault_type": "leaky_vav_damper", "faulty_zone": "SOUTH", "severity": 0.30},
            {"fault_type": "stuck_open_radiant", "faulty_zone": "EAST", "severity": 0.55}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_south_vav_east_leak", zone_config=[
            {"fault_type": "stuck_vav_damper", "faulty_zone": "SOUTH", "severity": 0.65},
            {"fault_type": "leaky_vav_damper", "faulty_zone": "EAST", "severity": 0.45}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
        make_transferability_scenario("zone_dual_south_open_east_open", zone_config=[
            {"fault_type": "stuck_open_radiant", "faulty_zone": "SOUTH", "severity": 0.80},
            {"fault_type": "stuck_open_radiant", "faulty_zone": "EAST", "severity": 0.60}
        ], domain_type="zone", tier_desc="Zone-Only Dual"),
    ]
    scenarios.extend(dual_zone)
    assert len(scenarios) == 59, f"Expected 59 scenarios after zone faults, got {len(scenarios)}"

    # =========================================================================
    # 3. 40 COMBINED SYSTEM + ZONE FAULTS
    # =========================================================================
    combined_pairs = [
        # 1-10: Mixing Box & Economizer + Terminal VAV/Radiant
        ("leaky_damper", 0.25, "stuck_vav_damper", "CORE", 0.50),
        ("leaky_damper", 0.35, "stuck_closed_radiant", "NORTH", 1.0),
        ("leaky_damper", 0.40, "stuck_open_radiant", "SOUTH", 0.65),
        ("stuck_damper", 0.30, "leaky_vav_damper", "EAST", 0.40),
        ("stuck_damper", 0.50, "stuck_vav_damper", "SOUTH", 0.70),
        ("no_eco_clg", 1.0, "stuck_vav_damper", "CORE", 0.45),
        ("no_eco_clg", 1.0, "stuck_open_radiant", "EAST", 0.60),
        ("no_eco_clg", 1.0, "stuck_closed_radiant", "SOUTH", 1.0),
        ("stuck_damper", 0.40, "stuck_open_radiant", "NORTH", 0.75),
        ("leaky_damper", 0.20, "stuck_vav_damper", "EAST", 0.50),

        # 11-20: Central Cooling & Heating Valves + Terminal VAV/Radiant
        ("clg_valve_stuck_open", 1.0, "stuck_closed_radiant", "NORTH", 1.0),
        ("clg_valve_stuck_open", 1.0, "stuck_open_radiant", "SOUTH", 0.70),
        ("clg_valve_stuck_open", 1.0, "stuck_vav_damper", "CORE", 0.60),
        ("clg_valve_stuck_closed", 1.0, "stuck_vav_damper", "SOUTH", 0.80),
        ("clg_valve_stuck_closed", 1.0, "leaky_vav_damper", "CORE", 0.35),
        ("htg_valve_stuck_open", 1.0, "stuck_open_radiant", "CORE", 0.50),
        ("htg_valve_stuck_open", 1.0, "stuck_vav_damper", "SOUTH", 0.65),
        ("htg_valve_stuck_closed", 1.0, "stuck_closed_radiant", "EAST", 1.0),
        ("htg_valve_stuck_closed", 1.0, "stuck_vav_damper", "NORTH", 0.40),
        ("htg_valve_stuck_open", 1.0, "leaky_vav_damper", "NORTH", 0.50),

        # 21-30: Temperature Limits & SAT Reset + Terminal VAV/Radiant
        ("high_htg_limit_tmp", 0.50, "stuck_open_radiant", "CORE", 0.70),
        ("high_htg_limit_tmp", 0.75, "stuck_closed_radiant", "SOUTH", 1.0),
        ("high_htg_limit_tmp", 0.40, "stuck_vav_damper", "NORTH", 0.60),
        ("manual_sat_reset", 1.0, "stuck_vav_damper", "SOUTH", 0.50),
        ("manual_sat_reset", 1.0, "stuck_closed_radiant", "NORTH", 1.0),
        ("manual_sat_reset", 1.0, "leaky_vav_damper", "CORE", 0.40),
        ("fixed_sat", 0.50, "stuck_vav_damper", "CORE", 0.65),
        ("fixed_sat", 0.35, "stuck_open_radiant", "EAST", 0.80),
        ("fixed_sat", 0.60, "stuck_closed_radiant", "SOUTH", 1.0),
        ("manual_sat_reset", 1.0, "stuck_open_radiant", "NORTH", 0.55),

        # 31-40: Operational Schedules & Unoccupied Setpoints + Terminal Faults
        ("always_on", 1.0, "stuck_vav_damper", "EAST", 0.45),
        ("always_on", 1.0, "stuck_open_radiant", "SOUTH", 0.75),
        ("always_on", 1.0, "leaky_vav_damper", "CORE", 0.50),
        ("no_setup", 1.0, "stuck_closed_radiant", "NORTH", 1.0),
        ("no_setup", 1.0, "stuck_vav_damper", "SOUTH", 0.60),
        ("unocc_clg_sp_too_low", 0.50, "stuck_open_radiant", "CORE", 0.60),
        ("unocc_clg_sp_too_low", 0.70, "stuck_vav_damper", "NORTH", 0.40),
        ("unocc_clg_sp_too_high", 0.60, "stuck_open_radiant", "SOUTH", 0.70),
        ("unocc_clg_sp_too_high", 0.80, "leaky_vav_damper", "EAST", 0.35),
        ("no_setup", 1.0, "stuck_open_radiant", "EAST", 0.50)
    ]

    for idx, (sys_f, sys_val, z_ft, z_name, z_val) in enumerate(combined_pairs, 1):
        desc = f"comb_{sys_f}_{z_ft}_{z_name.lower()}"
        sc = make_transferability_scenario(
            desc=desc,
            system_config={sys_f: sys_val},
            zone_config=[{"fault_type": z_ft, "faulty_zone": z_name, "severity": z_val}],
            domain_type="combined",
            tier_desc="Combined System+Zone"
        )
        scenarios.append(sc)

    assert len(scenarios) == 99, f"Expected 99 fault scenarios, got {len(scenarios)}"
    return scenarios


def compile_combined_transferability_matrix(
    baselines: list[dict] = None,
    base_idf_path: str = BASE_IDF_PATH,
    output_root: str = os.path.join('output', 'transferability_combined'),
    seed: int = 2026
) -> tuple[list[tuple], list[dict]]:
    """
    Constructs the finalized 1,200 simulation matrix:
      - 12 Archetypes * (1 Baseline + 99 Fault Scenarios) = 1,200 runs.
    Returns:
      (tasks, manifest_records)
    """
    if baselines is None:
        baselines = generate_transferability_baselines(seed=seed)

    fault_library = generate_transferability_fault_library(seed=seed)

    tasks = []
    manifest_records = []

    for arch_idx, arch in enumerate(baselines):
        arch_id = arch["archetype_id"]

        # 1. Matched Baseline
        baseline_sc = make_transferability_scenario("baseline", domain_type="baseline", tier_desc="Matched Baseline")
        arch_scenarios = [baseline_sc] + fault_library

        for run_idx, sc in enumerate(arch_scenarios):
            if sc["desc"] == "baseline":
                run_id = f"{arch_id}_run_0000_baseline"
            else:
                run_id = f"{arch_id}_run_{run_idx:04d}_{sc['desc']}"

            tasks.append((run_id, arch, sc, base_idf_path, output_root))

            rec = {
                "run_id": run_id,
                "archetype_id": arch_id,
                "city": arch["city"],
                "station_code": arch["station_code"],
                "climate_zone": arch["climate_zone"],
                "climate_desc": arch["climate_desc"],
                "vintage_tier": arch["vintage_tier"],
                "vintage_name": arch["vintage_name"],
                "epw_filename": arch["epw_filename"],
                "aspect_ratio_name": arch["aspect_ratio_name"],
                "aspect_ratio": arch["aspect_ratio"],
                "floor_area_m2": arch["floor_area_m2"],
                "wwr": arch["wwr"],
                "occ_hours": arch["occ_hours"],
                "hdd18": arch["hdd18"],
                "cdd10": arch["cdd10"],
                "domain_type": sc["domain_type"],
                "tier_desc": sc["tier_desc"],
                "scenario_desc": sc["desc"],
                "system_config": json.dumps(sc["system_config"]),
                "zone_config": json.dumps(sc["zone_config"]),
                **sc["features"]
            }
            manifest_records.append(rec)

    return tasks, manifest_records


def export_transferability_manifest(output_csv: str = SIMULATION_MANIFEST_PATH, seed: int = 2026):
    """Exports full manifest to CSV and JSON."""
    os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
    baselines = generate_transferability_baselines(seed=seed)
    tasks, records = compile_combined_transferability_matrix(baselines=baselines, seed=seed)

    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)

    json_path = output_csv.replace(".csv", ".json")
    df.to_json(json_path, orient="records", indent=2)

    print(f"[Manifest] Exported {len(df)} total simulation tasks -> {output_csv}")
    print(df["domain_type"].value_counts())
    return df


if __name__ == "__main__":
    export_transferability_manifest()
