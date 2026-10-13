"""
test_simulation_counts.py
Comprehensive verification test suite for the finalized decoupled simulation matrix:
  - Tier 0: Baselines (30 runs, 1 per baseline)
  - Tier 1: Single System Faults (50 scenarios, 2 slices -> 25 per baseline = 750 runs)
  - Tier 2: Single Zone Faults (30 scenarios, 2 slices -> 15 per baseline = 450 runs)
  - Tier 3: Dual System Faults (216 scenarios across 80 pairs, 3 slices -> 72 per baseline = 2,160 runs)
  - Tier 4: Dual Zone Faults (120 scenarios across 10 cross-terminal pairs, 3 slices -> 40 per baseline = 1,200 runs)
  - Tier 5: System-Zone Interactions (720 scenarios across 3 domains, 3 slices -> 240 per baseline = 7,200 runs)
  - Total: exactly 11,790 runs (393 runs per baseline across 30 baselines).
"""

import os
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath("."))

from src.simulation.generator_multi_archetype import (
    generate_tier1_single_system_scenarios,
    generate_tier2_single_zone_scenarios,
    generate_tier3_dual_system_scenarios,
    generate_tier4_dual_zone_scenarios,
    generate_tier5_system_zone_scenarios,
    generate_12k_simulation_matrix,
    export_12k_manifest,
    generate_decoupled_fault_scenarios
)


def test_tier1_single_system_scenarios():
    """Verifies Tier 1: 50 scenarios split into 2 slices of 25."""
    slice_a, slice_b = generate_tier1_single_system_scenarios(seed=42)
    assert len(slice_a) == 25
    assert len(slice_b) == 25
    assert len(slice_a) + len(slice_b) == 50


def test_tier2_single_zone_scenarios():
    """Verifies Tier 2: 30 scenarios split into 2 slices of 15."""
    slice_a, slice_b = generate_tier2_single_zone_scenarios(seed=42)
    assert len(slice_a) == 15
    assert len(slice_b) == 15
    assert len(slice_a) + len(slice_b) == 30

    # Verify breakdown: 4 discrete (severity 1.0) and 26 continuous draws
    all_tier2 = slice_a + slice_b
    disc_scs = [sc for sc in all_tier2 if sc["zone_config"][0]["fault_type"] == "stuck_closed_radiant"]
    cont_vav = [sc for sc in all_tier2 if sc["zone_config"][0]["fault_type"] == "stuck_vav_damper"]
    cont_leak = [sc for sc in all_tier2 if sc["zone_config"][0]["fault_type"] == "leaky_vav_damper"]
    cont_rad = [sc for sc in all_tier2 if sc["zone_config"][0]["fault_type"] == "stuck_open_radiant"]

    assert len(disc_scs) == 4
    assert len(cont_vav) == 10
    assert len(cont_leak) == 8
    assert len(cont_rad) == 8


def test_tier3_dual_system_scenarios():
    """Verifies Tier 3: 216 scenarios split into 3 slices of 72."""
    slice_a, slice_b, slice_c = generate_tier3_dual_system_scenarios(seed=42)
    assert len(slice_a) == 72
    assert len(slice_b) == 72
    assert len(slice_c) == 72
    assert len(slice_a) + len(slice_b) + len(slice_c) == 216


def test_tier4_dual_zone_scenarios():
    """Verifies Tier 4: 120 scenarios split into 3 slices of 40."""
    slice_a, slice_b, slice_c = generate_tier4_dual_zone_scenarios(seed=42)
    assert len(slice_a) == 40
    assert len(slice_b) == 40
    assert len(slice_c) == 40
    assert len(slice_a) + len(slice_b) + len(slice_c) == 120


def test_tier5_system_zone_scenarios():
    """Verifies Tier 5: 720 scenarios split into 3 slices of 240."""
    slice_a, slice_b, slice_c = generate_tier5_system_zone_scenarios(seed=42)
    assert len(slice_a) == 240
    assert len(slice_b) == 240
    assert len(slice_c) == 240
    assert len(slice_a) + len(slice_b) + len(slice_c) == 720


def test_lhs_continuous_parameters_spread_and_uniqueness():
    """
    Verifies that continuous parameters generated via Latin Hypercube Sampling (LHS)
    exhibit unique continuous spreads rather than discrete repeated constants.
    """
    # Tier 2 continuous spread checks
    t2_a, t2_b = generate_tier2_single_zone_scenarios(seed=42)
    all_t2 = t2_a + t2_b

    vav_sevs = [sc["zone_config"][0]["severity"] for sc in all_t2 if sc["zone_config"][0]["fault_type"] == "stuck_vav_damper"]
    leak_sevs = [sc["zone_config"][0]["severity"] for sc in all_t2 if sc["zone_config"][0]["fault_type"] == "leaky_vav_damper"]
    rad_sevs = [sc["zone_config"][0]["severity"] for sc in all_t2 if sc["zone_config"][0]["fault_type"] == "stuck_open_radiant"]

    # Each draw must be unique within its 1D LHS series
    assert len(np.unique(vav_sevs)) == 10, f"Expected 10 unique stuck_vav severities, got {len(np.unique(vav_sevs))}"
    assert len(np.unique(leak_sevs)) == 8, f"Expected 8 unique leaky_vav severities, got {len(np.unique(leak_sevs))}"
    assert len(np.unique(rad_sevs)) == 8, f"Expected 8 unique stuck_open_radiant severities, got {len(np.unique(rad_sevs))}"

    # Verify bounds compliance
    assert all(0.10 <= s <= 0.95 for s in vav_sevs)
    assert all(0.10 <= s <= 0.60 for s in leak_sevs)
    assert all(0.20 <= s <= 1.00 for s in rad_sevs)

    # Tier 4 continuous spread checks
    t4_a, t4_b, t4_c = generate_tier4_dual_zone_scenarios(seed=42)
    all_t4 = t4_a + t4_b + t4_c
    cont_t4_sevs = []
    for sc in all_t4:
        for zc in sc["zone_config"]:
            if zc["fault_type"] != "stuck_closed_radiant":
                cont_t4_sevs.append(zc["severity"])
    # Across 120 dual scenarios, there should be dozens of distinct continuous severity values
    assert len(np.unique(cont_t4_sevs)) >= 40, f"Expected at least 40 unique continuous values in Tier 4, got {len(np.unique(cont_t4_sevs))}"

    # Tier 5 continuous spread checks
    t5_a, t5_b, t5_c = generate_tier5_system_zone_scenarios(seed=42)
    all_t5 = t5_a + t5_b + t5_c
    cont_t5_sys = []
    cont_t5_zone = []
    for sc in all_t5:
        for sk, sv in sc["system_config"].items():
            if sv != 1.0:
                cont_t5_sys.append(sv)
        for zc in sc["zone_config"]:
            if zc["severity"] != 1.0:
                cont_t5_zone.append(zc["severity"])

    assert len(np.unique(cont_t5_sys)) >= 50, f"Expected varied continuous system severities in Tier 5, got {len(np.unique(cont_t5_sys))}"
    assert len(np.unique(cont_t5_zone)) >= 50, f"Expected varied continuous zone severities in Tier 5, got {len(np.unique(cont_t5_zone))}"


def test_matrix_exact_counts_and_distribution():
    """Verifies that the matrix produces exactly 11,790 tasks and 393 tasks per archetype across 30 baselines."""
    tasks, records = generate_12k_simulation_matrix(seed=42)
    assert len(tasks) == 11790
    assert len(records) == 11790

    df = pd.DataFrame(records)
    arch_counts = df["archetype_id"].value_counts()
    assert len(arch_counts) == 30
    assert (arch_counts == 393).all(), "Every archetype must have exactly 393 simulation runs"

    # Verify per-tier category breakdown
    tier_counts = df["tier"].value_counts().to_dict()
    assert tier_counts["Tier 0: Baseline"] == 30
    assert tier_counts["Tier 1: Single System"] == 750
    assert tier_counts["Tier 2: Single Zone"] == 450
    assert tier_counts["Tier 3: Dual System"] == 2160
    assert tier_counts["Tier 4: Dual Zone"] == 1200
    assert tier_counts["Tier 5: System-Zone Interaction"] == 7200


def test_export_12k_manifest_file_io(tmp_path):
    """Verifies that export_12k_manifest writes valid CSV and JSON manifest files."""
    test_csv = str(tmp_path / "manifest_test.csv")
    df, summary = export_12k_manifest(output_csv=test_csv, seed=42)

    assert os.path.exists(test_csv)
    assert os.path.exists(test_csv.replace(".csv", ".json"))
    assert len(df) == 11790
    assert summary["runs_per_archetype"] == 393
    assert summary["total_archetypes"] == 30


def test_micro_batch_test_mode_scenarios():
    """Verifies that micro-batch test mode retains exactly 40 simulations across 2 archetypes."""
    sc_map = generate_decoupled_fault_scenarios(test_mode=True)
    assert len(sc_map) == 2
    assert len(sc_map[0]) == 20
    assert len(sc_map[1]) == 20
    assert len(sc_map[0]) + len(sc_map[1]) == 40
