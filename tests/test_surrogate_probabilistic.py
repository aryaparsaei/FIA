"""
test_surrogate_probabilistic.py
Unit and integration tests for probabilistic surrogate modeling pipeline in
src/ml/surrogate_trainer_probabilistic.py and stratified 3-tier vintage sampling
in src/simulation/generator_multi_archetype.py.
"""

import os
import numpy as np
import pandas as pd
import pytest

from src.ml.surrogate_trainer_probabilistic import (
    TRANSFERABLE_FEATURE_COLS,
    OMITTED_FEATURE_COLS,
    TARGET_COLS,
    TARGET_LABELS,
    QUANTILES_80,
    enforce_quantile_monotonicity,
    calculate_probabilistic_metrics,
    calculate_interval_envelope_sensitivity,
    load_and_partition_dataset
)
from src.simulation.idf_modifier import VINTAGE_TIERS
from src.simulation.generator_multi_archetype import generate_archetype_manifest


@pytest.fixture
def mock_dataset():
    """Generates a synthetic DataFrame mirroring the multi-archetype simulation schema."""
    np.random.seed(42)
    n_samples = 60

    data = {
        # Identifiers
        'run_id': [f"arch_01_run_{i:04d}" for i in range(n_samples)],
        'archetype_id': [f"arch_{i % 5 + 1:02d}" for i in range(n_samples)],
        'scenario_type': (['baseline'] * 5 + ['single_leaky_damper'] * 15 + ['dual_damper_valve'] * 40),

        # Climate
        'hdd18': np.random.uniform(3000, 5200, n_samples),
        'cdd10': np.random.uniform(600, 1200, n_samples),

        # Macro geometry & operational context
        'wwr': np.random.uniform(0.2, 0.6, n_samples),
        'aspect_ratio': np.random.uniform(0.67, 1.5, n_samples),
        'occ_hours': np.random.uniform(8.0, 16.0, n_samples),
        'vintage_tier': np.random.choice([1, 2, 3], size=n_samples),

        # Absolute dimensions (omitted from X)
        'floor_area_m2': np.random.uniform(216.0, 225.0, n_samples),
        'aspect_ratio_h': np.random.uniform(12.0, 18.0, n_samples),
        'aspect_ratio_v': np.random.uniform(12.0, 18.0, n_samples),

        # Envelope properties (omitted from X)
        'r_val_wall': np.random.uniform(1.5, 6.0, n_samples),
        'r_val_roof': np.random.uniform(2.5, 7.0, n_samples),
        'u_val_win': np.random.uniform(0.9, 3.6, n_samples),
        'shgc_win': np.random.uniform(0.22, 0.65, n_samples),

        # Primary Targets
        'pct_delta_cooling': np.random.uniform(-50, 200, n_samples),
        'pct_delta_heating': np.random.uniform(-30, 150, n_samples),
        'pct_delta_fan': np.random.uniform(-20, 80, n_samples),
        'pct_delta_unmet_hours': np.random.uniform(-50, 600, n_samples),
        'delta_unmet_hours': np.random.uniform(-50, 600, n_samples),
        'unmet_occupied_hours': np.random.uniform(50, 500, n_samples)
    }

    # 14 HVAC fault features
    fault_names = [
        'leaky_damper', 'stuck_damper', 'clg_valve_stuck_open', 'clg_valve_stuck_closed',
        'htg_valve_stuck_open', 'htg_valve_stuck_closed', 'no_eco_clg', 'high_htg_limit_tmp',
        'manual_sat_reset', 'fixed_sat', 'always_on', 'no_setup',
        'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high'
    ]
    for fn in fault_names:
        data[fn] = np.random.choice([0.0, 0.25, 0.5, 1.0], size=n_samples)

    return pd.DataFrame(data)


def test_feature_partitioning_strictly_omits_envelope_and_absolute_dimensions(mock_dataset, tmp_path):
    """Verifies that X contains strictly transferable features + vintage_tier and omits envelope & dimensions."""
    csv_path = tmp_path / "mock_data.csv"
    mock_dataset.to_csv(csv_path, index=False)

    X_train, X_test, Y_train, Y_test, Z_train, Z_test, active_features, active_targets = load_and_partition_dataset(
        csv_path=str(csv_path), test_size=0.20, random_state=42
    )

    # 1. Transferable features including vintage_tier should be in X
    expected_transferable = ['hdd18', 'cdd10', 'wwr', 'aspect_ratio', 'occ_hours', 'vintage_tier']
    for f in expected_transferable:
        assert f in active_features, f"Expected {f} in active transferable features"
        assert f in X_train.columns
        assert f in X_test.columns

    # 2. Envelope and absolute dimensions must NOT be in X
    forbidden_features = [
        'r_val_wall', 'r_val_roof', 'u_val_win', 'shgc_win',
        'r_wall', 'r_roof', 'u_win',
        'floor_area_m2', 'aspect_ratio_h', 'aspect_ratio_v'
    ]
    for f in forbidden_features:
        assert f not in active_features, f"Forbidden feature {f} was found in X!"
        assert f not in X_train.columns
        assert f not in X_test.columns

    # 3. Omitted features must be preserved in Z
    for col in ['r_val_wall', 'r_val_roof', 'u_val_win', 'shgc_win', 'floor_area_m2']:
        assert col in Z_train.columns
        assert col in Z_test.columns

    # 4. Total features in X should be exactly 20 (6 context + 14 faults)
    assert len(active_features) == 20


def test_quantile_crossing_safeguard_enforces_monotonicity():
    """Verifies that enforce_quantile_monotonicity enforces lower <= median <= upper for all samples."""
    # Synthetic predictions with deliberate crossings
    q10_pred = np.array([10.0, 50.0, 30.0, -10.0])
    q50_pred = np.array([20.0, 40.0, 30.0, -20.0])  # crossing at index 1 and 3
    q90_pred = np.array([30.0, 35.0, 30.0, 0.0])    # crossing at index 1

    lower, median, upper = enforce_quantile_monotonicity(q10_pred, q50_pred, q90_pred)

    # Assert strict monotonicity: lower <= median <= upper
    assert np.all(lower <= median)
    assert np.all(median <= upper)
    assert np.all(lower <= upper)

    # Sample 0: already ordered [10, 20, 30] -> lower=10, median=20, upper=30
    assert lower[0] == 10.0 and median[0] == 20.0 and upper[0] == 30.0

    # Sample 1: lower = min(50, 40) = 40, median = 40, upper = max(35, 40) = 40
    assert lower[1] == 40.0 and median[1] == 40.0 and upper[1] == 40.0

    # Sample 2: identical [30, 30, 30] -> [30, 30, 30]
    assert lower[2] == 30.0 and median[2] == 30.0 and upper[2] == 30.0

    # Sample 3: lower = min(-10, -20) = -20, median = -20, upper = max(0, -20) = 0
    assert lower[3] == -20.0 and median[3] == -20.0 and upper[3] == 0.0


def test_calculate_probabilistic_metrics():
    """Validates PICP, MPIW, and point accuracy metrics against ground truth for 80% nominal coverage."""
    y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y_lower = np.array([8.0, 18.0, 25.0, 45.0, 48.0])  # Index 3 violates (40 < 45)
    y_median = np.array([11.0, 19.5, 31.0, 42.0, 49.0])
    y_upper = np.array([12.0, 22.0, 35.0, 50.0, 52.0])

    metrics = calculate_probabilistic_metrics(y_true, y_lower, y_median, y_upper, nominal_coverage=80.0)

    # Coverage: 4 out of 5 fall in [lower, upper] -> PICP = 80.0%
    assert metrics['PICP_%'] == pytest.approx(80.0, rel=1e-3)
    assert metrics['Nominal_Coverage_%'] == 80.0
    assert metrics['Coverage_Deficit_%'] == pytest.approx(0.0, abs=1e-3)

    # Widths: [4, 4, 10, 5, 4] -> Mean = 27 / 5 = 5.4
    assert metrics['MPIW'] == pytest.approx(5.4, rel=1e-3)

    # Point accuracy R2 and MAE
    assert 'R2' in metrics
    assert 'MAE' in metrics
    assert metrics['R2'] > 0.95
    assert metrics['MAE'] == pytest.approx(1.1, rel=1e-2)


def test_calculate_interval_envelope_sensitivity():
    """Tests computation of Spearman rank correlation between interval width and omitted envelope."""
    np.random.seed(123)
    n = 100
    r_wall = np.linspace(1.5, 6.0, n)
    u_win = np.linspace(0.9, 3.6, n)
    r_roof = np.random.uniform(2.5, 7.0, n)
    shgc_win = np.random.uniform(0.22, 0.65, n)

    # Simulated width strongly correlated with r_wall and u_win
    widths = 2.0 * r_wall + 5.0 * u_win + np.random.normal(0, 0.1, n)

    z_df = pd.DataFrame({
        'r_val_wall': r_wall,
        'u_val_win': u_win,
        'r_val_roof': r_roof,
        'shgc_win': shgc_win
    })

    corr_df = calculate_interval_envelope_sensitivity(widths, z_df)

    assert not corr_df.empty
    assert 'Spearman_Rho' in corr_df.columns
    assert 'P_Value' in corr_df.columns

    # Check that r_val_wall and u_val_win show strong positive correlation
    wall_corr = corr_df.loc[corr_df['Feature'] == 'r_val_wall', 'Spearman_Rho'].values[0]
    assert wall_corr > 0.8


def test_stratified_vintage_tier_sampling_bounds():
    """Verifies that generated archetypes strictly respect 3-tier vintage bounds."""
    archetypes = generate_archetype_manifest(num_archetypes=30, save_manifest_csv=False)
    assert len(archetypes) == 30

    df = pd.DataFrame(archetypes)

    # 1. 10 archetypes per tier
    tier_counts = df['vintage_tier'].value_counts()
    for t in [1, 2, 3]:
        assert tier_counts[t] == 10

    # 2. Strict envelope bounds per tier
    for t in [1, 2, 3]:
        cfg = VINTAGE_TIERS[t]
        sub = df[df['vintage_tier'] == t]

        assert sub['r_val_wall'].min() >= cfg['r_val_wall'][0]
        assert sub['r_val_wall'].max() <= cfg['r_val_wall'][1]

        assert sub['r_val_roof'].min() >= cfg['r_val_roof'][0]
        assert sub['r_val_roof'].max() <= cfg['r_val_roof'][1]

        assert sub['u_val_win'].min() >= cfg['u_val_win'][0]
        assert sub['u_val_win'].max() <= cfg['u_val_win'][1]

        assert sub['shgc_win'].min() >= cfg['shgc_win'][0]
        assert sub['shgc_win'].max() <= cfg['shgc_win'][1]


def test_rmpiw_and_nmpiw_metrics():
    """Verifies RMPIW and NMPIW calculations against hand-computed ground truth."""
    y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y_lower = np.array([8.0, 18.0, 25.0, 35.0, 45.0])
    y_median = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y_upper = np.array([12.0, 22.0, 35.0, 45.0, 55.0])
    # widths: [4.0, 4.0, 10.0, 10.0, 10.0] -> mpiw = 38 / 5 = 7.6
    # y_range: 50.0 - 10.0 = 40.0 -> nmpiw = (7.6 / 40.0) * 100 = 19.0%
    # rmpiw_i: [4/11, 4/21, 10/31, 10/41, 10/51] with eps=1.0
    # rmpiw_i values: ~ [0.3636, 0.1905, 0.3226, 0.2439, 0.1961] -> sum = 1.3167 -> mean = 0.2633 * 100 = 26.33%

    metrics = calculate_probabilistic_metrics(y_true, y_lower, y_median, y_upper, nominal_coverage=80.0, epsilon=1.0)
    assert 'RMPIW_%' in metrics
    assert 'NMPIW_%' in metrics
    assert metrics['NMPIW_%'] == pytest.approx(19.0, rel=1e-2)
    assert metrics['RMPIW_%'] == pytest.approx(26.33, rel=1e-2)
    assert metrics['MPIW'] == pytest.approx(7.6, rel=1e-2)


def test_fault_stratified_picp_and_validation_floor():
    """Verifies category slicing and 72% coverage floor alerting across 5 fault categories."""
    from src.ml.surrogate_trainer_probabilistic import calculate_fault_stratified_picp

    y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    # Sample 3 (Schedule Overrides) has violation: true=40 outside [45, 52]
    y_lower = np.array([8.0, 18.0, 25.0, 45.0, 48.0])
    y_upper = np.array([12.0, 22.0, 35.0, 52.0, 52.0])

    scen_types = [
        'single_leaky_damper',        # Damper Faults: covered
        'single_clg_valve_stuck_open', # Valve Faults: covered
        'single_no_eco_clg',          # Sensor Biases: covered
        'single_always_on',           # Schedule Overrides: NOT covered (40 < 45) -> 0%
        'dual_damper_valve'           # Dual Interacting Faults: covered
    ]

    report_df = calculate_fault_stratified_picp(
        y_true, y_lower, y_upper, scenario_types=scen_types, target_name='pct_delta_cooling', threshold_pct=72.0
    )

    assert len(report_df) == 5
    assert set(report_df['Fault_Category']) == {
        'Damper Faults', 'Valve Faults', 'Sensor Biases', 'Schedule Overrides', 'Dual Interacting Faults'
    }

    # Check that Schedule Overrides dropped below 72% and triggered flag
    sched_row = report_df[report_df['Fault_Category'] == 'Schedule Overrides'].iloc[0]
    assert sched_row['PICP_%'] == 0.0
    assert sched_row['Passed_Floor_72%'] is False or sched_row['Passed_Floor_72%'] == False

    # Check that other categories passed
    damper_row = report_df[report_df['Fault_Category'] == 'Damper Faults'].iloc[0]
    assert damper_row['PICP_%'] == 100.0
    assert damper_row['Passed_Floor_72%'] is True or damper_row['Passed_Floor_72%'] == True


def test_stratified_archetype_matrix_climate_balance():
    """Verifies that archetype manifest dynamically balances climate regions and vintage tiers without collinearity."""
    archetypes = generate_archetype_manifest(num_archetypes=30, save_manifest_csv=False)
    df = pd.DataFrame(archetypes)
    assert len(df) == 30

    crosstab = pd.crosstab(df['vintage_tier'], df['epw_filename'])
    # Check that every climate region has at least 2 baselines per tier
    assert crosstab.min().min() >= 2
    # Check that vintage tiers are exactly 10 each
    assert list(df['vintage_tier'].value_counts().sort_index()) == [10, 10, 10]


def test_pair_level_dual_fault_slicing():
    """Verifies that pair-level dual fault slicing produces balanced slices (200, 199, 199) and 38 singles."""
    from src.simulation.generator_multi_archetype import generate_archetype_fault_scenarios

    singles, slices, fault_names = generate_archetype_fault_scenarios()
    assert len(singles) == 38
    assert len(slices) == 3

    slice_lens = [len(s) for s in slices]
    assert slice_lens == [200, 199, 199]
    assert sum(slice_lens) == 598

