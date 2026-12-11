"""
test_surrogate_adaptive_conformal.py
Unit and property tests for Inductive Conformal Prediction (ICP) surrogate modeling in
src/ml/surrogate_trainer_adaptive_conformal.py.
"""

import numpy as np
import pandas as pd
import pytest

from src.ml.surrogate_trainer_adaptive_conformal import (
    calculate_conformal_quantile,
    evaluate_conformal_intervals,
    evaluate_fault_stratified_conformal,
    load_and_partition_3way,
    TRANSFERABLE_FEATURE_COLS,
    OMITTED_FEATURE_COLS,
    TARGET_COLS
)


def test_conformal_quantile_finite_sample_formula():
    """Verifies finite-sample quantile formula: level = ceil((N + 1)(1 - alpha)) / N."""
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    n = len(scores)  # 10

    # For alpha = 0.20 (80% confidence), (10 + 1) * 0.80 = 8.8 -> ceil = 9 -> level = 9/10 = 0.90
    q_80 = calculate_conformal_quantile(scores, alpha=0.20)
    assert q_80 == pytest.approx(0.9, abs=1e-5)

    # For alpha = 0.10 (90% confidence), (10 + 1) * 0.90 = 9.9 -> ceil = 10 -> level = 10/10 = 1.00
    q_90 = calculate_conformal_quantile(scores, alpha=0.10)
    assert q_90 == pytest.approx(1.0, abs=1e-5)

    # 90% confidence quantile must be >= 80% confidence quantile
    assert q_90 >= q_80


def test_conformal_quantile_edge_cases():
    """Verifies boundary handling for empty array and extreme alphas."""
    assert calculate_conformal_quantile(np.array([]), alpha=0.20) == 0.0

    scores = np.random.uniform(0.1, 2.0, size=50)
    q_high = calculate_conformal_quantile(scores, alpha=0.01)
    q_low = calculate_conformal_quantile(scores, alpha=0.50)
    assert q_high >= q_low


def test_evaluate_conformal_intervals():
    """Verifies interval evaluation metrics (PICP, Deficit, MPIW, RMPIW)."""
    y_true = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    y_pred = np.array([10.5, 19.5, 31.0, 39.0, 50.0])
    # Lower and Upper intervals
    y_lower = np.array([9.0, 18.0, 28.0, 35.0, 48.0])
    y_upper = np.array([12.0, 22.0, 32.0, 45.0, 52.0])

    # All 5 samples fall inside [y_lower, y_upper] -> PICP = 100%
    metrics = evaluate_conformal_intervals(
        y_true=y_true,
        y_pred_point=y_pred,
        y_lower=y_lower,
        y_upper=y_upper,
        confidence_level=0.80
    )

    assert metrics['PICP_%'] == 100.0
    assert metrics['Coverage_Deficit_%'] == 20.0  # 100% - 80%
    assert metrics['MPIW'] == pytest.approx(np.mean(y_upper - y_lower), abs=1e-4)
    assert metrics['MAE'] == pytest.approx(np.mean(np.abs(y_true - y_pred)), abs=1e-4)
    assert metrics['R2'] > 0.95


def test_conformal_marginal_coverage_synthetic_guarantee():
    """
    Empirical statistical check: tests that inductive conformal prediction achieves
    marginal coverage >= 1 - alpha on exchangeable calibration and test sets.
    """
    np.random.seed(42)
    n_cal = 500
    n_test = 500
    alpha = 0.20  # 80% nominal confidence

    # Simulate true y and predictions with heteroscedastic noise
    x_cal = np.random.uniform(1, 10, n_cal)
    f_cal = 2.0 * x_cal + 5.0
    y_cal = f_cal + np.random.normal(0, 0.2 * x_cal)

    x_test = np.random.uniform(1, 10, n_test)
    f_test = 2.0 * x_test + 5.0
    y_test = f_test + np.random.normal(0, 0.2 * x_test)

    # Magnitude proportional scores
    s_cal = np.abs(y_cal - f_cal) / (np.abs(f_cal) + 1.0)
    q_hat = calculate_conformal_quantile(s_cal, alpha=alpha)

    # Test coverage
    scale_test = np.abs(f_test) + 1.0
    y_lower_test = f_test - q_hat * scale_test
    y_upper_test = f_test + q_hat * scale_test

    covered = (y_test >= y_lower_test) & (y_test <= y_upper_test)
    empirical_picp = np.mean(covered) * 100.0

    # Finite sample coverage must satisfy PICP >= (1 - alpha) - 3*std_error
    std_error = np.sqrt(0.80 * 0.20 / n_test) * 100.0
    assert empirical_picp >= (80.0 - 3 * std_error), f"Empirical PICP {empirical_picp}% failed coverage bound!"


def test_three_way_partition_shapes_and_disjointness():
    """Verifies that 3-way partition produces mutually exclusive and collectively exhaustive splits."""
    csv_path = 'output_sim_data/multi_archetype_outputs_final.csv'
    (
        X_train, Y_train, Meta_train,
        X_cal, Y_cal, Meta_cal,
        X_test, Y_test, Meta_test,
        active_features, active_targets
    ) = load_and_partition_3way(
        csv_path=csv_path,
        test_size=0.20,
        cal_size=0.20,
        random_state=42
    )

    n_train = len(X_train)
    n_cal = len(X_cal)
    n_test = len(X_test)
    total = n_train + n_cal + n_test

    assert total == 11790
    assert abs(n_test / total - 0.20) < 0.01
    assert abs(n_cal / total - 0.20) < 0.01
    assert abs(n_train / total - 0.60) < 0.01

    # Disjointness check via run_id
    train_ids = set(Meta_train['run_id'])
    cal_ids = set(Meta_cal['run_id'])
    test_ids = set(Meta_test['run_id'])

    assert len(train_ids.intersection(cal_ids)) == 0
    assert len(train_ids.intersection(test_ids)) == 0
    assert len(cal_ids.intersection(test_ids)) == 0

    # Feature count and exclusion of omitted envelope variables
    assert len(active_features) == 36
    assert 'vintage_tier' in active_features
    for omitted in OMITTED_FEATURE_COLS:
        assert omitted not in active_features
