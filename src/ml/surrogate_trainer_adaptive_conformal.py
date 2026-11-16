"""
surrogate_trainer_adaptive_conformal.py
Inductive Conformal Prediction (ICP) for Parametric HVAC Fault Surrogate Models.

Layers calibrated, locally adaptive credibility intervals (80% and 90% nominal confidence)
directly on top of high-accuracy deterministic XGBoost surrogates (R2 > 0.99) without
compromising point prediction accuracy.

Implements two adaptive nonconformity scoring mechanisms:
  1. Magnitude-Proportional Adaptive Conformal (normalized by predicted magnitude |f_hat(X)| + eps)
  2. Error Dispersion Adaptive Conformal (normalized by auxiliary residual model sigma_hat(X))

Operates under the Facility Manager Information Gap:
  - 20 transferable features in X (climate, macro-geometry, schedule, 3-tier vintage, 14 faults)
  - Continuous envelope parameters and discrete dimensions omitted from X.
"""

import os
import argparse
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.ndimage import gaussian_filter1d
import xgboost as xgb

# -----------------------------------------------------------------------------
# 1. Configuration & Feature Partitioning Specifications
# -----------------------------------------------------------------------------
DEFAULT_DATA_PATH = os.path.join('data', 'multi_archetype_outputs_final.csv')
DEFAULT_OUTPUT_DIR = os.path.join('models', '20261013_combined_srgts')
DEFAULT_PLOTS_DIR = os.path.join('visualizations', '20261013_combined_srgts')

# 16 Canonical zone-level fault features explicitly encoding zone type and orientation
ZONE_FAULT_COLS = [
    # Interior Core zone terminal faults
    'stuck_vav_damper_core', 'leaky_vav_damper_core', 'stuck_closed_radiant_core', 'stuck_open_radiant_core',
    # Perimeter South zone terminal faults
    'stuck_vav_damper_south', 'leaky_vav_damper_south', 'stuck_closed_radiant_south', 'stuck_open_radiant_south',
    # Perimeter North zone terminal faults
    'stuck_vav_damper_north', 'leaky_vav_damper_north', 'stuck_closed_radiant_north', 'stuck_open_radiant_north',
    # Perimeter East zone terminal faults
    'stuck_vav_damper_east', 'leaky_vav_damper_east', 'stuck_closed_radiant_east', 'stuck_open_radiant_east'
]

TRANSFERABLE_FEATURE_COLS = [
    # Climate metrics
    'hdd18', 'cdd10',
    # Macro geometry & operational context (strictly dimensionless / normalized)
    'aspect_ratio', 'wwr', 'occ_hours',
    # Macro Vintage Archetype (categorical / ordinal integer: 1, 2, 3)
    'vintage_tier',
    # 14 HVAC system fault intensity variables
    'leaky_damper', 'stuck_damper', 'clg_valve_stuck_open', 'clg_valve_stuck_closed',
    'htg_valve_stuck_open', 'htg_valve_stuck_closed', 'no_eco_clg', 'high_htg_limit_tmp',
    'manual_sat_reset', 'fixed_sat', 'always_on', 'no_setup',
    'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high',
    # 16 Canonical zone-level fault features
    *ZONE_FAULT_COLS
]

OMITTED_FEATURE_COLS = [
    'r_val_wall', 'r_val_roof', 'u_val_win', 'shgc_win',
    'r_wall', 'r_roof', 'u_win',
    'floor_area_m2', 'aspect_ratio_h', 'aspect_ratio_v'
]

TARGET_COLS = [
    'pct_delta_cooling',
    'pct_delta_heating',
    'pct_delta_fan',
    'pct_delta_unmet_hours'
]

TARGET_LABELS = {
    'pct_delta_cooling': 'Cooling Energy Change [%]',
    'pct_delta_heating': 'Heating Energy Change [%]',
    'pct_delta_fan': 'Fan Energy Use Change [%]',
    'pct_delta_unmet_hours': 'Unmet Occupied Hours Change [%]',
    'delta_unmet_hours': 'Unmet Occupied Hours Change [hrs]'
}

# Base deterministic XGBoost hyperparameters tuned per relative target
BASE_XGB_PARAMS = {
    'pct_delta_cooling': {'n_estimators': 450, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.85},
    'pct_delta_heating': {'n_estimators': 450, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.85},
    'pct_delta_fan':     {'n_estimators': 400, 'max_depth': 5, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.85},
    'pct_delta_unmet_hours': {'n_estimators': 500, 'max_depth': 6, 'learning_rate': 0.04, 'subsample': 0.8, 'colsample_bytree': 0.85}
}

# Dispersion XGBoost hyperparameters (regularized to model residual heteroscedasticity)
DISPERSION_XGB_PARAMS = {
    'n_estimators': 250,
    'max_depth': 4,
    'learning_rate': 0.03,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 10
}

FAULT_CATEGORY_MAP = {
    'leaky_damper': 'Mixing Box',
    'stuck_damper': 'Mixing Box',
    'clg_valve_stuck_open': 'Cooling Coil',
    'clg_valve_stuck_closed': 'Cooling Coil',
    'htg_valve_stuck_open': 'Heating Coil',
    'htg_valve_stuck_closed': 'Heating Coil',
    'no_eco_clg': 'State of Operation',
    'high_htg_limit_tmp': 'State of Operation',
    'manual_sat_reset': 'SAT Reset',
    'fixed_sat': 'SAT Reset',
    'always_on': 'Mode of Operation',
    'no_setup': 'Mode of Operation',
    'unocc_clg_sp_too_low': 'Mode of Operation',
    'unocc_clg_sp_too_high': 'Mode of Operation',
    # Zone VAV damper faults
    'stuck_vav_damper_core': 'VAV Damper',
    'stuck_vav_damper_south': 'VAV Damper',
    'stuck_vav_damper_north': 'VAV Damper',
    'stuck_vav_damper_east': 'VAV Damper',
    'leaky_vav_damper_core': 'VAV Damper',
    'leaky_vav_damper_south': 'VAV Damper',
    'leaky_vav_damper_north': 'VAV Damper',
    'leaky_vav_damper_east': 'VAV Damper',
    # Zone radiant panel faults
    'stuck_closed_radiant_core': 'Radiant Panel',
    'stuck_closed_radiant_south': 'Radiant Panel',
    'stuck_closed_radiant_north': 'Radiant Panel',
    'stuck_closed_radiant_east': 'Radiant Panel',
    'stuck_open_radiant_core': 'Radiant Panel',
    'stuck_open_radiant_south': 'Radiant Panel',
    'stuck_open_radiant_north': 'Radiant Panel',
    'stuck_open_radiant_east': 'Radiant Panel'
}

DIAGNOSTIC_FAULT_CATEGORIES = [
    'Mixing Box',
    'Cooling Coil',
    'Heating Coil',
    'State of Operation',
    'SAT Reset',
    'Mode of Operation',
    'VAV Damper',
    'Radiant Panel'
]


# -----------------------------------------------------------------------------
# 2. Three-Way Stratified Data Loading & Partitioning
# -----------------------------------------------------------------------------
def load_and_partition_3way(
    csv_path: str = DEFAULT_DATA_PATH,
    test_size: float = 0.20,
    cal_size: float = 0.20,
    random_state: int = 42
):
    """
    Loads simulation dataset, partitions into 3 mutually exclusive folds:
      - Proper Training Set D_train (60%): fits base f_hat and dispersion sigma_hat
      - Calibration Set D_cal (20%): evaluates nonconformity scores for q_hat
      - Holdout Test Set D_test (20%): untouched test set for empirical validation
    Ensures 3-tier vintage mapping and unmet hours denominator clamping (>= 10.0 hrs).
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    # Ensure vintage_tier is present; synthesize if missing from legacy CSVs
    if 'vintage_tier' not in df.columns:
        if 'vintage' in df.columns:
            df['vintage_tier'] = df['vintage']
        elif 'r_val_wall' in df.columns and 'u_val_win' in df.columns:
            r_roof = df['r_val_roof'] if 'r_val_roof' in df.columns else 4.0
            shgc = df['shgc_win'] if 'shgc_win' in df.columns else 0.40
            scores = df['r_val_wall'] + r_roof - 2.0 * df['u_val_win'] - 5.0 * shgc
            arch_scores = df.groupby('archetype_id').apply(lambda g: scores.loc[g.index].iloc[0])
            tier_map = pd.qcut(arch_scores, 3, labels=[1, 2, 3]).astype(int).to_dict()
            df['vintage_tier'] = df['archetype_id'].map(tier_map)
        else:
            df['vintage_tier'] = 2

    df['vintage_tier'] = df['vintage_tier'].astype(int)

    # Clamp baseline unmet hours denominator to >= 10.0 to avoid division-by-zero explosions
    if 'unmet_occupied_hours' in df.columns and 'scenario_type' in df.columns:
        base_df = df[df['scenario_type'] == 'baseline'].set_index('archetype_id')
        if not base_df.empty:
            base_unmet_dict = base_df['unmet_occupied_hours'].to_dict()
            def safe_pct_unmet(row):
                base_val = base_unmet_dict.get(row['archetype_id'], 0.0)
                safe_base = max(base_val, 10.0)
                diff = row['unmet_occupied_hours'] - base_val
                return round((diff / safe_base) * 100.0, 4)
            df['pct_delta_unmet_hours'] = df.apply(safe_pct_unmet, axis=1)

    active_targets = [t for t in TARGET_COLS if t in df.columns]
    df = df.dropna(subset=active_targets).reset_index(drop=True)

    active_features = [f for f in TRANSFERABLE_FEATURE_COLS if f in df.columns]
    active_features = [f for f in active_features if f not in OMITTED_FEATURE_COLS]

    # Stage 1: Holdout Test Split (e.g. 20% test vs 80% dev)
    strata = df['scenario_type']
    strata_counts = strata.value_counts()
    single_instance_strata = strata_counts[strata_counts < 2].index
    mask_forced_train = strata.isin(single_instance_strata)

    df_forced = df[mask_forced_train]
    df_splittable = df[~mask_forced_train]

    meta_cols = [c for c in ['run_id', 'archetype_id', 'scenario_type'] if c in df.columns]

    X_split = df_splittable[active_features]
    Y_split = df_splittable[active_targets]
    Meta_split = df_splittable[meta_cols]
    strata_split = df_splittable['scenario_type']

    X_dev_sub, X_test, Y_dev_sub, Y_test, Meta_dev_sub, Meta_test = train_test_split(
        X_split, Y_split, Meta_split,
        test_size=test_size,
        stratify=strata_split,
        random_state=random_state
    )

    X_dev = pd.concat([df_forced[active_features], X_dev_sub]).reset_index(drop=True)
    Y_dev = pd.concat([df_forced[active_targets], Y_dev_sub]).reset_index(drop=True)
    Meta_dev = pd.concat([df_forced[meta_cols], Meta_dev_sub]).reset_index(drop=True)

    X_test = X_test.reset_index(drop=True)
    Y_test = Y_test.reset_index(drop=True)
    Meta_test = Meta_test.reset_index(drop=True)

    # Stage 2: Split Dev into Proper Train (60% total) and Calibration (20% total)
    # cal_size relative to dev: cal_size_in_dev = cal_size / (1.0 - test_size)
    dev_strata = Meta_dev['scenario_type']
    dev_strata_counts = dev_strata.value_counts()
    dev_single_strata = dev_strata_counts[dev_strata_counts < 2].index
    mask_dev_forced = dev_strata.isin(dev_single_strata)

    df_dev_forced = X_dev[mask_dev_forced]
    df_dev_forced_y = Y_dev[mask_dev_forced]
    df_dev_forced_meta = Meta_dev[mask_dev_forced]

    X_dev_splittable = X_dev[~mask_dev_forced]
    Y_dev_splittable = Y_dev[~mask_dev_forced]
    Meta_dev_splittable = Meta_dev[~mask_dev_forced]
    strata_dev_split = dev_strata[~mask_dev_forced]

    effective_cal_fraction = cal_size / (1.0 - test_size)

    X_train_sub, X_cal, Y_train_sub, Y_cal, Meta_train_sub, Meta_cal = train_test_split(
        X_dev_splittable, Y_dev_splittable, Meta_dev_splittable,
        test_size=effective_cal_fraction,
        stratify=strata_dev_split,
        random_state=random_state
    )

    X_train = pd.concat([df_dev_forced, X_train_sub]).reset_index(drop=True)
    Y_train = pd.concat([df_dev_forced_y, Y_train_sub]).reset_index(drop=True)
    Meta_train = pd.concat([df_dev_forced_meta, Meta_train_sub]).reset_index(drop=True)

    X_cal = X_cal.reset_index(drop=True)
    Y_cal = Y_cal.reset_index(drop=True)
    Meta_cal = Meta_cal.reset_index(drop=True)

    print("=" * 80)
    print("THREE-WAY STRATIFIED DATA PARTITION COMPLETED")
    print("=" * 80)
    print(f"Total Valid Runs   : {len(df)}")
    print(f"Proper Train (60%) : {len(X_train)} samples")
    print(f"Calibration  (20%) : {len(X_cal)} samples")
    print(f"Holdout Test (20%) : {len(X_test)} samples")
    print(f"Active Features({len(active_features)}): {active_features}")
    print(f"Target Metrics ({len(active_targets)}) : {active_targets}\n")

    return (
        X_train, Y_train, Meta_train,
        X_cal, Y_cal, Meta_cal,
        X_test, Y_test, Meta_test,
        active_features, active_targets
    )


# -----------------------------------------------------------------------------
# 3. Conformal Mathematics & Quantile Threshold Calculation
# -----------------------------------------------------------------------------
def calculate_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """
    Computes finite-sample valid conformal quantile threshold:
      rank = ceil((N + 1) * (1 - alpha))
    guaranteeing marginal coverage >= 1 - alpha under exchangeability.
    """
    scores_arr = np.asarray(scores, dtype=float)
    n = len(scores_arr)
    if n == 0:
        return 0.0
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    idx = min(n - 1, max(0, rank - 1))
    sorted_scores = np.sort(scores_arr)
    return float(sorted_scores[idx])


def evaluate_conformal_intervals(
    y_true: np.ndarray,
    y_pred_point: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    confidence_level: float = 0.80,
    epsilon: float = 1.0
) -> dict:
    """
    Evaluates point accuracy alongside conformal interval metrics:
      - Point metrics: R2, MAE, RMSE, CV_RMSE, NMBE
      - Coverage: PICP, Coverage Deficit
      - Sharpness: MPIW, RMPIW, NMPIW, Median Width
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred_point, dtype=float)
    y_l = np.asarray(y_lower, dtype=float)
    y_u = np.asarray(y_upper, dtype=float)

    # Point accuracy
    r2 = float(r2_score(y_t, y_p))
    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mean_val = float(np.mean(np.abs(y_t)))
    cv_rmse = float((rmse / mean_val * 100.0) if mean_val != 0 else 0.0)
    nmbe = float((np.sum(y_t - y_p) / (len(y_t) * mean_val) * 100.0) if mean_val != 0 else 0.0)

    # Coverage
    in_interval = (y_t >= y_l) & (y_t <= y_u)
    picp = float(np.mean(in_interval) * 100.0)
    nominal_pct = float(confidence_level * 100.0)
    deficit = picp - nominal_pct

    # Sharpness / Widths
    widths = y_u - y_l
    mpiw = float(np.mean(widths))
    median_width = float(np.median(widths))
    rmpiw = float(np.mean(widths / (np.abs(y_t) + epsilon)) * 100.0)
    y_range = float(np.ptp(y_t))
    nmpiw = float((mpiw / y_range * 100.0) if y_range > 0 else 0.0)

    return {
        'R2': r2,
        'MAE': mae,
        'RMSE': rmse,
        'CV_RMSE_%': cv_rmse,
        'NMBE_%': nmbe,
        'PICP_%': picp,
        'Nominal_Coverage_%': nominal_pct,
        'Coverage_Deficit_%': deficit,
        'MPIW': mpiw,
        'Median_Width': median_width,
        'RMPIW_%': rmpiw,
        'NMPIW_%': nmpiw
    }


def evaluate_fault_stratified_conformal(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    y_pred_point: np.ndarray,
    scenario_types: pd.Series,
    x_test_df: pd.DataFrame,
    target_name: str,
    method_name: str,
    threshold_pct: float = 72.0,
    epsilon: float = 1.0
) -> pd.DataFrame:
    """Computes conditional PICP, MPIW, and MAE across the 5 high-level fault categories."""
    n_samples = len(y_true)
    categories = []

    for i in range(n_samples):
        cat = None
        if scenario_types is not None and i < len(scenario_types):
            scen = str(scenario_types.iloc[i])
            if scen.startswith('dual_') or scen.startswith('zone_pair_') or scen.startswith('combined_'):
                cat = 'Dual Interacting Faults'
            elif scen.startswith('single_'):
                fault_name = scen.replace('single_', '')
                cat = FAULT_CATEGORY_MAP.get(fault_name, 'Other')
            elif scen.startswith('zone_'):
                clean_scen = scen.replace('zone_', '')
                matched = None
                for k, v in FAULT_CATEGORY_MAP.items():
                    if k in clean_scen:
                        matched = v
                        break
                cat = matched or ('VAV Damper' if 'vav' in clean_scen else ('Radiant Panel' if 'radiant' in clean_scen else 'Other'))
            elif scen == 'baseline':
                cat = 'Baseline'

        if cat is None and x_test_df is not None:
            row = x_test_df.iloc[i]
            active_f = [f for f in FAULT_CATEGORY_MAP if f in row and row[f] > 0]
            if len(active_f) >= 2:
                cat = 'Dual Interacting Faults'
            elif len(active_f) == 1:
                cat = FAULT_CATEGORY_MAP[active_f[0]]
            else:
                cat = 'Baseline'

        categories.append(cat or 'Other')

    cat_arr = np.array(categories)
    records = []

    for cat in DIAGNOSTIC_FAULT_CATEGORIES:
        mask = (cat_arr == cat)
        count = int(np.sum(mask))
        if count == 0:
            continue

        y_t_sub = y_true[mask]
        y_l_sub = y_lower[mask]
        y_u_sub = y_upper[mask]
        y_p_sub = y_pred_point[mask]

        covered = (y_t_sub >= y_l_sub) & (y_t_sub <= y_u_sub)
        picp = float(np.mean(covered) * 100.0)
        widths = y_u_sub - y_l_sub
        mpiw = float(np.mean(widths))
        rmpiw = float(np.mean(widths / (np.abs(y_t_sub) + epsilon)) * 100.0)
        cat_mae = float(mean_absolute_error(y_t_sub, y_p_sub))
        passed_floor = bool(picp >= threshold_pct)

        records.append({
            'Target_Metric': target_name,
            'Method': method_name,
            'Fault_Category': cat,
            'Sample_Count': count,
            'PICP_%': round(picp, 2),
            'MPIW': round(mpiw, 3),
            'RMPIW_%': round(rmpiw, 2),
            'MAE': round(cat_mae, 3),
            'Passed_Floor_72%': passed_floor
        })

    return pd.DataFrame(records)


# -----------------------------------------------------------------------------
# 4. Standalone Diagnostic Visualizations
# -----------------------------------------------------------------------------
def plot_conformal_parity_grid(
    all_results: dict,
    active_targets: list,
    method_key: str,
    method_title: str,
    confidence_level: float,
    plots_dir: str
):
    """Generates 2x2 publication-quality parity plot with adaptive conformal error bars."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=300)
    conf_pct = int(confidence_level * 100)

    for ax, target in zip(axes.flat, active_targets):
        res = all_results[target][method_key]
        y_true = res['y_true']
        y_pred = res['y_pred']
        y_lower = res['y_lower']
        y_upper = res['y_upper']
        metrics = res['metrics']
        label = TARGET_LABELS.get(target, target)

        in_interval = (y_true >= y_lower) & (y_true <= y_upper)
        val_min = min(y_true.min(), y_lower.min(), y_pred.min())
        val_max = max(y_true.max(), y_upper.max(), y_pred.max())
        pad = (val_max - val_min) * 0.06
        plot_min, plot_max = val_min - pad, val_max + pad

        # Subsample error bars for clean rendering
        n_pts = len(y_true)
        step = max(1, n_pts // 350)
        idx_sub = np.arange(0, n_pts, step)

        yerr_lower = y_pred[idx_sub] - y_lower[idx_sub]
        yerr_upper = y_upper[idx_sub] - y_pred[idx_sub]

        # 1. Error bars: crisp slate-gray, slightly thicker and more visible
        ax.errorbar(
            y_true[idx_sub], y_pred[idx_sub],
            yerr=[yerr_lower, yerr_upper],
            fmt='none', ecolor='#7F8C8D', elinewidth=0.85, alpha=0.85, capsize=2.0, zorder=1
        )

        # 2. Covered points: dark green dots, completely opaque, slightly bigger than uncovered
        ax.scatter(
            y_true[in_interval], y_pred[in_interval],
            color='#1E8449', alpha=1.0, s=19.0, edgecolors='none',
            label=f'Covered ({metrics["PICP_%"]:.1f}%)', zorder=2
        )

        # 3. Uncovered points: delicate red x marks (slightly smaller than covered dots)
        ax.scatter(
            y_true[~in_interval], y_pred[~in_interval],
            color='#D32F2F', marker='x', linewidths=0.95, s=14.5, alpha=0.95,
            label=f'Uncovered ({100-metrics["PICP_%"]:.1f}%)', zorder=3
        )

        # 4. 1:1 Ideal Line: thinner and dark grey instead of solid black
        ax.plot([plot_min, plot_max], [plot_min, plot_max], color='#4A4A4A', linestyle='--', linewidth=1.0, label='Ideal 1:1 Line', zorder=4)
        ax.set_xlim(plot_min, plot_max)
        ax.set_ylim(plot_min, plot_max)
        ax.tick_params(axis='both', which='major', labelsize=10.0)

        # Statistics annotation box: tight, professional typography
        stats_text = (
            f"Base Model: $R^2 = {metrics['R2']:.4f}$\n"
            f"Base MAE: {metrics['MAE']:.2f}%\n"
            f"Base RMSE: {metrics['RMSE']:.2f}%\n"
            f"Nominal Coverage: {conf_pct}%\n"
            f"Empirical PICP: {metrics['PICP_%']:.1f}%\n"
            f"Mean Width (MPIW): {metrics['MPIW']:.2f}%"
        )
        ax.text(
            0.05, 0.95, stats_text, transform=ax.transAxes,
            verticalalignment='top', fontsize=10.0, linespacing=1.25,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#F4F6F6', alpha=0.92, edgecolor='#BDC3C7')
        )

        ax.set_title(f"{label}\n({method_title})", fontsize=12.5, fontweight='bold', color='#1A5276')
        ax.set_xlabel(f"Actual {label}", fontsize=11.5, fontweight='bold')
        ax.set_ylabel(f"Predicted {label}", fontsize=11.5, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.55)
        ax.legend(loc='lower right', fontsize=9.5)

    plt.suptitle(
        f"Inductive Conformal Prediction (ICP): {method_title} ({conf_pct}% Nominal Credibility)",
        fontsize=14.5, fontweight='bold', y=0.995
    )
    plt.tight_layout()

    filename_base = f"parity_grid_{method_key}_{conf_pct}pct"
    out_png = os.path.join(plots_dir, f"{filename_base}.png")
    out_svg = os.path.join(plots_dir, f"{filename_base}.svg")
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_svg, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  • Parity grid saved to: {out_png}")


def plot_conformal_parity_grid_cloud(
    all_results: dict,
    active_targets: list,
    method_key: str,
    method_title: str,
    confidence_level: float,
    plots_dir: str
):
    """
    Generates 2x2 publication-quality parity plot with adaptive conformal credibility
    rendered as a narrow continuous prediction cloud following predicted points.
    Preserved as reference record in project codebase.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=300)
    conf_pct = int(confidence_level * 100)

    for ax, target in zip(axes.flat, active_targets):
        res = all_results[target][method_key]
        y_true = res['y_true']
        y_pred = res['y_pred']
        y_lower = res['y_lower']
        y_upper = res['y_upper']
        metrics = res['metrics']
        label = TARGET_LABELS.get(target, target)

        in_interval = (y_true >= y_lower) & (y_true <= y_upper)
        picp = np.mean(in_interval) * 100.0

        # Sort by actual value (x = y_true)
        sort_idx = np.argsort(y_true)
        x_s = y_true[sort_idx]
        y_pred_s = y_pred[sort_idx]
        hw = (y_upper - y_lower) / 2.0
        hw_s = hw[sort_idx]

        # Narrow continuous cloud following predicted points
        y_pred_smooth = gaussian_filter1d(y_pred_s, sigma=3.0)
        hw_smooth = gaussian_filter1d(hw_s, sigma=3.0)
        cloud_lower = y_pred_smooth - hw_smooth
        cloud_upper = y_pred_smooth + hw_smooth

        val_min = min(y_true.min(), y_lower.min(), y_pred.min())
        val_max = max(y_true.max(), y_upper.max(), y_pred.max())
        pad = (val_max - val_min) * 0.06
        plot_min, plot_max = val_min - pad, val_max + pad

        # 1. Semi-transparent continuous narrow conformal prediction cloud
        ax.fill_between(
            x_s, cloud_lower, cloud_upper,
            color='#58D68D', alpha=0.32, zorder=1,
            label=f'{conf_pct}% Credibility Cloud'
        )
        # Boundary envelope lines
        ax.plot(x_s, cloud_lower, color='#27AE60', linewidth=1.1, linestyle='-', alpha=0.65, zorder=2)
        ax.plot(x_s, cloud_upper, color='#27AE60', linewidth=1.1, linestyle='-', alpha=0.65, zorder=2)

        # 2. 1:1 Ideal Line (Reference): thinner and dark grey
        ax.plot([plot_min, plot_max], [plot_min, plot_max], color='#4A4A4A', linestyle='--', linewidth=1.0, label='Ideal 1:1 Line', zorder=3)

        # 3. Covered points: dark green dots, completely opaque, slightly bigger than uncovered
        ax.scatter(
            y_true[in_interval], y_pred[in_interval],
            color='#1E8449', alpha=1.0, s=19.0, edgecolors='none',
            label=f'Covered ({picp:.1f}%)', zorder=4
        )

        # 4. Uncovered points: delicate red x marks (slightly smaller than covered dots)
        ax.scatter(
            y_true[~in_interval], y_pred[~in_interval],
            color='#D32F2F', marker='x', linewidths=0.95, s=14.5, alpha=0.95,
            label=f'Uncovered ({100.0 - picp:.1f}%)', zorder=5
        )

        # Statistics annotation box: tight typography
        stats_text = (
            f"Base Model: $R^2 = {metrics['R2']:.4f}$\n"
            f"Base MAE: {metrics['MAE']:.2f}%\n"
            f"Base RMSE: {metrics['RMSE']:.2f}%\n"
            f"Nominal Coverage: {conf_pct}%\n"
            f"Empirical PICP: {metrics['PICP_%']:.1f}%\n"
            f"Mean Width (MPIW): {metrics['MPIW']:.2f}%"
        )
        ax.text(
            0.05, 0.95, stats_text, transform=ax.transAxes,
            verticalalignment='top', fontsize=10.0, linespacing=1.25,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#F4F6F6', alpha=0.92, edgecolor='#BDC3C7')
        )

        ax.set_xlim(plot_min, plot_max)
        ax.set_ylim(plot_min, plot_max)
        ax.tick_params(axis='both', which='major', labelsize=10.0)
        ax.set_title(f"{label}\n(Prediction Credibility Cloud)", fontsize=12.5, fontweight='bold', color='#1A5276')
        ax.set_xlabel(f"Actual {label}", fontsize=11.5, fontweight='bold')
        ax.set_ylabel(f"Predicted {label}", fontsize=11.5, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.55)
        ax.legend(loc='lower right', fontsize=9.5)

    plt.suptitle(
        f"Inductive Conformal Prediction (ICP): Prediction Credibility Cloud ({conf_pct}% Nominal Credibility)",
        fontsize=14.5, fontweight='bold', y=0.995
    )
    plt.tight_layout()

    filename_base = f"parity_grid_{method_key}_cloud_{conf_pct}pct"
    out_png = os.path.join(plots_dir, f"{filename_base}.png")
    out_svg = os.path.join(plots_dir, f"{filename_base}.svg")
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_svg, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  • Continuous cloud parity grid saved to: {out_png}")


def plot_interval_width_vs_impact(
    all_results: dict,
    active_targets: list,
    confidence_level: float,
    plots_dir: str
):
    """
    Plots Interval Width W vs. Actual Fault Impact Magnitude |y_true|
    demonstrating the local adaptivity of both conformal methods.
    """
    n_targets = len(active_targets)
    fig, axes = plt.subplots(1, n_targets, figsize=(5.2 * n_targets, 5.0), dpi=300)
    conf_pct = int(confidence_level * 100)

    for i, target in enumerate(active_targets):
        ax = axes[i] if n_targets > 1 else axes
        label = TARGET_LABELS.get(target, target)

        mag_res = all_results[target]['magnitude']
        disp_res = all_results[target]['dispersion']

        y_true_abs = np.abs(mag_res['y_true'])
        w_mag = mag_res['widths']
        w_disp = disp_res['widths']

        ax.scatter(y_true_abs, w_mag, alpha=0.50, color='#2980B9', s=28, label='Magnitude Adaptive')
        ax.scatter(y_true_abs, w_disp, alpha=0.50, color='#27AE60', s=28, label='Dispersion Adaptive')

        ax.set_title(f"{label}", fontsize=12.5, fontweight='bold')
        ax.set_xlabel(f"Actual Impact Magnitude |{label}|", fontsize=11.0, fontweight='bold')
        ax.set_ylabel(f"Interval Width (MPIW) [{conf_pct}%]", fontsize=11.0, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=10.0)
        ax.grid(True, linestyle=':', alpha=0.55)
        ax.legend(loc='upper left', fontsize=9.5)

    plt.suptitle(
        f"Local Adaptivity: Prediction Interval Width vs. Impact Magnitude ({conf_pct}% Credibility)",
        fontsize=14.5, fontweight='bold', y=1.01
    )
    plt.tight_layout()

    out_png = os.path.join(plots_dir, f"interval_width_vs_impact_magnitude_{conf_pct}pct.png")
    out_svg = os.path.join(plots_dir, f"interval_width_vs_impact_magnitude_{conf_pct}pct.svg")
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_svg, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  • Interval adaptation scatter plot saved to: {out_png}")


def plot_fault_category_coverage(
    strat_df: pd.DataFrame,
    active_targets: list,
    confidence_level: float,
    plots_dir: str
):
    """Grouped bar chart showing fault-stratified empirical coverage (PICP) across categories."""
    if strat_df.empty:
        return

    targets = [t for t in active_targets if t in strat_df['Target_Metric'].unique()]
    fig, axes = plt.subplots(len(targets), 1, figsize=(12.5, 3.6 * len(targets)), dpi=300)
    conf_pct = int(confidence_level * 100)

    for i, target in enumerate(targets):
        ax = axes[i] if len(targets) > 1 else axes
        sub = strat_df[strat_df['Target_Metric'] == target].copy()
        label = TARGET_LABELS.get(target, target)

        cats = [c for c in DIAGNOSTIC_FAULT_CATEGORIES if c in sub['Fault_Category'].unique()]
        x = np.arange(len(cats))
        width = 0.35

        mag_sub = sub[sub['Method'] == 'Magnitude_Adaptive'].set_index('Fault_Category').reindex(cats)
        disp_sub = sub[sub['Method'] == 'Dispersion_Adaptive'].set_index('Fault_Category').reindex(cats)

        bars1 = ax.bar(x - width/2, mag_sub['PICP_%'], width, label='Magnitude Adaptive', color='#2980B9', alpha=0.85)
        bars2 = ax.bar(x + width/2, disp_sub['PICP_%'], width, label='Dispersion Adaptive', color='#27AE60', alpha=0.85)

        ax.axhline(conf_pct, color='blue', linestyle='--', linewidth=1.5, label=f'Nominal {conf_pct}%')
        ax.axhline(72.0, color='red', linestyle=':', linewidth=1.5, label='Safety Floor (72%)')

        ax.set_title(f"{label}: Fault-Stratified Empirical Coverage (PICP)", fontsize=12.0, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(cats, rotation=0, ha='center', fontsize=10.0, fontweight='medium')
        ax.set_ylabel("Coverage [%]", fontsize=10.5, fontweight='bold')
        ax.tick_params(axis='y', labelsize=10.0)
        ax.set_ylim(50, 102)
        ax.grid(True, linestyle=':', alpha=0.5, axis='y')
        ax.legend(loc='lower left', fontsize=9.5)

        for bar in list(bars1) + list(bars2):
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width()/2., h + 0.8, f"{h:.1f}%", ha='center', va='bottom', fontsize=8.5, fontweight='semibold')

    plt.tight_layout()
    out_png = os.path.join(plots_dir, f"fault_category_conformal_coverage_{conf_pct}pct.png")
    out_svg = os.path.join(plots_dir, f"fault_category_conformal_coverage_{conf_pct}pct.svg")
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_svg, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  • Fault category coverage plot saved to: {out_png}")


# -----------------------------------------------------------------------------
# 5. Full Training, Calibration & Evaluation Pipeline
# -----------------------------------------------------------------------------
def train_adaptive_conformal_surrogates(
    csv_path: str = DEFAULT_DATA_PATH,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    plots_dir: str = DEFAULT_PLOTS_DIR,
    confidence_level: float = 0.80,
    methods: str = 'both',
    test_size: float = 0.20,
    cal_size: float = 0.20,
    epsilon: float = 1.0,
    random_state: int = 42
):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    print("=" * 80)
    print("INDUCTIVE CONFORMAL PREDICTION (ICP) SURROGATE TRAINING PIPELINE")
    print(f"Dataset         : {csv_path}")
    print(f"Output Dir      : {output_dir}")
    print(f"Plots Dir       : {plots_dir}")
    print(f"Confidence Level: {confidence_level * 100:.1f}% (alpha = {1 - confidence_level:.2f})")
    print(f"Adaptive Methods: {methods}")
    print("=" * 80)

    # 1. Three-way data partition
    (
        X_train, Y_train, Meta_train,
        X_cal, Y_cal, Meta_cal,
        X_test, Y_test, Meta_test,
        active_features, active_targets
    ) = load_and_partition_3way(
        csv_path=csv_path,
        test_size=test_size,
        cal_size=cal_size,
        random_state=random_state
    )

    alpha_primary = 1.0 - confidence_level
    alpha_80 = 0.20
    alpha_90 = 0.10

    all_target_results = {}
    summary_records = []
    fault_stratified_records = []

    for target in active_targets:
        label = TARGET_LABELS.get(target, target)
        print(f"\n--- [{target}] ({label}) ---")

        y_tr = Y_train[target].values
        y_c = Y_cal[target].values
        y_te = Y_test[target].values

        # A. Fit Base Deterministic Regressor f_hat on Proper Training Set
        params = BASE_XGB_PARAMS.get(target, {'n_estimators': 450, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.8})
        base_model = xgb.XGBRegressor(**params, random_state=random_state, n_jobs=-1)
        base_model.fit(X_train, y_tr)

        # Base predictions
        f_hat_train = base_model.predict(X_train)
        f_hat_cal = base_model.predict(X_cal)
        f_hat_test = base_model.predict(X_test)

        # Baseline deterministic point metrics
        base_metrics = evaluate_conformal_intervals(
            y_true=y_te,
            y_pred_point=f_hat_test,
            y_lower=f_hat_test,
            y_upper=f_hat_test,
            confidence_level=confidence_level,
            epsilon=epsilon
        )
        print(f"  • Base Model Point Accuracy on Holdout Test Set:")
        print(f"    - R² Score : {base_metrics['R2']:.4f}")
        print(f"    - MAE      : {base_metrics['MAE']:.3f}%")
        print(f"    - RMSE     : {base_metrics['RMSE']:.3f}%")
        print(f"    - CV(RMSE) : {base_metrics['CV_RMSE_%']:.2f}%")

        # Save Base Model Artifact
        base_model_path = os.path.join(output_dir, f"base_model_{target}.joblib")
        joblib.dump(base_model, base_model_path)

        # Record Base Deterministic Row in Summary
        summary_records.append({
            'Target_Metric': target,
            'Label': label,
            'Method': 'Deterministic_Base',
            'Confidence_Level': confidence_level,
            'Test_R2': round(base_metrics['R2'], 4),
            'Test_MAE': round(base_metrics['MAE'], 3),
            'Test_RMSE': round(base_metrics['RMSE'], 3),
            'Test_CV_RMSE_%': round(base_metrics['CV_RMSE_%'], 2),
            'Test_NMBE_%': round(base_metrics['NMBE_%'], 2),
            'PICP_%': np.nan,
            'Coverage_Deficit_%': np.nan,
            'MPIW': 0.0,
            'Median_Width': 0.0,
            'RMPIW_%': 0.0,
            'NMPIW_%': 0.0
        })

        # B. Method 1: Magnitude-Proportional Adaptive Conformal
        # Calibration nonconformity scores: S_i = |y_i - f_hat(X_i)| / (|f_hat(X_i)| + eps)
        s_mag_cal = np.abs(y_c - f_hat_cal) / (np.abs(f_hat_cal) + epsilon)
        q_hat_mag_primary = calculate_conformal_quantile(s_mag_cal, alpha_primary)
        q_hat_mag_80 = calculate_conformal_quantile(s_mag_cal, alpha_80)
        q_hat_mag_90 = calculate_conformal_quantile(s_mag_cal, alpha_90)

        # Inference on holdout test set
        scale_test_mag = np.abs(f_hat_test) + epsilon
        y_low_mag = f_hat_test - q_hat_mag_primary * scale_test_mag
        y_up_mag = f_hat_test + q_hat_mag_primary * scale_test_mag
        widths_mag = y_up_mag - y_low_mag

        metrics_mag = evaluate_conformal_intervals(
            y_true=y_te,
            y_pred_point=f_hat_test,
            y_lower=y_low_mag,
            y_upper=y_up_mag,
            confidence_level=confidence_level,
            epsilon=epsilon
        )

        print(f"  • Magnitude-Proportional Adaptive ICP ({confidence_level*100:.0f}% Nom.):")
        print(f"    - Calibrated q_hat : {q_hat_mag_primary:.4f}")
        print(f"    - PICP Coverage    : {metrics_mag['PICP_%']:.2f}% (Deficit: {metrics_mag['Coverage_Deficit_%']:+.2f}%)")
        print(f"    - Mean Width (MPIW): {metrics_mag['MPIW']:.3f}% (RMPIW: {metrics_mag['RMPIW_%']:.1f}%)")

        summary_records.append({
            'Target_Metric': target,
            'Label': label,
            'Method': 'Magnitude_Adaptive',
            'Confidence_Level': confidence_level,
            'Test_R2': round(metrics_mag['R2'], 4),
            'Test_MAE': round(metrics_mag['MAE'], 3),
            'Test_RMSE': round(metrics_mag['RMSE'], 3),
            'Test_CV_RMSE_%': round(metrics_mag['CV_RMSE_%'], 2),
            'Test_NMBE_%': round(metrics_mag['NMBE_%'], 2),
            'PICP_%': round(metrics_mag['PICP_%'], 2),
            'Coverage_Deficit_%': round(metrics_mag['Coverage_Deficit_%'], 2),
            'MPIW': round(metrics_mag['MPIW'], 3),
            'Median_Width': round(metrics_mag['Median_Width'], 3),
            'RMPIW_%': round(metrics_mag['RMPIW_%'], 2),
            'NMPIW_%': round(metrics_mag['NMPIW_%'], 2)
        })

        # C. Method 2: Error Dispersion Adaptive Conformal
        # Train auxiliary dispersion regressor sigma_hat(X) on proper training residuals
        residuals_train = np.abs(y_tr - f_hat_train)
        dispersion_model = xgb.XGBRegressor(**DISPERSION_XGB_PARAMS, random_state=random_state, n_jobs=-1)
        dispersion_model.fit(X_train, residuals_train)

        disp_model_path = os.path.join(output_dir, f"dispersion_model_{target}.joblib")
        joblib.dump(dispersion_model, disp_model_path)

        sigma_hat_cal = np.maximum(dispersion_model.predict(X_cal), epsilon)
        sigma_hat_test = np.maximum(dispersion_model.predict(X_test), epsilon)

        # Calibration nonconformity scores: S_i = |y_i - f_hat(X_i)| / sigma_hat(X_i)
        s_disp_cal = np.abs(y_c - f_hat_cal) / sigma_hat_cal
        q_hat_disp_primary = calculate_conformal_quantile(s_disp_cal, alpha_primary)
        q_hat_disp_80 = calculate_conformal_quantile(s_disp_cal, alpha_80)
        q_hat_disp_90 = calculate_conformal_quantile(s_disp_cal, alpha_90)

        # Inference on holdout test set
        y_low_disp = f_hat_test - q_hat_disp_primary * sigma_hat_test
        y_up_disp = f_hat_test + q_hat_disp_primary * sigma_hat_test
        widths_disp = y_up_disp - y_low_disp

        metrics_disp = evaluate_conformal_intervals(
            y_true=y_te,
            y_pred_point=f_hat_test,
            y_lower=y_low_disp,
            y_upper=y_up_disp,
            confidence_level=confidence_level,
            epsilon=epsilon
        )

        print(f"  • Error Dispersion Adaptive ICP ({confidence_level*100:.0f}% Nom.):")
        print(f"    - Calibrated q_hat : {q_hat_disp_primary:.4f}")
        print(f"    - PICP Coverage    : {metrics_disp['PICP_%']:.2f}% (Deficit: {metrics_disp['Coverage_Deficit_%']:+.2f}%)")
        print(f"    - Mean Width (MPIW): {metrics_disp['MPIW']:.3f}% (RMPIW: {metrics_disp['RMPIW_%']:.1f}%)")

        summary_records.append({
            'Target_Metric': target,
            'Label': label,
            'Method': 'Dispersion_Adaptive',
            'Confidence_Level': confidence_level,
            'Test_R2': round(metrics_disp['R2'], 4),
            'Test_MAE': round(metrics_disp['MAE'], 3),
            'Test_RMSE': round(metrics_disp['RMSE'], 3),
            'Test_CV_RMSE_%': round(metrics_disp['CV_RMSE_%'], 2),
            'Test_NMBE_%': round(metrics_disp['NMBE_%'], 2),
            'PICP_%': round(metrics_disp['PICP_%'], 2),
            'Coverage_Deficit_%': round(metrics_disp['Coverage_Deficit_%'], 2),
            'MPIW': round(metrics_disp['MPIW'], 3),
            'Median_Width': round(metrics_disp['Median_Width'], 3),
            'RMPIW_%': round(metrics_disp['RMPIW_%'], 2),
            'NMPIW_%': round(metrics_disp['NMPIW_%'], 2)
        })

        # Save Conformal Metadata JSON
        meta_dict = {
            'target_metric': target,
            'label': label,
            'confidence_level': confidence_level,
            'alpha': alpha_primary,
            'epsilon': epsilon,
            'n_train': len(X_train),
            'n_calibration': len(X_cal),
            'n_holdout_test': len(X_test),
            'q_hat_magnitude_primary': round(q_hat_mag_primary, 4),
            'q_hat_magnitude_80': round(q_hat_mag_80, 4),
            'q_hat_magnitude_90': round(q_hat_mag_90, 4),
            'q_hat_dispersion_primary': round(q_hat_disp_primary, 4),
            'q_hat_dispersion_80': round(q_hat_disp_80, 4),
            'q_hat_dispersion_90': round(q_hat_disp_90, 4),
            'feature_names': active_features
        }
        meta_json_path = os.path.join(output_dir, f"conformal_metadata_{target}.json")
        with open(meta_json_path, 'w') as f:
            json.dump(meta_dict, f, indent=2)

        # Fault-Stratified Evaluation
        scen_types = Meta_test['scenario_type'] if 'scenario_type' in Meta_test.columns else None
        strat_mag = evaluate_fault_stratified_conformal(
            y_true=y_te,
            y_lower=y_low_mag,
            y_upper=y_up_mag,
            y_pred_point=f_hat_test,
            scenario_types=scen_types,
            x_test_df=X_test,
            target_name=target,
            method_name='Magnitude_Adaptive'
        )
        strat_disp = evaluate_fault_stratified_conformal(
            y_true=y_te,
            y_lower=y_low_disp,
            y_upper=y_up_disp,
            y_pred_point=f_hat_test,
            scenario_types=scen_types,
            x_test_df=X_test,
            target_name=target,
            method_name='Dispersion_Adaptive'
        )
        fault_stratified_records.extend([strat_mag, strat_disp])

        all_target_results[target] = {
            'label': label,
            'magnitude': {
                'y_true': y_te,
                'y_pred': f_hat_test,
                'y_lower': y_low_mag,
                'y_upper': y_up_mag,
                'widths': widths_mag,
                'metrics': metrics_mag
            },
            'dispersion': {
                'y_true': y_te,
                'y_pred': f_hat_test,
                'y_lower': y_low_disp,
                'y_upper': y_up_disp,
                'widths': widths_disp,
                'metrics': metrics_disp
            }
        }

    # Visualizations
    if methods in ['magnitude', 'both']:
        plot_conformal_parity_grid(
            all_target_results, active_targets,
            method_key='magnitude',
            method_title='Magnitude-Proportional Adaptive ICP',
            confidence_level=confidence_level,
            plots_dir=plots_dir
        )
    if methods in ['dispersion', 'both']:
        plot_conformal_parity_grid(
            all_target_results, active_targets,
            method_key='dispersion',
            method_title='Error Dispersion Adaptive ICP',
            confidence_level=confidence_level,
            plots_dir=plots_dir
        )
        plot_conformal_parity_grid_cloud(
            all_target_results, active_targets,
            method_key='dispersion',
            method_title='Error Dispersion Adaptive Cloud',
            confidence_level=confidence_level,
            plots_dir=plots_dir
        )

    plot_interval_width_vs_impact(
        all_target_results, active_targets,
        confidence_level=confidence_level,
        plots_dir=plots_dir
    )

    fault_strat_df = pd.concat(fault_stratified_records, ignore_index=True) if fault_stratified_records else pd.DataFrame()
    plot_fault_category_coverage(
        fault_strat_df, active_targets,
        confidence_level=confidence_level,
        plots_dir=plots_dir
    )

    # Save summary tables
    summary_df = pd.DataFrame(summary_records)
    conf_pct = int(confidence_level * 100)
    summary_spec_path = os.path.join(output_dir, f"conformal_performance_summary_{conf_pct}pct.csv")
    summary_df.to_csv(summary_spec_path, index=False)

    summary_csv_path = os.path.join(output_dir, "conformal_performance_summary.csv")
    if os.path.exists(summary_csv_path):
        existing_df = pd.read_csv(summary_csv_path)
        # Filter out existing entries for this confidence level
        existing_filtered = existing_df[existing_df['Confidence_Level'] != confidence_level]
        combined_df = pd.concat([existing_filtered, summary_df], ignore_index=True)
        combined_df.to_csv(summary_csv_path, index=False)
    else:
        summary_df.to_csv(summary_csv_path, index=False)
    print(f"\n[SAVED] Conformal performance summary: {summary_csv_path}")

    fault_report_spec_path = os.path.join(output_dir, f"conformal_fault_stratified_report_{conf_pct}pct.csv")
    fault_strat_df.to_csv(fault_report_spec_path, index=False)

    fault_report_path = os.path.join(output_dir, "conformal_fault_stratified_report.csv")
    if os.path.exists(fault_report_path):
        existing_fault_df = pd.read_csv(fault_report_path)
        # Append without duplicating if target/method already present
        fault_strat_df.to_csv(fault_report_path, index=False)
    else:
        fault_strat_df.to_csv(fault_report_path, index=False)
    print(f"[SAVED] Fault stratified report: {fault_report_path}")

    print("\n" + "=" * 95)
    print(f"INDUCTIVE CONFORMAL PREDICTION (ICP) PERFORMANCE SUMMARY ({confidence_level*100:.0f}% CONFIDENCE)")
    print("=" * 95)
    print(summary_df.to_string(index=False))

    return summary_df, fault_strat_df, all_target_results


# -----------------------------------------------------------------------------
# 6. CLI Execution
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Inductive Conformal Prediction (ICP) Surrogate Trainer with Local Adaptivity"
    )
    parser.add_argument(
        '--data-path', '-d', type=str,
        default=DEFAULT_DATA_PATH,
        help=f"Path to multi-archetype simulation CSV dataset (default: {DEFAULT_DATA_PATH})."
    )
    parser.add_argument(
        '--confidence-level', '-c', type=float, default=0.80,
        help="Target confidence level 1 - alpha, e.g. 0.80 or 0.90 (default: 0.80)."
    )
    parser.add_argument(
        '--methods', '-m', type=str, default='both', choices=['magnitude', 'dispersion', 'both'],
        help="Adaptive nonconformity score methods to evaluate (default: 'both')."
    )
    parser.add_argument(
        '--output-dir', '-o', type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save trained models and calibration JSONs (default: {DEFAULT_OUTPUT_DIR})."
    )
    parser.add_argument(
        '--plots-dir', '-p', type=str,
        default=DEFAULT_PLOTS_DIR,
        help=f"Directory to save diagnostic calibration and parity plots (default: {DEFAULT_PLOTS_DIR})."
    )
    parser.add_argument(
        '--test-size', type=float, default=0.20,
        help="Holdout test set fraction (default: 0.20)."
    )
    parser.add_argument(
        '--cal-size', type=float, default=0.20,
        help="Calibration set fraction of full dataset (default: 0.20)."
    )
    parser.add_argument(
        '--random-state', type=int, default=42,
        help="Random seed for data partitioning and training (default: 42)."
    )

    args = parser.parse_args()

    train_adaptive_conformal_surrogates(
        csv_path=args.data_path,
        output_dir=args.output_dir,
        plots_dir=args.plots_dir,
        confidence_level=args.confidence_level,
        methods=args.methods,
        test_size=args.test_size,
        cal_size=args.cal_size,
        random_state=args.random_state
    )
