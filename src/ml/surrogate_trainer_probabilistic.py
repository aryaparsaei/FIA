"""
surrogate_trainer_probabilistic.py
Probabilistic Surrogate Modeling for HVAC Fault Impact Ratios (FIR) via
Quantile Gradient Boosted Trees (XGBoost).

Implements calibrated 80% credibility intervals [alpha = 0.10, 0.50, 0.90] utilizing
a 3-tier building vintage category as an explicit model input under the Facility Manager
Information Gap: transferable macro-geometry, operating schedule, climate metrics, and
macro vintage_tier (1, 2, 3) are included in the feature matrix X, while continuous physical
envelope parameters (R-values, U-values, SHGC) and building-specific absolute footprint
dimensions are omitted from X and analyzed via post-hoc sensitivity diagnostics.
"""

from datetime import datetime
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb

TODAY_STR = datetime.now().strftime("%Y%m%d")
DEFAULT_DATA_PATH = os.path.join('data', 'multi_archetype_outputs_3tier.csv')
DEFAULT_MODEL_DIR = os.path.join('models', f"{TODAY_STR}_prob_srgts")
DEFAULT_PLOTS_DIR = os.path.join('visualizations', f"{TODAY_STR}_prob_srgts")

# -----------------------------------------------------------------------------
# 1. Feature Partitioning Specifications
# -----------------------------------------------------------------------------
# Transferable feature matrix X (Facility Manager Information Gap)
# Dimensionless and macro-scale features that transfer across diverse buildings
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
    'wwr', 'aspect_ratio', 'occ_hours',
    # Macro Vintage Archetype (categorical / ordinal integer: 1, 2, 3)
    'vintage_tier',
    # 14 HVAC fault intensity variables
    'leaky_damper', 'stuck_damper', 'clg_valve_stuck_open', 'clg_valve_stuck_closed',
    'htg_valve_stuck_open', 'htg_valve_stuck_closed', 'no_eco_clg', 'high_htg_limit_tmp',
    'manual_sat_reset', 'fixed_sat', 'always_on', 'no_setup',
    'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high',
    # 16 Canonical zone-level fault features
    *ZONE_FAULT_COLS
]

# Omitted features Z (epistemic background variance; strictly withheld from X)
OMITTED_FEATURE_COLS = [
    'r_val_wall', 'r_val_roof', 'u_val_win', 'shgc_win',
    'r_wall', 'r_roof', 'u_win',
    'floor_area_m2', 'aspect_ratio_h', 'aspect_ratio_v'
]

# Target Metrics (all % deltas relative to matched baseline)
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

# Quantile levels for calibrated 80% credibility interval (q10, q50, q90)
QUANTILES_80 = {
    'q10': 0.10,
    'q50': 0.50,
    'q90': 0.90
}

# Comparison quantile levels for 90% benchmark interval
QUANTILES_90 = {
    'q05': 0.05,
    'q95': 0.95
}


# Mapping of faults to high-level fault diagnostic categories
FAULT_CATEGORY_MAP = {
    'leaky_damper': 'Damper Faults',
    'stuck_damper': 'Damper Faults',
    'clg_valve_stuck_open': 'Valve Faults',
    'clg_valve_stuck_closed': 'Valve Faults',
    'htg_valve_stuck_open': 'Valve Faults',
    'htg_valve_stuck_closed': 'Valve Faults',
    'no_eco_clg': 'Sensor Biases',
    'high_htg_limit_tmp': 'Sensor Biases',
    'manual_sat_reset': 'Sensor Biases',
    'fixed_sat': 'Sensor Biases',
    'always_on': 'Schedule Overrides',
    'no_setup': 'Schedule Overrides',
    'unocc_clg_sp_too_low': 'Schedule Overrides',
    'unocc_clg_sp_too_high': 'Schedule Overrides',
    # Zone VAV damper faults
    'stuck_vav_damper_core': 'VAV Damper Faults',
    'stuck_vav_damper_south': 'VAV Damper Faults',
    'stuck_vav_damper_north': 'VAV Damper Faults',
    'stuck_vav_damper_east': 'VAV Damper Faults',
    'leaky_vav_damper_core': 'VAV Damper Faults',
    'leaky_vav_damper_south': 'VAV Damper Faults',
    'leaky_vav_damper_north': 'VAV Damper Faults',
    'leaky_vav_damper_east': 'VAV Damper Faults',
    # Zone radiant panel faults
    'stuck_closed_radiant_core': 'Radiant Panel Faults',
    'stuck_closed_radiant_south': 'Radiant Panel Faults',
    'stuck_closed_radiant_north': 'Radiant Panel Faults',
    'stuck_closed_radiant_east': 'Radiant Panel Faults',
    'stuck_open_radiant_core': 'Radiant Panel Faults',
    'stuck_open_radiant_south': 'Radiant Panel Faults',
    'stuck_open_radiant_north': 'Radiant Panel Faults',
    'stuck_open_radiant_east': 'Radiant Panel Faults'
}

DIAGNOSTIC_FAULT_CATEGORIES = [
    'Damper Faults',
    'Valve Faults',
    'Sensor Biases',
    'Schedule Overrides',
    'VAV Damper Faults',
    'Radiant Panel Faults',
    'Dual Interacting Faults'
]


# -----------------------------------------------------------------------------
# 2. Data Loading & Partitioning
# -----------------------------------------------------------------------------
def load_and_partition_dataset(csv_path: str, test_size: float = 0.20, random_state: int = 42, return_metadata: bool = False):
    """
    Loads simulation dataset, partitions features into transferable X and omitted Z,
    ensures vintage_tier is present (synthesizing if missing from legacy CSVs),
    enforces unmet hours denominator clamping (>= 10.0 hrs), and performs a stratified
    holdout train/test split.
    
    If return_metadata is True, also returns test_metadata DataFrame containing scenario_type.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    # Ensure vintage_tier is present; synthesize if missing from legacy CSVs
    if 'vintage_tier' not in df.columns:
        if 'r_val_wall' in df.columns and 'u_val_win' in df.columns:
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

    # Resolve active target columns present in dataframe
    active_targets = [t for t in TARGET_COLS if t in df.columns]
    df = df.dropna(subset=active_targets).reset_index(drop=True)

    # 1. Isolate strictly transferable features for X
    active_features = [f for f in TRANSFERABLE_FEATURE_COLS if f in df.columns]
    # Ensure no omitted envelope or discrete dimension features accidentally slipped into X
    active_features = [f for f in active_features if f not in OMITTED_FEATURE_COLS]

    # 2. Isolate omitted features for Z
    active_omitted = [f for f in OMITTED_FEATURE_COLS if f in df.columns]

    # 3. Stratified split based on scenario_type
    strata = df['scenario_type']
    strata_counts = strata.value_counts()
    single_instance_strata = strata_counts[strata_counts < 2].index
    mask_train_force = strata.isin(single_instance_strata)

    df_forced_train = df[mask_train_force]
    df_splittable = df[~mask_train_force]

    meta_cols = [c for c in ['run_id', 'archetype_id', 'scenario_type'] if c in df.columns]

    X_splittable = df_splittable[active_features]
    Y_splittable = df_splittable[active_targets]
    Z_splittable = df_splittable[active_omitted]
    Meta_splittable = df_splittable[meta_cols]
    strata_splittable = df_splittable['scenario_type']

    X_tr_sub, X_test, Y_tr_sub, Y_test, Z_tr_sub, Z_test, Meta_tr_sub, Meta_test = train_test_split(
        X_splittable, Y_splittable, Z_splittable, Meta_splittable,
        test_size=test_size,
        stratify=strata_splittable,
        random_state=random_state
    )

    X_train = pd.concat([df_forced_train[active_features], X_tr_sub]).reset_index(drop=True)
    Y_train = pd.concat([df_forced_train[active_targets], Y_tr_sub]).reset_index(drop=True)
    Z_train = pd.concat([df_forced_train[active_omitted], Z_tr_sub]).reset_index(drop=True)

    X_test = X_test.reset_index(drop=True)
    Y_test = Y_test.reset_index(drop=True)
    Z_test = Z_test.reset_index(drop=True)
    Meta_test = Meta_test.reset_index(drop=True)

    if return_metadata:
        return X_train, X_test, Y_train, Y_test, Z_train, Z_test, active_features, active_targets, Meta_test
    return X_train, X_test, Y_train, Y_test, Z_train, Z_test, active_features, active_targets


# -----------------------------------------------------------------------------
# 3. Monotonicity Enforcement & Probabilistic Metrics
# -----------------------------------------------------------------------------
def enforce_quantile_monotonicity(q10_pred: np.ndarray, q50_pred: np.ndarray, q90_pred: np.ndarray):
    """
    Applies the monotonic crossing safeguard:
      y_lower  = min(q10, q50)
      y_median = q50
      y_upper  = max(q90, q50)
    guaranteeing that y_lower <= y_median <= y_upper for all samples.
    """
    q10_arr = np.asarray(q10_pred)
    q50_arr = np.asarray(q50_pred)
    q90_arr = np.asarray(q90_pred)

    y_lower = np.minimum(q10_arr, q50_arr)
    y_median = q50_arr
    y_upper = np.maximum(q90_arr, q50_arr)

    return y_lower, y_median, y_upper


def calculate_probabilistic_metrics(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_median: np.ndarray,
    y_upper: np.ndarray,
    nominal_coverage: float = 80.0,
    epsilon: float = 1.0
):
    """
    Calculates:
      - PICP (Prediction Interval Coverage Probability, nominal target ~80%)
      - MPIW (Mean Prediction Interval Width, sharpness)
      - RMPIW (Relative Mean Prediction Interval Width with denominator offset epsilon)
      - NMPIW (Normalized Mean Prediction Interval Width relative to target range)
      - Coverage Deficit (PICP - nominal_coverage)
      - Median Point Accuracy (R2, MAE, RMSE, CV_RMSE%)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_lower = np.asarray(y_lower, dtype=float)
    y_median = np.asarray(y_median, dtype=float)
    y_upper = np.asarray(y_upper, dtype=float)

    # Coverage
    in_interval = (y_true >= y_lower) & (y_true <= y_upper)
    picp = float(np.mean(in_interval) * 100.0)

    # Widths
    widths = y_upper - y_lower
    mpiw = float(np.mean(widths))

    # Relative Mean Prediction Interval Width (RMPIW)
    rmpiw_i = widths / (np.abs(y_true) + epsilon)
    rmpiw = float(np.mean(rmpiw_i) * 100.0)

    # Normalized Mean Prediction Interval Width (NMPIW)
    y_range = float(np.ptp(y_true))
    nmpiw = float((mpiw / y_range * 100.0) if y_range > 0 else 0.0)

    # Point accuracy on median estimate
    r2 = float(r2_score(y_true, y_median))
    mae = float(mean_absolute_error(y_true, y_median))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_median)))
    mean_val = float(np.mean(np.abs(y_true)))
    cv_rmse = float((rmse / mean_val * 100.0) if mean_val != 0 else 0.0)

    return {
        'PICP_%': picp,
        'Nominal_Coverage_%': nominal_coverage,
        'Coverage_Deficit_%': picp - nominal_coverage,
        'MPIW': mpiw,
        'RMPIW_%': rmpiw,
        'NMPIW_%': nmpiw,
        'Median_Width': float(np.median(widths)),
        'R2': r2,
        'MAE': mae,
        'RMSE': rmse,
        'CV_RMSE_%': cv_rmse
    }


def calculate_fault_stratified_picp(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    scenario_types: pd.Series | list | np.ndarray | None = None,
    x_test_df: pd.DataFrame | None = None,
    target_name: str = "target",
    threshold_pct: float = 72.0,
    epsilon: float = 1.0
) -> pd.DataFrame:
    """
    Computes conditional empirical coverage probability (PICP), MPIW, and RMPIW
    sliced across the 5 primary fault categories:
      1. Damper Faults
      2. Valve Faults
      3. Sensor Biases
      4. Schedule Overrides
      5. Dual Interacting Faults

    Flags any category whose empirical coverage falls below threshold_pct (default: 72.0%).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_lower = np.asarray(y_lower, dtype=float)
    y_upper = np.asarray(y_upper, dtype=float)
    n_samples = len(y_true)

    # Determine category per sample
    categories = []
    scen_series = pd.Series(scenario_types) if scenario_types is not None else None

    for i in range(n_samples):
        cat = None
        if scen_series is not None and i < len(scen_series):
            scen = str(scen_series.iloc[i])
            if scen.startswith('dual_'):
                cat = 'Dual Interacting Faults'
            elif scen.startswith('single_'):
                fault_name = scen.replace('single_', '')
                cat = FAULT_CATEGORY_MAP.get(fault_name, 'Other')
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

        covered = (y_t_sub >= y_l_sub) & (y_t_sub <= y_u_sub)
        picp = float(np.mean(covered) * 100.0)
        widths = y_u_sub - y_l_sub
        mpiw = float(np.mean(widths))
        rmpiw = float(np.mean(widths / (np.abs(y_t_sub) + epsilon)) * 100.0)
        passed_floor = bool(picp >= threshold_pct)

        if not passed_floor:
            print(f"  [COVERAGE ALERT] '{cat}' for {target_name} achieved PICP = {picp:.1f}% "
                  f"(below {threshold_pct:.1f}% floor across {count} holdout samples)!")

        records.append({
            'Target_Metric': target_name,
            'Fault_Category': cat,
            'Sample_Count': count,
            'PICP_%': round(picp, 2),
            'MPIW': round(mpiw, 3),
            'RMPIW_%': round(rmpiw, 2),
            'Passed_Floor_72%': passed_floor
        })

    return pd.DataFrame(records)


def calculate_interval_envelope_sensitivity(widths: np.ndarray, z_df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes Spearman rank correlation coefficients between prediction interval width W
    and omitted physical envelope and building dimension parameters.
    """
    records = []
    for col in z_df.columns:
        vals = z_df[col].values
        # Skip non-numeric or constant columns
        if not np.issubdtype(vals.dtype, np.number) or np.std(vals) == 0:
            continue
        rho, p_val = spearmanr(widths, vals, nan_policy='omit')
        records.append({
            'Feature': col,
            'Spearman_Rho': float(rho),
            'Abs_Rho': float(abs(rho)),
            'P_Value': float(p_val)
        })

    corr_df = pd.DataFrame(records)
    if not corr_df.empty:
        corr_df = corr_df.sort_values(by='Abs_Rho', ascending=False).reset_index(drop=True)
    return corr_df


# -----------------------------------------------------------------------------
# 4. Diagnostic Plotting Functions
# -----------------------------------------------------------------------------
def plot_probabilistic_calibration(target: str, y_true: np.ndarray, y_lower: np.ndarray,
                                   y_median: np.ndarray, y_upper: np.ndarray,
                                   plots_dir: str, max_display: int = 80):
    """
    Renders a Calibration & Reliability Diagram:
    Displays true values against calibrated [q10, q90] 80% credibility intervals across
    a representative, ordered slice of holdout test samples.
    """
    os.makedirs(plots_dir, exist_ok=True)
    label = TARGET_LABELS.get(target, target)

    # Sort test instances by median prediction for clear visualization
    sort_idx = np.argsort(y_median)
    if len(sort_idx) > max_display:
        step = len(sort_idx) // max_display
        sampled_idx = sort_idx[::step][:max_display]
    else:
        sampled_idx = sort_idx

    y_t_sub = y_true[sampled_idx]
    y_l_sub = y_lower[sampled_idx]
    y_m_sub = y_median[sampled_idx]
    y_u_sub = y_upper[sampled_idx]

    fig, ax = plt.subplots(figsize=(14, 6), dpi=300)
    x_axis = np.arange(len(sampled_idx))

    # Interval fill
    ax.fill_between(x_axis, y_l_sub, y_u_sub, color='#A9CCE3', alpha=0.55,
                    label='80% Credibility Interval [q10, q90]')
    ax.plot(x_axis, y_m_sub, color='#1B4F72', lw=2.0, label='Median Estimate (q50)')

    # Ground truth: green if inside interval, red if violation
    covered = (y_t_sub >= y_l_sub) & (y_t_sub <= y_u_sub)
    ax.scatter(x_axis[covered], y_t_sub[covered], color='#196F3D', s=35, zorder=4,
               label='Actual Value (Covered)', edgecolors='k', linewidth=0.5)
    ax.scatter(x_axis[~covered], y_t_sub[~covered], color='#C0392B', s=45, marker='x', zorder=5,
               label='Actual Value (Violation)', linewidth=1.5)

    picp = np.mean(covered) * 100.0
    ax.set_title(f"80% Credibility Calibration Diagram: {label}\n(Sample PICP = {picp:.1f}%, Target = 80.0%)",
                 fontweight='bold', fontsize=13)
    ax.set_xlabel("Holdout Test Samples (Sorted by Predicted Impact)", fontweight='bold', fontsize=11)
    ax.set_ylabel(f"Fault Impact Ratio ({label})", fontweight='bold', fontsize=11)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper left', framealpha=0.9)

    plt.tight_layout()
    png_path = os.path.join(plots_dir, f"probabilistic_calibration_{target}.png")
    svg_path = os.path.join(plots_dir, f"probabilistic_calibration_{target}.svg")
    fig.savefig(png_path, bbox_inches='tight')
    fig.savefig(svg_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  • Calibration diagram saved to: {png_path}")


def plot_interval_width_vs_envelope(target: str, widths: np.ndarray, z_df: pd.DataFrame, plots_dir: str):
    """
    Generates scatter/regression plots of prediction interval width W vs omitted envelope parameters.
    """
    os.makedirs(plots_dir, exist_ok=True)
    label = TARGET_LABELS.get(target, target)

    envelope_cols = [c for c in ['r_val_wall', 'u_val_win', 'r_val_roof', 'shgc_win'] if c in z_df.columns]
    if not envelope_cols:
        return

    fig, axes = plt.subplots(1, len(envelope_cols), figsize=(5 * len(envelope_cols), 4.5), dpi=300)
    if len(envelope_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, envelope_cols):
        vals = z_df[col].values
        rho, _ = spearmanr(widths, vals, nan_policy='omit')
        ax.scatter(vals, widths, alpha=0.5, color='#2874A6', edgecolors='k', linewidth=0.4, s=30)
        
        # Fit trendline
        try:
            m, b = np.polyfit(vals, widths, 1)
            ax.plot(vals, m * vals + b, 'r--', lw=1.8, label=f"Trend (Spearman ρ = {rho:+.2f})")
            ax.legend(loc='upper left', fontsize=9)
        except Exception:
            pass

        ax.set_title(f"W vs. {col}", fontweight='bold', fontsize=11)
        ax.set_xlabel(col, fontweight='bold', fontsize=10)
        ax.set_ylabel("Interval Width (q90 - q10)", fontweight='bold', fontsize=10)
        ax.grid(True, linestyle=':', alpha=0.5)

    fig.suptitle(f"Epistemic Uncertainty Sensitivity: {label}", fontweight='bold', fontsize=13, y=1.02)
    plt.tight_layout()
    png_path = os.path.join(plots_dir, f"interval_width_vs_envelope_{target}.png")
    svg_path = os.path.join(plots_dir, f"interval_width_vs_envelope_{target}.svg")
    fig.savefig(png_path, bbox_inches='tight')
    fig.savefig(svg_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  • Interval sensitivity plot saved to: {png_path}")


def plot_combined_probabilistic_dashboard(all_predictions: dict, active_targets: list, plots_dir: str):
    """
    Renders a 2x2 multi-panel dashboard summarizing the probabilistic prediction
    intervals and calibration across all target metrics.
    """
    os.makedirs(plots_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=300)

    for ax, target in zip(axes.flat, active_targets):
        res = all_predictions[target]
        y_true = res['y_true']
        y_lower = res['y_lower']
        y_median = res['y_median']
        y_upper = res['y_upper']
        metrics = res['metrics']
        label = TARGET_LABELS.get(target, target)

        # Sort for smooth display
        sort_idx = np.argsort(y_median)
        if len(sort_idx) > 80:
            step = len(sort_idx) // 80
            sort_idx = sort_idx[::step][:80]

        x_axis = np.arange(len(sort_idx))
        ax.fill_between(x_axis, y_lower[sort_idx], y_upper[sort_idx], color='#A9CCE3', alpha=0.55,
                        label='80% Credibility Interval [q10, q90]')
        ax.plot(x_axis, y_median[sort_idx], color='#1B4F72', lw=2.0, label='Median (q50)')
        ax.scatter(x_axis, y_true[sort_idx], color='#196F3D', s=25, alpha=0.8, edgecolors='k', linewidth=0.4,
                   label='Actual')

        stats_box = (
            f"PICP: {metrics['PICP_%']:.1f}% (Nominal 80%)\n"
            f"MPIW: {metrics['MPIW']:.2f}\n"
            f"Median R²: {metrics['R2']:.3f}\n"
            f"Median MAE: {metrics['MAE']:.2f}"
        )
        ax.text(0.05, 0.95, stats_box, transform=ax.transAxes, verticalalignment='top',
                fontsize=10, bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='#ccc'))

        ax.set_title(label, fontweight='bold', fontsize=12)
        ax.set_xlabel("Sample Instances", fontweight='bold', fontsize=10)
        ax.set_ylabel(label, fontweight='bold', fontsize=10)
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.legend(loc='lower right', fontsize=9)

    plt.tight_layout()
    png_path = os.path.join(plots_dir, "probabilistic_dashboard_grid.png")
    svg_path = os.path.join(plots_dir, "probabilistic_dashboard_grid.svg")
    fig.savefig(png_path, bbox_inches='tight')
    fig.savefig(svg_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  • Combined probabilistic dashboard saved to: {png_path}")


# -----------------------------------------------------------------------------
# 5. Probabilistic Surrogate Training Pipeline
# -----------------------------------------------------------------------------
def train_probabilistic_surrogates(
    csv_path: str,
    output_dir: str,
    plots_dir: str,
    test_size: float = 0.20,
    n_estimators: int = 1000,
    learning_rate: float = 0.02,
    max_depth: int = 5,
    min_child_weight: int = 8,
    subsample: float = 0.85,
    colsample_bytree: float = 0.85,
    random_state: int = 42
):
    """
    Executes end-to-end training of Quantile Gradient Boosted Trees for all target metrics,
    evaluating 80% Credibility Intervals [q10, q50, q90] and benchmark 90% Intervals [q05, q95].
    Exports trained JSON models, metrics tables, comparison reports, and diagnostic plots.
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    print("=" * 78)
    print("PROBABILISTIC SURROGATE MODELING PIPELINE (80% CREDIBILITY INTERVAL)")
    print("=" * 78)
    print(f"Dataset Path        : {csv_path}")
    print(f"Model Save Directory: {output_dir}")
    print(f"Plots Save Directory: {plots_dir}")
    print(f"Credibility Level   : 80% (Quantiles: q10=0.10, q50=0.50, q90=0.90)")
    print(f"Benchmark Level     : 90% (Quantiles: q05=0.05, q95=0.95)")
    print(f"Hyperparameters     : n_est={n_estimators}, lr={learning_rate}, max_depth={max_depth}, "
          f"min_child_weight={min_child_weight}, subsample={subsample}, colsample={colsample_bytree}")
    print("-" * 78)

    # 1. Load and partition dataset
    X_train, X_test, Y_train, Y_test, Z_train, Z_test, active_features, active_targets, Meta_test = load_and_partition_dataset(
        csv_path=csv_path, test_size=test_size, random_state=random_state, return_metadata=True
    )

    print(f"Data Partitioning Complete:")
    print(f"  • Training Samples  : {len(X_train)} ({len(X_train)/(len(X_train)+len(X_test))*100:.1f}%)")
    print(f"  • Holdout Test Runs : {len(X_test)} ({len(X_test)/(len(X_train)+len(X_test))*100:.1f}%)")
    print(f"  • Transferable Features in X ({len(active_features)}): {active_features}")
    print(f"  • Omitted Features in Z ({len(Z_train.columns)}): {list(Z_train.columns)}")
    print(f"  • Target Metrics ({len(active_targets)}): {active_targets}\n")

    all_predictions = {}
    summary_metrics_80 = []
    comparison_records = []
    sensitivity_records = []
    fault_stratified_records = []

    # Combined quantile training dict
    quantiles_to_train = {**QUANTILES_80, **QUANTILES_90}

    # 2. Train quantiles for each target metric
    for target in active_targets:
        label = TARGET_LABELS.get(target, target)
        print(f"\n[{target}] Training Quantile Models for: {label}...")

        y_tr = Y_train[target].values
        y_te = Y_test[target].values

        target_predictions = {}

        for q_name, alpha in quantiles_to_train.items():
            print(f"  • Fitting Quantile {q_name} (alpha={alpha:.2f})...")
            model = xgb.XGBRegressor(
                objective='reg:quantileerror',
                quantile_alpha=alpha,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                random_state=random_state,
                n_jobs=-1
            )
            model.fit(X_train, y_tr)

            # Predict on holdout test set
            preds = model.predict(X_test)
            target_predictions[q_name] = preds

            # Save model binary as JSON
            model_file = os.path.join(output_dir, f"xgb_{target}_{q_name}.json")
            model.save_model(model_file)

        # 3. Enforce monotonic quantile ordering for 80% Credibility Interval:
        # y_lower = min(q10, q50), y_median = q50, y_upper = max(q90, q50)
        y_lower_80, y_median, y_upper_80 = enforce_quantile_monotonicity(
            target_predictions['q10'],
            target_predictions['q50'],
            target_predictions['q90']
        )

        # Enforce monotonic ordering for 90% benchmark interval
        y_lower_90, _, y_upper_90 = enforce_quantile_monotonicity(
            target_predictions['q05'],
            target_predictions['q50'],
            target_predictions['q95']
        )

        # 4. Compute Probabilistic & Calibration Metrics (80% Credibility Interval)
        metrics_80 = calculate_probabilistic_metrics(y_te, y_lower_80, y_median, y_upper_80, nominal_coverage=80.0)
        metrics_90 = calculate_probabilistic_metrics(y_te, y_lower_90, y_median, y_upper_90, nominal_coverage=90.0)

        mpiw_80 = metrics_80['MPIW']
        mpiw_90 = metrics_90['MPIW']
        mpiw_reduction = mpiw_90 - mpiw_80
        pct_reduction = (mpiw_reduction / mpiw_90 * 100.0) if mpiw_90 > 0 else 0.0

        print(f"  • Test Evaluation Results (80% Credibility Interval):")
        print(f"    - PICP (80% Nominal Target)   : {metrics_80['PICP_%']:.2f}% (Deficit: {metrics_80['Coverage_Deficit_%']:+.2f}%)")
        print(f"    - Mean Interval Width (MPIW)  : {mpiw_80:.3f}")
        print(f"    - Relative Width (RMPIW)      : {metrics_80['RMPIW_%']:.2f}%")
        print(f"    - Normalized Width (NMPIW)    : {metrics_80['NMPIW_%']:.2f}%")
        print(f"    - 90% Interval MPIW           : {mpiw_90:.3f}")
        print(f"    - MPIW Reduction              : {mpiw_reduction:.3f} ({pct_reduction:.1f}% narrower)")
        print(f"    - Median Point Estimate R²    : {metrics_80['R2']:.4f}")
        print(f"    - Median Point Estimate MAE   : {metrics_80['MAE']:.3f}")
        print(f"    - Median Point Estimate RMSE  : {metrics_80['RMSE']:.3f}")

        # Compute Fault-Stratified PICP Diagnostic Report
        scen_types = Meta_test['scenario_type'] if 'scenario_type' in Meta_test.columns else None
        target_stratified_df = calculate_fault_stratified_picp(
            y_true=y_te,
            y_lower=y_lower_80,
            y_upper=y_upper_80,
            scenario_types=scen_types,
            x_test_df=X_test,
            target_name=target,
            threshold_pct=72.0
        )
        fault_stratified_records.append(target_stratified_df)

        summary_metrics_80.append({
            'Target_Metric': target,
            'Label': label,
            'PICP_%': round(metrics_80['PICP_%'], 2),
            'Nominal_Coverage_%': 80.0,
            'Coverage_Deficit_%': round(metrics_80['Coverage_Deficit_%'], 2),
            'MPIW_80': round(mpiw_80, 3),
            'RMPIW_%': round(metrics_80['RMPIW_%'], 2),
            'NMPIW_%': round(metrics_80['NMPIW_%'], 2),
            'Median_Width_80': round(metrics_80['Median_Width'], 3),
            'Median_R2': round(metrics_80['R2'], 4),
            'Median_MAE': round(metrics_80['MAE'], 3),
            'Median_RMSE': round(metrics_80['RMSE'], 3),
            'CV_RMSE_%': round(metrics_80['CV_RMSE_%'], 2)
        })

        comparison_records.append({
            'Target_Metric': target,
            'Label': label,
            'MPIW_80%': round(mpiw_80, 3),
            'RMPIW_80%': round(metrics_80['RMPIW_%'], 2),
            'NMPIW_80%': round(metrics_80['NMPIW_%'], 2),
            'MPIW_90%': round(mpiw_90, 3),
            'MPIW_Reduction': round(mpiw_reduction, 3),
            'MPIW_Reduction_%': round(pct_reduction, 2),
            'PICP_80%': round(metrics_80['PICP_%'], 2),
            'PICP_90%': round(metrics_90['PICP_%'], 2),
            'Median_R2': round(metrics_80['R2'], 4),
            'Median_MAE': round(metrics_80['MAE'], 3)
        })

        widths_80 = y_upper_80 - y_lower_80
        all_predictions[target] = {
            'y_true': y_te,
            'y_lower': y_lower_80,
            'y_median': y_median,
            'y_upper': y_upper_80,
            'widths': widths_80,
            'metrics': metrics_80
        }

        # 5. Post-hoc sensitivity analysis of interval width vs omitted features
        corr_df = calculate_interval_envelope_sensitivity(widths_80, Z_test)
        for _, r in corr_df.iterrows():
            sensitivity_records.append({
                'Target_Metric': target,
                'Omitted_Feature': r['Feature'],
                'Spearman_Rho': round(r['Spearman_Rho'], 4),
                'P_Value': r['P_Value']
            })

        # 6. Generate individual diagnostic plots
        plot_probabilistic_calibration(target, y_te, y_lower_80, y_median, y_upper_80, plots_dir)
        plot_interval_width_vs_envelope(target, widths_80, Z_test, plots_dir)

    # 7. Generate combined 2x2 dashboard
    print("\nGenerating combined probabilistic multi-panel dashboard...")
    plot_combined_probabilistic_dashboard(all_predictions, active_targets, plots_dir)

    # 8. Export metrics, comparison, sensitivity, and fault-stratified summary tables
    summary_df = pd.DataFrame(summary_metrics_80)
    summary_path = os.path.join(output_dir, "probabilistic_performance_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSummary metrics table exported to: {summary_path}")

    comparison_df = pd.DataFrame(comparison_records)
    comparison_path = os.path.join(output_dir, "interval_width_comparison_summary.csv")
    comparison_df.to_csv(comparison_path, index=False)
    print(f"Interval width comparison exported to: {comparison_path}")

    sensitivity_df = pd.DataFrame(sensitivity_records)
    sensitivity_path = os.path.join(output_dir, "interval_envelope_sensitivity_summary.csv")
    sensitivity_df.to_csv(sensitivity_path, index=False)
    print(f"Envelope sensitivity summary exported to: {sensitivity_path}")

    fault_stratified_df = pd.concat(fault_stratified_records, ignore_index=True) if fault_stratified_records else pd.DataFrame()
    fault_report_path = os.path.join(output_dir, "fault_stratified_picp_report.csv")
    fault_stratified_df.to_csv(fault_report_path, index=False)
    print(f"Fault-stratified PICP report exported to: {fault_report_path}")

    # 9. Print formatted comparison table
    print("\n" + "=" * 95)
    print("80% CREDIBILITY INTERVAL VS 90% INTERVAL WIDTH (MPIW) COMPARISON TABLE")
    print("=" * 95)
    print(comparison_df.to_string(index=False))

    print("\n" + "=" * 95)
    print("80% CREDIBILITY PROBABILISTIC PERFORMANCE SUMMARY")
    print("=" * 95)
    print(summary_df.to_string(index=False))

    if not fault_stratified_df.empty:
        print("\n" + "=" * 95)
        print("FAULT-STRATIFIED PICP DIAGNOSTIC REPORT (72% MINIMUM COVERAGE FLOOR)")
        print("=" * 95)
        print(fault_stratified_df.to_string(index=False))

    print("\n[SUCCESS] Probabilistic Surrogate Training Pipeline execution complete.")

    return summary_df, comparison_df, sensitivity_df, fault_stratified_df


# -----------------------------------------------------------------------------
# 6. CLI Execution
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Probabilistic Surrogate Model Trainer via XGBoost Quantile Regression (80% Credibility)"
    )
    parser.add_argument(
        '--data-path', '-d', type=str,
        default=DEFAULT_DATA_PATH,
        help=f"Path to multi-archetype simulation CSV dataset (default: {DEFAULT_DATA_PATH})."
    )
    parser.add_argument(
        '--output-dir', '-o', type=str,
        default=DEFAULT_MODEL_DIR,
        help=f"Directory to save trained XGBoost quantile models and summary CSVs (default: {DEFAULT_MODEL_DIR})."
    )
    parser.add_argument(
        '--plots-dir', '-p', type=str,
        default=DEFAULT_PLOTS_DIR,
        help=f"Directory to save diagnostic calibration and interval sensitivity plots (default: {DEFAULT_PLOTS_DIR})."
    )
    parser.add_argument(
        '--test-size', type=float, default=0.20,
        help="Holdout test set fraction (default: 0.20)."
    )
    parser.add_argument(
        '--n-estimators', type=int, default=1000,
        help="Number of trees per quantile model (default: 1000)."
    )
    parser.add_argument(
        '--learning-rate', type=float, default=0.02,
        help="Learning rate for XGBoost quantile regressors (default: 0.02)."
    )
    parser.add_argument(
        '--max-depth', type=int, default=5,
        help="Maximum tree depth for XGBoost quantile regressors (default: 5)."
    )
    parser.add_argument(
        '--min-child-weight', type=int, default=8,
        help="Minimum sum of instance weight in a child (default: 8)."
    )
    parser.add_argument(
        '--subsample', type=float, default=0.85,
        help="Subsample ratio of the training instances (default: 0.85)."
    )
    parser.add_argument(
        '--colsample-bytree', type=float, default=0.85,
        help="Subsample ratio of columns when constructing each tree (default: 0.85)."
    )
    parser.add_argument(
        '--random-state', type=int, default=42,
        help="Random seed for data partitioning and training (default: 42)."
    )

    args = parser.parse_args()

    # Fallback to standard multi_archetype_outputs.csv if primary not found
    if not os.path.exists(args.data_path):
        fallback = os.path.join('data', 'multi_archetype_outputs.csv')
        if os.path.exists(fallback):
            print(f"Primary data path '{args.data_path}' not found, falling back to '{fallback}'.")
            args.data_path = fallback

    train_probabilistic_surrogates(
        csv_path=args.data_path,
        output_dir=args.output_dir,
        plots_dir=args.plots_dir,
        test_size=args.test_size,
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        max_depth=args.max_depth,
        min_child_weight=args.min_child_weight,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        random_state=args.random_state
    )
