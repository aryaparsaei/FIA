"""
surrogate_trainer_probabilistic.py
Probabilistic Surrogate Modeling for HVAC Fault Impact Ratios (FIR) via
Quantile Gradient Boosted Trees (XGBoost).

Implements calibrated 90% prediction intervals [alpha = 0.05, 0.50, 0.95] under the
Facility Manager Information Gap: strictly transferable macro-geometry and climate context
are used in the feature matrix X, while unknown physical envelope parameters (R-values, U-values,
SHGC) and building-specific absolute footprint dimensions are omitted from X and analyzed
via post-hoc sensitivity diagnostics.
"""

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

# -----------------------------------------------------------------------------
# 1. Feature Partitioning Specifications
# -----------------------------------------------------------------------------
# Transferable feature matrix X (Facility Manager Information Gap)
# Dimensionless and macro-scale features that transfer across diverse buildings
TRANSFERABLE_FEATURE_COLS = [
    # Climate metrics
    'hdd18', 'cdd10',
    # Macro geometry & operational context (strictly dimensionless / normalized)
    'wwr', 'aspect_ratio', 'occ_hours',
    # 14 HVAC fault intensity variables
    'leaky_damper', 'stuck_damper', 'clg_valve_stuck_open', 'clg_valve_stuck_closed',
    'htg_valve_stuck_open', 'htg_valve_stuck_closed', 'no_eco_clg', 'high_htg_limit_tmp',
    'manual_sat_reset', 'fixed_sat', 'always_on', 'no_setup',
    'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high'
]

# Omitted features Z (epistemic background variance; withheld from X)
OMITTED_FEATURE_COLS = [
    'r_val_wall', 'r_val_roof', 'u_val_win', 'shgc_win',
    'r_wall', 'r_roof', 'u_win',
    'floor_area_m2', 'aspect_ratio_h', 'aspect_ratio_v'
]

TARGET_COLS = [
    'pct_delta_cooling',
    'pct_delta_heating',
    'pct_delta_fan',
    'delta_unmet_hours'
]

TARGET_LABELS = {
    'pct_delta_cooling': 'Cooling Energy Change [%]',
    'pct_delta_heating': 'Heating Energy Change [%]',
    'pct_delta_fan': 'Fan Energy Use Change [%]',
    'delta_unmet_hours': 'Unmet Occupied Hours Change [hrs]',
    'pct_delta_unmet_hours': 'Unmet Occupied Hours Change [%]'
}

# Quantile levels for calibrated 90% prediction interval
QUANTILES = {
    'q05': 0.05,
    'q50': 0.50,
    'q95': 0.95
}


# -----------------------------------------------------------------------------
# 2. Data Loading & Partitioning
# -----------------------------------------------------------------------------
def load_and_partition_dataset(csv_path: str, test_size: float = 0.20, random_state: int = 42):
    """
    Loads simulation dataset, partitions features into transferable X and omitted Z,
    and performs a stratified holdout train/test split.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    # Resolve active target columns present in dataframe
    active_targets = [t for t in TARGET_COLS if t in df.columns]
    if 'pct_delta_unmet_hours' in df.columns and 'pct_delta_unmet_hours' not in active_targets:
        active_targets.append('pct_delta_unmet_hours')

    df = df.dropna(subset=active_targets).reset_index(drop=True)

    # 1. Isolate strictly transferable features for X
    active_features = [f for f in TRANSFERABLE_FEATURE_COLS if f in df.columns]
    # Ensure no omitted features accidentally slipped into X
    active_features = [f for f in active_features if f not in OMITTED_FEATURE_COLS]

    # 2. Isolate omitted features for Z
    active_omitted = [f for f in OMITTED_FEATURE_COLS if f in df.columns]

    # 3. Stratified split based on scenario_type
    strata = df['scenario_type']
    strata_counts = strata.value_counts()
    single_instance_strata = strata_counts[strata_counts < 2].index
    mask_train_force = strata.isin(single_instance_strata) | strata.str.startswith('single_')

    df_forced_train = df[mask_train_force]
    df_splittable = df[~mask_train_force]

    X_splittable = df_splittable[active_features]
    Y_splittable = df_splittable[active_targets]
    Z_splittable = df_splittable[active_omitted]
    strata_splittable = df_splittable['scenario_type']

    X_tr_sub, X_test, Y_tr_sub, Y_test, Z_tr_sub, Z_test = train_test_split(
        X_splittable, Y_splittable, Z_splittable,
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

    return X_train, X_test, Y_train, Y_test, Z_train, Z_test, active_features, active_targets


# -----------------------------------------------------------------------------
# 3. Monotonicity Enforcement & Probabilistic Metrics
# -----------------------------------------------------------------------------
def enforce_quantile_monotonicity(q05_pred: np.ndarray, q50_pred: np.ndarray, q95_pred: np.ndarray):
    """
    Applies post-prediction monotonic sorting across the predicted quantiles
    to eliminate quantile crossing and guarantee that:
      y_lower <= y_median <= y_upper for all samples.
    """
    q_stack = np.column_stack([q05_pred, q50_pred, q95_pred])
    q_sorted = np.sort(q_stack, axis=1)

    y_lower = q_sorted[:, 0]
    y_median = q_sorted[:, 1]
    y_upper = q_sorted[:, 2]

    return y_lower, y_median, y_upper


def calculate_probabilistic_metrics(y_true: np.ndarray, y_lower: np.ndarray, y_median: np.ndarray, y_upper: np.ndarray):
    """
    Calculates:
      - PICP (Prediction Interval Coverage Probability, nominal target ~90%)
      - MPIW (Mean Prediction Interval Width, sharpness)
      - Coverage Deficit (PICP - 90%)
      - Median Point Accuracy (R2, MAE, RMSE, CV_RMSE%)
    """
    y_true = np.asarray(y_true)
    y_lower = np.asarray(y_lower)
    y_median = np.asarray(y_median)
    y_upper = np.asarray(y_upper)

    # Coverage
    in_interval = (y_true >= y_lower) & (y_true <= y_upper)
    picp = np.mean(in_interval) * 100.0

    # Width
    widths = y_upper - y_lower
    mpiw = np.mean(widths)

    # Point accuracy on median estimate
    r2 = r2_score(y_true, y_median)
    mae = mean_absolute_error(y_true, y_median)
    rmse = np.sqrt(mean_squared_error(y_true, y_median))
    mean_val = np.mean(np.abs(y_true))
    cv_rmse = (rmse / mean_val * 100.0) if mean_val != 0 else 0.0

    return {
        'PICP_%': picp,
        'Nominal_Coverage_%': 90.0,
        'Coverage_Deficit_%': picp - 90.0,
        'MPIW': mpiw,
        'Median_Width': np.median(widths),
        'R2': r2,
        'MAE': mae,
        'RMSE': rmse,
        'CV_RMSE_%': cv_rmse
    }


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
            'Spearman_Rho': rho,
            'Abs_Rho': abs(rho),
            'P_Value': p_val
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
    Displays true values against calibrated [q05, q95] prediction intervals across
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
    ax.fill_between(x_axis, y_l_sub, y_u_sub, color='#A9CCE3', alpha=0.5,
                    label='90% Prediction Interval [q05, q95]')
    ax.plot(x_axis, y_m_sub, color='#1B4F72', lw=2.0, label='Median Estimate (q50)')

    # Ground truth: green if inside interval, red if violation
    covered = (y_t_sub >= y_l_sub) & (y_t_sub <= y_u_sub)
    ax.scatter(x_axis[covered], y_t_sub[covered], color='#196F3D', s=35, zorder=4,
               label='Actual Value (Covered)', edgecolors='k', linewidth=0.5)
    ax.scatter(x_axis[~covered], y_t_sub[~covered], color='#C0392B', s=45, marker='x', zorder=5,
               label='Actual Value (Violation)', linewidth=1.5)

    picp = np.mean(covered) * 100.0
    ax.set_title(f"Probabilistic Calibration Diagram: {label}\n(Sample PICP = {picp:.1f}%, Target = 90.0%)",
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
        ax.set_ylabel("Interval Width (q95 - q05)", fontweight='bold', fontsize=10)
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
        ax.fill_between(x_axis, y_lower[sort_idx], y_upper[sort_idx], color='#A9CCE3', alpha=0.5,
                        label='90% Prediction Interval')
        ax.plot(x_axis, y_median[sort_idx], color='#1B4F72', lw=2.0, label='Median (q50)')
        ax.scatter(x_axis, y_true[sort_idx], color='#196F3D', s=25, alpha=0.8, edgecolors='k', linewidth=0.4,
                   label='Actual')

        stats_box = (
            f"PICP: {metrics['PICP_%']:.1f}% (Nominal 90%)\n"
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
    n_estimators: int = 300,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    random_state: int = 42
):
    """
    Executes end-to-end training of Quantile Gradient Boosted Trees for all target metrics,
    evaluates probabilistic metrics on the holdout test set, analyzes envelope sensitivity,
    and exports trained JSON models, metrics tables, and diagnostic plots.
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    print("=" * 75)
    print("PROBABILISTIC SURROGATE MODELING PIPELINE (XGBOOST QUANTILE REGRESSION)")
    print("=" * 75)
    print(f"Dataset Path        : {csv_path}")
    print(f"Model Save Directory: {output_dir}")
    print(f"Plots Save Directory: {plots_dir}")
    print(f"Quantile Coverage   : 90% (Alpha: 0.05, 0.50, 0.95)")
    print(f"Hyperparameters     : n_est={n_estimators}, lr={learning_rate}, max_depth={max_depth}")
    print("-" * 75)

    # 1. Load and partition dataset
    X_train, X_test, Y_train, Y_test, Z_train, Z_test, active_features, active_targets = load_and_partition_dataset(
        csv_path=csv_path, test_size=test_size, random_state=random_state
    )

    print(f"Data Partitioning Complete:")
    print(f"  • Training Samples  : {len(X_train)} ({len(X_train)/(len(X_train)+len(X_test))*100:.1f}%)")
    print(f"  • Holdout Test Runs : {len(X_test)} ({len(X_test)/(len(X_train)+len(X_test))*100:.1f}%)")
    print(f"  • Transferable Features in X ({len(active_features)}): {active_features}")
    print(f"  • Omitted Features in Z ({len(Z_train.columns)}): {list(Z_train.columns)}")
    print(f"  • Target Metrics ({len(active_targets)}): {active_targets}\n")

    all_predictions = {}
    summary_metrics = []
    sensitivity_records = []

    # 2. Train quantile triplet for each target metric
    for target in active_targets:
        label = TARGET_LABELS.get(target, target)
        print(f"\n[{target}] Training Quantile Triplet for: {label}...")

        y_tr = Y_train[target].values
        y_te = Y_test[target].values

        target_predictions = {}

        for q_name, alpha in QUANTILES.items():
            print(f"  • Fitting Quantile {q_name} (alpha={alpha:.2f})...")
            model = xgb.XGBRegressor(
                objective='reg:quantileerror',
                quantile_alpha=alpha,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                subsample=0.85,
                colsample_bytree=0.85,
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

        # 3. Enforce monotonic quantile ordering (Quantile Crossing Safeguard)
        y_lower, y_median, y_upper = enforce_quantile_monotonicity(
            target_predictions['q05'],
            target_predictions['q50'],
            target_predictions['q95']
        )

        # 4. Compute Probabilistic & Calibration Metrics
        metrics = calculate_probabilistic_metrics(y_te, y_lower, y_median, y_upper)
        print(f"  • Test Evaluation Results:")
        print(f"    - PICP (90% Nominal Coverage) : {metrics['PICP_%']:.2f}% (Deficit: {metrics['Coverage_Deficit_%']:+.2f}%)")
        print(f"    - Mean Interval Width (MPIW)  : {metrics['MPIW']:.3f}")
        print(f"    - Median Estimate R² Score    : {metrics['R2']:.4f}")
        print(f"    - Median Estimate MAE         : {metrics['MAE']:.3f}")
        print(f"    - Median Estimate RMSE        : {metrics['RMSE']:.3f}")

        summary_metrics.append({
            'Target_Metric': target,
            'Label': label,
            'PICP_%': round(metrics['PICP_%'], 2),
            'Nominal_Coverage_%': metrics['Nominal_Coverage_%'],
            'Coverage_Deficit_%': round(metrics['Coverage_Deficit_%'], 2),
            'MPIW': round(metrics['MPIW'], 3),
            'Median_Width': round(metrics['Median_Width'], 3),
            'Median_R2': round(metrics['R2'], 4),
            'Median_MAE': round(metrics['MAE'], 3),
            'Median_RMSE': round(metrics['RMSE'], 3),
            'CV_RMSE_%': round(metrics['CV_RMSE_%'], 2)
        })

        widths = y_upper - y_lower
        all_predictions[target] = {
            'y_true': y_te,
            'y_lower': y_lower,
            'y_median': y_median,
            'y_upper': y_upper,
            'widths': widths,
            'metrics': metrics
        }

        # 5. Post-hoc sensitivity analysis of interval width vs omitted features
        corr_df = calculate_interval_envelope_sensitivity(widths, Z_test)
        for _, r in corr_df.iterrows():
            sensitivity_records.append({
                'Target_Metric': target,
                'Omitted_Feature': r['Feature'],
                'Spearman_Rho': round(r['Spearman_Rho'], 4),
                'P_Value': r['P_Value']
            })

        # 6. Generate individual diagnostic plots
        plot_probabilistic_calibration(target, y_te, y_lower, y_median, y_upper, plots_dir)
        plot_interval_width_vs_envelope(target, widths, Z_test, plots_dir)

    # 7. Generate combined 2x2 dashboard
    print("\nGenerating combined probabilistic multi-panel dashboard...")
    plot_combined_probabilistic_dashboard(all_predictions, active_targets, plots_dir)

    # 8. Export metrics and sensitivity summary tables
    summary_df = pd.DataFrame(summary_metrics)
    summary_path = os.path.join(output_dir, "probabilistic_performance_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSummary metrics table exported to: {summary_path}")

    sensitivity_df = pd.DataFrame(sensitivity_records)
    sensitivity_path = os.path.join(output_dir, "interval_envelope_sensitivity_summary.csv")
    sensitivity_df.to_csv(sensitivity_path, index=False)
    print(f"Envelope sensitivity summary exported to: {sensitivity_path}")

    print("\n" + "=" * 75)
    print("PROBABILISTIC SURROGATE MODELING SUMMARY TABLE")
    print("=" * 75)
    print(summary_df.to_string(index=False))
    print("\n[SUCCESS] Probabilistic Surrogate Training Pipeline execution complete.")

    return summary_df, sensitivity_df


# -----------------------------------------------------------------------------
# 6. CLI Execution
# -----------------------------------------------------------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Probabilistic Surrogate Model Trainer via XGBoost Quantile Regression"
    )
    parser.add_argument(
        '--data-path', '-d', type=str,
        default=os.path.join('data', 'multi_architype_outputs_context_feat.csv'),
        help="Path to multi-archetype simulation CSV dataset."
    )
    parser.add_argument(
        '--output-dir', '-o', type=str,
        default=os.path.join('models', 'surrogate_probabilistic'),
        help="Directory to save trained XGBoost quantile models and summary CSVs."
    )
    parser.add_argument(
        '--plots-dir', '-p', type=str,
        default=os.path.join('visualizations', 'surrogate_probabilistic'),
        help="Directory to save diagnostic calibration and interval sensitivity plots."
    )
    parser.add_argument(
        '--test-size', type=float, default=0.20,
        help="Holdout test set fraction (default: 0.20)."
    )
    parser.add_argument(
        '--n-estimators', type=int, default=300,
        help="Number of trees per quantile model (default: 300)."
    )
    parser.add_argument(
        '--learning-rate', type=float, default=0.05,
        help="Learning rate for XGBoost quantile regressors (default: 0.05)."
    )
    parser.add_argument(
        '--max-depth', type=int, default=6,
        help="Maximum tree depth for XGBoost quantile regressors (default: 6)."
    )
    parser.add_argument(
        '--random-state', type=int, default=42,
        help="Random seed for data partitioning and training (default: 42)."
    )

    args = parser.parse_args()

    # Fallback to standard multi_archetype_outputs.csv if context_feat not found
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
        random_state=args.random_state
    )
