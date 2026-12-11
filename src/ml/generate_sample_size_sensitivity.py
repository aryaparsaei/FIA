"""
generate_sample_size_sensitivity.py
Empirical Sample Size Sensitivity & Learning Curve Generator for HVAC Fault Surrogate Models.

Evaluates:
  - Model convergence and sample sufficiency across progressive training data budgets
    (10%, 25%, 50%, 75%, 100% of proper training data) from data/multi_archetype_outputs_final.csv.
  - Keeps the 20% holdout test set (N = 2,358) strictly fixed for honest out-of-sample comparison.
  - Computes R2, MAE, and RMSE for all 4 target metrics at each budget level.
  - Exports numerical results to data/manifests/sample_size_sensitivity_summary.csv.
  - Generates publication-ready vector and raster figures in visualizations/20261013_combined_srgts/.

Integrity Rule:
  Read-only access to existing simulation data; zero modifications to existing scripts or models.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.exceptions import UndefinedMetricWarning

warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.ml.surrogate_trainer_adaptive_conformal import (
    load_and_partition_3way,
    BASE_XGB_PARAMS,
    TARGET_COLS,
    TARGET_LABELS
)

DATA_PATH = os.path.join('output_sim_data', 'multi_archetype_outputs_final.csv')
MANIFEST_DIR = os.path.join('output_sim_data', 'manifests')
PLOTS_DIR = os.path.join('output', 'figures', 'surrogates')
SUMMARY_CSV_PATH = os.path.join(MANIFEST_DIR, 'sample_size_sensitivity_summary.csv')


def run_sample_size_sensitivity(
    data_path: str = DATA_PATH,
    plots_dir: str = PLOTS_DIR,
    summary_csv: str = SUMMARY_CSV_PATH,
    random_state: int = 42
) -> pd.DataFrame:
    os.makedirs(MANIFEST_DIR, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    print("=" * 80)
    print("SURROGATE SAMPLE SIZE SENSITIVITY & LEARNING CURVE ANALYSIS")
    print(f"Dataset Path: {data_path}")
    print(f"Plots Dir:    {plots_dir}")
    print("=" * 80)

    # 1. Load Partitioned Data (Identical to Production Split)
    (
        X_train_full, Y_train_full, Meta_train_full,
        X_cal, Y_cal, Meta_cal,
        X_test, Y_test, Meta_test,
        active_features, active_targets
    ) = load_and_partition_3way(
        csv_path=data_path,
        test_size=0.20,
        cal_size=0.20,
        random_state=random_state
    )

    n_train_full = len(X_train_full)
    n_test = len(X_test)
    total_scale = len(X_train_full) + len(X_cal) + len(X_test)
    print(f"[Sensitivity] Full Proper Train Size: {n_train_full} | Fixed Holdout Test Size: {n_test}")

    # Training fractions to test
    fractions = [0.10, 0.25, 0.50, 0.75, 1.00]
    records = []

    for frac in fractions:
        n_sub = int(round(n_train_full * frac))
        effective_total_sims = int(round(total_scale * frac))

        # Subsample training data deterministically
        np.random.seed(random_state + int(frac * 100))
        sub_indices = np.random.choice(n_train_full, size=n_sub, replace=False)
        sub_indices = np.sort(sub_indices)

        X_sub = X_train_full.iloc[sub_indices].reset_index(drop=True)
        Y_sub = Y_train_full.iloc[sub_indices].reset_index(drop=True)

        print(f"\n--- Testing Budget Fraction {frac*100:3.0f}%: {n_sub} Train Samples (Equiv. Fleet: ~{effective_total_sims} sims) ---")

        for target in active_targets:
            label = TARGET_LABELS.get(target, target)
            y_tr = Y_sub[target].values
            y_te = Y_test[target].values

            params = BASE_XGB_PARAMS.get(target, {'n_estimators': 450, 'max_depth': 6, 'learning_rate': 0.05, 'subsample': 0.8})
            model = xgb.XGBRegressor(**params, random_state=random_state, n_jobs=-1)
            model.fit(X_sub, y_tr)

            y_pred = model.predict(X_test)

            r2 = float(r2_score(y_te, y_pred))
            mae = float(mean_absolute_error(y_te, y_pred))
            rmse = float(np.sqrt(mean_squared_error(y_te, y_pred)))

            print(f"  • {label:32s}: R² = {r2:.4f} | MAE = {mae:6.2f}% | RMSE = {rmse:6.2f}%")

            records.append({
                'Fraction': frac,
                'Train_Fraction_%': int(frac * 100),
                'Train_Samples': n_sub,
                'Equivalent_Total_Fleet': effective_total_sims,
                'Target_Metric': target,
                'Label': label,
                'R2': round(r2, 4),
                'MAE_%': round(mae, 3),
                'RMSE_%': round(rmse, 3)
            })

    results_df = pd.DataFrame(records)
    results_df.to_csv(summary_csv, index=False)
    print(f"\n[Summary] Tabulated sensitivity results saved -> {summary_csv}")

    # 2. Render Publication-Quality Learning Curves
    plot_learning_curves(results_df, plots_dir)
    return results_df


def plot_learning_curves(df: pd.DataFrame, plots_dir: str):
    """Generates clean, publication-ready multi-panel learning curve plots."""
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0), dpi=300)

    train_sizes = sorted(df['Train_Samples'].unique())
    fleet_sizes = [int(round(s / 0.60)) for s in train_sizes]

    targets = [
        ('pct_delta_cooling', 'Cooling Energy', '#2980B9', 'o'),
        ('pct_delta_heating', 'Heating Energy', '#C0392B', 's'),
        ('pct_delta_fan', 'Fan Energy', '#27AE60', '^'),
        ('pct_delta_unmet_hours', 'Unmet Hours', '#8E44AD', 'D')
    ]

    # Panel 1: R2 Score Convergence
    ax1 = axes[0]
    for target, label, color, marker in targets:
        sub = df[df['Target_Metric'] == target].sort_values('Train_Samples')
        ax1.plot(
            sub['Train_Samples'], sub['R2'],
            color=color, marker=marker, markersize=6.5, linewidth=2.0, alpha=0.92,
            label=f"{label} ($R^2 = {sub['R2'].iloc[-1]:.3f}$)"
        )
    ax1.set_title('(A) Determination Coefficient ($R^2$) Convergence', fontsize=12, fontweight='bold', pad=8)
    ax1.set_xlabel('Proper Training Sample Size ($N_{\\mathrm{train}}$)', fontsize=10.5, fontweight='bold')
    ax1.set_ylabel('Holdout Test $R^2$ Score', fontsize=10.5, fontweight='bold')
    ax1.set_ylim(0.70, 1.01)
    ax1.axhline(0.95, color='gray', linestyle=':', linewidth=0.8, alpha=0.7)
    ax1.axhline(0.90, color='gray', linestyle=':', linewidth=0.8, alpha=0.7)
    ax1.grid(True, linestyle=':', alpha=0.55)
    ax1.legend(loc='lower right', fontsize=9.0, framealpha=0.92)

    # Secondary X-axis for Equivalent Total Fleet Size
    ax1_top = ax1.twiny()
    ax1_top.set_xlim(ax1.get_xlim())
    ax1_top.set_xticks(train_sizes)
    ax1_top.set_xticklabels([f"~{f:,}" for f in fleet_sizes], fontsize=8.5, color='#555555')
    ax1_top.set_xlabel('Equivalent Total Dataset Scale ($N_{\\mathrm{total}}$)', fontsize=9.5, color='#555555', labelpad=6)

    # Panel 2: Energy Targets MAE Convergence
    ax2 = axes[1]
    energy_targets = [
        ('pct_delta_cooling', 'Cooling Energy', '#2980B9', 'o'),
        ('pct_delta_heating', 'Heating Energy', '#C0392B', 's'),
        ('pct_delta_fan', 'Fan Energy', '#27AE60', '^')
    ]
    for target, label, color, marker in energy_targets:
        sub = df[df['Target_Metric'] == target].sort_values('Train_Samples')
        ax2.plot(
            sub['Train_Samples'], sub['MAE_%'],
            color=color, marker=marker, markersize=6.5, linewidth=2.0, alpha=0.92,
            label=f"{label} (Final: {sub['MAE_%'].iloc[-1]:.2f}%)"
        )
    ax2.set_title('(B) Energy Prediction Error (MAE [%])', fontsize=12, fontweight='bold', pad=8)
    ax2.set_xlabel('Proper Training Sample Size ($N_{\\mathrm{train}}$)', fontsize=10.5, fontweight='bold')
    ax2.set_ylabel('Holdout Test MAE [%]', fontsize=10.5, fontweight='bold')
    ax2.grid(True, linestyle=':', alpha=0.55)
    ax2.legend(loc='upper right', fontsize=9.5, framealpha=0.92)

    ax2_top = ax2.twiny()
    ax2_top.set_xlim(ax2.get_xlim())
    ax2_top.set_xticks(train_sizes)
    ax2_top.set_xticklabels([f"~{f:,}" for f in fleet_sizes], fontsize=8.5, color='#555555')
    ax2_top.set_xlabel('Equivalent Total Dataset Scale ($N_{\\mathrm{total}}$)', fontsize=9.5, color='#555555', labelpad=6)

    # Panel 3: Unmet Hours MAE Convergence
    ax3 = axes[2]
    sub_unmet = df[df['Target_Metric'] == 'pct_delta_unmet_hours'].sort_values('Train_Samples')
    ax3.plot(
        sub_unmet['Train_Samples'], sub_unmet['MAE_%'],
        color='#8E44AD', marker='D', markersize=6.5, linewidth=2.2, alpha=0.95,
        label=f"Unmet Occupied Hours (Final: {sub_unmet['MAE_%'].iloc[-1]:.1f}%)"
    )
    ax3.set_title('(C) Comfort Metric: Unmet Hours Error', fontsize=12, fontweight='bold', pad=8)
    ax3.set_xlabel('Proper Training Sample Size ($N_{\\mathrm{train}}$)', fontsize=10.5, fontweight='bold')
    ax3.set_ylabel('Holdout Test MAE [%]', fontsize=10.5, fontweight='bold')
    ax3.grid(True, linestyle=':', alpha=0.55)
    ax3.legend(loc='upper right', fontsize=9.5, framealpha=0.92)

    ax3_top = ax3.twiny()
    ax3_top.set_xlim(ax3.get_xlim())
    ax3_top.set_xticks(train_sizes)
    ax3_top.set_xticklabels([f"~{f:,}" for f in fleet_sizes], fontsize=8.5, color='#555555')
    ax3_top.set_xlabel('Equivalent Total Dataset Scale ($N_{\\mathrm{total}}$)', fontsize=9.5, color='#555555', labelpad=6)

    # Annotate plateau zone on Panel 2
    plateau_start = train_sizes[3]  # 75% point (~5,305 samples)
    for ax in [ax1, ax2, ax3]:
        ax.axvspan(plateau_start, train_sizes[-1], color='#F4F6F7', alpha=0.85, zorder=0)

    ax2.text(
        0.73, 0.45, "Asymptotic\nConvergence\nPlateau",
        transform=ax2.transAxes, fontsize=9.0, color='#5D6D7E', fontweight='bold',
        ha='center', va='center', bbox=dict(boxstyle='round,pad=0.4', facecolor='#EAECEE', alpha=0.9, edgecolor='none')
    )

    plt.suptitle('Empirical Sample Size Sensitivity & Convergence Analysis (XGBoost 36-Feature Combined Surrogates)',
                 fontsize=14, fontweight='bold', y=1.03)
    plt.tight_layout()

    out_png = os.path.join(plots_dir, 'sample_size_sensitivity_learning_curve.png')
    out_svg = os.path.join(plots_dir, 'sample_size_sensitivity_learning_curve.svg')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_svg, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[Plot] Learning curves saved -> {out_png}")


if __name__ == "__main__":
    run_sample_size_sensitivity()
