"""
compare_surrogates.py
Comparative Analysis Engine for Deterministic vs. Probabilistic HVAC Fault Surrogate Models.

Evaluates both surrogate suites on the identical 20% holdout test partition from the 
3-tier vintage simulation dataset (multi_archetype_outputs_3tier.csv), comparing:
  1. Point-prediction accuracy (R2, MAE, RMSE, CV_RMSE, NMBE)
  2. Uncertainty calibration & coverage (PICP, MPIW, RMPIW, Coverage Deficit)
  3. Error-uncertainty alignment (Concordance between interval width and deterministic error)
  4. Fault-stratified performance across the 5 high-level fault categories
  5. Side-by-side publication-quality comparative parity plots and diagnostic visualizations.
"""

import os
import argparse
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import xgboost as xgb

from src.ml.surrogate_trainer_probabilistic import (
    load_and_partition_dataset,
    enforce_quantile_monotonicity,
    calculate_probabilistic_metrics,
    calculate_fault_stratified_picp,
    TARGET_COLS,
    TARGET_LABELS,
    FAULT_CATEGORY_MAP,
    DIAGNOSTIC_FAULT_CATEGORIES
)

TODAY_STR = datetime.now().strftime("%Y%m%d")
DEFAULT_DATA_PATH = os.path.join('data', 'multi_archetype_outputs_3tier.csv')
DEFAULT_DETR_DIR = os.path.join('models', f"{TODAY_STR}_detr_srgts")
DEFAULT_PROB_DIR = os.path.join('models', f"{TODAY_STR}_prob_srgts")
DEFAULT_COMPARE_PLOTS_DIR = os.path.join('visualizations', 'comparative_surrogate_analysis')


def run_comparative_analysis(
    data_path: str = DEFAULT_DATA_PATH,
    detr_dir: str = DEFAULT_DETR_DIR,
    prob_dir: str = DEFAULT_PROB_DIR,
    plots_dir: str = DEFAULT_COMPARE_PLOTS_DIR,
    test_size: float = 0.20,
    random_state: int = 42
):
    os.makedirs(plots_dir, exist_ok=True)

    print("=" * 85)
    print("COMPARATIVE EVALUATION: DETERMINISTIC VS. PROBABILISTIC SURROGATE MODELS")
    print(f"Dataset             : {data_path}")
    print(f"Deterministic Models: {detr_dir}")
    print(f"Probabilistic Models: {prob_dir}")
    print(f"Comparison Plots Dir: {plots_dir}")
    print("=" * 85)

    # 1. Load partitioned holdout test set identically
    (
        X_train, X_test, Y_train, Y_test,
        Z_train, Z_test, active_features,
        active_targets, Meta_test
    ) = load_and_partition_dataset(
        csv_path=data_path,
        test_size=test_size,
        random_state=random_state,
        return_metadata=True
    )

    print(f"Successfully loaded holdout test set ({len(X_test)} samples, {len(active_features)} features).")

    comparative_summary = []
    fault_breakdown_records = []
    all_target_data = {}

    for target in active_targets:
        label = TARGET_LABELS.get(target, target)
        y_true = Y_test[target].values

        # A. Load Deterministic Model
        detr_model_path = os.path.join(detr_dir, f"xgb_{target}.joblib")
        if not os.path.exists(detr_model_path):
            print(f"Deterministic model not found at {detr_model_path}, skipping target {target}.")
            continue
        detr_model = joblib.load(detr_model_path)
        if hasattr(detr_model, 'feature_names_in_'):
            X_test_detr = X_test[detr_model.feature_names_in_]
        elif hasattr(detr_model.get_booster(), 'feature_names') and detr_model.get_booster().feature_names:
            X_test_detr = X_test[detr_model.get_booster().feature_names]
        else:
            X_test_detr = X_test
        y_pred_detr = detr_model.predict(X_test_detr)

        # Deterministic point metrics
        detr_r2 = r2_score(y_true, y_pred_detr)
        detr_mae = mean_absolute_error(y_true, y_pred_detr)
        detr_rmse = np.sqrt(mean_squared_error(y_true, y_pred_detr))
        mean_val = np.mean(np.abs(y_true))
        detr_cvrmse = (detr_rmse / mean_val * 100.0) if mean_val != 0 else 0.0
        detr_nmbe = (np.sum(y_true - y_pred_detr) / (len(y_true) * mean_val) * 100.0) if mean_val != 0 else 0.0

        # B. Load Probabilistic Models (Quantiles: q05, q10, q50, q90, q95)
        prob_preds = {}
        for q in ['q05', 'q10', 'q50', 'q90', 'q95']:
            model_file = os.path.join(prob_dir, f"xgb_{target}_{q}.json")
            if not os.path.exists(model_file):
                raise FileNotFoundError(f"Probabilistic model file missing: {model_file}")
            q_model = xgb.XGBRegressor()
            q_model.load_model(model_file)
            if hasattr(q_model, 'feature_names_in_'):
                X_test_prob = X_test[q_model.feature_names_in_]
            elif hasattr(q_model.get_booster(), 'feature_names') and q_model.get_booster().feature_names:
                X_test_prob = X_test[q_model.get_booster().feature_names]
            else:
                X_test_prob = X_test
            prob_preds[q] = q_model.predict(X_test_prob)

        # Apply monotonic safeguards
        y_lower_80, y_median, y_upper_80 = enforce_quantile_monotonicity(
            prob_preds['q10'], prob_preds['q50'], prob_preds['q90']
        )
        y_lower_90, _, y_upper_90 = enforce_quantile_monotonicity(
            prob_preds['q05'], prob_preds['q50'], prob_preds['q95']
        )

        prob_metrics_80 = calculate_probabilistic_metrics(y_true, y_lower_80, y_median, y_upper_80, nominal_coverage=80.0)
        prob_metrics_90 = calculate_probabilistic_metrics(y_true, y_lower_90, y_median, y_upper_90, nominal_coverage=90.0)

        widths_80 = y_upper_80 - y_lower_80
        detr_errors = np.abs(y_true - y_pred_detr)
        prob_median_errors = np.abs(y_true - y_median)

        # Correlation between interval width and deterministic error (uncertainty-error alignment)
        alignment_rho, alignment_pval = spearmanr(widths_80, detr_errors)

        comparative_summary.append({
            'Target Metric': target,
            'Label': label,
            # Point Accuracy: Deterministic vs Probabilistic Median
            'Detr_R2': round(detr_r2, 4),
            'Prob_Median_R2': round(prob_metrics_80['R2'], 4),
            'Detr_MAE': round(detr_mae, 3),
            'Prob_Median_MAE': round(prob_metrics_80['MAE'], 3),
            'Detr_RMSE': round(detr_rmse, 3),
            'Prob_Median_RMSE': round(prob_metrics_80['RMSE'], 3),
            'Detr_CV_RMSE_%': round(detr_cvrmse, 2),
            'Prob_CV_RMSE_%': round(prob_metrics_80['CV_RMSE_%'], 2),
            'Detr_NMBE_%': round(detr_nmbe, 2),
            # Uncertainty Calibration Metrics
            'PICP_80%': round(prob_metrics_80['PICP_%'], 2),
            'Deficit_80%': round(prob_metrics_80['Coverage_Deficit_%'], 2),
            'MPIW_80': round(prob_metrics_80['MPIW'], 3),
            'RMPIW_80%': round(prob_metrics_80['RMPIW_%'], 2),
            'PICP_90%': round(prob_metrics_90['PICP_%'], 2),
            'MPIW_90': round(prob_metrics_90['MPIW'], 3),
            'Uncertainty_Error_Concordance_Rho': round(alignment_rho, 4)
        })

        all_target_data[target] = {
            'label': label,
            'y_true': y_true,
            'y_pred_detr': y_pred_detr,
            'y_lower_80': y_lower_80,
            'y_median': y_median,
            'y_upper_80': y_upper_80,
            'widths_80': widths_80,
            'detr_errors': detr_errors,
            'prob_median_errors': prob_median_errors,
            'detr_metrics': {
                'r2': detr_r2, 'rmse': detr_rmse, 'mae': detr_mae, 'cvrmse': detr_cvrmse
            },
            'prob_metrics': prob_metrics_80
        }

        # Fault Category Breakdown for this target
        scen_types = Meta_test['scenario_type'] if 'scenario_type' in Meta_test.columns else None
        strat_df = calculate_fault_stratified_picp(
            y_true=y_true,
            y_lower=y_lower_80,
            y_upper=y_upper_80,
            scenario_types=scen_types,
            x_test_df=X_test,
            target_name=target
        )
        # Add deterministic and probabilistic median MAE per category
        detr_cat_maes = []
        prob_cat_maes = []
        for _, row in strat_df.iterrows():
            cat = row['Fault_Category']
            if cat == 'Dual Interacting Faults':
                mask = scen_types.str.startswith('dual_') if scen_types is not None else np.zeros(len(y_true), dtype=bool)
            else:
                cat_faults = [f for f, c in FAULT_CATEGORY_MAP.items() if c == cat]
                mask = X_test[cat_faults].gt(0.0).any(axis=1) if set(cat_faults).issubset(X_test.columns) else np.zeros(len(y_true), dtype=bool)
                if scen_types is not None:
                    mask = mask & (~scen_types.str.startswith('dual_'))
            if mask.sum() > 0:
                cat_detr_mae = mean_absolute_error(y_true[mask], y_pred_detr[mask])
                cat_prob_mae = mean_absolute_error(y_true[mask], y_median[mask])
            else:
                cat_detr_mae = np.nan
                cat_prob_mae = np.nan
            detr_cat_maes.append(round(cat_detr_mae, 3) if not np.isnan(cat_detr_mae) else 0.0)
            prob_cat_maes.append(round(cat_prob_mae, 3) if not np.isnan(cat_prob_mae) else 0.0)
        strat_df['Detr_MAE'] = detr_cat_maes
        strat_df['Median_MAE'] = prob_cat_maes
        fault_breakdown_records.append(strat_df)

    summary_df = pd.DataFrame(comparative_summary)
    summary_path = os.path.join(plots_dir, "comparative_surrogate_metrics.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\n[SAVED] Comparative metrics summary to: {summary_path}")

    fault_breakdown_df = pd.concat(fault_breakdown_records, ignore_index=True) if fault_breakdown_records else pd.DataFrame()
    fault_summary_path = os.path.join(plots_dir, "comparative_fault_category_breakdown.csv")
    fault_breakdown_df.to_csv(fault_summary_path, index=False)
    print(f"[SAVED] Fault category comparative breakdown to: {fault_summary_path}")

    # Generate Visualizations
    generate_comparative_parity_grid(all_target_data, active_targets, plots_dir)
    generate_residual_uncertainty_comparison(all_target_data, active_targets, plots_dir)
    generate_fault_category_comparison_plots(fault_breakdown_df, active_targets, plots_dir)

    print("\n" + "=" * 95)
    print("COMPARATIVE SURROGATE ACCURACY & UNCERTAINTY SUMMARY")
    print("=" * 95)
    print(summary_df.to_string(index=False))

    return summary_df, fault_breakdown_df, all_target_data


def generate_comparative_parity_grid(all_target_data, active_targets, plots_dir):
    """
    Generates a 2x4 master comparative parity grid:
      Row 1: Deterministic Parity Plots (Actual vs Predicted with R2, RMSE, MAE)
      Row 2: Probabilistic Parity Plots (Actual vs Median q50 with 80% credibility bars, PICP, MPIW)
    """
    n_targets = len(active_targets)
    fig, axes = plt.subplots(2, n_targets, figsize=(5.5 * n_targets, 11), dpi=300)

    for i, target in enumerate(active_targets):
        data = all_target_data[target]
        label = data['label']
        y_true = data['y_true']
        y_pred_detr = data['y_pred_detr']
        y_lower_80 = data['y_lower_80']
        y_median = data['y_median']
        y_upper_80 = data['y_upper_80']
        d_m = data['detr_metrics']
        p_m = data['prob_metrics']

        # Determine global axis bounds
        all_vals = np.concatenate([y_true, y_pred_detr, y_lower_80, y_upper_80])
        val_min, val_max = np.percentile(all_vals, 0.5), np.percentile(all_vals, 99.5)
        pad = (val_max - val_min) * 0.08
        plot_min, plot_max = val_min - pad, val_max + pad

        # -------------------------------------------------------------
        # Row 1: Deterministic Parity Plot
        # -------------------------------------------------------------
        ax_top = axes[0, i] if n_targets > 1 else axes[0]
        ax_top.scatter(
            y_true, y_pred_detr,
            alpha=0.55, color='#1F77B4', edgecolors='k', linewidth=0.4, s=35,
            label='Deterministic Prediction'
        )
        ax_top.plot([plot_min, plot_max], [plot_min, plot_max], 'r--', linewidth=1.8, label='Ideal 1:1 Line')
        ax_top.set_xlim(plot_min, plot_max)
        ax_top.set_ylim(plot_min, plot_max)

        stats_top = (
            f"Deterministic XGBoost\n"
            f"$R^2 = {d_m['r2']:.4f}$\n"
            f"RMSE $= {d_m['rmse']:.2f}\\%$\n"
            f"MAE $= {d_m['mae']:.2f}\\%$\n"
            f"CV(RMSE) $= {d_m['cvrmse']:.1f}\\%$"
        )
        ax_top.text(
            0.05, 0.95, stats_top, transform=ax_top.transAxes,
            verticalalignment='top', fontsize=9.5,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#EBF5FB', alpha=0.92, edgecolor='#AED6F1')
        )
        ax_top.set_title(f"[Deterministic] {label}", fontsize=11, fontweight='bold', color='#1B4F72')
        ax_top.set_xlabel(f"Actual {label}", fontsize=10, fontweight='bold')
        ax_top.set_ylabel(f"Predicted {label}", fontsize=10, fontweight='bold')
        ax_top.grid(True, linestyle=':', alpha=0.55)
        ax_top.legend(loc='lower right', fontsize=8.5)

        # -------------------------------------------------------------
        # Row 2: Probabilistic Parity Plot with Credibility Bars
        # -------------------------------------------------------------
        ax_bot = axes[1, i] if n_targets > 1 else axes[1]
        in_interval = (y_true >= y_lower_80) & (y_true <= y_upper_80)

        # Subsample points for clean error bar rendering if dataset is large (> 400)
        n_pts = len(y_true)
        if n_pts > 400:
            step = n_pts // 350
            idx_sub = np.arange(0, n_pts, step)
        else:
            idx_sub = np.arange(n_pts)

        # Error bars for 80% interval
        yerr_lower = y_median[idx_sub] - y_lower_80[idx_sub]
        yerr_upper = y_upper_80[idx_sub] - y_median[idx_sub]
        ax_bot.errorbar(
            y_true[idx_sub], y_median[idx_sub],
            yerr=[yerr_lower, yerr_upper],
            fmt='none', ecolor='#AAB7B8', elinewidth=0.7, alpha=0.6, capsize=1.5, zorder=1
        )

        # In-interval scatter (teal) and out-of-interval scatter (amber/orange)
        ax_bot.scatter(
            y_true[in_interval], y_median[in_interval],
            alpha=0.6, color='#117A65', edgecolors='k', linewidth=0.4, s=32,
            label=f'In 80% Interval ({p_m["PICP_%"]:.1f}%)', zorder=2
        )
        ax_bot.scatter(
            y_true[~in_interval], y_median[~in_interval],
            alpha=0.85, color='#D35400', edgecolors='k', linewidth=0.5, s=38,
            label=f'Outside ({100-p_m["PICP_%"]:.1f}%)', zorder=3
        )

        ax_bot.plot([plot_min, plot_max], [plot_min, plot_max], 'r--', linewidth=1.8, label='Ideal 1:1 Line', zorder=4)
        ax_bot.set_xlim(plot_min, plot_max)
        ax_bot.set_ylim(plot_min, plot_max)

        stats_bot = (
            f"Probabilistic Quantile XGB\n"
            f"Median $R^2 = {p_m['R2']:.4f}$\n"
            f"PICP (80% target) $= {p_m['PICP_%']:.1f}\\%$\n"
            f"Mean Width (MPIW) $= {p_m['MPIW']:.2f}\\%$\n"
            f"Rel. Width (RMPIW) $= {p_m['RMPIW_%']:.1f}\\%$"
        )
        ax_bot.text(
            0.05, 0.95, stats_bot, transform=ax_bot.transAxes,
            verticalalignment='top', fontsize=9.5,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#E8F8F5', alpha=0.92, edgecolor='#A3E4D7')
        )
        ax_bot.set_title(f"[Probabilistic] {label}", fontsize=11, fontweight='bold', color='#0E6251')
        ax_bot.set_xlabel(f"Actual {label}", fontsize=10, fontweight='bold')
        ax_bot.set_ylabel(f"Predicted Median {label}", fontsize=10, fontweight='bold')
        ax_bot.grid(True, linestyle=':', alpha=0.55)
        ax_bot.legend(loc='lower right', fontsize=8.5)

    plt.suptitle(
        "Comparative Surrogate Performance: Deterministic (Mean Point) vs. Probabilistic (80% Credibility)",
        fontsize=14, fontweight='bold', y=0.995
    )
    plt.tight_layout()

    out_png = os.path.join(plots_dir, "comparative_parity_grid_2x4.png")
    out_svg = os.path.join(plots_dir, "comparative_parity_grid_2x4.svg")
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.savefig(out_svg, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] Master comparative parity grid to: {out_png}")


def generate_residual_uncertainty_comparison(all_target_data, active_targets, plots_dir):
    """
    Generates diagnostic plot comparing deterministic residuals vs probabilistic 80% credibility half-widths.
    Demonstrates that larger intervals reliably encompass larger potential model errors (uncertainty calibration).
    """
    n_targets = len(active_targets)
    fig, axes = plt.subplots(1, n_targets, figsize=(5.0 * n_targets, 4.8), dpi=300)

    for i, target in enumerate(active_targets):
        ax = axes[i] if n_targets > 1 else axes
        data = all_target_data[target]
        label = data['label']
        detr_err = data['detr_errors']
        half_width = data['widths_80'] / 2.0

        ax.scatter(half_width, detr_err, alpha=0.5, color='#4A235A', edgecolors='none', s=25)

        # Trend line
        m, b = np.polyfit(half_width, detr_err, 1)
        x_vals = np.linspace(half_width.min(), half_width.max(), 100)
        ax.plot(x_vals, m * x_vals + b, 'r-', linewidth=2.0, label=f'Trend (slope={m:.2f})')

        rho, pval = spearmanr(half_width, detr_err)
        ax.set_title(f"{label}\nSpearman $\\rho = {rho:.3f}$", fontsize=10.5, fontweight='bold')
        ax.set_xlabel("80% Credibility Interval Half-Width [%]", fontsize=9.5, fontweight='bold')
        ax.set_ylabel("Deterministic Absolute Error [%]", fontsize=9.5, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.legend(loc='upper left', fontsize=8.5)

    plt.suptitle(
        "Concordance: Deterministic Model Error vs. Probabilistic Interval Sharpness",
        fontsize=13, fontweight='bold', y=1.02
    )
    plt.tight_layout()

    out_png = os.path.join(plots_dir, "residual_vs_uncertainty_alignment.png")
    out_svg = os.path.join(plots_dir, "residual_vs_uncertainty_alignment.svg")
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.savefig(out_svg, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] Residual vs uncertainty concordance plot to: {out_png}")


def generate_fault_category_comparison_plots(fault_breakdown_df, active_targets, plots_dir):
    """
    Generates grouped bar chart comparing Deterministic MAE vs Probabilistic PICP across 5 fault categories.
    """
    if fault_breakdown_df.empty:
        return

    targets = [t for t in active_targets if t in fault_breakdown_df['Target_Metric'].unique()]
    fig, axes = plt.subplots(len(targets), 2, figsize=(14, 3.2 * len(targets)), dpi=300)

    for row_idx, target in enumerate(targets):
        sub = fault_breakdown_df[fault_breakdown_df['Target_Metric'] == target].copy()
        label = TARGET_LABELS.get(target, target)

        ax_mae = axes[row_idx, 0] if len(targets) > 1 else axes[0]
        ax_picp = axes[row_idx, 1] if len(targets) > 1 else axes[1]

        cats = sub['Fault_Category']
        x = np.arange(len(cats))
        width = 0.35

        # Plot 1: MAE comparison (Deterministic vs Probabilistic Median)
        ax_mae.bar(x - width/2, sub['Detr_MAE'], width, label='Deterministic MAE', color='#2E86C1')
        ax_mae.bar(x + width/2, sub['Median_MAE'], width, label='Probabilistic Median MAE', color='#28B463')
        ax_mae.set_title(f"{label}: Mean Absolute Error by Fault Category", fontsize=10, fontweight='bold')
        ax_mae.set_xticks(x)
        ax_mae.set_xticklabels(cats, rotation=20, ha='right', fontsize=8.5)
        ax_mae.set_ylabel("MAE [%]", fontsize=9, fontweight='bold')
        ax_mae.grid(True, linestyle=':', alpha=0.5, axis='y')
        ax_mae.legend(fontsize=8)

        # Plot 2: PICP Coverage across categories
        bars = ax_picp.bar(x, sub['PICP_%'], width=0.5, color='#17A589', alpha=0.85, edgecolor='k', linewidth=0.5)
        ax_picp.axhline(80.0, color='blue', linestyle='--', linewidth=1.5, label='Nominal 80%')
        ax_picp.axhline(72.0, color='red', linestyle=':', linewidth=1.5, label='Floor (72%)')
        ax_picp.set_title(f"{label}: 80% Interval Empirical Coverage (PICP)", fontsize=10, fontweight='bold')
        ax_picp.set_xticks(x)
        ax_picp.set_xticklabels(cats, rotation=20, ha='right', fontsize=8.5)
        ax_picp.set_ylabel("Coverage [%]", fontsize=9, fontweight='bold')
        ax_picp.set_ylim(40, 100)
        ax_picp.grid(True, linestyle=':', alpha=0.5, axis='y')
        ax_picp.legend(loc='lower left', fontsize=8)

        for bar in bars:
            h = bar.get_height()
            ax_picp.text(bar.get_x() + bar.get_width()/2., h + 1.0, f"{h:.1f}%", ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    out_png = os.path.join(plots_dir, "fault_category_comparative_breakdown.png")
    out_svg = os.path.join(plots_dir, "fault_category_comparative_breakdown.svg")
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.savefig(out_svg, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] Fault category breakdown plot to: {out_png}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Comparative Evaluation of Deterministic vs Probabilistic Surrogate Models")
    parser.add_argument('-d', '--data-path', type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument('--detr-dir', type=str, default=DEFAULT_DETR_DIR)
    parser.add_argument('--prob-dir', type=str, default=DEFAULT_PROB_DIR)
    parser.add_argument('-p', '--plots-dir', type=str, default=DEFAULT_COMPARE_PLOTS_DIR)
    parser.add_argument('-s', '--test-size', type=float, default=0.20)
    parser.add_argument('-r', '--random-state', type=int, default=42)

    args = parser.parse_args()
    run_comparative_analysis(
        data_path=args.data_path,
        detr_dir=args.detr_dir,
        prob_dir=args.prob_dir,
        plots_dir=args.plots_dir,
        test_size=args.test_size,
        random_state=args.random_state
    )
