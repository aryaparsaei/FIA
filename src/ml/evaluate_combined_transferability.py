"""
evaluate_combined_transferability.py
Comprehensive Out-of-Domain Generalization & Conformal Coverage Evaluator for Combined System + Zone Surrogates.

Evaluates:
  - 1,200 simulation runs across 12 unseen building archetypes in 3 unseen Canadian climates
    (Montreal, Halifax, Saskatoon) from data/transferability_combined_test_outputs.csv.
  - Compares against 36-feature deterministic XGBoost + Inductive Conformal Prediction (ICP) models
    in models/20261013_combined_srgts/.
  - Calculates Point Accuracy (R2, MAE, RMSE, CV-RMSE, NMBE).
  - Calculates Conformal Coverage (PICP_80, PICP_90, Deficit) and Sharpness (MPIW, RMPIW).
  - Produces multi-dimensional stratifications (City, Vintage Tier, Fault Domain, Zone Orientation).
  - Saves high-resolution vector and raster visualizations to visualizations/20261019_transferability/.

Integrity Rule:
  Zero modifications to existing models, training scripts, or historical visualizations.
"""

import os
import sys
import json
import argparse
import joblib
import numpy as np
import pandas as pd
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.exceptions import UndefinedMetricWarning

warnings.filterwarnings('ignore', category=UndefinedMetricWarning)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

DEFAULT_DATA_PATH = os.path.join('output_sim_data', 'transferability_combined_test_outputs.csv')
MODELS_DIR = os.path.join('output_surrogates')
PLOTS_DIR = os.path.join('output', 'figures', 'transferability')
DATA_DIR = os.path.join('output_sim_data')

TARGET_COLS = [
    'pct_delta_cooling',
    'pct_delta_heating',
    'pct_delta_fan',
    'pct_delta_unmet_hours'
]

TARGET_LABELS = {
    'pct_delta_cooling': 'Cooling Energy Change [%]',
    'pct_delta_heating': 'Heating Energy Change [%]',
    'pct_delta_fan': 'Fan Energy Change [%]',
    'pct_delta_unmet_hours': 'Unmet Occupied Hours Change [%]'
}


def evaluate_point_and_conformal(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
    nominal_conf: float = 0.90,
    epsilon: float = 1.0
) -> dict:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    y_l = np.asarray(y_lower, dtype=float)
    y_u = np.asarray(y_upper, dtype=float)

    r2 = float(r2_score(y_t, y_p))
    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mean_abs = float(np.mean(np.abs(y_t)))
    cv_rmse = float((rmse / mean_abs * 100.0) if mean_abs > 0 else 0.0)
    nmbe = float((np.sum(y_t - y_p) / (len(y_t) * mean_abs) * 100.0) if mean_abs > 0 else 0.0)

    covered = (y_t >= y_l) & (y_t <= y_u)
    picp = float(np.mean(covered) * 100.0)
    nominal_pct = float(nominal_conf * 100.0)
    deficit = float(picp - nominal_pct)

    widths = y_u - y_l
    mpiw = float(np.mean(widths))
    median_width = float(np.median(widths))
    rmpiw = float(np.mean(widths / (np.abs(y_t) + epsilon)) * 100.0)

    return {
        'R2': round(r2, 4),
        'MAE': round(mae, 3),
        'RMSE': round(rmse, 3),
        'CV_RMSE_%': round(cv_rmse, 2),
        'NMBE_%': round(nmbe, 2),
        'PICP_%': round(picp, 2),
        'Nominal_Conf_%': round(nominal_pct, 1),
        'Deficit_%': round(deficit, 2),
        'MPIW': round(mpiw, 3),
        'Median_Width': round(median_width, 3),
        'RMPIW_%': round(rmpiw, 2)
    }


def plot_parity_conformal_4targets(eval_results: dict, plots_dir: str):
    """Generates a 2x2 grid of parity plots with 90% conformal prediction interval error bars."""
    os.makedirs(plots_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 13.5), dpi=300)
    axes = axes.flatten()

    for idx, target in enumerate(TARGET_COLS):
        ax = axes[idx]
        res = eval_results[target]
        y_true = res['y_true']
        y_pred = res['y_pred']
        y_lower = res['y_lower_90']
        y_upper = res['y_upper_90']
        m = res['metrics_disp_90']
        label = TARGET_LABELS[target]

        in_interval = (y_true >= y_lower) & (y_true <= y_upper)

        # Plot limits
        val_min = min(y_true.min(), y_lower.min(), y_pred.min())
        val_max = max(y_true.max(), y_upper.max(), y_pred.max())
        pad = (val_max - val_min) * 0.05
        p_min, p_max = val_min - pad, val_max + pad

        # Subsample for error bar clarity if large
        n_pts = len(y_true)
        step = max(1, n_pts // 250)
        idx_sub = np.arange(0, n_pts, step)

        yerr_l = y_pred[idx_sub] - y_lower[idx_sub]
        yerr_u = y_upper[idx_sub] - y_pred[idx_sub]

        ax.errorbar(
            y_true[idx_sub], y_pred[idx_sub],
            yerr=[yerr_l, yerr_u],
            fmt='none', ecolor='#95A5A6', elinewidth=0.8, alpha=0.75, capsize=1.8, zorder=1
        )

        # Covered points: green
        ax.scatter(
            y_true[in_interval], y_pred[in_interval],
            color='#27AE60', s=20.0, alpha=0.85, edgecolors='none',
            label=f"Covered ({m['PICP_%']:.1f}%)", zorder=2
        )

        # Uncovered points: red
        ax.scatter(
            y_true[~in_interval], y_pred[~in_interval],
            color='#E74C3C', marker='x', linewidths=1.0, s=18.0, alpha=0.90,
            label=f"Uncovered ({100-m['PICP_%']:.1f}%)", zorder=3
        )

        # 1:1 Line
        ax.plot([p_min, p_max], [p_min, p_max], color='#2C3E50', linestyle='--', linewidth=1.2, label='Ideal 1:1 Line', zorder=4)

        ax.set_xlim(p_min, p_max)
        ax.set_ylim(p_min, p_max)
        ax.set_title(f"{label}", fontsize=13, fontweight='bold', pad=8)
        ax.set_xlabel(f"Actual Value [{label.split('[')[-1]}", fontsize=11, fontweight='bold')
        ax.set_ylabel(f"Predicted Value [{label.split('[')[-1]}", fontsize=11, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.55)
        ax.legend(loc='lower right', fontsize=9.5, framealpha=0.92)

        stats_text = (
            f"$R^2$: {m['R2']:.4f}\n"
            f"MAE: {m['MAE']:.2f}%\n"
            f"RMSE: {m['RMSE']:.2f}%\n"
            f"Nominal: 90.0%\n"
            f"PICP: {m['PICP_%']:.1f}%\n"
            f"MPIW: {m['MPIW']:.2f}%"
        )
        ax.text(
            0.04, 0.96, stats_text, transform=ax.transAxes,
            verticalalignment='top', fontsize=9.5, linespacing=1.25,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#F8F9F9', alpha=0.92, edgecolor='#BDC3C7')
        )

    plt.suptitle("Out-of-Domain Transferability Evaluation: Parity & 90% Conformal Prediction Intervals\n(Unseen Climates: Montreal, Halifax, Saskatoon | N = 1,188 Test Scenarios)",
                 fontsize=15, fontweight='bold', y=0.995)
    plt.tight_layout()

    out_png = os.path.join(plots_dir, 'parity_conformal_transferability_4targets.png')
    out_svg = os.path.join(plots_dir, 'parity_conformal_transferability_4targets.svg')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_svg, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[Plot] Parity grid saved -> {out_png}")


def plot_city_performance_bars(city_df: pd.DataFrame, plots_dir: str):
    """Grouped bar chart comparing R2 and MAE across the three test cities."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)
    cities = ['Montreal', 'Halifax', 'Saskatoon']
    targets = TARGET_COLS

    x = np.arange(len(targets))
    width = 0.25

    colors = {'Montreal': '#2980B9', 'Halifax': '#27AE60', 'Saskatoon': '#E67E22'}

    for idx, city in enumerate(cities):
        sub = city_df[city_df['City'] == city]
        r2_vals = [sub[sub['Target'] == t]['R2'].values[0] for t in targets]
        mae_vals = [sub[sub['Target'] == t]['MAE'].values[0] for t in targets]

        ax1.bar(x + idx * width - width, r2_vals, width, label=city, color=colors[city], alpha=0.88, edgecolor='black', linewidth=0.5)
        ax2.bar(x + idx * width - width, mae_vals, width, label=city, color=colors[city], alpha=0.88, edgecolor='black', linewidth=0.5)

    short_labels = ['Cooling', 'Heating', 'Fan', 'Unmet Hours']
    ax1.set_title('Determination Coefficient ($R^2$) by City', fontsize=12.5, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=10.5, fontweight='bold')
    ax1.set_ylabel('$R^2$ Score', fontsize=11, fontweight='bold')
    ax1.set_ylim(-0.2, 1.05)
    ax1.axhline(0.0, color='gray', linestyle=':', linewidth=0.8)
    ax1.grid(True, linestyle=':', alpha=0.55, axis='y')
    ax1.legend(loc='lower left', fontsize=10)

    ax2.set_title('Mean Absolute Error (MAE [%]) by City', fontsize=12.5, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=10.5, fontweight='bold')
    ax2.set_ylabel('MAE [%]', fontsize=11, fontweight='bold')
    ax2.grid(True, linestyle=':', alpha=0.55, axis='y')
    ax2.legend(loc='upper right', fontsize=10)

    plt.suptitle('City-Stratified Generalization Comparison (Montreal vs. Halifax vs. Saskatoon)', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()

    out_png = os.path.join(plots_dir, 'city_stratified_performance_bars.png')
    out_svg = os.path.join(plots_dir, 'city_stratified_performance_bars.svg')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_svg, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[Plot] City performance bars saved -> {out_png}")


def plot_fault_domain_comparison(domain_df: pd.DataFrame, plots_dir: str):
    """Bar chart comparing MAE across System-Only, Zone-Only, and Combined faults."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)
    domains = ['system', 'zone', 'combined']
    domain_labels = {'system': 'System-Only (AHU)', 'zone': 'Zone-Only (Terminals)', 'combined': 'Combined System+Zone'}
    targets = TARGET_COLS

    x = np.arange(len(targets))
    width = 0.25
    colors = {'system': '#34495E', 'zone': '#16A085', 'combined': '#8E44AD'}

    for idx, d in enumerate(domains):
        sub = domain_df[domain_df['Domain'] == d]
        mae_vals = [sub[sub['Target'] == t]['MAE'].values[0] for t in targets]
        picp_vals = [sub[sub['Target'] == t]['PICP_%'].values[0] for t in targets]

        ax1.bar(x + idx * width - width, mae_vals, width, label=domain_labels[d], color=colors[d], alpha=0.88, edgecolor='black', linewidth=0.5)
        ax2.bar(x + idx * width - width, picp_vals, width, label=domain_labels[d], color=colors[d], alpha=0.88, edgecolor='black', linewidth=0.5)

    short_labels = ['Cooling', 'Heating', 'Fan', 'Unmet Hours']
    ax1.set_title('Mean Absolute Error (MAE [%]) by Fault Domain', fontsize=12.5, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=10.5, fontweight='bold')
    ax1.set_ylabel('MAE [%]', fontsize=11, fontweight='bold')
    ax1.grid(True, linestyle=':', alpha=0.55, axis='y')
    ax1.legend(loc='upper right', fontsize=9.5)

    ax2.set_title('Empirical Conformal Coverage (PICP [%] at 90% Nominal)', fontsize=12.5, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=10.5, fontweight='bold')
    ax2.set_ylabel('Empirical Coverage [%]', fontsize=11, fontweight='bold')
    ax2.axhline(90.0, color='#C0392B', linestyle='--', linewidth=1.2, label='Nominal 90% Floor')
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle=':', alpha=0.55, axis='y')
    ax2.legend(loc='lower left', fontsize=9.5)

    plt.suptitle('Domain Breakdown: Central AHU vs. Terminal Zones vs. Combined Interactions', fontsize=14, fontweight='bold', y=1.01)
    plt.tight_layout()

    out_png = os.path.join(plots_dir, 'fault_domain_transferability_radar.png')
    out_svg = os.path.join(plots_dir, 'fault_domain_transferability_radar.svg')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_svg, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[Plot] Fault domain comparison saved -> {out_png}")


def plot_conformal_coverage_heatmap(heat_df: pd.DataFrame, plots_dir: str):
    """Heatmap showing empirical PICP_90 across City x Vintage Tier."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), dpi=300)
    cities = ['Montreal', 'Halifax', 'Saskatoon']
    vintages = [1, 2, 3]
    vintage_names = ['Tier 1 (Pre-1980)', 'Tier 2 (1980-2004)', 'Tier 3 (Post-2004)']

    for idx, target in enumerate(TARGET_COLS):
        ax = axes[idx]
        matrix = np.zeros((len(cities), len(vintages)))

        for c_i, city in enumerate(cities):
            for v_i, v in enumerate(vintages):
                sub = heat_df[(heat_df['City'] == city) & (heat_df['Vintage_Tier'] == v) & (heat_df['Target'] == target)]
                val = sub['PICP_%'].values[0] if not sub.empty else 0.0
                matrix[c_i, v_i] = val

        im = ax.imshow(matrix, cmap='RdYlGn', vmin=40, vmax=100, aspect='auto')
        ax.set_title(f"{TARGET_LABELS[target].split('[')[0].strip()}", fontsize=11.5, fontweight='bold')
        ax.set_xticks(np.arange(len(vintages)))
        ax.set_xticklabels(['Tier 1', 'Tier 2', 'Tier 3'], fontsize=10)
        ax.set_yticks(np.arange(len(cities)))
        ax.set_yticklabels(cities if idx == 0 else [], fontsize=10)

        for i in range(len(cities)):
            for j in range(len(vintages)):
                val = matrix[i, j]
                color = 'black' if 60 <= val <= 90 else ('white' if val < 60 else 'black')
                ax.text(j, i, f"{val:.1f}%", ha='center', va='center', color=color, fontweight='bold', fontsize=10)

    fig.subplots_adjust(right=0.90)
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.70])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label('Empirical Conformal Coverage (PICP [%])', fontsize=10.5, fontweight='bold')

    plt.suptitle('Cross-Climatic × Building Vintage Conformal Coverage Matrix (Nominal 90% Target)', fontsize=13.5, fontweight='bold', y=1.03)
    out_png = os.path.join(plots_dir, 'conformal_coverage_stratified_matrix.png')
    out_svg = os.path.join(plots_dir, 'conformal_coverage_stratified_matrix.svg')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_svg, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[Plot] Coverage matrix saved -> {out_png}")


def plot_zone_orientation_breakdown(zone_df: pd.DataFrame, plots_dir: str):
    """Bar chart comparing prediction error and PICP across the four canonical zones."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.0), dpi=300)
    zones = ['CORE', 'SOUTH', 'NORTH', 'EAST']
    colors = ['#8E44AD', '#E67E22', '#2980B9', '#27AE60']

    x = np.arange(len(zones))
    width = 0.35

    # Aggregate MAE across targets for each zone
    mae_htg = [zone_df[(zone_df['Zone'] == z) & (zone_df['Target'] == 'pct_delta_heating')]['MAE'].values[0] for z in zones]
    mae_unmet = [zone_df[(zone_df['Zone'] == z) & (zone_df['Target'] == 'pct_delta_unmet_hours')]['MAE'].values[0] for z in zones]

    picp_htg = [zone_df[(zone_df['Zone'] == z) & (zone_df['Target'] == 'pct_delta_heating')]['PICP_%'].values[0] for z in zones]
    picp_unmet = [zone_df[(zone_df['Zone'] == z) & (zone_df['Target'] == 'pct_delta_unmet_hours')]['PICP_%'].values[0] for z in zones]

    ax1.bar(x - width/2, mae_htg, width, label='Heating MAE [%]', color='#E74C3C', alpha=0.88, edgecolor='black', linewidth=0.5)
    ax1.bar(x + width/2, mae_unmet, width, label='Unmet Hours MAE [%]', color='#34495E', alpha=0.88, edgecolor='black', linewidth=0.5)
    ax1.set_title('Thermal Sensitive Targets: MAE by Zone Orientation', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(zones, fontsize=11, fontweight='bold')
    ax1.set_ylabel('MAE [%]', fontsize=11, fontweight='bold')
    ax1.grid(True, linestyle=':', alpha=0.55, axis='y')
    ax1.legend(loc='upper right', fontsize=10)

    ax2.bar(x - width/2, picp_htg, width, label='Heating PICP [%]', color='#27AE60', alpha=0.88, edgecolor='black', linewidth=0.5)
    ax2.bar(x + width/2, picp_unmet, width, label='Unmet Hours PICP [%]', color='#2980B9', alpha=0.88, edgecolor='black', linewidth=0.5)
    ax2.axhline(90.0, color='#C0392B', linestyle='--', linewidth=1.2, label='Nominal 90% Floor')
    ax2.set_title('90% Conformal Coverage by Zone Orientation', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(zones, fontsize=11, fontweight='bold')
    ax2.set_ylabel('Coverage [%]', fontsize=11, fontweight='bold')
    ax2.set_ylim(0, 105)
    ax2.grid(True, linestyle=':', alpha=0.55, axis='y')
    ax2.legend(loc='lower left', fontsize=10)

    plt.suptitle('Canonical Zone Orientation Generalization (Core vs. South vs. North vs. East)', fontsize=13.5, fontweight='bold', y=1.02)
    plt.tight_layout()

    out_png = os.path.join(plots_dir, 'zone_orientation_error_breakdown.png')
    out_svg = os.path.join(plots_dir, 'zone_orientation_error_breakdown.svg')
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    fig.savefig(out_svg, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[Plot] Zone orientation breakdown saved -> {out_png}")


def run_evaluation(data_path: str = DEFAULT_DATA_PATH, models_dir: str = MODELS_DIR, plots_dir: str = PLOTS_DIR):
    os.makedirs(plots_dir, exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, 'manifests'), exist_ok=True)

    print("=" * 80)
    print("FIA COMBINED TRANSFERABILITY SURROGATE EVALUATOR")
    print(f"Data File:   {data_path}")
    print(f"Models Dir:  {models_dir}")
    print(f"Plots Dir:   {plots_dir}")
    print("=" * 80)

    df = pd.read_csv(data_path)
    print(f"[Evaluator] Loaded {len(df)} total records.")

    # Filter successful fault runs (exclude matched baselines for relative evaluation)
    fault_mask = (df['_status'] == 'SUCCESS') & (df['domain_type'] != 'baseline') & (~df['scenario_type'].str.contains('baseline'))
    df_fault = df[fault_mask].reset_index(drop=True)
    print(f"[Evaluator] Filtered {len(df_fault)} successful fault simulation runs across {df_fault['archetype_id'].nunique()} archetypes.")

    # Load 36 feature names from one of the metadata files
    sample_meta_path = os.path.join(models_dir, 'conformal_metadata_pct_delta_cooling.json')
    with open(sample_meta_path, 'r') as f:
        meta_dict = json.load(f)
    feature_cols = meta_dict['feature_names']
    print(f"[Evaluator] Feature vector dimension: {len(feature_cols)} features.")

    X_test = df_fault[feature_cols].copy()

    eval_results = {}
    summary_records = []

    # 1. Evaluate Overall Metrics per Target
    for target in TARGET_COLS:
        label = TARGET_LABELS[target]
        print(f"\n--- Evaluating Target: {target} ({label}) ---")

        base_model_path = os.path.join(models_dir, f"base_model_{target}.joblib")
        disp_model_path = os.path.join(models_dir, f"dispersion_model_{target}.joblib")
        meta_path = os.path.join(models_dir, f"conformal_metadata_{target}.json")

        base_model = joblib.load(base_model_path)
        disp_model = joblib.load(disp_model_path)
        with open(meta_path, 'r') as f:
            tgt_meta = json.load(f)

        q_disp_80 = tgt_meta['q_hat_dispersion_80']
        q_disp_90 = tgt_meta['q_hat_dispersion_90']
        q_mag_80 = tgt_meta['q_hat_magnitude_80']
        q_mag_90 = tgt_meta['q_hat_magnitude_90']
        epsilon = tgt_meta.get('epsilon', 1.0)

        y_true = df_fault[target].values
        y_pred = base_model.predict(X_test)

        # Dispersion model inference: sigma_hat = max(disp_model.predict(X), epsilon)
        sigma_hat = np.maximum(disp_model.predict(X_test), epsilon)

        # 90% dispersion intervals
        y_lower_disp_90 = y_pred - q_disp_90 * sigma_hat
        y_upper_disp_90 = y_pred + q_disp_90 * sigma_hat

        # 80% dispersion intervals
        y_lower_disp_80 = y_pred - q_disp_80 * sigma_hat
        y_upper_disp_80 = y_pred + q_disp_80 * sigma_hat

        # 90% magnitude intervals
        scale_mag = np.abs(y_pred) + epsilon
        y_lower_mag_90 = y_pred - q_mag_90 * scale_mag
        y_upper_mag_90 = y_pred + q_mag_90 * scale_mag

        metrics_disp_90 = evaluate_point_and_conformal(y_true, y_pred, y_lower_disp_90, y_upper_disp_90, nominal_conf=0.90, epsilon=epsilon)
        metrics_disp_80 = evaluate_point_and_conformal(y_true, y_pred, y_lower_disp_80, y_upper_disp_80, nominal_conf=0.80, epsilon=epsilon)
        metrics_mag_90 = evaluate_point_and_conformal(y_true, y_pred, y_lower_mag_90, y_upper_mag_90, nominal_conf=0.90, epsilon=epsilon)

        print(f"  • Point: R2 = {metrics_disp_90['R2']:.4f} | MAE = {metrics_disp_90['MAE']:.2f}% | RMSE = {metrics_disp_90['RMSE']:.2f}%")
        print(f"  • Dispersion ICP (90%): PICP = {metrics_disp_90['PICP_%']:.1f}% (Deficit: {metrics_disp_90['Deficit_%']:+.1f}%) | MPIW = {metrics_disp_90['MPIW']:.2f}%")
        print(f"  • Magnitude ICP (90%):  PICP = {metrics_mag_90['PICP_%']:.1f}% (Deficit: {metrics_mag_90['Deficit_%']:+.1f}%) | MPIW = {metrics_mag_90['MPIW']:.2f}%")

        summary_records.append({
            'Target': target,
            'Label': label,
            'Method': 'Dispersion_Adaptive_90',
            **metrics_disp_90
        })
        summary_records.append({
            'Target': target,
            'Label': label,
            'Method': 'Magnitude_Adaptive_90',
            **metrics_mag_90
        })

        eval_results[target] = {
            'y_true': y_true,
            'y_pred': y_pred,
            'y_lower_90': y_lower_disp_90,
            'y_upper_90': y_upper_disp_90,
            'metrics_disp_90': metrics_disp_90,
            'base_model': base_model,
            'disp_model': disp_model,
            'q_disp_90': q_disp_90,
            'epsilon': epsilon
        }

    summary_df = pd.DataFrame(summary_records)
    summary_csv = os.path.join(DATA_DIR, 'manifests', 'transferability_combined_evaluation_summary.csv')
    summary_df.to_csv(summary_csv, index=False)

    # 2. City-Stratified Evaluation
    city_records = []
    cities = ['Montreal', 'Halifax', 'Saskatoon']
    for city in cities:
        mask_city = (df_fault['city'] == city)
        sub_df = df_fault[mask_city]
        X_sub = sub_df[feature_cols]

        for target in TARGET_COLS:
            res = eval_results[target]
            y_t = sub_df[target].values
            y_p = res['base_model'].predict(X_sub)
            s_hat = np.maximum(res['disp_model'].predict(X_sub), res['epsilon'])
            y_l = y_p - res['q_disp_90'] * s_hat
            y_u = y_p + res['q_disp_90'] * s_hat
            m = evaluate_point_and_conformal(y_t, y_p, y_l, y_u, nominal_conf=0.90, epsilon=res['epsilon'])
            city_records.append({'City': city, 'Target': target, **m})

    city_df = pd.DataFrame(city_records)
    city_df.to_csv(os.path.join(DATA_DIR, 'manifests', 'transferability_combined_city_stratified.csv'), index=False)

    # 3. Fault Domain-Stratified Evaluation (System vs. Zone vs. Combined)
    domain_records = []
    domains = ['system', 'zone', 'combined']
    for dom in domains:
        mask_dom = (df_fault['domain_type'] == dom)
        sub_df = df_fault[mask_dom]
        X_sub = sub_df[feature_cols]

        for target in TARGET_COLS:
            res = eval_results[target]
            y_t = sub_df[target].values
            y_p = res['base_model'].predict(X_sub)
            s_hat = np.maximum(res['disp_model'].predict(X_sub), res['epsilon'])
            y_l = y_p - res['q_disp_90'] * s_hat
            y_u = y_p + res['q_disp_90'] * s_hat
            m = evaluate_point_and_conformal(y_t, y_p, y_l, y_u, nominal_conf=0.90, epsilon=res['epsilon'])
            domain_records.append({'Domain': dom, 'Target': target, **m})

    domain_df = pd.DataFrame(domain_records)
    domain_df.to_csv(os.path.join(DATA_DIR, 'manifests', 'transferability_combined_domain_stratified.csv'), index=False)

    # 4. City x Vintage Tier Matrix Evaluation
    heat_records = []
    for city in cities:
        for v in [1, 2, 3]:
            mask_heat = (df_fault['city'] == city) & (df_fault['vintage_tier'] == v)
            sub_df = df_fault[mask_heat]
            if sub_df.empty:
                continue
            X_sub = sub_df[feature_cols]

            for target in TARGET_COLS:
                res = eval_results[target]
                y_t = sub_df[target].values
                y_p = res['base_model'].predict(X_sub)
                s_hat = np.maximum(res['disp_model'].predict(X_sub), res['epsilon'])
                y_l = y_p - res['q_disp_90'] * s_hat
                y_u = y_p + res['q_disp_90'] * s_hat
                m = evaluate_point_and_conformal(y_t, y_p, y_l, y_u, nominal_conf=0.90, epsilon=res['epsilon'])
                heat_records.append({'City': city, 'Vintage_Tier': v, 'Target': target, **m})

    heat_df = pd.DataFrame(heat_records)

    # 5. Zone Orientation Breakdown (for Zone Faults)
    zone_records = []
    for z in ['CORE', 'SOUTH', 'NORTH', 'EAST']:
        # Filter runs where this zone has an active fault
        z_cols = [c for c in feature_cols if f"_{z.lower()}" in c]
        mask_z = (df_fault[z_cols] > 0).any(axis=1)
        sub_df = df_fault[mask_z]
        if sub_df.empty:
            continue
        X_sub = sub_df[feature_cols]

        for target in TARGET_COLS:
            res = eval_results[target]
            y_t = sub_df[target].values
            y_p = res['base_model'].predict(X_sub)
            s_hat = np.maximum(res['disp_model'].predict(X_sub), res['epsilon'])
            y_l = y_p - res['q_disp_90'] * s_hat
            y_u = y_p + res['q_disp_90'] * s_hat
            m = evaluate_point_and_conformal(y_t, y_p, y_l, y_u, nominal_conf=0.90, epsilon=res['epsilon'])
            zone_records.append({'Zone': z, 'Target': target, **m})

    zone_df = pd.DataFrame(zone_records)

    # 6. Render and Save Visualizations
    print("\n[Visualizations] Generating high-resolution vector and raster plots...")
    plot_parity_conformal_4targets(eval_results, plots_dir)
    plot_city_performance_bars(city_df, plots_dir)
    plot_fault_domain_comparison(domain_df, plots_dir)
    plot_conformal_coverage_heatmap(heat_df, plots_dir)
    plot_zone_orientation_breakdown(zone_df, plots_dir)

    print("\n[Complete] All evaluation metrics and plots compiled successfully!")
    return summary_df, city_df, domain_df, heat_df, zone_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Combined Out-of-Domain Transferability")
    parser.add_argument("-d", "--data", type=str, default=DEFAULT_DATA_PATH)
    parser.add_argument("-m", "--models", type=str, default=MODELS_DIR)
    parser.add_argument("-p", "--plots", type=str, default=PLOTS_DIR)
    args = parser.parse_args()

    run_evaluation(data_path=args.data, models_dir=args.models, plots_dir=args.plots)
