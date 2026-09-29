"""
evaluate_transferability.py
Out-of-Domain Generalization & Conformal Coverage Evaluation Script for HVAC Fault Surrogate Models.

Evaluates:
  - 1,470 unseen fault simulation runs across 15 unseen building archetypes in 3 unseen climates
    (Montreal, Halifax, Saskatoon) from data/transferability_test_outputs_15arch.csv.
  - Compares against pre-trained deterministic and adaptive conformal models in models/surrogate_adaptive_conformal/.
  - Calculates Point Accuracy (R2, MAE, RMSE, CV-RMSE, NMBE).
  - Calculates Empirical Conformal Coverage (PICP_80, PICP_90, Deficit) and Sharpness (MPIW, RMPIW).
  - Generates City- and Vintage-stratified performance breakdowns.
  - Produces diagnostic parity plots and coverage bar charts in visualizations/transferability_evaluation/.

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

DEFAULT_DATA_PATH = os.path.join('data', 'transferability_test_outputs_15arch.csv')
MODELS_DIR = os.path.join('models', 'surrogate_adaptive_conformal')
PLOTS_DIR = os.path.join('visualizations', 'transferability_evaluation')

TRANSFERABLE_FEATURE_COLS = [
    'hdd18', 'cdd10', 'aspect_ratio', 'wwr', 'occ_hours', 'vintage_tier',
    'leaky_damper', 'stuck_damper', 'clg_valve_stuck_open', 'clg_valve_stuck_closed',
    'htg_valve_stuck_open', 'htg_valve_stuck_closed', 'no_eco_clg', 'high_htg_limit_tmp',
    'manual_sat_reset', 'fixed_sat', 'always_on', 'no_setup',
    'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high'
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
    """
    Computes point accuracy, empirical coverage (PICP), and interval width metrics.
    """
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
        'Nominal_Conf_%': round(nominal_pct, 1),
        'PICP_%': round(picp, 2),
        'Deficit_%': round(deficit, 2),
        'MPIW': round(mpiw, 3),
        'Median_Width': round(median_width, 3),
        'RMPIW_%': round(rmpiw, 2)
    }


def plot_out_of_domain_parity(
    evaluation_results: dict,
    output_dir: str = PLOTS_DIR
):
    """
    Generates a 2x2 publication-quality parity plot with conformal prediction bounds.
    """
    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=300)

    for ax, target in zip(axes.flat, TARGET_COLS):
        res = evaluation_results[target]
        y_true = res['y_true']
        y_pred = res['y_pred']
        y_l90 = res['y_lower_90']
        y_u90 = res['y_upper_90']
        metrics90 = res['metrics_90']
        label = TARGET_LABELS.get(target, target)

        in_interval = (y_true >= y_l90) & (y_true <= y_u90)
        val_min = min(y_true.min(), y_pred.min(), y_l90.min())
        val_max = max(y_true.max(), y_pred.max(), y_u90.max())
        pad = (val_max - val_min) * 0.05
        p_min, p_max = val_min - pad, val_max + pad

        # Subsample error bars for clarity
        n = len(y_true)
        sub_idx = np.arange(0, n, max(1, n // 200))

        ax.errorbar(
            y_true[sub_idx], y_pred[sub_idx],
            yerr=[y_pred[sub_idx] - y_l90[sub_idx], y_u90[sub_idx] - y_pred[sub_idx]],
            fmt='none', ecolor='#BDC3C7', elinewidth=0.8, alpha=0.7, capsize=2, zorder=1
        )

        ax.plot([p_min, p_max], [p_min, p_max], color='#2C3E50', linestyle='--', linewidth=1.2, label='Ideal 1:1', zorder=2)

        ax.scatter(
            y_true[in_interval], y_pred[in_interval],
            color='#27AE60', alpha=0.85, s=18, label=f'Covered 90% ({metrics90["PICP_%"]:.1f}%)', zorder=3
        )
        ax.scatter(
            y_true[~in_interval], y_pred[~in_interval],
            color='#E74C3C', marker='x', alpha=0.9, s=18, label='Uncovered', zorder=4
        )

        stat_box = (
            f"Out-of-Domain Test (N={n})\n"
            f"R² = {metrics90['R2']:.4f}\n"
            f"MAE = {metrics90['MAE']:.2f}%\n"
            f"RMSE = {metrics90['RMSE']:.2f}%\n"
            f"PICP (90% Nom.) = {metrics90['PICP_%']:.1f}%\n"
            f"MPIW = {metrics90['MPIW']:.2f}%"
        )
        ax.text(
            0.05, 0.95, stat_box, transform=ax.transAxes,
            verticalalignment='top', fontsize=9.5,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#F8F9F9', edgecolor='#BDC3C7', alpha=0.9)
        )

        ax.set_xlim(p_min, p_max)
        ax.set_ylim(p_min, p_max)
        ax.set_title(label, fontsize=12, fontweight='bold', color='#1A5276')
        ax.set_xlabel(f"Actual {label}", fontsize=10.5, fontweight='bold')
        ax.set_ylabel(f"Predicted {label}", fontsize=10.5, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.55)
        ax.legend(loc='lower right', fontsize=9)

    plt.suptitle("Out-of-Domain Transferability Evaluation: 1:1 Parity & Conformal Prediction Bounds", fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()

    out_path = os.path.join(output_dir, 'parity_conformal_out_of_domain.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[Plot] Parity plot saved -> {out_path}")


def plot_city_stratified_diagnostics(
    df_city_metrics: pd.DataFrame,
    output_dir: str = PLOTS_DIR
):
    """
    Generates comparative bar chart showing out-of-domain MAE and PICP across Montreal, Halifax, and Saskatoon.
    """
    os.makedirs(output_dir, exist_ok=True)
    all_cities = ['Montreal', 'Halifax', 'Saskatoon']
    available_cities = [c for c in all_cities if c in df_city_metrics['City'].values]
    if not available_cities:
        return

    targets = TARGET_COLS
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

    # 1. MAE Comparison by City
    ax_mae = axes[0]
    bar_width = 0.20
    x = np.arange(len(targets))

    for i, city in enumerate(available_cities):
        city_sub = df_city_metrics[df_city_metrics['City'] == city]
        mae_vals = []
        for t in targets:
            match = city_sub[city_sub['Target_Metric'] == t]['MAE']
            mae_vals.append(match.values[0] if len(match) > 0 else 0.0)
        offset = (i - len(available_cities) / 2.0 + 0.5) * bar_width
        ax_mae.bar(x + offset, mae_vals, width=bar_width, label=city, alpha=0.85)

    ax_mae.set_xticks(x)
    ax_mae.set_xticklabels([TARGET_LABELS[t].replace(' [%]', '') for t in targets], rotation=15, ha='right', fontsize=9.5)
    ax_mae.set_ylabel("Mean Absolute Error (MAE) [%]", fontsize=11, fontweight='bold')
    ax_mae.set_title("Out-of-Domain MAE Across Cities", fontsize=12, fontweight='bold', color='#1A5276')
    ax_mae.grid(True, linestyle=':', alpha=0.5)
    ax_mae.legend(fontsize=10)

    # 2. Empirical PICP (90% Nominal) Comparison by City
    ax_picp = axes[1]
    for i, city in enumerate(available_cities):
        city_sub = df_city_metrics[df_city_metrics['City'] == city]
        picp_vals = []
        for t in targets:
            match = city_sub[city_sub['Target_Metric'] == t]['PICP_90_%']
            picp_vals.append(match.values[0] if len(match) > 0 else 0.0)
        offset = (i - len(available_cities) / 2.0 + 0.5) * bar_width
        ax_picp.bar(x + offset, picp_vals, width=bar_width, label=city, alpha=0.85)

    ax_picp.axhline(90.0, color='#C0392B', linestyle='--', linewidth=1.5, label='90% Nominal Bound')
    ax_picp.set_xticks(x)
    ax_picp.set_xticklabels([TARGET_LABELS[t].replace(' [%]', '') for t in targets], rotation=15, ha='right', fontsize=9.5)
    ax_picp.set_ylabel("Empirical Coverage (PICP) [%]", fontsize=11, fontweight='bold')
    ax_picp.set_title("Empirical Conformal Coverage (90% Nominal) Across Cities", fontsize=12, fontweight='bold', color='#1A5276')
    ax_picp.set_ylim(60, 102)
    ax_picp.grid(True, linestyle=':', alpha=0.5)
    ax_picp.legend(loc='lower left', fontsize=10)

    plt.suptitle("Climate Generalization Diagnostics Across Unseen Climates", fontsize=14, fontweight='bold', y=0.99)
    plt.tight_layout()

    out_path = os.path.join(output_dir, 'city_stratified_coverage_mae.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[Plot] City diagnostic plot saved -> {out_path}")


def run_transferability_evaluation(
    data_path: str = DEFAULT_DATA_PATH,
    models_dir: str = MODELS_DIR,
    output_dir: str = PLOTS_DIR
):
    """
    Main evaluation pipeline.
    """
    print("=" * 80)
    print("OUT-OF-DOMAIN TRANSFERABILITY & CONFORMAL EVALUATION")
    print("=" * 80)
    print(f"Dataset Path : {data_path}")
    print(f"Models Dir   : {models_dir}")
    print(f"Outputs Dir  : {output_dir}\n")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Transferability dataset not found at: {data_path}")

    df = pd.read_csv(data_path)
    df.columns = [c.strip() for c in df.columns]

    # Filter out baseline runs; evaluate exclusively on unseen fault scenarios
    df_faults = df[df['scenario_type'] != 'baseline'].reset_index(drop=True)
    print(f"Total Simulation Records : {len(df)}")
    print(f"Baseline Reference Runs  : {len(df) - len(df_faults)}")
    print(f"Evaluated Fault Runs     : {len(df_faults)}\n")

    X_test = df_faults[TRANSFERABLE_FEATURE_COLS]
    summary_records = []
    city_records = []
    vintage_records = []
    eval_cache = {}

    for target in TARGET_COLS:
        label = TARGET_LABELS.get(target, target)
        print(f"--- Evaluating Target: {target} ({label}) ---")

        base_model_path = os.path.join(models_dir, f"base_model_{target}.joblib")
        disp_model_path = os.path.join(models_dir, f"dispersion_model_{target}.joblib")
        meta_path = os.path.join(models_dir, f"conformal_metadata_{target}.json")

        if not os.path.exists(base_model_path) or not os.path.exists(meta_path):
            print(f"  [WARNING] Model or metadata missing for {target} in {models_dir}. Skipping.")
            continue

        base_model = joblib.load(base_model_path)
        with open(meta_path, 'r') as f:
            meta = json.load(f)

        disp_model = joblib.load(disp_model_path) if os.path.exists(disp_model_path) else None

        y_true = df_faults[target].values.astype(float)
        y_pred = base_model.predict(X_test)

        # Quantiles from metadata
        q_mag_80 = float(meta.get('q_hat_magnitude_80', 0.5))
        q_mag_90 = float(meta.get('q_hat_magnitude_90', 0.8))
        q_disp_80 = float(meta.get('q_hat_dispersion_80', 2.0))
        q_disp_90 = float(meta.get('q_hat_dispersion_90', 3.0))

        # Magnitude Adaptive Bounds
        scale_mag = np.abs(y_pred) + 1.0
        y_l80_mag = y_pred - q_mag_80 * scale_mag
        y_u80_mag = y_pred + q_mag_80 * scale_mag
        y_l90_mag = y_pred - q_mag_90 * scale_mag
        y_u90_mag = y_pred + q_mag_90 * scale_mag

        # Dispersion Adaptive Bounds
        if disp_model is not None:
            sigma_hat = np.maximum(disp_model.predict(X_test), 1.0)
            y_l80_disp = y_pred - q_disp_80 * sigma_hat
            y_u80_disp = y_pred + q_disp_80 * sigma_hat
            y_l90_disp = y_pred - q_disp_90 * sigma_hat
            y_u90_disp = y_pred + q_disp_90 * sigma_hat
        else:
            y_l80_disp, y_u80_disp = y_l80_mag, y_u80_mag
            y_l90_disp, y_u90_disp = y_l90_mag, y_u90_mag

        # Metrics: Overall
        m_base = evaluate_point_and_conformal(y_true, y_pred, y_pred, y_pred, nominal_conf=0.90)
        m_disp_80 = evaluate_point_and_conformal(y_true, y_pred, y_l80_disp, y_u80_disp, nominal_conf=0.80)
        m_disp_90 = evaluate_point_and_conformal(y_true, y_pred, y_l90_disp, y_u90_disp, nominal_conf=0.90)
        m_mag_90 = evaluate_point_and_conformal(y_true, y_pred, y_l90_mag, y_u90_mag, nominal_conf=0.90)

        print(f"  • Base Point Accuracy   : R² = {m_base['R2']:.4f}, MAE = {m_base['MAE']:.3f}%, RMSE = {m_base['RMSE']:.3f}%")
        print(f"  • Dispersion ICP (80%)  : PICP = {m_disp_80['PICP_%']:.2f}% (Deficit: {m_disp_80['Deficit_%']:+.2f}%), MPIW = {m_disp_80['MPIW']:.2f}%")
        print(f"  • Dispersion ICP (90%)  : PICP = {m_disp_90['PICP_%']:.2f}% (Deficit: {m_disp_90['Deficit_%']:+.2f}%), MPIW = {m_disp_90['MPIW']:.2f}%\n")

        summary_records.append({
            'Target_Metric': target,
            'Label': label,
            'R2': m_base['R2'],
            'MAE': m_base['MAE'],
            'RMSE': m_base['RMSE'],
            'CV_RMSE_%': m_base['CV_RMSE_%'],
            'NMBE_%': m_base['NMBE_%'],
            'Dispersion_PICP_80_%': m_disp_80['PICP_%'],
            'Dispersion_Deficit_80_%': m_disp_80['Deficit_%'],
            'Dispersion_MPIW_80': m_disp_80['MPIW'],
            'Dispersion_PICP_90_%': m_disp_90['PICP_%'],
            'Dispersion_Deficit_90_%': m_disp_90['Deficit_%'],
            'Dispersion_MPIW_90': m_disp_90['MPIW'],
            'Magnitude_PICP_90_%': m_mag_90['PICP_%'],
            'Magnitude_MPIW_90': m_mag_90['MPIW']
        })

        eval_cache[target] = {
            'y_true': y_true,
            'y_pred': y_pred,
            'y_lower_80': y_l80_disp,
            'y_upper_80': y_u80_disp,
            'y_lower_90': y_l90_disp,
            'y_upper_90': y_u90_disp,
            'metrics_80': m_disp_80,
            'metrics_90': m_disp_90
        }

        # Sliced diagnostics: City
        for city in ['Montreal', 'Halifax', 'Saskatoon']:
            mask_city = (df_faults['city'] == city).values
            if np.sum(mask_city) > 0:
                mc_80 = evaluate_point_and_conformal(y_true[mask_city], y_pred[mask_city], y_l80_disp[mask_city], y_u80_disp[mask_city], 0.80)
                mc_90 = evaluate_point_and_conformal(y_true[mask_city], y_pred[mask_city], y_l90_disp[mask_city], y_u90_disp[mask_city], 0.90)
                city_records.append({
                    'City': city,
                    'Target_Metric': target,
                    'Sample_Count': int(np.sum(mask_city)),
                    'R2': mc_90['R2'],
                    'MAE': mc_90['MAE'],
                    'RMSE': mc_90['RMSE'],
                    'PICP_80_%': mc_80['PICP_%'],
                    'MPIW_80': mc_80['MPIW'],
                    'PICP_90_%': mc_90['PICP_%'],
                    'MPIW_90': mc_90['MPIW']
                })

        # Sliced diagnostics: Vintage Tier
        for tier in [1, 2, 3]:
            mask_tier = (df_faults['vintage_tier'] == tier).values
            if np.sum(mask_tier) > 0:
                mt_80 = evaluate_point_and_conformal(y_true[mask_tier], y_pred[mask_tier], y_l80_disp[mask_tier], y_u80_disp[mask_tier], 0.80)
                mt_90 = evaluate_point_and_conformal(y_true[mask_tier], y_pred[mask_tier], y_l90_disp[mask_tier], y_u90_disp[mask_tier], 0.90)
                vintage_records.append({
                    'Vintage_Tier': tier,
                    'Target_Metric': target,
                    'Sample_Count': int(np.sum(mask_tier)),
                    'R2': mt_90['R2'],
                    'MAE': mt_90['MAE'],
                    'RMSE': mt_90['RMSE'],
                    'PICP_80_%': mt_80['PICP_%'],
                    'MPIW_80': mt_80['MPIW'],
                    'PICP_90_%': mt_90['PICP_%'],
                    'MPIW_90': mt_90['MPIW']
                })

    # Save CSV reports
    os.makedirs(output_dir, exist_ok=True)
    df_summary = pd.DataFrame(summary_records)
    summary_path = os.path.join(output_dir, 'transferability_summary_report.csv')
    df_summary.to_csv(summary_path, index=False)

    df_city = pd.DataFrame(city_records)
    city_path = os.path.join(output_dir, 'transferability_city_report.csv')
    df_city.to_csv(city_path, index=False)

    df_vintage = pd.DataFrame(vintage_records)
    vintage_path = os.path.join(output_dir, 'transferability_vintage_report.csv')
    df_vintage.to_csv(vintage_path, index=False)

    print(f"\n[Reports] Saved performance summaries to:")
    print(f"  • {summary_path}")
    print(f"  • {city_path}")
    print(f"  • {vintage_path}")

    # Generate Visualizations
    if eval_cache:
        plot_out_of_domain_parity(eval_cache, output_dir=output_dir)
        plot_city_stratified_diagnostics(df_city, output_dir=output_dir)

    print("\n" + "=" * 80)
    print("TRANSFERABILITY EVALUATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate Surrogate Transferability")
    parser.add_argument('--data', type=str, default=DEFAULT_DATA_PATH, help="Path to transferability test results CSV")
    parser.add_argument('--models-dir', type=str, default=MODELS_DIR, help="Path to surrogate models directory")
    parser.add_argument('--output-dir', type=str, default=PLOTS_DIR, help="Directory to save diagnostic reports and plots")
    args = parser.parse_args()

    run_transferability_evaluation(
        data_path=args.data,
        models_dir=args.models_dir,
        output_dir=args.output_dir
    )
