"""
generate_robust_heatmaps.py
Generates publication-quality City x Vintage Tier Heatmaps for:
  1. R2 Determination (climate_vintage_heatmap_r2_robust.png)
  2. MAE Error % (climate_vintage_heatmap_mae_robust.png)
Excludes the singular extreme glazing/uninsulated anomaly (test_arch_01) in Montreal
to properly visualize true surrogate transferability under code-compliant baseline conditions.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

DATA_PATH = os.path.join('data', 'transferability_test_outputs_15arch.csv')
MODELS_DIR = os.path.join('models', 'surrogate_adaptive_conformal')
PLOTS_DIR = os.path.join('visualizations', 'transferability_evaluation')
os.makedirs(PLOTS_DIR, exist_ok=True)

TARGET_COLS = [
    'pct_delta_cooling',
    'pct_delta_heating',
    'pct_delta_fan',
    'pct_delta_unmet_hours'
]

TARGET_LABELS = {
    'pct_delta_cooling': 'Cooling Energy Impact',
    'pct_delta_heating': 'Heating Energy Impact',
    'pct_delta_fan': 'Fan Electricity Impact',
    'pct_delta_unmet_hours': 'Unmet Occupied Hours Impact'
}

FEATURE_COLS = [
    'hdd18', 'cdd10', 'aspect_ratio', 'wwr', 'occ_hours', 'vintage_tier',
    'leaky_damper', 'stuck_damper', 'clg_valve_stuck_open', 'clg_valve_stuck_closed',
    'htg_valve_stuck_open', 'htg_valve_stuck_closed', 'no_eco_clg', 'high_htg_limit_tmp',
    'manual_sat_reset', 'fixed_sat', 'always_on', 'no_setup',
    'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high'
]

CITIES = ['Montreal (Robust)', 'Halifax', 'Saskatoon']
TIER_NAMES = ['Tier 1 (Legacy)', 'Tier 2 (Standard)', 'Tier 3 (High-Perf)']


def compute_matrices():
    df = pd.read_csv(DATA_PATH)
    # Exclude baseline runs and the extreme glazing anomaly test_arch_01 in Montreal
    faults = df[(df['scenario_type'] != 'baseline') & (df['archetype_id'] != 'test_arch_01')].copy()

    models = {t: joblib.load(os.path.join(MODELS_DIR, f'base_model_{t}.joblib')) for t in TARGET_COLS}
    for t in TARGET_COLS:
        faults[f'{t}_pred'] = models[t].predict(faults[FEATURE_COLS])
        faults[f'{t}_abs_err'] = np.abs(faults[t] - faults[f'{t}_pred'])

    r2_dict = {}
    mae_dict = {}

    for t in TARGET_COLS:
        r2_mat = np.zeros((3, 3))
        mae_mat = np.zeros((3, 3))

        for i, c in enumerate(['Montreal', 'Halifax', 'Saskatoon']):
            for j, tier in enumerate([1, 2, 3]):
                sub = faults[(faults['city'] == c) & (faults['vintage_tier'] == tier)]
                y_t = sub[t].values
                y_p = sub[f'{t}_pred'].values
                r2_val = r2_score(y_t, y_p)
                mae_val = mean_absolute_error(y_t, y_p)
                r2_mat[i, j] = r2_val
                mae_mat[i, j] = mae_val

        r2_dict[t] = pd.DataFrame(r2_mat, index=CITIES, columns=TIER_NAMES)
        mae_dict[t] = pd.DataFrame(mae_mat, index=CITIES, columns=TIER_NAMES)

    return r2_dict, mae_dict


def plot_r2_heatmap(r2_dict):
    plt.rcParams['font.sans-serif'] = 'Arial'
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=300)

    for ax, t in zip(axes.flat, TARGET_COLS):
        df_mat = r2_dict[t]

        # Use customized colormap centered around high determination
        # Clip display range between 0.4 and 1.0 for high visual contrast
        sns.heatmap(
            df_mat,
            annot=True,
            fmt=".3f",
            cmap="YlGnBu",
            vmin=0.50,
            vmax=1.00,
            cbar=True,
            ax=ax,
            linewidths=1.2,
            linecolor='#BDC3C7',
            cbar_kws={'label': 'Coefficient of Determination ($R^2$)'},
            annot_kws={"fontsize": 12, "fontweight": "bold"}
        )

        ax.set_title(f"{TARGET_LABELS[t]} ($R^2$)", fontsize=13, fontweight='bold', color='#1A5276', pad=10)
        ax.set_ylabel("Climatic Location", fontsize=11, fontweight='bold')
        ax.set_xlabel("Building Vintage Archetype", fontsize=11, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=10.5)

    plt.suptitle(
        "Out-of-Domain Transferability: Coefficient of Determination ($R^2$) Heatmap\n(Montreal test_arch_01 Anomaly Excluded)",
        fontsize=15,
        fontweight='bold',
        y=0.995
    )
    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, 'climate_vintage_heatmap_r2_robust.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[R2 Heatmap Saved] -> {out_path}")


def plot_mae_heatmap(mae_dict):
    plt.rcParams['font.sans-serif'] = 'Arial'
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=300)

    for ax, t in zip(axes.flat, TARGET_COLS):
        df_mat = mae_dict[t]

        # Colormap for MAE: YlOrRd (softer light colors for low error, deeper red for high error)
        sns.heatmap(
            df_mat,
            annot=True,
            fmt=".1f",
            cmap="YlOrRd",
            cbar=True,
            ax=ax,
            linewidths=1.2,
            linecolor='#BDC3C7',
            cbar_kws={'label': 'Mean Absolute Error (MAE) [%]'},
            annot_kws={"fontsize": 12, "fontweight": "bold"}
        )

        ax.set_title(f"{TARGET_LABELS[t]} (MAE [%])", fontsize=13, fontweight='bold', color='#1A5276', pad=10)
        ax.set_ylabel("Climatic Location", fontsize=11, fontweight='bold')
        ax.set_xlabel("Building Vintage Archetype", fontsize=11, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=10.5)

    plt.suptitle(
        "Out-of-Domain Transferability: Mean Absolute Error (MAE [%]) Heatmap\n(Montreal test_arch_01 Anomaly Excluded)",
        fontsize=15,
        fontweight='bold',
        y=0.995
    )
    plt.tight_layout()
    out_path = os.path.join(PLOTS_DIR, 'climate_vintage_heatmap_mae_robust.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[MAE Heatmap Saved] -> {out_path}")


if __name__ == '__main__':
    r2_dict, mae_dict = compute_matrices()
    plot_r2_heatmap(r2_dict)
    plot_mae_heatmap(mae_dict)
    print("Both robust climate-vintage heatmaps generated successfully.")
