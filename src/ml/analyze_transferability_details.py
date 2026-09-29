"""
analyze_transferability_details.py
Deep diagnostic analysis of out-of-domain transferability testing results.
Extracts:
  - Top 5 most and least accurate fault scenarios per target
  - Fault category-level accuracy and conformal coverage
  - City x Vintage interaction matrices
  - Heteroscedasticity and domain shift diagnostics
  - Generates publication-ready figures in visualizations/transferability_evaluation/
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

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
    'pct_delta_cooling': 'Cooling Energy [%]',
    'pct_delta_heating': 'Heating Energy [%]',
    'pct_delta_fan': 'Fan Energy [%]',
    'pct_delta_unmet_hours': 'Unmet Hours [%]'
}

FEATURE_COLS = [
    'hdd18', 'cdd10', 'aspect_ratio', 'wwr', 'occ_hours', 'vintage_tier',
    'leaky_damper', 'stuck_damper', 'clg_valve_stuck_open', 'clg_valve_stuck_closed',
    'htg_valve_stuck_open', 'htg_valve_stuck_closed', 'no_eco_clg', 'high_htg_limit_tmp',
    'manual_sat_reset', 'fixed_sat', 'always_on', 'no_setup',
    'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high'
]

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
    'unocc_clg_sp_too_high': 'Mode of Operation'
}


def categorize_scenario(desc: str) -> str:
    if desc == 'baseline':
        return 'Baseline'
    if desc.startswith('dual_'):
        parts = desc.replace('dual_', '').split('_')
        # match components
        cats = set()
        for f, cat in FAULT_CATEGORY_MAP.items():
            if f in desc:
                cats.add(cat)
        if len(cats) > 1:
            return 'Dual Interacting (' + ' + '.join(sorted(cats)) + ')'
        elif len(cats) == 1:
            return f'Dual Intra-Category ({list(cats)[0]})'
        return 'Dual Interacting Faults'
    elif desc.startswith('single_'):
        f_name = desc.replace('single_', '')
        return FAULT_CATEGORY_MAP.get(f_name, 'Other Single')
    return 'Other'


def run_comprehensive_analysis():
    df = pd.read_csv(DATA_PATH)
    df_faults = df[df['scenario_type'] != 'baseline'].copy().reset_index(drop=True)
    X = df_faults[FEATURE_COLS]

    # Load models
    models = {t: joblib.load(os.path.join(MODELS_DIR, f'base_model_{t}.joblib')) for t in TARGET_COLS}
    disp_models = {t: joblib.load(os.path.join(MODELS_DIR, f'dispersion_model_{t}.joblib')) for t in TARGET_COLS}
    metas = {t: json.load(open(os.path.join(MODELS_DIR, f'conformal_metadata_{t}.json'))) for t in TARGET_COLS}

    for t in TARGET_COLS:
        df_faults[f'{t}_pred'] = models[t].predict(X)
        df_faults[f'{t}_abs_err'] = np.abs(df_faults[t] - df_faults[f'{t}_pred'])
        df_faults[f'{t}_err'] = df_faults[f'{t}_pred'] - df_faults[t]

        # Conformal bounds
        q90 = metas[t]['q_hat_dispersion_90']
        sigma_hat = np.maximum(disp_models[t].predict(X), 1.0)
        df_faults[f'{t}_lower_90'] = df_faults[f'{t}_pred'] - q90 * sigma_hat
        df_faults[f'{t}_upper_90'] = df_faults[f'{t}_pred'] + q90 * sigma_hat
        df_faults[f'{t}_covered_90'] = (df_faults[t] >= df_faults[f'{t}_lower_90']) & (df_faults[t] <= df_faults[f'{t}_upper_90'])
        df_faults[f'{t}_width_90'] = df_faults[f'{t}_upper_90'] - df_faults[f'{t}_lower_90']

    df_faults['broad_category'] = df_faults['scenario_desc'].apply(
        lambda d: 'Dual Interacting Faults' if d.startswith('dual_')
        else FAULT_CATEGORY_MAP.get(d.replace('single_', ''), 'Other')
    )

    # 1. Scenario-Level Analysis
    scen_rows = []
    for desc, grp in df_faults.groupby('scenario_desc'):
        row = {
            'scenario_desc': desc,
            'scenario_type': grp['scenario_type'].iloc[0],
            'broad_category': grp['broad_category'].iloc[0],
            'sample_count': len(grp)
        }
        for t in TARGET_COLS:
            y_t = grp[t].values
            y_p = grp[f'{t}_pred'].values
            mae = mean_absolute_error(y_t, y_p)
            rmse = np.sqrt(mean_squared_error(y_t, y_p))
            cov = np.mean(grp[f'{t}_covered_90']) * 100.0
            row[f'{t}_mae'] = mae
            row[f'{t}_rmse'] = rmse
            row[f'{t}_picp90'] = cov
            row[f'{t}_actual_mean'] = np.mean(y_t)
            row[f'{t}_pred_mean'] = np.mean(y_p)
        scen_rows.append(row)

    df_scen = pd.DataFrame(scen_rows)
    df_scen.to_csv(os.path.join(PLOTS_DIR, 'detailed_scenario_performance.csv'), index=False)

    # 2. Category-Level Analysis
    cat_rows = []
    for cat, grp in df_faults.groupby('broad_category'):
        row = {'Category': cat, 'Sample_Count': len(grp)}
        for t in TARGET_COLS:
            y_t = grp[t].values
            y_p = grp[f'{t}_pred'].values
            row[f'{t}_R2'] = r2_score(y_t, y_p)
            row[f'{t}_MAE'] = mean_absolute_error(y_t, y_p)
            row[f'{t}_RMSE'] = np.sqrt(mean_squared_error(y_t, y_p))
            row[f'{t}_PICP90_%'] = np.mean(grp[f'{t}_covered_90']) * 100.0
            row[f'{t}_MPIW90'] = np.mean(grp[f'{t}_width_90'])
        cat_rows.append(row)

    df_cat = pd.DataFrame(cat_rows)
    df_cat.to_csv(os.path.join(PLOTS_DIR, 'detailed_category_performance.csv'), index=False)

    # 3. Print Top 5 Most and Least Accurate Scenarios
    print("=" * 80)
    print("SCENARIO-LEVEL TRANSFERABILITY RANKINGS")
    print("=" * 80)
    for t in TARGET_COLS:
        print(f"\n>>> Target: {t} ({TARGET_LABELS[t]})")
        sorted_scen = df_scen.sort_values(f'{t}_mae')
        print("  [TOP 5 MOST ACCURATE SCENARIOS (Lowest MAE)]")
        for idx, (_, r) in enumerate(sorted_scen.head(5).iterrows(), 1):
            print(f"    {idx}. {r['scenario_desc']} ({r['broad_category']}, N={r['sample_count']}): MAE = {r[f'{t}_mae']:.2f}%, PICP90 = {r[f'{t}_picp90']:.1f}%")

        print("  [TOP 5 LEAST ACCURATE SCENARIOS (Highest MAE)]")
        for idx, (_, r) in enumerate(sorted_scen.tail(5).iloc[::-1].iterrows(), 1):
            print(f"    {idx}. {r['scenario_desc']} ({r['broad_category']}, N={r['sample_count']}): MAE = {r[f'{t}_mae']:.2f}%, PICP90 = {r[f'{t}_picp90']:.1f}%")

    # 4. Generate Visualizations
    generate_figures(df_faults, df_scen, df_cat, metas)
    print("\n[Done] All detailed analysis reports and figures generated successfully.")


def generate_figures(df_faults: pd.DataFrame, df_scen: pd.DataFrame, df_cat: pd.DataFrame, metas: dict):
    plt.rcParams['font.sans-serif'] = 'Arial'
    plt.rcParams['font.family'] = 'sans-serif'

    # Figure 1: Horizontal Bar Chart of MAE by Fault Category across 4 Targets
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=300)
    cats = df_cat.sort_values('pct_delta_cooling_MAE')['Category'].values

    for ax, t in zip(axes.flat, TARGET_COLS):
        sorted_cat = df_cat.sort_values(f'{t}_MAE', ascending=True)
        colors = ['#27AE60' if m < df_cat[f'{t}_MAE'].median() else '#E67E22' if m < df_cat[f'{t}_MAE'].quantile(0.8) else '#C0392B' for m in sorted_cat[f'{t}_MAE']]
        bars = ax.barh(sorted_cat['Category'], sorted_cat[f'{t}_MAE'], color=colors, height=0.6, alpha=0.9)
        ax.set_xlabel(f"Mean Absolute Error (MAE) [%]", fontsize=11, fontweight='bold')
        ax.set_title(f"{TARGET_LABELS[t]} - Category Prediction Error", fontsize=12, fontweight='bold', color='#1A5276')
        ax.grid(True, linestyle=':', alpha=0.5, axis='x')

        # Annotate values
        for bar in bars:
            w = bar.get_width()
            ax.text(w + (max(sorted_cat[f'{t}_MAE']) * 0.015), bar.get_y() + bar.get_height()/2, f"{w:.1f}%", va='center', fontsize=9, fontweight='bold')

    plt.suptitle("Out-of-Domain Fault Impact Prediction Error Across High-Level Fault Categories", fontsize=15, fontweight='bold', y=0.995)
    plt.tight_layout()
    fig1_path = os.path.join(PLOTS_DIR, 'fault_category_accuracy_ranking.png')
    fig.savefig(fig1_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[Figure 1 Saved] -> {fig1_path}")

    # Figure 2: Heatmap Matrix of City x Vintage Tier Performance (R2 and MAE)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
    for ax, t in zip(axes.flat, TARGET_COLS):
        piv = df_faults.pivot_table(index='city', columns='vintage_tier', values=f'{t}_abs_err', aggfunc='mean')
        piv = piv.reindex(['Montreal', 'Halifax', 'Saskatoon'])
        piv.columns = ['Tier 1 (Legacy)', 'Tier 2 (Standard)', 'Tier 3 (High-Perf)']
        sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlOrRd", cbar=True, ax=ax, linewidths=1.0, annot_kws={"fontsize": 11, "fontweight": "bold"})
        ax.set_title(f"{TARGET_LABELS[t]} (Mean Absolute Error %)", fontsize=12, fontweight='bold', color='#1A5276')
        ax.set_ylabel("Climate Location", fontsize=11, fontweight='bold')
        ax.set_xlabel("Vintage Archetype", fontsize=11, fontweight='bold')

    plt.suptitle("Climate Zone x Vintage Archetype Transferability Error Heatmap", fontsize=15, fontweight='bold', y=0.995)
    plt.tight_layout()
    fig2_path = os.path.join(PLOTS_DIR, 'climate_vintage_heatmap.png')
    fig.savefig(fig2_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[Figure 2 Saved] -> {fig2_path}")

    # Figure 3: Conformal Coverage Deficit Comparison (Nominal vs Empirical by City)
    fig, axes = plt.subplots(1, 4, figsize=(18, 5.2), dpi=300)
    cities = ['Montreal', 'Halifax', 'Saskatoon']
    bar_w = 0.35

    for ax, t in zip(axes, TARGET_COLS):
        picp80_list = []
        picp90_list = []
        for city in cities:
            sub = df_faults[df_faults['city'] == city]
            p80 = np.mean((sub[t] >= sub[f'{t}_pred'] - metas[t]['q_hat_dispersion_80'] * np.maximum(sub[f'{t}_width_90']/ (2*metas[t]['q_hat_dispersion_90']), 1.0)) &
                          (sub[t] <= sub[f'{t}_pred'] + metas[t]['q_hat_dispersion_80'] * np.maximum(sub[f'{t}_width_90']/ (2*metas[t]['q_hat_dispersion_90']), 1.0))) * 100.0
            p90 = np.mean(sub[f'{t}_covered_90']) * 100.0
            picp80_list.append(p80)
            picp90_list.append(p90)

        x = np.arange(len(cities))
        ax.bar(x - bar_w/2, picp80_list, width=bar_w, label='Empirical 80% ICP', color='#3498DB', alpha=0.85)
        ax.bar(x + bar_w/2, picp90_list, width=bar_w, label='Empirical 90% ICP', color='#2ECC71', alpha=0.85)
        ax.axhline(80.0, color='#2980B9', linestyle=':', linewidth=1.5, label='80% Nominal Target')
        ax.axhline(90.0, color='#27AE60', linestyle='--', linewidth=1.5, label='90% Nominal Target')

        ax.set_xticks(x)
        ax.set_xticklabels(cities, fontsize=10.5, fontweight='bold')
        ax.set_ylim(0, 105)
        ax.set_ylabel("Empirical PICP [%]" if ax == axes[0] else "", fontsize=11, fontweight='bold')
        ax.set_title(TARGET_LABELS[t], fontsize=12, fontweight='bold', color='#1A5276')
        ax.grid(True, linestyle=':', alpha=0.5, axis='y')
        if ax == axes[0]:
            ax.legend(fontsize=8.5, loc='lower right')

    plt.suptitle("Out-of-Domain Empirical Coverage (PICP) Across Climate Zones", fontsize=15, fontweight='bold', y=0.995)
    plt.tight_layout()
    fig3_path = os.path.join(PLOTS_DIR, 'conformal_coverage_deficit_analysis.png')
    fig.savefig(fig3_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[Figure 3 Saved] -> {fig3_path}")

    # Figure 4: Top 5 Outliers / Extreme Impact Scenarios Parity Highlight
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=300)
    for ax, t in zip(axes.flat, TARGET_COLS):
        y_true = df_faults[t].values
        y_pred = df_faults[f'{t}_pred'].values
        val_min = min(y_true.min(), y_pred.min())
        val_max = max(y_true.max(), y_pred.max())
        pad = (val_max - val_min) * 0.05
        p_min, p_max = val_min - pad, val_max + pad

        ax.plot([p_min, p_max], [p_min, p_max], color='#2C3E50', linestyle='--', linewidth=1.2, label='Ideal 1:1')

        # Scatter normal scenarios
        mask_normal = ~df_faults['scenario_desc'].str.contains('clg_valve_stuck_open|high_htg_limit_tmp|always_on')
        ax.scatter(y_true[mask_normal], y_pred[mask_normal], color='#95A5A6', alpha=0.45, s=15, label='Other Fault Scenarios')

        # Highlight top 3 high-impact / divergent scenarios
        for scen_key, color, marker in [
            ('clg_valve_stuck_open', '#C0392B', 'x'),
            ('high_htg_limit_tmp', '#E67E22', '^'),
            ('always_on', '#8E44AD', 's')
        ]:
            mask_s = df_faults['scenario_desc'].str.contains(scen_key)
            if np.sum(mask_s) > 0:
                ax.scatter(y_true[mask_s], y_pred[mask_s], color=color, marker=marker, s=28, label=f"Contains {scen_key}", alpha=0.9)

        ax.set_xlim(p_min, p_max)
        ax.set_ylim(p_min, p_max)
        ax.set_title(TARGET_LABELS[t], fontsize=12, fontweight='bold', color='#1A5276')
        ax.set_xlabel(f"Actual {TARGET_LABELS[t]}", fontsize=10.5, fontweight='bold')
        ax.set_ylabel(f"Predicted {TARGET_LABELS[t]}", fontsize=10.5, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.legend(loc='lower right', fontsize=8.5)

    plt.suptitle("Surrogate Out-of-Domain Response: Divergence in Highly Interacting Fault Archetypes", fontsize=15, fontweight='bold', y=0.995)
    plt.tight_layout()
    fig4_path = os.path.join(PLOTS_DIR, 'outliers_extreme_impact_parity.png')
    fig.savefig(fig4_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[Figure 4 Saved] -> {fig4_path}")


if __name__ == '__main__':
    run_comprehensive_analysis()
