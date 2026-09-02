"""
compounding_analysis.py
Dual-fault compounding interaction analysis for multi-archetype HVAC simulations.

Quantifies non-linear synergies/antagonisms when multiple faults co-occur:
Compounding Residual = Y_dual - (Y_single1 + Y_single2)
where Y_single is linearly interpolated at the exact operating severity.

Generates 14x14 interaction heatmaps for:
1. Cooling Energy Change [%] (pct_delta_cooling)
2. Heating Energy Change [%] (pct_delta_heating)
3. Fan Energy Use Change [%] (pct_delta_fan)
4. Comfort Discomfort Change [%] (pct_delta_unmet_hours)
"""

import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.interpolate import interp1d

# -----------------------------------------------------------------------------
# Configuration & Constants
# -----------------------------------------------------------------------------
DEFAULT_DATA_PATH = os.path.join('data', 'multi_archetype_outputs.csv')
DEFAULT_SAVE_DIR = os.path.join('visualizations', 'multi_archetype', 'compounding_interactions')

FAULT_COLS = [
    'leaky_damper', 'stuck_damper', 'clg_valve_stuck_open', 'clg_valve_stuck_closed',
    'htg_valve_stuck_open', 'htg_valve_stuck_closed', 'no_eco_clg', 'high_htg_limit_tmp',
    'manual_sat_reset', 'fixed_sat', 'always_on', 'no_setup',
    'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high'
]

SHORT_LABELS = [
    'Leaky Dmp', 'Stuck Dmp', 'Clg Vlv Open', 'Clg Vlv Clsd',
    'Htg Vlv Open', 'Htg Vlv Clsd', 'No Eco Clg', 'High Htg Lmt',
    'Man SAT Rst', 'Fixed SAT', 'Always On', 'No Setup',
    'Unocc Low SP', 'Unocc High SP'
]

LABEL_MAP = dict(zip(FAULT_COLS, SHORT_LABELS))

METRICS = ['pct_delta_cooling', 'pct_delta_heating', 'pct_delta_fan', 'pct_delta_unmet_hours']

METRIC_TITLES = {
    'pct_delta_cooling': 'Cooling Energy Compounding [%]',
    'pct_delta_heating': 'Heating Energy Compounding [%]',
    'pct_delta_fan': 'Fan Energy Compounding [%]',
    'pct_delta_unmet_hours': 'Unmet Hours Compounding [%]'
}


# -----------------------------------------------------------------------------
# Data Loading & Preprocessing
# -----------------------------------------------------------------------------
def load_compounding_dataset(csv_path=DEFAULT_DATA_PATH):
    """Loads simulation dataset and computes relative unmet hour percentage."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Cannot find dataset at: {csv_path}")
    
    print(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    
    # Calculate pct_delta_unmet_hours relative to baseline for each archetype
    baseline_df = df[df['scenario_type'] == 'baseline'].set_index('archetype_id')['unmet_occupied_hours']
    df['baseline_unmet_hours'] = df['archetype_id'].map(baseline_df)
    
    # Avoid zero-division if baseline unmet hours is 0
    safe_baseline = df['baseline_unmet_hours'].replace(0, np.nan)
    df['pct_delta_unmet_hours'] = (df['delta_unmet_hours'] / safe_baseline) * 100.0
    df['pct_delta_unmet_hours'] = df['pct_delta_unmet_hours'].fillna(0.0)
    
    return df


def build_single_fault_interpolators(df):
    """Builds linear interpolators for single fault impacts per archetype and metric."""
    interpolators = {}
    archetypes = df['archetype_id'].unique()

    for arch in archetypes:
        arch_df = df[df['archetype_id'] == arch]
        singles = arch_df[arch_df['scenario_type'].str.startswith('single_')]
        for f in FAULT_COLS:
            sub = singles[singles[f] > 0]
            if len(sub) == 0:
                continue
            x = np.array([0.0] + sub[f].tolist())
            sort_idx = np.argsort(x)
            x = x[sort_idx]
            for m in METRICS:
                y = np.array([0.0] + sub[m].tolist())[sort_idx]
                interpolators[(arch, f, m)] = interp1d(x, y, kind='linear', fill_value='extrapolate')
                
    return interpolators


def calculate_compounding_residuals(df, interpolators):
    """
    Computes compounding residual for each dual fault scenario:
    Residual = Actual_dual - (Single_f1(sev1) + Single_f2(sev2))
    """
    duals = df[df['scenario_type'].str.startswith('dual_')].copy()
    records = []

    for idx, row in duals.iterrows():
        arch = row['archetype_id']
        active = [(c, row[c]) for c in FAULT_COLS if row[c] > 0]
        if len(active) != 2:
            continue
            
        f1, s1 = active[0]
        f2, s2 = active[1]
        
        rec = {
            'run_id': row.get('run_id', f'run_{idx}'),
            'archetype_id': arch,
            'fault_1': f1,
            'sev_1': s1,
            'fault_2': f2,
            'sev_2': s2
        }
        
        for m in METRICS:
            actual = row[m]
            exp1 = interpolators.get((arch, f1, m), lambda x: 0.0)(s1)
            exp2 = interpolators.get((arch, f2, m), lambda x: 0.0)(s2)
            linear_expected = exp1 + exp2
            residual = actual - linear_expected
            rec[f'actual_{m}'] = actual
            rec[f'expected_{m}'] = linear_expected
            rec[f'residual_{m}'] = residual
            
        records.append(rec)
        
    return pd.DataFrame(records)


def create_interaction_matrix(compounding_df, metric):
    """Builds a symmetric 14x14 mean compounding interaction matrix."""
    matrix = pd.DataFrame(0.0, index=FAULT_COLS, columns=FAULT_COLS)
    counts = pd.DataFrame(0, index=FAULT_COLS, columns=FAULT_COLS)
    
    col_name = f'residual_{metric}'
    
    for _, row in compounding_df.iterrows():
        f1 = row['fault_1']
        f2 = row['fault_2']
        res = row[col_name]
        
        matrix.loc[f1, f2] += res
        matrix.loc[f2, f1] += res
        counts.loc[f1, f2] += 1
        counts.loc[f2, f1] += 1
        
    # Average across scenarios
    with np.errstate(divide='ignore', invalid='ignore'):
        avg_matrix = np.where(counts > 0, matrix / counts, 0.0)
        
    return pd.DataFrame(avg_matrix, index=FAULT_COLS, columns=FAULT_COLS)


# -----------------------------------------------------------------------------
# Visualization Functions
# -----------------------------------------------------------------------------
def plot_single_heatmap(matrix, metric, save_dir):
    """Plots and saves an individual 14x14 interaction heatmap."""
    labels = [LABEL_MAP[c] for c in FAULT_COLS]
    fig, ax = plt.subplots(figsize=(11, 9), dpi=300)
    
    vmax = np.nanmax(np.abs(matrix.values))
    if vmax == 0:
        vmax = 1.0
        
    sns.heatmap(
        matrix,
        xticklabels=labels,
        yticklabels=labels,
        cmap='coolwarm',
        center=0,
        vmin=-vmax,
        vmax=vmax,
        annot=True,
        fmt=".1f",
        annot_kws={"size": 7},
        cbar_kws={'label': f'{METRIC_TITLES[metric]}'},
        ax=ax
    )
    ax.set_title(f"Compounding Interaction: {METRIC_TITLES[metric]}", fontsize=14, fontweight='bold', pad=15)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    
    out_path = os.path.join(save_dir, f"compounding_heatmap_{metric}.png")
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_compounding_grids(matrices, save_dir):
    """Plots 1x4 and 2x2 multi-panel publication figures."""
    labels = [LABEL_MAP[c] for c in FAULT_COLS]
    
    # 1. 1x4 Horizontal Grid
    fig, axes = plt.subplots(1, 4, figsize=(36, 8.5), dpi=300)
    for idx, (ax, m) in enumerate(zip(axes, METRICS)):
        mat = matrices[m]
        vmax = np.nanmax(np.abs(mat.values)) or 1.0
        sns.heatmap(
            mat,
            xticklabels=labels,
            yticklabels=labels if idx == 0 else False,
            cmap='coolwarm',
            center=0,
            vmin=-vmax,
            vmax=vmax,
            annot=True,
            fmt=".1f",
            annot_kws={"size": 6},
            cbar_kws={'label': '% Compounding', 'shrink': 0.8},
            ax=ax
        )
        ax.set_title(METRIC_TITLES[m], fontsize=12, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, "compounding_heatmap_1x4_grid.png"), bbox_inches='tight')
    fig.savefig(os.path.join(save_dir, "compounding_heatmap_1x4_grid.svg"), bbox_inches='tight')
    plt.close(fig)
    print(f"Saved 1x4 Grid to: {save_dir}")

    # 2. 2x2 Grid
    fig, axes = plt.subplots(2, 2, figsize=(20, 18), dpi=300)
    for ax, m in zip(axes.flat, METRICS):
        mat = matrices[m]
        vmax = np.nanmax(np.abs(mat.values)) or 1.0
        sns.heatmap(
            mat,
            xticklabels=labels,
            yticklabels=labels,
            cmap='coolwarm',
            center=0,
            vmin=-vmax,
            vmax=vmax,
            annot=True,
            fmt=".1f",
            annot_kws={"size": 6.5},
            cbar_kws={'label': '% Compounding'},
            ax=ax
        )
        ax.set_title(METRIC_TITLES[m], fontsize=13, fontweight='bold')
        ax.tick_params(axis='x', rotation=45)
    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, "compounding_heatmap_2x2_grid.png"), bbox_inches='tight')
    plt.close(fig)
    print(f"Saved 2x2 Grid to: {save_dir}")


def run_compounding_analysis(data_path=DEFAULT_DATA_PATH, save_dir=DEFAULT_SAVE_DIR):
    """Full execution pipeline for dual-fault compounding analysis."""
    os.makedirs(save_dir, exist_ok=True)
    df = load_compounding_dataset(data_path)
    
    print("Fitting single-fault interpolators...")
    interpolators = build_single_fault_interpolators(df)
    
    print("Calculating compounding residuals across dual scenarios...")
    compounding_df = calculate_compounding_residuals(df, interpolators)
    
    summary_csv = os.path.join(save_dir, "compounding_analysis_summary.csv")
    compounding_df.to_csv(summary_csv, index=False)
    print(f"Saved compounding summary to: {summary_csv}")
    
    matrices = {}
    for m in METRICS:
        matrices[m] = create_interaction_matrix(compounding_df, m)
        plot_single_heatmap(matrices[m], m, save_dir)
        
    plot_compounding_grids(matrices, save_dir)
    print("Compounding analysis completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate HVAC dual-fault compounding heatmaps.")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to multi_archetype_outputs.csv")
    parser.add_argument("--output", default=DEFAULT_SAVE_DIR, help="Directory to save figures and summary CSV")
    args = parser.parse_args()
    
    run_compounding_analysis(args.data, args.output)
