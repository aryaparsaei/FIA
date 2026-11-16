"""
single_archetype_analysis.py
Post-simulation performance analysis and visualization for single-archetype batch runs.

Generates:
1. 01_master_stacked_comparison.png: 4-panel comparison of all runs vs G36 baseline
2. 01_master_stacked_comparison_interactive.html: Interactive Plotly dashboard with rich tooltips
3. 02_top_impactful_scenarios.png: High-impact fault rankings for energy & comfort
4. 03_subsystem_category_impacts.png: Fault category impact breakdown across subsystems
"""

import os
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Clean plotting theme
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'

DEFAULT_DATA_PATH = os.path.join('data', 'test_batch_outputs.csv')
DEFAULT_SAVE_DIR = os.path.join('visualizations', 'single_archetype', 'simulation_impacts')


# -----------------------------------------------------------------------------
# Data Loading & Preprocessing
# -----------------------------------------------------------------------------
def load_and_preprocess_single_archetype_data(csv_path=DEFAULT_DATA_PATH):
    """Loads batch dataset, isolates baseline, and computes total HVAC energy."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Could not locate simulation output CSV at: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    # Isolate baseline (Run 0000)
    baseline_df = df[df['run_id'].str.contains('run_0000_baseline|baseline', case=False, na=False)]
    if baseline_df.empty:
        baseline = df.iloc[0].to_dict()
        faults_df = df.iloc[1:].copy()
    else:
        baseline = baseline_df.iloc[0].to_dict()
        faults_df = df[df['run_id'] != baseline['run_id']].copy()

    faults_df = faults_df.reset_index(drop=True)
    faults_df['scenario_num'] = faults_df.index + 1

    # Add total combined HVAC energy metric
    for temp_df in [df, faults_df]:
        temp_df['total_hvac_energy'] = (
            temp_df['total_cooling_energy_transfer'] + 
            temp_df['total_heating_energy_transfer'] + 
            temp_df['total_fan_energy_use']
        )

    baseline['total_hvac_energy'] = (
        baseline['total_cooling_energy_transfer'] + 
        baseline['total_heating_energy_transfer'] + 
        baseline['total_fan_energy_use']
    )

    return df, faults_df, baseline


def format_run_label(row):
    """Formats descriptive labels for plots."""
    if row.get('run_id') == 'BASELINE':
        return 'BASELINE'
    run_num = str(row.get('run_id', '')).split('_')[1] if '_' in str(row.get('run_id', '')) else ''
    fault_str = str(row.get('fault_name', '')).replace('|', ' + ')
    if len(fault_str) > 28:
        fault_str = fault_str[:25] + '...'
    return f"Run {run_num}: {fault_str}\n(Sev: {row.get('severity', 0)})"


# -----------------------------------------------------------------------------
# Static Visualizations
# -----------------------------------------------------------------------------
def plot_master_stacked_metrics(faults_df, baseline, save_dir):
    """Generates the stacked 4-chart layout comparing all runs to baseline."""
    fig, axs = plt.subplots(4, 1, figsize=(18, 14), sharex=True)
    fig.suptitle("Performance Variations Across Fault Scenarios vs. G36 Baseline", fontsize=18, fontweight='bold', y=0.96)

    scenarios = faults_df['scenario_num']

    # 1. Cooling Energy
    axs[0].plot(scenarios, faults_df['total_cooling_energy_transfer'], color='#1f77b4', marker='o', markersize=4, label='Fault Scenarios')
    axs[0].axhline(baseline['total_cooling_energy_transfer'], color='red', linestyle='--', linewidth=2, label='Baseline (G36)')
    axs[0].set_ylabel("Cooling Energy [GJ]", fontsize=11, fontweight='bold')
    axs[0].legend(loc='upper right')

    # 2. Heating Energy
    axs[1].plot(scenarios, faults_df['total_heating_energy_transfer'], color='#ff7f0e', marker='s', markersize=4, label='Fault Scenarios')
    axs[1].axhline(baseline['total_heating_energy_transfer'], color='red', linestyle='--', linewidth=2, label='Baseline (G36)')
    axs[1].set_ylabel("Heating Energy [GJ]", fontsize=11, fontweight='bold')
    axs[1].legend(loc='upper right')

    # 3. Fan Electricity
    axs[2].plot(scenarios, faults_df['total_fan_energy_use'], color='#2ca02c', marker='^', markersize=4, label='Fault Scenarios')
    axs[2].axhline(baseline['total_fan_energy_use'], color='red', linestyle='--', linewidth=2, label='Baseline (G36)')
    axs[2].set_ylabel("Fan Electricity [GJ]", fontsize=11, fontweight='bold')
    axs[2].legend(loc='upper right')

    # 4. Unmet Occupied Hours
    axs[3].plot(scenarios, faults_df['unmet_occupied_hours'], color='#d62728', marker='d', markersize=4, label='Fault Scenarios')
    axs[3].axhline(baseline['unmet_occupied_hours'], color='black', linestyle='--', linewidth=2, label='Baseline (G36)')
    axs[3].set_ylabel("Unmet Hours [hrs]", fontsize=11, fontweight='bold')
    axs[3].set_xlabel("Fault Scenario Index", fontsize=12, fontweight='bold')
    axs[3].legend(loc='upper right')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    out_path = os.path.join(save_dir, "01_master_stacked_comparison.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved stacked master comparison: {out_path}")


def plot_top_impactful_scenarios(faults_df, baseline, save_dir, top_n=10):
    """Generates ranking bar charts for top energy and comfort deviators."""
    df_calc = faults_df.copy()
    df_calc['energy_delta'] = df_calc['total_hvac_energy'] - baseline['total_hvac_energy']
    df_calc['unmet_delta'] = df_calc['unmet_occupied_hours'] - baseline['unmet_occupied_hours']

    top_energy_high = df_calc.sort_values(by='energy_delta', ascending=False).head(top_n)
    top_unmet_high = df_calc.sort_values(by='unmet_delta', ascending=False).head(top_n)

    fig, axs = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle(f"Top {top_n} Most Impactful Fault Scenarios", fontsize=16, fontweight='bold')

    # Energy Delta
    sns.barplot(
        data=top_energy_high, x='energy_delta', y=top_energy_high.apply(format_run_label, axis=1),
        hue=top_energy_high.apply(format_run_label, axis=1), palette='Reds_r', legend=False, ax=axs[0]
    )
    axs[0].set_title("Highest Increase in Total HVAC Energy [GJ]", fontsize=13, fontweight='bold')
    axs[0].set_xlabel(r"$\Delta$ Energy vs Baseline [GJ]", fontsize=11, fontweight='bold')

    # Unmet Hours Delta
    sns.barplot(
        data=top_unmet_high, x='unmet_delta', y=top_unmet_high.apply(format_run_label, axis=1),
        hue=top_unmet_high.apply(format_run_label, axis=1), palette='Purples_r', legend=False, ax=axs[1]
    )
    axs[1].set_title("Highest Increase in Unmet Occupied Hours [hrs]", fontsize=13, fontweight='bold')
    axs[1].set_xlabel(r"$\Delta$ Unmet Hours vs Baseline [hrs]", fontsize=11, fontweight='bold')

    plt.tight_layout()
    out_path = os.path.join(save_dir, "02_top_impactful_scenarios.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved top impactful scenarios: {out_path}")


def plot_subsystem_category_impacts(faults_df, baseline, save_dir):
    """Generates grouped subsystem category impact analysis."""
    if 'category' not in faults_df.columns:
        print("Skipping category breakdown plot (column 'category' not present).")
        return

    df_calc = faults_df.copy()
    df_calc['total_energy_pct_change'] = (
        (df_calc['total_hvac_energy'] - baseline['total_hvac_energy']) / baseline['total_hvac_energy']
    ) * 100.0

    fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
    sns.boxplot(
        data=df_calc, x='category', y='total_energy_pct_change',
        hue='category', palette='Set2', legend=False, ax=ax
    )
    ax.axhline(0, color='red', linestyle='--', linewidth=1.5, label='Baseline (0% Delta)')
    ax.set_title("Distribution of Energy Impact by Subsystem Category", fontsize=14, fontweight='bold')
    ax.set_xlabel("Fault Category", fontsize=11, fontweight='bold')
    ax.set_ylabel("Total HVAC Energy Change [%]", fontsize=11, fontweight='bold')
    plt.xticks(rotation=30, ha='right')
    ax.legend()
    plt.tight_layout()

    out_path = os.path.join(save_dir, "03_subsystem_category_impacts.png")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved subsystem category impacts: {out_path}")


# -----------------------------------------------------------------------------
# Interactive Plotly Visualization
# -----------------------------------------------------------------------------
def create_interactive_master_plot(faults_df, baseline, save_dir):
    """Generates an interactive 4-panel subplot using Plotly."""
    faults_df = faults_df.copy()
    
    col_fault = 'fault_name' if 'fault_name' in faults_df.columns else ('fault_type' if 'fault_type' in faults_df.columns else None)
    faults_df['clean_fault_name'] = faults_df[col_fault].astype(str).str.replace('|', ' + ') if col_fault else 'N/A'
    
    col_cat = 'category' if 'category' in faults_df.columns else None
    faults_df['clean_category'] = faults_df[col_cat].astype(str).str.replace('|', ' + ') if col_cat else 'Fault'

    sev_col = 'severity' if 'severity' in faults_df.columns else None
    faults_df['clean_severity'] = faults_df[sev_col] if sev_col else 'N/A'

    run_col = 'run_id' if 'run_id' in faults_df.columns else None
    faults_df['clean_run_id'] = faults_df[run_col] if run_col else faults_df['scenario_num'].astype(str)

    custom_data = faults_df[['clean_run_id', 'clean_category', 'clean_fault_name', 'clean_severity']].values

    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            "Cooling Coil Heat Transfer [GJ]",
            "Heating Coil Heat Transfer [GJ]",
            "Supply Fan Electricity [GJ]",
            "Total Unmet Occupied Hours [hrs]"
        )
    )

    hover_template = (
        "<b>Scenario Index:</b> %{x}<br>"
        "<b>Run ID:</b> %{customdata[0]}<br>"
        "<b>Category:</b> %{customdata[1]}<br>"
        "<b>Fault:</b> %{customdata[2]}<br>"
        "<b>Severity:</b> %{customdata[3]}<br>"
        "<b>Value:</b> %{y:.2f}<extra></extra>"
    )

    scenarios = faults_df['scenario_num']

    # Subplot 1: Cooling
    fig.add_trace(go.Scatter(x=scenarios, y=faults_df['total_cooling_energy_transfer'], mode='lines+markers', name='Cooling Energy', line=dict(color='#1f77b4'), customdata=custom_data, hovertemplate=hover_template), row=1, col=1)
    fig.add_hline(y=baseline['total_cooling_energy_transfer'], line_dash="dash", line_color="red", row=1, col=1)

    # Subplot 2: Heating
    fig.add_trace(go.Scatter(x=scenarios, y=faults_df['total_heating_energy_transfer'], mode='lines+markers', name='Heating Energy', line=dict(color='#ff7f0e'), customdata=custom_data, hovertemplate=hover_template), row=2, col=1)
    fig.add_hline(y=baseline['total_heating_energy_transfer'], line_dash="dash", line_color="red", row=2, col=1)

    # Subplot 3: Fan
    fig.add_trace(go.Scatter(x=scenarios, y=faults_df['total_fan_energy_use'], mode='lines+markers', name='Fan Electricity', line=dict(color='#2ca02c'), customdata=custom_data, hovertemplate=hover_template), row=3, col=1)
    fig.add_hline(y=baseline['total_fan_energy_use'], line_dash="dash", line_color="red", row=3, col=1)

    # Subplot 4: Unmet Hours
    fig.add_trace(go.Scatter(x=scenarios, y=faults_df['unmet_occupied_hours'], mode='lines+markers', name='Unmet Hours', line=dict(color='#d62728'), customdata=custom_data, hovertemplate=hover_template), row=4, col=1)
    fig.add_hline(y=baseline['unmet_occupied_hours'], line_dash="dash", line_color="black", row=4, col=1)

    fig.update_layout(
        height=1000,
        title_text="<b>Single Archetype HVAC Fault Performance Evaluation vs G36 Baseline</b>",
        hovermode="x unified",
        template="plotly_white"
    )

    out_path = os.path.join(save_dir, "01_master_stacked_comparison_interactive.html")
    fig.write_html(out_path)
    print(f"Saved interactive HTML dashboard: {out_path}")


def run_single_archetype_analysis(csv_path=DEFAULT_DATA_PATH, save_dir=DEFAULT_SAVE_DIR):
    """Executes full single-archetype analysis and visualization pipeline."""
    os.makedirs(save_dir, exist_ok=True)
    df, faults_df, baseline = load_and_preprocess_single_archetype_data(csv_path)

    plot_master_stacked_metrics(faults_df, baseline, save_dir)
    plot_top_impactful_scenarios(faults_df, baseline, save_dir)
    plot_subsystem_category_impacts(faults_df, baseline, save_dir)
    create_interactive_master_plot(faults_df, baseline, save_dir)
    print("Single-archetype visualization pipeline completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze and visualize single-archetype batch simulation results.")
    parser.add_argument("--data", default=DEFAULT_DATA_PATH, help="Path to batch output CSV")
    parser.add_argument("--output", default=DEFAULT_SAVE_DIR, help="Directory to save figures")
    args = parser.parse_args()

    run_single_archetype_analysis(args.data, args.output)
