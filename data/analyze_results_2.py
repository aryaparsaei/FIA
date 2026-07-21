import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure clean plotting styles
sns.set_theme(style="whitegrid")
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'

# Define paths
DATA_DIR = 'data'
CSV_PATH = os.path.join(DATA_DIR, 'test_batch_outputs.csv')


def load_and_preprocess_data(csv_path):
    """Loads dataset, isolates baseline, and pre-processes metrics."""
    if not os.path.exists(csv_path):
        csv_path = 'test_batch_outputs.csv'
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Could not locate simulation output CSV at: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    # 1. Isolate the baseline (Run 0000)
    baseline_df = df[df['run_id'].str.contains('run_0000_baseline|baseline', case=False, na=False)]
    if baseline_df.empty:
        baseline = df.iloc[0].to_dict()
        faults_df = df.iloc[1:].copy()
    else:
        baseline = baseline_df.iloc[0].to_dict()
        faults_df = df[df['run_id'] != baseline['run_id']].copy()

    # 2. Reset indices and parse clean numerical run numbers for X-axis
    faults_df = faults_df.reset_index(drop=True)
    faults_df['scenario_num'] = faults_df.index + 1

    # 3. Add total combined HVAC energy metric
    for temp_df in [df, faults_df]:
        temp_df['total_hvac_energy'] = (
            temp_df['total_cooling_energy_transfer'] + 
            temp_df['total_heating_energy_transfer'] + 
            temp_df['total_fan_energy_use']
        )

    # Calculate baseline total energy
    baseline['total_hvac_energy'] = (
        baseline['total_cooling_energy_transfer'] + 
        baseline['total_heating_energy_transfer'] + 
        baseline['total_fan_energy_use']
    )

    return df, faults_df, baseline


def format_run_label(row):
    """Formats unique, descriptive labels for bar charts to prevent collapsing."""
    if row['run_id'] == 'BASELINE':
        return 'BASELINE'
    
    # Extract run number
    run_num = str(row['run_id']).split('_')[1] if '_' in str(row['run_id']) else ''
    fault_str = str(row['fault_name']).replace('|', ' + ')
    
    # Truncate extremely long compound names for display
    if len(fault_str) > 28:
        fault_str = fault_str[:25] + '...'
        
    return f"Run {run_num}: {fault_str}\n(Sev: {row['severity']})"


def plot_master_stacked_metrics(faults_df, baseline, save_dir):
    """Generates the stacked 4-chart layout comparing all runs to baseline."""
    fig, axs = plt.subplots(4, 1, figsize=(18, 14), sharex=True)
    fig.suptitle("Performance Variations Across Fault Scenarios vs. G36 Baseline", fontsize=18, fontweight='bold', y=0.96)

    scenarios = faults_df['scenario_num']
    
    # 1. Cooling Energy Transfer
    axs[0].bar(scenarios, faults_df['total_cooling_energy_transfer'], color='#1f77b4', alpha=0.85, label='Fault Scenarios')
    axs[0].axhline(y=baseline['total_cooling_energy_transfer'], color='red', linestyle='--', linewidth=1.8, label=f"Baseline ({baseline['total_cooling_energy_transfer']:.2f} GJ)")
    axs[0].set_ylabel("Cooling Energy (GJ)", fontweight='bold')
    axs[0].set_title("Cooling Coil Heat Transfer", fontsize=12, loc='left', fontweight='bold')
    axs[0].legend(loc="upper right", frameon=True)

    # 2. Heating Energy Transfer
    axs[1].bar(scenarios, faults_df['total_heating_energy_transfer'], color='#d62728', alpha=0.85)
    axs[1].axhline(y=baseline['total_heating_energy_transfer'], color='red', linestyle='--', linewidth=1.8, label=f"Baseline ({baseline['total_heating_energy_transfer']:.2f} GJ)")
    axs[1].set_ylabel("Heating Energy (GJ)", fontweight='bold')
    axs[1].set_title("Total Space & Coil Heating Energy", fontsize=12, loc='left', fontweight='bold')
    axs[1].legend(loc="upper right", frameon=True)

    # 3. Fan Electricity Use
    axs[2].bar(scenarios, faults_df['total_fan_energy_use'], color='#2ca02c', alpha=0.85)
    axs[2].axhline(y=baseline['total_fan_energy_use'], color='red', linestyle='--', linewidth=1.8, label=f"Baseline ({baseline['total_fan_energy_use']:.2f} GJ)")
    axs[2].set_ylabel("Fan Energy (GJ)", fontweight='bold')
    axs[2].set_title("Fan Electricity Use", fontsize=12, loc='left', fontweight='bold')
    axs[2].legend(loc="upper right", frameon=True)

    # 4. Unmet Occupied Hours
    axs[3].bar(scenarios, faults_df['unmet_occupied_hours'], color='#e377c2', alpha=0.85)
    axs[3].axhline(y=baseline['unmet_occupied_hours'], color='red', linestyle='--', linewidth=1.8, label=f"Baseline ({baseline['unmet_occupied_hours']:.2f} hrs)")
    axs[3].set_ylabel("Unmet Occupied (hrs)", fontweight='bold')
    axs[3].set_xlabel("Fault Scenario Index", fontweight='bold', fontsize=12)
    axs[3].set_title("Building-Level Comfort Footprint (ASHRAE 90.1)", fontsize=12, loc='left', fontweight='bold')
    axs[3].legend(loc="upper right", frameon=True)

    plt.xlim(0, len(faults_df) + 1)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    plot_path = os.path.join(save_dir, '01_master_stacked_comparison.png')
    plt.savefig(plot_path, dpi=200)
    print(f"Saved master comparison plot to: {plot_path}")
    plt.close()


def plot_top_impactful_scenarios(faults_df, baseline, save_dir):
    """Plots the Top 5 most energy-impactful and comfort-impactful scenarios with full baseline inclusion."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

    # Base row for side-by-side comparison
    base_row = pd.DataFrame([{
        'run_id': 'BASELINE',
        'category': 'baseline',
        'fault_name': 'baseline',
        'severity': '0.0',
        'total_cooling_energy_transfer': baseline['total_cooling_energy_transfer'],
        'total_heating_energy_transfer': baseline['total_heating_energy_transfer'],
        'total_fan_energy_use': baseline['total_fan_energy_use'],
        'total_hvac_energy': baseline['total_hvac_energy'],
        'unmet_occupied_hours': baseline['unmet_occupied_hours']
    }])

    # --- Plot A: Top 5 Energy Impactful Scenarios ---
    top_energy = faults_df.sort_values(by='total_hvac_energy', ascending=False).head(5).copy()
    plot_energy_df = pd.concat([base_row, top_energy], ignore_index=True)
    plot_energy_df['display_name'] = plot_energy_df.apply(format_run_label, axis=1)

    colors_stack = ['#1f77b4', '#d62728', '#2ca02c']
    energy_cols = ['total_cooling_energy_transfer', 'total_heating_energy_transfer', 'total_fan_energy_use']

    plot_energy_df.set_index('display_name')[energy_cols].plot(
        kind='bar', stacked=True, color=colors_stack, ax=ax1, alpha=0.85, width=0.55
    )
    ax1.set_title("Top 5 Most Energy-Impactful Fault Scenarios vs. Baseline", fontsize=14, fontweight='bold', pad=12)
    ax1.set_ylabel("Total HVAC Primary Energy (GJ)", fontweight='bold', fontsize=11)
    ax1.set_xlabel("Scenario", fontweight='bold', fontsize=11)
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=20, ha='right', fontsize=9)
    ax1.legend(["Cooling Energy", "Heating Energy", "Fan Energy"], loc="upper left", frameon=True)

    for idx, rect in enumerate(ax1.containers[-1]):
        total_val = plot_energy_df.iloc[idx]['total_hvac_energy']
        ax1.text(rect.get_x() + rect.get_width()/2., total_val + 2.0, f"{total_val:.1f} GJ", ha='center', va='bottom', fontweight='bold', fontsize=9)

    ax1.set_ylim(0, plot_energy_df['total_hvac_energy'].max() * 1.15)

    # --- Plot B: Top 5 Comfort-Degrading Scenarios ---
    top_comfort = faults_df.sort_values(by='unmet_occupied_hours', ascending=False).head(5).copy()
    plot_comfort_df = pd.concat([base_row, top_comfort], ignore_index=True)
    plot_comfort_df['display_name'] = plot_comfort_df.apply(format_run_label, axis=1)

    colors_comfort = ['#2ca02c' if name == 'BASELINE' else '#e377c2' for name in plot_comfort_df['display_name']]
    bars = ax2.bar(plot_comfort_df['display_name'], plot_comfort_df['unmet_occupied_hours'], color=colors_comfort, alpha=0.85, width=0.55)

    ax2.set_title("Top 5 Most Comfort-Impactful Fault Scenarios vs. Baseline", fontsize=14, fontweight='bold', pad=12)
    ax2.set_ylabel("Unmet Occupied Hours (hrs)", fontweight='bold', fontsize=11)
    ax2.set_xlabel("Scenario", fontweight='bold', fontsize=11)
    ax2.set_xticklabels(plot_comfort_df['display_name'], rotation=20, ha='right', fontsize=9)

    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 30, f"{height:.1f} hrs", ha='center', va='bottom', fontweight='bold', fontsize=9)

    ax2.set_ylim(0, plot_comfort_df['unmet_occupied_hours'].max() * 1.15)

    plt.tight_layout()
    plot_path = os.path.join(save_dir, '02_top_impactful_scenarios.png')
    plt.savefig(plot_path, dpi=200)
    print(f"Saved top impact profiles plot to: {plot_path}")
    plt.close()


def plot_category_impact_matrix(faults_df, baseline, save_dir):
    """Evaluates Average Impact grouped by Fault Subsystem Category."""
    category_summary = faults_df.groupby('category').agg({
        'total_hvac_energy': 'mean',
        'unmet_occupied_hours': 'mean'
    }).reset_index()

    category_summary = category_summary.sort_values(by='total_hvac_energy', ascending=False)

    fig, ax1 = plt.subplots(figsize=(15, 7))

    # Primary Left Axis: Energy
    color_energy = '#1f77b4'
    ax1.set_xlabel('Fault Subsystem / Category', fontweight='bold', fontsize=12)
    ax1.set_ylabel('Mean Annual Energy Consumption (GJ)', color=color_energy, fontweight='bold', fontsize=12)
    ax1.axhline(y=baseline['total_hvac_energy'], color='blue', linestyle=':', linewidth=1.5, label=f"Baseline Energy ({baseline['total_hvac_energy']:.1f} GJ)")

    bars = ax1.bar(category_summary['category'], category_summary['total_hvac_energy'], color=color_energy, alpha=0.6, width=0.55)
    ax1.tick_params(axis='y', labelcolor=color_energy)

    clean_categories = [c.replace('|', ' +\n') for c in category_summary['category']]
    ax1.set_xticks(range(len(clean_categories)))
    ax1.set_xticklabels(clean_categories, rotation=45, ha='right', fontsize=8)

    # Secondary Right Axis: Unmet Hours
    ax2 = ax1.twinx()
    color_comfort = '#d62728'
    ax2.set_ylabel('Mean Annual Unmet Occupied Hours (hrs)', color=color_comfort, fontweight='bold', fontsize=12)
    ax2.plot(range(len(clean_categories)), category_summary['unmet_occupied_hours'], color=color_comfort, marker='o', linewidth=2.2, markersize=6, label='Mean Unmet Hours')
    ax2.tick_params(axis='y', labelcolor=color_comfort)
    ax2.axhline(y=baseline['unmet_occupied_hours'], color='red', linestyle='--', linewidth=1.5, label=f"Baseline Unmet ({baseline['unmet_occupied_hours']:.1f} hrs)")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', frameon=True)

    plt.title("System Diagnostics: Average Subsystem Category Impact (Energy vs. Comfort)", fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    
    plot_path = os.path.join(save_dir, '03_subsystem_category_impacts.png')
    plt.savefig(plot_path, dpi=200)
    print(f"Saved subsystem diagnostic matrix to: {plot_path}")
    plt.close()


def main():
    print("=" * 60)
    print("SURROGATE DATASET VISUALIZER: INJECTING SIMULATION INSIGHTS")
    print("=" * 60)

    save_dir = os.path.join(DATA_DIR, 'visualizations') if os.path.exists(DATA_DIR) else 'visualizations'
    os.makedirs(save_dir, exist_ok=True)

    try:
        df, faults_df, baseline = load_and_preprocess_data(CSV_PATH)
        
        plot_master_stacked_metrics(faults_df, baseline, save_dir)
        plot_top_impactful_scenarios(faults_df, baseline, save_dir)
        plot_category_impact_matrix(faults_df, baseline, save_dir)
        
        print(f"\n[SUCCESS] Visualizations compiled cleanly and saved inside: '{save_dir}'")
        
    except Exception as e:
        print(f"[ERROR EXECUTING DIAGNOSTICS]: {e}")


if __name__ == "__main__":
    main()