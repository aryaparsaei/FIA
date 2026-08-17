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
        # Fallback to current directory if data/ folder isn't structured
        csv_path = 'test_batch_outputs.csv'
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Could not locate simulation output CSV at: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    # 1. Isolate the baseline (Run 0000)
    baseline_df = df[df['run_id'].str.contains('run_0000_baseline|baseline', case=False, na=False)]
    if baseline_df.empty:
        # Fallback to the very first row if the name doesn't match
        baseline = df.iloc[0].to_dict()
        faults_df = df.iloc[1:].copy()
    else:
        baseline = baseline_df.iloc[0].to_dict()
        faults_df = df[df['run_id'] != baseline['run_id']].copy()

    # 2. Reset indices and parse clean numerical run numbers for the X-axis (1 to N)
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

    # Clean up ticks
    plt.xlim(0, len(faults_df) + 1)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    plot_path = os.path.join(save_dir, '01_master_stacked_comparison.png')
    plt.savefig(plot_path, dpi=200)
    print(f"Saved master comparison plot to: {plot_path}")
    plt.close()

def plot_top_impactful_scenarios(faults_df, baseline, save_dir):
    """Plots the Top 5 most energy-impactful and comfort-impactful scenarios."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

    # --- Plot A: Top 5 Energy Impactful Scenarios ---
    # Sort by total energy descending
    top_energy = faults_df.sort_values(by='total_hvac_energy', ascending=False).head(5).copy()
    
    # Add baseline row for visualization comparison
    base_row = pd.DataFrame([{
        'run_id': 'BASELINE',
        'total_cooling_energy_transfer': baseline['total_cooling_energy_transfer'],
        'total_heating_energy_transfer': baseline['total_heating_energy_transfer'],
        'total_fan_energy_use': baseline['total_fan_energy_use'],
        'total_hvac_energy': baseline['total_hvac_energy']
    }])
    plot_energy_df = pd.concat([base_row, top_energy], ignore_index=True)
    
    # Clean up labels for presentation
    plot_energy_df['display_name'] = plot_energy_df['run_id'].apply(lambda x: x.replace('run_', '').split('_')[1] if '_' in x else x)
    plot_energy_df['display_name'] = plot_energy_df.apply(
        lambda r: f"{r['display_name']}\n(Severity: {r['severity']})" if r['run_id'] != 'BASELINE' else r['display_name'], axis=1
    )

    # Plot stacked bar representing the energy splits
    plot_energy_df.set_index('display_name')[['total_cooling_energy_transfer', 'total_heating_energy_transfer', 'total_fan_energy_use']].plot(
        kind='bar', stacked=True, color=['#1f77b4', '#d62728', '#2ca02c'], ax=ax1, alpha=0.85
    )
    ax1.set_title("Top 5 Most Energy-Impactful Fault Scenarios", fontsize=14, fontweight='bold')
    ax1.set_ylabel("Total HVAC Primary Energy (GJ)", fontweight='bold')
    ax1.set_xlabel("Scenario", fontweight='bold')
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=15, ha='right')
    ax1.legend(["Cooling Energy", "Heating Energy", "Fan Energy"], loc="upper left")

    # Add numeric labels to total energy bars
    for idx, rect in enumerate(ax1.containers[-1]):
        total_val = plot_energy_df.iloc[idx]['total_hvac_energy']
        ax1.text(rect.get_x() + rect.get_width()/2., total_val + 1.5, f"{total_val:.1f} GJ", ha='center', va='bottom', fontweight='bold', color='black')

    # --- Plot B: Top 5 Comfort-Degrading Scenarios ---
    top_comfort = faults_df.sort_values(by='unmet_occupied_hours', ascending=False).head(5).copy()
    plot_comfort_df = pd.concat([base_row, top_comfort], ignore_index=True)
    plot_comfort_df['display_name'] = plot_comfort_df['run_id'].apply(lambda x: x.replace('run_', '').split('_')[1] if '_' in x else x)
    plot_comfort_df['display_name'] = plot_comfort_df.apply(
        lambda r: f"{r['display_name']}\n(Severity: {r['severity']})" if r['run_id'] != 'BASELINE' else r['display_name'], axis=1
    )

    colors = ['#2ca02c' if name == 'BASELINE' else '#e377c2' for name in plot_comfort_df['display_name']]
    bars = ax2.bar(plot_comfort_df['display_name'], plot_comfort_df['unmet_occupied_hours'], color=colors, alpha=0.85, width=0.5)
    
    ax2.set_title("Top 5 Most Comfort-Impactful Fault Scenarios", fontsize=14, fontweight='bold')
    ax2.set_ylabel("Unmet Occupied Hours (hrs)", fontweight='bold')
    ax2.set_xlabel("Scenario", fontweight='bold')
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=15, ha='right')

    # Add numeric labels to comfort bars
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 5, f"{height:.1f} hrs", ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plot_path = os.path.join(save_dir, '02_top_impactful_scenarios.png')
    plt.savefig(plot_path, dpi=200)
    print(f"Saved top impact profiles plot to: {plot_path}")
    plt.close()

def plot_category_impact_matrix(faults_df, save_dir):
    """Additional Insight Plot: Evaluates Average Impact grouped by Fault Category."""
    # Group by category, calculating the average total energy and comfort parameters
    category_summary = faults_df.groupby('category').agg({
        'total_hvac_energy': 'mean',
        'unmet_occupied_hours': 'mean'
    }).reset_index()

    # Sort categories by average energy impact
    category_summary = category_summary.sort_values(by='total_hvac_energy', ascending=False)

    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Bar chart for Total Energy (Primary Left Axis)
    color = '#1f77b4'
    ax1.set_xlabel('Fault Category Subsystem', fontweight='bold', fontsize=11)
    ax1.set_ylabel('Mean Annual Energy Consumption (GJ)', color=color, fontweight='bold')
    bars = ax1.bar(category_summary['category'], category_summary['total_hvac_energy'], color=color, alpha=0.6, width=0.4)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_xticklabels(category_summary['category'], rotation=25, ha='right')

    # Line plot for Comfort/Unmet Hours (Secondary Right Axis)
    ax2 = ax1.twinx()  
    color = '#d62728'
    ax2.set_ylabel('Mean Annual Unmet Occupied Hours (hrs)', color=color, fontweight='bold')
    line = ax2.plot(category_summary['category'], category_summary['unmet_occupied_hours'], color=color, marker='o', linewidth=2.5, markersize=8, label='Unmet Hours')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title("System Diagnostics: Average Fault Subsystem Impact (Energy vs. Comfort)", fontsize=14, fontweight='bold', pad=15)
    plt.tight_layout()
    
    plot_path = os.path.join(save_dir, '03_subsystem_category_impacts.png')
    plt.savefig(plot_path, dpi=200)
    print(f"Saved subsystem diagnostic matrix to: {plot_path}")
    plt.close()

def main():
    print("=" * 60)
    print("SURROGATE DATASET VISUALIZER: INJECTING SIMULATION INSIGHTS")
    print("=" * 60)

    # Establish clean target folder for visualizations
    save_dir = os.path.join(DATA_DIR, 'visualizations') if os.path.exists(DATA_DIR) else 'visualizations'
    os.makedirs(save_dir, exist_ok=True)

    try:
        df, faults_df, baseline = load_and_preprocess_data(CSV_PATH)
        
        # 1. Generate master stacked trendlines
        plot_master_stacked_metrics(faults_df, baseline, save_dir)
        
        # 2. Generate Top 5 extreme scenarios
        plot_top_impactful_scenarios(faults_df, baseline, save_dir)
        
        # 3. Generate diagnostic subsystem metrics
        plot_category_impact_matrix(faults_df, save_dir)
        
        print(f"\n[SUCCESS] Visualizations compiled cleanly and saved inside: '{save_dir}'")
        
    except Exception as e:
        print(f"[ERROR EXECUTING DIAGNOSTICS]: {e}")

if __name__ == "__main__":
    main()