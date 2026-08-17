import os
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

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

    return df, faults_df, baseline


def create_interactive_master_plot(faults_df, baseline, save_dir):
    """Generates an interactive 4-panel subplot using Plotly with custom hover tooltips."""
    
    # Clean formatting for hover texts
    faults_df['clean_fault_name'] = faults_df['fault_name'].astype(str).str.replace('|', ' + ')
    faults_df['clean_category'] = faults_df['category'].astype(str).str.replace('|', ' + ')
    
    # Custom hover template text
    hover_template_base = (
        "<b>Scenario Index:</b> %{x}<br>"
        "<b>Run ID:</b> %{customdata[0]}<br>"
        "<b>Category:</b> %{customdata[1]}<br>"
        "<b>Fault Name:</b> %{customdata[2]}<br>"
        "<b>Severity:</b> %{customdata[3]}<br>"
    )

    custom_data = faults_df[['run_id', 'clean_category', 'clean_fault_name', 'severity']].values

    # Create 4 stacked subplots sharing the X-axis
    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            "Cooling Coil Heat Transfer",
            "Total Space & Coil Heating Energy",
            "Fan Electricity Use",
            "Building-Level Comfort Footprint (ASHRAE 90.1)"
        )
    )

    # --- 1. Cooling Energy ---
    fig.add_trace(
        go.Bar(
            x=faults_df['scenario_num'],
            y=faults_df['total_cooling_energy_transfer'],
            name="Cooling Energy",
            marker_color="#1f77b4",
            customdata=custom_data,
            hovertemplate=hover_template_base + "<b>Cooling Energy:</b> %{y:.2f} GJ<extra></extra>"
        ),
        row=1, col=1
    )
    # Baseline line
    fig.add_hline(
        y=baseline['total_cooling_energy_transfer'],
        line_dash="dash", line_color="red", line_width=2,
        annotation_text=f"Baseline ({baseline['total_cooling_energy_transfer']:.2f} GJ)",
        annotation_position="top right",
        row=1, col=1
    )

    # --- 2. Heating Energy ---
    fig.add_trace(
        go.Bar(
            x=faults_df['scenario_num'],
            y=faults_df['total_heating_energy_transfer'],
            name="Heating Energy",
            marker_color="#d62728",
            customdata=custom_data,
            hovertemplate=hover_template_base + "<b>Heating Energy:</b> %{y:.2f} GJ<extra></extra>"
        ),
        row=2, col=1
    )
    # Baseline line
    fig.add_hline(
        y=baseline['total_heating_energy_transfer'],
        line_dash="dash", line_color="red", line_width=2,
        annotation_text=f"Baseline ({baseline['total_heating_energy_transfer']:.2f} GJ)",
        annotation_position="top right",
        row=2, col=1
    )

    # --- 3. Fan Energy ---
    fig.add_trace(
        go.Bar(
            x=faults_df['scenario_num'],
            y=faults_df['total_fan_energy_use'],
            name="Fan Energy",
            marker_color="#2ca02c",
            customdata=custom_data,
            hovertemplate=hover_template_base + "<b>Fan Energy:</b> %{y:.2f} GJ<extra></extra>"
        ),
        row=3, col=1
    )
    # Baseline line
    fig.add_hline(
        y=baseline['total_fan_energy_use'],
        line_dash="dash", line_color="red", line_width=2,
        annotation_text=f"Baseline ({baseline['total_fan_energy_use']:.2f} GJ)",
        annotation_position="top right",
        row=3, col=1
    )

    # --- 4. Unmet Occupied Hours ---
    fig.add_trace(
        go.Bar(
            x=faults_df['scenario_num'],
            y=faults_df['unmet_occupied_hours'],
            name="Unmet Hours",
            marker_color="#e377c2",
            customdata=custom_data,
            hovertemplate=hover_template_base + "<b>Unmet Occupied:</b> %{y:.2f} hrs<extra></extra>"
        ),
        row=4, col=1
    )
    # Baseline line
    fig.add_hline(
        y=baseline['unmet_occupied_hours'],
        line_dash="dash", line_color="red", line_width=2,
        annotation_text=f"Baseline ({baseline['unmet_occupied_hours']:.2f} hrs)",
        annotation_position="top right",
        row=4, col=1
    )

    # --- Axes and Layout Styling ---
    fig.update_yaxes(title_text="Cooling Energy (GJ)", row=1, col=1)
    fig.update_yaxes(title_text="Heating Energy (GJ)", row=2, col=1)
    fig.update_yaxes(title_text="Fan Energy (GJ)", row=3, col=1)
    fig.update_yaxes(title_text="Unmet Occupied (hrs)", row=4, col=1)
    fig.update_xaxes(title_text="Fault Scenario Index", row=4, col=1)

    fig.update_layout(
        title={
            'text': "Interactive Performance Variations Across Fault Scenarios vs. G36 Baseline",
            'y': 0.98, 'x': 0.5, 'xanchor': 'center', 'yanchor': 'top',
            'font': dict(size=20)
        },
        height=1200,
        showlegend=False,
        hovermode="x unified",  # Compares all 4 subplots simultaneously at the active X index
        template="plotly_white"
    )

    # Save to interactive HTML file
    output_html_path = os.path.join(save_dir, '01_master_stacked_comparison_interactive.html')
    fig.write_html(output_html_path)
    print(f"[SUCCESS] Interactive plot saved to: {output_html_path}")


def main():
    save_dir = os.path.join(DATA_DIR, 'visualizations') if os.path.exists(DATA_DIR) else 'visualizations'
    os.makedirs(save_dir, exist_ok=True)

    df, faults_df, baseline = load_and_preprocess_data(CSV_PATH)
    create_interactive_master_plot(faults_df, baseline, save_dir)


if __name__ == "__main__":
    main()