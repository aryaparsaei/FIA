"""
post_analysis.py
Provides utility functions to extract annual surrogate metrics and generate 
engineering validation plots for single-run fault impact analysis (FIA).
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 1. ANNUAL METRICS EXTRACTION FOR SURROGATE TRAINING DATASET
# ----------------------------------------------------------------------

def extract_yearly_metrics(output_dir):
    """
    Parses eplusout.csv from a specific simulation output folder to compile
    the 5 core annual metrics needed for the surrogate training dataset,
    along with an isolated heating loop breakdown.
    """
    csv_path = os.path.join(output_dir, 'eplusout.csv')
    
    # Initialize default structure with 0.0 values as fallbacks for crashes
    results = {
        "annual_cooling_coil_energy_mj": 0.0,
        "annual_heating_total_energy_mj": 0.0,
        "annual_heating_coil_only_mj": 0.0,
        "annual_radiant_panels_only_mj": 0.0,
        "annual_fan_electricity_kwh": 0.0,
        "total_unmet_hours": 0.0,
        "total_occupied_unmet_hours": 0.0
    }
    
    if not os.path.exists(csv_path):
        print(f"Warning: {csv_path} not found. Returning fallback dictionary.")
        return results

    try:
        # Load data and clean column names (stripping trailing spaces from EnergyPlus output headers)
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        
        # --- 1. Cooling Coil Energy ---
        clg_cols = [c for c in df.columns if "Cooling Coil Total Cooling Energy" in c]
        if clg_cols:
            results["annual_cooling_coil_energy_mj"] = df[clg_cols].sum().sum() / 1e6

        # --- 2. Heating Energy & Breakdown ---
        # Central AHU Heating Coil
        htg_coil_cols = [c for c in df.columns if "Heating Coil Heating Energy" in c]
        if htg_coil_cols:
            results["annual_heating_coil_only_mj"] = df[htg_coil_cols].sum().sum() / 1e6
            
        # Zone Radiant Panels (Hydronic Baseboards/Panels)
        # Note: Adjust string matching to match your exact IDF Radiant Panel energy output token name
        radiant_cols = [c for c in df.columns if "Zone Radiant HVAC Heating Energy" in c or "Baseboard Total Heating Energy" in c]
        if radiant_cols:
            results["annual_radiant_panels_only_mj"] = df[radiant_cols].sum().sum() / 1e6

        # Total Heating combined
        results["annual_heating_total_energy_mj"] = results["annual_heating_coil_only_mj"] + results["annual_radiant_panels_only_mj"]

        # --- 3. Fan Electricity Consumption ---
        fan_cols = [c for c in df.columns if "Fan Electricity Energy" in c]
        if fan_cols:
            # EnergyPlus outputs Fan Energy in Joules; convert to kWh for standard electrical metrics
            results["annual_fan_electricity_kwh"] = df[fan_cols].sum().sum() / 3,600,000.0

        # --- 4 & 5. Unmet Hours (Total vs Occupied) ---
        # Note: If your IDF uses standard ASHRAE comfort thresholds, parse them via these columns:
        unmet_htg_cols = [c for c in df.columns if "Facility Thermostat Setpoint Not Met While Occupied Heating Time" in c]
        unmet_clg_cols = [c for c in df.columns if "Facility Thermostat Setpoint Not Met While Occupied Cooling Time" in c]
        
        # If tracking generic zone temperature bounds from raw variables:
        # We assume unmet hours can be compiled via the standard 'Time Setpoint Not Met' variables requested in your IDF
        results["total_occupied_unmet_hours"] = df[unmet_htg_cols + unmet_clg_cols].sum().sum()

    except Exception as e:
        print(f"Error parsing yearly metrics in {output_dir}: {e}")

    return results


# ----------------------------------------------------------------------
# 2. TIME-SERIES VISUALIZATION FOR FAULT VALIDATION & VERIFICATION
# ----------------------------------------------------------------------

def plot_single_simulation_validation(output_dir, start_row=0, end_row=2880):
    """
    Plots detailed engineering charts for a window of time (default: ~1 month of 15-min data)
    to verify that faults are manipulating loops as intended.
    """
    csv_path = os.path.join(output_dir, 'eplusout.csv')
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} does not exist. Cannot plot validation charts.")
        return

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    
    # Slice the dataframe to narrow down on specific months or weeks for clear visual inspection
    df_slice = df.iloc[start_row:end_row].copy()
    time_axis = df_slice.index  # Can map to explicit timestamps if Date/Time columns are parsed

    # Initialize a 2x2 grid layout for standard HVAC validation signatures
    fig, axs = plt.subplots(2, 2, figsize=(16, 10), sharex=True)
    fig.suptitle(f"Fault Implementation Validation Profile: {os.path.basename(output_dir)}", fontsize=16, fontweight='bold')

    # --- Plot A: Zone Temperatures ---
    zone_temp_cols = [c for c in df_slice.columns if "Zone Mean Air Temperature" in c]
    for col in zone_temp_cols:
        short_name = col.split(":")[0]
        axs[0, 0].plot(time_axis, df_slice[col], label=short_name, alpha=0.7)
    axs[0, 0].set_title("Zone Temperature Tracking Profiles")
    axs[0, 0].set_ylabel("Temperature (°C)")
    axs[0, 0].grid(True, linestyle="--", alpha=0.5)
    axs[0, 0].legend(loc="upper right", fontsize=8, ncol=3)

    # --- Plot B: AHU Air Loop Temperatures ---
    ahu_temps = {
        "OAT": [c for c in df_slice.columns if "Site Outdoor Air Drybulb Temperature" in c],
        "RAT": [c for c in df_slice.columns if "System Node Temperature" in c and "Return" in c],
        "MAT": [c for c in df_slice.columns if "System Node Temperature" in c and "Mixed" in c],
        "SAT": [c for c in df_slice.columns if "System Node Temperature" in c and "Supply" in c]
    }
    for label, cols in ahu_temps.items():
        if cols:
            axs[0, 1].plot(time_axis, df_slice[cols[0]], label=label, linewidth=1.5)
    axs[0, 1].set_title("Central AHU Loop Temperature Profiles")
    axs[0, 1].set_ylabel("Temperature (°C)")
    axs[0, 1].grid(True, linestyle="--", alpha=0.5)
    axs[0, 1].legend(loc="upper right")

    # --- Plot C: Component Energy Transfers ---
    energy_profiles = {
        "Cooling Coil (W)": [c for c in df_slice.columns if "Cooling Coil Total Cooling Rate" in c],
        "Heating Coil (W)": [c for c in df_slice.columns if "Heating Coil Heating Rate" in c],
        "Fan Power (W)": [c for c in df_slice.columns if "Fan Electricity Rate" in c]
    }
    for label, cols in energy_profiles.items():
        if cols:
            axs[1, 0].plot(time_axis, df_slice[cols[0]], label=label, alpha=0.8)
    axs[1, 0].set_title("Real-Time Mechanical Energy Demand Rates")
    axs[1, 0].set_ylabel("Power Demand (W)")
    axs[1, 0].set_xlabel("Simulation Timesteps")
    axs[1, 0].grid(True, linestyle="--", alpha=0.5)
    axs[1, 0].legend(loc="upper right")

    # --- Plot D: Airflow Volumes ---
    airflow_profiles = {
        "Supply Airflow": [c for c in df_slice.columns if "System Node Standard Density Volume Flow Rate" in c and "Supply Fan" in c],
        "Outdoor Airflow": [c for c in df_slice.columns if "System Node Standard Density Volume Flow Rate" in c and "OUTSIDE AIR INLET" in c]
    }
    for label, cols in airflow_profiles.items():
        if cols:
            axs[1, 1].plot(time_axis, df_slice[cols[0]], label=label, linewidth=1.5)
    axs[1, 1].set_title("Air Loop Volumetric Flow Delivery")
    axs[1, 1].set_ylabel("Flow Rate (m³/s)")
    axs[1, 1].set_xlabel("Simulation Timesteps")
    axs[1, 1].grid(True, linestyle="--", alpha=0.5)
    axs[1, 1].legend(loc="upper right")

    plt.tight_layout()
    
    # Save a verification snapshot directly into the target directory for quick validation reviews
    plot_save_path = os.path.join(output_dir, "fault_validation_profile.png")
    plt.savefig(plot_save_path, dpi=150)
    print(f"Validation chart saved successfully to: {plot_save_path}")
    plt.show()