"""
post_analysis.py
Provides utility functions to extract annual surrogate metrics and generate 
engineering validation plots for single-run fault impact analysis (FIA).
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import gc

# ----------------------------------------------------------------------
# 1. ANNUAL METRICS EXTRACTION FOR SURROGATE TRAINING DATASET
# ----------------------------------------------------------------------

def calculate_unmet_hours(df, zone_names, throttling_range=1.1, steps_per_hour=1):
    """
    Manually calculates ASHRAE 90.1 building-level unmet hours for both 
    Total and Occupied periods based on raw temperatures, setpoints, and occupancy.
    
    Parameters:
    -----------
    df : pd.DataFrame
        The loaded eplusout.csv dataframe with cleaned headers.
    zone_names : list of str
        List of upper-case zone prefixes, e.g., ['NORTHWEST', 'CORE', 'SOUTH']
    throttling_range : float, default 1.1
        The temperature tolerance delta around the setpoints in °C.
    steps_per_hour : int, default 1
        Number of simulation timesteps per hour (e.g., 4 for 15-min steps).
        
    Returns:
    --------
    dict
        Dictionary containing manually calculated total, occupied, heating, and cooling unmet hours.
    """
    timestep_duration_hr = 1 / steps_per_hour
    num_rows = len(df)
    
    # Initialize boolean arrays for horizontal tracking (False for every timestep)
    building_unmet_heating = np.zeros(num_rows, dtype=bool)
    building_unmet_cooling = np.zeros(num_rows, dtype=bool)
    
    # 1. Map the core occupancy vector state
    # Finds your explicit schedule column; defaults to True (occupied) if missing to avoid under-reporting
    occ_col = [c for c in df.columns if "OCCUPANCY:Schedule Value" in c]
    is_occupied_timestep = (df[occ_col[0]] > 0.0).values if occ_col else np.ones(num_rows, dtype=bool)
    
    # 2. Evaluate zone comfort row-by-row (vectorized across each zone column)
    for zone in zone_names:
        temp_col = f"{zone}:Zone Mean Air Temperature [C](TimeStep)"
        htg_sp_col = f"{zone}:Zone Thermostat Heating Setpoint Temperature [C](TimeStep)"
        clg_sp_col = f"{zone}:Zone Thermostat Cooling Setpoint Temperature [C](TimeStep)"
        
        if temp_col in df.columns and htg_sp_col in df.columns and clg_sp_col in df.columns:
            # Zone heating unmet condition (Temp drops below setpoint - tolerance)
            zone_unmet_heating = (df[temp_col] < (df[htg_sp_col] - throttling_range)) & (df[htg_sp_col] > 0.0)
            
            # Zone cooling unmet condition (Temp rises above setpoint + tolerance)
            zone_unmet_cooling = (df[temp_col] > (df[clg_sp_col] + throttling_range)) & (df[clg_sp_col] > 0.0)
            
            # ASHRAE 90.1 Any-Zone Principle: bitwise OR combines states horizontally across zones
            building_unmet_heating = building_unmet_heating | zone_unmet_heating
            building_unmet_cooling = building_unmet_cooling | zone_unmet_cooling

    # 3. Combine boundaries into building-level timestep profiles
    building_unmet_total = building_unmet_heating | building_unmet_cooling
    
    # Mask the master total profile with the occupancy schedule state for occupied tracking
    building_unmet_occupied = building_unmet_total & is_occupied_timestep

    # 4. Sum true occurrences and scale by the timestep duration weight
    manual_metrics = {
        "manual_total_unmet_hours": float(building_unmet_total.sum() * timestep_duration_hr),
        "manual_total_occupied_unmet_hours": float(building_unmet_occupied.sum() * timestep_duration_hr),
        "manual_heating_unmet_hours": float(building_unmet_heating.sum() * timestep_duration_hr),
        "manual_cooling_unmet_hours": float(building_unmet_cooling.sum() * timestep_duration_hr)
    }
    
    return manual_metrics

def extract_yearly_metrics(output_dir):
    """
    Parses eplusout.csv from a specific simulation output folder to compile
    the 5 core annual metrics needed for the surrogate training dataset,
    along with an isolated heating loop breakdown by individual zones.
    """
    csv_path = os.path.join(output_dir, 'eplusout.csv')
    
    # Initialize default structure with 0.0 values as fallbacks for crashes
    results = {
        "annual_cooling_coil_energy_gj": 0.0,
        "annual_heating_total_energy_gj": 0.0,
        "annual_heating_coil_only_gj": 0.0,
        "annual_radiant_panels_only_gj": 0.0,
        "annual_fault_radiant_heat_gj": 0.0,
        "annual_fan_electricity_gj": 0.0,
        "total_unmet_hours": 0.0,
        "total_occupied_unmet_hours": 0.0,
        "zone_radiant_breakdown_gj": {}  # Stores individual zone baseboard outputs
    }
    
    if not os.path.exists(csv_path):
        print(f"Warning: {csv_path} not found. Returning fallback dictionary.")
        return results

    try:
        # Load data and clean column names
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        
        # --- 1. Cooling Coil Energy ---
        clg_cols = [c for c in df.columns if "Cooling Coil Total Cooling Energy" in c]
        if clg_cols:
            results["annual_cooling_coil_energy_gj"] = df[clg_cols].sum().sum() / 1e9

        # --- 2. Central AHU Heating Coil Energy ---
        htg_coil_cols = [c for c in df.columns if "Heating Coil Heating Energy" in c]
        if htg_coil_cols:
            results["annual_heating_coil_only_gj"] = df[htg_coil_cols].sum().sum() / 1e9
            
        # --- 3. Individual and Total Zone Radiant Panels ---
        radiant_cols = [c for c in df.columns if "Baseboard Total Heating Energy" in c]
        total_radiant_j = 0.0
        
        for col in radiant_cols:
            # Extract zone name prefix (e.g., "SOUTHWEST BASEBOARD HEAT" -> "SOUTHWEST")
            zone_key = col.split(" BASEBOARD HEAT")[0]
            zone_energy_j = df[col].sum()
            zone_energy_gj = zone_energy_j / 1e9
            
            # Record individual zone metric
            results["zone_radiant_breakdown_gj"][f"radiant_{zone_key.lower()}_gj"] = zone_energy_gj
            total_radiant_j += zone_energy_j

        results["annual_radiant_panels_only_gj"] = total_radiant_j / 1e9

        # --- 3b. Parasitic Fault Heating Gains (OtherEquipment / Radiant Fault Injection) ---
        oe_energy_cols = [c for c in df.columns if "Zone Other Equipment Total Heating Energy" in c or "Other Equipment Total Heating Energy" in c]
        total_fault_heat_j = 0.0
        for col in oe_energy_cols:
            zone_key = col.split(":")[0].strip()
            col_energy_j = df[col].sum()
            if col_energy_j > 0:
                results["zone_radiant_breakdown_gj"][f"fault_gain_{zone_key.lower()}_gj"] = col_energy_j / 1e9
                total_fault_heat_j += col_energy_j

        if not oe_energy_cols:
            oe_rate_cols = [c for c in df.columns if "Zone Other Equipment Total Heating Rate" in c]
            if oe_rate_cols:
                # 15-minute timestep = 900 seconds
                for col in oe_rate_cols:
                    zone_key = col.split(":")[0].strip()
                    col_energy_j = (df[col] * 900.0).sum()
                    if col_energy_j > 0:
                        results["zone_radiant_breakdown_gj"][f"fault_gain_{zone_key.lower()}_gj"] = col_energy_j / 1e9
                        total_fault_heat_j += col_energy_j

        results["annual_fault_radiant_heat_gj"] = total_fault_heat_j / 1e9
        results["annual_heating_total_energy_gj"] = (
            results["annual_heating_coil_only_gj"] + 
            results["annual_radiant_panels_only_gj"] + 
            results["annual_fault_radiant_heat_gj"]
        )

        # --- 4. Fan Electricity Consumption ---
        fan_cols = [c for c in df.columns if "Fan Electricity Energy" in c]
        if fan_cols:
            results["annual_fan_electricity_gj"] = df[fan_cols].sum().sum() / 1e9

        # --- 5. Unmet Hours (Total vs Occupied) ---
        # 1. Dynamically extract all unique zone prefixes from the temperature columns
        temp_cols = [c for c in df.columns if "Zone Mean Air Temperature" in c]
        my_zones = [col.split(":")[0] for col in temp_cols]
        
        # 2. Invoke the manual tracking function with a 0.5°C throttling range and 15-min steps
        manual_comfort = calculate_unmet_hours(
            df=df, 
            zone_names=my_zones, 
            throttling_range=0.5, 
            steps_per_hour=4
        )
        
        # 3. Map the output keys directly into your surrogate dataset structure
        results["total_unmet_hours"] = manual_comfort["manual_total_unmet_hours"]
        results["total_occupied_unmet_hours"] = manual_comfort["manual_total_occupied_unmet_hours"]

        del df
        gc.collect()

    except Exception as e:
        print(f"Error parsing yearly metrics in {output_dir}: {e}")

    return results


# ----------------------------------------------------------------------
# 2. TIME-SERIES VISUALIZATION FOR FAULT VALIDATION & VERIFICATION
# ----------------------------------------------------------------------

def plot_single_simulation_validation(output_dir, start_row=0, end_row=None):
    """
    Plots a comprehensive full-year engineering dashboard to verify that faults 
    are manipulating loops as intended. Includes sub-plots for temperatures, 
    flows, energy transfers (MJ), and a final annual total bar chart.
    """
    csv_path = os.path.join(output_dir, 'eplusout.csv')
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} does not exist. Cannot plot validation charts.")
        return

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    
    # Slice logic - default to full data length if none provided
    if end_row is None:
        end_row = len(df)
    df_slice = df.iloc[start_row:end_row].copy()
    
    # Map explicit datetime axis over the run period for clean calendar ticks
    time_axis = pd.date_range(start="2026-01-01 00:00:00", periods=len(df_slice), freq="h")

    # Initialize a 3x2 grid layout (5 charts total, 1 blank space)
    fig, axs = plt.subplots(3, 2, figsize=(18, 14), sharex=False)
    fig.suptitle(f"Fault Implementation Validation Profile: {os.path.basename(output_dir)}", fontsize=18, fontweight='bold')

    # --- Plot 1: Zone Temperatures ---
    zone_temp_cols = [c for c in df_slice.columns if "Zone Mean Air Temperature" in c]
    for col in zone_temp_cols:
        short_name = col.split(":")[0]
        axs[0, 0].plot(time_axis, df_slice[col], label=short_name, alpha=0.5, linewidth=0.8)
    axs[0, 0].set_title("Zone Temperature Tracking Profiles", fontweight='bold')
    axs[0, 0].set_ylabel("Temperature (°C)")
    axs[0, 0].grid(True, linestyle="--", alpha=0.5)
    axs[0, 0].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    
    # --- Plot 2: AHU Air Loop Temperatures & SAT Setpoint ---
    # Clean string mapping for air node columns
    oat_col = [c for c in df_slice.columns if "Site Outdoor Air Drybulb Temperature" in c]
    rat_col = [c for c in df_slice.columns if "AHU1 RETURN FAN OUTLET:System Node Temperature" in c]
    mat_col = [c for c in df_slice.columns if "AHU1 MIXED AIR OUTLET:System Node Temperature" in c]
    sat_col = [c for c in df_slice.columns if "AHU1 SUPPLY FAN OUTLET:System Node Temperature" in c]
    sat_sp_col = [c for c in df_slice.columns if "AHU1 COOLING COIL OUTLET:System Node Setpoint Temperature" in c]

    if oat_col: axs[0, 1].plot(time_axis, df_slice[oat_col[0]], label="OAT", alpha=0.6, linewidth=0.8)
    if rat_col: axs[0, 1].plot(time_axis, df_slice[rat_col[0]], label="RAT", alpha=0.8, linewidth=1.0)
    if mat_col: axs[0, 1].plot(time_axis, df_slice[mat_col[0]], label="MAT", alpha=0.8, linewidth=1.0)
    if sat_col: axs[0, 1].plot(time_axis, df_slice[sat_col[0]], label="SAT", color="red", linewidth=1.2)
    if sat_sp_col: axs[0, 1].plot(time_axis, df_slice[sat_sp_col[0]], label="SAT Setpoint", color="black", linestyle="--", linewidth=1.5)
    
    axs[0, 1].set_title("Central AHU Loop & Setpoint Temperatures", fontweight='bold')
    axs[0, 1].set_ylabel("Temperature (°C)")
    axs[0, 1].grid(True, linestyle="--", alpha=0.5)
    axs[0, 1].legend(loc="upper right", fontsize=9)
    axs[0, 1].xaxis.set_major_formatter(mdates.DateFormatter('%b'))

    # --- Plot 3: Component Energy Transfers (Time Series in MJ) ---
    cc_energy_cols = [c for c in df_slice.columns if "Cooling Coil Total Cooling Energy" in c]
    hc_energy_cols = [c for c in df_slice.columns if "Heating Coil Heating Energy" in c]
    rad_energy_cols = [c for c in df_slice.columns if "Baseboard Total Heating Energy" in c]
    fan_energy_cols = [c for c in df_slice.columns if "Fan Electricity Energy" in c]

    # Compute continuous vectors in Megajoules (MJ)
    cc_mj = df_slice[cc_energy_cols].sum(axis=1) / 1e6 if cc_energy_cols else pd.Series(0, index=df_slice.index)
    hc_mj = df_slice[hc_energy_cols].sum(axis=1) / 1e6 if hc_energy_cols else pd.Series(0, index=df_slice.index)
    rad_mj = df_slice[rad_energy_cols].sum(axis=1) / 1e6 if rad_energy_cols else pd.Series(0, index=df_slice.index)
    fan_mj = df_slice[fan_energy_cols].sum(axis=1) / 1e6 if fan_energy_cols else pd.Series(0, index=df_slice.index)
    
    # Combined terms matching your target outputs
    total_heating_mj = hc_mj + rad_mj

    axs[1, 0].plot(time_axis, cc_mj, label="Cooling Coil Transfer", color="blue", alpha=0.7)
    axs[1, 0].plot(time_axis, total_heating_mj, label="Total Heating (Coil + Radiant)", color="red", alpha=0.7)
    axs[1, 0].plot(time_axis, fan_mj, label="Fan Electricity use", color="green", alpha=0.7)
    
    axs[1, 0].set_title("Operational Energy Transfers per Timestep", fontweight='bold')
    axs[1, 0].set_ylabel("Energy (MJ / timestep)")
    axs[1, 0].grid(True, linestyle="--", alpha=0.5)
    axs[1, 0].legend(loc="upper right")
    axs[1, 0].xaxis.set_major_formatter(mdates.DateFormatter('%b'))

    # --- Plot 4: Airflow Volumes ---
    supply_flow = [c for c in df_slice.columns if "AHU1 SUPPLY FAN OUTLET:System Node Standard Density Volume Flow Rate" in c]
    outdoor_flow = [c for c in df_slice.columns if "AHU1 OUTSIDE AIR INLET:System Node Standard Density Volume Flow Rate" in c]
    
    if supply_flow: axs[1, 1].plot(time_axis, df_slice[supply_flow[0]], label="Supply Airflow", color="cyan", alpha=0.8)
    if outdoor_flow: axs[1, 1].plot(time_axis, df_slice[outdoor_flow[0]], label="Outdoor Airflow", color="orange", alpha=0.8)
    
    axs[1, 1].set_title("Air Loop Volumetric Flow Delivery", fontweight='bold')
    axs[1, 1].set_ylabel("Flow Rate (m³/s)")
    axs[1, 1].grid(True, linestyle="--", alpha=0.5)
    axs[1, 1].legend(loc="upper right")
    axs[1, 1].xaxis.set_major_formatter(mdates.DateFormatter('%b'))

    # --- Plot 5: Annual Cumulative Totals (Bar Chart) ---
    annual_totals = {
        "Cooling Coil": cc_mj.sum(),
        "Total Heating": total_heating_mj.sum(),
        "Fan Electric": fan_mj.sum()
    }
    
    bars = axs[2, 0].bar(annual_totals.keys(), annual_totals.values(), color=['blue', 'red', 'green'], alpha=0.8, width=0.5)
    axs[2, 0].set_title("Cumulative Yearly Energy Balances", fontweight='bold')
    axs[2, 0].set_ylabel("Total Energy (MJ)")
    axs[2, 0].grid(True, linestyle="--", alpha=0.3, axis='y')
    
    # Add numerical metrics text labels directly above the chart bars
    for bar in bars:
        yval = bar.get_height()
        axs[2, 0].text(bar.get_x() + bar.get_width()/2.0, yval + (yval*0.02), f"{yval:,.1f} MJ", ha='center', va='bottom', fontweight='bold')

    # Eliminate the empty chart slot placeholder (axs[2,1]) from the viewport
    axs[2, 1].axis('off')

    plt.tight_layout()
    
    # Ensure nested target directories are safely compiled before writing the binary PNG data
    os.makedirs(os.path.join(output_dir, "visualizations"), exist_ok=True)
    plot_save_path = os.path.join(output_dir, "visualizations", "fault_validation_profile.png")
    plt.savefig(plot_save_path, dpi=150)
    print(f"Validation chart saved successfully to: {plot_save_path}")
    plt.show()