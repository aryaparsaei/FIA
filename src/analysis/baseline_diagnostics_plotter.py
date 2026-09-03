"""
baseline_diagnostics_plotter.py
Generates comprehensive time-series diagnostic plots for HVAC system baseline analysis:
1. 11-Subplot Stacked Energy Transfers: Central cooling coil, central heating coil, and 9 zone baseboards.
2. 9-Subplot Stacked Zone Temperatures & Setpoints with Unmet Hour annotations.
3. AHU Temperatures Profile (OAT, MAT, SAT, SAT_SP, RAT).
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Set clean aesthetic styling
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#CCCCCC'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['grid.color'] = '#EEEEEE'
plt.rcParams['grid.linestyle'] = '--'
plt.rcParams['grid.alpha'] = 0.7

ZONE_ORDER = [
    'NORTHWEST', 'NORTH', 'NORTHEAST',
    'WEST', 'CORE', 'EAST',
    'SOUTHWEST', 'SOUTH', 'SOUTHEAST'
]

ZONE_COLORS = {
    'NORTHWEST': '#1f77b4', 'NORTH': '#aec7e8', 'NORTHEAST': '#2ca02c',
    'WEST': '#ff7f0e', 'CORE': '#9467bd', 'EAST': '#8c564b',
    'SOUTHWEST': '#d62728', 'SOUTH': '#e377c2', 'SOUTHEAST': '#bcbd22'
}


def load_and_clean_simulation_csv(csv_path: str) -> pd.DataFrame:
    """Loads simulation eplusout.csv, trims column names, and synthesizes continuous datetime index."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    # Create synthesized hourly datetime index for 8760 hours (or 15-min intervals)
    num_rows = len(df)
    freq = '15min' if num_rows > 10000 else '1h'
    time_index = pd.date_range(start='2026-01-01 00:00:00', periods=num_rows, freq=freq)
    df['DateTime'] = time_index
    return df


def plot_energy_transfers_stacked(df: pd.DataFrame, output_file: str, title_suffix: str = ""):
    """
    Generates an 11-stacked time-series plot:
    1. Central Cooling Coil Energy Transfer
    2. Central Heating Coil Energy Transfer
    3-11. 9 Zone Baseboard Energy Transfers
    All subplots share the X-axis and display annual total energy in GJ.
    Master title includes total cooling and total combined heating in parentheses.
    """
    time = df['DateTime']
    
    # 1. Central Cooling Coil Energy Transfer (J -> GJ)
    clg_col = [c for c in df.columns if 'COOLING COIL:Cooling Coil Total Cooling Energy' in c or 'CoolingCoils:EnergyTransfer' in c]
    clg_series_gj = (df[clg_col[0]] * 1e-9) if clg_col else pd.Series(0, index=df.index)
    total_clg_gj = clg_series_gj.sum()

    # 2. Central Heating Coil Energy Transfer (J -> GJ)
    htg_coil_col = [c for c in df.columns if 'HEATING COIL:Heating Coil Heating Energy' in c or 'HeatingCoils:EnergyTransfer' in c]
    htg_coil_series_gj = (df[htg_coil_col[0]] * 1e-9) if htg_coil_col else pd.Series(0, index=df.index)
    total_htg_coil_gj = htg_coil_series_gj.sum()

    # 3-11. Zone Baseboard Energy Transfers
    bb_series_dict = {}
    total_bb_gj = 0.0
    for z in ZONE_ORDER:
        col = [c for c in df.columns if f'{z} BASEBOARD HEAT:Baseboard Total Heating Energy' in c or f'Heating:EnergyTransfer:Zone:{z}' in c]
        if col:
            s = df[col[0]] * 1e-9
        else:
            s = pd.Series(0, index=df.index)
        bb_series_dict[z] = s
        total_bb_gj += s.sum()

    total_combined_htg_gj = total_htg_coil_gj + total_bb_gj

    # Create 11-row stacked figure
    fig, axes = plt.subplots(nrows=11, ncols=1, figsize=(16, 22), sharex=True)
    fig.subplots_adjust(hspace=0.28, top=0.94, bottom=0.04, left=0.07, right=0.96)

    master_title = (
        f"HVAC System & Zone Energy Transfers Throughout the Year\n"
        f"(Total Cooling Energy Transfer: {total_clg_gj:.2f} GJ | Total Combined Heating Energy Transfer: {total_combined_htg_gj:.2f} GJ)"
    )
    if title_suffix:
        master_title += f" - {title_suffix}"
    fig.suptitle(master_title, fontsize=15, fontweight='bold', y=0.98)

    # Subplot 1: Central Cooling Coil
    ax0 = axes[0]
    ax0.plot(time, clg_series_gj * 1000, color='#0284c7', linewidth=0.9, alpha=0.9, label='Cooling Coil (MJ/step)')
    ax0.fill_between(time, 0, clg_series_gj * 1000, color='#0284c7', alpha=0.25)
    ax0.set_title(f"AHU Central Cooling Coil Energy Transfer  |  Annual Total: {total_clg_gj:.2f} GJ", fontsize=11, fontweight='bold', loc='left', color='#0369a1')
    ax0.set_ylabel("Energy [MJ]", fontsize=9)
    ax0.grid(True)

    # Subplot 2: Central Heating Coil
    ax1 = axes[1]
    ax1.plot(time, htg_coil_series_gj * 1000, color='#dc2626', linewidth=0.9, alpha=0.9, label='Heating Coil (MJ/step)')
    ax1.fill_between(time, 0, htg_coil_series_gj * 1000, color='#dc2626', alpha=0.25)
    ax1.set_title(f"AHU Central Heating Coil Energy Transfer  |  Annual Total: {total_htg_coil_gj:.2f} GJ", fontsize=11, fontweight='bold', loc='left', color='#b91c1c')
    ax1.set_ylabel("Energy [MJ]", fontsize=9)
    ax1.grid(True)

    # Subplots 3-11: 9 Zone Baseboards
    for idx, z in enumerate(ZONE_ORDER):
        ax = axes[idx + 2]
        s_gj = bb_series_dict[z]
        ann_gj = s_gj.sum()
        color = ZONE_COLORS.get(z, '#4b5563')
        ax.plot(time, s_gj * 1000, color=color, linewidth=0.85, alpha=0.9)
        ax.fill_between(time, 0, s_gj * 1000, color=color, alpha=0.25)
        ax.set_title(f"Zone {z} Baseboard Heating Energy  |  Annual Total: {ann_gj:.2f} GJ", fontsize=10, fontweight='bold', loc='left', color='#374151')
        ax.set_ylabel("Energy [MJ]", fontsize=9)
        ax.grid(True)

    # Format X Axis
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].set_xlabel("Date (Month of Simulation Year)", fontsize=11, fontweight='bold')

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SUCCESS] Stacked energy transfers figure saved: {output_file}")


def plot_zone_temperatures_stacked(df: pd.DataFrame, output_file: str, title_suffix: str = ""):
    """
    Generates a 9-stacked time-series plot for all 9 zones:
    Zone Mean Air Temperature, Cooling Setpoint, and Heating Setpoint with Unmet Hours annotated.
    """
    time = df['DateTime']
    occ_col = [c for c in df.columns if 'OCCUPANCY' in c.upper()]
    is_occ = (df[occ_col[0]] > 0.0) if occ_col else pd.Series(True, index=df.index)

    fig, axes = plt.subplots(nrows=9, ncols=1, figsize=(16, 20), sharex=True)
    fig.subplots_adjust(hspace=0.32, top=0.94, bottom=0.04, left=0.07, right=0.96)

    master_title = "Zone Mean Air Temperatures vs Operating Setpoints Throughout the Year"
    if title_suffix:
        master_title += f" - {title_suffix}"
    fig.suptitle(master_title, fontsize=15, fontweight='bold', y=0.98)

    for idx, z in enumerate(ZONE_ORDER):
        ax = axes[idx]
        t_col = f'{z}:Zone Mean Air Temperature [C](TimeStep)'
        csp_col = f'{z}:Zone Thermostat Cooling Setpoint Temperature [C](TimeStep)'
        hsp_col = f'{z}:Zone Thermostat Heating Setpoint Temperature [C](TimeStep)'

        if t_col in df.columns and csp_col in df.columns and hsp_col in df.columns:
            temp = df[t_col]
            csp = df[csp_col]
            hsp = df[hsp_col]

            # Calculate occupied unmet hours (0.5C threshold)
            clg_unmet = ((temp > (csp + 0.5)) & is_occ).sum() * 0.25
            htg_unmet = ((temp < (hsp - 0.5)) & is_occ).sum() * 0.25
            tot_unmet = clg_unmet + htg_unmet

            # Plot setpoints band
            ax.fill_between(time, hsp, csp, color='#e0f2fe', alpha=0.4, label='Comfort Deadband')
            ax.plot(time, csp, color='#0284c7', linestyle='--', linewidth=0.8, alpha=0.7, label='Cooling SP')
            ax.plot(time, hsp, color='#dc2626', linestyle='--', linewidth=0.8, alpha=0.7, label='Heating SP')
            ax.plot(time, temp, color='#1e293b', linewidth=0.8, alpha=0.85, label='Zone Air Temp')

            ax.set_ylim(14.0, 30.0)
            ax.set_title(
                f"Zone {z}  |  Occupied Unmet Hours: {tot_unmet:.1f} h (Cooling: {clg_unmet:.1f} h, Heating: {htg_unmet:.1f} h)",
                fontsize=10, fontweight='bold', loc='left', color='#0f172a'
            )
            ax.set_ylabel("Temp [°C]", fontsize=9)
            ax.grid(True)

            if idx == 0:
                ax.legend(loc='upper right', ncol=4, fontsize=8, framealpha=0.9)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].set_xlabel("Date (Month of Simulation Year)", fontsize=11, fontweight='bold')

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SUCCESS] Stacked zone temperatures figure saved: {output_file}")


def plot_ahu_temperatures(df: pd.DataFrame, output_file: str, title_suffix: str = ""):
    """
    Generates a single comprehensive time-series plot showing AHU air stream temperatures:
    - Outdoor Air Temperature (OAT)
    - Mixed Air Temperature (MAT)
    - Supply Air Temperature (SAT)
    - Cooling Coil (Supply) Air Temperature Setpoint (SAT_SP)
    - Return Air Temperature (RAT)
    """
    time = df['DateTime']

    oat_col = [c for c in df.columns if 'OUTSIDE AIR INLET:System Node Temperature' in c]
    mat_col = [c for c in df.columns if 'MIXED AIR OUTLET:System Node Temperature' in c]
    sat_col = [c for c in df.columns if 'SUPPLY FAN OUTLET:System Node Temperature' in c or 'COOLING COIL OUTLET:System Node Temperature' in c]
    sat_sp_col = [c for c in df.columns if 'COOLING COIL OUTLET:System Node Setpoint Temperature' in c or 'SUPPLY FAN OUTLET:System Node Setpoint Temperature' in c]
    rat_col = [c for c in df.columns if 'RETURN FAN OUTLET:System Node Temperature' in c]

    fig, ax = plt.subplots(figsize=(16, 8))

    if oat_col:
        ax.plot(time, df[oat_col[0]], color='#64748b', linewidth=0.75, alpha=0.6, label='Outdoor Air Temp (OAT)')
    if rat_col:
        ax.plot(time, df[rat_col[0]], color='#d97706', linewidth=0.85, alpha=0.75, label='Return Air Temp (RAT)')
    if mat_col:
        ax.plot(time, df[mat_col[0]], color='#10b981', linewidth=0.85, alpha=0.75, label='Mixed Air Temp (MAT)')
    if sat_col:
        ax.plot(time, df[sat_col[0]], color='#2563eb', linewidth=1.0, alpha=0.9, label='Supply Air Temp (SAT)')
    if sat_sp_col:
        ax.plot(time, df[sat_sp_col[0]], color='#dc2626', linestyle='--', linewidth=1.2, alpha=0.95, label='Supply Air Temp Setpoint (SAT_SP)')

    title = "Central AHU Air Stream Temperatures and Supply Air Temperature Reset Throughout the Year"
    if title_suffix:
        title += f" - {title_suffix}"
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_ylabel("Temperature [°C]", fontsize=11, fontweight='bold')
    ax.set_xlabel("Date (Month of Simulation Year)", fontsize=11, fontweight='bold')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.grid(True)
    ax.legend(loc='upper right', ncol=3, fontsize=10, framealpha=0.95, edgecolor='#cbd5e1')

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[SUCCESS] AHU temperatures figure saved: {output_file}")


def generate_all_diagnostic_plots(sim_output_dir: str, output_dir: str = "visualizations/single_baseline_diagnostics", title_suffix: str = ""):
    """Generates all 3 diagnostic figures for a given simulation output directory."""
    csv_path = os.path.join(sim_output_dir, 'eplusout.csv') if os.path.isdir(sim_output_dir) else sim_output_dir
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Simulation CSV not found at: {csv_path}")

    print(f"\n[DIAGNOSTICS] Loading simulation data from: {csv_path}")
    df = load_and_clean_simulation_csv(csv_path)

    os.makedirs(output_dir, exist_ok=True)
    p1 = os.path.join(output_dir, "01_energy_transfers_stacked_11.png")
    p2 = os.path.join(output_dir, "02_zone_temperatures_setpoints_stacked_9.png")
    p3 = os.path.join(output_dir, "03_ahu_air_temperatures_profile.png")

    plot_energy_transfers_stacked(df, p1, title_suffix=title_suffix)
    plot_zone_temperatures_stacked(df, p2, title_suffix=title_suffix)
    plot_ahu_temperatures(df, p3, title_suffix=title_suffix)

    print(f"[COMPLETE] All 3 diagnostic figures saved to: {output_dir}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Single Baseline Diagnostic Plots for HVAC Simulation")
    parser.add_argument("-i", "--input-dir", type=str, default="output/diag_updated_g36",
                        help="Path to simulation output directory containing eplusout.csv (default: output/diag_updated_g36)")
    parser.add_argument("-o", "--output-dir", type=str, default="visualizations/single_baseline_diagnostics",
                        help="Target directory for PNG figures (default: visualizations/single_baseline_diagnostics)")
    parser.add_argument("-t", "--title-suffix", type=str, default="Ottawa Sized Baseline (G36 Optimized)",
                        help="Optional title suffix for figures")

    args = parser.parse_args()
    generate_all_diagnostic_plots(
        sim_output_dir=args.input_dir,
        output_dir=args.output_dir,
        title_suffix=args.title_suffix
    )
