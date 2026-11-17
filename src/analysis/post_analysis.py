"""
post_analysis.py
Unified Post-Processing & Publication Visualization Suite for the HVAC Fault
Impact Analysis (FIA) & Adaptive Conformal Surrogate Modelling Framework.

Provides:
1. Annual simulation metric extraction (`extract_yearly_metrics`, `calculate_unmet_hours`)
   required by the simulation runner and dataset generator.
2. Single-Simulation Engineering & Paper Visualizations:
   - Fig 3 (`plot_fig3_g36_verification`): 4-pane operational verification of ASHRAE
     Guideline 36 (G36) sequences with parametric date/time window control per pane or shared:
       (a) System air loop temperatures (RAT, SAT, SAT SP, MAT, OAT)
       (b) All 9 zone air temperatures vs. heating/cooling setpoints (HSP/CSP)
       (c) Volume flow fractions & economizer operating regions (OA/SA flow fraction)
       (d) Fan state vs. critical (maximum) zone temperature showing night setup mode
           activation outside operating hours and regular operation during occupied hours.
   - Supplementary Single-Fault Injection Validation (`plot_single_fault_validation`,
     `plot_single_simulation_validation`): Time-series and annual energy/comfort impact
     comparisons between a single fault injection and the 15m x 15m fault-free baseline.
3. Multi-Archetype Dataset & Surrogate Prediction Paper Visualizations:
   - Fig 4 (`plot_fig4_single_fault_heatmap`): Heatmap summary of single-fault impacts
     across the four target metrics relative to the baseline.
   - Fig 6 (`plot_fig6_conformal_parity`): 1:1 Parity plots (2x2 grid) depicting point
     predictions and calibrated 90% Inductive Conformal Prediction (ICP) intervals.
   - Fig 7 (`plot_fig7_picp_mpiw_categories`): Empirical coverage (PICP) and interval
     sharpness (MPIW) comparison across individual fault categories.
   - Fig 8 (`plot_fig8_interaction_map`): Interaction index map showing compounding
     (synergistic amplification) and masking (antagonistic) behaviors across system-zone
     fault pairings (14 x 4 aggregated and 14 x 16 canonical zone orientation views).
   - Fig 9 (`plot_fig9_shap_beeswarm`): SHAP summary beeswarm plots (2x2 grid and
     individual panels) for global feature importance across energy and comfort targets.

Note on Publication Styling:
- By default (`include_titles=False`), figures are generated WITHOUT top figure titles or
  subplot titles so they can be dropped directly into journal manuscripts where captions
  and sub-captions are handled in the text. Clean panel identifiers `(a)`, `(b)`, `(c)`, `(d)`
  are placed discreetly in the upper-left corner of each subplot.
"""

import os
import sys
import gc
import json
import argparse
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import seaborn as sns

try:
    import shap
    SHAP_AVAILABLE = True
except (ImportError, Exception):
    shap = None  # type: ignore
    SHAP_AVAILABLE = False

# Ensure project root is on sys.path for direct CLI execution
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ----------------------------------------------------------------------
# DEFAULT PATHS & CONSTANTS
# ----------------------------------------------------------------------
DEFAULT_BASELINE_CSV = os.path.join('output', 'baseline_default', 'eplusout.csv')
DEFAULT_IDF_PATH = os.path.join('models', 'building', '9_zones_API_fixed_V26-1.idf')
DEFAULT_EPW_PATH = os.path.join('models', 'weather', 'CAN_ON_Ottawa.716280_CWEC.epw')
DEFAULT_DATASET_CSV = os.path.join('data', 'multi_archetype_outputs_final.csv')
DEFAULT_MODEL_DIR = os.path.join('models', '20261013_combined_srgts')
DEFAULT_FIGURES_DIR = os.path.join('visualizations', 'paper_figures')

ZONES_9 = [
    'NORTHWEST', 'NORTH', 'NORTHEAST',
    'WEST', 'CORE', 'EAST',
    'SOUTHWEST', 'SOUTH', 'SOUTHEAST'
]

SYSTEM_FAULT_COLS = [
    'leaky_damper', 'stuck_damper',
    'clg_valve_stuck_open', 'clg_valve_stuck_closed',
    'htg_valve_stuck_open', 'htg_valve_stuck_closed',
    'no_eco_clg', 'high_htg_limit_tmp',
    'manual_sat_reset', 'fixed_sat',
    'always_on', 'no_setup',
    'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high'
]

ZONE_FAULT_COLS = [
    'stuck_vav_damper_core', 'leaky_vav_damper_core', 'stuck_closed_radiant_core', 'stuck_open_radiant_core',
    'stuck_vav_damper_south', 'leaky_vav_damper_south', 'stuck_closed_radiant_south', 'stuck_open_radiant_south',
    'stuck_vav_damper_north', 'leaky_vav_damper_north', 'stuck_closed_radiant_north', 'stuck_open_radiant_north',
    'stuck_vav_damper_east', 'leaky_vav_damper_east', 'stuck_closed_radiant_east', 'stuck_open_radiant_east'
]

ZONE_FAULT_GROUPS = {
    'stuck_vav_damper': [
        'stuck_vav_damper_core', 'stuck_vav_damper_south',
        'stuck_vav_damper_north', 'stuck_vav_damper_east'
    ],
    'leaky_vav_damper': [
        'leaky_vav_damper_core', 'leaky_vav_damper_south',
        'leaky_vav_damper_north', 'leaky_vav_damper_east'
    ],
    'stuck_open_radiant': [
        'stuck_open_radiant_core', 'stuck_open_radiant_south',
        'stuck_open_radiant_north', 'stuck_open_radiant_east'
    ],
    'stuck_closed_radiant': [
        'stuck_closed_radiant_core', 'stuck_closed_radiant_south',
        'stuck_closed_radiant_north', 'stuck_closed_radiant_east'
    ]
}

READABLE_NAMES = {
    # Context / Building Features
    'hdd18': 'Heating Degree Days (HDD18)',
    'cdd10': 'Cooling Degree Days (CDD10)',
    'aspect_ratio': 'Building Aspect Ratio',
    'wwr': 'Window-to-Wall Ratio (WWR)',
    'occ_hours': 'Weekly Operating Hours',
    'vintage_tier': 'Envelope Vintage Tier',
    'floor_area_m2': 'Floor Area [m²]',
    'r_val_wall': 'Wall R-Value [m²K/W]',
    'r_val_roof': 'Roof R-Value [m²K/W]',
    'u_val_win': 'Window U-Value [W/m²K]',
    'shgc_win': 'Window SHGC',
    # Central AHU Faults (14)
    'leaky_damper': 'OA Damper Leaky',
    'stuck_damper': 'OA Damper Stuck',
    'clg_valve_stuck_open': 'Clg Coil Valve Stuck Open',
    'clg_valve_stuck_closed': 'Clg Coil Valve Stuck Closed',
    'htg_valve_stuck_open': 'Htg Coil Valve Stuck Open',
    'htg_valve_stuck_closed': 'Htg Coil Valve Stuck Closed',
    'no_eco_clg': 'Economizer Lockout (No Free Clg)',
    'high_htg_limit_tmp': 'High Htg Lockout OAT Limit',
    'manual_sat_reset': 'Inverted / Manual SAT Reset',
    'fixed_sat': 'Fixed Supply Air Temp (SAT)',
    'always_on': 'AHU Fan Always ON (24/7)',
    'no_setup': 'Unoccupied Setup Disabled',
    'unocc_clg_sp_too_low': 'Unocc Clg Setpoint Too Low',
    'unocc_clg_sp_too_high': 'Unocc Clg Setpoint Too High',
    # Aggregated Zone Fault Types (4)
    'stuck_vav_damper': 'Zone VAV Damper Stuck',
    'leaky_vav_damper': 'Zone VAV Damper Leaky',
    'stuck_open_radiant': 'Zone Radiant Valve Stuck Open',
    'stuck_closed_radiant': 'Zone Radiant Valve Stuck Closed',
    # Canonical Zone Faults (16)
    'stuck_vav_damper_core': 'VAV Damper Stuck (Core)',
    'stuck_vav_damper_south': 'VAV Damper Stuck (South)',
    'stuck_vav_damper_north': 'VAV Damper Stuck (North)',
    'stuck_vav_damper_east': 'VAV Damper Stuck (East)',
    'leaky_vav_damper_core': 'VAV Damper Leaky (Core)',
    'leaky_vav_damper_south': 'VAV Damper Leaky (South)',
    'leaky_vav_damper_north': 'VAV Damper Leaky (North)',
    'leaky_vav_damper_east': 'VAV Damper Leaky (East)',
    'stuck_open_radiant_core': 'Radiant Stuck Open (Core)',
    'stuck_open_radiant_south': 'Radiant Stuck Open (South)',
    'stuck_open_radiant_north': 'Radiant Stuck Open (North)',
    'stuck_open_radiant_east': 'Radiant Stuck Open (East)',
    'stuck_closed_radiant_core': 'Radiant Stuck Closed (Core)',
    'stuck_closed_radiant_south': 'Radiant Stuck Closed (South)',
    'stuck_closed_radiant_north': 'Radiant Stuck Closed (North)',
    'stuck_closed_radiant_east': 'Radiant Stuck Closed (East)',
}

TARGET_COLS = [
    'pct_delta_cooling',
    'pct_delta_heating',
    'pct_delta_fan',
    'pct_delta_unmet_hours'
]

TARGET_LABELS = {
    'pct_delta_cooling': 'Cooling Energy Change [%]',
    'pct_delta_heating': 'Heating Energy Change [%]',
    'pct_delta_fan': 'Fan Electricity Change [%]',
    'pct_delta_unmet_hours': 'Unmet Occupied Hours Change [%]'
}

TARGET_SHORT_LABELS = {
    'pct_delta_cooling': 'Cooling Energy\nΔ [%]',
    'pct_delta_heating': 'Heating Energy\nΔ [%]',
    'pct_delta_fan': 'Fan Electricity\nΔ [%]',
    'pct_delta_unmet_hours': 'Unmet Hours\nΔ [%]'
}

PANEL_TAGS = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)', '(g)', '(h)']


def set_publication_style():
    """Configures Matplotlib rcParams for crisp journal-ready typography."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'axes.edgecolor': '#333333',
        'axes.linewidth': 0.85,
        'grid.color': '#CCCCCC',
        'grid.linestyle': ':',
        'grid.linewidth': 0.65,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 4.0,
        'ytick.major.size': 4.0,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42,
        'ps.fonttype': 42
    })


def save_publication_figure(fig, save_dir, basename, formats=('png', 'svg', 'pdf'), dpi=300):
    """Saves a Matplotlib figure in all requested publication formats."""
    os.makedirs(save_dir, exist_ok=True)
    saved_paths = []
    for fmt in formats:
        ext = fmt.lower().lstrip('.')
        out_path = os.path.join(save_dir, f"{basename}.{ext}")
        fig.savefig(out_path, dpi=dpi, bbox_inches='tight', format=ext)
        saved_paths.append(out_path)
    print(f"  [Saved] { saved_paths[0] } (+ {', '.join(formats[1:])})")
    return saved_paths


# ----------------------------------------------------------------------
# 1. ANNUAL METRICS EXTRACTION FOR SURROGATE TRAINING DATASET
# ----------------------------------------------------------------------

def calculate_unmet_hours(df, zone_names, throttling_range=1.1, steps_per_hour=1):
    """
    Manually calculates ASHRAE 90.1 building-level unmet hours for both
    Total and Occupied periods based on raw temperatures, setpoints, and occupancy.
    """
    timestep_duration_hr = 1.0 / steps_per_hour
    num_rows = len(df)

    building_unmet_heating = np.zeros(num_rows, dtype=bool)
    building_unmet_cooling = np.zeros(num_rows, dtype=bool)

    occ_col = [c for c in df.columns if "OCCUPANCY:Schedule Value" in c]
    is_occupied_timestep = (df[occ_col[0]] > 0.0).values if occ_col else np.ones(num_rows, dtype=bool)

    for zone in zone_names:
        temp_col = f"{zone}:Zone Mean Air Temperature [C](TimeStep)"
        htg_sp_col = f"{zone}:Zone Thermostat Heating Setpoint Temperature [C](TimeStep)"
        clg_sp_col = f"{zone}:Zone Thermostat Cooling Setpoint Temperature [C](TimeStep)"

        if temp_col in df.columns and htg_sp_col in df.columns and clg_sp_col in df.columns:
            zone_unmet_heating = (df[temp_col] < (df[htg_sp_col] - throttling_range)) & (df[htg_sp_col] > 0.0)
            zone_unmet_cooling = (df[temp_col] > (df[clg_sp_col] + throttling_range)) & (df[clg_sp_col] > 0.0)

            building_unmet_heating = building_unmet_heating | zone_unmet_heating
            building_unmet_cooling = building_unmet_cooling | zone_unmet_cooling

    building_unmet_total = building_unmet_heating | building_unmet_cooling
    building_unmet_occupied = building_unmet_total & is_occupied_timestep

    return {
        "manual_total_unmet_hours": float(building_unmet_total.sum() * timestep_duration_hr),
        "manual_total_occupied_unmet_hours": float(building_unmet_occupied.sum() * timestep_duration_hr),
        "manual_heating_unmet_hours": float(building_unmet_heating.sum() * timestep_duration_hr),
        "manual_cooling_unmet_hours": float(building_unmet_cooling.sum() * timestep_duration_hr)
    }


def extract_yearly_metrics(output_dir):
    """
    Parses eplusout.csv from a specific simulation output folder to compile
    the core annual metrics needed for the surrogate training dataset,
    along with an isolated heating loop breakdown by individual zones.
    """
    csv_path = output_dir if output_dir.endswith('.csv') else os.path.join(output_dir, 'eplusout.csv')

    results = {
        "annual_cooling_coil_energy_gj": 0.0,
        "annual_heating_total_energy_gj": 0.0,
        "annual_heating_coil_only_gj": 0.0,
        "annual_radiant_panels_only_gj": 0.0,
        "annual_fault_radiant_heat_gj": 0.0,
        "annual_fan_electricity_gj": 0.0,
        "total_unmet_hours": 0.0,
        "total_occupied_unmet_hours": 0.0,
        "zone_radiant_breakdown_gj": {}
    }

    if not os.path.exists(csv_path):
        print(f"Warning: {csv_path} not found. Returning fallback dictionary.")
        return results

    try:
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]

        # 1. Cooling Coil Energy
        clg_cols = [c for c in df.columns if "Cooling Coil Total Cooling Energy" in c]
        if clg_cols:
            results["annual_cooling_coil_energy_gj"] = float(df[clg_cols].sum().sum() / 1e9)

        # 2. Central AHU Heating Coil Energy
        htg_coil_cols = [c for c in df.columns if "Heating Coil Heating Energy" in c]
        if htg_coil_cols:
            results["annual_heating_coil_only_gj"] = float(df[htg_coil_cols].sum().sum() / 1e9)

        # 3. Individual and Total Zone Radiant Panels
        radiant_cols = [c for c in df.columns if "Baseboard Total Heating Energy" in c]
        total_radiant_j = 0.0
        for col in radiant_cols:
            zone_key = col.split(" BASEBOARD HEAT")[0]
            zone_energy_j = float(df[col].sum())
            results["zone_radiant_breakdown_gj"][f"radiant_{zone_key.lower()}_gj"] = zone_energy_j / 1e9
            total_radiant_j += zone_energy_j
        results["annual_radiant_panels_only_gj"] = total_radiant_j / 1e9

        # 3b. Parasitic Fault Heating Gains (OtherEquipment / Radiant Fault Injection)
        oe_energy_cols = [
            c for c in df.columns
            if "Zone Other Equipment Total Heating Energy" in c or "Other Equipment Total Heating Energy" in c
        ]
        total_fault_heat_j = 0.0
        for col in oe_energy_cols:
            zone_key = col.split(":")[0].strip()
            col_energy_j = float(df[col].sum())
            if col_energy_j > 0:
                results["zone_radiant_breakdown_gj"][f"fault_gain_{zone_key.lower()}_gj"] = col_energy_j / 1e9
                total_fault_heat_j += col_energy_j

        if not oe_energy_cols:
            oe_rate_cols = [c for c in df.columns if "Zone Other Equipment Total Heating Rate" in c]
            if oe_rate_cols:
                for col in oe_rate_cols:
                    zone_key = col.split(":")[0].strip()
                    col_energy_j = float((df[col] * 900.0).sum())
                    if col_energy_j > 0:
                        results["zone_radiant_breakdown_gj"][f"fault_gain_{zone_key.lower()}_gj"] = col_energy_j / 1e9
                        total_fault_heat_j += col_energy_j

        results["annual_fault_radiant_heat_gj"] = total_fault_heat_j / 1e9
        results["annual_heating_total_energy_gj"] = (
            results["annual_heating_coil_only_gj"]
            + results["annual_radiant_panels_only_gj"]
            + results["annual_fault_radiant_heat_gj"]
        )

        # 4. Fan Electricity Consumption
        fan_cols = [c for c in df.columns if "Fan Electricity Energy" in c]
        if fan_cols:
            results["annual_fan_electricity_gj"] = float(df[fan_cols].sum().sum() / 1e9)

        # 5. Unmet Hours (Total vs Occupied)
        temp_cols = [c for c in df.columns if "Zone Mean Air Temperature" in c]
        my_zones = [col.split(":")[0] for col in temp_cols]
        manual_comfort = calculate_unmet_hours(
            df=df, zone_names=my_zones, throttling_range=0.5, steps_per_hour=4
        )
        results["total_unmet_hours"] = manual_comfort["manual_total_unmet_hours"]
        results["total_occupied_unmet_hours"] = manual_comfort["manual_total_occupied_unmet_hours"]

        del df
        gc.collect()

    except Exception as e:
        print(f"Error parsing yearly metrics in {output_dir}: {e}")

    return results


# ----------------------------------------------------------------------
# 2. TIME-SERIES PARSING & WINDOW SLICING UTILITIES
# ----------------------------------------------------------------------

def load_simulation_timeseries(csv_or_dir, year=2026):
    """
    Loads an EnergyPlus `eplusout.csv` file, attaches a clean 15-minute (or hourly)
    Timestamp index across the simulation year, and computes derived G36 series:
    - `max_zone_temp`, `min_zone_temp`, `mean_zone_temp`
    - `oa_fraction` (Outdoor Air volume flow / Supply Air volume flow, clipped to [0, 1])
    - `is_night_setup` (Unoccupied period where AHU fan is triggered ON by Mode 5 cooling override)
    """
    csv_path = csv_or_dir if str(csv_or_dir).endswith('.csv') else os.path.join(csv_or_dir, 'eplusout.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Simulation output CSV not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    n_rows = len(df)
    if n_rows >= 35000:
        freq = '15min'
    elif n_rows >= 8700:
        freq = 'h'
    else:
        freq = '15min'

    timestamps = pd.date_range(start=f"{year}-01-01 00:15:00" if freq == '15min' else f"{year}-01-01 01:00:00",
                               periods=n_rows, freq=freq)

    zone_t_cols = [f"{z}:Zone Mean Air Temperature [C](TimeStep)" for z in ZONES_9 if f"{z}:Zone Mean Air Temperature [C](TimeStep)" in df.columns]
    sa_col = 'AHU1 SUPPLY FAN OUTLET:System Node Standard Density Volume Flow Rate [m3/s](TimeStep)'
    oa_col = 'AHU1 OUTSIDE AIR INLET:System Node Standard Density Volume Flow Rate [m3/s](TimeStep)'
    occ_col = 'OCCUPANCY:Schedule Value [](TimeStep)'
    fan_col = 'AHUSCH:Schedule Value [](TimeStep)'

    derived = {'timestamp': timestamps}
    if zone_t_cols:
        derived['max_zone_temp'] = df[zone_t_cols].max(axis=1)
        derived['min_zone_temp'] = df[zone_t_cols].min(axis=1)
        derived['mean_zone_temp'] = df[zone_t_cols].mean(axis=1)

    if sa_col in df.columns and oa_col in df.columns:
        sa_v = df[sa_col].values
        oa_v = df[oa_col].values
        derived['oa_fraction'] = np.where(sa_v > 0.02, np.clip(oa_v / np.maximum(sa_v, 1e-5), 0.0, 1.0), 0.0)
        derived['oa_fraction_pct'] = derived['oa_fraction'] * 100.0

    if occ_col in df.columns and fan_col in df.columns and 'max_zone_temp' in derived:
        occ_v = df[occ_col].values
        fan_v = df[fan_col].values
        max_t_v = derived['max_zone_temp'].values
        # Night Setup (Mode 5): outside occupied hours, fan ON, and zone temperature elevated (>24.5°C, i.e., not morning heating warmup)
        derived['is_night_setup'] = ((occ_v == 0.0) & (fan_v > 0.5) & (max_t_v >= 24.5)).astype(int)
        derived['is_warmup_or_cooldown'] = ((occ_v == 0.0) & (fan_v > 0.5) & (max_t_v < 24.5)).astype(int)

    df = pd.concat([df, pd.DataFrame(derived, index=df.index)], axis=1)
    return df


def slice_by_window(df, window_str=None, year=2026):
    """
    Slices a dataframe with a `timestamp` column using a flexible window string:
    - None or 'year' or 'annual' or 'full': Full year (01-01 to 12-31)
    - 'MM-DD:MM-DD' or 'MM/DD:MM/DD' or 'YYYY-MM-DD:YYYY-MM-DD': Inclusive date range
    - Single date 'MM-DD': Single day (00:00 to 23:59)
    """
    if not window_str or str(window_str).strip().lower() in ('all', 'year', 'annual', 'full', '01-01:12-31'):
        return df.copy(), True

    w = str(window_str).strip().replace('/', '-')
    if ':' in w:
        start_s, end_s = [p.strip() for p in w.split(':', 1)]
    elif ',' in w:
        start_s, end_s = [p.strip() for p in w.split(',', 1)]
    else:
        start_s = end_s = w

    def _parse_dt(s, is_end=False):
        parts = s.split('-')
        if len(parts) == 2:
            dt_str = f"{year}-{int(parts[0]):02d}-{int(parts[1]):02d}"
        else:
            dt_str = s
        if is_end and len(dt_str) <= 10:
            dt_str += " 23:59:59"
        return pd.to_datetime(dt_str)

    t_start = _parse_dt(start_s, is_end=False)
    t_end = _parse_dt(end_s, is_end=True)
    sub = df[(df['timestamp'] >= t_start) & (df['timestamp'] <= t_end)].copy()
    is_full_year = (t_end - t_start).days >= 300
    return sub, is_full_year


def format_time_axis(ax, df_sub, is_full_year, show_xlabel=False):
    """Applies clean calendar formatting to a time-series subplot x-axis."""
    if len(df_sub) == 0:
        return
    span_days = (df_sub['timestamp'].iloc[-1] - df_sub['timestamp'].iloc[0]).total_seconds() / 86400.0
    if is_full_year or span_days > 90:
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        if show_xlabel:
            ax.set_xlabel("Simulation Month", fontsize=11, fontweight='bold')
    elif span_days > 3.5:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, int(span_days // 8))))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
        if show_xlabel:
            ax.set_xlabel("Date", fontsize=11, fontweight='bold')
    else:
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d\n%H:%M'))
        if show_xlabel:
            ax.set_xlabel("Date & Time", fontsize=11, fontweight='bold')


# ----------------------------------------------------------------------
# 3. FIG 3: MULTI-PANE OPERATIONAL VERIFICATION OF G36 SEQUENCES
# ----------------------------------------------------------------------

def plot_fig3_g36_verification(
    csv_path=DEFAULT_BASELINE_CSV,
    save_dir=DEFAULT_FIGURES_DIR,
    window=None,
    window_a='01-01:12-31',
    window_b='05-04:05-11',
    window_c='05-04:05-11',
    window_d='05-31:06-07',
    daily_smooth_annual_a=True,
    include_titles=False,
    basename='Fig3_G36_Operational_Verification',
    formats=('png', 'svg', 'pdf')
):
    """
    Generates Fig 3: 4-pane operational verification of ASHRAE Guideline 36 sequences:
      (a) System air loop temperatures: RAT, SAT, SAT SP, MAT, and OAT.
      (b) Zone temperatures vs. setpoints (all 9 zone temperatures and CSP/HSP comfort deadband).
      (c) Volume flow rates & Outdoor Air fraction (V_oa / V_sa) showing economizer activations.
      (d) Fan state vs. critical (max) zone temperature showing night setup mode activation
          outside operating hours (>27°C trigger, 25°C release) and regular daytime operation.

    Parameters
    ----------
    window : str or None
        If provided (e.g. '05-04:05-11' or 'year'), overrides `window_a..d` so all 4 panes
        share the exact same time window. If None, each pane uses its own `window_a..d`.
    """
    set_publication_style()
    df = load_simulation_timeseries(csv_path)

    if window is not None:
        window_a = window_b = window_c = window_d = window

    sub_a, full_a = slice_by_window(df, window_a)
    sub_b, full_b = slice_by_window(df, window_b)
    sub_c, full_c = slice_by_window(df, window_c)
    sub_d, full_d = slice_by_window(df, window_d)

    share_x = (window_a == window_b == window_c == window_d)
    fig, axes = plt.subplots(4, 1, figsize=(14, 13.5), dpi=300, sharex=share_x)

    # ------------------------------------------------------------------
    # PANE (a): System Temperatures (RAT, SAT, SAT SP, MAT, OAT)
    # ------------------------------------------------------------------
    ax_a = axes[0]
    oat_col = 'Environment:Site Outdoor Air Drybulb Temperature [C](TimeStep)'
    rat_col = 'AHU1 RETURN FAN OUTLET:System Node Temperature [C](TimeStep)'
    mat_col = 'AHU1 MIXED AIR OUTLET:System Node Temperature [C](TimeStep)'
    sat_col = 'AHU1 SUPPLY FAN OUTLET:System Node Temperature [C](TimeStep)'
    sat_sp_col = 'AHU1 SUPPLY FAN OUTLET:System Node Setpoint Temperature [C](TimeStep)'
    fan_col = 'AHUSCH:Schedule Value [](TimeStep)'

    if full_a and daily_smooth_annual_a:
        # For full-year view, filter to active fan hours so unoccupied duct drift doesn't obscure SAT tracking,
        # and plot both 15-min envelope and daytime daily mean for crystal-clear seasonal reset visibility
        occ_mask = sub_a[fan_col] > 0.5
        df_occ = sub_a[occ_mask].copy()
        df_daily = df_occ.set_index('timestamp')[[oat_col, rat_col, mat_col, sat_col, sat_sp_col]].resample('1D').mean().dropna()

        ax_a.plot(sub_a['timestamp'], sub_a[oat_col], color='#7F8C8D', alpha=0.35, linewidth=0.55)
        ax_a.plot(df_daily.index, df_daily[oat_col], color='#566573', linewidth=1.3, label='OAT')
        ax_a.plot(df_daily.index, df_daily[rat_col], color='#E67E22', linewidth=1.4, label='RAT')
        ax_a.plot(df_daily.index, df_daily[mat_col], color='#27AE60', linewidth=1.3, alpha=0.9, label='MAT')
        ax_a.plot(df_daily.index, df_daily[sat_col], color='#2980B9', linewidth=1.5, label='SAT')
        ax_a.plot(df_daily.index, df_daily[sat_sp_col], color='#C0392B', linestyle='--', linewidth=1.6, label='SAT SP (G36 Reset: 12–18°C)')
        # Also show raw occupied SAT_SP min/max envelope lightly
        sp_min = df_occ.set_index('timestamp')[sat_sp_col].resample('1D').min()
        sp_max = df_occ.set_index('timestamp')[sat_sp_col].resample('1D').max()
        ax_a.fill_between(sp_min.index, sp_min.values, sp_max.values, color='#C0392B', alpha=0.14, label='Daily Active SAT SP Range')
    else:
        ax_a.plot(sub_a['timestamp'], sub_a[oat_col], color='#566573', linewidth=1.2, alpha=0.85, label='OAT')
        ax_a.plot(sub_a['timestamp'], sub_a[rat_col], color='#E67E22', linewidth=1.3, label='RAT')
        ax_a.plot(sub_a['timestamp'], sub_a[mat_col], color='#27AE60', linewidth=1.3, label='MAT')
        ax_a.plot(sub_a['timestamp'], sub_a[sat_col], color='#2980B9', linewidth=1.4, label='SAT')
        ax_a.plot(sub_a['timestamp'], sub_a[sat_sp_col], color='#C0392B', linestyle='--', linewidth=1.6, label='SAT SP')

    ax_a.set_ylabel("Air Loop Temp. [°C]", fontsize=11, fontweight='bold')
    ax_a.grid(True)
    ax_a.legend(loc='lower right', ncol=6, fontsize=9.0, framealpha=0.92)
    ax_a.text(0.012, 0.92, "(a)", transform=ax_a.transAxes, fontsize=12, fontweight='bold', va='top',
              bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.85, edgecolor='none'))
    format_time_axis(ax_a, sub_a, full_a, show_xlabel=False)

    # ------------------------------------------------------------------
    # PANE (b): 9 Zone Temperatures vs. Cooling/Heating Setpoints (CSP/HSP)
    # ------------------------------------------------------------------
    ax_b = axes[1]
    zone_palette = sns.color_palette("tab10", 9)
    for idx, z in enumerate(ZONES_9):
        t_col = f"{z}:Zone Mean Air Temperature [C](TimeStep)"
        if t_col in sub_b.columns:
            lw = 1.35 if z in ('CORE', 'SOUTH', 'NORTH') else 0.9
            alpha = 0.9 if z in ('CORE', 'SOUTH', 'NORTH') else 0.6
            ax_b.plot(sub_b['timestamp'], sub_b[t_col], color=zone_palette[idx],
                      linewidth=lw, alpha=alpha, label=z.title())

    hsp_col = 'CORE:Zone Thermostat Heating Setpoint Temperature [C](TimeStep)'
    csp_col = 'CORE:Zone Thermostat Cooling Setpoint Temperature [C](TimeStep)'
    if hsp_col in sub_b.columns and csp_col in sub_b.columns:
        ax_b.step(sub_b['timestamp'], sub_b[csp_col], where='post', color='#C0392B',
                  linestyle='--', linewidth=1.6, label='CSP (24°C Occ / 27°C Unocc)')
        ax_b.step(sub_b['timestamp'], sub_b[hsp_col], where='post', color='#1F618D',
                  linestyle='-.', linewidth=1.6, label='HSP (21°C Occ / 18°C Unocc)')
        ax_b.fill_between(sub_b['timestamp'], sub_b[hsp_col], sub_b[csp_col],
                          color='#EAFAF1', alpha=0.35, step='post')

    ax_b.set_ylabel("Zone Temp. [°C]", fontsize=11, fontweight='bold')
    ax_b.set_ylim(16.5, 29.0)
    ax_b.grid(True)
    ax_b.legend(loc='upper right', ncol=6, fontsize=8.3, framealpha=0.92)
    ax_b.text(0.012, 0.92, "(b)", transform=ax_b.transAxes, fontsize=12, fontweight='bold', va='top',
              bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.85, edgecolor='none'))
    format_time_axis(ax_b, sub_b, full_b, show_xlabel=False)

    # ------------------------------------------------------------------
    # PANE (c): Volume Flow Fractions & Economizer Activations
    # ------------------------------------------------------------------
    ax_c = axes[2]
    sa_flow_col = 'AHU1 SUPPLY FAN OUTLET:System Node Standard Density Volume Flow Rate [m3/s](TimeStep)'
    oa_flow_col = 'AHU1 OUTSIDE AIR INLET:System Node Standard Density Volume Flow Rate [m3/s](TimeStep)'

    max_sa = max(df[sa_flow_col].max(), 1e-4)
    sa_frac = (sub_c[sa_flow_col] / max_sa) * 100.0
    oa_frac_design = (sub_c[oa_flow_col] / max_sa) * 100.0
    oa_ratio_active = sub_c['oa_fraction_pct']

    ax_c.fill_between(sub_c['timestamp'], 0, oa_ratio_active, color='#AED6F1', alpha=0.45,
                      step='post', label='Outdoor Air Fraction ($\\dot{V}_{OA}/\\dot{V}_{SA}$) [%]')
    ax_c.plot(sub_c['timestamp'], oa_ratio_active, color='#1B4F72', linewidth=1.4,
              label='OA / SA Ratio [%]')
    ax_c.plot(sub_c['timestamp'], sa_frac, color='#27AE60', linewidth=1.25, linestyle='-',
              alpha=0.85, label='Supply Fan Flow Fraction ($\\dot{V}_{SA}/\\dot{V}_{SA,\\max}$) [%]')
    ax_c.plot(sub_c['timestamp'], oa_frac_design, color='#D35400', linewidth=1.15, linestyle='--',
              alpha=0.85, label='Abs. OA Flow Fraction ($\\dot{V}_{OA}/\\dot{V}_{SA,\\max}$) [%]')

    ax_c.set_ylabel("Flow Fraction [%]", fontsize=11, fontweight='bold')
    ax_c.set_ylim(-4, 108)
    ax_c.grid(True)
    ax_c.legend(loc='upper right', ncol=4, fontsize=8.5, framealpha=0.92)
    ax_c.text(0.012, 0.92, "(c)", transform=ax_c.transAxes, fontsize=12, fontweight='bold', va='top',
              bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.85, edgecolor='none'))
    format_time_axis(ax_c, sub_c, full_c, show_xlabel=False)

    # ------------------------------------------------------------------
    # PANE (d): Fan State vs. Critical Zone Temperature (Setup Mode Verification)
    # ------------------------------------------------------------------
    ax_d = axes[3]
    ax_d_fan = ax_d.twinx()

    # Plot critical (maximum) zone temperature on left y-axis
    ax_d.plot(sub_d['timestamp'], sub_d['max_zone_temp'], color='#C0392B', linewidth=1.6,
              label='Critical (Max) Zone Temp. [°C]', zorder=4)
    ax_d.axhline(27.0, color='#922B21', linestyle='--', linewidth=1.25,
                 label='Unoccupied Setup Trigger (27.0°C)', zorder=3)
    ax_d.axhline(25.0, color='#E67E22', linestyle=':', linewidth=1.2,
                 label='Setup Hysteresis Release (25.0°C)', zorder=3)
    ax_d.axhline(24.0, color='#2874A6', linestyle='-.', linewidth=1.1, alpha=0.75,
                 label='Occupied Cooling Setpoint (24.0°C)', zorder=3)

    # Highlight Night Setup activation intervals with distinct shaded bands
    setup_active = sub_d['is_night_setup'] > 0
    if setup_active.any():
        ax_d.fill_between(
            sub_d['timestamp'], 18.0, 30.0,
            where=setup_active, color='#F5B7B1', alpha=0.55, step='post',
            label='Mode 5: Night Setup Active (Unoccupied Fan ON)', zorder=1
        )

    # Plot AHU Fan State on right y-axis
    ax_d_fan.step(sub_d['timestamp'], sub_d[fan_col], where='post', color='#2C3E50',
                  linewidth=1.25, alpha=0.85, label='AHU Fan State (0=OFF, 1=ON)')
    ax_d_fan.fill_between(sub_d['timestamp'], 0, sub_d[fan_col], step='post',
                          color='#D5D8DC', alpha=0.30, zorder=0)

    ax_d.set_ylabel("Critical Zone Temp. [°C]", fontsize=11, fontweight='bold', color='#922B21')
    ax_d.set_ylim(19.5, 29.2)
    ax_d_fan.set_ylabel("Fan State [0/1]", fontsize=11, fontweight='bold', color='#2C3E50')
    ax_d_fan.set_ylim(-0.08, 1.35)
    ax_d_fan.set_yticks([0.0, 1.0])
    ax_d_fan.set_yticklabels(['OFF (0)', 'ON (1)'])
    ax_d_fan.grid(False)
    ax_d.grid(True)

    # Combine legends cleanly
    lines_1, labels_1 = ax_d.get_legend_handles_labels()
    lines_2, labels_2 = ax_d_fan.get_legend_handles_labels()
    ax_d.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper right', ncol=3,
                fontsize=8.5, framealpha=0.92)

    ax_d.text(0.012, 0.92, "(d)", transform=ax_d.transAxes, fontsize=12, fontweight='bold', va='top',
              bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.85, edgecolor='none'))
    format_time_axis(ax_d, sub_d, full_d, show_xlabel=True)

    if include_titles:
        fig.suptitle("ASHRAE Guideline 36 Operational Verification: 15m × 15m Baseline Archetype",
                     fontsize=14, fontweight='bold', y=0.995)

    plt.tight_layout()
    saved = save_publication_figure(fig, save_dir, basename, formats=formats)
    plt.close(fig)
    return saved


# ----------------------------------------------------------------------
# 4. FIG 4: HEATMAP SUMMARY OF SINGLE-FAULT IMPACTS ACROSS 4 TARGETS
# ----------------------------------------------------------------------

def plot_fig4_single_fault_heatmap(
    data_path=DEFAULT_DATASET_CSV,
    save_dir=DEFAULT_FIGURES_DIR,
    include_canonical_zones=False,
    include_titles=False,
    basename='Fig4_Single_Fault_Impact_Heatmap',
    formats=('png', 'svg', 'pdf')
):
    """
    Generates Fig 4: Heatmap summary of single-fault impacts across the 4 target metrics
    (`pct_delta_cooling`, `pct_delta_heating`, `pct_delta_fan`, `pct_delta_unmet_hours`)
    relative to the fault-free G36 baseline across all 18 fault types (14 Central System
    faults in Tier 1 + 4 Zone Fault types in Tier 2, or all 30 canonical fault features if
    `include_canonical_zones=True`).

    Uses column-wise symmetrical log normalization (`SymLogNorm`) so extreme coil-stuck-open
    penalties (+971% cooling) and subtle setpoint/damper shifts (-3% to +50%) are both
    legible and color-differentiated, with exact percentage values annotated in every cell.
    """
    set_publication_style()
    df = pd.read_csv(data_path)
    df.columns = [c.strip() for c in df.columns]

    # Ensure pct_delta_unmet_hours is computed relative to each archetype's baseline
    b_map = df[df['scenario_type'] == 'baseline'].set_index('archetype_id')['unmet_occupied_hours']
    df['baseline_unmet_hours'] = df['archetype_id'].map(b_map)
    safe_b = df['baseline_unmet_hours'].replace(0, np.nan)
    df['pct_delta_unmet_hours'] = ((df['delta_unmet_hours'] / safe_b) * 100.0).fillna(0.0)

    t1 = df[df['tier'] == 'Tier 1: Single System']
    t2 = df[df['tier'] == 'Tier 2: Single Zone']

    rows = []
    row_labels = []
    category_tags = []

    # 14 Central System Faults
    sys_cat_map = {
        'leaky_damper': 'Mixing Box', 'stuck_damper': 'Mixing Box',
        'clg_valve_stuck_open': 'Cooling Coil', 'clg_valve_stuck_closed': 'Cooling Coil',
        'htg_valve_stuck_open': 'Heating Coil', 'htg_valve_stuck_closed': 'Heating Coil',
        'no_eco_clg': 'Economizer', 'high_htg_limit_tmp': 'Economizer',
        'manual_sat_reset': 'SAT Reset', 'fixed_sat': 'SAT Reset',
        'always_on': 'Operating Mode', 'no_setup': 'Operating Mode',
        'unocc_clg_sp_too_low': 'Operating Mode', 'unocc_clg_sp_too_high': 'Operating Mode'
    }

    for sf in SYSTEM_FAULT_COLS:
        sub = t1[t1[sf] > 0]
        if len(sub) > 0:
            rows.append([sub[m].mean() for m in TARGET_COLS])
            row_labels.append(READABLE_NAMES.get(sf, sf))
            category_tags.append(f"System: {sys_cat_map.get(sf, 'AHU')}")

    if include_canonical_zones:
        for zf in ZONE_FAULT_COLS:
            sub = t2[t2[zf] > 0]
            if len(sub) > 0:
                rows.append([sub[m].mean() for m in TARGET_COLS])
                row_labels.append(READABLE_NAMES.get(zf, zf))
                category_tags.append("Zone Terminal")
    else:
        for zg_key, z_cols in ZONE_FAULT_GROUPS.items():
            sub = t2[t2[z_cols].sum(axis=1) > 0]
            if len(sub) > 0:
                rows.append([sub[m].mean() for m in TARGET_COLS])
                row_labels.append(READABLE_NAMES.get(zg_key, zg_key))
                category_tags.append("Zone: VAV" if 'vav' in zg_key else "Zone: Radiant")

    mat = pd.DataFrame(rows, index=row_labels, columns=[TARGET_SHORT_LABELS[m] for m in TARGET_COLS])

    fig_h = 9.5 if not include_canonical_zones else 13.5
    fig, ax = plt.subplots(figsize=(10.2, fig_h), dpi=300)

    # Symmetrical log color normalization so both ±5% and +900% are clearly shaded
    norm = mcolors.SymLogNorm(linthresh=10.0, linscale=1.0, vmin=-150.0, vmax=1500.0, base=10)
    cmap = sns.diverging_palette(240, 15, s=85, l=50, as_cmap=True)

    im = ax.imshow(mat.values, cmap=cmap, norm=norm, aspect='auto')

    # Annotate exact values in each cell
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat.iloc[i, j]
            abs_v = abs(val)
            txt_color = 'white' if abs_v > 120.0 else '#1C2833'
            txt = f"{val:+.1f}%"
            ax.text(j, i, txt, ha='center', va='center', color=txt_color,
                    fontsize=9.5, fontweight='bold')

    # Horizontal divider between Central System faults (top 14) and Zone faults (bottom 4)
    ax.axhline(len(SYSTEM_FAULT_COLS) - 0.5, color='#1C2833', linewidth=2.0, linestyle='-')

    ax.set_xticks(np.arange(len(TARGET_COLS)))
    ax.set_xticklabels(mat.columns, fontsize=10.5, fontweight='bold')
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=10.0)
    ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)
    ax.grid(False)

    # Add subsystem group labels on the right margin
    ax_right = ax.twinx()
    ax_right.set_ylim(ax.get_ylim())
    ax_right.set_yticks(np.arange(len(row_labels)))
    ax_right.set_yticklabels(category_tags, fontsize=8.8, color='#566573', fontstyle='italic')
    ax_right.tick_params(axis='y', length=0)
    ax_right.grid(False)

    cbar = fig.colorbar(im, ax=[ax, ax_right], pad=0.22, fraction=0.042)
    cbar.set_label("Mean Relative Change vs. Baseline [%]", fontsize=10.5, fontweight='bold')
    cbar.set_ticks([-100, -50, -10, 0, 10, 50, 100, 500, 1000])
    cbar.set_ticklabels(['-100%', '-50%', '-10%', '0%', '+10%', '+50%', '+100%', '+500%', '+1000%'])

    if include_titles:
        ax.set_title("Single-Fault Relative Impact Summary Across Energy and Comfort Targets",
                     fontsize=13, fontweight='bold', pad=25)

    saved = save_publication_figure(fig, save_dir, basename, formats=formats)
    plt.close(fig)
    return saved


# ----------------------------------------------------------------------
# 5. FIG 6: 1:1 PARITY PLOTS WITH 90% CONFORMAL PREDICTION INTERVALS
# ----------------------------------------------------------------------

def _evaluate_icp_on_holdout(data_path=DEFAULT_DATASET_CSV, model_dir=DEFAULT_MODEL_DIR, confidence_level=0.90):
    """
    Loads the 3-way partitioned holdout test set and evaluates the trained Base + Error Dispersion
    and Magnitude-Proportional ICP models at the specified confidence level.
    """
    from src.ml.surrogate_trainer_adaptive_conformal import (
        load_and_partition_3way,
        calculate_conformal_quantile,
        evaluate_conformal_intervals,
        evaluate_fault_stratified_conformal
    )

    (
        X_train, Y_train, Meta_train,
        X_cal, Y_cal, Meta_cal,
        X_test, Y_test, Meta_test,
        active_features, active_targets
    ) = load_and_partition_3way(csv_path=data_path, test_size=0.20, cal_size=0.20, random_state=42)

    alpha = 1.0 - confidence_level
    epsilon = 1.0
    results = {}
    stratified_dfs = []

    for target in active_targets:
        base_model = joblib.load(os.path.join(model_dir, f"base_model_{target}.joblib"))
        disp_model = joblib.load(os.path.join(model_dir, f"dispersion_model_{target}.joblib"))

        y_cal = Y_cal[target].values
        y_test = Y_test[target].values

        f_cal = base_model.predict(X_cal)
        f_test = base_model.predict(X_test)

        # Magnitude-Proportional ICP
        s_mag_cal = np.abs(y_cal - f_cal) / (np.abs(f_cal) + epsilon)
        q_mag = calculate_conformal_quantile(s_mag_cal, alpha)
        scale_mag_test = np.abs(f_test) + epsilon
        y_low_mag = f_test - q_mag * scale_mag_test
        y_up_mag = f_test + q_mag * scale_mag_test
        metrics_mag = evaluate_conformal_intervals(y_test, f_test, y_low_mag, y_up_mag, confidence_level, epsilon)

        # Error-Dispersion Adaptive ICP
        sigma_cal = np.maximum(disp_model.predict(X_cal), 0.0)
        sigma_test = np.maximum(disp_model.predict(X_test), 0.0)
        s_disp_cal = np.abs(y_cal - f_cal) / (sigma_cal + epsilon)
        q_disp = calculate_conformal_quantile(s_disp_cal, alpha)
        scale_disp_test = sigma_test + epsilon
        y_low_disp = f_test - q_disp * scale_disp_test
        y_up_disp = f_test + q_disp * scale_disp_test
        metrics_disp = evaluate_conformal_intervals(y_test, f_test, y_low_disp, y_up_disp, confidence_level, epsilon)

        results[target] = {
            'base_model': base_model,
            'X_test': X_test,
            'y_true': y_test,
            'y_pred': f_test,
            'dispersion': {
                'y_lower': y_low_disp, 'y_upper': y_up_disp,
                'metrics': metrics_disp, 'q_hat': q_disp
            },
            'magnitude': {
                'y_lower': y_low_mag, 'y_upper': y_up_mag,
                'metrics': metrics_mag, 'q_hat': q_mag
            }
        }

        df_s_mag = evaluate_fault_stratified_conformal(
            y_test, y_low_mag, y_up_mag, f_test, Meta_test['scenario_type'], X_test,
            target, 'Magnitude_Adaptive', threshold_pct=72.0, epsilon=epsilon
        )
        df_s_disp = evaluate_fault_stratified_conformal(
            y_test, y_low_disp, y_up_disp, f_test, Meta_test['scenario_type'], X_test,
            target, 'Dispersion_Adaptive', threshold_pct=72.0, epsilon=epsilon
        )
        stratified_dfs.extend([df_s_mag, df_s_disp])

    strat_df = pd.concat(stratified_dfs, ignore_index=True)
    return results, strat_df, active_features, active_targets


def plot_fig6_conformal_parity(
    data_path=DEFAULT_DATASET_CSV,
    model_dir=DEFAULT_MODEL_DIR,
    save_dir=DEFAULT_FIGURES_DIR,
    confidence_level=0.90,
    method='dispersion',
    include_titles=False,
    basename='Fig6_Conformal_Parity_90pct',
    formats=('png', 'svg', 'pdf'),
    cached_eval=None
):
    """
    Generates Fig 6: 1:1 Parity plots (2x2 grid) depicting point predictions and
    calibrated 90% Inductive Conformal Prediction (ICP) intervals across all 4 target metrics,
    without top figure or subplot titles by default.
    """
    set_publication_style()
    if cached_eval is None:
        results, _, _, active_targets = _evaluate_icp_on_holdout(data_path, model_dir, confidence_level)
    else:
        results, _, _, active_targets = cached_eval

    conf_pct = int(round(confidence_level * 100))
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.5), dpi=300)

    for idx, (ax, target) in enumerate(zip(axes.flat, active_targets)):
        t_res = results[target]
        m_res = t_res[method]
        y_true = t_res['y_true']
        y_pred = t_res['y_pred']
        y_lower = m_res['y_lower']
        y_upper = m_res['y_upper']
        metrics = m_res['metrics']
        label = TARGET_LABELS.get(target, target)

        in_interval = (y_true >= y_lower) & (y_true <= y_upper)
        val_min = min(y_true.min(), y_lower.min(), y_pred.min())
        val_max = max(y_true.max(), y_upper.max(), y_pred.max())
        pad = (val_max - val_min) * 0.055
        plot_min, plot_max = val_min - pad, val_max + pad

        n_pts = len(y_true)
        step = max(1, n_pts // 400)
        idx_sub = np.arange(0, n_pts, step)

        yerr_low = np.maximum(0.0, y_pred[idx_sub] - y_lower[idx_sub])
        yerr_up = np.maximum(0.0, y_upper[idx_sub] - y_pred[idx_sub])

        ax.errorbar(
            y_true[idx_sub], y_pred[idx_sub],
            yerr=[yerr_low, yerr_up],
            fmt='none', ecolor='#7F8C8D', elinewidth=0.8, alpha=0.8, capsize=1.8,
            label=f'{conf_pct}% ICP Interval', zorder=1
        )
        ax.scatter(
            y_true[in_interval], y_pred[in_interval],
            color='#1E8449', alpha=0.92, s=18.0, edgecolors='none',
            label=f'Covered ({metrics["PICP_%"]:.1f}%)', zorder=2
        )
        ax.scatter(
            y_true[~in_interval], y_pred[~in_interval],
            color='#C0392B', marker='x', linewidths=0.95, s=16.0, alpha=0.92,
            label=f'Uncovered ({100.0 - metrics["PICP_%"]:.1f}%)', zorder=3
        )
        ax.plot([plot_min, plot_max], [plot_min, plot_max], color='#2C3E50',
                linestyle='--', linewidth=1.1, label='1:1 Parity Line', zorder=4)

        ax.set_xlim(plot_min, plot_max)
        ax.set_ylim(plot_min, plot_max)

        stats_text = (
            f"{PANEL_TAGS[idx]} {label.split(' [')[0]}\n"
            f"$R^2 = {metrics['R2']:.4f}$  |  MAE $= {metrics['MAE']:.2f}\\%$\n"
            f"RMSE $= {metrics['RMSE']:.2f}\\%$\n"
            f"$\\mathrm{{PICP}}_{{{conf_pct}}} = {metrics['PICP_%']:.1f}\\%$ (Nom. {conf_pct}%)\n"
            f"$\\mathrm{{MPIW}}_{{{conf_pct}}} = {metrics['MPIW']:.2f}\\%$"
        )
        ax.text(
            0.04, 0.96, stats_text, transform=ax.transAxes,
            verticalalignment='top', fontsize=9.8, linespacing=1.3,
            bbox=dict(boxstyle='round,pad=0.45', facecolor='#F8F9F9', alpha=0.93, edgecolor='#BDC3C7')
        )

        if include_titles:
            ax.set_title(label, fontsize=12, fontweight='bold')
        ax.set_xlabel(f"Actual {label}", fontsize=11, fontweight='bold')
        ax.set_ylabel(f"Predicted {label}", fontsize=11, fontweight='bold')
        ax.grid(True)
        ax.legend(loc='lower right', fontsize=9.2, framealpha=0.92)

    plt.tight_layout()
    saved = save_publication_figure(fig, save_dir, basename, formats=formats)
    plt.close(fig)
    return saved


# ----------------------------------------------------------------------
# 6. FIG 7: EMPIRICAL COVERAGE (PICP) AND INTERVAL SHARPNESS (MPIW)
# ----------------------------------------------------------------------

def plot_fig7_picp_mpiw_categories(
    data_path=DEFAULT_DATASET_CSV,
    model_dir=DEFAULT_MODEL_DIR,
    save_dir=DEFAULT_FIGURES_DIR,
    confidence_level=0.90,
    include_titles=False,
    basename='Fig7_Category_PICP_MPIW_Comparison',
    formats=('png', 'svg', 'pdf'),
    cached_eval=None
):
    """
    Generates Fig 7: Empirical coverage (PICP) and interval sharpness (MPIW) comparison
    across all 8 individual fault categories (Mixing Box, Cooling Coil, Heating Coil,
    State of Operation, SAT Reset, Mode of Operation, VAV Damper, Radiant Panel) for
    all 4 target metrics.

    Layout: 4 rows (Targets) x 2 columns (Left: PICP [%], Right: MPIW [%, log scale]),
    comparing Magnitude-Proportional ICP vs. Error-Dispersion Adaptive ICP.
    """
    set_publication_style()
    conf_pct = int(round(confidence_level * 100))
    report_csv = os.path.join(model_dir, f"conformal_fault_stratified_report_{conf_pct}pct.csv")

    if cached_eval is not None:
        _, strat_df, _, active_targets = cached_eval
    elif os.path.exists(report_csv):
        strat_df = pd.read_csv(report_csv)
        active_targets = TARGET_COLS
    else:
        _, strat_df, _, active_targets = _evaluate_icp_on_holdout(data_path, model_dir, confidence_level)

    categories = [
        'Mixing Box', 'Cooling Coil', 'Heating Coil', 'State of Operation',
        'SAT Reset', 'Mode of Operation', 'VAV Damper', 'Radiant Panel'
    ]
    short_cats = [
        'Mixing\nBox', 'Cooling\nCoil', 'Heating\nCoil', 'Economizer\nState',
        'SAT\nReset', 'Operating\nMode', 'Zone VAV\nDamper', 'Zone Radiant\nPanel'
    ]

    fig, axes = plt.subplots(4, 2, figsize=(15.5, 13.5), dpi=300, sharex='col')
    x = np.arange(len(categories))
    width = 0.36

    for row_idx, target in enumerate(active_targets):
        ax_picp = axes[row_idx, 0]
        ax_mpiw = axes[row_idx, 1]
        sub = strat_df[strat_df['Target_Metric'] == target]
        short_target = TARGET_LABELS[target].replace(' Change [%]', '')

        mag = sub[sub['Method'] == 'Magnitude_Adaptive'].set_index('Fault_Category').reindex(categories)
        disp = sub[sub['Method'] == 'Dispersion_Adaptive'].set_index('Fault_Category').reindex(categories)

        # Left Column: Empirical Coverage (PICP)
        b1 = ax_picp.bar(x - width / 2, mag['PICP_%'], width, color='#2980B9', alpha=0.88,
                         label='Magnitude-Proportional ICP')
        b2 = ax_picp.bar(x + width / 2, disp['PICP_%'], width, color='#27AE60', alpha=0.88,
                         label='Error-Dispersion Adaptive ICP')
        ax_picp.axhline(conf_pct, color='#1F618D', linestyle='--', linewidth=1.35, label=f'Nominal {conf_pct}% Target')
        ax_picp.axhline(72.0, color='#C0392B', linestyle=':', linewidth=1.35, label='Safety Floor (72%)')

        for bar in list(b1) + list(b2):
            h = bar.get_height()
            if not np.isnan(h):
                ax_picp.text(bar.get_x() + bar.get_width() / 2.0, h + 0.9, f"{h:.0f}",
                             ha='center', va='bottom', fontsize=7.8, fontweight='bold')

        ax_picp.set_ylim(52, 107)
        ax_picp.set_ylabel(f"{short_target}\nPICP [%]", fontsize=10.2, fontweight='bold')
        ax_picp.grid(True, axis='y')
        ax_picp.text(0.015, 0.93, f"({chr(97 + 2 * row_idx)})", transform=ax_picp.transAxes,
                     fontsize=11, fontweight='bold', va='top',
                     bbox=dict(boxstyle='round,pad=0.18', facecolor='white', alpha=0.85, edgecolor='none'))
        if row_idx == 0:
            ax_picp.legend(loc='lower left', ncol=2, fontsize=8.3, framealpha=0.92)

        # Right Column: Interval Sharpness (MPIW)
        m1 = ax_mpiw.bar(x - width / 2, mag['MPIW'], width, color='#2980B9', alpha=0.88,
                         label='Magnitude-Proportional ICP')
        m2 = ax_mpiw.bar(x + width / 2, disp['MPIW'], width, color='#27AE60', alpha=0.88,
                         label='Error-Dispersion Adaptive ICP')
        ax_mpiw.set_yscale('log')

        for bar in list(m1) + list(m2):
            h = bar.get_height()
            if not np.isnan(h) and h > 0:
                lbl = f"{h:.0f}" if h >= 20 else f"{h:.1f}"
                ax_mpiw.text(bar.get_x() + bar.get_width() / 2.0, h * 1.08, lbl,
                             ha='center', va='bottom', fontsize=7.6, fontweight='bold')

        max_w = max(mag['MPIW'].max(), disp['MPIW'].max())
        min_w = min(mag['MPIW'].min(), disp['MPIW'].min())
        ax_mpiw.set_ylim(max(0.8, min_w * 0.5), max_w * 2.8)
        ax_mpiw.set_ylabel(f"{short_target}\nMPIW [%, log]", fontsize=10.2, fontweight='bold')
        ax_mpiw.grid(True, axis='y', which='both', alpha=0.45)
        ax_mpiw.text(0.015, 0.93, f"({chr(97 + 2 * row_idx + 1)})", transform=ax_mpiw.transAxes,
                     fontsize=11, fontweight='bold', va='top',
                     bbox=dict(boxstyle='round,pad=0.18', facecolor='white', alpha=0.85, edgecolor='none'))

    for col_idx in range(2):
        axes[3, col_idx].set_xticks(x)
        axes[3, col_idx].set_xticklabels(short_cats, fontsize=9.2, fontweight='bold')

    if include_titles:
        fig.suptitle(f"Fault-Category Empirical Coverage (PICP) and Sharpness (MPIW) at {conf_pct}% Nominal Credibility",
                     fontsize=13.5, fontweight='bold', y=0.995)

    plt.tight_layout()
    saved = save_publication_figure(fig, save_dir, basename, formats=formats)
    plt.close(fig)
    return saved


# ----------------------------------------------------------------------
# 7. FIG 8: INTERACTION INDEX MAP ACROSS SYSTEM-ZONE FAULT PAIRINGS
# ----------------------------------------------------------------------

def plot_fig8_interaction_map(
    data_path=DEFAULT_DATASET_CSV,
    model_dir=DEFAULT_MODEL_DIR,
    save_dir=DEFAULT_FIGURES_DIR,
    detailed_orientations=False,
    include_titles=False,
    basename='Fig8_System_Zone_Interaction_Map',
    formats=('png', 'svg', 'pdf')
):
    """
    Generates Fig 8: Interaction index map showing compounding (synergistic amplification,
    ΔY_interact > 0) and masking/sub-additive (antagonistic, ΔY_interact < 0) behaviors
    across Tier 5 system-zone fault pairings:
      ΔY_interact = Y_combined(f_sys, f_zone) - [Y_single(f_sys) + Y_single(f_zone)]

    Generates:
    1. A 1x4 multi-panel heatmap across all 4 targets for the 14 Central System Faults
       x 4 Zone Fault Types (`Fig8_System_Zone_Interaction_Map`).
    2. If `detailed_orientations=True` (or automatically as an auxiliary figure), a 2x2 grid
       of the full 14 x 16 canonical zone-orientation pairings (`Fig8_System_Zone_Interaction_14x16_Detailed`).
    """
    set_publication_style()
    df = pd.read_csv(data_path)
    df.columns = [c.strip() for c in df.columns]

    b_map = df[df['scenario_type'] == 'baseline'].set_index('archetype_id')['unmet_occupied_hours']
    df['baseline_unmet_hours'] = df['archetype_id'].map(b_map)
    safe_b = df['baseline_unmet_hours'].replace(0, np.nan)
    df['pct_delta_unmet_hours'] = ((df['delta_unmet_hours'] / safe_b) * 100.0).fillna(0.0)

    t5 = df[df['tier'] == 'Tier 5: System-Zone Interaction'].copy()

    # Load feature names from trained base model to evaluate exact counterfactual single-fault expectations
    m0 = joblib.load(os.path.join(model_dir, f"base_model_{TARGET_COLS[0]}.joblib"))
    feature_cols = list(m0.get_booster().feature_names)

    X_sys_only = t5[feature_cols].copy()
    X_sys_only[ZONE_FAULT_COLS] = 0.0

    X_zone_only = t5[feature_cols].copy()
    X_zone_only[SYSTEM_FAULT_COLS] = 0.0

    for target in TARGET_COLS:
        model = joblib.load(os.path.join(model_dir, f"base_model_{target}.joblib"))
        y_comb = t5[target].values
        y_sys = model.predict(X_sys_only)
        y_zone = model.predict(X_zone_only)
        t5[f"interact_{target}"] = y_comb - (y_sys + y_zone)

    sys_labels = [READABLE_NAMES.get(sf, sf) for sf in SYSTEM_FAULT_COLS]

    # --- A. 14 System x 4 Zone Fault Types (1x4 Horizontal Publication Grid) ---
    zg_keys = list(ZONE_FAULT_GROUPS.keys())
    zg_labels = ['Stuck VAV\nDamper', 'Leaky VAV\nDamper', 'Stuck-Open\nRadiant', 'Stuck-Closed\nRadiant']

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 7.8), dpi=300, sharey=True)
    cmap = sns.diverging_palette(240, 15, s=85, l=50, as_cmap=True)
    cmap.set_bad(color='#EAECEE')

    for idx, (ax, target) in enumerate(zip(axes, TARGET_COLS)):
        mat = pd.DataFrame(np.nan, index=SYSTEM_FAULT_COLS, columns=zg_keys)
        for sf in SYSTEM_FAULT_COLS:
            for zg in zg_keys:
                zcols = ZONE_FAULT_GROUPS[zg]
                sub = t5[(t5[sf] > 0) & (t5[zcols].sum(axis=1) > 0)]
                if len(sub) > 0:
                    mat.loc[sf, zg] = sub[f"interact_{target}"].mean()

        vmax = max(abs(np.nanmin(mat.values)), abs(np.nanmax(mat.values)), 2.0)
        norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

        im = ax.imshow(mat.values, cmap=cmap, norm=norm, aspect='auto')

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat.iloc[i, j]
                if np.isnan(val):
                    ax.text(j, i, "—", ha='center', va='center', color='#95A5A6', fontsize=9.0)
                else:
                    tc = 'white' if abs(val) > 0.58 * vmax else '#1C2833'
                    ax.text(j, i, f"{val:+.1f}%", ha='center', va='center',
                            color=tc, fontsize=8.6, fontweight='bold')

        ax.set_xticks(np.arange(len(zg_labels)))
        ax.set_xticklabels(zg_labels, fontsize=9.2, fontweight='bold', rotation=25, ha='right')
        if idx == 0:
            ax.set_yticks(np.arange(len(sys_labels)))
            ax.set_yticklabels(sys_labels, fontsize=9.5)
        ax.grid(False)

        short_lbl = TARGET_LABELS[target].replace(' Change [%]', '')
        ax.set_xlabel(f"{PANEL_TAGS[idx]} {short_lbl} Interaction $\\Delta Y$ [%]",
                      fontsize=10.2, fontweight='bold', labelpad=8)

        cbar = fig.colorbar(im, ax=ax, orientation='horizontal', pad=0.16, fraction=0.046)
        cbar.ax.tick_params(labelsize=8.2)
        cbar.set_label("Masking (<0) vs. Compounding (>0) [%]", fontsize=8.2)

    if include_titles:
        fig.suptitle("System–Zone Fault Interaction Index Map (Compounding vs. Masking Behavior)",
                     fontsize=13.5, fontweight='bold', y=1.01)

    plt.tight_layout()
    saved = save_publication_figure(fig, save_dir, basename, formats=formats)
    plt.close(fig)

    # --- B. Detailed 14 System x 16 Canonical Zone Orientations (2x2 Grid) ---
    if detailed_orientations:
        z16_ordered = (
            ZONE_FAULT_GROUPS['stuck_vav_damper']
            + ZONE_FAULT_GROUPS['leaky_vav_damper']
            + ZONE_FAULT_GROUPS['stuck_open_radiant']
            + ZONE_FAULT_GROUPS['stuck_closed_radiant']
        )
        z16_labels = [
            f"{zf.split('_')[-1].title()} ({'Stuck VAV' if 'stuck_vav' in zf else 'Leaky VAV' if 'leaky_vav' in zf else 'Open Rad' if 'open_rad' in zf else 'Clsd Rad'})"
            for zf in z16_ordered
        ]
        fig2, axes2 = plt.subplots(2, 2, figsize=(18, 13.5), dpi=300, sharey='row', sharex='col')
        for idx, (ax, target) in enumerate(zip(axes2.flat, TARGET_COLS)):
            mat16 = pd.DataFrame(np.nan, index=SYSTEM_FAULT_COLS, columns=z16_ordered)
            for sf in SYSTEM_FAULT_COLS:
                for zf in z16_ordered:
                    sub = t5[(t5[sf] > 0) & (t5[zf] > 0)]
                    if len(sub) > 0:
                        mat16.loc[sf, zf] = sub[f"interact_{target}"].mean()
            vmax = max(abs(np.nanmin(mat16.values)), abs(np.nanmax(mat16.values)), 2.0)
            norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
            im2 = ax.imshow(mat16.values, cmap=cmap, norm=norm, aspect='auto')
            for i in range(mat16.shape[0]):
                for j in range(mat16.shape[1]):
                    v = mat16.iloc[i, j]
                    if not np.isnan(v):
                        tc = 'white' if abs(v) > 0.58 * vmax else '#1C2833'
                        ax.text(j, i, f"{v:+.0f}", ha='center', va='center', color=tc, fontsize=7.2)
            for sep in (3.5, 7.5, 11.5):
                ax.axvline(sep, color='#2C3E50', linewidth=1.2, linestyle='--')
            ax.set_yticks(np.arange(len(sys_labels)))
            ax.set_yticklabels(sys_labels, fontsize=8.8)
            ax.set_xticks(np.arange(len(z16_labels)))
            ax.set_xticklabels(z16_labels, rotation=45, ha='right', fontsize=8.2)
            ax.grid(False)
            short_lbl = TARGET_LABELS[target].replace(' Change [%]', '')
            ax.text(0.015, 0.96, f"{PANEL_TAGS[idx]} {short_lbl}", transform=ax.transAxes,
                    fontsize=10.5, fontweight='bold', va='top',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.88))
            fig2.colorbar(im2, ax=ax, fraction=0.035, pad=0.02)
        plt.tight_layout()
        save_publication_figure(fig2, save_dir, f"{basename}_14x16_Detailed", formats=formats)
        plt.close(fig2)

    return saved


# ----------------------------------------------------------------------
# 8. FIG 9: SHAP SUMMARY BEESWARM PLOTS FOR GLOBAL FEATURE IMPORTANCE
# ----------------------------------------------------------------------

def plot_fig9_shap_beeswarm(
    data_path=DEFAULT_DATASET_CSV,
    model_dir=DEFAULT_MODEL_DIR,
    save_dir=DEFAULT_FIGURES_DIR,
    max_display=15,
    faults_only=False,
    include_titles=False,
    basename='Fig9_SHAP_Beeswarm_Summary',
    formats=('png', 'svg', 'pdf'),
    cached_eval=None
):
    """
    Generates Fig 9: SHAP summary beeswarm plots (2x2 publication grid + individual panels)
    for global feature importance across the 4 energy and comfort targets using the
    final 36-feature XGBoost models and clean human-readable feature labels.
    """
    if not SHAP_AVAILABLE or shap is None:
        print("Warning: `shap` package is not available. Skipping Fig 9.")
        return []

    set_publication_style()
    if cached_eval is None:
        results, _, active_features, active_targets = _evaluate_icp_on_holdout(data_path, model_dir, 0.90)
    else:
        results, _, active_features, active_targets = cached_eval

    X_test_raw = results[active_targets[0]]['X_test'].copy()
    if faults_only:
        keep_cols = [c for c in X_test_raw.columns if c in SYSTEM_FAULT_COLS or c in ZONE_FAULT_COLS]
    else:
        keep_cols = list(X_test_raw.columns)

    readable_feature_names = [READABLE_NAMES.get(c, c) for c in keep_cols]

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 13.5), dpi=300)

    for idx, (ax, target) in enumerate(zip(axes.flat, active_targets)):
        model = results[target]['base_model']
        explainer = shap.TreeExplainer(model)
        sv = explainer(X_test_raw)

        if faults_only:
            col_indices = [list(X_test_raw.columns).index(c) for c in keep_cols]
            sv = sv[:, col_indices]

        sv.feature_names = readable_feature_names

        plt.sca(ax)
        shap.plots.beeswarm(
            sv, max_display=max_display, show=False, plot_size=None, color_bar=True
        )
        short_lbl = TARGET_LABELS[target]
        ax.set_xlabel(f"{PANEL_TAGS[idx]} SHAP Value (Impact on {short_lbl})",
                      fontsize=10.5, fontweight='bold')
        ax.tick_params(axis='y', labelsize=9.5)
        ax.tick_params(axis='x', labelsize=9.5)
        if include_titles:
            ax.set_title(short_lbl, fontsize=11.5, fontweight='bold')

    plt.tight_layout()
    saved = save_publication_figure(fig, save_dir, basename, formats=formats)
    plt.close(fig)
    return saved


# ----------------------------------------------------------------------
# 9. SUPPLEMENTARY: SINGLE FAULT INJECTION VALIDATION DASHBOARD
# ----------------------------------------------------------------------

def plot_single_simulation_validation(output_dir, start_row=0, end_row=None):
    """
    Backward-compatible single simulation validation plotter used by `runner_single.py`.
    Generates a clean engineering validation dashboard inside `output_dir`.
    """
    csv_path = os.path.join(output_dir, 'eplusout.csv')
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} does not exist. Cannot plot validation charts.")
        return

    set_publication_style()
    df = load_simulation_timeseries(csv_path)
    if end_row is None:
        end_row = len(df)
    df_slice = df.iloc[start_row:end_row].copy()
    is_full_year = (len(df_slice) >= 25000)

    fig, axs = plt.subplots(3, 2, figsize=(16, 12), dpi=300)

    # 1. Zone Temperatures
    for idx, z in enumerate(ZONES_9):
        col = f"{z}:Zone Mean Air Temperature [C](TimeStep)"
        if col in df_slice.columns:
            axs[0, 0].plot(df_slice['timestamp'], df_slice[col], label=z.title(), alpha=0.65, linewidth=0.9)
    axs[0, 0].set_ylabel("Zone Temp. [°C]", fontweight='bold')
    axs[0, 0].grid(True)
    format_time_axis(axs[0, 0], df_slice, is_full_year)

    # 2. AHU Air Loop Temperatures
    oat_c = 'Environment:Site Outdoor Air Drybulb Temperature [C](TimeStep)'
    rat_c = 'AHU1 RETURN FAN OUTLET:System Node Temperature [C](TimeStep)'
    mat_c = 'AHU1 MIXED AIR OUTLET:System Node Temperature [C](TimeStep)'
    sat_c = 'AHU1 SUPPLY FAN OUTLET:System Node Temperature [C](TimeStep)'
    sat_sp_c = 'AHU1 SUPPLY FAN OUTLET:System Node Setpoint Temperature [C](TimeStep)'
    for c, lbl, clr in [
        (oat_c, 'OAT', '#7F8C8D'), (rat_c, 'RAT', '#E67E22'),
        (mat_c, 'MAT', '#27AE60'), (sat_c, 'SAT', '#2980B9'), (sat_sp_c, 'SAT SP', '#C0392B')
    ]:
        if c in df_slice.columns:
            ls = '--' if lbl == 'SAT SP' else '-'
            axs[0, 1].plot(df_slice['timestamp'], df_slice[c], label=lbl, color=clr, linestyle=ls, linewidth=1.1)
    axs[0, 1].set_ylabel("AHU Air Temp. [°C]", fontweight='bold')
    axs[0, 1].legend(loc='lower right', ncol=5, fontsize=8.5)
    axs[0, 1].grid(True)
    format_time_axis(axs[0, 1], df_slice, is_full_year)

    # 3. Airflow Rates
    sa_c = 'AHU1 SUPPLY FAN OUTLET:System Node Standard Density Volume Flow Rate [m3/s](TimeStep)'
    oa_c = 'AHU1 OUTSIDE AIR INLET:System Node Standard Density Volume Flow Rate [m3/s](TimeStep)'
    if sa_c in df_slice.columns:
        axs[1, 0].plot(df_slice['timestamp'], df_slice[sa_c], label='Supply Air Flow', color='#2980B9', linewidth=1.1)
    if oa_c in df_slice.columns:
        axs[1, 0].plot(df_slice['timestamp'], df_slice[oa_c], label='Outdoor Air Flow', color='#27AE60', linewidth=1.1)
    axs[1, 0].set_ylabel("Volume Flow [m³/s]", fontweight='bold')
    axs[1, 0].legend(loc='upper right', fontsize=8.5)
    axs[1, 0].grid(True)
    format_time_axis(axs[1, 0], df_slice, is_full_year)

    # 4. Fan & Occupancy Schedules
    occ_c = 'OCCUPANCY:Schedule Value [](TimeStep)'
    fan_c = 'AHUSCH:Schedule Value [](TimeStep)'
    if fan_c in df_slice.columns:
        axs[1, 1].step(df_slice['timestamp'], df_slice[fan_c], where='post', label='AHU Fan State', color='#2C3E50')
    if occ_c in df_slice.columns:
        axs[1, 1].step(df_slice['timestamp'], df_slice[occ_c], where='post', label='Occupancy', color='#E67E22', linestyle='--')
    axs[1, 1].set_ylabel("Schedule [0/1]", fontweight='bold')
    axs[1, 1].set_ylim(-0.1, 1.2)
    axs[1, 1].legend(loc='upper right', fontsize=8.5)
    axs[1, 1].grid(True)
    format_time_axis(axs[1, 1], df_slice, is_full_year)

    # 5. Annual Energy & Comfort Summary Bar Chart
    yearly = extract_yearly_metrics(output_dir)
    labels = ['Cooling\n[GJ]', 'AHU Htg\n[GJ]', 'Radiant Htg\n[GJ]', 'Fan Elec.\n[GJ]', 'Unmet Occ.\n[hrs]']
    vals = [
        yearly['annual_cooling_coil_energy_gj'],
        yearly['annual_heating_coil_only_gj'],
        yearly['annual_radiant_panels_only_gj'] + yearly['annual_fault_radiant_heat_gj'],
        yearly['annual_fan_electricity_gj'],
        yearly['total_occupied_unmet_hours']
    ]
    bars = axs[2, 0].bar(labels, vals, color=['#2980B9', '#C0392B', '#E67E22', '#27AE60', '#8E44AD'], alpha=0.88)
    for b in bars:
        h = b.get_height()
        axs[2, 0].text(b.get_x() + b.get_width() / 2.0, h + max(vals) * 0.02, f"{h:.2f}",
                       ha='center', va='bottom', fontsize=9, fontweight='bold')
    axs[2, 0].set_ylim(0, max(vals) * 1.18 if max(vals) > 0 else 10)
    axs[2, 0].set_ylabel("Annual Total", fontweight='bold')
    axs[2, 0].grid(True, axis='y')

    axs[2, 1].axis('off')
    plt.tight_layout()
    out_file = os.path.join(output_dir, 'validation_dashboard.png')
    fig.savefig(out_file, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved validation dashboard to: {out_file}")


def plot_supp_single_fault_comparison(
    fault_csv_or_dir,
    baseline_csv=DEFAULT_BASELINE_CSV,
    save_dir=DEFAULT_FIGURES_DIR,
    window='05-04:05-11',
    include_titles=False,
    basename='Supp_Single_Fault_Comparison',
    formats=('png', 'svg', 'pdf')
):
    """
    Supplementary Visualization: Compares a single fault injection simulation against the
    fault-free 15m x 15m baseline over any selected date window (left column: SAT, OA Fraction,
    Critical Zone Temp) alongside the annual energy & unmet hours comparison (right column).
    """
    set_publication_style()
    df_base = load_simulation_timeseries(baseline_csv)
    df_fault = load_simulation_timeseries(fault_csv_or_dir)

    sub_b, full_b = slice_by_window(df_base, window)
    sub_f, _ = slice_by_window(df_fault, window)

    m_base = extract_yearly_metrics(baseline_csv)
    m_fault = extract_yearly_metrics(fault_csv_or_dir)

    fig = plt.figure(figsize=(15, 9.5), dpi=300)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.65, 1.0], hspace=0.28, wspace=0.25)

    ax_sat = fig.add_subplot(gs[0, 0])
    ax_oa = fig.add_subplot(gs[1, 0], sharex=ax_sat)
    ax_zt = fig.add_subplot(gs[2, 0], sharex=ax_sat)
    ax_bar = fig.add_subplot(gs[:, 1])

    sat_c = 'AHU1 SUPPLY FAN OUTLET:System Node Temperature [C](TimeStep)'
    ax_sat.plot(sub_b['timestamp'], sub_b[sat_c], color='#2980B9', linewidth=1.3, label='Baseline SAT')
    ax_sat.plot(sub_f['timestamp'], sub_f[sat_c], color='#C0392B', linestyle='--', linewidth=1.3, label='Faulted SAT')
    ax_sat.set_ylabel("SAT [°C]", fontweight='bold')
    ax_sat.legend(loc='upper right', fontsize=9)
    ax_sat.grid(True)
    ax_sat.text(0.015, 0.90, "(a)", transform=ax_sat.transAxes, fontweight='bold')

    ax_oa.plot(sub_b['timestamp'], sub_b['oa_fraction_pct'], color='#27AE60', linewidth=1.3, label='Baseline OA Fraction')
    ax_oa.plot(sub_f['timestamp'], sub_f['oa_fraction_pct'], color='#D35400', linestyle='--', linewidth=1.3, label='Faulted OA Fraction')
    ax_oa.set_ylabel("OA Fraction [%]", fontweight='bold')
    ax_oa.set_ylim(-5, 108)
    ax_oa.legend(loc='upper right', fontsize=9)
    ax_oa.grid(True)
    ax_oa.text(0.015, 0.90, "(b)", transform=ax_oa.transAxes, fontweight='bold')

    ax_zt.plot(sub_b['timestamp'], sub_b['max_zone_temp'], color='#1F618D', linewidth=1.3, label='Baseline Max Zone Temp.')
    ax_zt.plot(sub_f['timestamp'], sub_f['max_zone_temp'], color='#922B21', linestyle='--', linewidth=1.3, label='Faulted Max Zone Temp.')
    ax_zt.set_ylabel("Max Zone Temp. [°C]", fontweight='bold')
    ax_zt.legend(loc='upper right', fontsize=9)
    ax_zt.grid(True)
    ax_zt.text(0.015, 0.90, "(c)", transform=ax_zt.transAxes, fontweight='bold')
    format_time_axis(ax_zt, sub_b, full_b, show_xlabel=True)

    # Right column: Annual sums comparison
    cats = ['Cooling\n[GJ]', 'Total Heating\n[GJ]', 'Fan Elec.\n[GJ]', 'Unmet Occ.\n[hrs]']
    v_b = [
        m_base['annual_cooling_coil_energy_gj'],
        m_base['annual_heating_total_energy_gj'],
        m_base['annual_fan_electricity_gj'],
        m_base['total_occupied_unmet_hours']
    ]
    v_f = [
        m_fault['annual_cooling_coil_energy_gj'],
        m_fault['annual_heating_total_energy_gj'],
        m_fault['annual_fan_electricity_gj'],
        m_fault['total_occupied_unmet_hours']
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax_bar.bar(x - w / 2, v_b, w, color='#2980B9', label='Fault-Free Baseline (G36)')
    b2 = ax_bar.bar(x + w / 2, v_f, w, color='#C0392B', label='Fault Injection Run')
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_bar.text(bar.get_x() + bar.get_width() / 2.0, h + max(v_b + v_f) * 0.015,
                    f"{h:.1f}", ha='center', va='bottom', fontsize=8.8, fontweight='semibold')
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(cats, fontweight='bold')
    ax_bar.set_ylabel("Annual Cumulative Metric", fontweight='bold')
    ax_bar.legend(loc='upper right', fontsize=9.5)
    ax_bar.grid(True, axis='y')
    ax_bar.text(0.02, 0.96, "(d)", transform=ax_bar.transAxes, fontweight='bold')

    if include_titles:
        fig.suptitle(f"Single-Fault Operational & Annual Impact Comparison ({basename})",
                     fontsize=13.5, fontweight='bold', y=0.995)

    saved = save_publication_figure(fig, save_dir, basename, formats=formats)
    plt.close(fig)
    return saved


# ----------------------------------------------------------------------
# 10. COMMAND-LINE INTERFACE (CLI)
# ----------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified Post-Analysis & Journal Figure Generator for the FIA Framework."
    )
    parser.add_argument(
        "--figures", nargs='+', default=['all'],
        choices=['all', 'fig3', 'fig4', 'fig6', 'fig7', 'fig8', 'fig9', 'supp'],
        help="Which figures to generate (default: all -> fig3 fig4 fig6 fig7 fig8 fig9)."
    )
    parser.add_argument("--baseline-csv", default=DEFAULT_BASELINE_CSV,
                        help="Path to 15m x 15m fault-free baseline eplusout.csv for Fig 3.")
    parser.add_argument("--run-baseline", action="store_true",
                        help="Run a fresh EnergyPlus baseline simulation if needed before plotting Fig 3.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET_CSV,
                        help="Path to multi-archetype simulation dataset CSV (11,790 runs).")
    parser.add_argument("--models", default=DEFAULT_MODEL_DIR,
                        help="Directory containing trained base & dispersion ICP models.")
    parser.add_argument("--output-dir", "-o", default=DEFAULT_FIGURES_DIR,
                        help="Directory to save generated publication figures.")
    parser.add_argument("--formats", nargs='+', default=['png', 'svg', 'pdf'],
                        help="Output image formats (default: png svg pdf).")

    # Parametric Window Controls for Fig 3
    parser.add_argument("--window", default=None,
                        help="Shared date window for all 4 panes of Fig 3 (e.g. '05-04:05-11' or 'year'). Overrides --window-a..d.")
    parser.add_argument("--window-a", default="01-01:12-31",
                        help="Date window for Fig 3(a) System Temps (default: '01-01:12-31' full year).")
    parser.add_argument("--window-b", default="05-04:05-11",
                        help="Date window for Fig 3(b) 9-Zone Temps vs Setpoints (default: '05-04:05-11').")
    parser.add_argument("--window-c", default="05-04:05-11",
                        help="Date window for Fig 3(c) Economizer Flow Fractions (default: '05-04:05-11').")
    parser.add_argument("--window-d", default="05-31:06-07",
                        help="Date window for Fig 3(d) Fan State vs Critical Zone Temp / Setup Mode (default: '05-31:06-07').")

    # Parametric Surrogate & Formatting Controls
    parser.add_argument("--confidence", type=float, default=0.90,
                        help="Nominal conformal prediction confidence level (default: 0.90).")
    parser.add_argument("--shap-max-display", type=int, default=15,
                        help="Maximum number of top features to display in Fig 9 SHAP beeswarm plots (default: 15).")
    parser.add_argument("--shap-faults-only", action="store_true",
                        help="If set, Fig 9 displays only fault features (excluding climate/building context features).")
    parser.add_argument("--detailed-fig8", action="store_true",
                        help="Also generate the 14x16 canonical zone-orientation interaction map alongside the 14x4 map.")
    parser.add_argument("--with-titles", action="store_true",
                        help="Include figure suptitles/titles (default is False for journal manuscript inclusion).")

    # Supplementary Single-Fault Injection Options
    parser.add_argument("--supp-fault-csv", default=None,
                        help="Path to a faulted simulation eplusout.csv (or directory) for supplementary comparison.")
    parser.add_argument("--run-supp-fault", default=None,
                        help="Run a single fault simulation on the 15m x 15m baseline (e.g. 'clg_valve_stuck_open') and plot comparison.")
    parser.add_argument("--supp-severity", type=float, default=1.0,
                        help="Severity for --run-supp-fault (default: 1.0).")

    return parser.parse_args()


def main():
    args = parse_args()
    figs = set(args.figures)
    run_all = ('all' in figs)
    include_titles = bool(args.with_titles)

    print("=" * 80)
    print("FIA UNIFIED POST-ANALYSIS & PUBLICATION VISUALIZATION SUITE")
    print(f"Output Directory : {args.output_dir}")
    print(f"Include Titles   : {include_titles} (Journal Caption Mode: {not include_titles})")
    print("=" * 80)

    # 1. Single-Simulation Visuals (Fig 3 & Optional Supplementary Fault Comparison)
    if run_all or 'fig3' in figs:
        if args.run_baseline or not os.path.exists(args.baseline_csv):
            from src.simulation.runner_single import run_single_simulation
            out_dir = os.path.dirname(args.baseline_csv) or os.path.join('output', 'baseline_default')
            print(f"\n[Simulating] Running 15m x 15m fault-free baseline in {out_dir}...")
            run_single_simulation(
                epw_path=DEFAULT_EPW_PATH,
                idf_path=DEFAULT_IDF_PATH,
                output_dir=out_dir,
                generate_plots=False
            )

        print("\n[Generating Fig 3] Multi-pane operational verification of G36 sequences...")
        # Generate composite view (Year-round SAT reset in (a), shoulder week in (b)-(c), setup week in (d))
        plot_fig3_g36_verification(
            csv_path=args.baseline_csv,
            save_dir=args.output_dir,
            window=args.window,
            window_a=args.window_a,
            window_b=args.window_b,
            window_c=args.window_c,
            window_d=args.window_d,
            include_titles=include_titles,
            basename='Fig3_G36_Operational_Verification',
            formats=args.formats
        )
        # If no single shared window was forced, also save a synchronized 1-week shoulder/setup window version
        if args.window is None:
            plot_fig3_g36_verification(
                csv_path=args.baseline_csv,
                save_dir=args.output_dir,
                window='05-04:05-11',
                include_titles=include_titles,
                basename='Fig3_G36_Operational_Verification_SharedWeek_May04_May11',
                formats=args.formats
            )

    if 'supp' in figs or args.supp_fault_csv or args.run_supp_fault:
        fault_csv = args.supp_fault_csv
        if args.run_supp_fault:
            from src.simulation.runner_single import run_single_simulation
            supp_dir = os.path.join('output', f"supp_{args.run_supp_fault}_sev{args.supp_severity:.2f}")
            print(f"\n[Simulating] Running supplementary single fault '{args.run_supp_fault}' (sev={args.supp_severity})...")
            run_single_simulation(
                epw_path=DEFAULT_EPW_PATH,
                idf_path=DEFAULT_IDF_PATH,
                output_dir=supp_dir,
                fault_To_Inject={args.run_supp_fault: args.supp_severity},
                generate_plots=False
            )
            fault_csv = os.path.join(supp_dir, 'eplusout.csv')
        if fault_csv and os.path.exists(fault_csv):
            print("\n[Generating Supplementary Plot] Single-fault vs. baseline validation...")
            plot_supp_single_fault_comparison(
                fault_csv_or_dir=fault_csv,
                baseline_csv=args.baseline_csv,
                save_dir=args.output_dir,
                window=args.window or '05-04:05-11',
                include_titles=include_titles,
                basename=f"Supp_Single_Fault_{os.path.basename(os.path.dirname(fault_csv))}",
                formats=args.formats
            )

    # 2. Dataset & Surrogate Prediction Visuals (Figs 4, 6, 7, 8, 9)
    if run_all or 'fig4' in figs:
        print("\n[Generating Fig 4] Heatmap summary of single-fault impacts across 4 targets...")
        plot_fig4_single_fault_heatmap(
            data_path=args.dataset,
            save_dir=args.output_dir,
            include_canonical_zones=False,
            include_titles=include_titles,
            basename='Fig4_Single_Fault_Impact_Heatmap',
            formats=args.formats
        )

    need_icp_eval = run_all or bool(figs.intersection({'fig6', 'fig7', 'fig9'}))
    cached_eval = None
    if need_icp_eval:
        print("\n[Evaluating Surrogates] Computing holdout test predictions and adaptive ICP intervals...")
        cached_eval = _evaluate_icp_on_holdout(
            data_path=args.dataset,
            model_dir=args.models,
            confidence_level=args.confidence
        )

    if run_all or 'fig6' in figs:
        print("\n[Generating Fig 6] 1:1 Parity plots with calibrated 90% conformal intervals...")
        plot_fig6_conformal_parity(
            data_path=args.dataset,
            model_dir=args.models,
            save_dir=args.output_dir,
            confidence_level=args.confidence,
            method='dispersion',
            include_titles=include_titles,
            basename='Fig6_Conformal_Parity_90pct',
            formats=args.formats,
            cached_eval=cached_eval
        )

    if run_all or 'fig7' in figs:
        print("\n[Generating Fig 7] Empirical coverage (PICP) & sharpness (MPIW) across fault categories...")
        plot_fig7_picp_mpiw_categories(
            data_path=args.dataset,
            model_dir=args.models,
            save_dir=args.output_dir,
            confidence_level=args.confidence,
            include_titles=include_titles,
            basename='Fig7_Category_PICP_MPIW_Comparison',
            formats=args.formats,
            cached_eval=cached_eval
        )

    if run_all or 'fig8' in figs:
        print("\n[Generating Fig 8] Interaction index map across system-zone fault pairings...")
        plot_fig8_interaction_map(
            data_path=args.dataset,
            model_dir=args.models,
            save_dir=args.output_dir,
            detailed_orientations=True,
            include_titles=include_titles,
            basename='Fig8_System_Zone_Interaction_Map',
            formats=args.formats
        )

    if run_all or 'fig9' in figs:
        print("\n[Generating Fig 9] SHAP summary beeswarm plots across all 4 targets...")
        plot_fig9_shap_beeswarm(
            data_path=args.dataset,
            model_dir=args.models,
            save_dir=args.output_dir,
            max_display=args.shap_max_display,
            faults_only=args.shap_faults_only,
            include_titles=include_titles,
            basename='Fig9_SHAP_Beeswarm_Summary',
            formats=args.formats,
            cached_eval=cached_eval
        )

    print("\n" + "=" * 80)
    print(f"ALL REQUESTED FIGURES GENERATED SUCCESSFULLY IN: {args.output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
