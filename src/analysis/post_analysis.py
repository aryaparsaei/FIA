"""
post_analysis.py
Unified Post-Processing & Publication Visualization Suite for the HVAC Fault
Impact Analysis (FIA) & Adaptive Conformal Surrogate Modelling Framework.

Provides:
1. Annual simulation metric extraction (`extract_yearly_metrics`, `calculate_unmet_hours`)
   required by the simulation runner and dataset generator.
2. Single-Simulation Engineering & Paper Visualizations:
   - Fig 3 (`plot_fig3_g36_verification`): 3-pane synchronized operational verification
     of ASHRAE Guideline 36 (G36) sequences:
       (a) System air loop temperatures (RAT, SAT, SAT SP [Cooling Coil Setpoint], MAT, OAT)
           plotted continuously across the 24/7 period with unoccupied (AHU Fan OFF) intervals
           shaded so dead-duct drift during fan-off periods is clearly distinguished from
           active supply air tracking, and 15-min modulating damper sawtooth smoothed cleanly.
       (b) Volume flow fractions & economizer operating regions (OA/SA flow ratio and absolute
           OA flow fraction, with extra headroom above 100% for the legend while capping ticks
           at 0..100%).
       (c) Fan state vs. critical (maximum) zone temperature showing night setup mode
           activation outside operating hours and regular operation during occupied hours.
   - Fig 3.5 (`plot_fig3_5_zone_temperatures`): Annual multi-zone thermal comfort verification
     figure showing all 9 zone air temperatures separated into Occupied hours (vivid/solid colors)
     and Unoccupied hours (light/translucent shade) against horizontal Occupied (solid/dark:
     21°C / 24°C) and Unoccupied (dashed/light: 18°C / 27°C) setpoint reference lines.
   - Supplementary Single-Fault Injection Validation (`plot_supp_single_fault_comparison`,
     `plot_single_simulation_validation`).
3. Multi-Archetype Dataset & Surrogate Prediction Paper Visualizations:
   - Fig 4 (`plot_fig4_single_fault_heatmap`): High-severity single-fault impact heatmap
     across the four target metrics relative to the baseline, with tight colorbar layout.
   - Fig 6 (`plot_fig6_conformal_parity`): 1:1 Parity plots (2x2 grid) depicting point
     predictions and calibrated 90% Error-Dispersion Adaptive ICP intervals.
   - Fig 7 & Fig 7.5 (`plot_fig7_picp_mpiw_categories`): Empirical coverage (PICP) and
     interval sharpness (MPIW) comparison across individual fault categories:
       * Fig 7 compares the Proposed Surrogate (Error-Dispersion Adaptive ICP) against the
         Reference Method (Magnitude-Proportional ICP) without using the word "Baseline".
       * Fig 7.5 (`include_magnitude_icp=False`) plots only the Proposed Surrogate
         (Error-Dispersion Adaptive ICP).
   - Fig 8 (`plot_fig8_interaction_map`): Detailed two-part composite interaction index map
     (14 x 14 Dual System-System in top row, 14 x 4 Cross-Domain System-Zone in bottom row).
   - Fig 8.5 (`plot_fig8_5_category_interaction_map`): Simplified subsystem category-level
     interaction index map (6 x 6 Dual System Categories in top row with zero empty
     off-diagonal cells, and 6 x 4 System-Zone Categories in bottom row) with compact vertical
     spacing between the top and bottom rows.
   - Fig 9 (`plot_fig9_shap_beeswarm`): Complete 18-Fault SHAP summary beeswarm plots
     overlaid on global mean |SHAP| feature importance bars across all four energy and
     comfort surrogates.

Note on Publication Styling:
- By default (`include_titles=False`), figures are generated WITHOUT top figure titles or
  subplot titles so they can be dropped directly into journal manuscripts where captions
  and sub-captions are handled in the text. Clean panel identifiers `(a)`, `(b)`, `(c)`, `(d)`
  are placed discreetly in each subplot, with enlarged publication typography throughout.
"""

import os
import sys
import gc
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
import seaborn as sns

try:
    import shap
    SHAP_AVAILABLE = True
except (ImportError, Exception):
    shap = None  # type: ignore
    SHAP_AVAILABLE = False

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ----------------------------------------------------------------------
# DEFAULT PATHS & CONSTANTS
# ----------------------------------------------------------------------
DEFAULT_BASELINE_CSV = os.path.join('output', 'baseline_default', 'eplusout.csv')
DEFAULT_IDF_PATH = os.path.join('inputs', '9_zones_API_fixed_V26-1.idf')
DEFAULT_EPW_PATH = os.path.join('inputs', 'climates', 'CAN_ON_Ottawa.716280_CWEC.epw')
DEFAULT_DATASET_CSV = os.path.join('output_sim_data', 'multi_archetype_outputs_final.csv')
DEFAULT_MODEL_DIR = os.path.join('output_surrogates')
DEFAULT_FIGURES_DIR = os.path.join('output', 'figures', 'paper')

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

ALL_FAULT_COLS = SYSTEM_FAULT_COLS + ZONE_FAULT_COLS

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

SYSTEM_FAULT_CATEGORIES = {
    'Mixing Box': ['leaky_damper', 'stuck_damper'],
    'Cooling Coil': ['clg_valve_stuck_open', 'clg_valve_stuck_closed'],
    'Heating Coil': ['htg_valve_stuck_open', 'htg_valve_stuck_closed'],
    'Economizer State': ['no_eco_clg', 'high_htg_limit_tmp'],
    'SAT Reset': ['manual_sat_reset', 'fixed_sat'],
    'Operating Mode': ['always_on', 'no_setup', 'unocc_clg_sp_too_low', 'unocc_clg_sp_too_high']
}

FAULT_18_COLS = SYSTEM_FAULT_COLS + list(ZONE_FAULT_GROUPS.keys())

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

SHORT_SYS_LABELS = {
    'leaky_damper': 'OA Dmp Leaky',
    'stuck_damper': 'OA Dmp Stuck',
    'clg_valve_stuck_open': 'Clg Vlv Open',
    'clg_valve_stuck_closed': 'Clg Vlv Clsd',
    'htg_valve_stuck_open': 'Htg Vlv Open',
    'htg_valve_stuck_closed': 'Htg Vlv Clsd',
    'no_eco_clg': 'No Eco Clg',
    'high_htg_limit_tmp': 'High Htg Lmt',
    'manual_sat_reset': 'Inv SAT Rst',
    'fixed_sat': 'Fixed SAT',
    'always_on': 'Fan 24/7 ON',
    'no_setup': 'No Setup',
    'unocc_clg_sp_too_low': 'Unocc SP Low',
    'unocc_clg_sp_too_high': 'Unocc SP High'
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
    """Configures Matplotlib rcParams with enlarged journal-ready typography."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 11.5,
        'axes.labelsize': 12.5,
        'axes.titlesize': 13.0,
        'xtick.labelsize': 11.0,
        'ytick.labelsize': 11.0,
        'legend.fontsize': 10.2,
        'axes.edgecolor': '#333333',
        'axes.linewidth': 0.95,
        'grid.color': '#CCCCCC',
        'grid.linestyle': ':',
        'grid.linewidth': 0.70,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 4.5,
        'ytick.major.size': 4.5,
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
    print(f"  [Saved] {saved_paths[0]} (+ {', '.join(formats[1:])})")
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
    csv_path = output_dir if str(output_dir).endswith('.csv') else os.path.join(output_dir, 'eplusout.csv')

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

        clg_cols = [c for c in df.columns if "Cooling Coil Total Cooling Energy" in c]
        if clg_cols:
            results["annual_cooling_coil_energy_gj"] = float(df[clg_cols].sum().sum() / 1e9)

        htg_coil_cols = [c for c in df.columns if "Heating Coil Heating Energy" in c]
        if htg_coil_cols:
            results["annual_heating_coil_only_gj"] = float(df[htg_coil_cols].sum().sum() / 1e9)

        radiant_cols = [c for c in df.columns if "Baseboard Total Heating Energy" in c]
        total_radiant_j = 0.0
        for col in radiant_cols:
            zone_key = col.split(" BASEBOARD HEAT")[0]
            zone_energy_j = float(df[col].sum())
            results["zone_radiant_breakdown_gj"][f"radiant_{zone_key.lower()}_gj"] = zone_energy_j / 1e9
            total_radiant_j += zone_energy_j
        results["annual_radiant_panels_only_gj"] = total_radiant_j / 1e9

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

        fan_cols = [c for c in df.columns if "Fan Electricity Energy" in c]
        if fan_cols:
            results["annual_fan_electricity_gj"] = float(df[fan_cols].sum().sum() / 1e9)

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
    - `is_night_setup` (Evening/night unoccupied period where AHU fan is triggered ON by Mode 5)
    """
    csv_path = csv_or_dir if str(csv_or_dir).endswith('.csv') else os.path.join(csv_or_dir, 'eplusout.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Simulation output CSV not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    n_rows = len(df)
    freq = '15min' if n_rows >= 35000 else ('h' if n_rows >= 8700 else '15min')
    timestamps = pd.date_range(
        start=f"{year}-01-01 00:15:00" if freq == '15min' else f"{year}-01-01 01:00:00",
        periods=n_rows, freq=freq
    )

    zone_t_cols = [
        f"{z}:Zone Mean Air Temperature [C](TimeStep)"
        for z in ZONES_9 if f"{z}:Zone Mean Air Temperature [C](TimeStep)" in df.columns
    ]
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
        hrs = timestamps.hour
        derived['is_night_setup'] = ((occ_v == 0.0) & (fan_v > 0.5) & ((hrs >= 18) | (hrs < 4))).astype(int)
        derived['is_preocc_cooldown'] = ((occ_v == 0.0) & (fan_v > 0.5) & (hrs >= 4) & (hrs < 10)).astype(int)

    df = pd.concat([df, pd.DataFrame(derived, index=df.index)], axis=1)
    return df


def slice_by_window(df, window_str=None, year=2026):
    """
    Slices a dataframe with a `timestamp` column using a flexible window string:
    - None or 'year' or 'annual' or 'full': Full year (01-01 to 12-31)
    - 'MM-DD:MM-DD' or 'MM/DD:MM/DD' or 'YYYY-MM-DD:YYYY-MM-DD': Inclusive date range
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
            ax.set_xlabel("Simulation Month", fontsize=14.0, fontweight='bold')
    elif span_days > 3.5:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=max(1, int(span_days // 8))))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
        if show_xlabel:
            ax.set_xlabel("Date", fontsize=14.0, fontweight='bold')
    else:
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d\n%H:%M'))
        if show_xlabel:
            ax.set_xlabel("Date & Time", fontsize=14.0, fontweight='bold')


# ----------------------------------------------------------------------
# 3. FIG 3 (3-PANE SYNCHRONIZED AHU G36 VERIFICATION) &
#    FIG 3.5 (ANNUAL 9-ZONE TEMPERATURES VS. SETPOINTS)
# ----------------------------------------------------------------------

def plot_fig3_g36_verification(
    csv_path=DEFAULT_BASELINE_CSV,
    save_dir=DEFAULT_FIGURES_DIR,
    window='05-31:06-07',
    smooth_steps=3,
    include_titles=False,
    basename='Fig3_G36_Operational_Verification',
    formats=('png', 'svg', 'pdf')
):
    """
    Generates Fig 3: 3-pane synchronized operational verification of ASHRAE Guideline 36
    central AHU sequences over a matching time window (`sharex=True`):
      (a) System air loop temperatures: RAT, SAT, SAT SP (Cooling Coil Setpoint), MAT, and OAT.
      (b) Economizer volume flow fractions (OA/SA ratio and absolute OA flow fraction, with
          Supply Fan flow fraction removed and y-axis headroom up to 119% so the legend never
          covers the 100% mark, while ticks are strictly [0, 20, 40, 60, 80, 100]).
      (c) Fan state vs. critical (max) zone temperature showing night setup mode activation
          outside operating hours (>27°C trigger, 24°C hysteresis release) and regular daytime operation.
    """
    set_publication_style()
    df = load_simulation_timeseries(csv_path)
    sub, is_full_year = slice_by_window(df, window)

    fig, axes = plt.subplots(3, 1, figsize=(15.0, 11.5), dpi=300, sharex=True)

    oat_col = 'Environment:Site Outdoor Air Drybulb Temperature [C](TimeStep)'
    rat_col = 'AHU1 RETURN FAN OUTLET:System Node Temperature [C](TimeStep)'
    mat_col = 'AHU1 MIXED AIR OUTLET:System Node Temperature [C](TimeStep)'
    sat_col = 'AHU1 SUPPLY FAN OUTLET:System Node Temperature [C](TimeStep)'
    sat_sp_col = 'AHU1 COOLING COIL OUTLET:System Node Setpoint Temperature [C](TimeStep)'
    fan_col = 'AHUSCH:Schedule Value [](TimeStep)'
    sa_flow_col = 'AHU1 SUPPLY FAN OUTLET:System Node Standard Density Volume Flow Rate [m3/s](TimeStep)'
    oa_flow_col = 'AHU1 OUTSIDE AIR INLET:System Node Standard Density Volume Flow Rate [m3/s](TimeStep)'

    # ------------------------------------------------------------------
    # PANE (a): System Temperatures (RAT, SAT, SAT SP [Clg Coil], MAT, OAT)
    # ------------------------------------------------------------------
    ax_a = axes[0]

    if is_full_year:
        midday = sub[(sub['timestamp'].dt.hour == 14) & (sub['timestamp'].dt.minute == 0) & (sub[fan_col] > 0.5)]
        if len(midday) < 50:
            midday = sub[sub[fan_col] > 0.5]
        ax_a.plot(midday['timestamp'], midday[oat_col], color='#566573', linewidth=1.35, alpha=0.88, label='OAT')
        ax_a.plot(midday['timestamp'], midday[rat_col], color='#E67E22', linewidth=1.5, label='RAT')
        ax_a.plot(midday['timestamp'], midday[mat_col], color='#27AE60', linewidth=1.55, label='MAT')
        ax_a.plot(midday['timestamp'], midday[sat_col], color='#2980B9', linewidth=1.65, label='SAT')
        ax_a.plot(midday['timestamp'], midday[sat_sp_col], color='#C0392B', linestyle='--', linewidth=1.75,
                  label='SAT SP (Clg Coil Setpoint: 12–18°C)')
        ax_a.set_ylim(midday[oat_col].min() - 3.0, max(midday[rat_col].max(), midday[oat_col].max()) + 6.0)
    else:
        fan_off = sub[fan_col].values < 0.5
        if smooth_steps > 1:
            mat_s = sub[mat_col].rolling(smooth_steps, center=True, min_periods=1).mean()
            sat_s = sub[sat_col].rolling(smooth_steps, center=True, min_periods=1).mean()
            rat_s = sub[rat_col].rolling(smooth_steps, center=True, min_periods=1).mean()
        else:
            mat_s = sub[mat_col]
            sat_s = sub[sat_col]
            rat_s = sub[rat_col]

        y_min = min(sub[oat_col].min(), sub[sat_col].min()) - 2.0
        y_max = max(sub[rat_col].max(), sub[oat_col].max()) + 4.8

        ax_a.fill_between(
            sub['timestamp'], y_min, y_max,
            where=fan_off, color='#D5D8DC', alpha=0.38, step='post',
            label='Unoccupied (AHU Fan OFF)'
        )
        ax_a.plot(sub['timestamp'], sub[oat_col], color='#566573', linewidth=1.45, alpha=0.9, label='OAT')
        ax_a.plot(sub['timestamp'], rat_s, color='#E67E22', linewidth=1.55, label='RAT')
        ax_a.plot(sub['timestamp'], mat_s, color='#27AE60', linewidth=1.9, alpha=0.92, label='MAT')
        ax_a.plot(sub['timestamp'], sat_s, color='#2980B9', linewidth=1.65, label='SAT')
        ax_a.plot(sub['timestamp'], sub[sat_sp_col], color='#C0392B', linestyle='--', linewidth=1.75,
                  label='SAT SP (Clg Coil Setpoint)')
        ax_a.set_ylim(y_min, y_max)

    ax_a.set_ylabel("Air Loop Temp. [°C]", fontsize=14.0, fontweight='bold')
    ax_a.tick_params(axis='both', labelsize=12.5)
    ax_a.grid(True)
    ax_a.legend(loc='upper right', ncol=6, fontsize=12.5, columnspacing=0.9, handlelength=1.7, framealpha=0.94)
    ax_a.text(0.012, 0.92, "(a)", transform=ax_a.transAxes, fontsize=15.0, fontweight='bold', va='top',
              bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.88, edgecolor='none'))

    # ------------------------------------------------------------------
    # PANE (b): Economizer Volume Flow Fractions (Supply Fan Flow Fraction Removed;
    #           Y-Axis Headroom to 119% for Legend, Ticks Strictly 0..100%)
    # ------------------------------------------------------------------
    ax_b = axes[1]
    max_sa = max(df[sa_flow_col].max(), 1e-4)

    if is_full_year:
        midday = sub[(sub['timestamp'].dt.hour == 14) & (sub['timestamp'].dt.minute == 0) & (sub[fan_col] > 0.5)]
        oa_frac_design = (midday[oa_flow_col] / max_sa) * 100.0
        oa_ratio_active = midday['oa_fraction_pct']
        t_vec = midday['timestamp']
    else:
        t_vec = sub['timestamp']
        oa_frac_design = (sub[oa_flow_col] / max_sa) * 100.0
        oa_ratio_active = sub['oa_fraction_pct'].rolling(smooth_steps, center=True, min_periods=1).mean()
        oa_ratio_active = np.where(sub[fan_col] > 0.5, oa_ratio_active, 0.0)
        ax_b.fill_between(t_vec, -4, 120, where=(sub[fan_col] < 0.5),
                          color='#D5D8DC', alpha=0.38, step='post', label='Unoccupied (AHU Fan OFF)')

    ax_b.fill_between(t_vec, 0, oa_ratio_active, color='#AED6F1', alpha=0.48,
                      step='post', label='Outdoor Air Fraction ($\\dot{V}_{OA}/\\dot{V}_{SA}$) [%]')
    ax_b.plot(t_vec, oa_ratio_active, color='#1B4F72', linewidth=1.55,
              label='OA / SA Flow Ratio ($\\dot{V}_{OA}/\\dot{V}_{SA}$) [%]')
    ax_b.plot(t_vec, oa_frac_design, color='#D35400', linewidth=1.35, linestyle='--',
              alpha=0.90, label='Abs. OA Flow Fraction ($\\dot{V}_{OA}/\\dot{V}_{SA,\\max}$) [%]')

    ax_b.set_ylabel("Flow Fraction [%]", fontsize=14.0, fontweight='bold')
    ax_b.set_ylim(-4, 128 if is_full_year else 136)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_yticklabels(['0%', '20%', '40%', '60%', '80%', '100%'], fontsize=12.5)
    ax_b.tick_params(axis='x', labelsize=12.5)
    ax_b.grid(True)
    ax_b.legend(
        loc='upper right', ncol=3 if is_full_year else 2,
        fontsize=12.2, columnspacing=0.9, handlelength=1.6, framealpha=0.94
    )
    ax_b.text(0.012, 0.92, "(b)", transform=ax_b.transAxes, fontsize=15.0, fontweight='bold', va='top',
              bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.88, edgecolor='none'))

    # ------------------------------------------------------------------
    # PANE (c): Fan State vs. Critical Zone Temperature (Setup Mode Verification)
    # ------------------------------------------------------------------
    ax_c = axes[2]

    ax_c.plot(sub['timestamp'], sub['max_zone_temp'], color='#C0392B', linewidth=1.7,
              label='Critical (Max) Zone Temp. [°C]', zorder=4)
    ax_c.axhline(27.0, color='#922B21', linestyle='--', linewidth=1.35,
                 label='Unoccupied Setup Trigger (27.0°C)', zorder=3)
    ax_c.axhline(24.0, color='#2874A6', linestyle='-.', linewidth=1.3,
                 label='Occupied CSP & Setup Release (24.0°C)', zorder=3)

    setup_active = sub['is_night_setup'] > 0
    if setup_active.any():
        ax_c.fill_between(
            sub['timestamp'], 18.0, 31.0,
            where=setup_active, color='#F5B7B1', alpha=0.58, step='post',
            label='Mode 5: Night Setup Active (Unoccupied Fan ON)', zorder=1
        )

    preocc_active = sub['is_preocc_cooldown'] > 0
    if preocc_active.any():
        ax_c.fill_between(
            sub['timestamp'], 18.0, 31.0,
            where=preocc_active, color='#AED6F1', alpha=0.50, step='post',
            label='Mode 3: Pre-Occupancy Cool-Down Active', zorder=1
        )

    ax_c.set_ylabel("Critical Zone Temp. [°C]", fontsize=14.0, fontweight='bold', color='#922B21')
    ax_c.set_ylim(19.5, 31.8)
    ax_c.tick_params(axis='both', labelsize=12.5)
    ax_c.grid(True)

    lines_1, labels_1 = ax_c.get_legend_handles_labels()
    if not is_full_year:
        ax_c_fan = ax_c.twinx()
        ax_c_fan.step(sub['timestamp'], sub[fan_col], where='post', color='#2C3E50',
                      linewidth=1.3, alpha=0.85, label='AHU Fan State (0=OFF, 1=ON)')
        ax_c_fan.fill_between(sub['timestamp'], 0, sub[fan_col], step='post',
                              color='#D5D8DC', alpha=0.28, zorder=0)
        ax_c_fan.set_ylabel("Fan State [0/1]", fontsize=14.0, fontweight='bold', color='#2C3E50')
        ax_c_fan.set_ylim(-0.08, 1.52)
        ax_c_fan.set_yticks([0.0, 1.0])
        ax_c_fan.set_yticklabels(['OFF (0)', 'ON (1)'], fontsize=12.5)
        ax_c_fan.grid(False)
        lines_2, labels_2 = ax_c_fan.get_legend_handles_labels()
        lines_1 = lines_1 + lines_2
        labels_1 = labels_1 + labels_2

    ax_c.legend(lines_1, labels_1, loc='upper right', ncol=3,
                fontsize=11.8, columnspacing=0.9, handlelength=1.5, framealpha=0.94)

    ax_c.text(0.012, 0.92, "(c)", transform=ax_c.transAxes, fontsize=15.0, fontweight='bold', va='top',
              bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.88, edgecolor='none'))
    format_time_axis(ax_c, sub, is_full_year, show_xlabel=True)

    if include_titles:
        fig.suptitle("ASHRAE Guideline 36 Central AHU Operational Verification: 15m × 15m Baseline",
                     fontsize=14.5, fontweight='bold', y=0.995)

    plt.tight_layout()
    saved = save_publication_figure(fig, save_dir, basename, formats=formats)
    plt.close(fig)
    return saved


def plot_fig3_5_zone_temperatures(
    csv_path=DEFAULT_BASELINE_CSV,
    save_dir=DEFAULT_FIGURES_DIR,
    window='01-01:12-31',
    include_titles=False,
    basename='Fig3_5_Zone_Temperatures_Comfort',
    formats=('png', 'svg', 'pdf')
):
    """
    Generates Fig 3.5: Annual multi-zone thermal comfort verification figure showing all 9
    zone air temperatures across the full simulation year (or custom window):
      - Occupied Hours (`OCCUPANCY > 0`): Plotted in vivid, solid colors for all 9 zones
        showing tight maintenance within the occupied comfort deadband (21.0°C to 24.0°C).
      - Unoccupied Hours (`OCCUPANCY == 0`): Plotted in a lighter, translucent shade in the
        background so unoccupied temperature drift/setback/setup (between 18.0°C and 27.0°C)
        is immediately distinguishable from occupied operation.
      - Setpoint Reference Lines: Static horizontal lines—solid dark lines for Occupied CSP
        (24.0°C) and Occupied HSP (21.0°C), and dashed lighter lines for Unoccupied Setup CSP
        (27.0°C) and Unoccupied Setback HSP (18.0°C).
    """
    set_publication_style()
    df = load_simulation_timeseries(csv_path)
    sub, is_full_year = slice_by_window(df, window)

    if is_full_year and 'min_zone_temp' in sub.columns:
        # Exclude the initial Jan 1 cold-start anchor transient before zones reach normal operating range
        warm_indices = np.flatnonzero(sub['min_zone_temp'].values >= 17.5)
        if len(warm_indices) > 0 and warm_indices[0] > 0:
            sub = sub.iloc[warm_indices[0]:].copy()

    fig, ax = plt.subplots(figsize=(15.0, 6.4), dpi=300)

    occ_col = 'OCCUPANCY:Schedule Value [](TimeStep)'
    is_occ = sub[occ_col].values > 0.0 if occ_col in sub.columns else np.ones(len(sub), dtype=bool)
    zone_palette = sns.color_palette("tab10", 9)

    if is_full_year:
        # For a full-year view (35,040 steps), plot daily min/max/mean during Unoccupied hours
        # in light pastel/grey-tinted shades, and daily occupied temperatures in vivid solid colors
        df_occ = sub[is_occ].set_index('timestamp')
        df_unocc = sub[~is_occ].set_index('timestamp')

        # 1. Unoccupied hours (light shade in background)
        for idx, z in enumerate(ZONES_9):
            t_col = f"{z}:Zone Mean Air Temperature [C](TimeStep)"
            if t_col in sub.columns:
                u_min = df_unocc[t_col].resample('1D').min()
                u_max = df_unocc[t_col].resample('1D').max()
                ax.plot(u_min.index, u_min.values, color=zone_palette[idx], alpha=0.24, linewidth=0.75, zorder=1)
                ax.plot(u_max.index, u_max.values, color=zone_palette[idx], alpha=0.24, linewidth=0.75, zorder=1)
                if idx == 0:
                    ax.fill_between(
                        u_min.index,
                        df_unocc[[f"{zn}:Zone Mean Air Temperature [C](TimeStep)" for zn in ZONES_9]].min(axis=1).resample('1D').min(),
                        df_unocc[[f"{zn}:Zone Mean Air Temperature [C](TimeStep)" for zn in ZONES_9]].max(axis=1).resample('1D').max(),
                        color='#BDC3C7', alpha=0.26, label='Unoccupied Hours Envelope (All Zones)', zorder=0
                    )

        # 2. Occupied hours (vivid solid colors in foreground)
        for idx, z in enumerate(ZONES_9):
            t_col = f"{z}:Zone Mean Air Temperature [C](TimeStep)"
            if t_col in sub.columns:
                occ_daily = df_occ[t_col].resample('1D').mean()
                lw = 1.5 if z in ('CORE', 'SOUTH', 'SOUTHWEST', 'NORTH') else 1.15
                ax.plot(occ_daily.index, occ_daily.values, color=zone_palette[idx],
                        linewidth=lw, alpha=0.95, label=f"{z.title()} (Occ.)", zorder=3)
    else:
        # For weekly/multi-day window, mask occupied vs unoccupied directly on the 15-min series
        for idx, z in enumerate(ZONES_9):
            t_col = f"{z}:Zone Mean Air Temperature [C](TimeStep)"
            if t_col in sub.columns:
                vals = sub[t_col].values
                occ_series = np.where(is_occ, vals, np.nan)
                unocc_series = np.where(~is_occ, vals, np.nan)
                ax.plot(sub['timestamp'], unocc_series, color=zone_palette[idx],
                        linewidth=1.0, alpha=0.28, linestyle='-', zorder=1,
                        label='Unoccupied Hours (Light Shade)' if idx == 0 else None)
                ax.plot(sub['timestamp'], occ_series, color=zone_palette[idx],
                        linewidth=1.55, alpha=0.95, linestyle='-', zorder=3,
                        label=f"{z.title()} (Occ.)")

    # Static Horizontal Setpoint Lines (Solid/Dark for Occupied, Dashed/Light for Unoccupied)
    ax.axhline(24.0, color='#922B21', linestyle='-', linewidth=1.85, zorder=4,
               label='Occupied CSP (24.0°C)')
    ax.axhline(21.0, color='#1A5276', linestyle='-', linewidth=1.85, zorder=4,
               label='Occupied HSP (21.0°C)')
    ax.axhline(27.0, color='#E67E22', linestyle='--', linewidth=1.4, alpha=0.75, zorder=2,
               label='Unoccupied Setup CSP (27.0°C)')
    ax.axhline(18.0, color='#5DADE2', linestyle='--', linewidth=1.4, alpha=0.75, zorder=2,
               label='Unoccupied Setback HSP (18.0°C)')

    # Light comfort deadband shading between 21°C and 24°C
    ax.axhspan(21.0, 24.0, color='#EAFAF1', alpha=0.35, zorder=0)

    ax.set_ylabel("Zone Air Temp. [°C]", fontsize=14.0, fontweight='bold')
    ax.set_ylim(16.8, 31.6)
    ax.tick_params(axis='both', labelsize=12.5)
    ax.grid(True)
    ax.legend(loc='upper right', ncol=5, fontsize=11.0, columnspacing=0.9, handlelength=1.5, framealpha=0.94)
    format_time_axis(ax, sub, is_full_year, show_xlabel=True)

    if include_titles:
        ax.set_title("Annual Multi-Zone Air Temperature Tracking: Occupied vs. Unoccupied Setpoints",
                     fontsize=13.5, fontweight='bold')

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
    severity_filter='high',
    include_canonical_zones=False,
    include_titles=False,
    basename='Fig4_Single_Fault_Impact_Heatmap',
    formats=('png', 'svg', 'pdf')
):
    """
    Generates Fig 4: Heatmap summary of single-fault impacts across the 4 target metrics
    relative to the fault-free G36 baseline across all 18 fault types.
    """
    set_publication_style()
    df = pd.read_csv(data_path)
    df.columns = [c.strip() for c in df.columns]

    b_map = df[df['scenario_type'] == 'baseline'].set_index('archetype_id')['unmet_occupied_hours']
    df['baseline_unmet_hours'] = df['archetype_id'].map(b_map)
    safe_b = df['baseline_unmet_hours'].replace(0, np.nan)
    df['pct_delta_unmet_hours'] = ((df['delta_unmet_hours'] / safe_b) * 100.0).fillna(0.0)

    t1 = df[df['tier'] == 'Tier 1: Single System']
    t2 = df[df['tier'] == 'Tier 2: Single Zone']

    thresh = 0.75 if str(severity_filter).lower() == 'high' else 0.01

    sys_cat_prefix = {
        'leaky_damper': '[Mixing Box]  ', 'stuck_damper': '[Mixing Box]  ',
        'clg_valve_stuck_open': '[Clg Coil]  ', 'clg_valve_stuck_closed': '[Clg Coil]  ',
        'htg_valve_stuck_open': '[Htg Coil]  ', 'htg_valve_stuck_closed': '[Htg Coil]  ',
        'no_eco_clg': '[Economizer]  ', 'high_htg_limit_tmp': '[Economizer]  ',
        'manual_sat_reset': '[SAT Reset]  ', 'fixed_sat': '[SAT Reset]  ',
        'always_on': '[Oper. Mode]  ', 'no_setup': '[Oper. Mode]  ',
        'unocc_clg_sp_too_low': '[Oper. Mode]  ', 'unocc_clg_sp_too_high': '[Oper. Mode]  '
    }

    rows = []
    row_labels = []

    for sf in SYSTEM_FAULT_COLS:
        sub = t1[t1[sf] >= thresh]
        if len(sub) == 0:
            sub = t1[t1[sf] > 0]
        if len(sub) > 0:
            rows.append([sub[m].mean() for m in TARGET_COLS])
            row_labels.append(f"{sys_cat_prefix.get(sf, '')}{READABLE_NAMES.get(sf, sf)}")

    if include_canonical_zones:
        for zf in ZONE_FAULT_COLS:
            sub = t2[t2[zf] >= thresh]
            if len(sub) == 0:
                sub = t2[t2[zf] > 0]
            if len(sub) > 0:
                rows.append([sub[m].mean() for m in TARGET_COLS])
                row_labels.append(f"[Zone Term.]  {READABLE_NAMES.get(zf, zf)}")
    else:
        for zg_key, z_cols in ZONE_FAULT_GROUPS.items():
            max_z_sev = t2[z_cols].max(axis=1)
            sub = t2[max_z_sev >= thresh]
            if len(sub) == 0:
                sub = t2[max_z_sev > 0]
            if len(sub) > 0:
                rows.append([sub[m].mean() for m in TARGET_COLS])
                z_tag = "[Zone VAV]  " if 'vav' in zg_key else "[Zone Rad.]  "
                row_labels.append(f"{z_tag}{READABLE_NAMES.get(zg_key, zg_key)}")

    mat = pd.DataFrame(rows, index=row_labels, columns=[TARGET_SHORT_LABELS[m] for m in TARGET_COLS])

    fig_h = 9.5 if not include_canonical_zones else 13.5
    fig, ax = plt.subplots(figsize=(9.8, fig_h), dpi=300)

    norm = mcolors.SymLogNorm(linthresh=10.0, linscale=1.0, vmin=-150.0, vmax=1500.0, base=10)
    base_cmap = sns.diverging_palette(240, 15, s=85, l=50, as_cmap=True)
    # Center the diverging colormap strictly at 0.0% so zero-impact cells render pure white
    zero_pos = float(norm(0.0))
    neg_stops = np.linspace(0.0, zero_pos, 128)
    pos_stops = np.linspace(zero_pos, 1.0, 128)[1:]
    neg_colors = base_cmap(np.linspace(0.0, 0.5, 128))
    pos_colors = base_cmap(np.linspace(0.5, 1.0, 128))[1:]
    cmap = mcolors.LinearSegmentedColormap.from_list(
        'centered_symlog_div',
        list(zip(np.concatenate([neg_stops, pos_stops]), np.vstack([neg_colors, pos_colors])))
    )

    im = ax.imshow(mat.values, cmap=cmap, norm=norm, aspect='auto')

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat.iloc[i, j]
            txt_color = 'white' if (val <= -80.0 or val > 120.0) else '#1C2833'
            ax.text(j, i, f"{val:+.1f}%", ha='center', va='center', color=txt_color,
                    fontsize=10.2, fontweight='bold')

    for div_idx in (1.5, 3.5, 5.5, 7.5, 9.5):
        ax.axhline(div_idx, color='#7F8C8D', linewidth=0.6, linestyle=':')
    ax.axhline(len(SYSTEM_FAULT_COLS) - 0.5, color='#1C2833', linewidth=2.2, linestyle='-')

    ax.set_xticks(np.arange(len(TARGET_COLS)))
    ax.set_xticklabels(mat.columns, fontsize=11.2, fontweight='bold')
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=10.5, fontweight='bold')
    ax.tick_params(top=True, bottom=False, labeltop=True, labelbottom=False)
    ax.grid(False)

    cbar = fig.colorbar(im, ax=ax, pad=0.025, fraction=0.045)
    cbar.set_label("Mean Relative Change vs. Baseline [%]", fontsize=11.2, fontweight='bold')
    cbar.set_ticks([-100, -50, -10, 0, 10, 50, 100, 500, 1000])
    cbar.set_ticklabels(['-100%', '-50%', '-10%', '0%', '+10%', '+50%', '+100%', '+500%', '+1000%'])
    cbar.ax.tick_params(labelsize=10.2)

    if include_titles:
        ax.set_title("Single-Fault Relative Impact Summary Across Energy and Comfort Targets",
                     fontsize=13.5, fontweight='bold', pad=25)

    plt.tight_layout()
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

        # Reference Method: Magnitude-Proportional ICP
        s_mag_cal = np.abs(y_cal - f_cal) / (np.abs(f_cal) + epsilon)
        q_mag = calculate_conformal_quantile(s_mag_cal, alpha)
        scale_mag_test = np.abs(f_test) + epsilon
        y_low_mag = f_test - q_mag * scale_mag_test
        y_up_mag = f_test + q_mag * scale_mag_test
        metrics_mag = evaluate_conformal_intervals(y_test, f_test, y_low_mag, y_up_mag, confidence_level, epsilon)

        # Proposed Surrogate: Error-Dispersion Adaptive ICP (matches surrogate_trainer_adaptive_conformal.py)
        sigma_cal = np.maximum(disp_model.predict(X_cal), epsilon)
        sigma_test = np.maximum(disp_model.predict(X_test), epsilon)
        s_disp_cal = np.abs(y_cal - f_cal) / sigma_cal
        q_disp = calculate_conformal_quantile(s_disp_cal, alpha)
        scale_disp_test = sigma_test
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
    calibrated 90% Error-Dispersion Adaptive ICP intervals across all 4 target metrics.
    """
    set_publication_style()
    if cached_eval is None:
        results, _, _, active_targets = _evaluate_icp_on_holdout(data_path, model_dir, confidence_level)
    else:
        results, _, _, active_targets = cached_eval

    conf_pct = int(round(confidence_level * 100))
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 12.2), dpi=300)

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
            fmt='none', ecolor='#7F8C8D', elinewidth=0.85, alpha=0.8, capsize=2.0,
            label=f'{conf_pct}% Adaptive ICP Interval', zorder=1
        )
        ax.scatter(
            y_true[in_interval], y_pred[in_interval],
            color='#1E8449', alpha=0.92, s=22.0, edgecolors='none',
            label=f'Covered ({metrics["PICP_%"]:.1f}%)', zorder=2
        )
        ax.scatter(
            y_true[~in_interval], y_pred[~in_interval],
            color='#C0392B', marker='x', linewidths=1.05, s=19.0, alpha=0.92,
            label=f'Uncovered ({100.0 - metrics["PICP_%"]:.1f}%)', zorder=3
        )
        ax.plot([plot_min, plot_max], [plot_min, plot_max], color='#2C3E50',
                linestyle='--', linewidth=1.25, label='1:1 Parity Line', zorder=4)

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
            verticalalignment='top', fontsize=12.6, linespacing=1.34,
            bbox=dict(boxstyle='round,pad=0.48', facecolor='#F8F9F9', alpha=0.94, edgecolor='#BDC3C7')
        )

        if include_titles:
            ax.set_title(label, fontsize=14.0, fontweight='bold')
        ax.set_xlabel(f"Actual {label}", fontsize=13.8, fontweight='bold')
        ax.set_ylabel(f"Predicted {label}", fontsize=13.8, fontweight='bold')
        ax.tick_params(axis='both', labelsize=12.4)
        ax.grid(True)
        ax.legend(loc='lower right', fontsize=12.0, framealpha=0.94)

    plt.tight_layout()
    saved = save_publication_figure(fig, save_dir, basename, formats=formats)
    plt.close(fig)
    return saved


# ----------------------------------------------------------------------
# 6. FIG 7 & FIG 7.5: EMPIRICAL COVERAGE (PICP) AND INTERVAL SHARPNESS (MPIW)
# ----------------------------------------------------------------------

def _build_all_runs_category_strat_df(results, active_targets, categories, confidence_level=0.90, epsilon=1.0):
    """
    Evaluates PICP and MPIW for each fault category across ALL holdout test runs
    (Single + Dual) where at least one fault in that category is active.
    """
    from src.ml.surrogate_trainer_adaptive_conformal import (
        FAULT_CATEGORY_MAP,
        evaluate_conformal_intervals
    )

    records = []
    for target in active_targets:
        res = results[target]
        X_test = res['X_test']
        y_true = res['y_true']
        y_pred = res['y_pred']

        for cat in categories:
            cat_cols = [c for c, v in FAULT_CATEGORY_MAP.items() if v == cat and c in X_test.columns]
            if not cat_cols:
                continue
            mask = (X_test[cat_cols].sum(axis=1) > 0).values
            if not np.any(mask):
                continue

            for method_key, method_label in [
                ('magnitude', 'Magnitude_Adaptive'),
                ('dispersion', 'Dispersion_Adaptive')
            ]:
                m_res = res[method_key]
                metrics = evaluate_conformal_intervals(
                    y_true[mask], y_pred[mask],
                    m_res['y_lower'][mask], m_res['y_upper'][mask],
                    confidence_level, epsilon
                )
                records.append({
                    'Target_Metric': target,
                    'Method': method_label,
                    'Fault_Category': cat,
                    'N': int(np.sum(mask)),
                    'PICP_%': metrics['PICP_%'],
                    'MPIW': metrics['MPIW']
                })
    return pd.DataFrame(records)


def plot_fig7_picp_mpiw_categories(
    data_path=DEFAULT_DATASET_CSV,
    model_dir=DEFAULT_MODEL_DIR,
    save_dir=DEFAULT_FIGURES_DIR,
    confidence_level=0.90,
    include_magnitude_icp=True,
    include_dual=True,
    include_titles=False,
    basename='Fig7_Category_PICP_MPIW_Comparison',
    formats=('png', 'svg', 'pdf'),
    cached_eval=None
):
    """
    Generates Fig 7 (or Fig 7.5 when `include_magnitude_icp=False`):
    Empirical coverage (PICP) and interval sharpness (MPIW) across all 8 fault categories.

    Terminology & Options:
    - Does NOT use the word "Baseline" (since "Baseline" refers to fault-free G36 operation).
    - Labels the two methods as:
        * `Proposed Surrogate (Error-Dispersion Adaptive ICP)`
        * `Reference Method (Magnitude-Proportional ICP)`
    - When `include_dual=True` (default), each category is evaluated across ALL holdout
      test runs (Single + Dual) where any fault in that category is active (N=286–972).
      When `include_dual=False`, only single-fault holdout runs are included.
    - When `include_magnitude_icp=False` (Fig 7.5), plots only the Proposed Surrogate
      (Error-Dispersion Adaptive ICP) as single centered emerald bars.
    """
    set_publication_style()
    conf_pct = int(round(confidence_level * 100))
    categories = [
        'Mixing Box', 'Cooling Coil', 'Heating Coil', 'State of Operation',
        'SAT Reset', 'Mode of Operation', 'VAV Damper', 'Radiant Panel'
    ]
    short_cats = [
        'Mixing\nBox', 'Cooling\nCoil', 'Heating\nCoil', 'Economizer\nState',
        'SAT\nReset', 'Operating\nMode', 'Zone VAV\nDamper', 'Zone Radiant\nPanel'
    ]

    if include_dual:
        if cached_eval is None:
            cached_eval = _evaluate_icp_on_holdout(data_path, model_dir, confidence_level)
        results, _, _, active_targets = cached_eval
        strat_df = _build_all_runs_category_strat_df(
            results, active_targets, categories, confidence_level=confidence_level
        )
    else:
        report_csv = os.path.join(model_dir, f"conformal_fault_stratified_report_{conf_pct}pct.csv")
        if cached_eval is not None:
            _, strat_df, _, active_targets = cached_eval
        elif os.path.exists(report_csv):
            strat_df = pd.read_csv(report_csv)
            active_targets = TARGET_COLS
        else:
            _, strat_df, _, active_targets = _evaluate_icp_on_holdout(data_path, model_dir, confidence_level)

    fig, axes = plt.subplots(4, 2, figsize=(18.6, 15.0), dpi=300, sharex='col')
    x = np.arange(len(categories))
    width = 0.37 if include_magnitude_icp else 0.52

    for row_idx, target in enumerate(active_targets):
        ax_picp = axes[row_idx, 0]
        ax_mpiw = axes[row_idx, 1]
        sub = strat_df[strat_df['Target_Metric'] == target]
        short_target = TARGET_LABELS[target].replace(' Change [%]', '')

        mag = sub[sub['Method'] == 'Magnitude_Adaptive'].set_index('Fault_Category').reindex(categories)
        disp = sub[sub['Method'] == 'Dispersion_Adaptive'].set_index('Fault_Category').reindex(categories)

        # Left Column: Empirical Coverage (PICP)
        if include_magnitude_icp:
            b_ref = ax_picp.bar(
                x - width / 2, mag['PICP_%'], width,
                color='#D5D8DC', edgecolor='#566573', linewidth=0.95, hatch='///', alpha=0.88,
                label='Reference Method (Magnitude-Proportional ICP)'
            )
            b_prop = ax_picp.bar(
                x + width / 2, disp['PICP_%'], width,
                color='#1E8449', edgecolor='#145A32', linewidth=0.95, alpha=0.95,
                label='Proposed Surrogate (Error-Dispersion Adaptive ICP)'
            )
            for bar in b_ref:
                h = bar.get_height()
                if not np.isnan(h):
                    ax_picp.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.0f}",
                                 ha='center', va='bottom', fontsize=10.8, color='#566573', fontweight='bold')
        else:
            b_prop = ax_picp.bar(
                x, disp['PICP_%'], width,
                color='#1E8449', edgecolor='#145A32', linewidth=1.0, alpha=0.95,
                label='Proposed Surrogate (Error-Dispersion Adaptive ICP)'
            )

        ax_picp.axhline(conf_pct, color='#1F618D', linestyle='--', linewidth=1.6,
                        label=f'Nominal {conf_pct}% Credibility Target')

        for bar in b_prop:
            h = bar.get_height()
            if not np.isnan(h):
                ax_picp.text(bar.get_x() + bar.get_width() / 2.0, h + 1.0, f"{h:.0f}",
                             ha='center', va='bottom', fontsize=11.2, color='#145A32', fontweight='bold')

        ax_picp.set_ylim(52, 113)
        ax_picp.set_ylabel(f"{short_target}\nPICP [%]", fontsize=13.5, fontweight='bold')
        ax_picp.tick_params(axis='y', labelsize=12.5)
        ax_picp.grid(True, axis='y')
        ax_picp.text(0.015, 0.93, f"({chr(97 + 2 * row_idx)})", transform=ax_picp.transAxes,
                     fontsize=14.0, fontweight='bold', va='top',
                     bbox=dict(boxstyle='round,pad=0.18', facecolor='white', alpha=0.88, edgecolor='none'))
        if row_idx == 0:
            ax_picp.legend(loc='lower left', ncol=1, fontsize=11.0, framealpha=0.95)

        # Right Column: Interval Sharpness (MPIW)
        if include_magnitude_icp:
            m_ref = ax_mpiw.bar(
                x - width / 2, mag['MPIW'], width,
                color='#D5D8DC', edgecolor='#566573', linewidth=0.95, hatch='///', alpha=0.88,
                label='Reference Method (Magnitude-Proportional ICP)'
            )
            m_prop = ax_mpiw.bar(
                x + width / 2, disp['MPIW'], width,
                color='#1E8449', edgecolor='#145A32', linewidth=0.95, alpha=0.95,
                label='Proposed Surrogate (Error-Dispersion Adaptive ICP)'
            )
            for bar in m_ref:
                h = bar.get_height()
                if not np.isnan(h) and h > 0:
                    lbl = f"{h:.0f}" if h >= 20 else f"{h:.1f}"
                    ax_mpiw.text(bar.get_x() + bar.get_width() / 2.0, h * 1.10, lbl,
                                 ha='center', va='bottom', fontsize=10.4, color='#566573', fontweight='bold')
            max_w = max(mag['MPIW'].max(), disp['MPIW'].max())
            min_w = min(mag['MPIW'].min(), disp['MPIW'].min())
        else:
            m_prop = ax_mpiw.bar(
                x, disp['MPIW'], width,
                color='#1E8449', edgecolor='#145A32', linewidth=1.0, alpha=0.95,
                label='Proposed Surrogate (Error-Dispersion Adaptive ICP)'
            )
            max_w = disp['MPIW'].max()
            min_w = disp['MPIW'].min()

        ax_mpiw.set_yscale('log')

        for bar in m_prop:
            h = bar.get_height()
            if not np.isnan(h) and h > 0:
                lbl = f"{h:.0f}" if h >= 20 else f"{h:.1f}"
                ax_mpiw.text(bar.get_x() + bar.get_width() / 2.0, h * 1.10, lbl,
                             ha='center', va='bottom', fontsize=10.8, color='#145A32', fontweight='bold')

        ax_mpiw.set_ylim(max(0.8, min_w * 0.5), max_w * 4.2)
        ax_mpiw.set_ylabel(f"{short_target}\nMPIW [%, log]", fontsize=13.5, fontweight='bold')
        ax_mpiw.tick_params(axis='y', labelsize=12.5)
        ax_mpiw.grid(True, axis='y', which='both', alpha=0.45)
        ax_mpiw.text(0.015, 0.93, f"({chr(97 + 2 * row_idx + 1)})", transform=ax_mpiw.transAxes,
                     fontsize=14.0, fontweight='bold', va='top',
                     bbox=dict(boxstyle='round,pad=0.18', facecolor='white', alpha=0.88, edgecolor='none'))

    for col_idx in range(2):
        axes[3, col_idx].set_xticks(x)
        axes[3, col_idx].set_xticklabels(short_cats, fontsize=12.2, fontweight='bold')

    if include_titles:
        fig.suptitle(f"Fault-Category Empirical Coverage (PICP) and Sharpness (MPIW) at {conf_pct}% Nominal Credibility",
                     fontsize=14.0, fontweight='bold', y=0.995)

    plt.tight_layout(w_pad=1.8, h_pad=1.4)
    saved = save_publication_figure(fig, save_dir, basename, formats=formats)
    plt.close(fig)
    return saved


# ----------------------------------------------------------------------
# 7. FIG 8 (DETAILED 14x14 & 14x4 INTERACTION MAP) &
#    FIG 8.5 (SIMPLIFIED 6x6 & 6x4 SUBSYSTEM CATEGORY INTERACTION MAP)
# ----------------------------------------------------------------------

def _compute_tier3_tier5_interactions(data_path=DEFAULT_DATASET_CSV, model_dir=DEFAULT_MODEL_DIR):
    """Helper to compute counterfactual single-fault expectations and interaction residuals for Tiers 3 & 5."""
    df = pd.read_csv(data_path)
    df.columns = [c.strip() for c in df.columns]

    b_map = df[df['scenario_type'] == 'baseline'].set_index('archetype_id')['unmet_occupied_hours']
    df['baseline_unmet_hours'] = df['archetype_id'].map(b_map)
    safe_b = df['baseline_unmet_hours'].replace(0, np.nan)
    df['pct_delta_unmet_hours'] = ((df['delta_unmet_hours'] / safe_b) * 100.0).fillna(0.0)

    t3 = df[df['tier'] == 'Tier 3: Dual System'].copy()
    t5 = df[df['tier'] == 'Tier 5: System-Zone Interaction'].copy()

    m0 = joblib.load(os.path.join(model_dir, f"base_model_{TARGET_COLS[0]}.joblib"))
    feature_cols = list(m0.get_booster().feature_names)

    sys_vals = t3[SYSTEM_FAULT_COLS].values
    active_idx_t3 = [np.where(row > 0)[0] for row in sys_vals]
    X_t3_f1 = t3[feature_cols].copy()
    X_t3_f2 = t3[feature_cols].copy()
    for row_i, idxs in enumerate(active_idx_t3):
        if len(idxs) >= 2:
            f1_col = SYSTEM_FAULT_COLS[idxs[0]]
            f2_col = SYSTEM_FAULT_COLS[idxs[1]]
            X_t3_f1.iloc[row_i, X_t3_f1.columns.get_loc(f2_col)] = 0.0
            X_t3_f2.iloc[row_i, X_t3_f2.columns.get_loc(f1_col)] = 0.0

    X_t5_sys = t5[feature_cols].copy()
    X_t5_sys[ZONE_FAULT_COLS] = 0.0
    X_t5_zone = t5[feature_cols].copy()
    X_t5_zone[SYSTEM_FAULT_COLS] = 0.0

    for target in TARGET_COLS:
        model = joblib.load(os.path.join(model_dir, f"base_model_{target}.joblib"))
        t3[f"interact_{target}"] = t3[target].values - (model.predict(X_t3_f1) + model.predict(X_t3_f2))
        t5[f"interact_{target}"] = t5[target].values - (model.predict(X_t5_sys) + model.predict(X_t5_zone))

    return t3, t5


def plot_fig8_interaction_map(
    data_path=DEFAULT_DATASET_CSV,
    model_dir=DEFAULT_MODEL_DIR,
    save_dir=DEFAULT_FIGURES_DIR,
    include_titles=False,
    basename='Fig8_System_Zone_Interaction_Map',
    formats=('png', 'svg', 'pdf'),
    cached_t3_t5=None
):
    """
    Generates Fig 8: Detailed two-part (2 rows x 4 columns) composite figure showing
    compounding (ΔY > 0) and masking (ΔY < 0) behaviors across all 4 target metrics:
      - Top Row (a)–(d): Concurrent Dual System–System Fault Interactions (Tier 3, 14 x 14)
      - Bottom Row (e)–(h): Concurrent Cross-Domain System–Zone Fault Interactions (Tier 5, 14 x 4)
    """
    set_publication_style()
    t3, t5 = cached_t3_t5 if cached_t3_t5 is not None else _compute_tier3_tier5_interactions(data_path, model_dir)

    short_sys = [SHORT_SYS_LABELS.get(sf, sf) for sf in SYSTEM_FAULT_COLS]
    full_sys = [READABLE_NAMES.get(sf, sf) for sf in SYSTEM_FAULT_COLS]
    zg_keys = list(ZONE_FAULT_GROUPS.keys())
    zg_labels = ['Stuck VAV\nDamper', 'Leaky VAV\nDamper', 'Stuck-Open\nRadiant', 'Stuck-Closed\nRadiant']

    fig, axes = plt.subplots(
        2, 4, figsize=(22.0, 14.5), dpi=300,
        gridspec_kw={'height_ratios': [1.15, 1.0], 'hspace': 0.28, 'wspace': 0.16}
    )
    cmap = sns.diverging_palette(240, 15, s=85, l=50, as_cmap=True)
    cmap.set_bad(color='#EAECEE')

    for idx, target in enumerate(TARGET_COLS):
        ax = axes[0, idx]
        mat3 = pd.DataFrame(np.nan, index=SYSTEM_FAULT_COLS, columns=SYSTEM_FAULT_COLS)
        for i, f1 in enumerate(SYSTEM_FAULT_COLS):
            for j, f2 in enumerate(SYSTEM_FAULT_COLS):
                if i != j:
                    sub = t3[(t3[f1] > 0) & (t3[f2] > 0)]
                    if len(sub) > 0:
                        mat3.loc[f1, f2] = sub[f"interact_{target}"].mean()

        vmax3 = max(abs(np.nanpercentile(mat3.values, 5)), abs(np.nanpercentile(mat3.values, 95)), 5.0)
        norm3 = mcolors.SymLogNorm(linthresh=5.0, linscale=0.8, vmin=-vmax3 * 1.3, vmax=vmax3 * 1.3, base=10)
        im3 = ax.imshow(mat3.values, cmap=cmap, norm=norm3, aspect='auto')

        for i in range(mat3.shape[0]):
            for j in range(mat3.shape[1]):
                val = mat3.iloc[i, j]
                if not np.isnan(val):
                    tc = 'white' if abs(val) > 0.45 * vmax3 else '#1C2833'
                    ax.text(j, i, f"{val:+.0f}", ha='center', va='center',
                            color=tc, fontsize=7.0, fontweight='bold')

        ax.set_xticks(np.arange(len(short_sys)))
        ax.set_xticklabels(short_sys, fontsize=8.8, fontweight='bold', rotation=45, ha='right')
        ax.set_yticks(np.arange(len(short_sys)))
        ax.set_yticklabels(short_sys if idx == 0 else [], fontsize=9.0, fontweight='bold')
        ax.grid(False)

        short_lbl = TARGET_LABELS[target].replace(' Change [%]', '')
        ax.set_xlabel(f"{PANEL_TAGS[idx]} Dual System–System: {short_lbl} $\\Delta Y$ [%]",
                      fontsize=11.0, fontweight='bold', labelpad=8)
        cbar3 = fig.colorbar(im3, ax=ax, orientation='horizontal', pad=0.23, fraction=0.045)
        cbar3.ax.tick_params(labelsize=8.8)

    for idx, target in enumerate(TARGET_COLS):
        ax = axes[1, idx]
        mat5 = pd.DataFrame(np.nan, index=SYSTEM_FAULT_COLS, columns=zg_keys)
        for sf in SYSTEM_FAULT_COLS:
            for zg in zg_keys:
                zcols = ZONE_FAULT_GROUPS[zg]
                sub = t5[(t5[sf] > 0) & (t5[zcols].sum(axis=1) > 0)]
                if len(sub) > 0:
                    mat5.loc[sf, zg] = sub[f"interact_{target}"].mean()

        vmax5 = max(abs(np.nanmin(mat5.values)), abs(np.nanmax(mat5.values)), 2.0)
        norm5 = mcolors.TwoSlopeNorm(vmin=-vmax5, vcenter=0.0, vmax=vmax5)
        im5 = ax.imshow(mat5.values, cmap=cmap, norm=norm5, aspect='auto')

        for i in range(mat5.shape[0]):
            for j in range(mat5.shape[1]):
                val = mat5.iloc[i, j]
                if np.isnan(val):
                    ax.text(j, i, "—", ha='center', va='center', color='#95A5A6', fontsize=9.5)
                else:
                    tc = 'white' if abs(val) > 0.58 * vmax5 else '#1C2833'
                    ax.text(j, i, f"{val:+.1f}%", ha='center', va='center',
                            color=tc, fontsize=9.2, fontweight='bold')

        ax.set_xticks(np.arange(len(zg_labels)))
        ax.set_xticklabels(zg_labels, fontsize=9.8, fontweight='bold', rotation=20, ha='right')
        ax.set_yticks(np.arange(len(full_sys)))
        ax.set_yticklabels(full_sys if idx == 0 else [], fontsize=9.5, fontweight='bold')
        ax.grid(False)

        short_lbl = TARGET_LABELS[target].replace(' Change [%]', '')
        ax.set_xlabel(f"{PANEL_TAGS[idx + 4]} System–Zone: {short_lbl} $\\Delta Y$ [%]",
                      fontsize=11.0, fontweight='bold', labelpad=10)
        cbar5 = fig.colorbar(im5, ax=ax, orientation='horizontal', pad=0.24, fraction=0.045)
        cbar5.ax.tick_params(labelsize=8.8)
        cbar5.set_label("Masking (<0) vs. Compounding (>0) [%]", fontsize=9.2, fontweight='bold')

    if include_titles:
        fig.suptitle("Non-Linear Fault Interaction Maps: Dual System–System (a–d) and Cross-Domain System–Zone (e–h)",
                     fontsize=14.5, fontweight='bold', y=0.995)

    saved = save_publication_figure(fig, save_dir, basename, formats=formats)
    plt.close(fig)
    return saved


def plot_fig8_5_category_interaction_map(
    data_path=DEFAULT_DATASET_CSV,
    model_dir=DEFAULT_MODEL_DIR,
    save_dir=DEFAULT_FIGURES_DIR,
    include_titles=False,
    basename='Fig8_5_Category_Interaction_Map',
    formats=('png', 'svg', 'pdf'),
    cached_t3_t5=None
):
    """
    Generates Fig 8.5: Simplified Subsystem Category-Level Interaction Index Map
    (2 rows x 4 columns) with compact vertical spacing (`hspace=0.14`) and enlarged
    publication typography:
      - Top Row (a)–(d): 6 System Fault Categories x 6 System Fault Categories (Tier 3).
      - Bottom Row (e)–(h): 6 System Fault Categories x 4 Zone Fault Types (Tier 5).
    """
    set_publication_style()
    t3, t5 = cached_t3_t5 if cached_t3_t5 is not None else _compute_tier3_tier5_interactions(data_path, model_dir)

    sys_cat_names = list(SYSTEM_FAULT_CATEGORIES.keys())
    zg_keys = list(ZONE_FAULT_GROUPS.keys())
    zg_labels = ['Stuck VAV\nDamper', 'Leaky VAV\nDamper', 'Stuck-Open\nRadiant', 'Stuck-Closed\nRadiant']

    fig, axes = plt.subplots(
        2, 4, figsize=(21.8, 12.4), dpi=300,
        gridspec_kw={'height_ratios': [1.05, 1.0], 'hspace': 0.20, 'wspace': 0.17}
    )
    cmap = sns.diverging_palette(240, 15, s=85, l=50, as_cmap=True)
    cmap.set_bad(color='#EAECEE')

    # --- TOP ROW (a)–(d): 6 x 6 System Subsystem Category Interactions (Tier 3) ---
    for idx, target in enumerate(TARGET_COLS):
        ax = axes[0, idx]
        mat_cat3 = pd.DataFrame(np.nan, index=sys_cat_names, columns=sys_cat_names)

        for i, cat1 in enumerate(sys_cat_names):
            cols1 = SYSTEM_FAULT_CATEGORIES[cat1]
            mask1 = t3[cols1].sum(axis=1) > 0
            for j, cat2 in enumerate(sys_cat_names):
                if i != j:
                    cols2 = SYSTEM_FAULT_CATEGORIES[cat2]
                    mask2 = t3[cols2].sum(axis=1) > 0
                    sub = t3[mask1 & mask2]
                    if len(sub) > 0:
                        mat_cat3.loc[cat1, cat2] = sub[f"interact_{target}"].mean()

        vmax3 = max(abs(np.nanmin(mat_cat3.values)), abs(np.nanmax(mat_cat3.values)), 5.0)
        norm3 = mcolors.SymLogNorm(linthresh=5.0, linscale=0.8, vmin=-vmax3 * 1.25, vmax=vmax3 * 1.25, base=10)
        im3 = ax.imshow(mat_cat3.values, cmap=cmap, norm=norm3, aspect='auto')

        for i in range(mat_cat3.shape[0]):
            for j in range(mat_cat3.shape[1]):
                val = mat_cat3.iloc[i, j]
                if i == j:
                    ax.text(j, i, "—", ha='center', va='center', color='#7F8C8D', fontsize=13.5, fontweight='bold')
                elif not np.isnan(val):
                    tc = 'white' if abs(val) > 0.45 * vmax3 else '#1C2833'
                    lbl_txt = f"{val:+.0f}%" if abs(val) >= 100 else f"{val:+.1f}%"
                    ax.text(j, i, lbl_txt, ha='center', va='center',
                            color=tc, fontsize=11.8, fontweight='bold')

        ax.set_xticks(np.arange(len(sys_cat_names)))
        ax.set_xticklabels(sys_cat_names, fontsize=15.0, fontweight='bold',
                           rotation=40, ha='right', rotation_mode='anchor')
        ax.set_yticks(np.arange(len(sys_cat_names)))
        ax.set_yticklabels(sys_cat_names if idx == 0 else [], fontsize=15.5, fontweight='bold')
        ax.grid(False)

        short_lbl = (TARGET_LABELS[target]
                     .replace(' Energy Change [%]', '')
                     .replace(' Electricity Change [%]', '')
                     .replace('Unmet Occupied Hours Change [%]', 'Unmet Hours'))
        ax.set_xlabel(f"{PANEL_TAGS[idx]} System Pairs: {short_lbl} $\\Delta Y$ [%]",
                      fontsize=15.6, fontweight='bold', labelpad=7)
        cbar3 = fig.colorbar(im3, ax=ax, orientation='horizontal', pad=0.435, fraction=0.054)
        symlog_ticks = [t for t in [-100, -10, 0, 10, 100] if -vmax3 * 1.25 <= t <= vmax3 * 1.25]
        cbar3.set_ticks(symlog_ticks)
        cbar3.set_ticklabels([
            '$-10^2$' if t == -100 else ('$-10^1$' if t == -10 else ('$0$' if t == 0 else ('$10^1$' if t == 10 else '$10^2$')))
            for t in symlog_ticks
        ])
        cbar3.ax.tick_params(labelsize=14.2)

    # --- BOTTOM ROW (e)–(h): 6 System Categories x 4 Zone Fault Types (Tier 5) ---
    for idx, target in enumerate(TARGET_COLS):
        ax = axes[1, idx]
        mat_cat5 = pd.DataFrame(np.nan, index=sys_cat_names, columns=zg_keys)

        for cat1 in sys_cat_names:
            cols1 = SYSTEM_FAULT_CATEGORIES[cat1]
            mask1 = t5[cols1].sum(axis=1) > 0
            for zg in zg_keys:
                zcols = ZONE_FAULT_GROUPS[zg]
                mask2 = t5[zcols].sum(axis=1) > 0
                sub = t5[mask1 & mask2]
                if len(sub) > 0:
                    mat_cat5.loc[cat1, zg] = sub[f"interact_{target}"].mean()

        vmax5 = max(abs(np.nanmin(mat_cat5.values)), abs(np.nanmax(mat_cat5.values)), 2.0)
        norm5 = mcolors.TwoSlopeNorm(vmin=-vmax5, vcenter=0.0, vmax=vmax5)
        im5 = ax.imshow(mat_cat5.values, cmap=cmap, norm=norm5, aspect='auto')

        for i in range(mat_cat5.shape[0]):
            for j in range(mat_cat5.shape[1]):
                val = mat_cat5.iloc[i, j]
                if np.isnan(val):
                    ax.text(j, i, "—", ha='center', va='center', color='#95A5A6', fontsize=13.0)
                else:
                    tc = 'white' if abs(val) > 0.58 * vmax5 else '#1C2833'
                    ax.text(j, i, f"{val:+.1f}%", ha='center', va='center',
                            color=tc, fontsize=12.5, fontweight='bold')

        ax.set_xticks(np.arange(len(zg_labels)))
        ax.set_xticklabels(zg_labels, fontsize=15.0, fontweight='bold',
                           rotation=38, ha='right', rotation_mode='anchor')
        ax.set_yticks(np.arange(len(sys_cat_names)))
        ax.set_yticklabels(sys_cat_names if idx == 0 else [], fontsize=15.5, fontweight='bold')
        ax.grid(False)

        short_lbl = (TARGET_LABELS[target]
                     .replace(' Energy Change [%]', '')
                     .replace(' Electricity Change [%]', '')
                     .replace('Unmet Occupied Hours Change [%]', 'Unmet Hours'))
        ax.set_xlabel(f"{PANEL_TAGS[idx + 4]} System–Zone: {short_lbl} $\\Delta Y$ [%]",
                      fontsize=15.6, fontweight='bold', labelpad=7)
        cbar5 = fig.colorbar(im5, ax=ax, orientation='horizontal', pad=0.425, fraction=0.054)
        cbar5.ax.tick_params(labelsize=14.2)
        cbar5.set_label("Masking (<0) vs. Compounding (>0) [%]", fontsize=15.0, fontweight='bold', labelpad=6)

    if include_titles:
        fig.suptitle("Subsystem Category Interaction Index Maps: System–System (a–d) and System–Zone (e–h)",
                     fontsize=14.5, fontweight='bold', y=0.995)

    saved = save_publication_figure(fig, save_dir, basename, formats=formats)
    plt.close(fig)
    return saved


# ----------------------------------------------------------------------
# 8. FIG 9: COMPLETE 18-FAULT SHAP BEESWARM + GLOBAL IMPORTANCE BARS
#    (ZONE ORIENTATIONS AGGREGATED BY FAULT TYPE)
# ----------------------------------------------------------------------

def plot_fig9_shap_beeswarm(
    data_path=DEFAULT_DATASET_CSV,
    model_dir=DEFAULT_MODEL_DIR,
    save_dir=DEFAULT_FIGURES_DIR,
    aggregate_zone_orientations=True,
    include_titles=False,
    basename='Fig9_SHAP_Beeswarm_Summary',
    formats=('png', 'svg', 'pdf'),
    cached_eval=None
):
    """
    Generates Fig 9: Complete 18-Fault SHAP summary plots (2x2 publication grid) across
    all 4 targets with enlarged publication typography.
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
    raw_cols = list(X_test_raw.columns)

    fig, axes = plt.subplots(2, 2, figsize=(16.6, 14.8), dpi=300)

    for idx, (ax, target) in enumerate(zip(axes.flat, active_targets)):
        model = results[target]['base_model']
        explainer = shap.TreeExplainer(model)
        sv_full = explainer(X_test_raw)

        if aggregate_zone_orientations:
            shap_18 = np.zeros((len(X_test_raw), len(FAULT_18_COLS)), dtype=float)
            data_18 = np.zeros((len(X_test_raw), len(FAULT_18_COLS)), dtype=float)
            names_18 = [READABLE_NAMES.get(c, c) for c in FAULT_18_COLS]

            for j, f_col in enumerate(FAULT_18_COLS):
                if f_col in SYSTEM_FAULT_COLS:
                    c_idx = raw_cols.index(f_col)
                    shap_18[:, j] = sv_full.values[:, c_idx]
                    data_18[:, j] = X_test_raw[f_col].values
                else:
                    z_cols = ZONE_FAULT_GROUPS[f_col]
                    z_idxs = [raw_cols.index(zc) for zc in z_cols]
                    shap_18[:, j] = sv_full.values[:, z_idxs].sum(axis=1)
                    data_18[:, j] = X_test_raw[z_cols].max(axis=1).values

            sv_plot = shap.Explanation(
                values=shap_18,
                base_values=sv_full.base_values,
                data=data_18,
                feature_names=names_18
            )
            max_disp = 18
        else:
            col_indices = [raw_cols.index(c) for c in ALL_FAULT_COLS]
            sv_plot = sv_full[:, col_indices]
            sv_plot.feature_names = [READABLE_NAMES.get(c, c) for c in ALL_FAULT_COLS]
            max_disp = 20

        mean_abs_shap = np.abs(sv_plot.values).mean(axis=0)
        name_to_mean = dict(zip(sv_plot.feature_names, mean_abs_shap))

        plt.sca(ax)
        shap.plots.beeswarm(
            sv_plot, max_display=max_disp, show=False, plot_size=None, color_bar=True
        )

        # Overlay global Mean |SHAP| horizontal bars on a secondary top x-axis
        yticks = ax.get_yticks()
        ytick_labels = [t.get_text() for t in ax.get_yticklabels()]
        bar_vals = [float(name_to_mean.get(lbl, 0.0)) for lbl in ytick_labels]

        ax_top = ax.twiny()
        ax_top.barh(
            yticks, bar_vals, height=0.62,
            color='#BDC3C7', edgecolor='#7F8C8D', linewidth=0.70, alpha=0.35, zorder=0,
            label='Global Mean |SHAP| Importance'
        )
        ax_top.set_xlim(0, max(bar_vals) * 1.22 if max(bar_vals) > 0 else 1.0)
        ax_top.set_xlabel("Global Feature Importance (Mean |SHAP| [%])",
                          fontsize=16.0, fontweight='bold', color='#566573', labelpad=9)
        ax_top.tick_params(axis='x', labelsize=14.6, colors='#566573')
        ax_top.grid(False)

        short_lbl = TARGET_LABELS[target].replace('Unmet Occupied Hours', 'Unmet Hours')
        ax.set_xlabel(f"{PANEL_TAGS[idx]} SHAP Value ({short_lbl})",
                      fontsize=15.8, fontweight='bold', labelpad=10)
        ax.tick_params(axis='y', labelsize=15.4)
        ax.tick_params(axis='x', labelsize=14.4)
        if include_titles:
            ax.set_title(short_lbl, fontsize=16.0, fontweight='bold')

    # Enlarge SHAP colorbar labels ("Feature value", "High", "Low")
    for extra_ax in fig.axes:
        if extra_ax not in axes.flat and extra_ax.get_ylabel() == 'Feature value':
            extra_ax.set_ylabel('Feature value', fontsize=15.2, fontweight='bold')
            extra_ax.tick_params(labelsize=14.0)

    plt.tight_layout(pad=1.2, w_pad=2.0, h_pad=2.2)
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

    for z in ZONES_9:
        col = f"{z}:Zone Mean Air Temperature [C](TimeStep)"
        if col in df_slice.columns:
            axs[0, 0].plot(df_slice['timestamp'], df_slice[col], label=z.title(), alpha=0.65, linewidth=0.9)
    axs[0, 0].set_ylabel("Zone Temp. [°C]", fontweight='bold')
    axs[0, 0].grid(True)
    format_time_axis(axs[0, 0], df_slice, is_full_year)

    oat_c = 'Environment:Site Outdoor Air Drybulb Temperature [C](TimeStep)'
    rat_c = 'AHU1 RETURN FAN OUTLET:System Node Temperature [C](TimeStep)'
    mat_c = 'AHU1 MIXED AIR OUTLET:System Node Temperature [C](TimeStep)'
    sat_c = 'AHU1 SUPPLY FAN OUTLET:System Node Temperature [C](TimeStep)'
    sat_sp_c = 'AHU1 COOLING COIL OUTLET:System Node Setpoint Temperature [C](TimeStep)'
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
    window='05-31:06-07',
    include_titles=False,
    basename='Supp_Single_Fault_Comparison',
    formats=('png', 'svg', 'pdf')
):
    """
    Supplementary Visualization: Compares a single fault injection simulation against the
    fault-free 15m x 15m baseline over any selected date window alongside annual totals.
    """
    set_publication_style()
    df_base = load_simulation_timeseries(baseline_csv)
    df_fault = load_simulation_timeseries(fault_csv_or_dir)

    sub_b, full_b = slice_by_window(df_base, window)
    sub_f, _ = slice_by_window(df_fault, window)

    m_base = extract_yearly_metrics(baseline_csv)
    m_fault = extract_yearly_metrics(fault_csv_or_dir)

    fig = plt.figure(figsize=(15.5, 9.8), dpi=300)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.65, 1.0], hspace=0.28, wspace=0.25)

    ax_sat = fig.add_subplot(gs[0, 0])
    ax_oa = fig.add_subplot(gs[1, 0], sharex=ax_sat)
    ax_zt = fig.add_subplot(gs[2, 0], sharex=ax_sat)
    ax_bar = fig.add_subplot(gs[:, 1])

    sat_c = 'AHU1 SUPPLY FAN OUTLET:System Node Temperature [C](TimeStep)'
    fan_c = 'AHUSCH:Schedule Value [](TimeStep)'
    ax_sat.fill_between(sub_b['timestamp'], -10, 40, where=(sub_b[fan_c] < 0.5),
                        color='#D5D8DC', alpha=0.35, step='post', label='Unoccupied (Fan OFF)')
    ax_sat.plot(sub_b['timestamp'], sub_b[sat_c], color='#2980B9', linewidth=1.4, label='Baseline SAT')
    ax_sat.plot(sub_f['timestamp'], sub_f[sat_c], color='#C0392B', linestyle='--', linewidth=1.4, label='Faulted SAT')
    ax_sat.set_ylim(min(sub_b[sat_c].min(), sub_f[sat_c].min()) - 1.5,
                    max(sub_b[sat_c].max(), sub_f[sat_c].max()) + 2.5)
    ax_sat.set_ylabel("SAT [°C]", fontweight='bold')
    ax_sat.legend(loc='upper right', fontsize=9.8)
    ax_sat.grid(True)
    ax_sat.text(0.015, 0.90, "(a)", transform=ax_sat.transAxes, fontweight='bold')

    ax_oa.plot(sub_b['timestamp'], sub_b['oa_fraction_pct'], color='#27AE60', linewidth=1.35, label='Baseline OA Fraction')
    ax_oa.plot(sub_f['timestamp'], sub_f['oa_fraction_pct'], color='#D35400', linestyle='--', linewidth=1.35, label='Faulted OA Fraction')
    ax_oa.set_ylabel("OA Fraction [%]", fontweight='bold')
    ax_oa.set_ylim(-5, 118)
    ax_oa.set_yticks([0, 20, 40, 60, 80, 100])
    ax_oa.legend(loc='upper right', fontsize=9.8)
    ax_oa.grid(True)
    ax_oa.text(0.015, 0.90, "(b)", transform=ax_oa.transAxes, fontweight='bold')

    ax_zt.plot(sub_b['timestamp'], sub_b['max_zone_temp'], color='#1F618D', linewidth=1.35, label='Baseline Max Zone Temp.')
    ax_zt.plot(sub_f['timestamp'], sub_f['max_zone_temp'], color='#922B21', linestyle='--', linewidth=1.35, label='Faulted Max Zone Temp.')
    ax_zt.set_ylabel("Max Zone Temp. [°C]", fontweight='bold')
    ax_zt.legend(loc='upper right', fontsize=9.8)
    ax_zt.grid(True)
    ax_zt.text(0.015, 0.90, "(c)", transform=ax_zt.transAxes, fontweight='bold')
    format_time_axis(ax_zt, sub_b, full_b, show_xlabel=True)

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
                    f"{h:.1f}", ha='center', va='bottom', fontsize=9.5, fontweight='bold')
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(cats, fontweight='bold')
    ax_bar.set_ylabel("Annual Cumulative Metric", fontweight='bold')
    ax_bar.legend(loc='upper right', fontsize=10.0)
    ax_bar.grid(True, axis='y')
    ax_bar.text(0.02, 0.96, "(d)", transform=ax_bar.transAxes, fontweight='bold')

    if include_titles:
        fig.suptitle(f"Single-Fault Operational & Annual Impact Comparison ({basename})",
                     fontsize=14.0, fontweight='bold', y=0.995)

    saved = save_publication_figure(fig, save_dir, basename, formats=formats)
    plt.close(fig)
    return saved


def plot_sample_fault_impact(
    surrogate_inputs,
    model_dir=DEFAULT_MODEL_DIR,
    save_dir=DEFAULT_FIGURES_DIR,
    basename='Fig12_Illustrative_Impacts_Only',
    formats=('png', 'svg'),
    energy_xlim=(-26, 75),
    comfort_xlim=(-60, 700),
    figsize=(7.8, 10.8),
    title='Predicted Annual Impacts &\n90% Conformal Intervals'
):
    """
    Runs the trained XGBoost surrogates and Error-Dispersion Adaptive ICP models
    for a given dictionary of surrogate inputs (unspecified fault flags default to 0.0)
    and plots the resulting point estimates and 90% prediction intervals.
    """
    import json
    import joblib
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D

    set_publication_style()
    plt.rcParams['svg.fonttype'] = 'none'
    plt.rcParams['mathtext.fontset'] = 'dejavusans'
    plt.rcParams['mathtext.default'] = 'bf'

    target_specs = [
        ('pct_delta_cooling', 'Cooling Energy\n(%$\\Delta E_{\\mathrm{clg}}$)', '#c53030'),
        ('pct_delta_heating', 'Heating Energy\n(%$\\Delta E_{\\mathrm{htg}}$)', '#4a5568'),
        ('pct_delta_fan', 'Fan Electricity\n(%$\\Delta E_{\\mathrm{fan}}$)', '#2b6cb0'),
        ('pct_delta_unmet_hours', 'Occupied Unmet\nHours (%$\\Delta U_{\\mathrm{occ}}$)', '#dd6b20'),
    ]

    preds = {}
    for tkey, tlabel, tcol in target_specs:
        meta_path = os.path.join(model_dir, f'conformal_metadata_{tkey}.json')
        base_path = os.path.join(model_dir, f'base_model_{tkey}.joblib')
        disp_path = os.path.join(model_dir, f'dispersion_model_{tkey}.joblib')
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        feats = meta['feature_names']
        row = {fn: float(surrogate_inputs.get(fn, 0.0)) for fn in feats}
        X = pd.DataFrame([row])[feats]

        base_m = joblib.load(base_path)
        disp_m = joblib.load(disp_path)
        y_hat = float(base_m.predict(X)[0])
        sigma = float(disp_m.predict(X)[0])
        eps = float(meta.get('epsilon', 1.0))
        q90 = float(meta['q_hat_dispersion_90'])
        half_w = q90 * max(sigma, eps)
        preds[tkey] = {
            'label': tlabel,
            'color': tcol,
            'point': y_hat,
            'low': y_hat - half_w,
            'high': y_hat + half_w,
            'half_width': half_w,
        }

    fig = plt.figure(figsize=figsize, dpi=300)
    gs = GridSpec(2, 1, height_ratios=[2.15, 1.0], hspace=0.42,
                  left=0.30, right=0.97, top=0.90, bottom=0.10)

    # --- TOP PANEL: Energy Impacts ---
    ax_e = fig.add_subplot(gs[0, 0])
    if title:
        ax_e.set_title(title, fontsize=20.5, fontweight='bold', loc='left', pad=14, color='#1a202c')

    e_keys = ['pct_delta_fan', 'pct_delta_heating', 'pct_delta_cooling']
    y_pos = np.arange(len(e_keys))
    ax_e.axvline(0, color='#4a5568', linestyle='--', linewidth=1.6, zorder=1)
    ax_e.axvspan(energy_xlim[0], 0, color='#edf2f7', alpha=0.45, zorder=0)

    for i, k in enumerate(e_keys):
        r = preds[k]
        ax_e.plot([r['low'], r['high']], [i, i], color=r['color'], lw=6.5, solid_capstyle='round', alpha=0.85, zorder=3)
        ax_e.plot([r['low'], r['low']], [i - 0.13, i + 0.13], color=r['color'], lw=2.8, zorder=3)
        ax_e.plot([r['high'], r['high']], [i - 0.13, i + 0.13], color=r['color'], lw=2.8, zorder=3)
        ax_e.scatter(r['point'], i, color='white', edgecolor=r['color'], s=125, linewidth=3.0, zorder=4)
        txt = f"{r['point']:+.1f}% [{r['low']:+.1f}%, {r['high']:+.1f}%]"
        if r['high'] > 0.65 * energy_xlim[1]:
            ax_e.text(r['point'], i - 0.25, txt, va='top', ha='center', fontsize=15.8, fontweight='bold', color=r['color'],
                      bbox=dict(facecolor='white', edgecolor='none', pad=1.5, alpha=0.90), zorder=5)
        else:
            x_txt = max(r['high'] + 3.0, 3.0)
            ax_e.text(x_txt, i, txt, va='center', ha='left', fontsize=15.8, fontweight='bold', color=r['color'],
                      bbox=dict(facecolor='white', edgecolor='none', pad=1.5, alpha=0.90), zorder=5)

    legend_handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='white', markeredgecolor='#2d3748',
               markeredgewidth=2.8, markersize=10.0, label='Point Prediction'),
        Line2D([0], [0], color='#2d3748', lw=5.5, alpha=0.85, label='90% Conformal PI'),
    ]
    ax_e.legend(handles=legend_handles, loc='lower right', frameon=True, facecolor='white',
                edgecolor='#cbd5e0', fontsize=14.8)

    ax_e.set_yticks(y_pos)
    ax_e.set_yticklabels([preds[k]['label'] for k in e_keys], fontsize=17.2, fontweight='bold')
    ax_e.set_xlim(*energy_xlim)
    ax_e.set_ylim(-0.62, 2.55)
    ax_e.set_xlabel('Annual Energy Change vs. G36 Baseline [%]', fontsize=17.5, fontweight='bold', labelpad=8)
    ax_e.grid(axis='x', linestyle=':', alpha=0.55)
    ax_e.spines['top'].set_visible(False)
    ax_e.spines['right'].set_visible(False)
    ax_e.tick_params(axis='x', labelsize=15.8)

    # --- BOTTOM PANEL: Comfort Impact ---
    ax_u = fig.add_subplot(gs[1, 0])
    ru = preds['pct_delta_unmet_hours']
    ax_u.axvline(0, color='#4a5568', linestyle='--', linewidth=1.6, zorder=1)
    ax_u.axvspan(comfort_xlim[0], 0, color='#edf2f7', alpha=0.45, zorder=0)
    ax_u.plot([ru['low'], ru['high']], [0, 0], color=ru['color'], lw=6.5, solid_capstyle='round', alpha=0.85, zorder=3)
    ax_u.plot([ru['low'], ru['low']], [-0.14, 0.14], color=ru['color'], lw=2.8, zorder=3)
    ax_u.plot([ru['high'], ru['high']], [-0.14, 0.14], color=ru['color'], lw=2.8, zorder=3)
    ax_u.scatter(ru['point'], 0, color='white', edgecolor=ru['color'], s=128, linewidth=3.0, zorder=4)
    ax_u.text(max(ru['point'], 0.38 * comfort_xlim[1]), 0.25,
              f"{ru['point']:+.1f}% [90% PI: {ru['low']:+.1f}% to {ru['high']:+.1f}%]",
              va='bottom', ha='center', fontsize=15.8, fontweight='bold', color='#9c4221',
              bbox=dict(facecolor='white', edgecolor='none', pad=1.5, alpha=0.90), zorder=5)

    ax_u.set_yticks([0])
    ax_u.set_yticklabels([ru['label']], fontsize=17.2, fontweight='bold')
    ax_u.set_xlim(*comfort_xlim)
    ax_u.set_xticks([0, 150, 300, 450, 600])
    ax_u.set_ylim(-0.55, 0.72)
    ax_u.set_xlabel('Annual Occupied Unmet Hours Change\nvs. G36 Baseline [%]', fontsize=17.5, fontweight='bold', labelpad=8)
    ax_u.grid(axis='x', linestyle=':', alpha=0.55)
    ax_u.spines['top'].set_visible(False)
    ax_u.spines['right'].set_visible(False)
    ax_u.tick_params(axis='x', labelsize=15.8)

    saved = save_publication_figure(fig, save_dir, basename, formats=formats)
    plt.close(fig)
    return saved, preds


# ----------------------------------------------------------------------
# 10. COMMAND-LINE INTERFACE (CLI)
# ----------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified Post-Analysis & Journal Figure Generator for the FIA Framework."
    )
    parser.add_argument(
        "--figures", nargs='+', default=['all'],
        choices=['all', 'fig3', 'fig3.5', 'fig4', 'fig6', 'fig7', 'fig7.5', 'fig8', 'fig8.5', 'fig9', 'supp'],
        help="Which figures to generate (default: all -> fig3 fig3.5 fig4 fig6 fig7 fig7.5 fig8 fig8.5 fig9)."
    )
    parser.add_argument("--baseline-csv", default=DEFAULT_BASELINE_CSV,
                        help="Path to 15m x 15m fault-free baseline eplusout.csv for Fig 3 & Fig 3.5.")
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

    # Parametric Window Controls for Fig 3 and Fig 3.5
    parser.add_argument("--window", default="05-31:06-07",
                        help="Synchronized date window for all 3 panes of Fig 3 (default: '05-31:06-07').")
    parser.add_argument("--zone-window", default="01-01:12-31",
                        help="Date window for Fig 3.5 9-Zone Temperatures vs Setpoints (default: '01-01:12-31' annual).")
    parser.add_argument("--smooth-steps", type=int, default=3,
                        help="Rolling window steps (15-min) for smoothing damper step jitter in Fig 3(a,b) (default: 3).")

    # Parametric Surrogate & Formatting Controls
    parser.add_argument("--severity-filter", default="high", choices=['high', 'all'],
                        help="Severity filter for Fig 4 single-fault heatmap ('high' >= 0.75 or 'all'; default: 'high').")
    parser.add_argument("--confidence", type=float, default=0.90,
                        help="Nominal conformal prediction confidence level (default: 0.90).")
    parser.add_argument("--fig7-dispersion-only", action="store_true",
                        help="If set, Fig 7 omits the Magnitude-Proportional ICP reference bars and shows only Error-Dispersion ICP.")
    parser.add_argument("--fig7-single-only", action="store_true",
                        help="If set, Fig 7 and Fig 7.5 stratify each category using only single-fault holdout runs instead of all active runs (Single + Dual).")
    parser.add_argument("--shap-split-orientations", action="store_true",
                        help="If set, Fig 9 displays the 16 canonical zone orientations separately instead of the 18 fault types.")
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

    # 1. Single-Simulation Visuals (Fig 3, Fig 3.5 & Optional Supplementary Fault Comparison)
    if run_all or 'fig3' in figs or 'fig3.5' in figs:
        if args.run_baseline or not os.path.exists(args.baseline_csv):
            from src.simulation.runner_single import run_single_simulation
            out_dir = os.path.dirname(args.baseline_csv) or os.path.join('output', 'baseline_default')
            print(f"\n[Simulating] Running 15m x 15m fault-free baseline in {out_dir}...")
            run_single_simulation(
                epw_file=DEFAULT_EPW_PATH,
                idf_file=DEFAULT_IDF_PATH,
                output_dir=out_dir
            )

    if run_all or 'fig3' in figs:
        print("\n[Generating Fig 3] 3-pane synchronized operational verification of G36 sequences...")
        plot_fig3_g36_verification(
            csv_path=args.baseline_csv,
            save_dir=args.output_dir,
            window=args.window,
            smooth_steps=args.smooth_steps,
            include_titles=include_titles,
            basename='Fig3_G36_Operational_Verification',
            formats=args.formats
        )
        if str(args.window).lower() not in ('year', 'annual', 'full', '01-01:12-31'):
            plot_fig3_g36_verification(
                csv_path=args.baseline_csv,
                save_dir=args.output_dir,
                window='01-01:12-31',
                smooth_steps=args.smooth_steps,
                include_titles=include_titles,
                basename='Fig3_G36_Operational_Verification_Annual',
                formats=args.formats
            )

    if run_all or 'fig3.5' in figs:
        print("\n[Generating Fig 3.5] Annual 9-zone air temperatures vs. occupied/unoccupied setpoints...")
        plot_fig3_5_zone_temperatures(
            csv_path=args.baseline_csv,
            save_dir=args.output_dir,
            window=args.zone_window,
            include_titles=include_titles,
            basename='Fig3_5_Zone_Temperatures_Comfort',
            formats=args.formats
        )

    if 'supp' in figs or args.supp_fault_csv or args.run_supp_fault:
        fault_csv = args.supp_fault_csv
        if args.run_supp_fault:
            from src.simulation.runner_single import run_single_simulation
            supp_dir = os.path.join('output', f"supp_{args.run_supp_fault}_sev{args.supp_severity:.2f}")
            print(f"\n[Simulating] Running supplementary single fault '{args.run_supp_fault}' (sev={args.supp_severity})...")
            run_single_simulation(
                epw_file=DEFAULT_EPW_PATH,
                idf_file=DEFAULT_IDF_PATH,
                output_dir=supp_dir,
                fault_config={args.run_supp_fault: args.supp_severity}
            )
            fault_csv = os.path.join(supp_dir, 'eplusout.csv')
        if fault_csv and os.path.exists(fault_csv):
            print("\n[Generating Supplementary Plot] Single-fault vs. baseline validation...")
            plot_supp_single_fault_comparison(
                fault_csv_or_dir=fault_csv,
                baseline_csv=args.baseline_csv,
                save_dir=args.output_dir,
                window=args.window,
                include_titles=include_titles,
                basename=f"Supp_Single_Fault_{os.path.basename(os.path.dirname(fault_csv))}",
                formats=args.formats
            )

    # 2. Dataset & Surrogate Prediction Visuals (Figs 4, 6, 7, 7.5, 8, 8.5, 9)
    if run_all or 'fig4' in figs:
        print(f"\n[Generating Fig 4] Heatmap summary of single-fault impacts (severity_filter={args.severity_filter})...")
        plot_fig4_single_fault_heatmap(
            data_path=args.dataset,
            save_dir=args.output_dir,
            severity_filter=args.severity_filter,
            include_canonical_zones=False,
            include_titles=include_titles,
            basename='Fig4_Single_Fault_Impact_Heatmap',
            formats=args.formats
        )

    need_icp_eval = run_all or bool(figs.intersection({'fig6', 'fig7', 'fig7.5', 'fig9'}))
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
        print("\n[Generating Fig 7] Empirical coverage (PICP) & sharpness (MPIW) comparison...")
        plot_fig7_picp_mpiw_categories(
            data_path=args.dataset,
            model_dir=args.models,
            save_dir=args.output_dir,
            confidence_level=args.confidence,
            include_magnitude_icp=not args.fig7_dispersion_only,
            include_dual=not args.fig7_single_only,
            include_titles=include_titles,
            basename='Fig7_Category_PICP_MPIW_Comparison',
            formats=args.formats,
            cached_eval=cached_eval
        )

    if run_all or 'fig7.5' in figs:
        print("\n[Generating Fig 7.5] Dispersion-only empirical coverage (PICP) & sharpness (MPIW)...")
        plot_fig7_picp_mpiw_categories(
            data_path=args.dataset,
            model_dir=args.models,
            save_dir=args.output_dir,
            confidence_level=args.confidence,
            include_magnitude_icp=False,
            include_dual=not args.fig7_single_only,
            include_titles=include_titles,
            basename='Fig7_5_Category_PICP_MPIW_DispersionOnly',
            formats=args.formats,
            cached_eval=cached_eval
        )

    need_t3_t5 = run_all or bool(figs.intersection({'fig8', 'fig8.5'}))
    cached_t3_t5 = None
    if need_t3_t5:
        print("\n[Evaluating Interactions] Computing Tier 3 and Tier 5 counterfactual interaction residuals...")
        cached_t3_t5 = _compute_tier3_tier5_interactions(args.dataset, args.models)

    if run_all or 'fig8' in figs:
        print("\n[Generating Fig 8] Detailed 14x14 System-System & 14x4 System-Zone interaction map...")
        plot_fig8_interaction_map(
            data_path=args.dataset,
            model_dir=args.models,
            save_dir=args.output_dir,
            include_titles=include_titles,
            basename='Fig8_System_Zone_Interaction_Map',
            formats=args.formats,
            cached_t3_t5=cached_t3_t5
        )

    if run_all or 'fig8.5' in figs:
        print("\n[Generating Fig 8.5] Simplified 6x6 System Category & 6x4 System-Zone Category interaction map...")
        plot_fig8_5_category_interaction_map(
            data_path=args.dataset,
            model_dir=args.models,
            save_dir=args.output_dir,
            include_titles=include_titles,
            basename='Fig8_5_Category_Interaction_Map',
            formats=args.formats,
            cached_t3_t5=cached_t3_t5
        )

    if run_all or 'fig9' in figs:
        print("\n[Generating Fig 9] Complete 18-Fault SHAP beeswarm + global importance bar plots...")
        plot_fig9_shap_beeswarm(
            data_path=args.dataset,
            model_dir=args.models,
            save_dir=args.output_dir,
            aggregate_zone_orientations=not args.shap_split_orientations,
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
