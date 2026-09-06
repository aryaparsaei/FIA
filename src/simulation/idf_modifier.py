"""
idf_modifier.py
Parametric EnergyPlus IDF modification and automated sizing utilities for WWR,
Occupancy Schedule, and hardcoded equipment capacity adjustments.
"""

import os
import sys
import re
import math
import shutil
import time
import sqlite3
import numpy as np

# Link EnergyPlus API path
if os.path.exists(r'C:\EnergyPlusV26-1-0'):
    sys.path.insert(0, r'C:\EnergyPlusV26-1-0')

try:
    from pyenergyplus.api import EnergyPlusAPI
except ImportError:
    EnergyPlusAPI = None


def safe_rmtree(dir_path: str, max_retries: int = 5, delay: float = 0.2):
    """File-lock safe directory cleanup handler for Windows environments."""
    if not os.path.exists(dir_path):
        return
    for _ in range(max_retries):
        try:
            shutil.rmtree(dir_path)
            break
        except Exception:
            time.sleep(delay)


def format_time(hours_float: float) -> str:
    """Converts decimal hours (e.g. 7.5) to EnergyPlus HH:MM string (e.g. '07:30')."""
    total_minutes = int(round(hours_float * 60))
    h = (total_minutes // 60) % 24
    m = total_minutes % 60
    if hours_float >= 24.0:
        return "24:00"
    return f"{h:02d}:{m:02d}"


def calculate_3d_polygon_area(vertices: list[tuple[float, float, float]]) -> float:
    """Computes area of a planar 3D polygon using 3D cross product sum."""
    if len(vertices) < 3:
        return 0.0
    
    # 3D Area vector formula
    total_cross = np.array([0.0, 0.0, 0.0])
    n = len(vertices)
    for i in range(n):
        v1 = np.array(vertices[i])
        v2 = np.array(vertices[(i + 1) % n])
        total_cross += np.cross(v1, v2)
        
    return 0.5 * float(np.linalg.norm(total_cross))


def parse_building_surface_areas(idf_text: str) -> dict[str, tuple[float, list[tuple[float, float, float]]]]:
    """Parses all BuildingSurface:Detailed objects and returns map of {surface_name: (area, vertices)}."""
    surfaces = {}
    pattern = re.compile(
        r'BuildingSurface:Detailed\s*,\s*(.*?);',
        re.IGNORECASE | re.DOTALL
    )

    for match in pattern.finditer(idf_text):
        block = match.group(1)
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if not lines:
            continue
        
        surf_name = lines[0].split(',')[0].strip()
        
        # Extract all numeric lines
        numeric_vals = []
        for line in lines:
            val_match = re.match(r'^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)', line)
            if val_match:
                try:
                    numeric_vals.append(float(val_match.group(1)))
                except ValueError:
                    pass
        
        # 3D surface vertices are the last 12 numeric values (4 3D points)
        if len(numeric_vals) >= 12:
            vert_vals = numeric_vals[-12:]
            coords = [(vert_vals[i], vert_vals[i+1], vert_vals[i+2]) for i in range(0, 12, 3)]
            area = calculate_3d_polygon_area(coords)
            surfaces[surf_name] = (area, coords)

    return surfaces


def modify_wwr(idf_text: str, target_wwr: float) -> str:
    """
    Scales all exterior window (FenestrationSurface:Detailed) vertices 
    uniformly relative to their centroids so window area = target_wwr * parent wall area.
    
    Parameters
    ----------
    idf_text : str
        Raw IDF file content string.
    target_wwr : float
        Target window-to-wall ratio (0.20 <= target_wwr <= 0.60).
        
    Returns
    -------
    str
        IDF content string with modified window vertices.
    """
    target_wwr = max(0.20, min(0.60, float(target_wwr)))
    wall_data = parse_building_surface_areas(idf_text)

    pattern = re.compile(
        r'(FenestrationSurface:Detailed\s*,\s*.*?;)',
        re.IGNORECASE | re.DOTALL
    )

    def replace_window(match):
        block = match.group(1)
        lines = block.splitlines()
        
        # Check if surface type is Window
        is_window = any('window' in line.lower() for line in lines[:6])
        if not is_window:
            return block

        # Find parent building surface name
        parent_wall_name = ""
        for line in lines[:6]:
            if 'building surface name' in line.lower():
                parent_wall_name = line.split(',')[0].strip()
                break

        # Find numeric lines corresponding to the 12 vertex coordinates
        numeric_entries = []
        for idx, line in enumerate(lines):
            val_match = re.match(r'^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*([,;].*)', line)
            if val_match:
                try:
                    coord_val = float(val_match.group(1))
                    numeric_entries.append((idx, coord_val, val_match.group(2)))
                except ValueError:
                    pass

        if len(numeric_entries) >= 12:
            vert_entries = numeric_entries[-12:]
            vertex_line_indices = [e[0] for e in vert_entries]
            raw_coords = [e[1] for e in vert_entries]
            suffixes = [e[2] for e in vert_entries]

            win_vertices = [(raw_coords[i*3], raw_coords[i*3+1], raw_coords[i*3+2]) for i in range(4)]
            win_area = calculate_3d_polygon_area(win_vertices)

            # Determine scale factor
            wall_area = wall_data.get(parent_wall_name, (0.0, []))[0]
            if win_area > 0 and wall_area > 0:
                target_win_area = wall_area * target_wwr
                scale_k = math.sqrt(target_win_area / win_area)
            elif win_area > 0:
                scale_k = math.sqrt(target_wwr / 0.333333)
            else:
                scale_k = 1.0

            # Compute centroid
            cx = sum(v[0] for v in win_vertices) / 4.0
            cy = sum(v[1] for v in win_vertices) / 4.0
            cz = sum(v[2] for v in win_vertices) / 4.0

            # Scale vertices from centroid
            scaled_coords = []
            for v in win_vertices:
                vx_new = cx + scale_k * (v[0] - cx)
                vy_new = cy + scale_k * (v[1] - cy)
                vz_new = cz + scale_k * (v[2] - cz)
                scaled_coords.extend([vx_new, vy_new, vz_new])

            # Write back
            for idx_i, line_idx in enumerate(vertex_line_indices):
                new_val = scaled_coords[idx_i]
                suf = suffixes[idx_i]
                lines[line_idx] = f"    {new_val:.6f}{suf}"

            return "\n".join(lines)
        
        return block

    modified_idf = pattern.sub(replace_window, idf_text)
    return modified_idf


def modify_occupancy_schedule(idf_text: str, occ_hours: float) -> str:
    """
    Adjusts Schedule:Compact objects controlling occupancy, lighting, equipment, 
    and HVAC schedules centering weekday occupied duration around 12:00 PM (noon).
    Preserves baseline weekend 24/7 unoccupied/setback profiles.
    
    Parameters
    ----------
    idf_text : str
        Raw IDF file content string.
    occ_hours : float
        Weekday occupied duration in hours (8.0 <= occ_hours <= 16.0).
        
    Returns
    -------
    str
        IDF content string with modified weekday schedules.
    """
    occ_hours = max(8.0, min(16.0, float(occ_hours)))
    t_start_val = max(0.0, 12.0 - occ_hours / 2.0)
    t_end_val = min(24.0, 12.0 + occ_hours / 2.0)

    t_start = format_time(t_start_val)
    t_end = format_time(t_end_val)

    target_schedules = [
        "Office Occupancy Schedule",
        "Office Lights Schedule",
        "Office Equipment Schedule",
        "HVAC Operation Schedule"
    ]

    for sch_name in target_schedules:
        pattern = re.compile(
            rf'(Schedule:Compact\s*,\s*{re.escape(sch_name)}\s*,[^;]+;)',
            re.IGNORECASE | re.MULTILINE
        )

        def replace_schedule(match):
            block = match.group(1)
            
            # Replace weekday portion while leaving Weekend/SummerDesignDay/WinterDesignDay intact
            wk_pattern = re.compile(
                r'(For:\s*Weekdays[^\n]*\n)(?:[^\n]*Until:[^\n]*\n[^\n]*\n)*',
                re.IGNORECASE
            )
            
            new_wk_block = (
                f"    For: Weekdays,           !- Field 2\n"
                f"    Until: {t_start},            !- Field 3\n"
                f"    0.0,                     !- Field 4\n"
                f"    Until: {t_end},            !- Field 5\n"
                f"    1.0,                     !- Field 6\n"
                f"    Until: 24:00,            !- Field 7\n"
                f"    0.0,\n"
            )

            if "For: Weekdays" in block:
                block = wk_pattern.sub(new_wk_block, block, count=1)
            return block

        idf_text = pattern.sub(replace_schedule, idf_text)

    return idf_text


def ensure_output_sqlite(idf_text: str) -> str:
    """
    Ensures an Output:SQLite object with Option_Type='SimpleAndTabular' exists in the IDF.
    """
    pattern = re.compile(
        r'Output:SQLite\s*,\s*([^;]+);',
        re.IGNORECASE | re.DOTALL
    )

    sqlite_obj = (
        "\n!-   ===========  ALL OBJECTS IN CLASS: OUTPUT:SQLITE ===========\n\n"
        "Output:SQLite,\n"
        "    SimpleAndTabular;        !- Option Type\n"
    )

    match = pattern.search(idf_text)
    if match:
        block = match.group(0)
        if "simpleandtabular" not in block.lower():
            idf_text = pattern.sub("Output:SQLite,\n    SimpleAndTabular;        !- Option Type", idf_text, count=1)
    else:
        idf_text = idf_text + "\n" + sqlite_obj

    return idf_text


def run_sizing_only(idf_path: str, epw_path: str, out_dir: str):
    """
    Executes EnergyPlus in sizing-only mode (bypassing the annual weather file run period)
    to generate the ComponentSizes table in eplusout.sql.
    
    Parameters
    ----------
    idf_path : str
        Path to the autosized archetype IDF.
    epw_path : str
        Path to the assigned weather EPW file.
    out_dir : str
        Isolated temporary directory for sizing output artifacts.
    """
    if EnergyPlusAPI is None:
        raise ImportError("pyenergyplus API is not available in the current environment.")

    out_dir_abs = os.path.abspath(out_dir)
    epw_abs = os.path.abspath(epw_path)
    idf_abs = os.path.abspath(idf_path)

    os.makedirs(out_dir_abs, exist_ok=True)

    # Read IDF and ensure sizing calculation is enabled while weather run period is disabled
    with open(idf_abs, 'r', encoding='utf-8', errors='ignore') as f:
        sizing_idf_text = f.read()

    sizing_idf_text = ensure_output_sqlite(sizing_idf_text)

    # Set weather file run period to No during sizing-only pass
    sim_ctrl_pattern = re.compile(
        r'(SimulationControl\s*,.*?Run Simulation for Weather File Run Periods\s*,\s*)',
        re.IGNORECASE | re.DOTALL
    )
    
    # Generic replacement for weather file run period in SimulationControl
    sizing_idf_text = re.sub(
        r'(Yes|No)(\s*,\s*!-\s*Run Simulation for Weather File Run Periods)',
        r'No\2',
        sizing_idf_text,
        flags=re.IGNORECASE
    )

    temp_sizing_idf = os.path.join(out_dir_abs, 'sizing_in.idf')
    with open(temp_sizing_idf, 'w', encoding='utf-8') as f:
        f.write(sizing_idf_text)

    api = EnergyPlusAPI()
    state = api.state_manager.new_state()
    try:
        api.runtime.set_console_output_status(state, False)
        args = ['-w', epw_abs, '-d', out_dir_abs, '-x', temp_sizing_idf]
        rc = api.runtime.run_energyplus(state, args)
        if rc != 0:
            err_file = os.path.join(out_dir_abs, 'eplusout.err')
            err_content = ""
            if os.path.exists(err_file):
                with open(err_file, 'r', encoding='utf-8', errors='ignore') as ef:
                    err_content = ef.read()
            raise RuntimeError(f"EnergyPlus sizing run failed (rc={rc}). Error details:\n{err_content}")
    finally:
        api.state_manager.delete_state(state)


def extract_component_sizes_from_sql(sql_path: str) -> dict:
    """
    Queries the ComponentSizes table from eplusout.sql and returns a structured lookup dictionary.
    
    Parameters
    ----------
    sql_path : str
        Path to eplusout.sql.
        
    Returns
    -------
    dict
        Dictionary mapping component names/types to sizing metrics and float values.
    """
    if not os.path.exists(sql_path):
        raise FileNotFoundError(f"EnergyPlus SQL output not found at: {sql_path}")

    conn = None
    try:
        conn = sqlite3.connect(sql_path)
        cur = conn.cursor()
        cur.execute("SELECT CompType, CompName, Description, Value, Units FROM ComponentSizes;")
        rows = cur.fetchall()

        sizes = {
            "by_type_name": {},
            "by_name": {},
            "raw": []
        }

        for comp_type, comp_name, desc, val, units in rows:
            ct = comp_type.strip().upper()
            cn = comp_name.strip().upper()
            d = desc.strip().upper()
            try:
                v = float(val)
            except (ValueError, TypeError):
                continue

            sizes["raw"].append({
                "comp_type": ct,
                "comp_name": cn,
                "desc": d,
                "value": v,
                "units": units
            })

            if (ct, cn) not in sizes["by_type_name"]:
                sizes["by_type_name"][(ct, cn)] = {}
            sizes["by_type_name"][(ct, cn)][d] = v

            if cn not in sizes["by_name"]:
                sizes["by_name"][cn] = {}
            sizes["by_name"][cn][d] = v

        return sizes
    finally:
        if conn:
            conn.close()


def hardcode_autosized_values(idf, sizes: dict):
    """
    Replaces all 'autosize' occurrences with explicit rounded float values
    extracted from the sizing run.
    
    Supports:
    - Fan:VariableVolume (Maximum_Flow_Rate)
    - Coil:Cooling:Water (Design_Water_Flow_Rate, Design_Air_Flow_Rate, Gross_Rated_Cooling_Capacity)
    - Coil:Heating:Water (Maximum_Water_Flow_Rate, Rated_Air_Volume_Flow_Rate, Rated_Capacity)
    - AirTerminal:SingleDuct:VAV:Reheat / AirTerminal:SingleDuct:VAV:NoReheat (Maximum_Air_Volume_Flow_Rate)
    - HVACTemplate:System:PackagedVAV & HVACTemplate:Zone:VAV
    - Coil:Cooling:DX:TwoSpeed, Coil:Heating:Electric, ZoneHVAC:Baseboard:Convective:Electric
    
    Parameters
    ----------
    idf : str or object
        IDF content string or IDF object.
    sizes : dict
        Extracted sizing dictionary from extract_component_sizes_from_sql.
        
    Returns
    -------
    str or object
        Modified IDF with hardcoded capacities.
    """
    is_str = isinstance(idf, str)
    idf_text = idf if is_str else str(idf)

    by_name = sizes.get("by_name", {})

    def get_val(name: str, candidate_descs: list[str], fallback=None):
        name_u = name.strip().upper()
        name_dict = by_name.get(name_u, {})
        for d in candidate_descs:
            d_u = d.upper()
            if d_u in name_dict:
                return name_dict[d_u]
        # Partial match fallback
        for n, ddict in by_name.items():
            if name_u in n or n in name_u:
                for d in candidate_descs:
                    if d.upper() in ddict:
                        return ddict[d.upper()]
        return fallback

    pattern = re.compile(r'((?:^|\n)\s*([A-Za-z0-9_:]+)\s*,\s*(.*?);)', re.DOTALL)

    def repl_obj(match):
        full_block = match.group(1)
        obj_type = match.group(2).strip()
        obj_type_u = obj_type.upper()

        lines = full_block.splitlines()
        field_entries = []

        for idx, line in enumerate(lines):
            clean_l = line.strip()
            if not clean_l or clean_l.startswith('!'):
                continue
            m = re.match(r'^\s*([^,;!]+)\s*([,;])\s*(?:!(.*))?$', line)
            if m:
                val = m.group(1).strip()
                sep = m.group(2)
                comment = m.group(3).strip() if m.group(3) else ''
                field_entries.append((idx, val, sep, comment))

        if not field_entries:
            return full_block

        obj_name = ""
        if len(field_entries) > 1:
            obj_name = field_entries[1][1]

        for idx, val, sep, comment in field_entries:
            comm_u = comment.upper()
            val_u = val.upper()

            if 'AUTOSIZE' in val_u:
                target_val = None

                # 1. Fan:VariableVolume
                if obj_type_u == 'FAN:VARIABLEVOLUME':
                    if 'MAXIMUM FLOW RATE' in comm_u or 'FLOW RATE' in comm_u:
                        target_val = get_val(obj_name, ['DESIGN SIZE MAXIMUM FLOW RATE', 'MAXIMUM AIR FLOW RATE'])

                # 2. Coil:Cooling:Water
                elif obj_type_u == 'COIL:COOLING:WATER':
                    if 'WATER FLOW RATE' in comm_u or 'DESIGN WATER' in comm_u:
                        target_val = get_val(obj_name, ['DESIGN SIZE DESIGN WATER FLOW RATE', 'DESIGN SIZE MAXIMUM WATER FLOW RATE'])
                    elif 'AIR FLOW RATE' in comm_u or 'DESIGN AIR' in comm_u:
                        target_val = get_val(obj_name, ['DESIGN SIZE DESIGN AIR FLOW RATE'])
                    elif 'CAPACITY' in comm_u:
                        raw_c = get_val(obj_name, ['DESIGN SIZE GROSS RATED TOTAL COOLING CAPACITY', 'DESIGN SIZE DESIGN COIL CAPACITY'])
                        if raw_c is not None:
                            target_val = math.ceil(raw_c / 500.0) * 500.0

                # 3. Coil:Heating:Water
                elif obj_type_u == 'COIL:HEATING:WATER':
                    if 'WATER FLOW RATE' in comm_u or 'MAXIMUM WATER' in comm_u:
                        target_val = get_val(obj_name, ['DESIGN SIZE MAXIMUM WATER FLOW RATE'])
                    elif 'AIR VOLUME FLOW RATE' in comm_u or 'AIR FLOW RATE' in comm_u:
                        target_val = get_val(obj_name, ['DESIGN SIZE RATED AIR VOLUME FLOW RATE', 'DESIGN SIZE DESIGN AIR FLOW RATE'])
                    elif 'CAPACITY' in comm_u:
                        raw_h = get_val(obj_name, ['DESIGN SIZE RATED CAPACITY', 'DESIGN SIZE NOMINAL CAPACITY', 'DESIGN SIZE DESIGN COIL CAPACITY'])
                        if raw_h is not None:
                            target_val = max(1000.0, math.ceil(raw_h / 500.0) * 500.0)

                # 4. AirTerminal:SingleDuct:VAV:Reheat / NoReheat
                elif 'AIRTERMINAL:SINGLEDUCT:VAV' in obj_type_u:
                    if 'MAXIMUM AIR' in comm_u or 'FLOW RATE' in comm_u:
                        target_val = get_val(obj_name, ['DESIGN SIZE MAXIMUM AIR FLOW RATE'])

                # 5. HVACTemplate:Zone:VAV
                elif obj_type_u == 'HVACTEMPLATE:ZONE:VAV':
                    if 'MAXIMUM FLOW RATE' in comm_u or 'SUPPLY AIR' in comm_u:
                        target_val = get_val(f"{obj_name} VAV", ['DESIGN SIZE MAXIMUM AIR FLOW RATE'])
                    elif 'BASEBOARD' in comm_u and 'CAPACITY' in comm_u:
                        raw_b = get_val(f"{obj_name} BASEBOARD HEAT", ['DESIGN SIZE HEATING DESIGN CAPACITY'])
                        if raw_b is not None:
                            target_val = max(500.0, math.ceil(raw_b / 500.0) * 500.0)
                        else:
                            target_val = 500.0

                # 6. HVACTemplate:System:PackagedVAV
                elif obj_type_u == 'HVACTEMPLATE:SYSTEM:PACKAGEDVAV':
                    if 'SUPPLY FAN MAXIMUM FLOW RATE' in comm_u:
                        target_val = get_val(f"{obj_name} SUPPLY FAN", ['DESIGN SIZE MAXIMUM FLOW RATE']) or get_val(obj_name, ['DESIGN SUPPLY AIR FLOW RATE', 'ADJUSTED COOLING DESIGN AIR FLOW RATE'])
                    elif 'COOLING COIL GROSS RATED TOTAL CAPACITY' in comm_u:
                        raw_c = get_val(f"{obj_name} COOLING COIL", ['DESIGN SIZE HIGH SPEED GROSS RATED TOTAL COOLING CAPACITY', 'DESIGN SIZE DESIGN COIL CAPACITY'])
                        if raw_c is not None:
                            target_val = math.ceil(raw_c / 500.0) * 500.0
                    elif 'COOLING COIL GROSS RATED SENSIBLE HEAT RATIO' in comm_u:
                        target_val = get_val(f"{obj_name} COOLING COIL", ['DESIGN SIZE HIGH SPEED RATED SENSIBLE HEAT RATIO'])
                    elif 'HEATING COIL CAPACITY' in comm_u:
                        raw_h = get_val(f"{obj_name} HEATING COIL", ['DESIGN SIZE NOMINAL CAPACITY', 'DESIGN SIZE DESIGN COIL CAPACITY'])
                        if raw_h is not None:
                            target_val = max(1000.0, math.ceil(raw_h / 500.0) * 500.0)
                        else:
                            target_val = 1000.0
                    elif 'MAXIMUM OUTDOOR AIR FLOW RATE' in comm_u:
                        target_val = get_val(f"{obj_name} OA CONTROLLER", ['MAXIMUM OUTDOOR AIR FLOW RATE']) or get_val(obj_name, ['DESIGN SUPPLY AIR FLOW RATE'])
                    elif 'MINIMUM OUTDOOR AIR FLOW RATE' in comm_u:
                        target_val = get_val(f"{obj_name} OA CONTROLLER", ['MINIMUM OUTDOOR AIR FLOW RATE'])
                    elif 'HUMIDIFIER RATED ELECTRIC POWER' in comm_u:
                        target_val = 0.0

                # 7. Direct Expanded Component Types
                elif obj_type_u == 'COIL:COOLING:DX:TWOSPEED':
                    if 'HIGH SPEED RATED AIR FLOW RATE' in comm_u:
                        target_val = get_val(obj_name, ['DESIGN SIZE HIGH SPEED RATED AIR FLOW RATE'])
                    elif 'HIGH SPEED GROSS RATED TOTAL COOLING CAPACITY' in comm_u:
                        raw_c = get_val(obj_name, ['DESIGN SIZE HIGH SPEED GROSS RATED TOTAL COOLING CAPACITY'])
                        if raw_c is not None:
                            target_val = math.ceil(raw_c / 500.0) * 500.0
                    elif 'HIGH SPEED RATED SENSIBLE HEAT RATIO' in comm_u:
                        target_val = get_val(obj_name, ['DESIGN SIZE HIGH SPEED RATED SENSIBLE HEAT RATIO'])
                    elif 'LOW SPEED RATED AIR FLOW RATE' in comm_u:
                        target_val = get_val(obj_name, ['DESIGN SIZE LOW SPEED RATED AIR FLOW RATE'])
                    elif 'LOW SPEED GROSS RATED TOTAL COOLING CAPACITY' in comm_u:
                        raw_lc = get_val(obj_name, ['DESIGN SIZE LOW SPEED GROSS RATED TOTAL COOLING CAPACITY'])
                        if raw_lc is not None:
                            target_val = math.ceil(raw_lc / 500.0) * 500.0
                    elif 'LOW SPEED GROSS RATED SENSIBLE HEAT RATIO' in comm_u:
                        target_val = get_val(obj_name, ['DESIGN SIZE LOW SPEED GROSS RATED SENSIBLE HEAT RATIO'])

                elif obj_type_u == 'COIL:HEATING:ELECTRIC':
                    if 'NOMINAL CAPACITY' in comm_u:
                        raw_h = get_val(obj_name, ['DESIGN SIZE NOMINAL CAPACITY'])
                        if raw_h is not None:
                            target_val = max(1000.0, math.ceil(raw_h / 500.0) * 500.0)
                        else:
                            target_val = 1000.0

                elif 'ZONEHVAC:BASEBOARD' in obj_type_u:
                    if 'CAPACITY' in comm_u:
                        raw_b = get_val(obj_name, ['DESIGN SIZE HEATING DESIGN CAPACITY'])
                        if raw_b is not None:
                            target_val = max(500.0, math.ceil(raw_b / 500.0) * 500.0)
                        else:
                            target_val = 500.0

                if target_val is not None:
                    if isinstance(target_val, float):
                        val_str = f"{target_val:.6g}" if abs(target_val) < 1 else f"{round(target_val, 4)}"
                    else:
                        val_str = str(target_val)

                    clean_comm = comment.lstrip('-').strip()
                    c_part = f"  !- {clean_comm}" if clean_comm else ""
                    lines[idx] = f"    {val_str}{sep}{c_part}"

        return "\n".join(lines)

    mod_text = pattern.sub(repl_obj, idf_text)
    return mod_text if is_str else idf


def create_and_size_archetype_idf(
    base_idf_path: str,
    final_idf_path: str,
    epw_path: str,
    wwr: float,
    occ_hours: float,
    temp_dir: str = None
) -> str:
    """
    Coordinates geometry/schedule modifications, executes sizing-only EnergyPlus pass,
    extracts explicit equipment capacities from SQLite, hardcodes them into the archetype IDF,
    and cleans up temporary sizing artifacts.
    
    Parameters
    ----------
    base_idf_path : str
        Path to baseline IDF file.
    final_idf_path : str
        Destination path for final fixed-capacity archetype IDF file.
    epw_path : str
        Assigned weather file path for sizing.
    wwr : float
        Target window-to-wall ratio.
    occ_hours : float
        Target weekday occupied duration in hours.
    temp_dir : str, optional
        Isolated temporary directory for sizing run.
        
    Returns
    -------
    str
        Path to the saved final archetype IDF file.
    """
    if not os.path.exists(base_idf_path):
        raise FileNotFoundError(f"Base IDF file not found at: {base_idf_path}")
    if not os.path.exists(epw_path):
        raise FileNotFoundError(f"Weather file not found at: {epw_path}")

    # Determine temporary sizing workspace
    if temp_dir is None:
        arch_basename = os.path.splitext(os.path.basename(final_idf_path))[0]
        temp_dir = os.path.join("output", "temp_sizing", arch_basename)

    temp_dir_abs = os.path.abspath(temp_dir)
    safe_rmtree(temp_dir_abs)
    os.makedirs(temp_dir_abs, exist_ok=True)

    try:
        # 1. Read base IDF and apply geometric and schedule adjustments
        with open(base_idf_path, 'r', encoding='utf-8', errors='ignore') as f:
            idf_text = f.read()

        idf_text = modify_wwr(idf_text, wwr)
        idf_text = modify_occupancy_schedule(idf_text, occ_hours)
        idf_text = ensure_output_sqlite(idf_text)

        # Write initial autosized IDF to temp sizing directory
        temp_idf_path = os.path.join(temp_dir_abs, 'autosized_model.idf')
        with open(temp_idf_path, 'w', encoding='utf-8') as f:
            f.write(idf_text)

        # 2. Run sizing simulation
        run_sizing_only(idf_path=temp_idf_path, epw_path=epw_path, out_dir=temp_dir_abs)

        # 3. Extract sized values from SQL
        sql_path = os.path.join(temp_dir_abs, 'eplusout.sql')
        sizes = extract_component_sizes_from_sql(sql_path)

        # 4. Hardcode extracted values into the IDF
        final_idf_text = hardcode_autosized_values(idf_text, sizes)

        # Ensure weather file simulation is enabled for final production simulations
        final_idf_text = re.sub(
            r'(No)(\s*,\s*!-\s*Run Simulation for Weather File Run Periods)',
            r'Yes\2',
            final_idf_text,
            flags=re.IGNORECASE
        )

        # Ensure output destination directory exists
        os.makedirs(os.path.dirname(os.path.abspath(final_idf_path)), exist_ok=True)

        with open(final_idf_path, 'w', encoding='utf-8') as f:
            f.write(final_idf_text)

        return final_idf_path

    finally:
        safe_rmtree(temp_dir_abs)


def create_archetype_idf(base_idf_path: str, output_idf_path: str, wwr: float, occ_hours: float) -> str:
    """
    Applies WWR and Schedule modifications to the baseline IDF and saves 
    the new IDF file into output_idf_path.
    
    Parameters
    ----------
    base_idf_path : str
        Path to baseline IDF file.
    output_idf_path : str
        Destination path for archetype IDF file.
    wwr : float
        Target window-to-wall ratio.
    occ_hours : float
        Target weekday occupied hours.
        
    Returns
    -------
    str
        Output IDF file path.
    """
    if not os.path.exists(base_idf_path):
        raise FileNotFoundError(f"Base IDF file not found at: {base_idf_path}")

    with open(base_idf_path, 'r', encoding='utf-8', errors='ignore') as f:
        idf_text = f.read()

    # Apply WWR modification
    idf_text = modify_wwr(idf_text, wwr)

    # Apply Occupancy schedule modification
    idf_text = modify_occupancy_schedule(idf_text, occ_hours)

    # Ensure SQLite output
    idf_text = ensure_output_sqlite(idf_text)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(output_idf_path)), exist_ok=True)

    with open(output_idf_path, 'w', encoding='utf-8') as f:
        f.write(idf_text)

    return output_idf_path


if __name__ == "__main__":
    base_idf = os.path.join("models", "building", "9_zones_API_fixed_V26-1.idf")
    out_idf = os.path.join("models", "building", "archetypes", "test_arch_01.idf")
    epw = os.path.join("models", "building", "ON_OTTAWA-INTL-ONT_716280_19.epw")
    if os.path.exists(base_idf) and os.path.exists(epw):
        res = create_and_size_archetype_idf(
            base_idf_path=base_idf,
            final_idf_path=out_idf,
            epw_path=epw,
            wwr=0.45,
            occ_hours=10.0
        )
        print(f"Created and sized archetype IDF at: {res}")
