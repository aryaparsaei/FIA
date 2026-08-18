"""
idf_modifier.py
Parametric EnergyPlus IDF modification utilities for WWR and Occupancy Schedule adjustments.
"""

import os
import re
import math
import numpy as np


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

    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(output_idf_path)), exist_ok=True)

    with open(output_idf_path, 'w', encoding='utf-8') as f:
        f.write(idf_text)

    return output_idf_path


if __name__ == "__main__":
    base_idf = os.path.join("models", "building", "9_zones_API_fixed_V26-1.idf")
    out_idf = os.path.join("models", "building", "archetypes", "test_arch_01.idf")
    if os.path.exists(base_idf):
        res = create_archetype_idf(base_idf, out_idf, wwr=0.45, occ_hours=10.0)
        print(f"Created archetype IDF at: {res}")
