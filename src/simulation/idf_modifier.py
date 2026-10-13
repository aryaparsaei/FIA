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
from typing import TypedDict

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
    total_minutes = round(hours_float * 60)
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


class AspectRatioPreset(TypedDict, total=False):
    h: float
    v: float
    zx: tuple[float, float, float]
    zy: tuple[float, float, float]
    zx_alt: tuple[float, float, float]
    zy_alt: tuple[float, float, float]
    description: str


# Master aspect ratio presets (h + v = 30m, 9-zone 3x3 layout)
# Default for 18m dimension is isotropic 4m perimeter depth (4m + 10m + 4m).
# If use_5m_perimeter=True, 18m dimension uses (5m + 8m + 5m) to maintain core width at 8m.
ASPECT_RATIO_PRESETS: dict[str, AspectRatioPreset] = {
    "base_15x15": {
        "h": 15.0,
        "v": 15.0,
        "zx": (4.0, 7.0, 4.0),
        "zy": (4.0, 7.0, 4.0),
        "description": "15m x 15m Baseline (4m+7m+4m, 4m+7m+4m)"
    },
    "v14_h16": {
        "h": 16.0,
        "v": 14.0,
        "zx": (4.0, 8.0, 4.0),
        "zy": (4.0, 6.0, 4.0),
        "description": "16m x 14m (4m+8m+4m, 4m+6m+4m)"
    },
    "v16_h14": {
        "h": 14.0,
        "v": 16.0,
        "zx": (4.0, 6.0, 4.0),
        "zy": (4.0, 8.0, 4.0),
        "description": "14m x 16m (4m+6m+4m, 4m+8m+4m)"
    },
    "v13_h17": {
        "h": 17.0,
        "v": 13.0,
        "zx": (4.0, 9.0, 4.0),
        "zy": (4.0, 5.0, 4.0),
        "description": "17m x 13m (4m+9m+4m, 4m+5m+4m)"
    },
    "v17_h13": {
        "h": 13.0,
        "v": 17.0,
        "zx": (4.0, 5.0, 4.0),
        "zy": (4.0, 9.0, 4.0),
        "description": "13m x 17m (4m+5m+4m, 4m+9m+4m)"
    },
    "v12_h18": {
        "h": 18.0,
        "v": 12.0,
        "zx": (4.0, 10.0, 4.0),  # Default isotropic 4m perimeter
        "zy": (4.0, 4.0, 4.0),
        "zx_alt": (5.0, 8.0, 5.0), # Alternative 5m perimeter option
        "description": "18m x 12m (4m+10m+4m default, 4m+4m+4m)"
    },
    "v18_h12": {
        "h": 12.0,
        "v": 18.0,
        "zx": (4.0, 4.0, 4.0),
        "zy": (4.0, 10.0, 4.0),  # Default isotropic 4m perimeter
        "zy_alt": (5.0, 8.0, 5.0), # Alternative 5m perimeter option
        "description": "12m x 18m (4m+4m+4m, 4m+10m+4m default)"
    },
}

ASPECT_RATIO_PRESET_NAMES = list(ASPECT_RATIO_PRESETS.keys())


def transform_grid_coordinate(val: float, base_grid: list[float], new_grid: list[float]) -> float:
    """
    Continuous 1D piecewise linear mapping from base_grid to new_grid.
    Maps values inside [base_grid[i], base_grid[i+1]] to [new_grid[i], new_grid[i+1]].
    Preserves relative fractional position within each coordinate span.
    """
    if val <= base_grid[0]:
        return new_grid[0]
    if val >= base_grid[-1]:
        return new_grid[-1]
    for i in range(len(base_grid) - 1):
        if base_grid[i] <= val <= base_grid[i+1]:
            delta_base = base_grid[i+1] - base_grid[i]
            if delta_base == 0.0:
                return new_grid[i]
            frac = (val - base_grid[i]) / delta_base
            return new_grid[i] + frac * (new_grid[i+1] - new_grid[i])
    return val


def modify_aspect_ratio(
    idf_text: str,
    aspect_ratio: str | tuple[float, float] = "base_15x15",
    zoning_x: tuple[float, float, float] | None = None,
    zoning_y: tuple[float, float, float] | None = None,
    use_5m_perimeter: bool = False
) -> str:
    """
    Transforms all BuildingSurface:Detailed (exterior walls, interior partition walls,
    floors, roofs) and FenestrationSurface:Detailed (exterior windows) from the baseline
    15m x 15m grid ([0, 4, 11, 15]) to the target aspect ratio geometry.
    
    Guarantees:
    1. Exact geometric coincidence and coplanarity of all 24 paired interior partition walls.
    2. Coplanarity and centering of all 12 exterior windows on their respective parent walls.
    3. Seamless compatibility with subsequent modify_wwr() calls so target WWR is accurately achieved.
    
    Parameters
    ----------
    idf_text : str
        Raw EnergyPlus IDF text.
    aspect_ratio : str | tuple[float, float]
        Preset name (e.g. 'v14_h16', 'v12_h18') or (h, v) tuple in meters.
    zoning_x : tuple[float, float, float], optional
        Custom (west_width, core_width, east_width) zoning.
    zoning_y : tuple[float, float, float], optional
        Custom (south_depth, core_depth, north_depth) zoning.
    use_5m_perimeter : bool, default False
        If True and h or v equals 18m, uses (5m+8m+5m) zoning instead of the default (4m+10m+4m).
        
    Returns
    -------
    str
        IDF text with modified building surface and fenestration coordinates.
    """
    base_x = [0.0, 4.0, 11.0, 15.0]
    base_y = [0.0, 4.0, 11.0, 15.0]

    # Resolve configuration
    if isinstance(aspect_ratio, str):
        preset_key = aspect_ratio.strip().lower()
        if preset_key not in ASPECT_RATIO_PRESETS:
            raise ValueError(f"Unknown aspect_ratio preset '{aspect_ratio}'. Available: {list(ASPECT_RATIO_PRESETS.keys())}")
        cfg = ASPECT_RATIO_PRESETS[preset_key]
        h = cfg["h"]
        v = cfg["v"]
        alt_zx = cfg.get("zx_alt")
        alt_zy = cfg.get("zy_alt")
        zx = alt_zx if (use_5m_perimeter and alt_zx is not None) else cfg["zx"]
        zy = alt_zy if (use_5m_perimeter and alt_zy is not None) else cfg["zy"]
    elif isinstance(aspect_ratio, (tuple, list)) and len(aspect_ratio) == 2:
        h = aspect_ratio[0]
        v = aspect_ratio[1]
        # Default zoning derivation
        if h == 18.0:
            zx = (5.0, 8.0, 5.0) if use_5m_perimeter else (4.0, 10.0, 4.0)
        elif h == 12.0:
            zx = (4.0, 4.0, 4.0)
        else:
            core_x = max(2.0, h - 8.0)
            zx = (4.0, core_x, 4.0)

        if v == 18.0:
            zy = (5.0, 8.0, 5.0) if use_5m_perimeter else (4.0, 10.0, 4.0)
        elif v == 12.0:
            zy = (4.0, 4.0, 4.0)
        else:
            core_y = max(2.0, v - 8.0)
            zy = (4.0, core_y, 4.0)
    else:
        raise TypeError(f"Invalid aspect_ratio type: {type(aspect_ratio)}. Expected str preset or (h, v) tuple.")

    # Apply manual overrides if provided
    if zoning_x is not None:
        zx = zoning_x
    if zoning_y is not None:
        zy = zoning_y

    new_x: list[float] = [0.0, zx[0], zx[0] + zx[1], h]
    new_y: list[float] = [0.0, zy[0], zy[0] + zy[1], v]

    # 1. Transform all BuildingSurface:Detailed objects
    surf_pattern = re.compile(
        r'(BuildingSurface:Detailed\s*,\s*.*?;)',
        re.IGNORECASE | re.DOTALL
    )

    def replace_surface_coords(match):
        block = match.group(1)
        lines = block.splitlines()

        # Locate vertex coordinate lines
        numeric_entries = []
        for idx, line in enumerate(lines):
            val_match = re.match(r'^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*([,;].*)', line)
            if val_match:
                try:
                    cval = float(val_match.group(1))
                    numeric_entries.append((idx, cval, val_match.group(2)))
                except ValueError:
                    pass

        # 4 vertices x 3 coords (X, Y, Z) = last 12 numeric lines
        if len(numeric_entries) >= 12:
            last12 = numeric_entries[-12:]
            for k in range(0, 12, 3):
                idx_x, val_x, suf_x = last12[k]
                idx_y, val_y, suf_y = last12[k+1]

                new_val_x = transform_grid_coordinate(val_x, base_x, new_x)
                new_val_y = transform_grid_coordinate(val_y, base_y, new_y)

                lines[idx_x] = f"    {new_val_x:.6f}{suf_x}"
                lines[idx_y] = f"    {new_val_y:.6f}{suf_y}"

            return "\n".join(lines)
        return block

    idf_text = surf_pattern.sub(replace_surface_coords, idf_text)

    # 2. Transform all FenestrationSurface:Detailed objects
    fen_pattern = re.compile(
        r'(FenestrationSurface:Detailed\s*,\s*.*?;)',
        re.IGNORECASE | re.DOTALL
    )

    def replace_fen_coords(match):
        block = match.group(1)
        lines = block.splitlines()

        numeric_entries = []
        for idx, line in enumerate(lines):
            val_match = re.match(r'^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*([,;].*)', line)
            if val_match:
                try:
                    cval = float(val_match.group(1))
                    numeric_entries.append((idx, cval, val_match.group(2)))
                except ValueError:
                    pass

        if len(numeric_entries) >= 12:
            last12 = numeric_entries[-12:]
            for k in range(0, 12, 3):
                idx_x, val_x, suf_x = last12[k]
                idx_y, val_y, suf_y = last12[k+1]

                new_val_x = transform_grid_coordinate(val_x, base_x, new_x)
                new_val_y = transform_grid_coordinate(val_y, base_y, new_y)

                lines[idx_x] = f"    {new_val_x:.6f}{suf_x}"
                lines[idx_y] = f"    {new_val_y:.6f}{suf_y}"

            return "\n".join(lines)
        return block

    idf_text = fen_pattern.sub(replace_fen_coords, idf_text)
    return idf_text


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
    target_wwr = max(0.20, min(0.60, target_wwr))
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
    occ_hours = max(8.0, min(16.0, occ_hours))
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


ENVELOPE_BOUNDS = {
    "r_val_wall": (1.5, 6.0),      # m2-K/W (R-8.5 to R-34 h-ft2-F/Btu)
    "r_val_roof": (2.5, 7.0),      # m2-K/W (R-14 to R-40 h-ft2-F/Btu)
    "u_val_win":  (0.9, 3.6),      # W/m2-K
    "shgc_win":   (0.22, 0.65)     # dimensionless (expanded to 0.65 for Legacy Tier 1)
}

# 3-Tier Building Vintage Archetype Cohorts
# Enforces code-coherent, physically realistic envelope parameter groupings
VINTAGE_TIERS = {
    1: {
        "name": "Legacy / Pre-1990",
        "description": "Uninsulated / minimally insulated masonry/concrete assemblies with single/early double glazing",
        "r_val_wall": (1.5, 2.2),   # m2-K/W
        "r_val_roof": (2.5, 3.5),   # m2-K/W
        "u_val_win":  (2.8, 3.6),   # W/m2-K
        "shgc_win":   (0.50, 0.65)  # dimensionless
    },
    2: {
        "name": "Standard Code / 1990-2015",
        "description": "Standard ASHRAE 90.1 / NECB baseline stock with double glazing and cavity insulation",
        "r_val_wall": (2.8, 4.0),   # m2-K/W
        "r_val_roof": (4.0, 5.5),   # m2-K/W
        "u_val_win":  (1.7, 2.2),   # W/m2-K
        "shgc_win":   (0.35, 0.45)  # dimensionless
    },
    3: {
        "name": "High Performance / Post-2015",
        "description": "High-performance low-carbon envelopes, continuous exterior insulation, triple-pane Low-E glazing",
        "r_val_wall": (4.5, 6.0),   # m2-K/W
        "r_val_roof": (5.8, 7.0),   # m2-K/W
        "u_val_win":  (0.9, 1.3),   # W/m2-K
        "shgc_win":   (0.22, 0.30)  # dimensionless
    }
}

# Substrate non-insulation layer resistances in base 9-zone model:
# Wall: Brick 100mm (0.114157) + Concrete 200mm (0.104205) + AirGap (0.15) + Gypsum 19mm (0.11875) = 0.487112 m2-K/W
R_WALL_SUBSTRATE = 0.487112
# Roof: Concrete 100mm (0.191698) + AirGap (0.18) + Acoustic Tile 19.1mm (0.318333) = 0.690031 m2-K/W
R_ROOF_SUBSTRATE = 0.690031
INSULATION_CONDUCTIVITY = 0.030     # W/m-K (standard XPS/polyiso rigid insulation)
INSULATION_DENSITY = 43.0          # kg/m3
INSULATION_SPECIFIC_HEAT = 1210.0  # J/kg-K


def set_envelope_thermal_properties(
    idf: str | object,
    r_val_wall: float | None = None,
    r_val_roof: float | None = None,
    u_val_win: float | None = None,
    shgc_win: float | None = None,
    is_top_floor: bool = False
) -> str:
    """
    Parametrically updates exterior wall R-value, roof R-value, window U-factor,
    and window SHGC in the IDF text while maintaining construction and material integrity.

    Parameters
    ----------
    idf : str or object
        Raw IDF content string or IDF object.
    r_val_wall : float, optional
        Target exterior wall effective assembly thermal resistance (1.5 to 6.0 m2-K/W).
    r_val_roof : float, optional
        Target roof effective assembly thermal resistance (2.5 to 7.0 m2-K/W).
    u_val_win : float, optional
        Target window U-factor (0.9 to 3.6 W/m2-K).
    shgc_win : float, optional
        Target window Solar Heat Gain Coefficient (0.22 to 0.60).
    is_top_floor : bool, default False
        If True, converts all 9 roof surfaces from Adiabatic intermediate ceilings to
        Outdoors-exposed roofs with SunExposed and WindExposed boundary conditions.

    Returns
    -------
    str
        Modified IDF text string.
    """
    is_str = isinstance(idf, str)
    idf_text = idf if is_str else str(idf)

    # 1. Update Exterior Wall Insulation
    if r_val_wall is not None:
        val = r_val_wall
        if val <= 0:
            raise ValueError(f"r_val_wall must be a positive float, got {val}")
        r_wall_clamped = max(ENVELOPE_BOUNDS["r_val_wall"][0], min(ENVELOPE_BOUNDS["r_val_wall"][1], val))
        r_ins = max(0.01, r_wall_clamped - R_WALL_SUBSTRATE)
        d_wall_ins = r_ins * INSULATION_CONDUCTIVITY

        ext_wall_mat = (
            f"Material,\n"
            f"    Exterior Wall Insulation, !- Name\n"
            f"    MediumRough,             !- Roughness\n"
            f"    {d_wall_ins:.6f},          !- Thickness {{m}}\n"
            f"    {INSULATION_CONDUCTIVITY:.4f},           !- Conductivity {{W/m-K}}\n"
            f"    {INSULATION_DENSITY:.1f},            !- Density {{kg/m3}}\n"
            f"    {INSULATION_SPECIFIC_HEAT:.1f};           !- Specific Heat {{J/kg-K}}"
        )

        if re.search(r'Material\s*,\s*Exterior Wall Insulation\s*,', idf_text, re.IGNORECASE):
            idf_text = re.sub(
                r'Material\s*,\s*Exterior Wall Insulation\s*,.*?;',
                ext_wall_mat,
                idf_text,
                flags=re.IGNORECASE | re.DOTALL
            )
        else:
            idf_text = re.sub(
                r'(Material\s*,\s*I02 50mm insulation board\s*,)',
                ext_wall_mat + "\n\n\\1",
                idf_text,
                flags=re.IGNORECASE,
                count=1
            )

        # Update Construction Exterior Wall to reference Exterior Wall Insulation
        def repl_wall_const(m):
            block = m.group(1)
            block = re.sub(
                r'(I02 50mm insulation board|Exterior Wall Insulation)(\s*,\s*!-\s*Layer 3)',
                r'Exterior Wall Insulation\2',
                block,
                flags=re.IGNORECASE
            )
            return block

        idf_text = re.sub(
            r'(Construction\s*,\s*Exterior Wall\s*,.*?;)',
            repl_wall_const,
            idf_text,
            flags=re.IGNORECASE | re.DOTALL
        )

    # 2. Update Exterior Roof Insulation
    if r_val_roof is not None:
        val = r_val_roof
        if val <= 0:
            raise ValueError(f"r_val_roof must be a positive float, got {val}")
        r_roof_clamped = max(ENVELOPE_BOUNDS["r_val_roof"][0], min(ENVELOPE_BOUNDS["r_val_roof"][1], val))
        r_roof_ins = max(0.01, r_roof_clamped - R_ROOF_SUBSTRATE)
        d_roof_ins = r_roof_ins * INSULATION_CONDUCTIVITY

        ext_roof_mat = (
            f"Material,\n"
            f"    Exterior Roof Insulation, !- Name\n"
            f"    MediumRough,             !- Roughness\n"
            f"    {d_roof_ins:.6f},          !- Thickness {{m}}\n"
            f"    {INSULATION_CONDUCTIVITY:.4f},           !- Conductivity {{W/m-K}}\n"
            f"    {INSULATION_DENSITY:.1f},            !- Density {{kg/m3}}\n"
            f"    {INSULATION_SPECIFIC_HEAT:.1f};           !- Specific Heat {{J/kg-K}}"
        )

        if re.search(r'Material\s*,\s*Exterior Roof Insulation\s*,', idf_text, re.IGNORECASE):
            idf_text = re.sub(
                r'Material\s*,\s*Exterior Roof Insulation\s*,.*?;',
                ext_roof_mat,
                idf_text,
                flags=re.IGNORECASE | re.DOTALL
            )
        else:
            idf_text = re.sub(
                r'(Material\s*,\s*M11 100mm lightweight concrete\s*,)',
                ext_roof_mat + "\n\n\\1",
                idf_text,
                flags=re.IGNORECASE,
                count=1
            )

        ext_roof_const = (
            f"Construction,\n"
            f"    Exterior Roof,           !- Name\n"
            f"    Exterior Roof Insulation, !- Outside Layer\n"
            f"    M11 100mm lightweight concrete,  !- Layer 2\n"
            f"    F05 Ceiling air space resistance,  !- Layer 3\n"
            f"    F16 Acoustic tile;       !- Layer 4"
        )
        idf_text = re.sub(
            r'Construction\s*,\s*Exterior Roof\s*,.*?;',
            ext_roof_const,
            idf_text,
            flags=re.IGNORECASE | re.DOTALL
        )

    # 3. Handle is_top_floor for Roof Surfaces
    if is_top_floor:
        surf_pattern = re.compile(
            r'(BuildingSurface:Detailed\s*,\s*.*?;)',
            re.IGNORECASE | re.DOTALL
        )
        def repl_roof_surf(m):
            block = m.group(1)
            lines = block.splitlines()
            if len(lines) < 10:
                return block

            line2_clean = lines[2].split('!')[0].strip().rstrip(',')
            if line2_clean.lower() == 'roof':
                m_lead = re.match(r'^(\s*)', lines[3])
                indent = m_lead.group(1) if m_lead else "    "
                lines[3] = f"{indent}Exterior Roof,           !- Construction Name"
                lines[6] = f"{indent}Outdoors,                !- Outside Boundary Condition"
                lines[7] = f"{indent},                        !- Outside Boundary Condition Object"
                lines[8] = f"{indent}SunExposed,              !- Sun Exposure"
                lines[9] = f"{indent}WindExposed,             !- Wind Exposure"

                return "\n".join(lines)
            return block

        idf_text = surf_pattern.sub(repl_roof_surf, idf_text)

    # 4. Update Window SimpleGlazingSystem
    if u_val_win is not None or shgc_win is not None:
        existing_u = 2.0
        existing_shgc = 0.5
        win_mat_match = re.search(
            r'WindowMaterial:SimpleGlazingSystem\s*,\s*simpleWindow\s*,\s*([^,;]+)\s*,\s*([^,;]+)\s*;',
            idf_text,
            re.IGNORECASE
        )
        if win_mat_match:
            try:
                existing_u = float(win_mat_match.group(1).split('!')[0].strip())
                existing_shgc = float(win_mat_match.group(2).split('!')[0].strip())
            except ValueError:
                pass

        if u_val_win is not None:
            u_val = u_val_win
            if u_val <= 0:
                raise ValueError(f"u_val_win must be a positive float, got {u_val}")
            u_clamped = max(ENVELOPE_BOUNDS["u_val_win"][0], min(ENVELOPE_BOUNDS["u_val_win"][1], u_val))
        else:
            u_clamped = existing_u

        if shgc_win is not None:
            shgc_val = shgc_win
            if shgc_val <= 0:
                raise ValueError(f"shgc_win must be a positive float, got {shgc_val}")
            shgc_clamped = max(ENVELOPE_BOUNDS["shgc_win"][0], min(ENVELOPE_BOUNDS["shgc_win"][1], shgc_val))
        else:
            shgc_clamped = existing_shgc

        simple_win_block = (
            f"WindowMaterial:SimpleGlazingSystem,\n"
            f"    simpleWindow,            !- Name\n"
            f"    {u_clamped:.3f},                   !- U-Factor {{W/m2-K}}\n"
            f"    {shgc_clamped:.3f};                   !- Solar Heat Gain Coefficient"
        )

        if re.search(r'WindowMaterial:SimpleGlazingSystem\s*,\s*simpleWindow\s*,', idf_text, re.IGNORECASE):
            idf_text = re.sub(
                r'WindowMaterial:SimpleGlazingSystem\s*,\s*simpleWindow\s*,.*?;',
                simple_win_block,
                idf_text,
                flags=re.IGNORECASE | re.DOTALL
            )
        else:
            idf_text += f"\n\n{simple_win_block}\n"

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


def ensure_zone_equipment_schedules_and_gains(idf_text: str) -> str:
    """
    Ensures that decoupled per-zone heating schedules (heating_sch_<zone>)
    and dummy OtherEquipment objects (Radiant_Fault_Gain_<ZONE>) exist in the IDF.
    """
    zone_names_lower = [
        'northwest', 'north', 'northeast', 'west', 'core', 'east', 
        'southwest', 'south', 'southeast'
    ]
    zone_map_proper = {
        'northwest': 'northWest', 'north': 'north', 'northeast': 'northEast',
        'west': 'west', 'core': 'core', 'east': 'east',
        'southwest': 'southWest', 'south': 'south', 'southeast': 'southEast'
    }

    # 1. Ensure zone heating schedules exist
    schedules_to_add = []
    for z in zone_names_lower:
        sch_name = f"heating_sch_{z}"
        if sch_name.lower() not in idf_text.lower():
            schedules_to_add.append(
                f"Schedule:Constant,\n"
                f"    {sch_name},              !- Name\n"
                f"    Any Number,              !- Schedule Type Limits Name\n"
                f"    1;                       !- Hourly Value\n"
            )

    if schedules_to_add:
        idf_text += "\n" + "\n".join(schedules_to_add)

    # 2. Ensure OtherEquipment objects exist
    oe_to_add = []
    for z in zone_names_lower:
        z_upper = z.upper()
        gain_name = f"Radiant_Fault_Gain_{z_upper}"
        if gain_name.lower() not in idf_text.lower():
            zone_proper = zone_map_proper[z]
            sch_name = f"heating_sch_{z}"
            oe_to_add.append(
                f"OtherEquipment,\n"
                f"    {gain_name}, !- Name\n"
                f"    None,                    !- Fuel Type\n"
                f"    {zone_proper},           !- Zone or ZoneList or Space or SpaceList Name\n"
                f"    {sch_name},              !- Schedule Name\n"
                f"    EquipmentLevel,          !- Design Level Calculation Method\n"
                f"    0.0,                     !- Design Level {{W}}\n"
                f"    ,                        !- Power per Zone Floor Area {{W/m2}}\n"
                f"    ,                        !- Power per Person {{W/Person}}\n"
                f"    0.0,                     !- Fraction Latent\n"
                f"    0.3,                     !- Fraction Radiant\n"
                f"    0.0;                     !- Fraction Lost\n"
            )

    if oe_to_add:
        idf_text += "\n" + "\n".join(oe_to_add)

    # 3. Ensure Output:Variable for Zone Other Equipment Total Heating Energy exists
    if "zone other equipment total heating energy" not in idf_text.lower():
        idf_text += (
            "\nOutput:Variable,\n"
            "    *,                       !- Key Value\n"
            "    Zone Other Equipment Total Heating Energy,  !- Variable Name\n"
            "    Timestep;                !- Reporting Frequency\n"
        )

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
        args: list[str | bytes] = ['-w', epw_abs, '-d', out_dir_abs, '-x', temp_sizing_idf]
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
                    elif 'SUPPLY FAN MINIMUM FLOW RATE' in comm_u:
                        target_val = get_val(f"{obj_name} OA CONTROLLER", ['MINIMUM OUTDOOR AIR FLOW RATE'])
                        if target_val is None:
                            max_f = get_val(f"{obj_name} SUPPLY FAN", ['DESIGN SIZE MAXIMUM FLOW RATE']) or get_val(obj_name, ['DESIGN SUPPLY AIR FLOW RATE'])
                            target_val = round(0.2 * max_f, 4) if max_f else 0.0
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
    aspect_ratio: str | tuple[float, float] = "base_15x15",
    use_5m_perimeter: bool = False,
    r_val_wall: float | None = None,
    r_val_roof: float | None = None,
    u_val_win: float | None = None,
    shgc_win: float | None = None,
    is_top_floor: bool = False,
    temp_dir: str | None = None
) -> str:
    """
    Coordinates geometry, envelope thermal property, and schedule modifications, executes
    a sizing-only EnergyPlus pass, extracts explicit equipment capacities from SQLite,
    hardcodes them into the archetype IDF, and cleans up temporary sizing artifacts.
    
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
    aspect_ratio : str | tuple[float, float], default 'base_15x15'
        Aspect ratio preset name or (h, v) dimensions in meters.
    use_5m_perimeter : bool, default False
        If True and h or v is 18m, uses (5m+8m+5m) zoning instead of (4m+10m+4m).
    r_val_wall : float, optional
        Target exterior wall effective assembly thermal resistance (1.5 to 6.0 m2-K/W).
    r_val_roof : float, optional
        Target roof effective assembly thermal resistance (2.5 to 7.0 m2-K/W).
    u_val_win : float, optional
        Target window U-factor (0.9 to 3.6 W/m2-K).
    shgc_win : float, optional
        Target window Solar Heat Gain Coefficient (0.22 to 0.60).
    is_top_floor : bool, default False
        If True, converts all 9 roof surfaces from Adiabatic intermediate ceilings to
        Outdoors-exposed roofs with SunExposed and WindExposed boundary conditions.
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
        # 1. Read base IDF and apply geometric, envelope, and schedule adjustments
        with open(base_idf_path, 'r', encoding='utf-8', errors='ignore') as f:
            idf_text = f.read()

        # Apply aspect ratio first so surface areas and initial window coordinates update
        idf_text = modify_aspect_ratio(idf_text, aspect_ratio=aspect_ratio, use_5m_perimeter=use_5m_perimeter)
        idf_text = modify_wwr(idf_text, wwr)
        idf_text = set_envelope_thermal_properties(
            idf_text,
            r_val_wall=r_val_wall,
            r_val_roof=r_val_roof,
            u_val_win=u_val_win,
            shgc_win=shgc_win,
            is_top_floor=is_top_floor
        )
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
        final_idf_text = ensure_zone_equipment_schedules_and_gains(final_idf_text)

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


def create_archetype_idf(
    base_idf_path: str,
    output_idf_path: str,
    wwr: float,
    occ_hours: float,
    aspect_ratio: str | tuple[float, float] = "base_15x15",
    use_5m_perimeter: bool = False,
    r_val_wall: float | None = None,
    r_val_roof: float | None = None,
    u_val_win: float | None = None,
    shgc_win: float | None = None,
    is_top_floor: bool = False
) -> str:
    """
    Applies Aspect Ratio, WWR, Envelope thermal properties, and Schedule modifications
    to the baseline IDF and saves the new IDF file into output_idf_path.
    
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
    aspect_ratio : str | tuple[float, float], default 'base_15x15'
        Aspect ratio preset name or (h, v) dimensions in meters.
    use_5m_perimeter : bool, default False
        If True and h or v is 18m, uses (5m+8m+5m) zoning instead of (4m+10m+4m).
    r_val_wall : float, optional
        Target exterior wall effective assembly thermal resistance (1.5 to 6.0 m2-K/W).
    r_val_roof : float, optional
        Target roof effective assembly thermal resistance (2.5 to 7.0 m2-K/W).
    u_val_win : float, optional
        Target window U-factor (0.9 to 3.6 W/m2-K).
    shgc_win : float, optional
        Target window Solar Heat Gain Coefficient (0.22 to 0.60).
    is_top_floor : bool, default False
        If True, converts all 9 roof surfaces from Adiabatic intermediate ceilings to
        Outdoors-exposed roofs with SunExposed and WindExposed boundary conditions.
        
    Returns
    -------
    str
        Output IDF file path.
    """
    if not os.path.exists(base_idf_path):
        raise FileNotFoundError(f"Base IDF file not found at: {base_idf_path}")

    with open(base_idf_path, 'r', encoding='utf-8', errors='ignore') as f:
        idf_text = f.read()

    # Apply Aspect Ratio transformation
    idf_text = modify_aspect_ratio(idf_text, aspect_ratio=aspect_ratio, use_5m_perimeter=use_5m_perimeter)

    # Apply WWR modification
    idf_text = modify_wwr(idf_text, wwr)

    # Apply Envelope thermal properties
    idf_text = set_envelope_thermal_properties(
        idf_text,
        r_val_wall=r_val_wall,
        r_val_roof=r_val_roof,
        u_val_win=u_val_win,
        shgc_win=shgc_win,
        is_top_floor=is_top_floor
    )

    # Apply Occupancy schedule modification
    idf_text = modify_occupancy_schedule(idf_text, occ_hours)

    # Ensure SQLite output
    idf_text = ensure_output_sqlite(idf_text)

    # Ensure zone equipment schedules and gains exist
    idf_text = ensure_zone_equipment_schedules_and_gains(idf_text)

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
