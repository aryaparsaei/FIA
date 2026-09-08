"""
test_aspect_ratio_geometry.py
Comprehensive unit test suite for aspect ratio transformations and WWR preservation:
1. Tests all 7 presets (Baseline 15x15, v14_h16, v16_h14, v13_h17, v17_h13, v12_h18, v18_h12).
2. Tests both default 4m perimeter (4+10+4) and optional 5m perimeter (5+8+5) for 18m variations.
3. Tests geometric coincidence of all 24 paired interior partition walls.
4. Tests coplanarity, centering, and containment of all 12 exterior windows.
5. Tests WWR scaling across diverse target WWR ratios (0.20, 0.35, 0.50, 0.60).
"""

import os
import re
import pytest
import numpy as np

from src.simulation.idf_modifier import (
    ASPECT_RATIO_PRESETS,
    ASPECT_RATIO_PRESET_NAMES,
    modify_aspect_ratio,
    modify_wwr,
    parse_building_surface_areas,
    calculate_3d_polygon_area,
    create_archetype_idf
)

BASE_IDF_PATH = os.path.join('models', 'building', '9_zones_API_fixed_V26-1.idf')


def load_base_idf():
    with open(BASE_IDF_PATH, 'r', encoding='utf-8') as f:
        return f.read()


def parse_all_surfaces_and_windows(idf_text: str):
    """Parses all 54 BuildingSurface:Detailed and 12 FenestrationSurface:Detailed objects."""
    surfaces = {}
    surf_pattern = re.compile(r'BuildingSurface:Detailed\s*,\s*(.*?);', re.IGNORECASE | re.DOTALL)
    for m in surf_pattern.finditer(idf_text):
        lines = [l.split('!')[0].strip() for l in m.group(1).splitlines() if l.strip()]
        tokens = [t.rstrip(',;').strip() for t in lines]
        name = tokens[0]
        stype = tokens[1]
        zone = tokens[3]
        bc = tokens[5]
        bc_obj = tokens[6] if len(tokens) > 6 else ""
        nums = [float(x) for x in tokens if re.match(r'^[+-]?\d+(\.\d+)?$', x)]
        coords = nums[-12:]
        verts = [(coords[i], coords[i+1], coords[i+2]) for i in range(0, 12, 3)]
        surfaces[name] = {
            'type': stype, 'zone': zone, 'bc': bc, 'bc_obj': bc_obj, 'verts': verts,
            'area': calculate_3d_polygon_area(verts)
        }

    windows = {}
    win_pattern = re.compile(r'FenestrationSurface:Detailed\s*,\s*(.*?);', re.IGNORECASE | re.DOTALL)
    for m in win_pattern.finditer(idf_text):
        lines = [l.split('!')[0].strip() for l in m.group(1).splitlines() if l.strip()]
        tokens = [t.rstrip(',;').strip() for t in lines]
        name = tokens[0]
        parent = tokens[3]
        nums = [float(x) for x in tokens if re.match(r'^[+-]?\d+(\.\d+)?$', x)]
        coords = nums[-12:]
        verts = [(coords[i], coords[i+1], coords[i+2]) for i in range(0, 12, 3)]
        windows[name] = {
            'parent': parent, 'verts': verts, 'area': calculate_3d_polygon_area(verts)
        }

    return surfaces, windows


@pytest.mark.parametrize("preset_key", ASPECT_RATIO_PRESET_NAMES)
def test_aspect_ratio_surface_count_and_area(preset_key):
    """Validates that all 54 surfaces and 12 windows exist, with valid non-zero areas."""
    base_text = load_base_idf()
    cfg = ASPECT_RATIO_PRESETS[preset_key]
    h, v = cfg["h"], cfg["v"]

    mod_text = modify_aspect_ratio(base_text, aspect_ratio=preset_key)
    surfaces, windows = parse_all_surfaces_and_windows(mod_text)

    assert len(surfaces) == 54, f"Expected 54 surfaces, got {len(surfaces)}"
    assert len(windows) == 12, f"Expected 12 windows, got {len(windows)}"

    # All surfaces must have positive area
    for sname, sdata in surfaces.items():
        assert sdata['area'] > 0.0, f"Surface {sname} has zero or negative area: {sdata['area']}"

    # Gross exterior wall area must be exactly 210 m2 (perimeter=60m, height=3.5m)
    ext_walls = [s for s in surfaces.values() if s['bc'].lower() == 'outdoors']
    assert len(ext_walls) == 12, f"Expected 12 exterior walls, got {len(ext_walls)}"
    total_ext_wall_area = sum(s['area'] for s in ext_walls)
    assert abs(total_ext_wall_area - 210.0) < 1e-3, f"Expected gross wall area 210.0 m2, got {total_ext_wall_area}"

    # Total footprint area must equal h * v
    roofs = [s for s in surfaces.values() if s['type'].lower() == 'roof']
    assert len(roofs) == 9
    total_roof_area = sum(s['area'] for s in roofs)
    expected_floor_area = h * v
    assert abs(total_roof_area - expected_floor_area) < 1e-3, f"Expected roof area {expected_floor_area}, got {total_roof_area}"


@pytest.mark.parametrize("preset_key", ASPECT_RATIO_PRESET_NAMES)
def test_interzone_partition_pairing(preset_key):
    """
    Validates that every interior partition wall has an exact matching counterpart
    with identical area and geometrically coincident vertices.
    """
    base_text = load_base_idf()
    mod_text = modify_aspect_ratio(base_text, aspect_ratio=preset_key)
    surfaces, _ = parse_all_surfaces_and_windows(mod_text)

    interior_walls = {k: v for k, v in surfaces.items() if v['bc'].lower() == 'surface'}
    assert len(interior_walls) == 24, f"Expected 24 interior walls (12 pairs), got {len(interior_walls)}"

    for sname, sdata in interior_walls.items():
        target_obj = sdata['bc_obj']
        assert target_obj in surfaces, f"Paired boundary object {target_obj} not found for {sname}"
        pair_data = surfaces[target_obj]
        
        # Verify identical areas
        assert abs(sdata['area'] - pair_data['area']) < 1e-3, (
            f"Area mismatch between paired walls {sname} ({sdata['area']:.3f}) and {target_obj} ({pair_data['area']:.3f})"
        )

        # Verify vertex coincidence (allowing for reversed winding order)
        s_verts_set = {tuple(round(c, 4) for c in pt) for pt in sdata['verts']}
        pair_verts_set = {tuple(round(c, 4) for c in pt) for pt in pair_data['verts']}
        assert s_verts_set == pair_verts_set, f"Vertices do not match between {sname} and {target_obj}"


@pytest.mark.parametrize("preset_key", ASPECT_RATIO_PRESET_NAMES)
def test_window_containment_and_coplanarity(preset_key):
    """Validates that each window is coplanar with its parent wall and strictly contained within it."""
    base_text = load_base_idf()
    mod_text = modify_aspect_ratio(base_text, aspect_ratio=preset_key)
    surfaces, windows = parse_all_surfaces_and_windows(mod_text)

    for wname, wdata in windows.items():
        parent_name = wdata['parent']
        assert parent_name in surfaces, f"Parent wall {parent_name} not found for window {wname}"
        pdata = surfaces[parent_name]

        # Wall bounding box
        p_xs = [pt[0] for pt in pdata['verts']]
        p_ys = [pt[1] for pt in pdata['verts']]
        p_zs = [pt[2] for pt in pdata['verts']]

        min_px, max_px = min(p_xs), max(p_xs)
        min_py, max_py = min(p_ys), max(p_ys)
        min_pz, max_pz = min(p_zs), max(p_zs)

        # Window vertices
        w_xs = [pt[0] for pt in wdata['verts']]
        w_ys = [pt[1] for pt in wdata['verts']]
        w_zs = [pt[2] for pt in wdata['verts']]

        # Window must be coplanar: if wall is North/South (y constant), window y must match wall y
        if abs(min_py - max_py) < 1e-4:
            wall_y = min_py
            for wy in w_ys:
                assert abs(wy - wall_y) < 1e-4, f"Window {wname} Y={wy} not coplanar with wall Y={wall_y}"
        # If wall is East/West (x constant), window x must match wall x
        if abs(min_px - max_px) < 1e-4:
            wall_x = min_px
            for wx in w_xs:
                assert abs(wx - wall_x) < 1e-4, f"Window {wname} X={wx} not coplanar with wall X={wall_x}"

        # Window must be strictly contained inside parent wall bounds
        tol = 1e-3
        assert min(w_xs) >= min_px - tol and max(w_xs) <= max_px + tol, f"Window {wname} X exceeds wall bounds"
        assert min(w_ys) >= min_py - tol and max(w_ys) <= max_py + tol, f"Window {wname} Y exceeds wall bounds"
        assert min(w_zs) >= min_pz - tol and max(w_zs) <= max_pz + tol, f"Window {wname} Z exceeds wall bounds"


@pytest.mark.parametrize("target_wwr", [0.20, 0.33, 0.45, 0.60])
@pytest.mark.parametrize("preset_key", ["base_15x15", "v14_h16", "v12_h18", "v18_h12"])
def test_modify_wwr_preservation_across_aspect_ratios(preset_key, target_wwr):
    """Validates that modify_wwr achieves the exact target WWR on all 12 parent walls."""
    base_text = load_base_idf()
    mod_text = modify_aspect_ratio(base_text, aspect_ratio=preset_key)
    wwr_text = modify_wwr(mod_text, target_wwr=target_wwr)

    wall_data = parse_building_surface_areas(wwr_text)
    _, windows = parse_all_surfaces_and_windows(wwr_text)

    for wname, wdata in windows.items():
        parent_name = wdata['parent']
        parent_area = wall_data[parent_name][0]
        win_area = wdata['area']
        actual_wwr = win_area / parent_area

        assert abs(actual_wwr - target_wwr) < 1e-3, (
            f"Window {wname} on {parent_name} actual WWR={actual_wwr:.4f} != target {target_wwr:.4f} "
            f"(WinArea={win_area:.3f}, WallArea={parent_area:.3f}, Preset={preset_key})"
        )


def test_use_5m_perimeter_option():
    """Validates that use_5m_perimeter correctly activates (5+8+5) zoning on 18m dimensions."""
    base_text = load_base_idf()

    # 1. Default for 18x12 should be (4+10+4)
    text_default = modify_aspect_ratio(base_text, aspect_ratio="v12_h18", use_5m_perimeter=False)
    surfaces_def, _ = parse_all_surfaces_and_windows(text_default)
    # West zone X coords in default: [0, 4]
    west_surfs = [s for s in surfaces_def.values() if s['zone'].lower() == 'west']
    all_x_def = [pt[0] for s in west_surfs for pt in s['verts']]
    assert max(all_x_def) == 4.0, f"Expected default West zone width 4.0m, got {max(all_x_def)}"

    # 2. With use_5m_perimeter=True, West zone width should be 5.0m (5+8+5)
    text_5m = modify_aspect_ratio(base_text, aspect_ratio="v12_h18", use_5m_perimeter=True)
    surfaces_5m, _ = parse_all_surfaces_and_windows(text_5m)
    west_surfs_5m = [s for s in surfaces_5m.values() if s['zone'].lower() == 'west']
    all_x_5m = [pt[0] for s in west_surfs_5m for pt in s['verts']]
    assert max(all_x_5m) == 5.0, f"Expected 5m West zone width with use_5m_perimeter, got {max(all_x_5m)}"

    # Core zone width should be 8.0m (from X=5 to X=13)
    core_surfs_5m = [s for s in surfaces_5m.values() if s['zone'].lower() == 'core']
    all_x_core_5m = [pt[0] for s in core_surfs_5m for pt in s['verts']]
    assert min(all_x_core_5m) == 5.0 and max(all_x_core_5m) == 13.0, (
        f"Expected core X in [5, 13] for (5+8+5), got [{min(all_x_core_5m)}, {max(all_x_core_5m)}]"
    )


if __name__ == '__main__':
    pytest.main(["-v", __file__])
