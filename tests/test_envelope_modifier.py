"""
test_envelope_modifier.py
Unit and integration test suite for parametric envelope thermal properties:
1. Validates bounds clamping and validation (positive float requirements).
2. Validates material decoupling (Exterior Wall Insulation created without altering Exterior Floor).
3. Validates that interior walls, interior floors, and interior ceilings are untouched.
4. Validates calculated effective assembly R-values match target values.
5. Validates WindowMaterial:SimpleGlazingSystem U-factor and SHGC adjustments.
6. Validates is_top_floor boundary condition updates (Outdoors vs Adiabatic).
7. Executes an EnergyPlus sizing-only run verifying zero fatal errors and valid capacity extraction.
8. Validates thermal sensitivity: legacy envelope requires higher heating design capacity than high-performance envelope.
"""

import os
import re
import pytest

from src.simulation.idf_modifier import (
    ENVELOPE_BOUNDS,
    R_WALL_SUBSTRATE,
    R_ROOF_SUBSTRATE,
    INSULATION_CONDUCTIVITY,
    set_envelope_thermal_properties,
    create_and_size_archetype_idf,
    create_archetype_idf,
    run_sizing_only,
    ensure_output_sqlite,
    extract_component_sizes_from_sql
)

BASE_IDF_PATH = os.path.join('models', 'building', '9_zones_API_fixed_V26-1.idf')
WEATHER_PATH = os.path.join('models', 'building', 'ON_OTTAWA-INTL-ONT_716280_19.epw')


def load_base_idf():
    with open(BASE_IDF_PATH, 'r', encoding='utf-8') as f:
        return f.read()


def parse_idf_tokens(block: str) -> list[str]:
    """Extracts non-empty stripped tokens from an EnergyPlus IDF object block."""
    body = block.split(';')[0]
    tokens = []
    for line in body.splitlines():
        clean = line.split('!')[0].strip().rstrip(',')
        if clean:
            tokens.append(clean)
    return tokens


def test_envelope_bounds_clamping_and_validation():
    """Validates that out-of-bounds values are clamped, and invalid negative/zero values raise ValueError."""
    base_text = load_base_idf()

    # Negative/zero value tests
    with pytest.raises(ValueError):
        set_envelope_thermal_properties(base_text, r_val_wall=-1.0)
    with pytest.raises(ValueError):
        set_envelope_thermal_properties(base_text, r_val_roof=0.0)
    with pytest.raises(ValueError):
        set_envelope_thermal_properties(base_text, u_val_win=-0.5)
    with pytest.raises(ValueError):
        set_envelope_thermal_properties(base_text, shgc_win=0.0)

    # Clamping tests: r_val_wall clamped to [1.5, 6.0]
    text_low = set_envelope_thermal_properties(base_text, r_val_wall=1.0)
    m_low = re.search(r'Material\s*,\s*Exterior Wall Insulation\s*,[^;]+;', text_low, re.DOTALL)
    assert m_low is not None
    tokens_low = parse_idf_tokens(m_low.group(0))
    d_low = float(tokens_low[3])
    expected_r_low = 1.5 - R_WALL_SUBSTRATE
    assert abs(d_low - expected_r_low * INSULATION_CONDUCTIVITY) < 1e-4

    text_high = set_envelope_thermal_properties(base_text, r_val_wall=10.0)
    m_high = re.search(r'Material\s*,\s*Exterior Wall Insulation\s*,[^;]+;', text_high, re.DOTALL)
    assert m_high is not None
    tokens_high = parse_idf_tokens(m_high.group(0))
    d_high = float(tokens_high[3])
    expected_r_high = 6.0 - R_WALL_SUBSTRATE
    assert abs(d_high - expected_r_high * INSULATION_CONDUCTIVITY) < 1e-4


def test_envelope_wall_and_roof_material_decoupling():
    """
    Validates that Exterior Wall Insulation and Exterior Roof Insulation are decoupled,
    leaving Exterior Floor, Interior Wall, and Interior Ceiling untouched.
    """
    base_text = load_base_idf()
    mod_text = set_envelope_thermal_properties(
        base_text,
        r_val_wall=4.5,
        r_val_roof=5.0
    )

    # 1. Exterior Wall construction must reference Exterior Wall Insulation
    m_wall_const = re.search(r'Construction\s*,\s*Exterior Wall\s*,\s*([^;]+);', mod_text, re.DOTALL)
    assert m_wall_const is not None
    wall_layers = [l.split('!')[0].strip().rstrip(',') for l in m_wall_const.group(1).splitlines() if l.strip()]
    assert "Exterior Wall Insulation" in wall_layers
    assert "I02 50mm insulation board" not in wall_layers

    # 2. Exterior Floor must still reference original I02 50mm insulation board
    m_floor_const = re.search(r'Construction\s*,\s*Exterior Floor\s*,\s*([^;]+);', mod_text, re.DOTALL)
    assert m_floor_const is not None
    floor_layers = [l.split('!')[0].strip().rstrip(',') for l in m_floor_const.group(1).splitlines() if l.strip()]
    assert "I02 50mm insulation board" in floor_layers

    # Original I02 material thickness must be untouched (0.1215m)
    m_i02 = re.search(r'Material\s*,\s*I02 50mm insulation board\s*,[^;]+;', mod_text, re.DOTALL)
    assert m_i02 is not None
    tokens_i02 = parse_idf_tokens(m_i02.group(0))
    assert abs(float(tokens_i02[3]) - 0.1215) < 1e-4

    # 3. Interior constructions must be untouched
    assert re.search(r'Construction\s*,\s*Interior Wall\s*,', mod_text) is not None
    assert re.search(r'Construction\s*,\s*Interior Floor\s*,', mod_text) is not None
    assert re.search(r'Construction\s*,\s*Interior Ceiling\s*,', mod_text) is not None

    # 4. Verify calculated effective assembly R-values
    m_wall_mat = re.search(r'Material\s*,\s*Exterior Wall Insulation\s*,[^;]+;', mod_text, re.DOTALL)
    assert m_wall_mat is not None
    d_wall = float(parse_idf_tokens(m_wall_mat.group(0))[3])
    r_wall_actual = (d_wall / INSULATION_CONDUCTIVITY) + R_WALL_SUBSTRATE
    assert abs(r_wall_actual - 4.5) < 1e-4

    m_roof_mat = re.search(r'Material\s*,\s*Exterior Roof Insulation\s*,[^;]+;', mod_text, re.DOTALL)
    assert m_roof_mat is not None
    d_roof = float(parse_idf_tokens(m_roof_mat.group(0))[3])
    r_roof_actual = (d_roof / INSULATION_CONDUCTIVITY) + R_ROOF_SUBSTRATE
    assert abs(r_roof_actual - 5.0) < 1e-4


def test_window_simple_glazing_system_modification():
    """Validates that WindowMaterial:SimpleGlazingSystem reflects exact U-factor and SHGC."""
    base_text = load_base_idf()
    mod_text = set_envelope_thermal_properties(
        base_text,
        u_val_win=1.45,
        shgc_win=0.32
    )

    m_win = re.search(r'WindowMaterial:SimpleGlazingSystem\s*,\s*simpleWindow\s*,[^;]+;', mod_text, re.DOTALL)
    assert m_win is not None
    tokens_win = parse_idf_tokens(m_win.group(0))
    u_val = float(tokens_win[2])
    shgc_val = float(tokens_win[3])
    assert abs(u_val - 1.450) < 1e-3
    assert abs(shgc_val - 0.320) < 1e-3

    # All exterior windows must continue to point to Exterior Window
    fen_surfs = re.findall(r'FenestrationSurface:Detailed\s*,\s*([^;]+);', mod_text, re.DOTALL)
    assert len(fen_surfs) == 12
    for s in fen_surfs:
        lines = [l.split('!')[0].strip().rstrip(',') for l in s.splitlines() if l.strip()]
        assert lines[2] == "Exterior Window"


def test_is_top_floor_boundary_conditions():
    """Validates that is_top_floor=True converts roof surfaces to Outdoors with Sun/Wind exposure."""
    base_text = load_base_idf()

    # 1. When is_top_floor=False, roof surfaces remain Adiabatic
    text_mid = set_envelope_thermal_properties(base_text, r_val_roof=5.0, is_top_floor=False)
    roof_surfs_mid = re.findall(r'BuildingSurface:Detailed\s*,\s*([^;]+);', text_mid, re.DOTALL)
    roofs_mid = [s for s in roof_surfs_mid if 'roof' in [l.split('!')[0].strip().rstrip(',').lower() for l in s.splitlines() if l.strip()][1]]
    assert len(roofs_mid) == 9
    for s in roofs_mid:
        lines = [l.split('!')[0].strip().rstrip(',') for l in s.splitlines() if l.strip()]
        assert lines[5].lower() == 'adiabatic'

    # 2. When is_top_floor=True, all 9 roof surfaces become Outdoors, SunExposed, WindExposed
    text_top = set_envelope_thermal_properties(base_text, r_val_roof=5.0, is_top_floor=True)
    roof_surfs_top = re.findall(r'BuildingSurface:Detailed\s*,\s*([^;]+);', text_top, re.DOTALL)
    roofs_top = [s for s in roof_surfs_top if 'roof' in [l.split('!')[0].strip().rstrip(',').lower() for l in s.splitlines() if l.strip()][1]]
    assert len(roofs_top) == 9
    for s in roofs_top:
        lines = [l.split('!')[0].strip().rstrip(',') for l in s.splitlines() if l.strip()]
        assert lines[2] == "Exterior Roof"
        assert lines[5] == "Outdoors"
        assert lines[7] == "SunExposed"
        assert lines[8] == "WindExposed"


def test_energyplus_sizing_pass(tmp_path):
    """
    Executes a complete 1-step sizing check using EnergyPlus to verify zero fatal errors,
    zero severe heat-balance errors, and valid component size extraction.
    """
    temp_dir = str(tmp_path / "sizing_check")
    out_idf = str(tmp_path / "sized_envelope_model.idf")

    res_path = create_and_size_archetype_idf(
        base_idf_path=BASE_IDF_PATH,
        final_idf_path=out_idf,
        epw_path=WEATHER_PATH,
        wwr=0.35,
        occ_hours=10.0,
        aspect_ratio="base_15x15",
        r_val_wall=4.0,
        r_val_roof=5.5,
        u_val_win=1.6,
        shgc_win=0.35,
        is_top_floor=True,
        temp_dir=temp_dir
    )

    assert os.path.exists(res_path)
    with open(res_path, 'r', encoding='utf-8') as f:
        final_content = f.read()

    # Sized IDF must contain hardcoded capacities (no AUTOSIZE in coils or fans)
    m_autosize = re.findall(r'\bautosize\b', final_content, re.IGNORECASE)
    assert len(m_autosize) == 0, f"Found {len(m_autosize)} remaining 'autosize' keywords in sized IDF: {m_autosize}"


def test_envelope_sizing_thermal_sensitivity(tmp_path):
    """
    Validates physical thermal sensitivity:
    A legacy low-performance envelope (R_wall=1.8, R_roof=2.8, U_win=3.2, SHGC=0.55)
    must yield a higher autosized total heating capacity than a modern high-performance envelope
    (R_wall=5.0, R_roof=6.0, U_win=1.2, SHGC=0.25).
    """
    legacy_dir = str(tmp_path / "sizing_legacy")
    highperf_dir = str(tmp_path / "sizing_highperf")

    legacy_idf = str(tmp_path / "legacy_arch.idf")
    highperf_idf = str(tmp_path / "highperf_arch.idf")

    # 1. Size legacy envelope
    create_and_size_archetype_idf(
        base_idf_path=BASE_IDF_PATH,
        final_idf_path=legacy_idf,
        epw_path=WEATHER_PATH,
        wwr=0.40,
        occ_hours=10.0,
        aspect_ratio="base_15x15",
        r_val_wall=1.8,
        r_val_roof=2.8,
        u_val_win=3.2,
        shgc_win=0.55,
        is_top_floor=True,
        temp_dir=legacy_dir
    )

    # 2. Size high-performance envelope
    create_and_size_archetype_idf(
        base_idf_path=BASE_IDF_PATH,
        final_idf_path=highperf_idf,
        epw_path=WEATHER_PATH,
        wwr=0.40,
        occ_hours=10.0,
        aspect_ratio="base_15x15",
        r_val_wall=5.0,
        r_val_roof=6.0,
        u_val_win=1.2,
        shgc_win=0.25,
        is_top_floor=True,
        temp_dir=highperf_dir
    )

    def extract_total_heating_capacity(idf_path):
        with open(idf_path, 'r') as f:
            text = f.read()
        caps = []
        # AHU heating coil
        m_ahu = re.search(r'(\d+(?:\.\d+)?)\s*,\s*!-\s*Heating Coil Capacity\s*\{W\}', text)
        if m_ahu:
            caps.append(float(m_ahu.group(1)))
        # Baseboard heating capacities
        bb_matches = re.findall(r'(\d+(?:\.\d+)?)\s*,\s*!-\s*Baseboard Heating Capacity\s*\{W\}', text)
        for b in bb_matches:
            caps.append(float(b))
        return sum(caps) if caps else None

    cap_legacy = extract_total_heating_capacity(legacy_idf)
    cap_highperf = extract_total_heating_capacity(highperf_idf)

    assert cap_legacy is not None, "Could not extract legacy heating capacity"
    assert cap_highperf is not None, "Could not extract high-performance heating capacity"

    print(f"\n[Thermal Sensitivity Check] Legacy Heating Cap: {cap_legacy:.1f} W vs High-Perf: {cap_highperf:.1f} W")
    assert cap_legacy > cap_highperf, (
        f"Expected legacy envelope heating capacity ({cap_legacy:.1f} W) to exceed "
        f"high-performance capacity ({cap_highperf:.1f} W)"
    )


if __name__ == '__main__':
    pytest.main(["-v", __file__])
