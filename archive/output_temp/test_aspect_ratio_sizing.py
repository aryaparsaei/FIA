import os
import sys
sys.path.insert(0, os.path.abspath("."))

from src.simulation.idf_modifier import (
    create_and_size_archetype_idf,
    create_archetype_idf,
    ASPECT_RATIO_PRESETS
)

def main():
    base_idf = os.path.join("models", "building", "9_zones_API_fixed_V26-1.idf")
    epw = os.path.join("models", "building", "ON_OTTAWA-INTL-ONT_716280_19.epw")
    out_dir = os.path.join("output", "test_aspect_ratio_sizing")
    os.makedirs(out_dir, exist_ok=True)

    print("=== Testing Aspect Ratio Sizing Passes ===")

    # Test 1: v12_h18 (Default: 4+10+4 isotropic perimeter)
    out_idf_1 = os.path.join(out_dir, "test_v12_h18_default.idf")
    res1 = create_and_size_archetype_idf(
        base_idf_path=base_idf,
        final_idf_path=out_idf_1,
        epw_path=epw,
        wwr=0.40,
        occ_hours=10.0,
        aspect_ratio="v12_h18",
        use_5m_perimeter=False
    )
    print(f"[SUCCESS] Test 1: Created and sized {res1}")

    # Test 2: v12_h18 (Optional: 5+8+5 perimeter)
    out_idf_2 = os.path.join(out_dir, "test_v12_h18_5m.idf")
    res2 = create_and_size_archetype_idf(
        base_idf_path=base_idf,
        final_idf_path=out_idf_2,
        epw_path=epw,
        wwr=0.40,
        occ_hours=10.0,
        aspect_ratio="v12_h18",
        use_5m_perimeter=True
    )
    print(f"[SUCCESS] Test 2: Created and sized {res2}")

    # Test 3: v14_h16
    out_idf_3 = os.path.join(out_dir, "test_v14_h16.idf")
    res3 = create_and_size_archetype_idf(
        base_idf_path=base_idf,
        final_idf_path=out_idf_3,
        epw_path=epw,
        wwr=0.35,
        occ_hours=9.0,
        aspect_ratio="v14_h16"
    )
    print(f"[SUCCESS] Test 3: Created and sized {res3}")

    print("\nAll 3 sizing passes completed with 0 errors!")

if __name__ == "__main__":
    main()
