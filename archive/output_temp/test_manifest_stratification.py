import os
import sys
sys.path.insert(0, os.path.abspath("."))
import pandas as pd
from src.simulation.generator_multi_archetype import generate_archetype_manifest

def test_manifest():
    archetypes = generate_archetype_manifest(num_archetypes=30)
    df = pd.DataFrame(archetypes)
    print("=== Archetype Manifest Stratification (30 Archetypes) ===")
    print(df[["archetype_id", "aspect_ratio_name", "aspect_ratio_h", "aspect_ratio_v", "aspect_ratio", "floor_area_m2", "wwr", "occ_hours"]].head(10))
    print("\nAspect Ratio Counts:")
    print(df["aspect_ratio_name"].value_counts())
    print(f"\nTotal archetypes: {len(df)}")
    assert len(df) == 30
    assert len(df["aspect_ratio_name"].unique()) == 7
    print("Manifest stratification verified!")

if __name__ == "__main__":
    test_manifest()
