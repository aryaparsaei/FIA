"""
Simulation execution and dataset generation package.
"""

from src.simulation.idf_modifier import (
    create_archetype_idf,
    create_and_size_archetype_idf,
    modify_aspect_ratio,
    modify_wwr,
    modify_occupancy_schedule,
    set_envelope_thermal_properties,
    run_sizing_only,
    extract_component_sizes_from_sql,
    hardcode_autosized_values,
    safe_rmtree,
    ENVELOPE_BOUNDS,
    VINTAGE_TIERS,
    ASPECT_RATIO_PRESETS,
    ASPECT_RATIO_PRESET_NAMES
)
from src.simulation.runner_single import run_single_simulation
from src.simulation.generator_multi_archetype import (
    generate_archetype_manifest,
    generate_12k_simulation_matrix,
    run_decoupled_batch_simulation,
    run_multi_archetype_dataset_generation
)

__all__ = [
    "create_archetype_idf",
    "create_and_size_archetype_idf",
    "modify_aspect_ratio",
    "modify_wwr",
    "modify_occupancy_schedule",
    "set_envelope_thermal_properties",
    "run_sizing_only",
    "extract_component_sizes_from_sql",
    "hardcode_autosized_values",
    "safe_rmtree",
    "ENVELOPE_BOUNDS",
    "VINTAGE_TIERS",
    "ASPECT_RATIO_PRESETS",
    "ASPECT_RATIO_PRESET_NAMES",
    "run_single_simulation",
    "generate_archetype_manifest",
    "generate_12k_simulation_matrix",
    "run_decoupled_batch_simulation",
    "run_multi_archetype_dataset_generation"
]
