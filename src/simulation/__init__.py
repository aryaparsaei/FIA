"""
Simulation execution and dataset generation package.
"""

from src.simulation.idf_modifier import (
    create_archetype_idf,
    create_and_size_archetype_idf,
    modify_wwr,
    modify_occupancy_schedule,
    run_sizing_only,
    extract_component_sizes_from_sql,
    hardcode_autosized_values,
    safe_rmtree,
    ENVELOPE_BOUNDS,
    VINTAGE_TIERS
)
from src.simulation.runner_single import run_single_simulation
from src.simulation.runner_batch import batch_run, run_simulation as run_batch_simulation
from src.simulation.generator_parallel import batch_run_parallel
from src.simulation.generator_multi_archetype import run_multi_archetype_dataset_generation

__all__ = [
    "create_archetype_idf",
    "create_and_size_archetype_idf",
    "modify_wwr",
    "modify_occupancy_schedule",
    "run_sizing_only",
    "extract_component_sizes_from_sql",
    "hardcode_autosized_values",
    "safe_rmtree",
    "ENVELOPE_BOUNDS",
    "VINTAGE_TIERS",
    "run_single_simulation",
    "batch_run",
    "run_batch_simulation",
    "batch_run_parallel",
    "run_multi_archetype_dataset_generation"
]
