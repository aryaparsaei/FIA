"""
Analysis, post-processing, metric extraction, and visualization package.
"""

from src.analysis.weather_utils import calculate_degree_days, parse_epw_temperatures
from src.analysis.post_analysis import extract_yearly_metrics, calculate_unmet_hours, plot_single_simulation_validation
from src.analysis.single_archetype_analysis import run_single_archetype_analysis
from src.analysis.surrogate_diagnostics import run_surrogate_diagnostics
from src.analysis.compounding_analysis import run_compounding_analysis
from src.analysis.baseline_diagnostics_plotter import (
    generate_all_diagnostic_plots,
    plot_energy_transfers_stacked,
    plot_zone_temperatures_stacked,
    plot_ahu_temperatures
)

__all__ = [
    "calculate_degree_days",
    "parse_epw_temperatures",
    "extract_yearly_metrics",
    "calculate_unmet_hours",
    "plot_single_simulation_validation",
    "run_single_archetype_analysis",
    "run_surrogate_diagnostics",
    "run_compounding_analysis",
    "generate_all_diagnostic_plots",
    "plot_energy_transfers_stacked",
    "plot_zone_temperatures_stacked",
    "plot_ahu_temperatures"
]
