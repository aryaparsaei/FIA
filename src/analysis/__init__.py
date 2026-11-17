"""
Analysis, post-processing, metric extraction, and visualization package.
"""

from src.analysis.weather_utils import calculate_degree_days, parse_epw_temperatures
from src.analysis.post_analysis import (
    extract_yearly_metrics,
    calculate_unmet_hours,
    plot_single_simulation_validation,
    plot_fig3_g36_verification,
    plot_fig3_5_zone_temperatures,
    plot_fig4_single_fault_heatmap,
    plot_fig6_conformal_parity,
    plot_fig7_picp_mpiw_categories,
    plot_fig8_interaction_map,
    plot_fig8_5_category_interaction_map,
    plot_fig9_shap_beeswarm,
    plot_supp_single_fault_comparison
)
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
    "plot_fig3_g36_verification",
    "plot_fig3_5_zone_temperatures",
    "plot_fig4_single_fault_heatmap",
    "plot_fig6_conformal_parity",
    "plot_fig7_picp_mpiw_categories",
    "plot_fig8_interaction_map",
    "plot_fig8_5_category_interaction_map",
    "plot_fig9_shap_beeswarm",
    "plot_supp_single_fault_comparison",
    "run_compounding_analysis",
    "generate_all_diagnostic_plots",
    "plot_energy_transfers_stacked",
    "plot_zone_temperatures_stacked",
    "plot_ahu_temperatures"
]
