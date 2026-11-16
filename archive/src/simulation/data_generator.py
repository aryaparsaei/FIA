"""
data_generator.py
Generates the Latin Hypercube Sampling (LHS) matrix for the fault simulation matrix.
"""
import pandas as pd
from scipy.stats import qmc

def generate_lhs_matrix(num_samples, fault_list):
    """
    Generates a uniformly distributed sample matrix for fault scenarios.
    """
    # 2 dimensions: [Fault Index (Categorical Mapping), Severity (Continuous)]
    sampler = qmc.LatinHypercube(d=2)
    sample = sampler.random(n=num_samples)

    scenarios = []
    num_faults = len(fault_list)

    for idx, row in enumerate(sample):
        # Map first dimension to a specific fault from the list
        fault_idx = int(row[0] * num_faults)
        selected_fault = fault_list[fault_idx]
        
        # Map second dimension directly to severity (0.0 to 1.0)
        severity = round(row[1], 2)
        
        # Scenario dictionary format
        scenario = {
            "run_id": f"run_{idx:04d}",
            "fault_type": selected_fault,
            "severity": severity
        }
        scenarios.append(scenario)

    return pd.DataFrame(scenarios)

if __name__ == "__main__":
    # Test the generator
    active_faults = ["leaky_damper", "stuck_damper", "always_on", "setup_sp_drift"]
    df = generate_lhs_matrix(10, active_faults)
    print(df)