"""
test_batch.py
Tests the sequential dataset generator workflow using a limited 3-run matrix.
"""
import os
import sys
import shutil
import pandas as pd

sys.path.insert(0, r'C:\EnergyPlusV26-1-0') 
from src.hvac_controller import HVACController
from src.post_analysis import extract_yearly_metrics

EPW_FILE = os.path.join('models', 'ON_OTTAWA-INTL-ONT_716280_19.epw')
IDF_FILE = os.path.join('models', '9_zones_API_fixed - copy.idf')
BATCH_OUTPUT_ROOT = os.path.join('output', 'mini_batch_tests')
DATA_DIR = os.path.join('data')

def run_test_row(run_id, fault_type, severity):
    run_output_dir = os.path.join(BATCH_OUTPUT_ROOT, run_id)
    if os.path.exists(run_output_dir):
        shutil.rmtree(run_output_dir)
    os.makedirs(run_output_dir, exist_ok=True)

    baseline_cfg = {'sat_reset': True, 'economizer': True}
    fault_cfg = {} if fault_type == "baseline" else {fault_type: severity}

    simController = HVACController(baseline_config=baseline_cfg, fault_config=fault_cfg)
    state = simController.api.state_manager.new_state()

    simController.api.runtime.callback_after_predictor_before_hvac_managers(
        state, simController.timestep_callback
    )

    args = ['-w', EPW_FILE, '-d', run_output_dir, '-x', IDF_FILE]

    try:
        rc = simController.api.runtime.run_energyplus(state, args)
        if rc == 0:
            parsed_metrics = extract_yearly_metrics(run_output_dir)
        else:
            parsed_metrics = {}
            print(f"Run {run_id} failed.")
    finally:
        simController.api.state_manager.delete_state(state)
        
    return {"run_id": run_id, "fault_type": fault_type, "severity": severity, **parsed_metrics}

def main():
    # 3 distinct archetypal runs: baseline, a continuous severity, and a discrete status fault
    test_scenarios = [
        {"run_id": "test_001_base", "fault_type": "baseline", "severity": 0.0},
        {"run_id": "test_002_leak", "fault_type": "leaky_damper", "severity": 0.25},
        {"run_id": "test_003_stuck", "fault_type": "clg_valve_stuck_open", "severity": 1.0}
    ]

    results = []
    for scenario in test_scenarios:
        row = run_test_row(scenario["run_id"], scenario["fault_type"], scenario["severity"])
        results.append(row)
        print(f"Finished check for: {scenario['run_id']}")

    # Save to data folder
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(DATA_DIR, 'mini_batch_test_results.csv'), index=False)
    print("\nSUCCESS: Mini-batch execution completed. File stored in data/mini_batch_test_results.csv")

if __name__ == "__main__":
    main()