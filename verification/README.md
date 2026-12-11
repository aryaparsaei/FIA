# EnergyPlus Python API Baseline & Fault Verification

This directory documents the physics-based verification of the **fault-free ASHRAE Guideline 36 baseline** and the **18 multi-domain HVAC fault injection routines** (14 central AHU faults and 4 zone-level VAV/hydronic radiant faults) prior to batch dataset generation.

## Contents

| Verification Area | Report / Script | Visualizations |
| :--- | :--- | :--- |
| **1. Fault-Free G36 Baseline Sequences** | [baseline_analysis.md](baseline_analysis.md) | [figures/baseline_analysis/](figures/baseline_analysis/) & [figures/single_baseline_diagnostics/](figures/single_baseline_diagnostics/) |
| **2. Central AHU Fault Logic & Verification** | [VERIFICATION_METHODS_AND_LOGIC.md](VERIFICATION_METHODS_AND_LOGIC.md) | [figures/single_baseline_diagnostics/](figures/single_baseline_diagnostics/) |
| **3. Zone-Level VAV & Radiant Fault Verification** | [zone_level_fault_verification.md](zone_level_fault_verification.md) | [figures/zone_fault_verification/](figures/zone_fault_verification/) |
| **4. Reproducible Zone Verification Scripts** | [verify_zone_faults.py](verify_zone_faults.py), [generate_zone_verification_plots.py](generate_zone_verification_plots.py) | Generates `figures/zone_fault_verification/*.png` |

## Quick Re-Run Commands

Run the zone-level fault verification simulations and regenerate plots from the repository root:

```bash
python verification/verify_zone_faults.py
python verification/generate_zone_verification_plots.py
```

For single-fault central AHU weekly timeseries verification against the fault-free baseline, use `src/analysis/post_analysis.py`:

```bash
python src/analysis/post_analysis.py --figures supp --run-supp-fault fixed_sat --supp-severity 0.5
```
