# Baseline Context Feature Expansion & Full Batch Simulation Walkthrough

On branch `feature/baseline_context`, we implemented two major parametric feature suites to enrich baseline building stock diversity, and executed the full 4,820-simulation multi-archetype batch generation:
1. **Aspect Ratio Transformation** ($h+v=30\,\text{m}$, fixed $60\,\text{m}$ envelope perimeter).
2. **Parametric Envelope Thermal Properties** (wall assembly R-value, roof assembly R-value, window U-factor, window SHGC, and top-floor boundary condition control).
3. **Full 4,820-Simulation Batch Generation**: Completed with **100% success rate** and saved to [multi_architype_outputs_context_feat.csv](file:///d:/Projects/FIA/data/multi_architype_outputs_context_feat.csv).

---

## 1. Summary of Methodology & Code Changes

### A. Coordinate Transformation & Zoning ([idf_modifier.py](file:///d:/Projects/FIA/src/simulation/idf_modifier.py))
- **7 Categorically Stratified Aspect Ratio Presets**:
  - `base_15x15`: $h=15.0\,\text{m}, v=15.0\,\text{m}$ ($AR=1.000$, $225.0\,\text{m}^2$) $\rightarrow$ $4\text{m}+7\text{m}+4\text{m}$
  - `v14_h16`: $h=16.0\,\text{m}, v=14.0\,\text{m}$ ($AR=1.143$, $224.0\,\text{m}^2$) $\rightarrow$ X: $4\text{m}+8\text{m}+4\text{m}$, Y: $4\text{m}+6\text{m}+4\text{m}$
  - `v16_h14`: $h=14.0\,\text{m}, v=16.0\,\text{m}$ ($AR=0.875$, $224.0\,\text{m}^2$) $\rightarrow$ X: $4\text{m}+6\text{m}+4\text{m}$, Y: $4\text{m}+8\text{m}+4\text{m}$
  - `v13_h17`: $h=17.0\,\text{m}, v=13.0\,\text{m}$ ($AR=1.308$, $221.0\,\text{m}^2$) $\rightarrow$ X: $4\text{m}+9\text{m}+4\text{m}$, Y: $4\text{m}+5\text{m}+4\text{m}$
  - `v17_h13`: $h=13.0\,\text{m}, v=17.0\,\text{m}$ ($AR=0.765$, $221.0\,\text{m}^2$) $\rightarrow$ X: $4\text{m}+5\text{m}+4\text{m}$, Y: $4\text{m}+9\text{m}+4\text{m}$
  - `v12_h18`: $h=18.0\,\text{m}, v=12.0\,\text{m}$ ($AR=1.500$, $216.0\,\text{m}^2$) $\rightarrow$ X: **$4\text{m}+10\text{m}+4\text{m}$ (default isotropic 4m perimeter)**, Y: $4\text{m}+4\text{m}+4\text{m}$
  - `v18_h12`: $h=12.0\,\text{m}, v=18.0\,\text{m}$ ($AR=0.667$, $216.0\,\text{m}^2$) $\rightarrow$ X: $4\text{m}+4\text{m}+4\text{m}$, Y: **$4\text{m}+10\text{m}+4\text{m}$ (default isotropic 4m perimeter)**
- **1D Piecewise-Linear Tensor Grid Mapping ([transform_grid_coordinate](file:///d:/Projects/FIA/src/simulation/idf_modifier.py#L42))**:
  - Maps any baseline coordinate $[0, 4, 11, 15] \rightarrow [0, X_1, X_2, h]$ and $[0, 4, 11, 15] \rightarrow [0, Y_1, Y_2, v]$.
  - Preserves exact millimeter alignment for all 24 paired interzone partition walls.
  - Keeps all 12 exterior windows coplanar with parent exterior walls and centered with proper margins.

### B. Parametric Envelope Thermal Properties ([idf_modifier.py](file:///d:/Projects/FIA/src/simulation/idf_modifier.py))
- **Continuous Thermal Bounds**:
  - `r_val_wall`: $1.5\text{--}6.0\,\text{m}^2\cdot\text{K/W}$ ($R\text{-}8.5\text{ to }R\text{-}34\text{ h}\cdot\text{ft}^2\cdot^\circ\text{F/Btu}$).
  - `r_val_roof`: $2.5\text{--}7.0\,\text{m}^2\cdot\text{K/W}$ ($R\text{-}14\text{ to }R\text{-}40\text{ h}\cdot\text{ft}^2\cdot^\circ\text{F/Btu}$).
  - `u_val_win`: $0.9\text{--}3.6\,\text{W/m}^2\cdot\text{K}$.
  - `shgc_win`: $0.22\text{--}0.60$ (dimensionless).
- **Substrate Resistance Calibration**:
  - Non-insulation substrate resistances ($R_{\text{sub, wall}} = 0.4871\,\text{m}^2\cdot\text{K/W}$, $R_{\text{sub, roof}} = 0.6900\,\text{m}^2\cdot\text{K/W}$) are analytically subtracted so that the target parameter specifies the **total effective assembly R-value**.
- **Material Layer Decoupling**:
  - Decouples `Exterior Wall` from `Exterior Floor` by creating a dedicated `Exterior Wall Insulation` material layer ($d = R_{\text{ins}} \times 0.030\,\text{m}$).
  - Injects `Exterior Roof Insulation` into `Exterior Roof` construction.
- **Top-Floor Boundary Condition Control (`is_top_floor=True`)**:
  - All 9 roof surfaces are converted to `Construction: Exterior Roof`, `Outside Boundary Condition: Outdoors`, `Sun Exposure: SunExposed`, and `Wind Exposure: WindExposed` so that roof insulation actively governs annual thermal loads.
- **Simple Glazing Standardization**:
  - Updates `simpleWindow` (`WindowMaterial:SimpleGlazingSystem`) directly, avoiding multi-layer spectral ray tracing instabilities.

### C. Pipeline & Batch Generation ([generator_multi_archetype.py](file:///d:/Projects/FIA/src/simulation/generator_multi_archetype.py))
- **6D Latin Hypercube Sampling**:
  - Upgraded `generate_archetype_manifest` to 6D LHS across continuous context dimensions:
    $$\theta_{\text{cont}} = [WWR, Occ\_Hours, R_{\text{wall}}, R_{\text{roof}}, U_{\text{win}}, SHGC_{\text{win}}]$$
- **Stratified Fault Scenario Matrix (4,820 Total Simulations)**:
  - 30 Archetypes rotating across 4 CWEC weather locations (Calgary, Vancouver, Toronto, Ottawa).
  - 38 Single fault scenarios per archetype (6 continuous faults $\times$ 5 LHS values + 8 discrete faults $\times$ 1 value).
  - 365 Dual fault scenarios partitioned into 3 balanced slices ($122, 122, 121$).
  - Total runs: $20 \times 161 + 10 \times 160 = 4,820$ simulations.

---

## 2. Automated Test Suite Results

All 44 tests passed with zero errors:
```text
tests/test_aspect_ratio_geometry.py .................................... [ 81%]
..                                                                       [ 86%]
tests/test_envelope_modifier.py ......                                   [100%]
======================= 44 passed, 3 warnings in 14.29s =======================
```

Key verifications:
1. **Material Decoupling**: Verified that `Exterior Wall Insulation` and `Exterior Roof Insulation` are decoupled without altering `Exterior Floor`, `Interior Wall`, or `Interior Ceiling`.
2. **Assembly R-value Accuracy**: Calculated assembly R-values match targets within $<10^{-4}\,\text{m}^2\cdot\text{K/W}$.
3. **Thermal Sensitivity**:
   - **Legacy Low-Performance Envelope** ($R_{\text{wall}}=1.8, R_{\text{roof}}=2.8, U_{\text{win}}=3.2, \text{SHGC}=0.55$): Heating Capacity = **$20,865\,\text{W}$**.
   - **Modern High-Performance Envelope** ($R_{\text{wall}}=5.0, R_{\text{roof}}=6.0, U_{\text{win}}=1.2, \text{SHGC}=0.25$): Heating Capacity = **$16,846\,\text{W}$**.
   - Legacy envelope demands **$+23.9\%$ larger heating design capacity ($+4,019\,\text{W}$)** under Ottawa design day conditions.

---

## 3. Full Batch Simulation Execution & Dataset Verification

The full batch simulation executed to completion:
```powershell
& "d:\Projects\FIA\.venv\Scripts\python.exe" -m src.simulation.generator_multi_archetype --num-archetypes 30 --max-workers 18 --output-csv multi_architype_outputs_context_feat.csv
```

### Execution Summary:
- **Executed Runs**: `4820 / 4820`
- **Successful Runs**: `4820` (**100% success rate**)
- **Total Execution Time**: `2h 41m 19s`
- **Average Throughput**: `29.88 simulations/minute` across 18 workers
- **Final Output File**: [multi_architype_outputs_context_feat.csv](file:///d:/Projects/FIA/data/multi_architype_outputs_context_feat.csv)

### Statistical Dataset Validation:
- **Shape**: $4,820 \text{ rows} \times 39 \text{ columns}$.
- **Null Values**: **0** across the entire dataset.
- **Archetype Count**: Exactly **30** archetypes ($160\text{ or }161$ runs per archetype).
- **Aspect Ratio Distribution**:
  - `base_15x15`: 804 runs
  - `v14_h16`: 803 runs
  - `v13_h17`: 643 runs
  - `v17_h13`: 643 runs
  - `v18_h12`: 643 runs
  - `v16_h14`: 642 runs
  - `v12_h18`: 642 runs
- **Weather Locations**:
  - Calgary: 1,286 runs
  - Vancouver: 1,285 runs
  - Ottawa: 1,125 runs
  - Toronto: 1,124 runs
- **Context Feature Ranges**:
  - $WWR$: $0.2032$ to $0.5911$ (mean: $0.3999$)
  - $Occ\_Hours$: $8.25\text{ h}$ to $15.87\text{ h}$ (mean: $12.00\text{ h}$)
  - $R_{\text{wall}}$: $1.63$ to $5.99\,\text{m}^2\cdot\text{K/W}$ (mean: $3.76$)
  - $R_{\text{roof}}$: $2.58$ to $6.94\,\text{m}^2\cdot\text{K/W}$ (mean: $4.75$)
  - $U_{\text{win}}$: $0.99$ to $3.57\,\text{W/m}^2\cdot\text{K}$ (mean: $2.25$)
  - $SHGC_{\text{win}}$: $0.23$ to $0.59$ (mean: $0.41$)
  - $HDD18$: $3,019.8$ to $5,147.4$
  - $CDD10$: $666.1$ to $1,173.3$
- **Target Distributions**:
  - `pct_delta_cooling`: $[-100.00\%, +2,125.15\%]$ (mean: $+78.75\%$)
  - `pct_delta_heating`: $[-44.59\%, +477.46\%]$ (mean: $+30.42\%$)
  - `pct_delta_fan`: $[-26.52\%, +145.47\%]$ (mean: $+5.44\%$)
  - `delta_unmet_hours`: $[-164.0\text{ h}, +4,587.5\text{ h}]$ (mean: $+387.88\text{ h}$)
