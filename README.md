# Simulation-Based Fault Impact Analysis (FIA) & Multi-Archetype Surrogate Framework

An end-to-end, automated building energy simulation, surrogate modeling, and compounding fault analysis pipeline designed to model, quantify, and analyze the energy use and thermal comfort impacts of physical HVAC faults and control sequence degradation in commercial buildings across diverse building archetypes and climate zones.

This repository leverages the **EnergyPlus Python API** to inject single and concurrent multi-fault scenarios into commercial VAV Air Handling Units (AHU) operating under high-performance **ASHRAE Guideline 36 (G36)** control sequences. The resulting datasets power high-accuracy **XGBoost surrogate models**, **14x14 dual-fault compounding interaction analysis**, and an interactive **Streamlit decision-support dashboard**.

---

## 🏗️ Repository Architecture

```text
FIA_Workspace/
│
├── config/                                 # Fault manifests, types, and baseline definitions
│   ├── fault_types.csv                     # Master definition of 14 fault types (properties & ranges)
│   ├── fault_manifest.csv                  # Standard fault manifest
│   └── fault_types_test.csv                # Testing subset manifest
│
├── data/                                   # Clean tabular simulation datasets
│   ├── limited_batch_results.csv           # 60-run multi-climate verification dataset (4 cities x 15 scenarios)
│   ├── multi_archetype_outputs.csv         # Comprehensive multi-archetype dataset (~4.8k runs)
│   ├── test_batch_outputs.csv              # Single-archetype LHS batch dataset (~1.1k runs)
│   ├── parallel_run_outputs.csv            # Parallel batch simulation matrix
│   └── run_1/                              # Versioned benchmark datasets
│
├── models/                                 # Building models, weather files, and trained surrogates
│   ├── building/                           # EnergyPlus IDF models and CWEC EPW weather files
│   │   ├── 9_zones_API_fixed_V26-1.idf     # Baseline 9-zone commercial office model (E+ v26.1)
│   │   ├── *.epw                           # Canadian weather files (Ottawa, Toronto, Calgary, Vancouver)
│   │   ├── archetypes/                     # Parametrically generated archetype IDFs (arch_01 to arch_30)
│   │   └── OtherModels/                    # Baseline IDF variants
│   └── surrogates/                         # Trained ML model binaries & evaluation summaries
│       ├── multi_archetype/                # Multi-archetype XGBoost models & performance summary
│       │   ├── xgb_pct_delta_cooling.joblib
│       │   ├── xgb_pct_delta_heating.joblib
│       │   ├── xgb_pct_delta_fan.joblib
│       │   ├── xgb_delta_unmet_hours.joblib
│       │   └── surrogate_performance_summary.csv
│       ├── xgb_*.joblib                    # Single-archetype model binaries
│       └── surrogate_performance_summary_single_arch.csv
│
├── visualizations/                         # Centralized outputs organized by methodology
│   ├── baseline_diagnostics/               # Multi-climate 15-min baseline profiles (Calgary, Ottawa, Toronto, Vancouver)
│   ├── single_baseline_diagnostics/        # Ottawa high-resolution baseline time-series diagnostics
│   ├── single_archetype/
│   │   ├── simulation_impacts/             # Master stacked comparison, top impactful, interactive HTML
│   │   └── surrogate_diagnostics/          # Parity plots and SHAP beeswarms (single building)
│   ├── multi_archetype/
│   │   ├── surrogate_diagnostics/          # 2x2 publication parity grids, metric diagnostics, SHAP
│   │   └── compounding_interactions/       # 14x14 dual-fault heatmaps (1x4, 2x2, SVG/PNG) & summary CSV
│   └── fault_validation/                   # Time-series simulation verification profiles
│
├── src/                                    # Modular Python package
│   ├── core/                               # EnergyPlus API & Controller Core
│   │   ├── hvac_controller.py              # Runtime state manager & API callback bridge
│   │   ├── fault_library.py                # Physical & control fault injection logic
│   │   ├── g36_sequences.py                # Baseline ASHRAE Guideline 36 control sequences
│   │   └── __init__.py
│   ├── simulation/                         # Simulation runners and dataset generators
│   │   ├── idf_modifier.py                 # Parametric IDF modifier (quantized sizing, WWR & occupancy)
│   │   ├── runner_limited_test.py          # 60-run multi-weather verification runner
│   │   ├── runner_single.py                # Single scenario runner & validation plotter
│   │   ├── runner_batch.py                 # Category-safe combinatorial batch runner
│   │   ├── generator_parallel.py           # Multi-core LHS dataset generator (single model)
│   │   ├── generator_multi_archetype.py    # Multi-archetype parallel stratified generator
│   │   ├── generator_seq.py                # Sequential LHS dataset generator
│   │   └── __init__.py
│   ├── ml/                                 # Surrogate training & cross-validation
│   │   ├── surrogate_trainer.py            # Single-archetype surrogate trainer
│   │   ├── surrogate_trainer_multi_archetype.py # Multi-archetype surrogate trainer (XGBoost + SHAP)
│   │   └── __init__.py
│   └── analysis/                           # Metrics extraction & specialized visualizers
│       ├── baseline_diagnostics_plotter.py # 11-subplot energy transfer & 9-zone thermal diagnostic plotter
│       ├── weather_utils.py                # EPW degree day analysis (HDD18, CDD10)
│       ├── post_analysis.py                # ASHRAE 90.1 unmet hours & annual energy aggregator
│       ├── single_archetype_analysis.py    # Stacked comparisons & interactive Plotly dashboard
│       ├── surrogate_diagnostics.py        # Publication 2x2 parity grids & SHAP beeswarms
│       ├── compounding_analysis.py         # 14x14 dual-fault interaction compounding heatmaps
│       └── __init__.py
│
├── tests/                                  # Unit and geometric verification tests
│   ├── test_aspect_ratio_geometry.py       # Aspect ratio transformation, partition pairing, WWR tests
│   └── test_envelope_modifier.py           # Envelope R-values, SimpleGlazingSystem, sizing tests
├── notebooks/                              # Exploratory Jupyter Notebooks
├── app.py                                  # Interactive Streamlit decision-support app
├── requirements.txt                        # Python dependencies
├── VERIFICATION_METHODS_AND_LOGIC.md       # Multi-climate verification & diagnostic report
└── README.md                               # Repository documentation
```

---

## 🏛️ Baseline Model & ASHRAE Guideline 36 Sequences

### Baseline Building Model
The simulation baseline is built on a 9-zone commercial office building model (`9_zones_API_fixed_V26-1.idf`) featuring:
- **Central Air Handling Unit (AHU)** with supply fan, hydronic preheat coil, hydronic cooling coil, and outdoor air mixing box.
- **Variable Air Volume (VAV) Terminal Units** serving 9 distinct thermal zones (Perimeter: Northwest, North, Northeast, East, Southeast, South, Southwest, West; plus Core).
- **Simulated Weather Locations**: Canadian Weather Year for Energy Calculation (CWEC) files for Ottawa, Toronto, Calgary, and Vancouver.

### Parametric Geometry & Aspect Ratio Transformation ([src/simulation/idf_modifier.py](file:///d:/Projects/FIA/src/simulation/idf_modifier.py))
To model realistic architectural variations across building archetypes while keeping total gross envelope perimeter invariant ($P = 2(h + v) = 60.0\,\text{m}$), the framework implements an exact piecewise-linear coordinate mapping that transforms all 54 detailed building surfaces and 12 fenestration surfaces across 7 aspect ratio presets ($AR = h/v$):

| Preset Key | North/South ($h$) | West/East ($v$) | Aspect Ratio ($h/v$) | Floor Area | X Zoning (West + Core + East) | Y Zoning (South + Core + North) |
| --- | --- | --- | --- | --- | --- | --- |
| `base_15x15` | $15.0\,\text{m}$ | $15.0\,\text{m}$ | $1.000$ | $225\,\text{m}^2$ | $4\text{m} + 7\text{m} + 4\text{m}$ | $4\text{m} + 7\text{m} + 4\text{m}$ |
| `v14_h16` | $16.0\,\text{m}$ | $14.0\,\text{m}$ | $1.143$ | $224\,\text{m}^2$ | $4\text{m} + 8\text{m} + 4\text{m}$ | $4\text{m} + 6\text{m} + 4\text{m}$ |
| `v16_h14` | $14.0\,\text{m}$ | $16.0\,\text{m}$ | $0.875$ | $224\,\text{m}^2$ | $4\text{m} + 6\text{m} + 4\text{m}$ | $4\text{m} + 8\text{m} + 4\text{m}$ |
| `v13_h17` | $17.0\,\text{m}$ | $13.0\,\text{m}$ | $1.308$ | $221\,\text{m}^2$ | $4\text{m} + 9\text{m} + 4\text{m}$ | $4\text{m} + 5\text{m} + 4\text{m}$ |
| `v17_h13` | $13.0\,\text{m}$ | $17.0\,\text{m}$ | $0.765$ | $221\,\text{m}^2$ | $4\text{m} + 5\text{m} + 4\text{m}$ | $4\text{m} + 9\text{m} + 4\text{m}$ |
| `v12_h18` | $18.0\,\text{m}$ | $12.0\,\text{m}$ | $1.500$ | $216\,\text{m}^2$ | $4\text{m} + 10\text{m} + 4\text{m}$ *(opt: $5+8+5$)* | $4\text{m} + 4\text{m} + 4\text{m}$ |
| `v18_h12` | $12.0\,\text{m}$ | $18.0\,\text{m}$ | $0.667$ | $216\,\text{m}^2$ | $4\text{m} + 4\text{m} + 4\text{m}$ | $4\text{m} + 10\text{m} + 4\text{m}$ *(opt: $5+8+5$)* |

- **Exact Coincidence & Thermal Topology**: Piecewise linear tensor transformation guarantees that all 24 paired interzone partition walls remain coincident down to millimeter precision, with zero boundary surface mismatch or geometry warnings in EnergyPlus.
- **Window Scaling & Centering**: Aspect ratio transformation executes prior to `modify_wwr()`, allowing window vertices to adjust so that LHS-sampled target WWRs ($0.20 \le \text{WWR} \le 0.60$) are preserved on every exterior facade.
- **Surrogate Context Feature**: Because surrogates predict percentage deviations relative to baseline (`pct_delta_cooling`, `pct_delta_heating`, `pct_delta_fan`), the minor area variation between $225\,\text{m}^2$ and $216\,\text{m}^2$ ($-4\%$) is naturally normalized, while `aspect_ratio` and `floor_area_m2` provide rich geometric generalization across archetypes.

### Parametric Envelope Thermal Properties ([src/simulation/idf_modifier.py](file:///d:/Projects/FIA/src/simulation/idf_modifier.py))
To capture the full performance spectrum of Canadian commercial office stock—from leaky, uninsulated legacy buildings to high-performance modern constructions—the framework parameterizes continuous envelope physical properties:

| Parameter | Description | Validated Stock Range | Physical Implementation Mechanism |
| --- | --- | --- | --- |
| `r_val_wall` | Exterior Wall Assembly R-value | $1.5\text{--}6.0\,\text{m}^2\cdot\text{K/W}$ ($R\text{-}8.5\text{--}R\text{-}34$) | Decouples `Exterior Wall Insulation` from floors; adjusts thickness $d = (R_{\text{wall}} - R_{\text{substrate}}) \cdot \lambda$ |
| `r_val_roof` | Exterior Roof Assembly R-value | $2.5\text{--}7.0\,\text{m}^2\cdot\text{K/W}$ ($R\text{-}14\text{--}R\text{-}40$) | Injects `Exterior Roof Insulation` into `Exterior Roof` construction |
| `u_val_win` | Window Assembly U-Factor | $0.9\text{--}3.6\,\text{W/m}^2\cdot\text{K}$ | Standardizes fenestration to `WindowMaterial:SimpleGlazingSystem` setting `UFactor` |
| `shgc_win` | Solar Heat Gain Coefficient | $0.22\text{--}0.60$ (dimensionless) | Directly sets `Solar Heat Gain Coefficient` on simple glazing system |
| `is_top_floor` | Top-Floor Boundary Conversion | Boolean (`False` default) | When `True`, converts all 9 roof surfaces from intermediate `Adiabatic` ceilings to active `Outdoors` (sun/wind exposed) |

- **Assembly R-value Calibration**: Substrate non-insulation layer resistances ($R_{\text{substrate, wall}} = 0.487\,\text{m}^2\cdot\text{K/W}$, $R_{\text{substrate, roof}} = 0.690\,\text{m}^2\cdot\text{K/W}$) are analytically subtracted so that the specified target value matches the total effective assembly thermal resistance.
- **Dynamic Sizing Integration**: Envelope adjustments execute prior to EnergyPlus autosizing runs (`run_sizing_only`), ensuring that peak coil capacities and airflow sizing explicitly adapt to envelope thermal loads.

### ASHRAE Guideline 36 (G36) Control Logic ([src/core/g36_sequences.py](file:///d:/Projects/FIA/src/core/g36_sequences.py))
The baseline AHU controller strictly implements high-performance G36 advanced control sequences:

1. **Trim-and-Respond (T&R) Supply Air Temperature (SAT) Reset**:
   - Continuously monitors zone cooling requests (based on zone temperature deviation from setpoint).
   - If cooling requests are received ($R > 0$), SAT setpoint is trimmed down (decreased by $0.15^\circ\text{C}$ per request up to a max step of $-0.2^\circ\text{C}$).
   - If no cooling requests exist ($R = 0$), SAT setpoint responds upwards (rebound by $+0.05^\circ\text{C}$ towards $18.0^\circ\text{C}$).
   - Clamped within hardware limits ($12.0^\circ\text{C} \le \text{SAT}_{\text{sp}} \le 18.0^\circ\text{C}$).

2. **Advanced 4-Region Outdoor Air Economizer ([economizer_flow_2](file:///d:/Projects/FIA/src/core/g36_sequences.py#L40))**:
   - **Region 1 ($T_{\text{oat}} < T_{\text{htg\_lockout}}$)**: Heating lockout mode ($-25.0^\circ\text{C}$ default) and minimum ventilation protection; Outdoor Air (OA) damper locked to minimum position (`min_oa`).
   - **Region 2 ($T_{\text{htg\_lockout}} \le T_{\text{oat}} < \text{SAT}_{\text{sp}}$)**: Modulating economizing mode; OA damper modulates with a $0.1^\circ\text{C}$ deadband and $0.2\,\text{m}^3/\text{s}$ step size to maintain SAT setpoint without mechanical cooling.
   - **Region 3 ($\text{SAT}_{\text{sp}} \le T_{\text{oat}} \le T_{\text{rat}}$)**: Free cooling / integrated economizer mode; OA damper driven to 100% open up to supply airflow to maximize free cooling before or alongside mechanical stages.
   - **Region 4 ($T_{\text{oat}} > T_{\text{rat}}$)**: High-limit shutoff mode; OA damper returned to minimum position when outdoor air temperature exceeds return air temperature.

3. **Environmental Lockouts & Mode of Operation State Machine ([get_mode_setpoints_and_schedules](file:///d:/Projects/FIA/src/core/g36_sequences.py#L154))**:
   - **Mechanical Cooling Lockout (`clg_available`)**: When $T_{\text{oat}} \le \text{SAT}_{\text{sp}}$, mechanical DX/chilled water cooling is locked out (`clg_sch = 0.0`), forcing cooling demand to be satisfied exclusively through 100% free outdoor air economizing.
   - **Seasonal Heating Lockout (`htg_available`)**: When $T_{\text{oat}} > 15.0^\circ\text{C}$, central heating and zone baseboard radiant heating are disabled (`htg_sch = 0.0`).
   - **Occupied Mode (Mode 1)**: Full ventilation and comfort control ($21.0^\circ\text{C}$ heating, $24.0^\circ\text{C}$ cooling); central heating and cooling availability are governed by the respective ambient lockouts.
   - **Warm-Up Mode (Mode 2)**: Pre-occupancy heating; central heating coil forced active (`htg_sch = 1.0`), cooling physically locked off (`clg_sch = 0.0`), OA damper closed (`target_oa = 0.0`).
   - **Cool-Down Mode (Mode 3)**: Pre-occupancy cooling; heating locked off (`htg_sch = 0.0`), cooling enabled subject to economizer lockout (`clg_sch = clg_available`), OA damper closed.
   - **Night Setback Heating (Mode 4)**: AHU fan off, radiant perimeter heating active (`htg_sch = 1.0`), cooling off (`clg_sch = 0.0`), zone setback heating setpoint ($20.0^\circ\text{C}$).
   - **Night Setup Cooling (Mode 5)**: AHU fan active (`ahu_sch = 1.0`), heating off (`htg_sch = 0.0`), cooling enabled subject to economizer lockout (`clg_sch = clg_available`), zone setup cooling setpoint ($25.0^\circ\text{C}$).
   - **Unoccupied Mode (Mode 0)**: AHU off and OA damper closed; perimeter baseboards available for setback if $T_{\text{oat}} \le 15.0^\circ\text{C}$, cooling locked off.

---

## 🔄 Dynamic Archetype Autosizing & Sizing Quantization

To ensure baseline models possess climate- and geometry-appropriate equipment capacities while preventing EnergyPlus from recalculating capacities during fault scenarios, the framework utilizes a robust two-stage sizing and quantization workflow ([src/simulation/idf_modifier.py](file:///d:/Projects/FIA/src/simulation/idf_modifier.py)):

1. **Sizing Pass (`run_sizing_only`)**: Each archetype is sized once under its assigned weather file and parameters ($WWR$, occupancy schedules) with weather file simulation bypassed (`Run Simulation for Weather File Run Periods: No`).
2. **SQLite Extraction & Sizing Quantization ([hardcode_autosized_values](file:///d:/Projects/FIA/src/simulation/idf_modifier.py#L515))**:
   - Design capacities are extracted from the `ComponentSizes` table in `eplusout.sql`.
   - **Cooling Coils**: Quantized up to the nearest 500 W (`math.ceil(raw / 500.0) * 500.0`).
   - **Central Heating Coils**: Quantized up to the nearest 500 W with a 1,000 W safety floor (`max(1000.0, math.ceil(raw / 500.0) * 500.0)`).
   - **Perimeter Baseboards**: Quantized up to the nearest 500 W with a 500 W safety floor (`max(500.0, math.ceil(raw / 500.0) * 500.0)`).
   - Hardcoded into standalone pre-sized archetypes (`output/limited_test/archetypes/arch_{city}_fixed.idf`) prior to parallel fault batch execution.

### Sizing Quantization Impact on Comfort
This quantization eliminated severe undersizing artifacts (e.g., baseboards undersized to 125 W in mild marine climates), reducing baseline occupied unmet comfort hours at the ASHRAE 90.1 standard ($1.1^\circ\text{C}$ tolerance) to **under 45 hours across all Canadian climate zones**:

| Climate / City | Heating Degree Days (HDD18) | Cooling Degree Days (CDD10) | Baseline Cooling (GJ) | Baseline Heating (GJ) | Baseline Fan (GJ) | Absolute Occupied Unmet ($0.5^\circ\text{C}$) | Absolute Occupied Unmet ($1.1^\circ\text{C}$) | Total Annual Unmet ($0.5^\circ\text{C}$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ottawa (ON)** | 4,520 | 1,480 | **51.84** | **25.38** | **7.24** | **149.75 h** | **22.75 h** | **887.75 h** |
| **Toronto (ON)** | 3,890 | 1,510 | **36.74** | **31.80** | **5.68** | **133.00 h** | **37.00 h** | **622.75 h** |
| **Calgary (AB)** | 5,110 | 820 | **28.00** | **34.09** | **7.33** | **185.50 h** | **42.75 h** | **944.50 h** |
| **Vancouver (BC)**| 2,820 | 1,040 | **23.66** | **18.13** | **5.50** | **194.25 h** | **44.25 h** | **980.75 h** |

---

## 🛠️ Implemented Fault Library

The framework models **14 distinct fault types** organized across **6 physical component and control categories**. Faults possess either **Discrete** (binary active/inactive) or **Continuous** (magnitude scalar from 0.01 to 1.00) properties.

| Category | Fault Name | Property | Severity Range | Physical / Control Mechanism |
| --- | --- | --- | --- | --- |
| **mixing_box** | `leaky_damper` | Continuous | 0.01 – 1.00 | Minimum OA damper closure position threshold offset (leakage floor). |
| **mixing_box** | `stuck_damper` | Continuous | 0.01 – 1.00 | Outdoor air damper jammed at a fixed ratio relative to supply air volume. |
| **cooling_coil** | `clg_valve_stuck_open` | Discrete | 0.0 / 1.0 | Hydronic cooling valve stuck 100% open (cooling setpoint forced below MAT). |
| **cooling_coil** | `clg_valve_stuck_closed` | Discrete | 0.0 / 1.0 | Hydronic cooling valve stuck 100% closed (cooling setpoint forced above MAT). |
| **heating_coil** | `htg_valve_stuck_open` | Discrete | 0.0 / 1.0 | Hydronic preheat valve stuck 100% open (heating setpoint driven high). |
| **heating_coil** | `htg_valve_stuck_closed` | Discrete | 0.0 / 1.0 | Hydronic preheat valve stuck 100% closed (heating setpoint suppressed). |
| **state_of_operation** | `no_eco_clg` | Discrete | 0.0 / 1.0 | Damper fails to open during integrated free cooling ($T_{\text{oat}} > \text{SAT}_{\text{sp}}$), closing to `min_oa` and forcing mechanical cooling. |
| **state_of_operation** | `high_htg_limit_tmp` | Continuous | 0.01 – 1.00 | Erroneous low-temperature economizer lockout threshold ($-25.0^\circ\text{C} \rightarrow 5.0^\circ\text{C}$). |
| **sat_reset** | `manual_sat_reset` | Discrete | 0.0 / 1.0 | Disables dynamic reset; forces static seasonal SAT ($18^\circ\text{C}$ winter / $12^\circ\text{C}$ summer), synchronized with cooling lockout. |
| **sat_reset** | `fixed_sat` | Continuous | 0.01 – 1.00 | Forces static SAT setpoint ($15^\circ\text{C}$ for $\le 0.5$, $12^\circ\text{C}$ for $> 0.5$), synchronized with cooling lockout. |
| **mode_of_operation** | `always_on` | Discrete | 0.0 / 1.0 | AHU supply fan override forcing continuous 24/7 operation with lockout-aware schedules. |
| **mode_of_operation** | `no_setup` | Discrete | 0.0 / 1.0 | Disables unoccupied night setup cooling. |
| **mode_of_operation** | `unocc_clg_sp_too_low` | Continuous | 0.01 – 1.00 | Shifts unoccupied cooling setup threshold downwards ($27^\circ\text{C} \rightarrow 22^\circ\text{C}$). |
| **mode_of_operation** | `unocc_clg_sp_too_high` | Continuous | 0.01 – 1.00 | Shifts unoccupied cooling setup threshold upwards ($27^\circ\text{C} \rightarrow 32^\circ\text{C}$). |

### Runtime Controller Synchronization ([src/core/hvac_controller.py](file:///d:/Projects/FIA/src/core/hvac_controller.py))
- **SAT Fault Mechanical Cooling Lockout**: For `manual_sat_reset` and `fixed_sat`, when in Occupied mode, `clg_sch` is set to `0.0` whenever $T_{\text{oat}} \le \text{SAT}_{\text{sp}}$ (unless valve stuck open/closed faults override), maintaining physical fidelity with Guideline 36 economizing.
- **Atomic Mode Overrides**: Mode-altering faults (`always_on`, `no_setup`, `unocc_clg_sp_too_low`, `unocc_clg_sp_too_high`) update `ahu_sch`, `htg_sch`, `clg_sch`, and `zone_setpoints` atomically through [get_mode_setpoints_and_schedules](file:///d:/Projects/FIA/src/core/g36_sequences.py#L154), guaranteeing environmental lockouts are consistently evaluated across all operational states.

---

## ⚡ EnergyPlus API Integration & Multi-Processing

The simulation engine directly interfaces Python with the C++ EnergyPlus API runtime:
1. **State Manager Bridge ([src/core/hvac_controller.py](file:///d:/Projects/FIA/src/core/hvac_controller.py))**: Manages runtime variable handles for zone temperatures, airflow rates, coil node temperatures, and energy transfers.
2. **Timestep Callback Binding**: Registers custom G36 control and fault logic at `callback_after_predictor_before_hvac_managers`.
3. **Multiprocessing Isolation**: Spawns isolated worker processes operating in dedicated workspace folders (`output/worker_XX`) with automatic per-run cleanup to prevent C++ memory leaks and disk saturation.

---

## 💻 Usage & Execution Commands

### 1. Multi-Weather Verification Batch Test (60 Runs)
To execute the standardized 4-city verification suite (Calgary, Ottawa, Toronto, Vancouver across 15 scenarios):
```bash
python -m src.simulation.runner_limited_test
```
*Results are saved in `data/limited_batch_results.csv` and documented in [VERIFICATION_METHODS_AND_LOGIC.md](file:///d:/Projects/FIA/VERIFICATION_METHODS_AND_LOGIC.md).*

### 2. Multi-Archetype Dataset Generation (Parallel)
To generate the multi-archetype dataset across 30 building archetypes, varied climates, and stratified single/dual fault matrices:
```bash
python -m src.simulation.generator_multi_archetype --max-workers 8
```

### 3. Multi-Archetype Surrogate Training & Evaluation
To train XGBoost models for relative energy changes (`pct_delta_cooling`, `pct_delta_heating`, `pct_delta_fan`) and comfort changes (`delta_unmet_hours`):
```bash
python -m src.ml.surrogate_trainer_multi_archetype
```
*Model artifacts are saved in `models/surrogates/multi_archetype/` and diagnostics in `visualizations/multi_archetype/surrogate_diagnostics/`.*

### 4. Dual-Fault Compounding Interaction Analysis
To quantify non-linear synergies/antagonisms and generate 14x14 interaction heatmaps:
```bash
python -m src.analysis.compounding_analysis
```
*Outputs are saved in `visualizations/multi_archetype/compounding_interactions/`.*

### 5. Surrogate Model Diagnostics & Parity Grids
To generate publication-quality 2x2 parity grids (`paper_2x2_parity_grid.png/svg`) and SHAP feature importance beeswarms:
```bash
python -m src.analysis.surrogate_diagnostics
```

### 6. Single-Archetype Simulation & Analysis
To analyze single-building batch simulation results and generate interactive Plotly dashboards:
```bash
python -m src.analysis.single_archetype_analysis
```
*Outputs are saved in `visualizations/single_archetype/simulation_impacts/`.*

### 7. Interactive Streamlit Dashboard
To launch the decision-support web application:
```bash
streamlit run app.py
```
Access the dashboard at `http://localhost:8501`.

---

## 📌 Research & Practical Impact

This framework enables building owners, facility engineers, and researchers to:
1. **Quantify Multi-Fault Synergies**: Identify severe compounding fault combinations where joint degradation far exceeds individual fault penalties.
2. **Generalize Across Climates & Archetypes**: Use surrogate models trained on building geometry ($WWR$), occupancy schedules, and climate degree days ($HDD_{18}$, $CDD_{10}$) without re-running full annual simulations.
3. **Optimize Building Decarbonization**: Prioritize HVAC control maintenance by directly evaluating the comfort, energy, and carbon penalties of operational drift under realistic ASHRAE Guideline 36 supervisory controls.
