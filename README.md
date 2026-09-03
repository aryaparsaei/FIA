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
│   │   ├── idf_modifier.py                 # Parametric IDF modifier (WWR & occupancy schedules)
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
│       ├── weather_utils.py                # EPW degree day analysis (HDD18, CDD10)
│       ├── post_analysis.py                # ASHRAE 90.1 unmet hours & annual energy aggregator
│       ├── single_archetype_analysis.py    # Stacked comparisons & interactive Plotly dashboard
│       ├── surrogate_diagnostics.py        # Publication 2x2 parity grids & SHAP beeswarms
│       ├── compounding_analysis.py         # 14x14 dual-fault interaction compounding heatmaps
│       └── __init__.py
│
├── notebooks/                              # Exploratory Jupyter Notebooks
├── app.py                                  # Interactive Streamlit decision-support app
├── requirements.txt                        # Python dependencies
└── README.md                               # Repository documentation
```

---

## 🏛️ Baseline Model & ASHRAE Guideline 36 Sequences

### Baseline Building Model
The simulation baseline is built on a 9-zone commercial office building model (`9_zones_API_fixed_V26-1.idf`) featuring:
- **Central Air Handling Unit (AHU)** with supply fan, hydronic preheat coil, hydronic cooling coil, and outdoor air mixing box.
- **Variable Air Volume (VAV) Terminal Units** serving 9 distinct thermal zones (Perimeter: Northwest, North, Northeast, East, Southeast, South, Southwest, West; plus Core).
- **Simulated Weather Locations**: Canadian Weather Year for Energy Calculation (CWEC) files for Ottawa, Toronto, Calgary, and Vancouver.

### ASHRAE Guideline 36 (G36) Control Logic (`src/core/g36_sequences.py`)
The baseline AHU controller strictly implements high-performance G36 advanced control sequences:

1. **Trim-and-Respond (T&R) Supply Air Temperature (SAT) Reset**:
   - Continuously monitors zone cooling requests (based on zone temperature deviation from setpoint).
   - If cooling requests are received ($R > 0$), SAT setpoint is trimmed down (decreased by $0.15^\circ\text{C}$ per request up to a max step of $-0.2^\circ\text{C}$).
   - If no cooling requests exist ($R = 0$), SAT setpoint responds upwards (rebound by $+0.05^\circ\text{C}$ towards $18^\circ\text{C}$).
   - Clamped within hardware limits ($12.0^\circ\text{C} \le \text{SAT}_{\text{sp}} \le 18.0^\circ\text{C}$).

2. **Advanced 4-Region Outdoor Air Economizer**:
   - **Region 1 ($T_{\text{oat}} < T_{\text{freeze}}$)**: Freeze protection & minimum ventilation mode; Outdoor Air (OA) damper locked to minimum position.
   - **Region 2 ($T_{\text{freeze}} \le T_{\text{oat}} < \text{SAT}_{\text{sp}}$)**: Modulating economizing mode; OA damper modulates to maintain SAT setpoint without mechanical cooling.
   - **Region 3 ($\text{SAT}_{\text{sp}} \le T_{\text{oat}} \le T_{\text{rat}}$)**: Free cooling / maximum economizer mode; OA damper driven to 100% open to maximize free cooling.
   - **Region 4 ($T_{\text{oat}} > T_{\text{rat}}$)**: High-limit shutoff mode; OA damper returned to minimum position when outdoor air enthalpy/temperature exceeds return air temperature.

3. **Mode of Operation State Machine**:
   - **Occupied Mode**: Full ventilation and thermal control during scheduled hours.
   - **Warm-Up / Cooldown Mode**: 2 hours prior to occupancy; AHU running with OA damper closed.
   - **Unoccupied Mode**: AHU off and OA damper closed during non-scheduled hours.
   - **Night Setup Mode**: Unoccupied override activated if any zone temperature exceeds the setup threshold ($27^\circ\text{C}$ baseline).

---

## 🔄 Dynamic Archetype Autosizing & Capacity Hardcoding

To ensure baseline models have climate- and geometry-appropriate equipment capacities while preventing EnergyPlus from dynamically recalculating capacities during fault scenarios, the pipeline employs a two-stage sizing workflow:

1. **Sizing Pass (`run_sizing_only`)**: Each archetype is sized once under its assigned weather file and parameters ($WWR$, occupancy schedules) with weather file simulation bypassed (`Run Simulation for Weather File Run Periods: No`).
2. **SQLite Extraction & Hardcoding (`hardcode_autosized_values`)**: Explicit design capacities are extracted from the `ComponentSizes` table in `eplusout.sql` and hardcoded into the archetype IDF before parallel fault simulations begin.

### `HVACTemplate` Subcomponent & Sizing Table Mapping

| `HVACTemplate` Object & Parameter | Expanded Subcomponent Name | Extracted Sizing Metric Description | Unit |
|---|---|---|---|
| **`HVACTemplate:System:PackagedVAV`** | | | |
| `Supply Fan Maximum Flow Rate` | `AHU1 SUPPLY FAN` | `DESIGN SIZE MAXIMUM FLOW RATE` | $\text{m}^3/\text{s}$ |
| `Cooling Coil Gross Rated Total Capacity` | `AHU1 COOLING COIL` | `DESIGN SIZE HIGH SPEED GROSS RATED TOTAL COOLING CAPACITY` | $\text{W}$ |
| `Cooling Coil Gross Rated Sensible Heat Ratio`| `AHU1 COOLING COIL` | `DESIGN SIZE HIGH SPEED RATED SENSIBLE HEAT RATIO` | $-$ |
| `Heating Coil Capacity` | `AHU1 HEATING COIL` | `DESIGN SIZE NOMINAL CAPACITY` | $\text{W}$ |
| `Maximum Outdoor Air Flow Rate` | `AHU1 OA CONTROLLER` | `MAXIMUM OUTDOOR AIR FLOW RATE` | $\text{m}^3/\text{s}$ |
| `Minimum Outdoor Air Flow Rate` | `AHU1 OA CONTROLLER` | `MINIMUM OUTDOOR AIR FLOW RATE` | $\text{m}^3/\text{s}$ |
| `Humidifier Rated Electric Power` | System Default | Direct constant fallback | $\text{W}$ |
| **`HVACTemplate:Zone:VAV` (per zone)** | | | |
| `Supply Air Maximum Flow Rate` | `<ZONE> VAV` | `DESIGN SIZE MAXIMUM AIR FLOW RATE` | $\text{m}^3/\text{s}$ |
| `Baseboard Heating Capacity` | `<ZONE> BASEBOARD HEAT` | `DESIGN SIZE HEATING DESIGN CAPACITY` | $\text{W}$ |

*Note: The pipeline also natively supports explicit standard EnergyPlus components (`Fan:VariableVolume`, `Coil:Cooling:Water`, `Coil:Heating:Water`, `AirTerminal:SingleDuct:VAV:Reheat`, `ZoneHVAC:Baseboard:Convective:Electric`, and direct DX/electric coils) for detailed non-template models.*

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
| **state_of_operation** | `no_eco_clg` | Discrete | 0.0 / 1.0 | Overrides G36 state machine to bypass free air economizer, forcing mechanical cooling. |
| **state_of_operation** | `high_htg_limit_tmp` | Continuous | 0.01 – 1.00 | Erroneous low-temperature economizer lockout threshold ($-10^\circ\text{C} \rightarrow 5^\circ\text{C}$). |
| **sat_reset** | `manual_sat_reset` | Discrete | 0.0 / 1.0 | Disables dynamic reset; forces static seasonal SAT ($18^\circ\text{C}$ winter / $12^\circ\text{C}$ summer). |
| **sat_reset** | `fixed_sat` | Continuous | 0.01 – 1.00 | Forces static SAT setpoint ($15^\circ\text{C}$ for $\le 0.5$, $12^\circ\text{C}$ for $> 0.5$). |
| **mode_of_operation** | `always_on` | Discrete | 0.0 / 1.0 | AHU supply fan override forcing continuous 24/7 operation. |
| **mode_of_operation** | `no_setup` | Discrete | 0.0 / 1.0 | Disables unoccupied night setup cooling. |
| **mode_of_operation** | `unocc_clg_sp_too_low` | Continuous | 0.01 – 1.00 | Shifts unoccupied cooling setup threshold downwards ($27^\circ\text{C} \rightarrow 22^\circ\text{C}$). |
| **mode_of_operation** | `unocc_clg_sp_too_high` | Continuous | 0.01 – 1.00 | Shifts unoccupied cooling setup threshold upwards ($27^\circ\text{C} \rightarrow 32^\circ\text{C}$). |

---

## ⚡ EnergyPlus API Integration & Multi-Processing

The simulation engine directly interfaces Python with the C++ EnergyPlus API runtime:
1. **State Manager Bridge (`src/core/hvac_controller.py`)**: Manages runtime variable handles for zone temperatures, airflow rates, coil node temperatures, and energy transfers.
2. **Timestep Callback Binding**: Registers custom G36 control and fault logic at `callback_after_predictor_before_hvac_managers`.
3. **Multiprocessing Isolation**: Spawns isolated worker processes operating in dedicated workspace folders (`output/worker_XX`) with automatic per-run cleanup to prevent C++ memory leaks and disk saturation.

---

## 💻 Usage & Execution Commands

### 1. Multi-Archetype Dataset Generation (Parallel)
To generate the multi-archetype dataset across 30 building archetypes, varied climates, and stratified single/dual fault matrices:
```bash
python -m src.simulation.generator_multi_archetype --max-workers 8
```

### 2. Multi-Archetype Surrogate Training & Evaluation
To train XGBoost models for relative energy changes (`pct_delta_cooling`, `pct_delta_heating`, `pct_delta_fan`) and comfort changes (`delta_unmet_hours`):
```bash
python -m src.ml.surrogate_trainer_multi_archetype
```
*Model artifacts are saved in `models/surrogates/multi_archetype/` and diagnostics in `visualizations/multi_archetype/surrogate_diagnostics/`.*

### 3. Dual-Fault Compounding Interaction Analysis
To quantify non-linear synergies/antagonisms and generate 14x14 interaction heatmaps:
```bash
python -m src.analysis.compounding_analysis
```
*Outputs are saved in `visualizations/multi_archetype/compounding_interactions/`.*

### 4. Surrogate Model Diagnostics & Parity Grids
To generate publication-quality 2x2 parity grids (`paper_2x2_parity_grid.png/svg`) and SHAP feature importance beeswarms:
```bash
python -m src.analysis.surrogate_diagnostics
```

### 5. Single-Archetype Simulation & Analysis
To analyze single-building batch simulation results and generate interactive Plotly dashboards:
```bash
python -m src.analysis.single_archetype_analysis
```
*Outputs are saved in `visualizations/single_archetype/simulation_impacts/`.*

### 6. Interactive Streamlit Dashboard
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
3. **Optimize Building Decarbonization**: Prioritize HVAC control maintenance by directly evaluating the comfort, energy, and carbon penalties of operational drift.
