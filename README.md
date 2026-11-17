# Simulation-Based Fault Impact Analysis (FIA) & Multi-Archetype Conformal Surrogate Framework

An end-to-end, automated building energy simulation, deterministic surrogate modeling, **Inductive Conformal Prediction (ICP)**, and multi-domain fault interaction pipeline designed to model, quantify, and predict the energy use and thermal comfort impacts of physical HVAC faults and control sequence degradation across diverse commercial building archetypes and climate zones.

This repository integrates the **EnergyPlus v26.1 Python API** directly with high-performance **ASHRAE Guideline 36 (G36)** supervisory control sequences. The framework generates large-scale parametric datasets across continuous building geometry, operational schedules, 3-tier building vintage envelope cohorts, and a 6-tier decoupled system-and-zone fault sampling matrix (**11,790 in-domain simulations** + **1,200 out-of-domain transferability simulations**). These datasets train high-accuracy **XGBoost Regressors** paired with **Locally Adaptive Inductive Conformal Prediction (ICP)** to deliver mathematically guaranteed credibility intervals (80% and 90% nominal coverage) under the **Facility Manager Information Gap**.

---

## 🏗️ Repository Architecture

```text
FIA/
│
├── config/                                         # Fault definitions and taxonomy schemas
│   ├── fault_types.csv                             # Master taxonomy of 18 fault types (14 system + 4 zone)
│   └── FIA - Fault List.xlsx                       # Engineering reference workbook for fault definitions
│
├── data/                                           # Production simulation datasets & manifests
│   ├── baseline_archetypes_manifest.csv            # 30-archetype stratified parameters & weather assignments
│   ├── multi_archetype_outputs_final.csv           # Full 11,790-run decoupled system+zone dataset (36 features)
│   ├── transferability_combined_test_outputs.csv   # 1,200-run out-of-domain test dataset (Montreal, Halifax, Saskatoon)
│   └── manifests/                                  # Scenario matrices, sensitivity & transferability summaries
│       ├── manifest_system_zone_12k.csv            # 11,790-run master simulation task manifest
│       ├── manifest_combined_transferability.csv   # 1,200-run out-of-domain task manifest
│       ├── sample_size_sensitivity_summary.csv     # Learning curve convergence metrics (10% to 100% budget)
│       └── transferability_combined_*.csv          # Out-of-domain evaluation & stratified summary tables
│
├── models/                                         # Building IDF models, weather files, and trained ICP surrogates
│   ├── building/                                   # EnergyPlus IDF templates and CWEC EPW weather files
│   │   ├── 9_zones_API_fixed_V26-1.idf             # Baseline 9-zone commercial office model (EnergyPlus v26.1)
│   │   ├── CAN_AB_Calgary.718770_CWEC.epw          # Calgary CWEC weather file (Zone 7, Very Cold)
│   │   ├── CAN_ON_Ottawa.716280_CWEC.epw           # Ottawa CWEC weather file (Zone 6A, Cold Continental)
│   │   ├── CAN_ON_Toronto.716240_CWEC.epw          # Toronto CWEC weather file (Zone 5A, Cool Continental)
│   │   ├── CAN_BC_Vancouver.718920_CWEC.epw        # Vancouver CWEC weather file (Zone 4C, Marine Mild)
│   │   ├── TestWeathers/                           # Out-of-domain test EPWs (Montreal, Halifax, Saskatoon)
│   │   └── archetypes/                             # Dynamically sized IDFs (arch_01..30 & trans_arch_01..12)
│   └── 20261013_combined_srgts/                    # Production 36-feature XGBoost + Adaptive ICP surrogates
│       ├── base_model_pct_delta_*.joblib           # Primary deterministic point-prediction XGBoost models
│       ├── dispersion_model_pct_delta_*.joblib     # Auxiliary residual dispersion models sigma_hat(X)
│       ├── conformal_metadata_pct_delta_*.json     # Calibrated finite-sample quantiles (q_hat_80, q_hat_90)
│       ├── conformal_performance_summary.csv       # Point accuracy (R2, MAE, RMSE) & ICP coverage (PICP, MPIW)
│       └── conformal_fault_stratified_report.csv   # Conditional coverage across all 8 fault categories
│
├── src/                                            # Modular Python package
│   ├── core/                                       # Stage 1 & 2: EnergyPlus API & G36 / Fault Runtime
│   │   ├── g36_sequences.py                        # Fault-free ASHRAE Guideline 36 control sequences
│   │   ├── fault_library.py                        # Physical & control fault models (14 system + 4 zone)
│   │   ├── hvac_controller.py                      # Runtime state manager & dual API callback bridge
│   │   └── __init__.py
│   ├── simulation/                                 # Stage 3: Parametric IDF Modifiers & Batch Orchestrators
│   │   ├── idf_modifier.py                         # Aspect ratio transform, 3-tier envelope, WWR, SQLite sizing
│   │   ├── generator_multi_archetype.py            # 30-archetype manifest & 11,790-run 6-tier scenario generator
│   │   ├── batch_runner_multi_archetype.py         # Unified CLI for parallel multi-archetype execution
│   │   ├── generator_combined_transferability.py   # 12-archetype, 1,200-run out-of-domain matrix generator
│   │   ├── batch_runner_combined_transferability.py# Parallel batch runner for out-of-domain transferability
│   │   ├── runner_single.py                        # Single-simulation CLI & programmatic runner (baseline/fault)
│   │   └── __init__.py
│   ├── ml/                                         # Stage 4: Surrogate Training & Conformal Prediction
│   │   ├── surrogate_trainer_adaptive_conformal.py # 3-way split XGBoost + Magnitude/Dispersion Adaptive ICP
│   │   ├── evaluate_combined_transferability.py    # Out-of-domain generalization & coverage evaluator
│   │   ├── generate_sample_size_sensitivity.py     # Sample sufficiency & learning curve evaluator
│   │   └── __init__.py
│   └── analysis/                                   # KPI Extraction & Diagnostic Visualization Utilities
│       ├── post_analysis.py                        # ASHRAE 90.1 unmet hours & annual energy GJ aggregator
│       ├── weather_utils.py                        # EPW degree-day calculator (HDD18, CDD10)
│       ├── baseline_diagnostics_plotter.py         # 15-min stacked energy, zone temp, and AHU profile plotter
│       ├── compounding_analysis.py                 # Dual-fault non-linear synergy/antagonism heatmaps
│       └── __init__.py
│
├── scripts/                                        # Standalone verification & plotting scripts
│   ├── verify_zone_faults.py                       # 8-scenario isolated zone-level physical verification suite
│   └── generate_zone_verification_plots.py         # Time-series diagnostic plots for zone-level faults
│
├── tests/                                          # Automated pytest verification suite
│   ├── test_aspect_ratio_geometry.py               # Aspect ratio transformation, partition pairing, WWR
│   ├── test_envelope_modifier.py                   # Envelope R-values, SimpleGlazing, SQLite autosizing
│   ├── test_simulation_counts.py                   # 11,790-run 6-tier matrix & LHS spread verification
│   └── test_surrogate_adaptive_conformal.py        # 3-way split disjointness & ICP finite-sample quantile math
│
├── Documentation/                                  # Technical reports, verification walkthroughs & audits
│   ├── fia_codebase_and_methodology_audit.md       # End-to-end architecture audit & pipeline reference
│   ├── 20261013_combined_srgts_analysis.md         # In-domain 36-feature ICP surrogate validation report
│   ├── transferability_evaluation_combined.md      # Out-of-domain transferability report (1,200 runs)
│   ├── zone_level_fault_verification.md            # Zone-level actuator decoupling & physical verification
│   ├── baseline_analysis.md                        # Occupancy transition dynamics & callback timing analysis
│   └── VERIFICATION_METHODS_AND_LOGIC.md           # G36 sequence & multi-climate verification report
│
├── visualizations/                                 # Publication-ready vector (.svg) and raster (.png) figures
│   ├── 20261013_combined_srgts/                    # In-domain ICP parity grids, clouds, learning curves
│   ├── 20261019_transferability/                   # Out-of-domain parity, city bars, radar & coverage matrices
│   ├── baseline_analysis/                          # Schedule transition dynamics & annual energy comparison
│   ├── baseline_diagnostics/                       # Multi-climate 15-min baseline profiles (4 training cities)
│   ├── single_baseline_diagnostics/                # Single-run stacked energy, zone temp & AHU profiles
│   ├── zone_fault_verification/                    # Zone VAV damper & radiant fault verification plots
│   └── multi_archetype/                            # Dual-fault compounding heatmaps & SHAP diagnostics
│
├── archive/                                        # Archived legacy scripts, intermediate datasets & phase models
├── output/                                         # Ephemeral runtime working directory for EnergyPlus runs
├── requirements.txt                                # Python package dependencies
└── README.md                                       # Repository documentation
```

---

## 🏛️ Stage 1: Baseline Archetype Sampling Architecture ($N=30$)

To establish physically consistent building energy baselines that capture the architectural, envelope, and climatic heterogeneity of the commercial building stock, the framework employs a multi-dimensional stratified sampling methodology across $N=30$ training archetypes (plus $N=12$ unseen out-of-domain test archetypes).

```mermaid
flowchart TD
    A["Building Stock Stratification (N = 30)"] --> B["4 Canadian CWEC Climates<br/>Calgary, Ottawa, Toronto, Vancouver"]
    A --> C["3-Tier Vintage Stock<br/>Tier 1: Legacy (Pre-1990)<br/>Tier 2: Standard Code (1990-2015)<br/>Tier 3: High Performance (Post-2015)"]
    A --> D["7 Aspect Ratio Presets<br/>h + v = 30 m, P = 60 m"]
    
    B --> E["Balanced Allocation Matrix<br/>Zero Collinearity (rho = 0.00)<br/>>= 2 baselines/tier/climate"]
    C --> E
    D --> E
    
    E --> F["Continuous Sampling<br/>2D LHS: WWR in [0.20, 0.60], Occ_Hours in [8.0, 16.0] h<br/>4D LHS per Tier: R_wall, R_roof, U_win, SHGC_win"]
    F --> G["EnergyPlus Autosizing & Sizing Quantization<br/>ComponentSizes hardcoded into arch_01..30.idf"]
```

### 1. Stratified Archetype Matrix Alignment
The framework programmatically balances weather files ($K=4$) and baseline counts ($N=30$), completely decoupling climate locations from vintage tiers ([data/baseline_archetypes_manifest.csv](file:///d:/Projects/FIA/data/baseline_archetypes_manifest.csv)):

| CWEC Weather Location | ASHRAE Climate Zone | $\text{HDD}_{18}$ ($^\circ\text{C}\cdot\text{d}$) | $\text{CDD}_{10}$ ($^\circ\text{C}\cdot\text{d}$) | Tier 1 (Legacy) | Tier 2 (Standard) | Tier 3 (High Perf.) | Total Baselines |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CAN_AB_Calgary.718770_CWEC.epw`** | Zone 7 (Very Cold) | 5,026.0 | 666.1 | 3 | 3 | 2 | **8** |
| **`CAN_ON_Ottawa.716280_CWEC.epw`** | Zone 6A (Cold) | 4,554.0 | 1,173.3 | 3 | 2 | 3 | **8** |
| **`CAN_ON_Toronto.716240_CWEC.epw`** | Zone 5A (Cool) | 3,899.5 | 1,246.8 | 2 | 3 | 2 | **7** |
| **`CAN_BC_Vancouver.718920_CWEC.epw`**| Zone 4C (Marine) | 3,019.8 | 844.5 | 2 | 2 | 3 | **7** |
| **Total Training Archetypes** | — | — | — | **10** | **10** | **10** | **30** |

### 2. 3-Tier Building Vintage Definitions
Continuous physical envelope assemblies are sampled using per-tier 4D Latin Hypercube Sampling (LHS) within strict code-coherent parameter bounds ([src/simulation/idf_modifier.py](file:///d:/Projects/FIA/src/simulation/idf_modifier.py)):

| Vintage Cohort | Architectural Era & Reference Standard | $R_{\text{wall}}$ ($\text{m}^2\cdot\text{K/W}$) | $R_{\text{roof}}$ ($\text{m}^2\cdot\text{K/W}$) | $U_{\text{win}}$ ($\text{W/m}^2\cdot\text{K}$) | $\text{SHGC}_{\text{win}}$ (—) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Tier 1: Legacy** | Pre-1990 uninsulated/minimally insulated masonry, early glazing | $1.50\text{ -- }2.20$ | $2.50\text{ -- }3.50$ | $2.80\text{ -- }3.60$ | $0.50\text{ -- }0.65$ |
| **Tier 2: Standard Code** | 1990–2015 ASHRAE 90.1 / NECB baseline commercial stock | $2.80\text{ -- }4.00$ | $4.00\text{ -- }5.50$ | $1.70\text{ -- }2.20$ | $0.35\text{ -- }0.45$ |
| **Tier 3: High Performance** | Post-2015 continuous exterior insulation, triple-pane Low-E | $4.50\text{ -- }6.00$ | $5.80\text{ -- }7.00$ | $0.90\text{ -- }1.30$ | $0.22\text{ -- }0.30$ |

- **Analytical Substrate Resistance Calibration**: Non-insulation substrate resistances ($R_{\text{sub, wall}} = 0.4871\,\text{m}^2\cdot\text{K/W}$, $R_{\text{sub, roof}} = 0.6900\,\text{m}^2\cdot\text{K/W}$) are analytically subtracted so the target parameter directly governs the effective assembly R-value.
- **Top-Floor Roof Exposure**: All 9 roof surfaces are converted to outdoors-exposed, sun/wind-exposed roofs (`is_top_floor=True`).

### 3. Parametric Aspect Ratio Geometry Presets ($h+v=30\,\text{m}$)
Building footprint is varied across 7 aspect ratio presets while holding gross envelope perimeter invariant ($P = 2(h + v) = 60.0\,\text{m}$, gross exterior wall area $= 210.0\,\text{m}^2$):

| Preset Key | North/South ($h$) | West/East ($v$) | Aspect Ratio ($h/v$) | Floor Area | X Zoning (West + Core + East) | Y Zoning (South + Core + North) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_15x15` | $15.0\,\text{m}$ | $15.0\,\text{m}$ | $1.000$ | $225\,\text{m}^2$ | $4\text{m} + 7\text{m} + 4\text{m}$ | $4\text{m} + 7\text{m} + 4\text{m}$ |
| `v14_h16` | $16.0\,\text{m}$ | $14.0\,\text{m}$ | $1.143$ | $224\,\text{m}^2$ | $4\text{m} + 8\text{m} + 4\text{m}$ | $4\text{m} + 6\text{m} + 4\text{m}$ |
| `v16_h14` | $14.0\,\text{m}$ | $16.0\,\text{m}$ | $0.875$ | $224\,\text{m}^2$ | $4\text{m} + 6\text{m} + 4\text{m}$ | $4\text{m} + 8\text{m} + 4\text{m}$ |
| `v13_h17` | $17.0\,\text{m}$ | $13.0\,\text{m}$ | $1.308$ | $221\,\text{m}^2$ | $4\text{m} + 9\text{m} + 4\text{m}$ | $4\text{m} + 5\text{m} + 4\text{m}$ |
| `v17_h13` | $13.0\,\text{m}$ | $17.0\,\text{m}$ | $0.765$ | $221\,\text{m}^2$ | $4\text{m} + 5\text{m} + 4\text{m}$ | $4\text{m} + 9\text{m} + 4\text{m}$ |
| `v12_h18` | $18.0\,\text{m}$ | $12.0\,\text{m}$ | $1.500$ | $216\,\text{m}^2$ | $4\text{m} + 10\text{m} + 4\text{m}$ | $4\text{m} + 4\text{m} + 4\text{m}$ |
| `v18_h12` | $12.0\,\text{m}$ | $18.0\,\text{m}$ | $0.667$ | $216\,\text{m}^2$ | $4\text{m} + 4\text{m} + 4\text{m}$ | $4\text{m} + 10\text{m} + 4\text{m}$ |

---

## ⚡ ASHRAE Guideline 36 Supervisory Sequences

The baseline controller ([src/core/g36_sequences.py](file:///d:/Projects/FIA/src/core/g36_sequences.py) & [src/core/hvac_controller.py](file:///d:/Projects/FIA/src/core/hvac_controller.py)) implements ASHRAE Guideline 36 supervisory control sequences:

1. **Trim-and-Respond (T&R) Supply Air Temperature Reset**:
   - Monitored zone cooling requests dynamically trim SAT setpoint downwards by $-0.15^\circ\text{C}$ per request up to a maximum step of $-0.20^\circ\text{C}$ per timestep.
   - When zero cooling requests exist, SAT responds upwards by $+0.05^\circ\text{C}$ towards $18.0^\circ\text{C}$, bounded within $12.0^\circ\text{C} \le \text{SAT}_{\text{sp}} \le 18.0^\circ\text{C}$.
2. **Advanced 4-Region Outdoor Air Economizer**:
   - **Region 1 ($T_{\text{oat}} < -25.0^\circ\text{C}$)**: Heating lockout & minimum ventilation mode; outdoor damper locked to `min_oa`.
   - **Region 2 ($-25.0^\circ\text{C} \le T_{\text{oat}} < \text{SAT}_{\text{sp}}$)**: Modulating economizer mode; damper modulates with $0.1^\circ\text{C}$ deadband to maintain $\text{SAT}_{\text{sp}}$ without mechanical cooling.
   - **Region 3 ($\text{SAT}_{\text{sp}} \le T_{\text{oat}} \le T_{\text{rat}}$)**: Integrated free cooling mode; damper driven to $100\%$ open (`max_oa`).
   - **Region 4 ($T_{\text{oat}} > T_{\text{rat}}$)**: High-limit shutoff mode; outdoor damper returned to `min_oa`.
3. **6-Mode State Machine & Environmental Lockouts (G36 Section 5.1)**:
   - **Mode 0 (Unoccupied)**: AHU supply fan OFF (`ahu_sch = 0.0`), OA damper closed, zone setpoints relaxed to $[18.0^\circ\text{C}, 27.0^\circ\text{C}]$.
   - **Mode 1 (Occupied)**: AHU supply fan ON (`ahu_sch = 1.0`), OA economizer active, occupied zone setpoints $[21.0^\circ\text{C}, 24.0^\circ\text{C}]$.
   - **Mode 2 (Warm-Up)**: Pre-occupancy morning heating recovery; AHU fan ON, OA closed, mechanical cooling locked OFF (`clg_sch = 0.0`), central heating coil setpoint raised to $21.0^\circ\text{C}$.
   - **Mode 3 (Cool-Down)**: Pre-occupancy morning cooling recovery; AHU fan ON, OA closed, central heating locked OFF (`htg_sch = 0.0`).
   - **Mode 4 (Night Setback Heating)** & **Mode 5 (Night Setup Cooling)**: Unoccupied recovery modes with **$2.0^\circ\text{C}$ hysteresis deadband state latching** to prevent timestep bang-bang short-cycling:
     - Mode 4 triggers when $\min(T_{\text{zone}}) < 18.0^\circ\text{C}$ and latches until all zones recover above $20.0^\circ\text{C}$.
     - Mode 5 triggers when $\max(T_{\text{zone}}) > 27.0^\circ\text{C}$ and latches until all zones cool below $25.0^\circ\text{C}$.
   - **Mechanical Cooling Lockout ($0.5^\circ\text{C}$ Hysteresis)**: Mechanical cooling is locked out (`clg_sch = 0.0`) when $T_{\text{oat}} \le \text{SAT}_{\text{sp}} - 0.5^\circ\text{C}$ and re-enabled only when $T_{\text{oat}} > \text{SAT}_{\text{sp}} + 0.5^\circ\text{C}$.
   - **Seasonal Heating Lockout**: Central heating and zone baseboards are locked out (`htg_sch = 0.0`) when $T_{\text{oat}} > 15.0^\circ\text{C}$.

---

## 🛠️ Stage 2 & 3: Fault Taxonomy & Decoupled Sampling Matrix

### 1. Unified 18-Fault Taxonomy ([config/fault_types.csv](file:///d:/Projects/FIA/config/fault_types.csv) & [src/core/fault_library.py](file:///d:/Projects/FIA/src/core/fault_library.py))

| Scope | Category | Fault Name | Type | Operational Range | Physical / Control Degradation Mechanism |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **System** | `mixing_box` | `leaky_damper` | Continuous | $0.10\text{ -- }0.60$ | Minimum outdoor air damper leakage floor (`max(target_oa, leak_ratio * sa_flow)`). |
| **System** | `mixing_box` | `stuck_damper` | Continuous | $0.10\text{ -- }0.90$ | Outdoor air damper jammed at fixed fraction of supply airflow. |
| **System** | `cooling_coil` | `clg_valve_stuck_open` | Discrete | $1.0$ | Chilled water valve stuck 100% open ($\text{SAT}_{\text{sp}} = T_{\text{mat}} - 30^\circ\text{C}$), causing subcooling & reheat fight. |
| **System** | `cooling_coil` | `clg_valve_stuck_closed` | Discrete | $1.0$ | Chilled water valve jammed shut ($\text{SAT}_{\text{sp}} = T_{\text{mat}} + 30^\circ\text{C}$), disabling mechanical cooling. |
| **System** | `heating_coil` | `htg_valve_stuck_open` | Discrete | $1.0$ | Central preheat valve stuck 100% open ($\text{SAT}_{\text{htg,sp}} = T_{\text{mat}} + 30^\circ\text{C}$). |
| **System** | `heating_coil` | `htg_valve_stuck_closed` | Discrete | $1.0$ | Central preheat valve jammed shut ($\text{SAT}_{\text{htg,sp}} = T_{\text{mat}} - 30^\circ\text{C}$). |
| **System** | `state_of_operation`| `no_eco_clg` | Discrete | $1.0$ | Economizer damper fails to open in Region 3 ($T_{\text{oat}} > \text{SAT}_{\text{sp}}$), forcing mechanical cooling. |
| **System** | `state_of_operation`| `high_htg_limit_tmp` | Continuous | $0.10\text{ -- }0.90$ | Low-temperature economizer lockout shifted upwards ($-25^\circ\text{C} \to +5^\circ\text{C}$). |
| **System** | `sat_reset` | `manual_sat_reset` | Discrete | $1.0$ | Disables dynamic T&R reset; enforces static seasonal SAT ($18^\circ\text{C}$ Oct–Apr, $12^\circ\text{C}$ May–Sep). |
| **System** | `sat_reset` | `fixed_sat` | Continuous | $0.10\text{ -- }0.90$ | Overrides T&R with constant SAT linearly interpolated between $15.0^\circ\text{C}$ ($0.0$) and $12.0^\circ\text{C}$ ($1.0$). |
| **System** | `mode_of_operation` | `always_on` | Discrete | $1.0$ | Supply fan override forcing continuous 24/7 ventilation (`ahu_sch = 1.0`). |
| **System** | `mode_of_operation` | `no_setup` | Discrete | $1.0$ | Disables unoccupied night setup cooling ($\text{unocc\_csp} \to 99.0^\circ\text{C}$). |
| **System** | `mode_of_operation` | `unocc_clg_sp_too_low` | Continuous | $0.10\text{ -- }0.90$ | Shifts unoccupied cooling setup threshold downwards ($27^\circ\text{C} \to 22^\circ\text{C}$). |
| **System** | `mode_of_operation` | `unocc_clg_sp_too_high`| Continuous | $0.10\text{ -- }0.90$ | Shifts unoccupied cooling setup threshold upwards ($27^\circ\text{C} \to 32^\circ\text{C}$). |
| **Zone** | `vav_damper` | `stuck_vav_damper` | Continuous | $0.10\text{ -- }0.95$ | Terminal VAV damper frozen at fixed stroke fraction between `min_flow` and `max_flow`. |
| **Zone** | `vav_damper` | `leaky_vav_damper` | Continuous | $0.10\text{ -- }0.60$ | Terminal VAV damper seal degradation elevating minimum stop floor. |
| **Zone** | `radiant_panel` | `stuck_closed_radiant` | Discrete | $1.0$ | Perimeter hydronic baseboard valve stuck closed (`heating_sch_<zone> = 0.0`). |
| **Zone** | `radiant_panel` | `stuck_open_radiant` | Continuous | $0.20\text{ -- }1.00$ | Baseboard valve stuck open; injects continuous sensible heat via `Radiant_Fault_Gain_<ZONE>`. |

### 2. Spatial Reduction (9 Zones $\to$ 4 Canonical Zones)
To prevent combinatorial explosion while capturing orientation-specific solar and conductive physics, the 9-zone floor plate is projected onto **4 Canonical Zones** (`CORE`, `SOUTH`, `NORTH`, `EAST`) and **3 Canonical Dual-Zone Pairings** (`CORE+SOUTH`, `SOUTH+NORTH`, `SOUTH+EAST`), yielding **16 canonical zone fault features** (`<fault_type>_<zone>`) and **30 total fault features**.

### 3. Production 6-Tier Decoupled Simulation Matrix ($N_{\text{total}} = 11,790\text{ Runs}$)
Implemented in `generate_12k_simulation_matrix()` ([src/simulation/generator_multi_archetype.py](file:///d:/Projects/FIA/src/simulation/generator_multi_archetype.py)) and verified in [tests/test_simulation_counts.py](file:///d:/Projects/FIA/tests/test_simulation_counts.py):

| Tier | Scenario Category | Total Unique Scenarios | Slicing Strategy | Runs per Archetype | Total Simulations ($30\text{ Archs}$) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Tier 0** | **Matched Baselines** | 1 | All 30 Archetypes | $1$ | **30** |
| **Tier 1** | **Single System Faults** | 50 (8 disc + 42 cont) | 2 Slices (Slice A: 25, Slice B: 25) | $25$ | **750** |
| **Tier 2** | **Single Zone Faults** | 30 (4 disc + 26 cont LHS) | 2 Slices (Slice A: 15, Slice B: 15) | $15$ | **450** |
| **Tier 3** | **Dual System Faults** | 216 (across 80 pairs) | 3 Slices (72 per slice) | $72$ | **2,160** |
| **Tier 4** | **Dual Zone Faults** | 120 (10 pairs $\times$ 3 zone pairs $\times$ 4 LHS) | 3 Slices (40 per slice) | $40$ | **1,200** |
| **Tier 5** | **System + Zone Interactions** | 720 (240 Airflow + 288 Thermal + 192 Sched) | 3 Slices (240 per slice) | $240$ | **7,200** |
| **TOTAL** | **Full Multi-Domain Matrix** | **1,137 Scenarios** | **Balanced Multi-Slice** | **393 Runs / Arch** | **11,790 Simulations** |

---

## 🧠 Stage 4: Surrogate Modeling & Inductive Conformal Prediction (ICP)

Implemented in [src/ml/surrogate_trainer_adaptive_conformal.py](file:///d:/Projects/FIA/src/ml/surrogate_trainer_adaptive_conformal.py), the surrogate pipeline predicts relative percentage changes against each building's matched baseline across 4 targets (`pct_delta_cooling`, `pct_delta_heating`, `pct_delta_fan`, and `pct_delta_unmet_hours` with baseline denominator clamped $\ge 10.0\,\text{h}$).

### 1. The Facility Manager Information Gap ($\mathbf{X} \in \mathbb{R}^{36}$ vs. Omitted $\mathbf{Z}$)
- **Transferable Input Vector $\mathbf{X}$ (36 Features)**:
  - *Climate Metrics (2)*: `hdd18`, `cdd10`
  - *Macro Geometry & Schedule (3)*: `aspect_ratio`, `wwr`, `occ_hours`
  - *Vintage Era Cohort (1)*: `vintage_tier` $\in \{1, 2, 3\}$
  - *Central System Faults (14)* & *Canonical Zone Faults (16)*: 30 continuous/binary fault severities.
- **Strictly Omitted Physical Envelope Features $\mathbf{Z}$**:
  - `r_val_wall`, `r_val_roof`, `u_val_win`, `shgc_win`, `floor_area_m2`, `aspect_ratio_h`, `aspect_ratio_v`.

### 2. Three-Way Stratified Data Partition & Locally Adaptive ICP
To prevent data leakage between point-model training and uncertainty calibration, the 11,790 runs are partitioned into three mutually exclusive folds stratified by `scenario_type`:
1. **Proper Training Set $\mathcal{D}_{\text{train}}$ (60% = 7,074 runs)**: Trains the primary deterministic `XGBRegressor` $\hat{f}(\mathbf{X})$ and the regularized auxiliary residual dispersion regressor $\hat{\sigma}(\mathbf{X})$ on $|\mathcal{D}_{\text{train}}\text{ residuals}|$.
2. **Calibration Set $\mathcal{D}_{\text{cal}}$ (20% = 2,358 runs)**: Computes nonconformity scores $s_i$ and extracts the finite-sample empirical quantile $\hat{q}_{1-\alpha}$ at rank $\lceil (N_{\text{cal}} + 1)(1 - \alpha) \rceil$:
   - *Magnitude-Proportional Adaptive ICP*: $s_i = \frac{|y_i - \hat{f}(\mathbf{x}_i)|}{|\hat{f}(\mathbf{x}_i)| + \epsilon}$
   - *Error-Dispersion Adaptive ICP*: $s_i = \frac{|y_i - \hat{f}(\mathbf{x}_i)|}{\max(\hat{\sigma}(\mathbf{x}_i), \epsilon)}$
3. **Holdout Test Set $\mathcal{D}_{\text{test}}$ (20% = 2,358 runs)**: Evaluates point accuracy ($R^2$, MAE, RMSE) and empirical interval coverage ($\text{PICP}$, $\text{MPIW}$):
   $$\mathcal{C}_{1-\alpha}(\mathbf{x}_{\text{test}}) = \left[ \hat{f}(\mathbf{x}_{\text{test}}) - \hat{q}_{1-\alpha} \cdot \hat{\sigma}(\mathbf{x}_{\text{test}}), \;\; \hat{f}(\mathbf{x}_{\text{test}}) + \hat{q}_{1-\alpha} \cdot \hat{\sigma}(\mathbf{x}_{\text{test}}) \right]$$

### 3. Production In-Domain Holdout Test Performance ($N_{\text{test}} = 2,358$, Nominal $90\%$ Confidence)
| Target Metric | Base Point $R^2$ | Base MAE [%] | Base RMSE [%] | Dispersion $\text{PICP}_{90}$ [%] | Coverage Deficit [%] | Mean Width ($\text{MPIW}_{90}$) [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pct_delta_cooling`** | **0.9902** | 6.75% | 23.49% | **90.20%** | +0.20% | 20.80% |
| **`pct_delta_heating`** | **0.9681** | 3.98% | 12.16% | **89.27%** | -0.73% | 11.68% |
| **`pct_delta_fan`** | **0.9759** | 2.09% | 3.92% | **89.91%** | -0.09% | 7.67% |
| **`pct_delta_unmet_hours`**| **0.9005** | 97.15% | 230.03% | **90.50%** | +0.50% | 321.51% |

---

## 💻 Execution Workflows & CLI Cheat Sheet

### Workflow 1: Single Simulation Execution (`src/simulation/runner_single.py`)
Run an isolated annual EnergyPlus simulation (baseline fault-free, central system fault, zone fault, or combined) with 15-minute diagnostic logging:

```powershell
# 1. Fault-Free G36 Baseline Run (Ottawa default or specify --epw / --idf)
.venv\Scripts\python.exe src/simulation/runner_single.py --epw CAN_ON_Toronto.716240_CWEC.epw -o output/single_baseline

# 2. Central System-Level Fault Run (e.g., Economizer Damper Stuck at 50%)
.venv\Scripts\python.exe src/simulation/runner_single.py --fault stuck_damper --severity 0.50 -o output/single_stuck_damper

# 3. Zone-Level Fault Run (e.g., VAV Damper Stuck at 20% in CORE Zone)
.venv\Scripts\python.exe src/simulation/runner_single.py --zone-fault stuck_vav_damper --faulty-zone CORE --severity 0.20 -o output/single_vav_core

# 4. Combined System + Zone Fault Run
.venv\Scripts\python.exe src/simulation/runner_single.py --fault clg_valve_stuck_open --severity 1.0 --zone-fault stuck_open_radiant --faulty-zone SOUTH --zone-severity 0.80 -o output/single_combined
```

### Workflow 2: Multi-Archetype Dataset Generation (`src/simulation/batch_runner_multi_archetype.py`)
```powershell
# Micro-batch verification test mode (2 archetypes, 40 curated system/zone/combined scenarios)
.venv\Scripts\python.exe src/simulation/batch_runner_multi_archetype.py --test-mode -o test_micro_batch_zone.csv

# Full 11,790-run decoupled production dataset generation (30 archetypes x 393 scenarios)
.venv\Scripts\python.exe src/simulation/batch_runner_multi_archetype.py -a 30 -w 12 -o multi_archetype_outputs_final.csv
```

### Workflow 3: Inductive Conformal Prediction (ICP) Surrogate Training (`src/ml/surrogate_trainer_adaptive_conformal.py`)
```powershell
# Train base XGBoost + Dispersion & Magnitude Adaptive ICP surrogates (80% and 90% confidence)
.venv\Scripts\python.exe src/ml/surrogate_trainer_adaptive_conformal.py --data-path data/multi_archetype_outputs_final.csv --confidence-level 0.90 --output-dir models/20261013_combined_srgts --plots-dir visualizations/20261013_combined_srgts
```

### Workflow 4: Out-of-Domain Transferability Generation & Evaluation (1,200 Runs)
```powershell
# 1. Generate and simulate 12 unseen archetypes across Montreal, Halifax, and Saskatoon (1,200 runs)
.venv\Scripts\python.exe src/simulation/batch_runner_combined_transferability.py -w 16

# 2. Evaluate trained 36-feature ICP models on out-of-domain dataset
.venv\Scripts\python.exe src/ml/evaluate_combined_transferability.py -d data/transferability_combined_test_outputs.csv -m models/20261013_combined_srgts -p visualizations/20261019_transferability
```

### Workflow 5: Sample Size Sensitivity & Learning Curve Analysis
```powershell
.venv\Scripts\python.exe src/ml/generate_sample_size_sensitivity.py
```

### Workflow 6: Zone-Level Physical Verification Suite
```powershell
.venv\Scripts\python.exe scripts/verify_zone_faults.py
.venv\Scripts\python.exe scripts/generate_zone_verification_plots.py
```

### Workflow 7: Automated Test Suite Execution
```powershell
.venv\Scripts\python.exe -m pytest tests/ -v
```

### Workflow 8: Post-Analysis & Publication Visualization Suite (`src/analysis/post_analysis.py`)
Generates publication-ready figures (`PNG`, `SVG`, `PDF` in `visualizations/paper_figures/`) organized into two groups:

1. **Single-Simulation Operational Visuals** (from `output/baseline_default/eplusout.csv` or `--run-baseline`):
   - **Fig 3 (`fig3`)**: 3-pane synchronized operational verification of ASHRAE Guideline 36 sequences — *(a)* system temperatures (`OAT`, `RAT`, `MAT`, `SAT`, `SAT SP` via Cooling Coil Setpoint) with unoccupied shading, *(b)* economizer outdoor/return/exhaust air flow fractions (`OAF`, `RAF`, `EAF`), and *(c)* critical (max) zone temperature vs. `27.0°C` Night Setup trigger / `24.0°C` release (plus `AHU Fan State` in weekly view; omitted in annual view for clarity). Generates both a selected weekly window (`--window`, default `05-31:06-07`) and an annual overview (`Fig3_G36_Operational_Verification_Annual`).
   - **Fig 3.5 (`fig3.5`)**: Annual 9-zone air temperatures vs. occupied/unoccupied heating and cooling setpoints (excluding the initial Jan 1 cold-start transient, with occupied hours in vivid solid colors and unoccupied hours in lighter pastel shades).
   - **Supplementary (`supp`)**: Single-fault vs. fault-free baseline timeseries comparison (`--supp-fault-csv` or `--run-supp-fault <fault> --supp-severity <val>`).

2. **Dataset & Surrogate Prediction Visuals** (from `data/multi_archetype_outputs_final.csv` and `models/20261013_combined_srgts/`):
   - **Fig 4 (`fig4`)**: Heatmap summary of single-fault impacts across all 4 target metrics (`--severity-filter high|all`).
   - **Fig 6 (`fig6`)**: 1:1 parity plots with calibrated 90% Error-Dispersion Adaptive ICP intervals (`--confidence 0.90`).
   - **Fig 7 (`fig7`) & Fig 7.5 (`fig7.5`)**: Empirical coverage (`PICP`) and interval sharpness (`MPIW`) across all 8 fault categories evaluated over all active holdout runs (`Single + Dual`; use `--fig7-single-only` for single-fault runs only). `Fig 7` compares the Proposed Surrogate (`Error-Dispersion Adaptive ICP`) against the Reference Method (`Magnitude-Proportional ICP`); `Fig 7.5` shows the Proposed Surrogate only.
   - **Fig 8 (`fig8`) & Fig 8.5 (`fig8.5`)**: Counterfactual Tier 3 (system–system) and Tier 5 (system–zone) interaction maps (full $14\times 14$ / $14\times 4$ matrix in `Fig 8`; simplified $6\times 6$ / $6\times 4$ category map in `Fig 8.5`).
   - **Fig 9 (`fig9`)**: Complete 18-fault SHAP beeswarm and global importance summary (`--shap-split-orientations` to expand canonical zone orientations).

```powershell
# Generate the full publication figure suite (journal mode: no suptitles)
.venv\Scripts\python.exe src/analysis/post_analysis.py

# Generate specific figures with custom windows or options
.venv\Scripts\python.exe src/analysis/post_analysis.py --figures fig3 fig3.5 --window 05-31:06-07
.venv\Scripts\python.exe src/analysis/post_analysis.py --figures fig7 fig7.5 --confidence 0.90
.venv\Scripts\python.exe src/analysis/post_analysis.py --figures fig4 --severity-filter all
.venv\Scripts\python.exe src/analysis/post_analysis.py --figures supp --run-supp-fault clg_valve_stuck_open --supp-severity 1.0
```
