# Simulation-Based Fault Impact Analysis (FIA) & Multi-Archetype Probabilistic Surrogate Framework

An end-to-end, automated building energy simulation, probabilistic surrogate modeling, and compounding fault analysis pipeline designed to model, quantify, and predict the energy use and thermal comfort impacts of physical HVAC faults and control sequence degradation across diverse building archetypes and climate zones.

This repository integrates the **EnergyPlus Python API** directly with high-performance **ASHRAE Guideline 36 (G36)** advanced supervisory control sequences. The framework generates large-scale parametric datasets across continuous building geometry, operational schedules, building vintage envelope cohorts, and single/dual fault sampling matrices. These datasets train calibrated **Quantile Gradient Boosted Trees (XGBoost)** that deliver 80% credibility intervals under the **Facility Manager Information Gap**, analyze **compounding dual-fault interactions**, and power an interactive **Streamlit decision-support dashboard**.

---

## 🏗️ Repository Architecture

```text
FIA_Workspace/
│
├── config/                                 # Fault definitions, schemas, and configurations
│   ├── fault_types.csv                     # Master definition of 14 fault types (properties & ranges)
│   ├── fault_manifest.csv                  # Standard fault manifest
│   └── fault_types_test.csv                # Testing subset manifest
│
├── data/                                   # Tabular simulation datasets & manifests
│   ├── baseline_archetypes_manifest.csv    # 30-archetype stratified parameters & weather assignments
│   ├── limited_batch_results.csv           # 60-run multi-climate verification dataset (4 cities x 15 scenarios)
│   ├── multi_archetype_outputs.csv         # Full multi-archetype simulation dataset (~7.1k runs)
│   ├── multi_architype_outputs_context_feat.csv # Historical context-expanded benchmark dataset
│   └── parallel_run_outputs.csv            # Parallel batch execution matrix
│
├── models/                                 # Building models, weather files, and trained surrogates
│   ├── building/                           # EnergyPlus IDF models and CWEC EPW weather files
│   │   ├── 9_zones_API_fixed_V26-1.idf     # Baseline 9-zone commercial office model (E+ v26.1)
│   │   ├── CAN_AB_Calgary.718770_CWEC.epw  # Calgary CWEC weather file (Heating-dominated, Zone 7)
│   │   ├── ON_OTTAWA-INTL-ONT_716280_19.epw# Ottawa CWEC weather file (Continental, Zone 6)
│   │   ├── CAN_ON_Toronto.716240_CWEC.epw  # Toronto CWEC weather file (Moderate continental, Zone 5)
│   │   ├── CAN_BC_Vancouver.718920_CWEC.epw# Vancouver CWEC weather file (Marine mild, Zone 4)
│   │   ├── archetypes/                     # Dynamically sized archetype IDFs (arch_01 to arch_30)
│   │   └── OtherModels/                    # Model variants & sizing backups
│   └── surrogate_probabilistic/            # Trained XGBoost quantile models & diagnostic summaries
│       ├── xgb_*_q10.json                  # 10th percentile quantile regressors (lower credibility bound)
│       ├── xgb_*_q50.json                  # 50th percentile quantile regressors (median point prediction)
│       ├── xgb_*_q90.json                  # 90th percentile quantile regressors (upper credibility bound)
│       ├── probabilistic_performance_summary.csv    # PICP, MPIW, RMPIW, NMPIW, R2, MAE summary
│       ├── interval_width_comparison_summary.csv     # 80% vs 90% interval sharpness comparison
│       ├── interval_envelope_sensitivity_summary.csv # Epistemic uncertainty Spearman correlations
│       └── fault_stratified_picp_report.csv          # Conditional PICP by fault category (72% floor)
│
├── visualizations/                         # High-resolution diagnostic plots & publication figures
│   ├── surrogate_probabilistic/            # 80% credibility calibration diagrams & epistemic sensitivity
│   │   ├── probabilistic_calibration_*.png # Reliability calibration plots (actual vs. [q10, q90])
│   │   ├── interval_width_vs_envelope_*.png# Interval width vs. omitted envelope scatter plots
│   │   └── probabilistic_dashboard_grid.png# 2x2 multi-target probabilistic dashboard
│   ├── multi_archetype/
│   │   ├── surrogate_diagnostics/          # Parity plots, SHAP beeswarms, and feature attribution
│   │   └── compounding_interactions/       # 14x14 dual-fault heatmaps (synergy/antagonism analysis)
│   ├── baseline_diagnostics/               # Multi-climate 15-min baseline energy and comfort profiles
│   └── single_archetype/                   # Single-building simulation impacts and interactive HTML
│
├── src/                                    # Modular Python package
│   ├── core/                               # EnergyPlus API & HVAC Controller Runtime
│   │   ├── hvac_controller.py              # Runtime state manager & API callback bridge
│   │   ├── fault_library.py                # Physical fault injection mechanisms (valves, dampers, bias)
│   │   ├── g36_sequences.py                # Baseline ASHRAE Guideline 36 control sequences
│   │   └── __init__.py
│   ├── simulation/                         # Simulation pipelines and parametric generators
│   │   ├── idf_modifier.py                 # Coordinate transform (AR), thermal properties, autosizing
│   │   ├── generator_multi_archetype.py    # Stratified multi-archetype generator & task distributor
│   │   ├── runner_limited_test.py          # 60-run multi-weather verification runner
│   │   ├── runner_single.py                # Single-run execution and diagnostic plotter
│   │   └── __init__.py
│   ├── ml/                                 # Surrogate training & uncertainty quantification
│   │   ├── surrogate_trainer_probabilistic.py # Quantile XGBoost trainer (80% credibility, RMPIW/NMPIW)
│   │   ├── surrogate_trainer_multi_archetype.py # Deterministic XGBoost trainer with SHAP explainability
│   │   └── __init__.py
│   └── analysis/                           # Metrics extraction, post-processing, and visualization
│       ├── post_analysis.py                # ASHRAE 90.1 unmet hours & yearly energy aggregator
│       ├── weather_utils.py                # EPW degree-day metrics calculation (HDD18, CDD10)
│       ├── surrogate_diagnostics.py        # Parity grids and publication SHAP beeswarms
│       ├── compounding_analysis.py         # 14x14 dual-fault interaction compounding heatmaps
│       └── __init__.py
│
├── tests/                                  # Comprehensive automated test suite
│   ├── test_surrogate_probabilistic.py     # Quantiles, RMPIW/NMPIW, stratified sampling, fault PICP
│   ├── test_aspect_ratio_geometry.py       # Aspect ratio transformation, partition pairing, WWR
│   └── test_envelope_modifier.py           # Envelope assembly R-values, SimpleGlazing, autosizing
├── notebooks/                              # Interactive Jupyter analysis notebooks
├── app.py                                  # Interactive Streamlit decision-support web application
├── requirements.txt                        # Python dependencies
├── VERIFICATION_METHODS_AND_LOGIC.md       # Multi-climate verification & diagnostic report
└── README.md                               # Repository documentation
```

---

## 🏛️ Baseline Archetype Sampling Architecture ($N=30$)

To establish robust building energy baselines that capture the architectural, technological, and climatic heterogeneity of the commercial building stock, the framework employs a multi-dimensional stratified sampling methodology across $N=30$ building archetypes.

```mermaid
flowchart TD
    A["Building Stock Stratification (N = 30)"] --> B["4 Canadian CWEC Climates<br/>Calgary, Ottawa, Toronto, Vancouver"]
    A --> C["3-Tier Vintage Stock<br/>Tier 1: Legacy<br/>Tier 2: Standard Code<br/>Tier 3: High Performance"]
    A --> D["7 Aspect Ratio Presets<br/>h + v = 30 m, P = 60 m"]
    
    B --> E["Balanced Allocation Matrix<br/>Zero Collinearity (rho = 0.00)<br/>>= 2 baselines/tier/climate"]
    C --> E
    D --> E
    
    E --> F["Continuous Sampling<br/>2D LHS: WWR in [0.20, 0.60], Occ_Hours in [8.0, 16.0] h<br/>4D LHS per Tier: R_wall, R_roof, U_win, SHGC_win"]
    F --> G["EnergyPlus Autosizing & Sizing Quantization<br/>ComponentSizes hardcoded into arch_XX.idf"]
```

### 1. Stratified Archetype Matrix Alignment
The framework programmatically balances arbitrary weather files ($K$) and baseline counts ($N$), completely decoupling climate files from vintage tiers. For the standardized $N=30$ baselines across $K=4$ Canadian CWEC locations, each climate region is guaranteed at least two Tier 1, two Tier 2, and two Tier 3 baselines:

| CWEC Weather Location | ASHRAE Climate Zone | $HDD_{18}$ | $CDD_{10}$ | Tier 1 (Legacy) | Tier 2 (Standard) | Tier 3 (High Perf.) | Total Baselines |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CAN_AB_Calgary.718770** | Zone 7 (Very Cold) | 5,110 | 820 | 3 | 3 | 2 | **8** |
| **ON_OTTAWA-INTL-ONT_716280** | Zone 6 (Cold) | 4,520 | 1,480 | 3 | 2 | 3 | **8** |
| **CAN_ON_Toronto.716240** | Zone 5 (Cool) | 3,890 | 1,510 | 2 | 3 | 2 | **7** |
| **CAN_BC_Vancouver.718920**| Zone 4 (Marine) | 2,820 | 1,040 | 2 | 2 | 3 | **7** |
| **Total Archetypes** | — | — | — | **10** | **10** | **10** | **30** |

*Spearman rank correlation between vintage tier and climate index is exactly $\rho = 0.000$ ($p = 1.000$), eliminating confounding during surrogate model training.*

### 2. 3-Tier Building Vintage Definitions
Continuous physical envelope assemblies are sampled using per-tier 4D Latin Hypercube Sampling (LHS) within strict code-coherent parameter groups, preventing physically impossible combinations (e.g., uninsulated masonry walls paired with triple-glazed Low-E windows):

| Vintage Cohort | Architectural Era & Reference Standard | $R_{\text{wall}}$ ($\text{m}^2\cdot\text{K/W}$) | $R_{\text{roof}}$ ($\text{m}^2\cdot\text{K/W}$) | $U_{\text{win}}$ ($\text{W/m}^2\cdot\text{K}$) | $\text{SHGC}_{\text{win}}$ (—) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Tier 1: Legacy** | Pre-1990 uninsulated/minimally insulated masonry, early double/single glazing | $1.50\text{ -- }2.20$ | $2.50\text{ -- }3.50$ | $2.80\text{ -- }3.60$ | $0.50\text{ -- }0.65$ |
| **Tier 2: Standard Code** | 1990–2015 ASHRAE 90.1 / NECB baseline commercial stock with cavity insulation | $2.80\text{ -- }4.00$ | $4.00\text{ -- }5.50$ | $1.70\text{ -- }2.20$ | $0.35\text{ -- }0.45$ |
| **Tier 3: High Performance** | Post-2015 low-carbon continuous exterior insulation, triple-pane Low-E glazing | $4.50\text{ -- }6.00$ | $5.80\text{ -- }7.00$ | $0.90\text{ -- }1.30$ | $0.22\text{ -- }0.30$ |

- **Analytical Substrate Resistance Calibration**: Non-insulation substrate resistances ($R_{\text{sub, wall}} = 0.4871\,\text{m}^2\cdot\text{K/W}$, $R_{\text{sub, roof}} = 0.6900\,\text{m}^2\cdot\text{K/W}$) are analytically subtracted so the target parameter precisely governs the effective assembly R-value.
- **Top-Floor Roof Conversion**: All 9 roof surfaces are converted to outdoors-exposed, sun/wind-exposed roofs (`is_top_floor=True`), ensuring roof thermal resistance directly influences yearly space-conditioning loads.

### 3. Parametric Aspect Ratio Geometry Presets ($h+v=30\,\text{m}$)
Building envelope footprint is varied across 7 aspect ratio presets while holding gross envelope perimeter invariant ($P = 2(h + v) = 60.0\,\text{m}$):

| Preset Key | North/South ($h$) | West/East ($v$) | Aspect Ratio ($h/v$) | Floor Area | X Zoning (West + Core + East) | Y Zoning (South + Core + North) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `base_15x15` | $15.0\,\text{m}$ | $15.0\,\text{m}$ | $1.000$ | $225\,\text{m}^2$ | $4\text{m} + 7\text{m} + 4\text{m}$ | $4\text{m} + 7\text{m} + 4\text{m}$ |
| `v14_h16` | $16.0\,\text{m}$ | $14.0\,\text{m}$ | $1.143$ | $224\,\text{m}^2$ | $4\text{m} + 8\text{m} + 4\text{m}$ | $4\text{m} + 6\text{m} + 4\text{m}$ |
| `v16_h14` | $14.0\,\text{m}$ | $16.0\,\text{m}$ | $0.875$ | $224\,\text{m}^2$ | $4\text{m} + 6\text{m} + 4\text{m}$ | $4\text{m} + 8\text{m} + 4\text{m}$ |
| `v13_h17` | $17.0\,\text{m}$ | $13.0\,\text{m}$ | $1.308$ | $221\,\text{m}^2$ | $4\text{m} + 9\text{m} + 4\text{m}$ | $4\text{m} + 5\text{m} + 4\text{m}$ |
| `v17_h13` | $13.0\,\text{m}$ | $17.0\,\text{m}$ | $0.765$ | $221\,\text{m}^2$ | $4\text{m} + 5\text{m} + 4\text{m}$ | $4\text{m} + 9\text{m} + 4\text{m}$ |
| `v12_h18` | $18.0\,\text{m}$ | $12.0\,\text{m}$ | $1.500$ | $216\,\text{m}^2$ | $4\text{m} + 10\text{m} + 4\text{m}$ | $4\text{m} + 4\text{m} + 4\text{m}$ |
| `v18_h12` | $12.0\,\text{m}$ | $18.0\,\text{m}$ | $0.667$ | $216\,\text{m}^2$ | $4\text{m} + 4\text{m} + 4\text{m}$ | $4\text{m} + 10\text{m} + 4\text{m}$ |

- **Piecewise Linear Mapping**: A 1D coordinate transformation maps all 54 surfaces and 12 windows, guaranteeing millimeter coincidence across all 24 paired interzone partition walls with zero boundary warnings.
- **Window Centering & Sizing**: Window scaling executes prior to Window-to-Wall Ratio adjustment (`modify_wwr`), maintaining target continuous WWR ($0.20 \le \text{WWR} \le 0.60$) on every facade.

---

## 🛠️ Fault Library & Combinatorial Sampling Matrix

The framework models **14 physical component and control faults** across **6 operational categories**:

| Category | Fault Name | Property | Intensity Range | Physical / Control Degradation Mechanism |
| :--- | :--- | :---: | :---: | :--- |
| **mixing_box** | `leaky_damper` | Continuous | 0.01 – 1.00 | Minimum outdoor air damper leakage floor offset during closed/minimum operation. |
| **mixing_box** | `stuck_damper` | Continuous | 0.01 – 1.00 | Outdoor air damper jammed at a fixed position relative to total supply airflow volume. |
| **cooling_coil** | `clg_valve_stuck_open` | Discrete | 0.0 / 1.0 | Hydronic cooling coil valve stuck 100% open, driving subcooling and reheat penalty. |
| **cooling_coil** | `clg_valve_stuck_closed` | Discrete | 0.0 / 1.0 | Hydronic cooling coil valve jammed shut, disabling mechanical chilled water cooling. |
| **heating_coil** | `htg_valve_stuck_open` | Discrete | 0.0 / 1.0 | Hydronic preheat coil valve stuck 100% open, overheating mixed air and inflating cooling load. |
| **heating_coil** | `htg_valve_stuck_closed` | Discrete | 0.0 / 1.0 | Hydronic preheat coil valve jammed shut, disabling central AHU heating. |
| **state_of_operation** | `no_eco_clg` | Discrete | 0.0 / 1.0 | Outdoor damper fails to open during free cooling ($T_{\text{oat}} > \text{SAT}_{\text{sp}}$), forcing mechanical cooling. |
| **state_of_operation** | `high_htg_limit_tmp` | Continuous | 0.01 – 1.00 | Erroneous low-temperature economizer lockout threshold shifted up ($-25^\circ\text{C} \rightarrow +5^\circ\text{C}$). |
| **sat_reset** | `manual_sat_reset` | Discrete | 0.0 / 1.0 | Disables dynamic Trim-and-Respond SAT reset; enforces static seasonal setpoint. |
| **sat_reset** | `fixed_sat` | Continuous | 0.01 – 1.00 | Enforces static SAT setpoint ($15^\circ\text{C}$ for $\le 0.50$, $12^\circ\text{C}$ for $> 0.50$), synchronized with lockouts. |
| **mode_of_operation** | `always_on` | Discrete | 0.0 / 1.0 | AHU supply fan override forcing continuous 24/7 ventilation with lockout-aware schedules. |
| **mode_of_operation** | `no_setup` | Discrete | 0.0 / 1.0 | Disables unoccupied night setup cooling, allowing unconstrained night heat accumulation. |
| **mode_of_operation** | `unocc_clg_sp_too_low` | Continuous | 0.01 – 1.00 | Shifts unoccupied cooling setup threshold downwards ($27^\circ\text{C} \rightarrow 22^\circ\text{C}$). |
| **mode_of_operation** | `unocc_clg_sp_too_high`| Continuous | 0.01 – 1.00 | Shifts unoccupied cooling setup threshold upwards ($27^\circ\text{C} \rightarrow 32^\circ\text{C}$). |

### 1. Single Fault Scenarios ($n=38$)
Single fault scenarios are simulated across **all 30 baseline archetypes**:
- **8 Discrete Faults**: Evaluated at binary full activation ($1.0$).
- **6 Continuous Faults**: Evaluated at 5 Latin Hypercube intensity levels $\in [0.01, 1.00]$ ($6 \times 5 = 30$ scenarios).
- Total Single Scenarios: $8 + 30 = \mathbf{38\text{ scenarios per archetype}}$.

### 2. Pair-Level Stratified Dual-Fault Slicing ($N_{\text{dual}}=598$)
To prevent category-level clustering while providing dense response surfaces for surrogate models, dual-fault scenarios are generated across **80 unique category-safe pairs** and partitioned using **pair-level stratified slicing**:

```mermaid
flowchart LR
    A["80 Unique Dual Pairs"] --> B["13 Cont-Cont Pairs<br/>15 2D-LHS samples each<br/>(195 scenarios)"]
    A --> C["42 Disc-Cont Pairs<br/>9 1D-LHS samples each<br/>(378 scenarios)"]
    A --> D["25 Disc-Disc Pairs<br/>1 sample each<br/>(25 scenarios)"]
    
    B --> E["Slice A: 5 samples<br/>Slice B: 5 samples<br/>Slice C: 5 samples"]
    C --> F["Slice A: 3 samples<br/>Slice B: 3 samples<br/>Slice C: 3 samples"]
    D --> G["Round-Robin<br/>Slice A: 9 pairs<br/>Slice B: 8 pairs<br/>Slice C: 8 pairs"]
    
    E --> H["Slice A Total: 200 duals"]
    F --> H
    G --> H
    
    E --> I["Slice B Total: 199 duals"]
    F --> I
    G --> I
    
    E --> J["Slice C Total: 199 duals"]
    F --> J
    G --> J
```

- **Every single dual-fault pair is observed across all 3 slices and all 30 building archetypes**, guaranteeing that no fault combination is omitted in any climate or vintage cohort.
- **Slice Totals**:
  - **Slice A**: $65\text{ (cont-cont)} + 126\text{ (disc-cont)} + 9\text{ (disc-disc)} = \mathbf{200\text{ scenarios}}$
  - **Slice B**: $65\text{ (cont-cont)} + 126\text{ (disc-cont)} + 8\text{ (disc-disc)} = \mathbf{199\text{ scenarios}}$
  - **Slice C**: $65\text{ (cont-cont)} + 126\text{ (disc-cont)} + 8\text{ (disc-disc)} = \mathbf{199\text{ scenarios}}$
  - Total Dual Scenarios: $200 + 199 + 199 = \mathbf{598\text{ scenarios}}$.

### 3. Total Simulation Budget Derivation
Each archetype executes its baseline, the 38 single faults, and its assigned dual slice (assigned round-robin: 10 archetypes run Slice A, 10 run Slice B, 10 run Slice C):

$$\begin{aligned}
\text{Archetypes 1–10 (Slice A)}: &\quad 10 \times (1\text{ Base} + 38\text{ Single} + 200\text{ Dual}) = 10 \times 239 = 2,390\text{ runs} \\
\text{Archetypes 11–20 (Slice B)}: &\quad 10 \times (1\text{ Base} + 38\text{ Single} + 199\text{ Dual}) = 10 \times 238 = 2,380\text{ runs} \\
\text{Archetypes 21–30 (Slice C)}: &\quad 10 \times (1\text{ Base} + 38\text{ Single} + 199\text{ Dual}) = 10 \times 238 = 2,380\text{ runs} \\
\mathbf{Total\ Simulation\ Matrix}: &\quad 2,390 + 2,380 + 2,380 = \mathbf{7,150\text{ simulations}}
\end{aligned}$$

$$\text{Or Equivalently: } 30\text{ Baselines} + (30 \times 38\text{ Single}) + (10 \times 598\text{ Dual}) = 30 + 1,140 + 5,980 = \mathbf{7,150\text{ simulations}}$$

---

## ⚡ ASHRAE Guideline 36 Supervisory Sequences

The baseline AHU controller strictly implements high-performance G36 advanced control sequences:

1. **Trim-and-Respond (T&R) Supply Air Temperature Reset ([src/core/g36_sequences.py](file:///d:/Projects/FIA/src/core/g36_sequences.py))**:
   - Monitored zone cooling requests dynamically trim SAT setpoint downwards by $0.15^\circ\text{C}$ per request up to a max step of $-0.2^\circ\text{C}$.
   - When no cooling requests exist, SAT responds upwards by $+0.05^\circ\text{C}$ towards $18.0^\circ\text{C}$.
   - Setpoint bounded within hardware constraints: $12.0^\circ\text{C} \le \text{SAT}_{\text{sp}} \le 18.0^\circ\text{C}$.

2. **Advanced 4-Region Outdoor Air Economizer**:
   - **Region 1 ($T_{\text{oat}} < -25.0^\circ\text{C}$)**: Heating lockout & minimum ventilation mode; outdoor damper locked to `min_oa`.
   - **Region 2 ($-25.0^\circ\text{C} \le T_{\text{oat}} < \text{SAT}_{\text{sp}}$)**: Modulating economizer mode; damper modulates with $0.1^\circ\text{C}$ deadband to satisfy SAT without mechanical cooling.
   - **Region 3 ($\text{SAT}_{\text{sp}} \le T_{\text{oat}} \le T_{\text{rat}}$)**: Free cooling / integrated economizer mode; damper driven 100% open to supply airflow.
   - **Region 4 ($T_{\text{oat}} > T_{\text{rat}}$)**: High-limit shutoff mode; outdoor damper returned to minimum position when outdoor air exceeds return air.

3. **State Machine & Environmental Lockouts (ASHRAE Guideline 36 Section 5.1)**:
   - **Operational Mode Definitions**:
     - **Mode 0: Unoccupied**: AHU supply fan is locked OFF (`ahu_sch = 0.0`), outdoor air damper is fully closed, and perimeter hydronic baseboards remain on standby for freeze protection.
     - **Mode 1: Occupied**: AHU supply fan is ON (`ahu_sch = 1.0`), outdoor air economizer and minimum ventilation active, target zone setpoints: $T_{\text{occ,hsp}} = 21.0^\circ\text{C}$, $T_{\text{occ,csp}} = 24.0^\circ\text{C}$.
     - **Mode 2: Warm-up (Pre-occupancy Heating)**: Initiated during the 2-hour pre-occupancy window when zones require morning heating. AHU fan is ON, outdoor air damper closed to conserve heat, mechanical cooling locked OFF (`clg_sch = 0.0`), central heating coil setpoint raised to $21.0^\circ\text{C}$.
     - **Mode 3: Cool-down (Pre-occupancy Cooling)**: Initiated during the 2-hour pre-occupancy window when zones require morning cooling. AHU fan is ON, outdoor air damper closed, central heating locked OFF (`htg_sch = 0.0`), mechanical cooling coil enabled with economizer free cooling.
     - **Mode 4: Night Setback Heating Override**: Unoccupied heating recovery mode. AHU fan remains OFF while perimeter hydronic radiant baseboards fire to restore zone temperatures.
     - **Mode 5: Night Setup Cooling Override**: Unoccupied cooling recovery mode. AHU supply fan is energized (`ahu_sch = 1.0`), outdoor air closed, and mechanical cooling active to protect interior equipment from severe thermal buildup.
   - **Deadband Hysteresis & State Latching (Anti-Flutter Protection)**:
     - *Physical Problem*: Instantaneous static threshold evaluation without memory creates rapid bang-bang chatter across adjacent timesteps (e.g., if a zone reaches $27.01^\circ\text{C}$, cooling turns on, the zone cools by a fraction of a degree to $26.99^\circ\text{C}$, turning the AHU off immediately, only to heat back up in the next timestep).
     - *G36 Latching Implementation*: Memory-backed state latching with $2.0^\circ\text{C}$ hysteresis deadbands is enforced in `mode_of_operation()`:
       - **Mode 5 (Night Setup)**: Triggered when $\max(T_{\text{zone}}) > T_{\text{unocc,csp}}$ ($27.0^\circ\text{C}$). Once entered, Mode 5 remains **latched active** until all zones cool down below $T_{\text{unocc,csp}} - 2.0^\circ\text{C} = 25.0^\circ\text{C}$, at which point the system cleanly transitions back to coasting in Mode 0.
       - **Mode 4 (Night Setback)**: Triggered when $\min(T_{\text{zone}}) < T_{\text{unocc,hsp}}      - **Mechanical Cooling Lockout ($0.5^\circ\text{C}$ Hysteresis Deadband)**: When $T_{\text{oat}} \le \text{SAT}_{\text{sp}} - 0.5^\circ\text{C}$, mechanical DX/chilled water cooling is locked out (`clg_sch = 0.0`), forcing 100% free outdoor air economizing and eliminating simultaneous cooling coil and economizer waste. Mechanical cooling is re-enabled only after ambient air warms above $T_{\text{oat}} > \text{SAT}_{\text{sp}} + 0.5^\circ\text{C}$. This hysteresis deadband suppresses rapid coil toggling and compressor/valve hunting when outdoor air temperature fluctuates near the supply air setpoint during shoulder seasons.
      - **Seasonal Heating Lockout**: When $T_{\text{oat}} > 15.0^\circ\text{C}$, central heating and zone baseboards are disabled (`htg_sch = 0.0`).

---

## 🌐 Decoupled Zone-Fault Sampling & Spatial Reduction Framework

To comprehensively model localized terminal HVAC degradation while avoiding combinatorial explosion across multi-zone floor plates, the framework decouples central system-level supervisory faults from distributed zone-level terminal faults.

```mermaid
flowchart TD
    subgraph S["Central System Domain (14 Faults)"]
        S1["Mixing Box (Leaky / Stuck Damper)"]
        S2["Coil Valves (Stuck Open / Closed)"]
        S3["Economizer & Lockouts"]
        S4["SAT Reset & Operating Modes"]
    end

    subgraph Z["Localized Zone Domain (4 Fault Types)"]
        Z1["VAV Terminal Damper (Stuck)"]
        Z2["VAV Terminal Damper (Leaky)"]
        Z3["Perimeter Radiant Panel (Stuck Closed)"]
        Z4["Perimeter Radiant Panel (Stuck Open)"]
    end

    subgraph R["Spatial Reduction (9 Zones → 4 Canonical Zones)"]
        C1["CORE: High internal loads, zero solar"]
        C2["SOUTH: Peak solar envelope transmission"]
        C3["NORTH: Cold transmission, solar-deprived"]
        C4["EAST: Morning preheating solar exposure"]
    end

    S --> M["Multi-Domain Combinatorial Sampling"]
    Z --> R
    R --> M
    M --> Out1["Type A: System-Only Scenarios"]
    M --> Out2["Type B: Zone-Only Scenarios"]
    M --> Out3["Type C: Cross-Domain Combined Scenarios"]
```

### 1. Spatial Reduction Principle (9 Zones $\to$ 4 Canonical Zones)
A full 9-zone floor plate introduces severe permutation redundancy due to geometric symmetry. The framework projects the 9-zone layout onto **4 Canonical Cardinal Zones**:
1. **`CORE`**: Internal heat-gain dominated zone with constant plug and occupant loads, zero direct envelope transmission, and perpetual cooling demand.
2. **`SOUTH` (`Perim_South`)**: Peak solar transmission facade exhibiting high diurnal thermal swings and intense cooling demand during midday.
3. **`NORTH` (`Perim_North`)**: Solar-deprived envelope transmission facade characterized by high conductive heat losses and persistent heating demands throughout winter.
4. **`EAST` (`Perim_East`)**: Morning solar preheating facade capturing asymmetric solar spikes prior to whole-building thermal peak.

**Dimensionality Benefit**:
- Reduces single-zone fault variations from $4 \times 9 = 36$ to $4 \times 4 = 16$ ($>55\%$ reduction).
- Restricts dual-zone scenarios to maximum **2 faulty zones per scenario**, confined strictly to **3 canonical pairings** based on building thermodynamics:
  - $\mathbf{\text{CORE} + \text{SOUTH}}$: Core internal load buildup + South peak solar irradiation.
  - $\mathbf{\text{SOUTH} + \text{NORTH}}$: Maximum envelope thermal gradient (solar-peak facade vs. cold-transmission facade).
  - $\mathbf{\text{SOUTH} + \text{EAST}}$: Diurnal solar progression (morning preheating vs. midday peak solar).
- Trims dual-zone permutations from $\binom{9}{2} = 36$ down to strictly 3 pairs ($>91\%$ dimensional compression).

### 2. Unified 30-Fault Master Feature Representation
The master simulation dataset spans 30 fault columns (14 system-level and 16 canonical zone-level features), preserving backwards compatibility while enabling fine-grained localized fault diagnosis:
- **14 System-Level Features**: `leaky_damper`, `stuck_damper`, `clg_valve_stuck_open`, `clg_valve_stuck_closed`, `htg_valve_stuck_open`, `htg_valve_stuck_closed`, `no_eco_clg`, `high_htg_limit_tmp`, `manual_sat_reset`, `fixed_sat`, `always_on`, `no_setup`, `unocc_clg_sp_too_low`, `unocc_clg_sp_too_high`.
- **16 Canonical Zone-Level Features** (`<fault_name>_<zone_lower>`):
  - *Core Zone (Interior)*: `stuck_vav_damper_core`, `leaky_vav_damper_core`, `stuck_closed_radiant_core`, `stuck_open_radiant_core`.
  - *South Perimeter Zone*: `stuck_vav_damper_south`, `leaky_vav_damper_south`, `stuck_closed_radiant_south`, `stuck_open_radiant_south`.
  - *North Perimeter Zone*: `stuck_vav_damper_north`, `leaky_vav_damper_north`, `stuck_closed_radiant_north`, `stuck_open_radiant_north`.
  - *East Perimeter Zone*: `stuck_vav_damper_east`, `leaky_vav_damper_east`, `stuck_closed_radiant_east`, `stuck_open_radiant_east`.

### 3. Final Scale-Up Simulation Counts & 3-Slice Interleaved Partitioning ($< 10,000$ Budget)
To preserve the rigorous 3-slice interleaved partitioning of dual-fault interactions while evaluating comprehensive localized terminal degradation across all 30 building archetypes, the final scale-up matrix is strictly bounded to **9,700 total simulations** (well under the 10,000 ceiling):

| Scenario Category | Variations / Scope | Runs per Archetype | Evaluated Archetypes | Total Simulations |
| :--- | :--- | :--- | :--- | :--- |
| **Matched Baselines** | Zero-fault uncorrupted control reference | 1 | All 30 Archetypes | **30** |
| **System Singles** | 6 continuous (5 LHS) + 8 discrete | 38 | All 30 Archetypes | **1,140** |
| **System Dual Slices** | 598 pair-level dual faults split across 3 slices: Slice A (200), Slice B (199), Slice C (199) | 200 (Slice A)<br>199 (Slice B, C) | Sliced round-robin:<br>10 archs / slice | **5,980** |
| **Canonical Zone Singles** | 4 canonical zones $\times$ 10 severity variations (VAV damper stuck/leaky, Radiant stuck open/closed) | 40 | All 30 Archetypes | **1,200** |
| **Canonical Zone Pairings** | 3 canonical pairings (`CORE+SOUTH`, `SOUTH+NORTH`, `SOUTH+EAST`) $\times$ 5 cross-terminal combinations | 15 | All 30 Archetypes | **450** |
| **Combined System + Zone** | Interleaved interactions between central supervisory faults (dampers, valves, resets) and terminal zone faults | 30 | All 30 Archetypes | **900** |
| **TOTALS** | **Comprehensive Multi-Domain Matrix** | **324** (Slice A)<br>**323** (Slice B, C) | **30 Archetypes** | **9,700 Runs** |

$$\text{Total Matrix} = (10 \times 324) + (10 \times 323) + (10 \times 323) = 3,240 + 3,230 + 3,230 = \mathbf{9,700 \text{ simulations}} < 10,000$$

### 4. Surrogate Feature Space & Zone-Type Encoding
Both the Inductive Conformal Prediction surrogate (`surrogate_trainer_adaptive_conformal.py`) and Probabilistic XGBoost surrogate (`surrogate_trainer_probabilistic.py`) accept a transferable input vector $\mathbf{X} \in \mathbb{R}^{36}$:
- **6 Dimensionless Context Features**: `hdd18`, `cdd10`, `aspect_ratio`, `wwr`, `occ_hours`, `vintage_tier`.
- **14 Central HVAC System Faults**: Continuous $[0.01, 1.00]$ intensities or discrete $\{0.0, 1.0\}$.
- **16 Canonical Zone-Level Faults**: Explicitly encodes zone-type and orientation directly into the feature space (`core`, `south`, `north`, `east`), allowing tree split nodes to learn differential thermal sensitivities across internal core vs. perimeter orientations.
- *Backward Compatibility*: Feature loaders dynamically filter `TRANSFERABLE_FEATURE_COLS` against dataset columns (`[f for f in TRANSFERABLE_FEATURE_COLS if f in df.columns]`), guaranteeing zero breakages when training on legacy 20-feature datasets or full 36-feature zone datasets.

---

## 🧠 Probabilistic Surrogate Modeling Methodology

The probabilistic surrogate framework predicts the **Fault Impact Ratio (FIR)**—the percentage delta in annual energy and occupied thermal comfort deviation relative to each building's baseline—under the **Facility Manager Information Gap**.

### 1. The Facility Manager Information Gap ($X$ vs. $Z$)
In real-world commercial portfolios, facility managers know macro-scale geometry, operating hours, climate location, and general construction vintage era, but **lack destructive continuous measurements of internal envelope layer thermal resistances**:

$$\mathbf{X} \in \mathbb{R}^{20} \quad \text{(Transferable Input Features)}, \qquad \mathbf{Z} \quad \text{(Epistemic Background Variance)}$$

- **Transferable Feature Matrix $\mathbf{X}$ (20 Features)**:
  1. *Climate Metrics* (2): Heating Degree Days (`hdd18`), Cooling Degree Days (`cdd10`).
  2. *Macro Geometry & Schedule* (3): Window-to-Wall Ratio (`wwr`), Aspect Ratio (`aspect_ratio`), Operating Hours (`occ_hours`).
  3. *Vintage Archetype Cohort* (1): `vintage_tier` ($1 = \text{Legacy}, 2 = \text{Standard Code}, 3 = \text{High Performance}$).
  4. *14 HVAC Fault Intensities* (14): Binary $\{0, 1\}$ or continuous scalars $\in [0.01, 1.00]$.
- **Omitted Features $\mathbf{Z}$ (Strictly Withheld from Model Inputs)**:
  - Assembly thermal resistances: `r_val_wall`, `r_val_roof`, `u_val_win`, `shgc_win`.
  - Absolute dimensions: `floor_area_m2`, `aspect_ratio_h`, `aspect_ratio_v`.

### 2. Quantile Gradient Boosted Trees & 80% Credibility Interval
The model minimizes the pinball loss (quantile regression) across three quantiles: $\alpha \in \{0.10, 0.50, 0.90\}$:

$$\mathcal{L}_{\alpha}(y, \hat{y}) = \max\Big(\alpha(y - \hat{y}), (\alpha - 1)(y - \hat{y})\Big)$$

- $\hat{y}_{10} = \text{Quantile}(0.10)$: Lower bound of 80% credibility interval.
- $\hat{y}_{50} = \text{Quantile}(0.50)$: Median point prediction.
- $\hat{y}_{90} = \text{Quantile}(0.90)$: Upper bound of 80% credibility interval.

### 3. Monotonic Quantile Crossing Safeguards
To eliminate unphysical quantile crossings caused by independent tree ensemble optimization, predictions undergo monotonic enforcement:

$$y_{\text{lower}} = \min(\hat{y}_{10}, \hat{y}_{50}), \quad y_{\text{median}} = \hat{y}_{50}, \quad y_{\text{upper}} = \max(\hat{y}_{90}, \hat{y}_{50})$$

Guarantees $y_{\text{lower}} \le y_{\text{median}} \le y_{\text{upper}}$ for all test instances.

### 4. Target Formulation & Denominator Clamping
All energy targets represent percentage deltas relative to each building's own baseline:

$$\text{pct\_delta\_cooling} = \frac{E_{\text{clg, fault}} - E_{\text{clg, base}}}{E_{\text{clg, base}}} \times 100\%$$

For thermal comfort unmet hours, to eliminate division-by-zero explosions on high-performance buildings with near-zero baseline unmet hours, the baseline denominator is clamped:

$$\text{pct\_delta\_unmet\_hours} = \frac{\text{Unmet}_{\text{fault}} - \text{Unmet}_{\text{base}}}{\max(\text{Unmet}_{\text{base}}, 10.0\,\text{h})} \times 100\%$$

### 5. Evaluation & Diagnostic Metric Formulations
- **Prediction Interval Coverage Probability ($\text{PICP}$)** (Target: $\ge 80.0\%$):
  $$\text{PICP} = \frac{1}{N} \sum_{i=1}^N \mathbb{I}\Big(y_{\text{lower}, i} \le y_{\text{sim}, i} \le y_{\text{upper}, i}\Big) \times 100\%$$
- **Mean Prediction Interval Width ($\text{MPIW}$)**:
  $$\text{MPIW} = \frac{1}{N} \sum_{i=1}^N (y_{\text{upper}, i} - y_{\text{lower}, i})$$
- **Relative Mean Prediction Interval Width ($\text{RMPIW}$)**:
  $$\text{RMPIW}_i = \frac{y_{\text{upper}, i} - y_{\text{lower}, i}}{|y_{\text{sim}, i}| + \epsilon}, \quad \text{RMPIW} = \frac{1}{N} \sum_{i=1}^N \text{RMPIW}_i \times 100\% \quad (\epsilon = 1.0\%)$$
- **Normalized Mean Prediction Interval Width ($\text{NMPIW}$)**:
  $$\text{NMPIW} = \frac{\text{MPIW}}{\max(y_{\text{sim}}) - \min(y_{\text{sim}})} \times 100\%$$
- **Fault-Stratified PICP Diagnostic Report**: Computes conditional $\text{PICP}_{\text{cat}}$ across *Damper Faults*, *Valve Faults*, *Sensor Biases*, *Schedule Overrides*, and *Dual Interacting Faults*, enforcing a **$72.0\%$ minimum coverage floor** across all individual fault categories.

---

## 💻 Execution Workflows & CLI Commands (Cheat Sheet)

### Workflow 1: Single Simulation Execution (`runner_single.py`)
Run an isolated annual simulation with full 15-minute diagnostic logging, zone temperature profiles, and energy breakdown:

#### 1. Baseline Run (Fault-Free)
```powershell
.venv\Scripts\python.exe src/simulation/runner_single.py --epw CAN_ON_Toronto.716240_CWEC.epw
```

#### 2. System-Level Fault Run
```powershell
# Economizer Damper Stuck Open at 50%
.venv\Scripts\python.exe src/simulation/runner_single.py --fault stuck_damper --severity 0.50

# Cooling Coil Valve Stuck Open
.venv\Scripts\python.exe src/simulation/runner_single.py --fault clg_valve_stuck_open --severity 1.0
```

#### 3. Single Zone-Level Fault Run
```powershell
# VAV Damper Stuck at 50% in Core Zone
.venv\Scripts\python.exe src/simulation/runner_single.py --zone-fault stuck_vav_damper --faulty-zone CORE --severity 0.50

# Perimeter Radiant Panel Stuck Open at 80% in South Zone
.venv\Scripts\python.exe src/simulation/runner_single.py --zone-fault stuck_open_radiant --faulty-zone SOUTH --severity 0.80

# Perimeter Radiant Panel Stuck Closed in North Zone
.venv\Scripts\python.exe src/simulation/runner_single.py --zone-fault stuck_closed_radiant --faulty-zone NORTH --severity 1.0
```

#### 4. Programmatic Invocations in Python
```python
from src.core.hvac_controller import HVACController

# A. Baseline Configuration
baseline_cfg = {'sat_reset': True, 'economizer': True, 'fan_flow_reset': True, 'occ_hours': 12.0}

# B. Central System-Level Fault
system_fault_cfg = {'stuck_damper': 0.50}

# C. Multi-Zone Terminal Faults (List of Canonical Zone Dicts)
zone_fault_cfg = [
    {'fault_type': 'stuck_vav_damper', 'faulty_zone': 'CORE', 'severity': 0.60},
    {'fault_type': 'stuck_open_radiant', 'faulty_zone': 'SOUTH', 'severity': 0.80}
]

# Instantiate Controller with decoupled configurations
controller = HVACController(
    baseline_config=baseline_cfg,
    fault_config=system_fault_cfg,
    zone_fault_config=zone_fault_cfg
)
```

---

### Workflow 2: Verification Matrix Execution (`scripts/verify_zone_faults.py`)
Executes the standardized 10-case isolated zone-level verification suite comparing baselines against VAV damper faults and radiant panel faults across multiple severities:
```powershell
.venv\Scripts\python.exe scripts/verify_zone_faults.py
```
*Outputs are saved to `Documentation/zone_level_fault_verification.md` with accompanying timeseries plots in `visualizations/`.*

---

### Workflow 3: Micro-Batch Verification Testing (`--test-mode`)
Executes a rapid, lightweight verification batch across **exactly 2 archetypes** and **40 curated fault scenarios** (mixing baseline, system-only, zone-only, and combined system+zone faults) using the unified batch runner:
```powershell
.venv\Scripts\python.exe src/simulation/batch_runner_multi_archetype.py --test-mode -o test_micro_batch_zone.csv
```
*Outputs are saved to `data/test_micro_batch_zone.csv`.*

---

### Workflow 4: Full Multi-Archetype Batch Simulation

#### Sub-Heading A: System-Level Dataset Generation (Legacy Batch)
Executes the full 30-archetype system-level simulation matrix (30 archetypes $\times$ 238 scenarios = 7,150 simulations):
```powershell
# Using the unified batch runner
.venv\Scripts\python.exe src/simulation/batch_runner_multi_archetype.py --system-only -a 30 -w 18 -o multi_archetype_outputs.csv

# Or directly via generator_multi_archetype.py
.venv\Scripts\python.exe src/simulation/generator_multi_archetype.py -a 30 -w 18 -o multi_archetype_outputs.csv
```

#### Sub-Heading B: Combined System & Zone Fault Dataset Generation (Final Scale-Up Batch: 9,700 Runs)
Executes the parallel decoupled sampling pipeline incorporating 14 system faults and 16 canonical zone faults across all 30 archetypes utilizing the 3-slice interleaved partitioning logic (9,700 total simulations, strictly under 10,000):
```powershell
# Using the unified batch runner (target: data/multi_archetype_outputs_final.csv)
.venv\Scripts\python.exe src/simulation/batch_runner_multi_archetype.py -a 30 -o multi_archetype_outputs_final.csv

# Optional: explicitly allocate worker cores (e.g. 18 cores)
.venv\Scripts\python.exe src/simulation/batch_runner_multi_archetype.py -a 30 -w 18 -o multi_archetype_outputs_final.csv
```

#### Parameter Flags Reference
| Flag | Short | Default | Description |
| :--- | :--- | :--- | :--- |
| `--test-mode` | — | `False` | Run fast micro-batch test mode (2 archetypes, 40 scenarios). |
| `--system-only` | — | `False` | Run central system faults only (bypassing zone faults). |
| `--decoupled` | — | `False` | Run decoupled multi-domain batch (system + canonical zone faults). |
| `--num-archetypes` | `-a` | `30` | Number of continuous building archetypes to sample. |
| `--max-workers` | `-w` | `Total - 2` | Maximum CPU worker cores to allocate for parallel execution. |
| `--output-csv` | `-o` | `multi_archetype_outputs.csv` | Output CSV filename written to `data/`. |
| `--force-resize` | — | `False` | Force re-generating and autosizing all archetype IDF files. |
| `--no-resume` | — | `False` | Start fresh without resuming from existing CSV checkpoint. |

---

### Workflow 5: Multi-Weather Baseline Verification (60 Runs)
Executes the standardized 4-city verification suite (Calgary, Ottawa, Toronto, Vancouver across 15 control scenarios):
```powershell
.venv\Scripts\python.exe -m src.simulation.runner_limited_test
```
*Outputs are saved to `data/limited_batch_results.csv` and documented in [VERIFICATION_METHODS_AND_LOGIC.md](file:///d:/Projects/FIA/VERIFICATION_METHODS_AND_LOGIC.md).*

---

### Workflow 6: Probabilistic Surrogate Training & Evaluation (80% Credibility)
Trains the quantile gradient boosted trees ($q_{10}, q_{50}, q_{90}$), evaluates PICP, MPIW, RMPIW, and NMPIW, generates calibration diagrams, and exports the fault-stratified report:
```powershell
.venv\Scripts\python.exe -m src.ml.surrogate_trainer_probabilistic --data-path data/multi_archetype_outputs.csv
```
*Model artifacts are saved to `models/surrogate_probabilistic/` and diagnostic figures in `visualizations/surrogate_probabilistic/`.*

---

### Workflow 7: Dual-Fault Compounding Interaction Analysis
Quantifies non-linear synergies and antagonisms across all $14 \times 14$ dual-fault combinations:
```powershell
.venv\Scripts\python.exe -m src.analysis.compounding_analysis
```
*Outputs are saved in `visualizations/multi_archetype/compounding_interactions/`.*

---

### Workflow 8: Automated Test Suite Execution
Runs the complete test suite verifying aspect ratio geometry, thermal envelope modifiers, quantile monotonicity, RMPIW/NMPIW calculations, dynamic climate matrix balance, and pair-level dual fault slicing:
```powershell
.venv\Scripts\python.exe -m pytest tests/ -v
```

---

### Workflow 9: Interactive Streamlit Decision-Support Dashboard
Launches the interactive portfolio exploration and fault risk management dashboard:
```powershell
*Access the application at `http://localhost:8501`.*

---

## 📌 Research & Decarbonization Implications

1. **Portfolio-Scale Fault Prioritization**: Quantifies non-linear compounding interactions where simultaneous small control faults produce penalties significantly greater than the sum of individual faults.
2. **Transferability Under Uncertainty**: Delivers calibrated 80% credibility intervals for commercial office buildings using only macro-scale descriptors ($WWR$, operating hours, vintage era, degree days), bridging the gap between detailed building energy modeling and rapid facility screening.
3. **Optimized HVAC Operations**: Guides continuous commissioning and preventive maintenance by quantifying the specific energy, carbon, and thermal comfort penalties of operational drift under modern ASHRAE Guideline 36 supervisory controls.
