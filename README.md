# Simulation-Based Fault Impact Analysis (FIA) & Surrogate Framework

An end-to-end, automated building energy simulation and machine learning pipeline designed to model, quantify, and analyze the energy use and thermal comfort impacts of physical HVAC faults and control sequence degradation in commercial buildings.

This repository leverages the **EnergyPlus Python API** to inject single and concurrent multi-fault scenarios into a 9-zone VAV Air Handling Unit (AHU) operating under high-performance **ASHRAE Guideline 36 (G36)** control sequences. The resulting dataset powers high-accuracy **XGBoost surrogate models** and an interactive **Streamlit decision-support dashboard** for facility managers and researchers.

---

## 🏗️ Repository Architecture

```text
FIA_Workspace/
│
├── config/                         # Configuration and fault manifests
│   ├── fault_types.csv             # Master list of 14 faults (discrete & continuous flags)
│   ├── fault_manifest.csv          # Legacy discrete fault severity matrix
│   ├── fault_types_test.csv        # Test manifest subset
│   └── fault_manifest_test.csv     # Test manifest subset
│
├── models/                         # Building models and trained surrogate artifacts
│   ├── building/                   # EnergyPlus IDF baseline models and weather files
│   │   ├── 9_zones_API_fixed_V26-1.idf   # Primary baseline 9-zone VAV model (E+ v26.1)
│   │   ├── ON_OTTAWA-INTL-ONT_716280_19.epw # EPW weather file (Ottawa, ON)
│   │   └── OtherModels/            # Alternative baseline IDF variants
│   └── surrogates/                 # Trained surrogate model binaries & summary
│       ├── xgb_total_cooling_energy_transfer.joblib
│       ├── xgb_total_heating_energy_transfer.joblib
│       ├── xgb_total_fan_energy_use.joblib
│       ├── xgb_unmet_occupied_hours.joblib
│       └── surrogate_performance_summary.csv
│
├── src/                            # Core Python source code packages
│   ├── core/                       # EnergyPlus API & Controller Core
│   │   ├── hvac_controller.py      # Runtime state manager & API callback bridge
│   │   ├── fault_library.py        # Physical & control fault injection logic
│   │   └── g36_sequences.py        # Baseline ASHRAE Guideline 36 control sequences
│   ├── simulation/                 # Simulation runners and dataset generators
│   │   ├── runner_single.py        # Single scenario simulation runner & plotter
│   │   ├── runner_batch.py         # Category-safe combinatorial runner
│   │   ├── generator_seq.py        # Latin Hypercube Sampling (LHS) single-core generator
│   │   └── generator_parallel.py   # Multi-core parallel dataset generator
│   ├── ml/                         # Machine learning & surrogate modeling
│   │   └── surrogate_trainer.py    # XGBoost training, 5-Fold CV, & SHAP interpreter
│   └── analysis/                   # Metrics extraction & post-analysis
│       ├── post_analysis.py        # Comfort (ASHRAE 90.1) & energy metrics calculator
│       ├── analyze_results.py      # Statistical results analyzer
│       └── summary_plt.py          # Summary visualization script
│
├── notebooks/                      # Exploratory & visualization Jupyter Notebooks
│   ├── FIA.ipynb
│   ├── FIA Visuals.ipynb
│   ├── FIA Visuals-baseline.ipynb
│   └── Visuals.ipynb
│
├── data/                           # Generated output datasets & diagnostic plots
│   ├── test_batch_outputs.csv      # Primary machine learning feature matrix
│   └── visualizations/             # Generated SHAP beeswarm & parity plots
│
├── output/                         # Temporary EnergyPlus execution directory (Git ignored)
│
├── test_single.py                  # CLI wrapper for single-run debugging
├── test_batch.py                   # CLI wrapper for sequential batch runs
├── generate_dataset.py             # CLI wrapper for single-core dataset generation
├── generate_dataset_parallel.py    # CLI wrapper for multi-core parallel dataset generation
├── app.py                          # Streamlit web interactive dashboard
├── requirements.txt                # Python dependencies
└── README.md                       # Repository documentation
```

---

## 🏛️ Baseline Model & ASHRAE Guideline 36 Sequences

### Baseline Building Model
The simulation baseline is built on a 9-zone commercial office building model (`9_zones_API_fixed_V26-1.idf`) featuring:
- **Central Air Handling Unit (AHU)** with supply fan, hydronic preheat coil, hydronic cooling coil, and outdoor air mixing box.
- **Variable Air Volume (VAV) Terminal Units** serving 9 distinct thermal zones (Perimeter: Northwest, North, Northeast, East, Southeast, South, Southwest, West; plus Core).
- **Simulated Weather Location**: Ottawa International Airport, Ontario (`ON_OTTAWA-INTL-ONT_716280_19.epw`).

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
   - **Warm-Up / Cooldown Mode**: 2 hours prior to occupancy; AHU running with OA damper closed to condition zones efficiently.
   - **Unoccupied Mode**: AHU off and OA damper closed during non-scheduled hours.
   - **Night Setup Mode**: Unoccupied override activated if any zone temperature exceeds the setup threshold ($27^\circ\text{C}$ baseline).

---

## 🛠️ Implemented Fault Library

The framework contains **14 distinct fault types** organized across **6 physical component and control categories**. Faults possess either **Discrete** (binary active/inactive state) or **Continuous** (magnitude scalar from 0.01 to 1.00) properties.

| Category | Fault Name | Property | Severity Range | Physical / Control Mechanism |
| --- | --- | --- | --- | --- |
| **mixing_box** | `leaky_damper` | Continuous | 0.01 – 1.00 | Minimum OA damper closure position threshold offset (prevents damper from closing below leakage floor). |
| **mixing_box** | `stuck_damper` | Continuous | 0.01 – 1.00 | Outdoor air damper jammed at a fixed ratio relative to supply air volume regardless of control signal. |
| **cooling_coil** | `clg_valve_stuck_open` | Discrete | 0.0 / 1.0 | Hydronic cooling valve stuck 100% open by forcing cooling setpoint below Mixed Air Temp (MAT). |
| **cooling_coil** | `clg_valve_stuck_closed` | Discrete | 0.0 / 1.0 | Hydronic cooling valve stuck 100% closed by forcing cooling setpoint above MAT. |
| **heating_coil** | `htg_valve_stuck_open` | Discrete | 0.0 / 1.0 | Hydronic preheat valve stuck 100% open by driving heating setpoint high relative to MAT. |
| **heating_coil** | `htg_valve_stuck_closed` | Discrete | 0.0 / 1.0 | Hydronic preheat valve stuck 100% closed by suppressing heat demand setpoint below MAT. |
| **state_of_operation** | `no_eco_clg` | Discrete | 0.0 / 1.0 | Overrides G36 state machine to bypass free air economizer, forcing mechanical cooling. |
| **state_of_operation** | `high_htg_limit_tmp` | Continuous | 0.01 – 1.00 | Erroneous low-temperature economizer lockout threshold scaling from $-10^\circ\text{C}$ to $5^\circ\text{C}$. |
| **sat_reset** | `manual_sat_reset` | Discrete | 0.0 / 1.0 | Disables G36 Trim-and-Respond logic; forces static seasonal SAT setpoints ($18^\circ\text{C}$ winter / $12^\circ\text{C}$ summer). |
| **sat_reset** | `fixed_sat` | Continuous | 0.01 – 1.00 | Disables dynamic reset; forces static SAT setpoint ($15^\circ\text{C}$ for severity $\le 0.5$, $12^\circ\text{C}$ for severity $> 0.5$). |
| **mode_of_operation** | `always_on` | Discrete | 0.0 / 1.0 | AHU supply fan override forcing continuous 24/7 operation, eliminating night setback/unoccupied modes. |
| **mode_of_operation** | `no_setup` | Discrete | 0.0 / 1.0 | Disables unoccupied night setup cooling by setting setup threshold to $99^\circ\text{C}$. |
| **mode_of_operation** | `unocc_clg_sp_too_low` | Continuous | 0.01 – 1.00 | Shifts unoccupied cooling setup threshold downwards towards aggressive cooling ($27^\circ\text{C} \rightarrow 22^\circ\text{C}$). |
| **mode_of_operation** | `unocc_clg_sp_too_high` | Continuous | 0.01 – 1.00 | Shifts unoccupied cooling setup threshold upwards towards loose cooling ($27^\circ\text{C} \rightarrow 32^\circ\text{C}$). |

---

## ⚡ EnergyPlus API Integration & Runtime Architecture

The simulation engine couples Python directly to the C++ EnergyPlus API runtime:

1. **State Manager Bridge (`src/core/hvac_controller.py`)**:
   - Manages API execution states (`api.state_manager.new_state()`).
   - Retrieves runtime variable handles for zone temperatures, airflow rates, coil node temperatures, fan electricity, and coil energy transfers.

2. **Timestep Callback Binding**:
   - Registers custom control and fault logic at `callback_after_predictor_before_hvac_managers`.
   - Executes G36 setpoint updates and applies fault overrides before EnergyPlus evaluates system HVAC component energy balances.

3. **Multiprocessing Isolation & Deadlock Prevention**:
   - Native C++ EnergyPlus API calls retain global memory structures that prevent thread-level cleanup.
   - All dataset generation runners spawn process-isolated workers (`multiprocessing.Process` or `mp.Pool`).
   - Each worker operates in a dedicated workspace directory (`output/worker_XX`), executing the simulation, extracting annual metrics, and performing disk cleanup to guarantee total system stability.

---

## 🎲 Dataset Generation & Sampling Rules

### Category-Safe Independence Rules
When sampling single and concurrent dual-fault scenarios ($K \le 2$):
- **Category Exclusivity**: Multiple active faults within the same physical component/subsystem category (e.g., `leaky_damper` AND `stuck_damper`) are **prohibited** as physical contradictions.
- **Maximum Concurrent Faults ($K \le 2$)**: Evaluates single fault sweeps and pairwise interaction scenarios.

### Latin Hypercube Sampling (LHS)
The pipeline utilizes **Latin Hypercube Sampling** (`scipy.stats.qmc.LatinHypercube`) to generate ML-ready feature matrices:
- **Single Continuous Faults**: 15 samples per fault type across $[0.01, 1.00]$.
- **Dual Continuous Fault Pairs**: 2D LHS sampling producing 25 interaction pairs.
- **Mixed (Continuous + Discrete) Pairs**: 1D/2D LHS sampling producing 15 interaction pairs.
- **Discrete Pair Combinations**: Binary vector representations.

---

## 🤖 Surrogate Model Training & Evaluation

The surrogate model pipeline (`src/ml/surrogate_trainer.py`) builds fast, high-precision approximators of annual EnergyPlus output metrics:

### Target Metrics
1. **Total Cooling Energy Transfer (GJ)**: Annual thermal energy extracted across central cooling coil.
2. **Total Heating Energy Transfer (GJ)**: Annual thermal energy supplied across preheat coil.
3. **Total Fan Energy Use (GJ)**: Total electrical energy consumed by the supply air fan.
4. **Unmet Occupied Hours (hrs)**: Total occupied timesteps violating ASHRAE 90.1 thermal comfort setpoints.

### Machine Learning Architecture
- **Model Engine**: Gradient Boosted Decision Trees via **XGBoost Regressor** (`xgb.XGBRegressor`).
- **Validation Protocol**: 5-Fold Stratified Cross-Validation combined with an untouched 20% holdout test set.
- **ASHRAE Guideline 14 Metrics**: Evaluates model performance using Coefficient of Variation of Root Mean Square Error ($\text{CV(RMSE)} \le 15\%$) and Normalized Mean Bias Error ($\text{NMBE} \le \pm 5\%$).
- **Explainable AI (SHAP)**: Computes SHapley Additive exPlanations (`shap.TreeExplainer`) to generate feature importance rankings and directional beeswarm plots (`data/visualizations/`).

---

## 🚀 Getting Started

### 1. Prerequisites
- **Python**: Version 3.10+
- **EnergyPlus**: Version 26.1+ (Installed at standard system location e.g., `C:\EnergyPlusV26-1-0` or accessible via standard library path).

### 2. Installation & Virtual Environment

```bash
# Clone repository
git clone https://github.com/your-username/HVAC-Fault-Impact-Analysis.git
cd HVAC-Fault-Impact-Analysis

# Create and activate virtual environment
python -m venv venv

# Windows (CMD / PowerShell)
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 💻 Usage & Execution Commands

### 1. Run a Single Simulation Scenario
To test a single fault scenario and generate time-series diagnostic validation plots:
```bash
python test_single.py
```
*Outputs are saved to `output/` and plotted via `src/analysis/post_analysis.py`.*

### 2. Run Batch Simulations (Sequential)
To run combinatorial category-safe fault iterations sequentially on a single CPU core:
```bash
python test_batch.py
```

### 3. Generate ML Dataset (Single-Core LHS)
To generate an LHS-sampled machine learning feature matrix using a single core:
```bash
python generate_dataset.py
```

### 4. Generate ML Dataset (Multi-Core Parallel)
To run high-speed parallel LHS dataset generation across available CPU cores:
```bash
python generate_dataset_parallel.py --max-workers 6 --output-csv test_batch_outputs.csv
```
*Flags:*
- `-w, --max-workers`: Number of CPU worker cores (default: total cores - 2).
- `-t, --test-limit`: Optional limit on number of scenarios for quick testing.
- `-o, --output-csv`: Filename for output CSV matrix saved in `data/`.

### 5. Train Surrogate Models
To train XGBoost surrogate models, execute cross-validation, and generate SHAP diagnostic plots:
```bash
python -m src.ml.surrogate_trainer
```
*Model binaries are saved to `models/surrogates/` and evaluation summaries to `models/surrogate_performance_summary.csv`.*

### 6. Launch Interactive Web Dashboard
To launch the Streamlit decision-support app for interactive fault impact analysis:
```bash
streamlit run app.py
```
Access the interactive web UI in your browser at `http://localhost:8501`.

---

## 🎯 Decision Support Impact

This framework enables building facility managers, energy auditors, and researchers to:
1. **Quantify Operational Penalties**: Instantly assess how physical and control faults degrade annual energy consumption and comfort compliance.
2. **Prioritize Maintenance Actions**: Use surrogate models to rank repair activities based on real-world energy recovery potential.
3. **Analyze Fault Interactions**: Evaluate complex dual-fault interaction effects without spending hours running annual EnergyPlus building simulations.

---

## 📌 License & Citation

Distributed for research and operational building performance analysis workflows. Built with EnergyPlus™ and ASHRAE Guideline 36 sequence standards.
