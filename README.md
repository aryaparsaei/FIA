# Simulation-Based Fault Impact Analysis (FIA) & Surrogate Framework

An automated simulation and machine learning pipeline designed to model, quantify, and analyze the energy and thermal comfort impacts of physical and algorithmic HVAC faults in commercial buildings.

This repository leverages the EnergyPlus Python API to inject single and concurrent multi-fault scenarios into a VAV Air Handling Unit (AHU) operating under ASHRAE Guideline 36 (G36) high-performance control sequences. The resulting simulation dataset powers an interactive web-based surrogate model to support facility manager decision-making and maintenance prioritization.

---

## 🏗️ Repository Architecture

```text
FIA_Workspace/
│
├── models/
│   ├── 9_zones_API_fixed.idf    # Baseline EnergyPlus 9-zone VAV model
│   └── Ottawa_Weather.epw       # EPW weather file (Ottawa INTL)
│
├── src/
│   ├── g36_sequences.py         # Baseline ASHRAE Guideline 36 sequence functions
│   ├── fault_library.py         # Custom physical & control fault injection logic
│   ├── hvac_controller.py       # EnergyPlus Python API runtime bridge & state callbacks
│   └── post_analysis.py         # Annual metric calculations (Energy & ASHRAE 90.1 Comfort)
│
├── data/
│   ├── test_batch_outputs.csv   # Output dataset across baseline & fault iterations
│   └── visualizations/          # Generated diagnostic plots and interactive HTML figures
│
├── output/                      # Temporary E+ runtime dumps (auto-cleaned between runs)
│
├── fault_manifest.csv           # Master matrix of fault categories, names, and severities
├── app.py                       # Streamlit interactive web application for facility managers
├── test_single.py               # Single-run execution and debugging runner
├── test_batch.py                # Multiprocessing, category-safe batch dataset generator
├── requirements.txt             # Python environment dependencies
├── README.md                   # Repository documentation
└── .gitignore                  # Project file exclusions
```

---

## 🛠️ Implemented Fault Library

The framework contains 13 distinct fault types organized across 6 physical and control categories, producing 21 explicit fault scenarios.

| Category | Fault Name | Severity Range | Type | Description |
| --- | --- | --- | --- | --- |
| mixing_box | leaky_damper | 0.15, 0.30, 0.45 | Physical | Minimum outdoor air damper closure position threshold. Prevents full closure during non-economizing modes. |
| mixing_box | stuck_damper | 0.30, 0.50, 0.70 | Physical | Outdoor air damper jammed at a fixed position ratio relative to supply air volume regardless of control commands. |
| cooling_coil | clg_valve_stuck_open | 1.0 | Physical | Hydronic cooling valve stuck fully open. Implemented by driving cooling setpoint below Mixed Air Temperature (MAT). |
| cooling_coil | clg_valve_stuck_closed | 1.0 | Physical | Hydronic cooling valve stuck fully closed. Implemented by driving cooling setpoint above MAT to prevent activation. |
| heating_coil | htg_valve_stuck_open | 1.0 | Physical | Hydronic preheat valve stuck fully open. Implemented by setting heating setpoint to a high value relative to MAT. |
| heating_coil | htg_valve_stuck_closed | 1.0 | Physical | Hydronic preheat valve stuck fully closed. Implemented by setting heating setpoint below MAT to suppress call for heat. |
| state_of_operation | no_eco_clg | 1.0 | Control | Overrides G36 state machine to bypass free air economizing, forcing direct transition to mechanical cooling. |
| state_of_operation | high_htg_limit_tmp | 0.25, 0.50, 0.75 | Control | Erroneous high-limit temperature lockout for economizer activation: 0.25 → -10°C; 0.50 → -5°C; 0.75 → 0°C; 1.0 → 5°C. |
| sat_reset | manual_sat_reset | 1.0 | Control | Disables G36 Trim-and-Respond logic; forces static seasonal Supply Air Temp (SAT) setpoints (18°C winter / 12°C summer). |
| sat_reset | fixed_sat | 0.50, 1.00 | Control | Forces a static continuous SAT setpoint: ≤ 0.50 → 15°C; ≤ 1.00 → 12°C. |
| mode_of_operation | always_on | 1.0 | Control | AHU supply fan override forcing continuous 24/7 operation, eliminating night setback/unoccupied modes. |
| mode_of_operation | no_setup | 1.0 | Control | Disables unoccupied night setup cooling by setting setup threshold setpoint to 99°C. |
| mode_of_operation | improper_unocc_clg_sp | 0.50, 1.00 | Control | Shifts unoccupied cooling setup threshold setpoint (27°C baseline): 0.50 → 25°C (aggressive); 1.00 → 30°C (loose), with piecewise linear interpolation for intermediate values. |

---

## ⚙️ Batch Combinatorial Sampling Rules

When generating multi-fault datasets via `test_batch.py`, scenarios are generated under two strict physical constraints:

- Category Independence: Concurrent faults within the same category are strictly prohibited (for example, `leaky_damper` and `stuck_damper` cannot be active simultaneously).
- Maximum Concurrent Faults ($K \le 2$): Simulations evaluate either single-fault scenarios or dual-fault interaction pairs.

---

## 🚀 Getting Started

### 1. Prerequisites

- Python: Version 3.10+
- EnergyPlus: Version 26.1+ (Ensure EnergyPlus Python API bindings are accessible)

### 2. Virtual Environment Setup

```bash
# Clone repository
git clone https://github.com/your-username/HVAC-Fault-Impact-Analysis.git
cd HVAC-Fault-Impact-Analysis

# Create and activate virtual environment
python -m venv venv

# Windows (CMD)
venv\Scripts\activate.bat

# macOS / Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🖥️ Usage

### Run a Single Simulation Scenario

To run a single debugging instance or test a new fault function:

```bash
python test_single.py
```

### Run Batch Simulations

To execute batch simulations across all category-safe combinations in `fault_manifest.csv`:

```bash
python test_batch.py
```

### Launch the Interactive Web Application

To run the Streamlit decision-support web application locally:

```bash
streamlit run app.py
```

Access the app in your browser at http://localhost:8501.

---

## 📊 Key Evaluation Metrics

The pipeline extracts four primary annual performance metrics from each simulation run:

- Cooling Coil Energy Transfer (GJ): Annual thermal energy extracted across the central cooling coil.
- Heating Coil Energy Transfer (GJ): Annual thermal energy supplied across the central preheat coil.
- Supply Fan Energy Use (GJ): Total electrical energy consumed by the AHU supply air fan.
- Unmet Occupied Hours (hrs): Total occupied timesteps violating ASHRAE 90.1 thermal comfort setpoint thresholds.

---

## 🎯 Purpose and Impact

This framework is designed to support building operation and maintenance teams by quantifying how small control and equipment faults propagate into energy use and occupant comfort outcomes. The generated surrogate model can be used to prioritize interventions, rank fault impacts, and support decision-making under limited maintenance resources.

---

## 🧠 Workflow Summary

1. Define fault scenarios in the fault manifest.
2. Inject faults into the EnergyPlus model through the Python API layer.
3. Simulate annual performance under G36 control logic.
4. Post-process energy and comfort metrics.
5. Train or query the surrogate model for rapid impact assessment.
6. Present results through the interactive decision-support interface.

---

## 📌 Notes

- The repository is intended for research, fault diagnostics, and building performance analysis workflows.
- Fault scenarios are intentionally constrained to preserve physical realism and maintain tractable combinatorial sampling.
- Simulation outputs can be used for model training, diagnostics, and maintenance prioritization dashboards.

