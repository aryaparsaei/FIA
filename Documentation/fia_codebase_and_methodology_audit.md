# Codebase & Methodology Audit: HVAC Fault Impact Analysis (FIA) Framework

**Date:** November 16, 2026  
**Workspace:** `d:\Projects\FIA`  
**Audit Scope:** Read-only audit of the end-to-end simulation, fault injection, parametric sampling, and Inductive Conformal Prediction (ICP) surrogate modeling framework, along with a critical review of `README.md` and repository organization.

---

## 1. Executive Summary

The **FIA (Fault Impact Analysis)** codebase is a physically rigorous, well-engineered simulation and machine learning framework that bridges **EnergyPlus v26.1.0 Python API** runtime control with **ASHRAE Guideline 36 (G36)** supervisory sequences, **spatial-reduction multi-domain fault sampling**, and **Inductive Conformal Prediction (ICP)** on Gradient Boosted Trees (XGBoost).

### Key Audit Conclusions
1. **Methodological Integrity is Verified:** The core physics, EnergyPlus runtime callback architecture, G36 control sequences, 18-fault taxonomy (14 central system + 4 canonical zone faults), 11,790-run decoupled sampling matrix, and 3-way split Inductive Conformal Prediction (`surrogate_trainer_adaptive_conformal.py`) are mathematically sound and empirically validated.
2. **Evolutionary Artifacts in `src/simulation` and `src/ml`:** Because the framework evolved through four distinct research phases (Single-Archetype $\to$ Multi-Archetype Context $\to$ Probabilistic Quantile Regression $\to$ Decoupled System+Zone with Adaptive ICP), both folders contain legacy scripts alongside the final production pipeline. Section 2 below isolates the exact **production scripts, datasets, and model artifacts** that constitute the final framework.
3. **`README.md` Has Critical Drift from the Final Methodology:** While well-written, `README.md` partially reflects the earlier *Probabilistic Quantile XGBoost* phase and an intermediate *9,700-run* count rather than the finalized **11,790-run decoupled matrix** and **Inductive Conformal Prediction (ICP)** methodology. It also contains a broken markdown line (line 253) and non-existent CLI flags in `runner_single.py`. Detailed fixes are cataloged in Section 4.
4. **No Validation-Breaking Bugs Found:** All minor discrepancies identified (e.g., default CLI paths in scripts, leftover scratch folders, uncleaned worker directories in `data/simulations_transferability/`) are organizational or documentation-level and **do not affect the validity of the final simulation datasets or trained surrogate models**.

---

## 2. End-to-End Essential FIA Framework Pipeline

Excluding post-analysis and standalone plotting utilities, the finalized end-to-end framework consists of **four core stages**. The diagram and table below establish the exact canonical files for each stage vs. legacy development files.

```mermaid
flowchart TD
    subgraph S1["Stage 1: Baseline Establishment & G36 Control"]
        IDF["models/building/9_zones_API_fixed_V26-1.idf<br/>+ 4 Training CWEC EPWs (+ 3 TestWeathers EPWs)"]
        MOD["src/simulation/idf_modifier.py<br/>Aspect Ratio (7 presets), 3-Tier Vintage Envelope,<br/>WWR, Schedule, SQLite Sizing Quantization"]
        G36["src/core/g36_sequences.py<br/>T&R SAT Reset, 4-Region Economizer,<br/>6-Mode State Machine + Hysteresis Latching"]
        CTRL["src/core/hvac_controller.py<br/>EnergyPlus API State & Callback Manager"]
        IDF --> MOD --> ARCH["models/building/archetypes/<br/>arch_01.idf ... arch_30.idf<br/>trans_arch_01.idf ... trans_arch_12.idf"]
        G36 --> CTRL
    end

    subgraph S2["Stage 2: Fault Taxonomy & Runtime Injection"]
        TAX["config/fault_types.csv<br/>18 Faults: 14 System + 4 Zone"]
        FLIB["src/core/fault_library.py<br/>Physical & Control Degradation Models"]
        TAX --> FLIB --> CTRL
    end

    subgraph S3["Stage 3: Decoupled Multi-Archetype Sampling & Simulation"]
        GEN["src/simulation/generator_multi_archetype.py<br/>N=30 Archetypes x 393 Scenarios (Tiers 0-5)"]
        CLI["src/simulation/batch_runner_multi_archetype.py<br/>Unified Parallel Pool Orchestrator"]
        TGEN["src/simulation/generator_combined_transferability.py<br/>+ batch_runner_combined_transferability.py<br/>N=12 Unseen Baselines x 100 Scenarios"]
        ARCH --> GEN
        CTRL --> GEN --> CLI --> DATA["data/multi_archetype_outputs_final.csv<br/>(11,790 Production Runs, 36 Features)"]
        ARCH --> TGEN
        CTRL --> TGEN --> TDATA["data/transferability_combined_test_outputs.csv<br/>(1,200 Out-of-Domain Runs)"]
    end

    subgraph S4["Stage 4: Surrogate Modeling & Conformal Adaptation"]
        ICP["src/ml/surrogate_trainer_adaptive_conformal.py<br/>Deterministic XGBoost + 3-Way Split (60/20/20)<br/>Magnitude & Error-Dispersion Adaptive ICP"]
        DATA --> ICP --> SMOD["models/20261013_combined_srgts/<br/>base_model_*.joblib, dispersion_model_*.joblib,<br/>conformal_metadata_*.json"]
    end
```

### 2.1 Stage 1: Baseline Establishment & G36 Control Sequences
- **Starting Template & Weather Files:**
  - Base IDF: [9_zones_API_fixed_V26-1.idf](file:///d:/Projects/FIA/models/building/9_zones_API_fixed_V26-1.idf) (9-zone $15\text{m} \times 15\text{m}$ commercial floor plate with central VAV AHU, chilled water cooling coil, hot water preheat coil, VAV terminal boxes, and perimeter hydronic baseboards).
  - In-Domain Training Weather Files (`models/building/`):
    1. [CAN_AB_Calgary.718770_CWEC.epw](file:///d:/Projects/FIA/models/building/CAN_AB_Calgary.718770_CWEC.epw) (ASHRAE Zone 7, Very Cold)
    2. [CAN_ON_Ottawa.716280_CWEC.epw](file:///d:/Projects/FIA/models/building/CAN_ON_Ottawa.716280_CWEC.epw) (ASHRAE Zone 6A, Cold Continental)
    3. [CAN_ON_Toronto.716240_CWEC.epw](file:///d:/Projects/FIA/models/building/CAN_ON_Toronto.716240_CWEC.epw) (ASHRAE Zone 5A, Cool Continental)
    4. [CAN_BC_Vancouver.718920_CWEC.epw](file:///d:/Projects/FIA/models/building/CAN_BC_Vancouver.718920_CWEC.epw) (ASHRAE Zone 4C, Marine Mild)
  - Out-of-Domain Transferability Weather Files (`models/building/TestWeathers/`):
    1. [CAN_PQ_Montreal.Intl.AP.716270_CWEC.epw](file:///d:/Projects/FIA/models/building/TestWeathers/CAN_PQ_Montreal.Intl.AP.716270_CWEC.epw) (Zone 6A, Mixed-Humid)
    2. [CAN_NS_Halifax.Dockyard.713280_CWEC2020.epw](file:///d:/Projects/FIA/models/building/TestWeathers/CAN_NS_Halifax.Dockyard.713280_CWEC2020.epw) (Zone 6A, Maritime-Cold)
    3. [CAN_SK_Saskatoon.718660_CWEC.epw](file:///d:/Projects/FIA/models/building/TestWeathers/CAN_SK_Saskatoon.718660_CWEC.epw) (Zone 7A, Subarctic Continental)
- **Parametric Archetype Generation & Sizing ([src/simulation/idf_modifier.py](file:///d:/Projects/FIA/src/simulation/idf_modifier.py)):**
  - `modify_aspect_ratio()`: Transforms all 54 `BuildingSurface:Detailed` and 12 `FenestrationSurface:Detailed` objects across 7 aspect ratio presets ($h+v=30\text{ m}$, perimeter $P=60\text{ m}$ invariant) via 1D piecewise-linear grid interpolation.
  - `modify_wwr()`: Rescales window vertices relative to wall centroids to hit exact continuous $\text{WWR} \in [0.20, 0.60]$.
  - `set_envelope_thermal_properties()`: Analytically subtracts substrate thermal resistances ($R_{\text{sub,wall}}=0.4871$, $R_{\text{sub,roof}}=0.6900$) to inject exact assembly $R_{\text{wall}}$, $R_{\text{roof}}$, window $U$-factor, and $\text{SHGC}$ sampled within 3 code-coherent vintage tiers (Legacy Pre-1990, Standard 1990–2015, High-Performance Post-2015), and exposes roof surfaces outdoors (`is_top_floor=True`).
  - `ensure_zone_equipment_schedules_and_gains()`: Injects per-zone heating schedules (`heating_sch_<zone>`) and `OtherEquipment` actuators (`Radiant_Fault_Gain_<ZONE>`) to decouple zone radiant loops.
  - `create_and_size_archetype_idf()`: Runs an EnergyPlus sizing-only pass, extracts `ComponentSizes` from `eplusout.sql`, quantizes coil/baseboard capacities up to the nearest $500\text{ W}$, and hardcodes all `autosize` fields into `models/building/archetypes/arch_01.idf` through `arch_30.idf`.
- **G36 Supervisory Control Sequences ([src/core/g36_sequences.py](file:///d:/Projects/FIA/src/core/g36_sequences.py)):**
  - `SAT_reset_trim_respond()`: Adjusts cooling SAT setpoint between $12.0^\circ\text{C}$ and $18.0^\circ\text{C}$ ($+0.05^\circ\text{C}$ trim, $-0.15^\circ\text{C}$ respond per zone cooling request, max step $-0.20^\circ\text{C}$).
  - `economizer_flow_2()`: 4-region outdoor air economizer (Heating lockout $<-25^\circ\text{C}$, Modulating OA with $0.1^\circ\text{C}$ deadband, 100% Free Cooling when $\text{SAT}_{\text{sp}} \le T_{\text{oat}} \le T_{\text{rat}}$, and High-limit shutoff when $T_{\text{oat}} > T_{\text{rat}}$).
  - `mode_of_operation()` & `get_mode_setpoints_and_schedules()`: Implements the 6-state operational mode machine (0: Unoccupied, 1: Occupied, 2: Warm-Up, 3: Cool-Down, 4: Night Setback Heating, 5: Night Setup Cooling) with $2.0^\circ\text{C}$ hysteresis state latching, seasonal heating lockout ($T_{\text{oat}} > 15.0^\circ\text{C}$), and $0.5^\circ\text{C}$ hysteresis mechanical cooling lockout ($T_{\text{oat}} \le \text{SAT}_{\text{sp}} - 0.5^\circ\text{C}$).

---

### 2.2 Stage 2: Fault Taxonomy & Runtime Injection
- **Master Fault Taxonomy ([config/fault_types.csv](file:///d:/Projects/FIA/config/fault_types.csv)):**
  - Defines **18 fault types** across **8 categories** and **2 scopes**:
    - **14 System-Level Faults (`scope = system`)**:
      - `mixing_box`: `leaky_damper` (cont), `stuck_damper` (cont)
      - `cooling_coil`: `clg_valve_stuck_open` (disc), `clg_valve_stuck_closed` (disc)
      - `heating_coil`: `htg_valve_stuck_open` (disc), `htg_valve_stuck_closed` (disc)
      - `state_of_operation`: `no_eco_clg` (disc), `high_htg_limit_tmp` (cont)
      - `sat_reset`: `manual_sat_reset` (disc), `fixed_sat` (cont)
      - `mode_of_operation`: `always_on` (disc), `no_setup` (disc), `unocc_clg_sp_too_low` (cont), `unocc_clg_sp_too_high` (cont)
    - **4 Zone-Level Faults (`scope = zone`)**:
      - `vav_damper`: `stuck_vav_damper` (cont), `leaky_vav_damper` (cont)
      - `radiant_panel`: `stuck_closed_radiant` (disc), `stuck_open_radiant` (cont)
- **Fault Physics & Controller Integration ([src/core/fault_library.py](file:///d:/Projects/FIA/src/core/fault_library.py) & [src/core/hvac_controller.py](file:///d:/Projects/FIA/src/core/hvac_controller.py)):**
  - `HVACController` registers two EnergyPlus runtime hooks:
    1. `callback_after_predictor_before_hvac_managers` $\to$ `timestep_callback()`: Executes `baseline_control_logic(state)` first, then passes the resulting action dictionary through `fault_library(state, baseline_actions)` to override system schedules, setpoints, OA mass flow rates, and zone radiant heating schedules/gains before writing to EnergyPlus actuators.
    2. `callback_inside_system_iteration_loop` $\to$ `hvac_iteration_callback()`: Overrides zone inlet node mass flow rate setpoints (`mfr_sp`, `mfr_min_avail`, `mfr_max_avail`) during HVAC solver iterations to enforce `stuck_vav_damper` and `leaky_vav_damper` terminal faults.
- **KPI & Target Extraction ([src/analysis/post_analysis.py](file:///d:/Projects/FIA/src/analysis/post_analysis.py) & [src/analysis/weather_utils.py](file:///d:/Projects/FIA/src/analysis/weather_utils.py)):**
  - `extract_yearly_metrics()` parses `eplusout.csv` to compute annual cooling coil energy (GJ), total delivered heating energy (central AHU coil + 9 zone baseboards + parasitic `OtherEquipment` radiant fault heat, in GJ), fan electricity (GJ), and occupied unmet comfort hours ($0.5^\circ\text{C}$ throttling tolerance across any zone during occupied timesteps).

---

### 2.3 Stage 3: Baseline & Fault Sampling (Dataset Generation)
- **Most Recent Production Scripts:**
  1. **In-Domain Training Dataset Generator:** [src/simulation/generator_multi_archetype.py](file:///d:/Projects/FIA/src/simulation/generator_multi_archetype.py) (invoked via `--decoupled` or through the unified CLI wrapper [src/simulation/batch_runner_multi_archetype.py](file:///d:/Projects/FIA/src/simulation/batch_runner_multi_archetype.py)).
     - Implements Spatial Reduction from 9 zones to **4 Canonical Zones** (`CORE`, `SOUTH`, `NORTH`, `EAST`) and **3 Canonical Zone Pairs** (`CORE+SOUTH`, `SOUTH+NORTH`, `SOUTH+EAST`), yielding **30 fault features** (14 system + 16 zone).
     - Implements the **6-Tier Decoupled Sampling Matrix (`generate_12k_simulation_matrix`)** producing **393 runs per archetype $\times$ 30 archetypes = 11,790 simulations**:
       - **Tier 0 (Baseline):** 1 run/archetype $\times 30 = \mathbf{30\text{ runs}}$
       - **Tier 1 (Single System Faults):** 50 scenarios split into 2 slices (25/archetype) $\times 30 = \mathbf{750\text{ runs}}$
       - **Tier 2 (Single Zone Faults):** 30 scenarios split into 2 slices (15/archetype) $\times 30 = \mathbf{450\text{ runs}}$
       - **Tier 3 (Dual System Faults):** 216 scenarios across 80 category-safe pairs split into 3 slices (72/archetype) $\times 30 = \mathbf{2,160\text{ runs}}$
       - **Tier 4 (Dual Zone Faults):** 120 scenarios across 10 cross-terminal pairs $\times$ 3 canonical zone pairs split into 3 slices (40/archetype) $\times 30 = \mathbf{1,200\text{ runs}}$
       - **Tier 5 (System + Zone Cross-Domain):** 720 scenarios (Airflow, Thermal, Schedule coupling) split into 3 slices (240/archetype) $\times 30 = \mathbf{7,200\text{ runs}}$
     - **Final In-Domain Dataset:** [data/multi_archetype_outputs_final.csv](file:///d:/Projects/FIA/data/multi_archetype_outputs_final.csv) (11,790 rows) and manifest [data/manifests/manifest_system_zone_12k.csv](file:///d:/Projects/FIA/data/manifests/manifest_system_zone_12k.csv).
  2. **Out-of-Domain Transferability Dataset Generator:** [src/simulation/generator_combined_transferability.py](file:///d:/Projects/FIA/src/simulation/generator_combined_transferability.py) & [src/simulation/batch_runner_combined_transferability.py](file:///d:/Projects/FIA/src/simulation/batch_runner_combined_transferability.py).
     - Generates 12 unseen archetypes (`trans_arch_01` to `trans_arch_12`) across Montreal, Halifax, and Saskatoon $\times 100$ scenarios (1 baseline + 24 system + 35 zone + 40 combined) = **1,200 runs**.
     - **Final Out-of-Domain Dataset:** [data/transferability_combined_test_outputs.csv](file:///d:/Projects/FIA/data/transferability_combined_test_outputs.csv) (1,200 rows) and manifest [data/manifests/manifest_combined_transferability.csv](file:///d:/Projects/FIA/data/manifests/manifest_combined_transferability.csv).
  3. **Single-Run & Verification Runners:**
     - [src/simulation/runner_single.py](file:///d:/Projects/FIA/src/simulation/runner_single.py): Executes a single annual simulation for baseline or specific system/zone fault configurations.
     - [src/simulation/runner_limited_test.py](file:///d:/Projects/FIA/src/simulation/runner_limited_test.py): Executes the 60-run multi-climate system fault verification suite.
     - [scripts/verify_zone_faults.py](file:///d:/Projects/FIA/scripts/verify_zone_faults.py): Executes the 8-scenario isolated zone-level physical verification suite.

---

### 2.4 Stage 4: Surrogate Modeling & Verified Inductive Conformal Prediction (ICP)
- **Most Recent Production Trainer:** [src/ml/surrogate_trainer_adaptive_conformal.py](file:///d:/Projects/FIA/src/ml/surrogate_trainer_adaptive_conformal.py)
  - **Feature Vector ($\mathbf{X} \in \mathbb{R}^{36}$):** Operates strictly under the **Facility Manager Information Gap**, using 6 macro/climate context features (`hdd18`, `cdd10`, `aspect_ratio`, `wwr`, `occ_hours`, `vintage_tier`) + 14 system fault features + 16 canonical zone fault features, while withholding physical envelope properties ($\mathbf{Z} = \{R_{\text{wall}}, R_{\text{roof}}, U_{\text{win}}, \text{SHGC}, \text{Area}, h, v\}$).
  - **Three-Way Stratified Data Split (`load_and_partition_3way`):** Splits the 11,790 runs into **60% Proper Training ($\mathcal{D}_{\text{train}} = 7,074$)**, **20% Calibration ($\mathcal{D}_{\text{cal}} = 2,358$)**, and **20% Holdout Test ($\mathcal{D}_{\text{test}} = 2,358$)** stratified by `scenario_type`.
  - **Base Point Model ($\hat{f}(\mathbf{X})$):** Deterministic `XGBRegressor` fitted on $\mathcal{D}_{\text{train}}$ for each of the 4 relative targets (`pct_delta_cooling`, `pct_delta_heating`, `pct_delta_fan`, `pct_delta_unmet_hours` with baseline denominator clamped $\ge 10.0\text{ h}$).
  - **Verified Inductive Conformal Adaptation:** Computes the finite-sample conformal quantile $\hat{q}_{1-\alpha}$ at rank $\lceil (N_{\text{cal}} + 1)(1 - \alpha) \rceil$ on $\mathcal{D}_{\text{cal}}$ using two locally adaptive nonconformity scores:
    1. *Magnitude-Proportional Adaptive ICP:* $s_i = |y_i - \hat{f}(x_i)| / (|\hat{f}(x_i)| + \epsilon)$
    2. *Error-Dispersion Adaptive ICP:* $s_i = |y_i - \hat{f}(x_i)| / \max(\hat{\sigma}(x_i), \epsilon)$, where $\hat{\sigma}(\mathbf{X})$ is a regularized auxiliary `XGBRegressor` trained on $|\mathcal{D}_{\text{train}}\text{ residuals}|$.
  - **Final Production Model Artifacts:** Saved in [models/20261013_combined_srgts/](file:///d:/Projects/FIA/models/20261013_combined_srgts/) (`base_model_*.joblib`, `dispersion_model_*.joblib`, `conformal_metadata_*.json`, `conformal_performance_summary.csv`, `conformal_fault_stratified_report.csv`).
- **Companion Evaluation Scripts in `src/ml/`:**
  - [src/ml/evaluate_combined_transferability.py](file:///d:/Projects/FIA/src/ml/evaluate_combined_transferability.py): Evaluates the 36-feature ICP models in `models/20261013_combined_srgts/` on the 1,200 unseen runs in `data/transferability_combined_test_outputs.csv`.
  - [src/ml/generate_sample_size_sensitivity.py](file:///d:/Projects/FIA/src/ml/generate_sample_size_sensitivity.py): Evaluates learning curves across 10%, 25%, 50%, 75%, and 100% of $\mathcal{D}_{\text{train}}$ on `data/multi_archetype_outputs_final.csv`.

---

## 3. Classification of Scripts, Datasets, and Models (Essential vs. Legacy)

To prepare for your upcoming workspace cleanup, the table below classifies every script and dataset into **Essential Production**, **Active Verification / Analysis**, or **Legacy / Superseded**.

| Folder / Category | Essential Production (Final 36-Feature ICP Framework) | Active Verification & Paper Plotting Utilities | Legacy / Superseded (Safe to Archive) |
| :--- | :--- | :--- | :--- |
| **`config/`** | [fault_types.csv](file:///d:/Projects/FIA/config/fault_types.csv) (18 faults with `scope`) | `FIA - Fault List.xlsx` (reference) | `fault_manifest.csv`, `fault_manifest_test.csv`, `fault_types_test.csv` |
| **`src/core/`** | [g36_sequences.py](file:///d:/Projects/FIA/src/core/g36_sequences.py), [fault_library.py](file:///d:/Projects/FIA/src/core/fault_library.py), [hvac_controller.py](file:///d:/Projects/FIA/src/core/hvac_controller.py) | — | *(Minor note: `sat_sp_reset_fault` and `no_eco_clg_fault_2` in `fault_library.py` are legacy aliases)* |
| **`src/simulation/`** | [idf_modifier.py](file:///d:/Projects/FIA/src/simulation/idf_modifier.py), [generator_multi_archetype.py](file:///d:/Projects/FIA/src/simulation/generator_multi_archetype.py), [batch_runner_multi_archetype.py](file:///d:/Projects/FIA/src/simulation/batch_runner_multi_archetype.py), [generator_combined_transferability.py](file:///d:/Projects/FIA/src/simulation/generator_combined_transferability.py), [batch_runner_combined_transferability.py](file:///d:/Projects/FIA/src/simulation/batch_runner_combined_transferability.py) | [runner_single.py](file:///d:/Projects/FIA/src/simulation/runner_single.py), [runner_limited_test.py](file:///d:/Projects/FIA/src/simulation/runner_limited_test.py) | `data_generator.py`, `generator_seq.py`, `generator_parallel.py`, `runner_batch.py`, `generator_transferability_test.py` (20-feat), `batch_runner_transferability.py` (20-feat) |
| **`src/ml/`** | [surrogate_trainer_adaptive_conformal.py](file:///d:/Projects/FIA/src/ml/surrogate_trainer_adaptive_conformal.py), [evaluate_combined_transferability.py](file:///d:/Projects/FIA/src/ml/evaluate_combined_transferability.py), [generate_sample_size_sensitivity.py](file:///d:/Projects/FIA/src/ml/generate_sample_size_sensitivity.py) | — | `surrogate_trainer.py` (1-arch), `surrogate_trainer_multi_archetype.py` (20-feat det.), `surrogate_trainer_probabilistic.py` (quantile XGB), `evaluate_transferability.py` (20-feat), `analyze_transferability_details.py` (20-feat), `generate_robust_heatmaps.py` (20-feat) |
| **`src/analysis/` & `scripts/`** | [post_analysis.py](file:///d:/Projects/FIA/src/analysis/post_analysis.py), [weather_utils.py](file:///d:/Projects/FIA/src/analysis/weather_utils.py) | [baseline_diagnostics_plotter.py](file:///d:/Projects/FIA/src/analysis/baseline_diagnostics_plotter.py), [compounding_analysis.py](file:///d:/Projects/FIA/src/analysis/compounding_analysis.py), [verify_zone_faults.py](file:///d:/Projects/FIA/scripts/verify_zone_faults.py), [generate_zone_verification_plots.py](file:///d:/Projects/FIA/scripts/generate_zone_verification_plots.py) | `single_archetype_analysis.py`, `surrogate_diagnostics.py` (old 26-feat), `compare_surrogates.py` (Detr vs Quantile) |
| **`data/`** | [multi_archetype_outputs_final.csv](file:///d:/Projects/FIA/data/multi_archetype_outputs_final.csv) (11,790 runs), [transferability_combined_test_outputs.csv](file:///d:/Projects/FIA/data/transferability_combined_test_outputs.csv) (1,200 runs), [baseline_archetypes_manifest.csv](file:///d:/Projects/FIA/data/baseline_archetypes_manifest.csv), `data/manifests/*` | [limited_batch_results.csv](file:///d:/Projects/FIA/data/limited_batch_results.csv), `test_micro_batch_zone.csv` | `multi_archetype_outputs.csv`, `multi_archetype_outputs_3tier.csv`, `multi_architype_outputs_context_feat.csv`, `parallel_run_outputs.csv`, `test_*.csv`, `transferability_test_outputs_15arch.csv`, `data/run_1/`, `data/simulations_transferability/` |
| **`models/`** | [models/20261013_combined_srgts/](file:///d:/Projects/FIA/models/20261013_combined_srgts/) (36-feat ICP), `models/building/9_zones_API_fixed_V26-1.idf`, `models/building/*.epw`, `models/building/TestWeathers/*.epw`, `models/building/archetypes/arch_01..30.idf` & `trans_arch_01..12.idf` | `diag_ottawa_sized.idf`, `verify_arch_01..03.idf` | `models/20260913_detr_srgts/`, `models/20260913_prob_srgts/`, `models/surrogate_adaptive_conformal/` (20-feat), `models/surrogate_probabilistic/`, `models/surrogates/`, `models/building/OtherModels/`, `models/building/archetypes/test_arch_01..15.idf` |

---

## 4. Audit of `README.md`: Accuracy, Correctness & Comprehensiveness

A line-by-line cross-check of [README.md](file:///d:/Projects/FIA/README.md) against the actual codebase revealed several important discrepancies where the README lags behind the finalized 36-feature Inductive Conformal Prediction framework:

### 4.1 Critical Methodological & Factual Discrepancies in `README.md`
1. **Surrogate & Uncertainty Methodology Outdated (Lines 5, 35–42, 68–70, 341–394, 517–522):**
   - **Issue:** The README describes **Quantile Gradient Boosted Trees (`surrogate_trainer_probabilistic.py`)** minimizing pinball loss at $\alpha \in \{0.10, 0.50, 0.90\}$ with monotonic quantile crossing safeguards as the primary methodology, and only mentions `surrogate_trainer_adaptive_conformal.py` once in passing on line 333. Furthermore, Section "🧠 Probabilistic Surrogate Modeling Methodology" (line 348) states $\mathbf{X} \in \mathbb{R}^{20}$ instead of $\mathbf{X} \in \mathbb{R}^{36}$.
   - **Reality:** The finalized framework uses **Inductive Conformal Prediction (`surrogate_trainer_adaptive_conformal.py`)** over deterministic XGBoost regressors with a **3-way stratified split (60% Proper Train, 20% Calibration, 20% Holdout Test)**, **Magnitude-Proportional** and **Error-Dispersion ($\hat{\sigma}(\mathbf{X})$)** nonconformity scores, and 36 features (saving to `models/20261013_combined_srgts/`).
2. **Decoupled Simulation Matrix Counts Outdated (Lines 317–330):**
   - **Issue:** Section "3. Final Scale-Up Simulation Counts" claims the decoupled matrix is bounded to **9,700 total simulations** (30 baselines + 1,140 system singles + 5,980 system duals + 1,200 zone singles + 450 zone pairings + 900 combined = 324 or 323 runs/archetype).
   - **Reality:** In [src/simulation/generator_multi_archetype.py](file:///d:/Projects/FIA/src/simulation/generator_multi_archetype.py) (`generate_12k_simulation_matrix`) and verified by [tests/test_simulation_counts.py](file:///d:/Projects/FIA/tests/test_simulation_counts.py), the finalized 6-tier decoupled matrix has **11,790 total simulations** (**393 runs per archetype** across 30 archetypes: 30 Tier 0 Baselines + 750 Tier 1 Single System + 450 Tier 2 Single Zone + 2,160 Tier 3 Dual System + 1,200 Tier 4 Dual Zone + 7,200 Tier 5 System-Zone Interactions), stored in `data/multi_archetype_outputs_final.csv`.
3. **CLI Flags Documented for `runner_single.py` Do Not Exist in Code (Lines 399–426):**
   - **Issue:** Workflow 1 in `README.md` instructs the user to run:
     ```powershell
     .venv\Scripts\python.exe src/simulation/runner_single.py --epw CAN_ON_Toronto.716240_CWEC.epw
     .venv\Scripts\python.exe src/simulation/runner_single.py --fault stuck_damper --severity 0.50
     .venv\Scripts\python.exe src/simulation/runner_single.py --zone-fault stuck_vav_damper --faulty-zone CORE --severity 0.50
     ```
   - **Reality:** [src/simulation/runner_single.py](file:///d:/Projects/FIA/src/simulation/runner_single.py) does **not** use `argparse` at all—its `main()` function has hardcoded dictionaries (`faults_cfg = {}`, `zone_fault_cfg = {}`), though it exposes a Python function `run_single_simulation(...)`. Calling `runner_single.py` with `--fault` or `--zone-fault` from the command line will silently ignore those arguments and run the Ottawa fault-free baseline!
4. **Corrupted Markdown / Missing Text & Missing Command (Lines 253 & 545):**
   - **Line 253:** The Night Setback bullet is truncated mid-formula and merged into the Mechanical Cooling Lockout bullet:
     `Triggered when $\min(T_{\text{zone}}) < T_{\text{unocc,hsp}}      - **Mechanical Cooling Lockout...` (missing `($18.0^\circ\text{C}$) and latched until $\min(T_{\text{zone}}) \ge 20.0^\circ\text{C}$.` and a newline).
   - **Line 545:** Under Workflow 9 (Streamlit Dashboard), the code block opens with ```` ```powershell ```` and immediately says `*Access the application at http://localhost:8501.*` without the actual command (`streamlit run app.py`) or closing backticks!
5. **Weather Filename & Degree-Day Table Mismatch (Lines 30, 114–117):**
   - **Issue:** The README lists `ON_OTTAWA-INTL-ONT_716280_19.epw` in `models/building/`, whereas the file in `models/building/` is actually named `CAN_ON_Ottawa.716280_CWEC.epw` (`ON_OTTAWA-INTL-ONT_716280_19.epw` was moved to `models/building/OtherModels/`). Also, the table in `README.md` (lines 114–117) lists rounded fallback degree days, whereas `calculate_degree_days()` in `weather_utils.py` computes exact hourly means from the EPW files (e.g., Calgary `hdd18 = 5026.02`, Ottawa `hdd18 = 4554.02`, Toronto `hdd18 = 3899.48`, Vancouver `hdd18 = 3019.78` in `baseline_archetypes_manifest.csv`).
6. **`fixed_sat` Fault Description Discrepancy (Line 167):**
   - **Issue:** The table on line 167 says `fixed_sat` *"Enforces static SAT setpoint ($15^\circ\text{C}$ for $\le 0.50$, $12^\circ\text{C}$ for $> 0.50$)"* (which was the old step function `sat_sp_reset_fault`).
   - **Reality:** `hvac_controller.py` (line 502) calls `fixed_sat_sp_fault(severity)` in `fault_library.py` (lines 144–156), which performs **continuous linear interpolation** between $15.0^\circ\text{C}$ ($\text{severity}=0.0$) and $12.0^\circ\text{C}$ ($\text{severity}=1.0$): $\text{SAT}_{\text{sp}} = 15.0 - 3.0 \times \text{severity}$.
7. **Missing Out-of-Domain Transferability & Sample Size Sensitivity Workflows:**
   - The README does not document the 1,200-run out-of-domain transferability suite (`generator_combined_transferability.py`, `batch_runner_combined_transferability.py`, `evaluate_combined_transferability.py` across Montreal, Halifax, Saskatoon) or the sample size learning curve analysis (`generate_sample_size_sensitivity.py`).

---

## 5. Codebase Organization & Structural Review

### 5.1 What Is Well-Organized
- **Clean Separation of Concerns in `src/`:** Dividing `src/core/` (EnergyPlus runtime & G36/fault logic), `src/simulation/` (IDF parametric modifiers & multiprocessing runners), `src/ml/` (surrogate training & ICP calibration), and `src/analysis/` (KPI extraction & plotting) is modular and clean.
- **Process Isolation & Memory Safety:** EnergyPlus C-API state is not thread-safe and leaks memory if run repeatedly in a single process. Your use of `mp.Pool(maxtasksperchild=10)` with isolated worker directories and `safe_rmtree` cleanup in `generator_multi_archetype.py` is best practice.
- **Automated Test Suite (`tests/`):** The 5 test files cover geometry transformations, envelope R-value decoupling, simulation matrix counts (11,790 runs), probabilistic quantile safeguards, and ICP finite-sample math.

### 5.2 Non-Critical Organizational Issues to Address During Cleanup
None of these affect your completed results, but they are worth tidying up when you streamline the workspace:

1. **Default Paths in `surrogate_trainer_adaptive_conformal.py` (Lines 35–37):**
   - Currently, `DEFAULT_DATA_PATH` points to `'data/multi_archetype_outputs_3tier.csv'` (the older 4,820-run 20-feature dataset) and `DEFAULT_OUTPUT_DIR` points to `'models/surrogate_adaptive_conformal'`. When the final 11,790-run combined model was trained, `--data-path data/multi_archetype_outputs_final.csv --output-dir models/20261013_combined_srgts` was passed via CLI. Updating the default constants to `multi_archetype_outputs_final.csv` and `models/20261013_combined_srgts` (and fixing the print statement on line 280 that says `Active Features(20)` instead of `Active Features({len(active_features)})`) will prevent accidental runs on the old dataset.
   - Similarly, `test_three_way_partition_shapes_and_disjointness` in `tests/test_surrogate_adaptive_conformal.py` (line 111) tests `multi_archetype_outputs_3tier.csv` (4,820 rows, 20 features).
2. **CLI Support in `src/simulation/runner_single.py`:**
   - Adding `argparse` to `runner_single.py` (supporting `--epw`, `--idf`, `--fault`, `--severity`, `--zone-fault`, `--faulty-zone`, `--output-dir`) will make it match the README cheat sheet and make running single custom simulations for journal figures effortless.
3. **Dual-Fault Compounding Analysis (`src/analysis/compounding_analysis.py`):**
   - Currently defaults to `data/multi_archetype_outputs.csv` and only iterates over the 14 system-level `FAULT_COLS`. Furthermore, in `multi_archetype_outputs_final.csv`, single system faults (`tier1_single_*`) and dual system faults (`tier3_dual_*`) use `tier1_`/`tier3_` prefixes in `scenario_type` rather than `single_`/`dual_`, and Tier 1 is split into Slice A and Slice B across archetypes. When we generate custom heatmaps for the journal paper, we can either run `compounding_analysis.py` on `multi_archetype_outputs.csv` (where all 38 system singles were run on every archetype) or adapt the interpolator to aggregate across slices/surrogate predictions for the 30-fault combined space.
4. **Leftover Temporary Simulation Folders & Root `__pycache__`:**
   - `data/simulations_transferability/work_run_0040` through `work_run_0076` (~20 folders of raw EnergyPlus `.eso`, `.sql`, `.bnd` outputs) are still sitting inside `data/`.
   - `output/` contains temporary inspection folders (`output/baseline_current`, `output/baseline_staggered`, `output/temp_inspect_*`, `output/temp_test_timing`) and two misplaced test scripts (`output/test_aspect_ratio_sizing.py`, `output/test_manifest_stratification.py`).
   - Root `__pycache__/` contains `.pyc` files from deleted root-level scripts (`generate_dataset.cpython-314.pyc`, etc.).
   - `visualizations/` has two duplicate folders (`20260914_conf_srgts` and `20260914-conf_srgts`).
5. **Hardcoded EnergyPlus Path (`C:\EnergyPlusV26-1-0`) & Old Ottawa EPW Path:**
   - `runner_limited_test.py`, `generator_parallel.py`, `generator_seq.py`, `runner_batch.py`, and `idf_modifier.py` (`__main__`) reference `models/building/ON_OTTAWA-INTL-ONT_716280_19.epw`, which was moved to `models/building/OtherModels/` and replaced by `models/building/CAN_ON_Ottawa.716280_CWEC.epw`.
6. **Streamlit App (`app.py`):**
   - `app.py` is still wired to the Phase 1 single-archetype 14-feature deterministic models in `models/surrogates/`. (Not needed for the journal paper unless you plan to showcase the web app).

---

## 6. Readiness for Custom Journal Paper Visualizations

I now have a complete grasp of:
- How **EnergyPlus API callbacks** (`timestep_callback` and `hvac_iteration_callback`) interact with `g36_sequences.py` and `fault_library.py` at 15-minute timesteps.
- How **single simulations** (`runner_single.py`, `verify_zone_faults.py`, `baseline_diagnostics_plotter.py`) generate 15-minute `eplusout.csv` time-series logs for AHU temperatures (`OAT`, `MAT`, `RAT`, `SAT`, `SAT_SP`), airflow rates, zone air temperatures vs. G36 setpoints, central coils, and decoupled zone baseboards/fault gains.
- How **multi-archetype datasets** (`multi_archetype_outputs_final.csv`, `transferability_combined_test_outputs.csv`, `limited_batch_results.csv`) and **ICP surrogate models** (`models/20261013_combined_srgts/`) are structured and evaluated.

Whenever you are ready, let me know whether you would like to:
1. **Tidy up the codebase and update `README.md`** first, or
2. **Proceed directly to designing and generating custom figures** for your journal manuscript.
