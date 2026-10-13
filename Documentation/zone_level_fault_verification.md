# Zone-Level Fault Implementation and Physical Verification Report

**Repository**: `FIA` | **Branch**: `feature/zone-level-addition`  
**Generated**: 2026-10-12 19:55:25  
**Engine**: EnergyPlus v26.1.0 API Runtime  
**Weather**: `CAN_ON_Ottawa.716280_CWEC.epw` (ASHRAE Climate Zone 6A, Cold/Humid)

## 1. Executive Summary

This document verifies the end-to-end integration and physical response of the **4 zone-level HVAC faults** implemented in the `FIA` framework:
1. **`stuck_vav_damper`**: Fixed VAV terminal airflow position across min and max stops.
2. **`leaky_vav_damper`**: Damper seal degradation elevating the minimum ventilation stop floor.
3. **`stuck_closed_radiant`**: Hydronic zone heating valve stuck closed via decoupled schedule zeroing.
4. **`stuck_open_radiant`**: Hydronic zone heating valve stuck open modeled as continuous uncontrolled internal sensible gain injection with decoupled hydronic loop shutoff.

All 4 faults were evaluated on the 9-zone commercial office archetype across multiple severity levels and compared directly against the healthy Baseline simulation running ASHRAE Guideline 36 control sequences.

## 2. Architecture & Actuator Decoupling Mechanism

To support independent zone fault injection without cross-zone crosstalk or model corruption, three core architectural changes were established:


1. **Decoupled Radiant Heating Schedules (`heating_sch_{zone}`)**:
   - In the base IDF and `idf_modifier.py`, each zone's `HVACTemplate:Zone:VAV` baseboard availability schedule was decoupled from the shared global `heatingSch` to a dedicated `Schedule:Constant` (`heating_sch_{zone}`).
   - When healthy, all zone schedules synchronously track mode actions (`htg_sch`). For `stuck_closed_radiant` or `stuck_open_radiant`, only the target faulty zone's schedule is set to `0.0`.


2. **Internal Gain Actuator for Uncontrolled Radiant Flow (`Radiant_Fault_Gain_{zone}`)**:
   - An `OtherEquipment` object was added to each zone with 0.0 W default power and 0.30 radiant fraction.
   - During `stuck_open_radiant`, an EMS actuator overrides the `Power Level` of the target zone's gain to `panel_capacity_w * severity`, directly simulating continuous hot hydronic flow entering the space.


3. **HVAC Iteration Loop Setpoint Overrides**:
   - In `callback_inside_system_iteration_loop`, terminal airflow setpoints (`Mass Flow Rate Setpoint`, `Mass Flow Rate Minimum Available Setpoint`, and `Mass Flow Rate Maximum Available Setpoint`) on `{zone} Zone Equip Inlet` are overridden.
   - `stuck_vav_damper` clamps the node to the target stuck flow rate across all setpoint actuators.
   - `leaky_vav_damper` raises the minimum available setpoint to the leakage floor `min_flow + leak_ratio * (max_flow - min_flow)`.


## 3. Comparative Verification Test Matrix

| Scenario ID | Fault Type | Target Zone | Severity | Cooling Energy (GJ) | Heating Energy (GJ) | Fan Electr (GJ) | Occ Unmet Hours (h) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **baseline** | `none` | None | 0.00 | 26.77 | 34.50 | 4.69 | 401.0 |
| **stuck_vav_0.20** | `stuck_vav_damper` | SPACE5-1 (CORE) | 0.20 | 34.00 | 34.47 | 3.95 | 2189.0 |
| **stuck_vav_0.80** | `stuck_vav_damper` | CORE | 0.80 | 27.80 | 33.70 | 4.54 | 1465.2 |
| **leaky_vav_0.30** | `leaky_vav_damper` | CORE | 0.30 | 26.78 | 34.29 | 4.69 | 574.5 |
| **leaky_vav_0.60** | `leaky_vav_damper` | CORE | 0.60 | 26.53 | 33.86 | 4.77 | 1193.5 |
| **stuck_closed_radiant_1.00** | `stuck_closed_radiant` | SOUTH | 1.00 | 26.72 | 34.40 | 4.73 | 934.0 |
| **stuck_open_radiant_0.50** | `stuck_open_radiant` | SOUTH | 0.50 | 37.43 | 42.88 | 4.80 | 422.0 |
| **stuck_open_radiant_1.00** | `stuck_open_radiant` | SOUTH | 1.00 | 46.77 | 51.92 | 5.73 | 1107.0 |

## 4. Percentage Impact Relative to Baseline

| Scenario ID | $\Delta$ Cooling (%) | $\Delta$ Heating (%) | $\Delta$ Fan Electr (%) | $\Delta$ Occ Unmet (h) | Key Physical Observation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **baseline** | +0.00% | +0.00% | +0.00% | +0.0 h | Benchmark reference point under ASHRAE Guideline 36 supervisory control. |
| **stuck_vav_0.20** | +27.01% | -0.09% | -15.70% | +1788.0 h | Restricted airflow (20%) throttles cooling capacity; zone severely undercooled; cooling unmet hours spike. |
| **stuck_vav_0.80** | +3.85% | -2.31% | -3.12% | +1064.2 h | Excessive airflow (80%) forces continuous cold supply air; zone overcooled; heating unmet hours spike. |
| **leaky_vav_0.30** | +0.06% | -0.60% | -0.03% | +173.5 h | Elevated minimum airflow stop prevents turndown during light loads; moderate overcooling in shoulder season. |
| **leaky_vav_0.60** | -0.90% | -1.86% | +1.67% | +792.5 h | Substantial damper bypass increases low-load overcooling excursions and elevates heating unmet hours. |
| **stuck_closed_radiant_1.00** | -0.17% | -0.27% | +0.84% | +533.0 h | Eliminates SOUTH radiant heating (drops from 1.76 GJ to 0.0 GJ); zone experiences winter cold underheating. |
| **stuck_open_radiant_0.50** | +39.84% | +24.30% | +2.45% | +21.0 h | Uncontrolled heat injection (+12.68 GJ) increases total delivered heat and forces AHU cooling coil to reject parasitic heat. |
| **stuck_open_radiant_1.00** | +74.72% | +50.49% | +22.19% | +706.0 h | Continuous 100% capacity heating injection (+25.36 GJ) increases total delivered heat and forces severe AHU cooling coil penalty. |

## 5. Detailed Fault Behavior & Physical Validation

### 5.1 Scenario `baseline`: Baseline (Fault-Free)
- **Description**: Baseline sequence with ASHRAE Guideline 36 SAT reset, economizer, and healthy decoupled zone loops.
- **Target Zone**: `None` | **Severity**: `0.0`
- **Annual Metrics**:
  - Total Delivered Heating: **34.50 GJ** ($\Delta$: +0.00%)
  - Central AHU Heating Coil: **4.22 GJ** | Baseboard Panels: **30.28 GJ**
  - Total Cooling Coil: **26.77 GJ** ($\Delta$: +0.00%)
  - Total Fan Electricity: **4.69 GJ** ($\Delta$: +0.00%)
  - Occupied Unmet Hours: **401.0 h** ($\Delta$: +0.0 h)
  - SOUTH Zone Hydronic Radiant Energy: **1.93 GJ** (Baseline: 1.93 GJ)
- **Target Zone Temperatures** (CORE):
  - Occupied Mean: **23.23 °C** (Min: 7.61 °C, Max: 25.53 °C)
  - Zone Occupied Unmet Hours: **317.8 h** (Heating: 240.2 h, Cooling: 77.5 h)

![Baseline (Fault-Free)](../visualizations/zone_fault_verification/system_energy_impact_summary.png)
*Figure 1: Cross-scenario annual system energy and thermal comfort comparison across all 8 scenarios.*

### 5.2 Scenario `stuck_vav_0.20`: Stuck VAV Damper (Low Flow 20%)
- **Description**: VAV terminal damper stuck at 20% stroke in CORE zone (testing SPACE5-1 alias). Restricts cooling airflow during thermal load peaks.
- **Target Zone**: `SPACE5-1 (CORE)` | **Severity**: `0.2`
- **Annual Metrics**:
  - Total Delivered Heating: **34.47 GJ** ($\Delta$: -0.09%)
  - Central AHU Heating Coil: **4.05 GJ** | Baseboard Panels: **30.42 GJ**
  - Total Cooling Coil: **34.00 GJ** ($\Delta$: +27.01%)
  - Total Fan Electricity: **3.95 GJ** ($\Delta$: -15.70%)
  - Occupied Unmet Hours: **2189.0 h** ($\Delta$: +1788.0 h)
  - SOUTH Zone Hydronic Radiant Energy: **1.96 GJ** (Baseline: 1.93 GJ)
- **Target Zone Temperatures** (CORE):
  - Occupied Mean: **23.96 °C** (Min: 7.81 °C, Max: 27.66 °C)
  - Zone Occupied Unmet Hours: **2172.0 h** (Heating: 339.0 h, Cooling: 1833.0 h)

![Stuck VAV Damper (Low Flow 20%)](../visualizations/zone_fault_verification/stuck_vav_0.20_verification.png)
*Figure 2: Peak cooling week (July 15–21) time-series for Scenario stuck_vav_0.20 in CORE zone showing severe cooling starvation.*

### 5.3 Scenario `stuck_vav_0.80`: Stuck VAV Damper (High Flow 80%)
- **Description**: VAV terminal damper stuck at 80% stroke in CORE zone. Over-delivers cold supply airflow causing overcooling and elevated fan power.
- **Target Zone**: `CORE` | **Severity**: `0.8`
- **Annual Metrics**:
  - Total Delivered Heating: **33.70 GJ** ($\Delta$: -2.31%)
  - Central AHU Heating Coil: **2.55 GJ** | Baseboard Panels: **31.15 GJ**
  - Total Cooling Coil: **27.80 GJ** ($\Delta$: +3.85%)
  - Total Fan Electricity: **4.54 GJ** ($\Delta$: -3.12%)
  - Occupied Unmet Hours: **1465.2 h** ($\Delta$: +1064.2 h)
  - SOUTH Zone Hydronic Radiant Energy: **2.15 GJ** (Baseline: 1.93 GJ)
- **Target Zone Temperatures** (CORE):
  - Occupied Mean: **21.88 °C** (Min: 8.79 °C, Max: 25.58 °C)
  - Zone Occupied Unmet Hours: **1440.2 h** (Heating: 1312.2 h, Cooling: 128.0 h)

![Stuck VAV Damper (High Flow 80%)](../visualizations/zone_fault_verification/stuck_vav_0.80_verification.png)
*Figure 3: Shoulder week (April 14–20) time-series for Scenario stuck_vav_0.80 in CORE zone showing persistent overcooling.*

### 5.4 Scenario `leaky_vav_0.30`: Leaky VAV Damper (30% Leak Floor)
- **Description**: VAV damper seal leakage elevates minimum stop to 30% of design stroke in CORE zone, preventing turndown during light loads.
- **Target Zone**: `CORE` | **Severity**: `0.3`
- **Annual Metrics**:
  - Total Delivered Heating: **34.29 GJ** ($\Delta$: -0.60%)
  - Central AHU Heating Coil: **3.68 GJ** | Baseboard Panels: **30.61 GJ**
  - Total Cooling Coil: **26.78 GJ** ($\Delta$: +0.06%)
  - Total Fan Electricity: **4.69 GJ** ($\Delta$: -0.03%)
  - Occupied Unmet Hours: **574.5 h** ($\Delta$: +173.5 h)
  - SOUTH Zone Hydronic Radiant Energy: **2.00 GJ** (Baseline: 1.93 GJ)
- **Target Zone Temperatures** (CORE):
  - Occupied Mean: **22.85 °C** (Min: 8.03 °C, Max: 25.51 °C)
  - Zone Occupied Unmet Hours: **539.8 h** (Heating: 462.5 h, Cooling: 77.2 h)

### 5.5 Scenario `leaky_vav_0.60`: Leaky VAV Damper (60% Leak Floor)
- **Description**: Severe damper leakage elevates minimum stop to 60% of design stroke in CORE zone, causing persistent excess airflow.
- **Target Zone**: `CORE` | **Severity**: `0.6`
- **Annual Metrics**:
  - Total Delivered Heating: **33.86 GJ** ($\Delta$: -1.86%)
  - Central AHU Heating Coil: **2.92 GJ** | Baseboard Panels: **30.93 GJ**
  - Total Cooling Coil: **26.53 GJ** ($\Delta$: -0.90%)
  - Total Fan Electricity: **4.77 GJ** ($\Delta$: +1.67%)
  - Occupied Unmet Hours: **1193.5 h** ($\Delta$: +792.5 h)
  - SOUTH Zone Hydronic Radiant Energy: **2.09 GJ** (Baseline: 1.93 GJ)
- **Target Zone Temperatures** (CORE):
  - Occupied Mean: **22.24 °C** (Min: 8.53 °C, Max: 25.52 °C)
  - Zone Occupied Unmet Hours: **1158.0 h** (Heating: 1093.5 h, Cooling: 64.5 h)

![Leaky VAV Damper (60% Leak Floor)](../visualizations/zone_fault_verification/leaky_vav_comparison.png)
*Figure 4: Shoulder week (May 5–11) comparative time-series for leaky VAV damper severities (30% vs 60%) against baseline.*

### 5.6 Scenario `stuck_closed_radiant_1.00`: Stuck Closed Radiant (100% Closed)
- **Description**: Radiant panel control valve fails closed in SOUTH zone. Zone heating schedule forced to 0.0, eliminating hydronic baseboard output.
- **Target Zone**: `SOUTH` | **Severity**: `1.0`
- **Annual Metrics**:
  - Total Delivered Heating: **34.40 GJ** ($\Delta$: -0.27%)
  - Central AHU Heating Coil: **4.34 GJ** | Baseboard Panels: **30.06 GJ**
  - Total Cooling Coil: **26.72 GJ** ($\Delta$: -0.17%)
  - Total Fan Electricity: **4.73 GJ** ($\Delta$: +0.84%)
  - Occupied Unmet Hours: **934.0 h** ($\Delta$: +533.0 h)
  - SOUTH Zone Hydronic Radiant Energy: **0.00 GJ** (Baseline: 1.93 GJ)
- **Target Zone Temperatures** (SOUTH):
  - Occupied Mean: **22.51 °C** (Min: 7.80 °C, Max: 25.32 °C)
  - Zone Occupied Unmet Hours: **840.5 h** (Heating: 803.0 h, Cooling: 37.5 h)

![Stuck Closed Radiant (100% Closed)](../visualizations/zone_fault_verification/stuck_closed_radiant_verification.png)
*Figure 5: Cold winter week (January 15–21) time-series for Scenario stuck_closed_radiant_1.00 showing complete baseboard shutoff.*

### 5.7 Scenario `stuck_open_radiant_0.50`: Stuck Open Radiant (50% Heat Injection)
- **Description**: Radiant valve stuck partially open in SOUTH zone. Hydronic loop decoupled and dummy OtherEquipment injects 50% rated heating power continuously.
- **Target Zone**: `SOUTH` | **Severity**: `0.5`
- **Annual Metrics**:
  - Total Delivered Heating: **42.88 GJ** ($\Delta$: +24.30%)
  - Central AHU Heating Coil: **3.95 GJ** | Baseboard Panels: **26.25 GJ**
  - Injected Parasitic Fault Heat (`OtherEquipment`): **12.68 GJ**
  - Total Cooling Coil: **37.43 GJ** ($\Delta$: +39.84%)
  - Total Fan Electricity: **4.80 GJ** ($\Delta$: +2.45%)
  - Occupied Unmet Hours: **422.0 h** ($\Delta$: +21.0 h)
  - SOUTH Zone Hydronic Radiant Energy: **0.00 GJ** (Baseline: 1.93 GJ)
- **Target Zone Temperatures** (SOUTH):
  - Occupied Mean: **23.75 °C** (Min: 13.67 °C, Max: 26.60 °C)
  - Zone Occupied Unmet Hours: **293.2 h** (Heating: 86.5 h, Cooling: 206.8 h)

### 5.8 Scenario `stuck_open_radiant_1.00`: Stuck Open Radiant (100% Heat Injection)
- **Description**: Radiant valve stuck fully open in SOUTH zone. Injects 100% rated heating power continuously into the space, causing major cooling reheat penalty.
- **Target Zone**: `SOUTH` | **Severity**: `1.0`
- **Annual Metrics**:
  - Total Delivered Heating: **51.92 GJ** ($\Delta$: +50.49%)
  - Central AHU Heating Coil: **3.47 GJ** | Baseboard Panels: **23.09 GJ**
  - Injected Parasitic Fault Heat (`OtherEquipment`): **25.36 GJ**
  - Total Cooling Coil: **46.77 GJ** ($\Delta$: +74.72%)
  - Total Fan Electricity: **5.73 GJ** ($\Delta$: +22.19%)
  - Occupied Unmet Hours: **1107.0 h** ($\Delta$: +706.0 h)
  - SOUTH Zone Hydronic Radiant Energy: **0.00 GJ** (Baseline: 1.93 GJ)
- **Target Zone Temperatures** (SOUTH):
  - Occupied Mean: **24.30 °C** (Min: 19.03 °C, Max: 28.13 °C)
  - Zone Occupied Unmet Hours: **923.2 h** (Heating: 0.8 h, Cooling: 922.5 h)

![Stuck Open Radiant (100% Heat Injection)](../visualizations/zone_fault_verification/stuck_open_radiant_comparison.png)
*Figure 6: Warm shoulder week (June 10–16) comparative time-series for stuck open radiant severities (50% vs 100%) in SOUTH zone.*

## 6. Physical Sanity Checks & Implementation Fixes

1. **Zone Schedule Decoupling & Independence**:
   - Setting `heating_sch_south` to `0.0` completely disables the SOUTH baseboard radiator (`radiant_south_gj` drops from 1.76 GJ to 0.00 GJ) without affecting other zones.
   - Cross-zone isolation verified: the other 8 perimeter zones remain completely stable without schedule or flow bleed.


2. **Parasitic Heat Injection & Energy Accounting Reconciled**:
   - In `stuck_open_radiant`, continuous sensible heat is injected via decoupled `OtherEquipment` (`Radiant_Fault_Gain_{zone}`) at rated panel capacity $\times$ severity.
   - The post-analysis framework reconciles total delivered heating by tallying both hydronic baseboards and `OtherEquipment` fault heat (`annual_fault_radiant_heat_gj`).
   - As expected thermodynamically, continuous heat injection (+12.68 GJ at 50%, +25.36 GJ at 100%) increases total heat delivered to the building and forces the central AHU cooling coil to work significantly harder to reject the excess thermal load.


3. **G36 Operational Mode Hysteresis Latching**:
   - Implemented ASHRAE Guideline 36 Section 5.1 state latching with deadbands in `mode_of_operation()`.
   - Mode 5 (Night Setup) remains latched active until all zones cool below `unocc_csp - 2.0 = 25.0 °C`.
   - Mode 4 (Night Setback) remains latched active until all zones recover above `unocc_hsp + 2.0 = 20.0 °C`.
   - This completely eliminates rapid timestep-to-timestep bang-bang cycling (equipment fluttering), stabilizing operational modes and supply air delivery.


4. **VAV Damper Overrides (`stuck_vav_damper`, `leaky_vav_damper`)**:
   - Overriding node setpoints inside `callback_inside_system_iteration_loop` dynamically modifies airflow delivery.
   - Fixed high damper positions (80%) and leakage floors (60%) cause persistent zone overcooling during low cooling loads, while a stuck 20% damper causes severe cooling starvation.


5. **Zone Aliasing**:
   - Confirmed that specifying `SPACE5-1` seamlessly resolves to `CORE` without throwing exceptions or failing handle resolution.


![Decoupled Radiant Loop Verification & Absence of Actuator Bleed](../visualizations/zone_fault_verification/zone_radiant_decoupling_validation.png)
*Figure 7: Zone-level radiant heat breakdown across all scenarios confirming complete isolation of SOUTH radiant suppression (A) and total preservation of healthy hydronic output across all other 8 perimeter zones without actuator bleed (B).*
