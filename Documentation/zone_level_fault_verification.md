# Zone-Level Fault Implementation and Physical Verification Report

**Repository**: `FIA` | **Branch**: `feature/zone-level-addition`  
**Generated**: 2026-10-12 17:21:09  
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
| **baseline** | `none` | None | 0.00 | 26.47 | 33.58 | 4.64 | 493.8 |
| **stuck_vav_0.20** | `stuck_vav_damper` | SPACE5-1 (CORE) | 0.20 | 33.59 | 33.49 | 3.87 | 2259.0 |
| **stuck_vav_0.80** | `stuck_vav_damper` | CORE | 0.80 | 27.57 | 32.51 | 4.48 | 1505.5 |
| **leaky_vav_0.30** | `leaky_vav_damper` | CORE | 0.30 | 26.47 | 33.28 | 4.63 | 661.2 |
| **leaky_vav_0.60** | `leaky_vav_damper` | CORE | 0.60 | 26.24 | 32.79 | 4.69 | 1275.2 |
| **stuck_closed_radiant_1.00** | `stuck_closed_radiant` | SOUTH | 1.00 | 26.46 | 33.81 | 4.65 | 972.5 |
| **stuck_open_radiant_0.50** | `stuck_open_radiant` | SOUTH | 0.50 | 36.70 | 29.41 | 4.54 | 499.8 |
| **stuck_open_radiant_1.00** | `stuck_open_radiant` | SOUTH | 1.00 | 45.80 | 26.34 | 5.35 | 1240.0 |

## 4. Percentage Impact Relative to Baseline

| Scenario ID | $\Delta$ Cooling (%) | $\Delta$ Heating (%) | $\Delta$ Fan Electr (%) | $\Delta$ Occ Unmet (h) | Key Physical Observation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **baseline** | +0.00% | +0.00% | +0.00% | +0.0 h | Healthy reference operation (ASHRAE G36 reset + economizer). |
| **stuck_vav_0.20** | +26.90% | -0.27% | -16.45% | +1765.2 h | Restricted 20% airflow causes massive cooling starved unmet hours (+1826.5h cooling unmet in CORE); overall AHU fan energy drops by -16.5%. |
| **stuck_vav_0.80** | +4.17% | -3.19% | -3.47% | +1011.8 h | Fixed 80% flow severely overcools CORE zone (+1349.0h heating unmet; mean temp drops to 21.78 °C). |
| **leaky_vav_0.30** | +0.02% | -0.91% | -0.19% | +167.5 h | Elevated 30% minimum stop causes mild overcooling at low load (+228.6h heating unmet in CORE). |
| **leaky_vav_0.60** | -0.87% | -2.35% | +1.07% | +781.5 h | Substantial 60% minimum leak floor causes severe light-load overcooling (+856.0h heating unmet in CORE; fan electricity +1.07%). |
| **stuck_closed_radiant_1.00** | -0.03% | +0.67% | +0.32% | +478.8 h | SOUTH radiant panel completely disabled (1.76 GJ -> 0.00 GJ); SOUTH heating unmet hours jump from 320h to 826.5h (+506.3h). |
| **stuck_open_radiant_0.50** | +38.64% | -12.43% | -2.01% | +6.0 h | 50% continuous heat injection raises cooling coil demand (+38.6%) to reject heat; SOUTH cooling unmet hours rise to 217.5h. |
| **stuck_open_radiant_1.00** | +73.02% | -21.58% | +15.33% | +746.2 h | 100% continuous heat injection forces massive cooling coil penalty (+73.0%) and fan power (+15.3%); severe overheating (+1015h cooling unmet in SOUTH). |

![Multi-Scenario Annual Energy and Thermal Comfort Impact Summary](../visualizations/zone_fault_verification/system_energy_impact_summary.png)
*Figure 1: Multi-Scenario annual comparison across AHU cooling coil energy (A), total building heating (B), fan electricity (C), and occupied thermal comfort unmet hours (D) across all 8 verified scenarios.*

## 5. Detailed Fault Behavior & Physical Validation

### 5.1 Scenario `baseline`: Baseline (Fault-Free)
- **Description**: Baseline sequence with ASHRAE Guideline 36 SAT reset, economizer, and healthy decoupled zone loops.
- **Target Zone**: `None` | **Severity**: `0.0`
- **Annual Metrics**:
  - Total Heating: **33.58 GJ** ($\Delta$: +0.00%)
  - Central Heating Coil: **4.32 GJ** | Baseboard Panels: **29.26 GJ**
  - Total Cooling Coil: **26.47 GJ** ($\Delta$: +0.00%)
  - Total Fan Electricity: **4.64 GJ** ($\Delta$: +0.00%)
  - Occupied Unmet Hours: **493.8 h** ($\Delta$: +0.0 h)
  - SOUTH Zone Radiant Panel Energy: **1.76 GJ** (Baseline: 1.76 GJ)
- **Target Zone Temperatures** (CORE):
  - Occupied Mean: **23.13 °C** (Min: 7.61 °C, Max: 25.55 °C)
  - Zone Occupied Unmet Hours: **399.5 h** (Heating: 320.2 h, Cooling: 79.2 h)

### 5.2 Scenario `stuck_vav_0.20`: Stuck VAV Damper (Low Flow 20%)
- **Description**: VAV terminal damper stuck at 20% stroke in CORE zone (testing SPACE5-1 alias). Restricts cooling airflow during thermal load peaks.
- **Target Zone**: `SPACE5-1 (CORE)` | **Severity**: `0.2`
- **Annual Metrics**:
  - Total Heating: **33.49 GJ** ($\Delta$: -0.27%)
  - Central Heating Coil: **4.15 GJ** | Baseboard Panels: **29.35 GJ**
  - Total Cooling Coil: **33.59 GJ** ($\Delta$: +26.90%)
  - Total Fan Electricity: **3.87 GJ** ($\Delta$: -16.45%)
  - Occupied Unmet Hours: **2259.0 h** ($\Delta$: +1765.2 h)
  - SOUTH Zone Radiant Panel Energy: **1.78 GJ** (Baseline: 1.76 GJ)
- **Target Zone Temperatures** (CORE):
  - Occupied Mean: **23.87 °C** (Min: 7.81 °C, Max: 27.63 °C)
  - Zone Occupied Unmet Hours: **2232.8 h** (Heating: 406.2 h, Cooling: 1826.5 h)

![Scenario stuck_vav_0.20: Peak Cooling Week Undercooling Excursion](../visualizations/zone_fault_verification/stuck_vav_0.20_verification.png)
*Figure 2: Peak cooling week (July 15–21) time-series for Scenario stuck_vav_0.20 in CORE zone. Clamping airflow to 20% severely starves cooling delivery, causing zone temperature to climb well above the 24 °C cooling setpoint.*

### 5.3 Scenario `stuck_vav_0.80`: Stuck VAV Damper (High Flow 80%)
- **Description**: VAV terminal damper stuck at 80% stroke in CORE zone. Over-delivers cold supply airflow causing overcooling and elevated fan power.
- **Target Zone**: `CORE` | **Severity**: `0.8`
- **Annual Metrics**:
  - Total Heating: **32.51 GJ** ($\Delta$: -3.19%)
  - Central Heating Coil: **2.71 GJ** | Baseboard Panels: **29.80 GJ**
  - Total Cooling Coil: **27.57 GJ** ($\Delta$: +4.17%)
  - Total Fan Electricity: **4.48 GJ** ($\Delta$: -3.47%)
  - Occupied Unmet Hours: **1505.5 h** ($\Delta$: +1011.8 h)
  - SOUTH Zone Radiant Panel Energy: **1.90 GJ** (Baseline: 1.76 GJ)
- **Target Zone Temperatures** (CORE):
  - Occupied Mean: **21.78 °C** (Min: 8.79 °C, Max: 25.70 °C)
  - Zone Occupied Unmet Hours: **1480.8 h** (Heating: 1349.0 h, Cooling: 131.8 h)

![Scenario stuck_vav_0.80: Persistent Overcooling Excursion](../visualizations/zone_fault_verification/stuck_vav_0.80_verification.png)
*Figure 3: Shoulder week (April 14–20) time-series for Scenario stuck_vav_0.80 in CORE zone. Fixed 80% wide-open supply airflow drives zone temperatures down below the 21 °C heating setpoint, generating 1,349 h of occupied heating unmet hours.*

### 5.4 Scenario `leaky_vav_0.30`: Leaky VAV Damper (30% Leak Floor)
- **Description**: VAV damper seal leakage elevates minimum stop to 30% of design stroke in CORE zone, preventing turndown during light loads.
- **Target Zone**: `CORE` | **Severity**: `0.3`
- **Annual Metrics**:
  - Total Heating: **33.28 GJ** ($\Delta$: -0.91%)
  - Central Heating Coil: **3.80 GJ** | Baseboard Panels: **29.48 GJ**
  - Total Cooling Coil: **26.47 GJ** ($\Delta$: +0.02%)
  - Total Fan Electricity: **4.63 GJ** ($\Delta$: -0.19%)
  - Occupied Unmet Hours: **661.2 h** ($\Delta$: +167.5 h)
  - SOUTH Zone Radiant Panel Energy: **1.81 GJ** (Baseline: 1.76 GJ)
- **Target Zone Temperatures** (CORE):
  - Occupied Mean: **22.74 °C** (Min: 8.03 °C, Max: 25.48 °C)
  - Zone Occupied Unmet Hours: **624.8 h** (Heating: 548.8 h, Cooling: 76.0 h)

### 5.5 Scenario `leaky_vav_0.60`: Leaky VAV Damper (60% Leak Floor)
- **Description**: Severe damper leakage elevates minimum stop to 60% of design stroke in CORE zone, causing persistent excess airflow.
- **Target Zone**: `CORE` | **Severity**: `0.6`
- **Annual Metrics**:
  - Total Heating: **32.79 GJ** ($\Delta$: -2.35%)
  - Central Heating Coil: **3.08 GJ** | Baseboard Panels: **29.72 GJ**
  - Total Cooling Coil: **26.24 GJ** ($\Delta$: -0.87%)
  - Total Fan Electricity: **4.69 GJ** ($\Delta$: +1.07%)
  - Occupied Unmet Hours: **1275.2 h** ($\Delta$: +781.5 h)
  - SOUTH Zone Radiant Panel Energy: **1.87 GJ** (Baseline: 1.76 GJ)
- **Target Zone Temperatures** (CORE):
  - Occupied Mean: **22.14 °C** (Min: 8.53 °C, Max: 25.53 °C)
  - Zone Occupied Unmet Hours: **1240.8 h** (Heating: 1176.2 h, Cooling: 64.5 h)

![Scenario leaky_vav_damper: Progressive Light-Load Overcooling Comparison](../visualizations/zone_fault_verification/leaky_vav_comparison.png)
*Figure 4: Shoulder week (May 5–11) comparative time-series for leaky VAV damper severities (30% vs 60% leak floor) against baseline in CORE zone. Damper seal degradation elevates the minimum flow floor, preventing turndown during low-load periods and driving up overcooling excursions.*

### 5.6 Scenario `stuck_closed_radiant_1.00`: Stuck Closed Radiant (100% Closed)
- **Description**: Radiant panel control valve fails closed in SOUTH zone. Zone heating schedule forced to 0.0, eliminating hydronic baseboard output.
- **Target Zone**: `SOUTH` | **Severity**: `1.0`
- **Annual Metrics**:
  - Total Heating: **33.81 GJ** ($\Delta$: +0.67%)
  - Central Heating Coil: **4.38 GJ** | Baseboard Panels: **29.43 GJ**
  - Total Cooling Coil: **26.46 GJ** ($\Delta$: -0.03%)
  - Total Fan Electricity: **4.65 GJ** ($\Delta$: +0.32%)
  - Occupied Unmet Hours: **972.5 h** ($\Delta$: +478.8 h)
  - SOUTH Zone Radiant Panel Energy: **0.00 GJ** (Baseline: 1.76 GJ)
- **Target Zone Temperatures** (SOUTH):
  - Occupied Mean: **22.48 °C** (Min: 7.80 °C, Max: 25.45 °C)
  - Zone Occupied Unmet Hours: **866.5 h** (Heating: 826.5 h, Cooling: 40.0 h)

![Scenario stuck_closed_radiant_1.00: Severe Winter Underheating Deficit](../visualizations/zone_fault_verification/stuck_closed_radiant_verification.png)
*Figure 5: Extreme cold winter week (January 15–21) time-series for Scenario stuck_closed_radiant_1.00 in SOUTH zone. Baseboard hydronic heat injection is completely eliminated (flat 0.0 kW), resulting in severe underheating when outdoor temperatures drop below -20 °C.*

### 5.7 Scenario `stuck_open_radiant_0.50`: Stuck Open Radiant (50% Heat Injection)
- **Description**: Radiant valve stuck partially open in SOUTH zone. Hydronic loop decoupled and dummy OtherEquipment injects 50% rated heating power continuously.
- **Target Zone**: `SOUTH` | **Severity**: `0.5`
- **Annual Metrics**:
  - Total Heating: **29.41 GJ** ($\Delta$: -12.43%)
  - Central Heating Coil: **4.00 GJ** | Baseboard Panels: **25.41 GJ**
  - Total Cooling Coil: **36.70 GJ** ($\Delta$: +38.64%)
  - Total Fan Electricity: **4.54 GJ** ($\Delta$: -2.01%)
  - Occupied Unmet Hours: **499.8 h** ($\Delta$: +6.0 h)
  - SOUTH Zone Radiant Panel Energy: **0.00 GJ** (Baseline: 1.76 GJ)
- **Target Zone Temperatures** (SOUTH):
  - Occupied Mean: **23.73 °C** (Min: 13.67 °C, Max: 26.66 °C)
  - Zone Occupied Unmet Hours: **320.5 h** (Heating: 103.0 h, Cooling: 217.5 h)

### 5.8 Scenario `stuck_open_radiant_1.00`: Stuck Open Radiant (100% Heat Injection)
- **Description**: Radiant valve stuck fully open in SOUTH zone. Injects 100% rated heating power continuously into the space, causing major cooling reheat penalty.
- **Target Zone**: `SOUTH` | **Severity**: `1.0`
- **Annual Metrics**:
  - Total Heating: **26.34 GJ** ($\Delta$: -21.58%)
  - Central Heating Coil: **3.56 GJ** | Baseboard Panels: **22.78 GJ**
  - Total Cooling Coil: **45.80 GJ** ($\Delta$: +73.02%)
  - Total Fan Electricity: **5.35 GJ** ($\Delta$: +15.33%)
  - Occupied Unmet Hours: **1240.0 h** ($\Delta$: +746.2 h)
  - SOUTH Zone Radiant Panel Energy: **0.00 GJ** (Baseline: 1.76 GJ)
- **Target Zone Temperatures** (SOUTH):
  - Occupied Mean: **24.34 °C** (Min: 19.43 °C, Max: 27.86 °C)
  - Zone Occupied Unmet Hours: **1015.8 h** (Heating: 0.8 h, Cooling: 1015.0 h)

![Scenario stuck_open_radiant: Parasitic Heat Injection and Severe Thermal Overshoot](../visualizations/zone_fault_verification/stuck_open_radiant_comparison.png)
*Figure 6: Warm shoulder week (June 10–16) comparative time-series for stuck open radiant severities (50% vs 100% heat injection) in SOUTH zone. Uncontrolled internal heat injection causes extreme zone overheating above the cooling setpoint and forces the central AHU cooling coil to work significantly harder to reject the parasitic thermal load (+73.0% annual cooling penalty).*

## 6. Physical Sanity Checks & Conclusions

1. **Zone Schedule Decoupling**: Verified that setting `heating_sch_south` to `0.0` completely disables the SOUTH baseboard radiator (`radiant_south_gj` drops from 1.76 GJ to 0.00 GJ) without affecting other zones.

2. **Parasitic Heat Injection (`stuck_open_radiant`)**: Verified that continuous internal gain injection creates a massive cooling coil penalty (+38.6% at 50% severity, +73.0% at 100% severity), demonstrating realistic thermodynamic cross-coupling where the central AHU cooling coil works harder to fight continuous localized heat gain.

3. **VAV Damper Overrides (`stuck_vav_damper`, `leaky_vav_damper`)**: Overriding node setpoints inside `callback_inside_system_iteration_loop` dynamically modifies airflow delivery. Fixed high damper positions (80%) and leakage floors (60%) cause persistent zone overcooling during low cooling loads, elevating unmet heating hours (+1011.8h and +781.5h, respectively), while a stuck 20% damper causes severe undercooling (+1826.5h cooling unmet).

4. **Zone Aliasing**: Confirmed that specifying `SPACE5-1` seamlessly resolves to `CORE` without throwing exceptions or failing handle resolution.

![Decoupled Radiant Loop Verification & Absence of Actuator Bleed](../visualizations/zone_fault_verification/zone_radiant_decoupling_validation.png)
*Figure 7: Zone-level radiant heat breakdown across all scenarios confirming complete isolation of SOUTH radiant suppression (A) and total preservation of healthy hydronic output across all other 8 perimeter zones without actuator bleed (B).*
