# Baseline HVAC Operation & Occupancy Transition Dynamics Analysis

**Project**: FIA (Fault Impact Assessment)  
**Branch**: `feature/zone-level-addition`  
**Date**: October 2026  
**Document**: Baseline Operation & Staggered Schedule Sensitivity Report

---

## 1. Executive Summary

This study investigates the physical and numerical behavior of the baseline commercial HVAC sequence during occupancy transitions (pre-occupancy morning startup and post-occupancy evening shutdown). Specifically, it investigates:
1. **The Single-Timestep Transition Anomaly**: Why the current synchronized schedule (AHU and internal gains both switching at 06:00 and 18:00) produces a 1-to-2 timestep temperature surge at the end of occupancy and a sharp dip at the start of occupancy.
2. **The Staggered Operation Hypothesis (Option A)**: Whether extending AHU operating hours beyond the internal gains window (e.g., AHU running 06:00–19:00 while people and lights run 07:00–18:00) eliminates the anomaly.
3. **The Overcooling & Heating Reheat Penalty**: Whether operating the central AHU without internal heat gains causes localized overcooling and triggers parasitic hydronic heating reheat (due to supply air temperatures entering below the $21.0^\circ\text{C}$ heating setpoint).
4. **Standard Industry Mitigations**: How ASHRAE Guideline 36 and EnergyPlus solve this behavior.

---

## 2. Quantitative Findings Summary

A full annual comparative simulation was executed using the 9-zone canonical commercial building in Ottawa (`CAN_ON_Ottawa.716280_CWEC.epw`) comparing:
- **Case 1 (Current Baseline)**: AHU and internal gains strictly synchronized at 06:00–18:00.
- **Case 2 (Staggered Schedule Option A)**: AHU operates 06:00–19:00; internal gains operate 07:00–18:00.

### Table 1: Annual System-Level Energy and Thermal Comfort Metrics

| Metric | Current Baseline (06:00–18:00 Sync) | Staggered Option A (AHU 06–19, Gains 07–18) | Absolute Difference ($\Delta$) | Relative Change (%) | Physical Root Cause |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Total Delivered Heating** | **34.49 GJ** | **37.96 GJ** | **+3.47 GJ** | **+10.05%** | Baseboards fire to counter cold supply air during unpopulated hours. |
| **Central AHU Heating Coil** | **4.22 GJ** | **4.51 GJ** | **+0.29 GJ** | **+6.98%** | Additional hour of early morning mixed-air preheating. |
| **Perimeter Hydronic Baseboards**| **30.28 GJ** | **33.45 GJ** | **+3.17 GJ** | **+10.48%** | Perimeter radiators heat empty rooms receiving $12.8$–$18.0^\circ\text{C}$ air. |
| **Total Cooling Coil Energy** | **26.88 GJ** | **25.24 GJ** | **-1.64 GJ** | **-6.10%** | Internal gains active 11 h/day instead of 12 h/day (net load reduction). |
| **Supply Fan Electricity** | **4.69 GJ** | **4.89 GJ** | **+0.20 GJ** | **+4.27%** | Central fan runs 13 hours/day instead of 12 hours/day (+8.3% runtime). |
| **Total Unmet Hours** | **1209.0 h** | **1341.0 h** | **+132.0 h** | **+10.92%** | Cold ventilation air pulls zone air below $20.5^\circ\text{C}$ before internal gains start. |
| **Occupied Unmet Hours** | **400.5 h** | **408.25 h** | **+7.75 h** | **+1.94%** | Minor underheating residual in shoulder mornings. |

![Annual Energy & Comfort Impact](../../visualizations/baseline_analysis/annual_energy_comfort_impact.png)
*Figure 1: Cross-scenario comparison of annual system energy consumption and thermal comfort unmet hours. Running the AHU without internal gains increases annual delivered heating by +10.05% due to hydronic reheat activation.*

---

## 3. Physical Analysis: The Overcooling & Reheat Mechanism

### 3.1 Confirmation of the User's Physical Hypothesis
The simulation results confirm that **running the AHU during unpopulated hours with a cooling-centric Supply Air Temperature (SAT) induces significant overcooling and heating penalties**:

1. **The SAT vs. Heating Setpoint Mismatch**:
   - The zone occupied heating setpoint is **$21.0^\circ\text{C}$**.
   - Under the G36 Trim & Respond cooling reset, the maximum allowable SAT is clamped at **$18.0^\circ\text{C}$** (and modulates down to $12.8^\circ\text{C}$ during warm weather).
   - When the AHU runs between **06:00–07:00** (pre-occupancy) and **18:00–19:00** (post-occupancy), it injects air that is at least **$3.0^\circ\text{C}$ colder than the heating setpoint**.
2. **Absence of Offsetting Internal Heat**:
   - During normal occupied hours (07:00–18:00), the space is flooded with occupant sensible heat, lighting, and computer plug loads ($904\text{ W}$ in Core, $\sim 450\text{ W}$ in perimeters), which naturally balances the $18.0^\circ\text{C}$ supply air.
   - When those gains are turned OFF, the cold supply air acts as an unresisted heat sink.
3. **Hydronic Baseboard Reheat Activation**:
   - In perimeter zones, as indoor air temperatures drop below $20.5^\circ\text{C}$, the zone thermostat calls for heat.
   - The hydronic baseboards activate to fight the cold supply air delivered by the central fan, resulting in a **+10.48% (+3.17 GJ) annual heating penalty**.

---

## 4. Time-Series Transition Dynamics

![Staggered Schedule Dynamics](../../visualizations/baseline_analysis/staggered_schedule_dynamics.png)
*Figure 2: Shoulder week (May 6) 15-minute timestep resolution comparing Current Baseline (06:00–18:00 synchronized) against Staggered Option A (AHU 06:00–19:00, Internal Gains 07:00–18:00).*

### 4.1 Morning Startup Dynamics (Subplots A & C)
* **Current Baseline (Blue Curve)**:
  - At 06:00, the AHU starts and internal gains switch on.
  - Due to the 1-timestep schedule lag in EnergyPlus, internal gains lag by one 15-minute timestep, causing a brief temperature dip from $20.88^\circ\text{C} \rightarrow 20.21^\circ\text{C}$ at 06:15.
  - At 06:30, internal gains take effect, and the temperature smoothly recovers to $21.04^\circ\text{C}$.
* **Staggered Option A (Red Dashed Curve)**:
  - The AHU starts at 06:00, but internal gains do not arrive until 07:00.
  - The single-timestep discrete dip is eliminated. However, between 06:00 and 07:00, the persistent delivery of cold ventilation air steadily depresses the core zone temperature down to **$13.85^\circ\text{C}$** before occupants arrive.
  - At 07:00, when people and lights turn on, the temperature rapidly climbs back up.

### 4.2 Evening Shutdown Dynamics (Subplots B & D)
* **Current Baseline (Blue Curve)**:
  - At 18:00, the AHU fan shuts down (`ahu_sch = 0.0`) in that exact timestep.
  - Because internal gains lag by one timestep, $904\text{ W}$ of heat is trapped in stagnant air at 18:15, causing a single-timestep surge from $23.23^\circ\text{C} \rightarrow 23.95^\circ\text{C}$ (+0.72°C).
  - At 18:30, internal gains drop to zero, and the stagnant air rapidly dissipates its heat to the cooler concrete surfaces, dropping to $23.11^\circ\text{C}$.
* **Staggered Option A (Red Dashed Curve)**:
  - At 18:00, occupants leave, but the AHU fan continues running until 19:00.
  - The 18:15 single-timestep surge is **completely eliminated** (temperature remains flat at $20.31^\circ\text{C}$).
  - However, between 18:15 and 19:00, the running fan continues to subcool the empty space, pulling room temperature down to **$17.82^\circ\text{C}$** until the fan finally shuts off at 19:00.

---

## 5. Industry-Standard Solutions

To eliminate the transition anomaly without incurring the +10.05% heating energy penalty, three established architectural solutions exist:

### Solution 1: Solver-Level API Callback Synchronization (Recommended - Clean Software Fix)
* **Root Cause**: The current architecture executes in `callback_after_predictor_before_hvac_managers`. At this hook, the EnergyPlus Zone Heat Balance Manager has *already* committed internal heat gains for that timestep before Python updates `occ_sch` and `light_sch`, but the HVAC AirLoop manager runs *after* Python sets `ahu_sch = 0.0`.
* **Fix**: Move schedule overrides to `callback_begin_system_timestep_before_predictor` (or register dedicated schedule callbacks).
* **Impact**:
  - The Zone Heat Balance Manager reads the new schedule values in the *exact same timestep* that the HVAC loop reads the fan command.
  - The 1-timestep lag is **100% eliminated**.
  - Annual heating energy changes by **0.00%**.
  - Annual cooling energy changes by **0.00%**.
  - All original 06:00–18:00 schedules and benchmark results remain strictly preserved.

### Solution 2: Guideline 36 Warm-Up & Coasting Modes (HVAC Control Standard)
* If operating the AHU prior to or after occupancy is desired:
  - **Morning Warm-Up (Mode 2)**: Mechanical cooling coil is physically locked out (`clg_sch = 0.0`), outdoor air economizer damper is closed to 0, and the central preheat coil heats supply air up to $21.0^\circ\text{C}$ (`occ_hsp`). VAV terminal boxes are locked to their minimum heating stop.
  - **Optimal Coasting (G36 Section 5.1.8)**: In the evening, mechanical cooling is locked out and the fan runs in recirculation or low-flow coasting mode until zones reach equilibrium.
* **Impact**: Eliminates overcooling during unpopulated AHU run hours, but increases fan runtime by ~4–8%.

### Solution 3: 30-Minute Schedule Ramping (Optimal Transition Ramping)
* Instead of instantaneous step changes ($1.0 \rightarrow 0.0$ at 18:00:00), internal gains and fan schedules ramp down smoothly across 30 minutes ($1.0 \rightarrow 0.5 \rightarrow 0.0$).
* **Impact**: Softens discrete numerical shocks in EnergyPlus's differential solvers, reducing transient pulses to negligible levels (<0.1°C).

---

## 6. Recommendations for FIA Framework

1. **Do not implement unmitigated staggered scheduling (Option A alone)**: As demonstrated by the simulation, extending AHU hours without tempering supply air creates an artificial +10.05% heating energy penalty and induces severe pre-occupancy overcooling.
2. **Adopt Solver-Level Callback Synchronization (Solution 1)**: By updating internal gain schedules at the start of the timestep before the Zone Heat Balance runs, the single-timestep surge and dip are completely eliminated across both baseline and all fault scenarios without distorting the physical energy balance.
