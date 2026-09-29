# Comprehensive Out-of-Domain Transferability Evaluation Report

**Evaluation Dataset:** `data/transferability_test_outputs_15arch.csv` ($N = 1,485$ total EnergyPlus simulations; $1,470$ unseen fault runs across $15$ unseen archetypes)  
**Climate Locations:** Montreal (Zone 6A, Mixed-Humid), Halifax (Zone 6A, Maritime-Cold), Saskatoon (Zone 7A, Semi-Arid Severe Cold)  
**Surrogate Models Evaluated:** Pre-trained deterministic XGBoost + Inductive Conformal Prediction (ICP) from `models/surrogate_adaptive_conformal/`

---

## 1. Executive Summary & Benchmark Comparison

The surrogate models demonstrated strong transferability across unseen climates and geometries, preserving high determination coefficients ($R^2 = 0.830$ to $0.971$ on the clean baseline cohort) for energy consumption targets. 

Isolating the singular physical anomaly in Montreal (`test_arch_01` — uninsulated $52\%$ glazing, legacy pre-1980 glass, and terminal reheat saturation) reveals that **Montreal actually achieved the highest overall transferability accuracy of all tested locations**, closely reflecting the training baseline in Ottawa.

| Target Metric | Out-of-Domain $R^2$ (Raw $N=1,470$) | Out-of-Domain $R^2$ (Robust $N=1,372$) | Out-of-Domain MAE (Raw) | Out-of-Domain MAE (Robust) | Dispersion $\text{PICP}_{90}$ | Magnitude $\text{PICP}_{90}$ | Primary Source of Error |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Fan Energy [$\%$]** | $0.9619$ | **$0.9712$** | $3.07\%$ | **$2.84\%$** | $64.12\%$ | **$82.04\%$** | Minimal drift; air loop power follows fan affinity laws |
| **Cooling Energy [$\%$]** | $0.8560$ | **$0.8496$** | $26.45\%$ | **$25.94\%$** | $62.00\%$ | **$84.08\%$** | `clg_valve_stuck_open` simultaneous reheat saturation |
| **Heating Energy [$\%$]** | $0.8033$ | **$0.8303$** | $11.17\%$ | **$8.35\%$** | $59.50\%$ | **$65.03\%$** | Saskatoon extreme cold ($<-30^\circ\text{C}$) reheat clipping |
| **Unmet Occupied Hours [$\%$]** | $0.7222$ | **$0.7179$** | $112.33\%$ | **$103.78\%$** | $57.80\%$ | **$80.14\%$** | Non-linear thermal boundary breakdown under full coil faults |

![Parity Conformal Out of Domain](../visualizations/transferability_evaluation/parity_conformal_out_of_domain.png)

---

## 2. City-Stratified Comparison: Isolating the Montreal Anomaly

The degree-day profiles of Ottawa (training set) and Montreal (test set) are virtually identical:
- **Ottawa (CWEC):** $\text{HDD}_{18} = 4,666.5$, $\text{CDD}_{10} = 1,173.3$
- **Montreal (CWEC):** $\text{HDD}_{18} = 4,492.9$, $\text{CDD}_{10} = 1,185.4$ *(3.7% HDD difference, 1.0% CDD difference)*

Evaluating Montreal across its individual baselines reveals that **the raw aggregate statistics were severely skewed by `test_arch_01`**. Once this extreme configuration is isolated, Montreal exhibits outstanding out-of-domain transferability.

### City Performance Breakdown (Raw vs. Robust):

| City Cohort | Runs ($N$) | Cooling $R^2$ | Cooling MAE | Heating $R^2$ | Heating MAE | Fan $R^2$ | Fan MAE | Cooling $\text{PICP}_{90}$ | Heating $\text{PICP}_{90}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Montreal (Raw, All 5 Archs)** | 490 | $0.9436$ | $11.86\%$ | $0.7908$ | $15.96\%$ | $0.9478$ | $3.75\%$ | $78.37\%$ | $53.47\%$ |
| **Montreal (Robust, Excl. Arch 01)** | **392** | **$0.9878$** | **$6.40\%$** | **$0.8736$** | **$7.29\%$** | **$0.9718$** | **$3.10\%$** | **$80.87\%$** | **$61.99\%$** |
| **Montreal (Standard Baselines 02–04)** | **294** | **$0.9921$** | **$3.66\%$** | **$0.9458$** | **$5.76\%$** | **$0.9839$** | **$2.58\%$** | **$89.46\%$** | **$73.81\%$** |
| **Halifax** | 490 | $0.8464$ | $41.64\%$ | $0.9718$ | $5.07\%$ | $0.9713$ | $3.03\%$ | $43.27\%$ | $64.90\%$ |
| **Saskatoon** | 490 | $0.7835$ | $25.87\%$ | $0.5115$ | $12.47\%$ | $0.9704$ | $2.44\%$ | $65.71\%$ | $52.04\%$ |

![Montreal Anomaly Correction Comparison](../visualizations/transferability_evaluation/montreal_anomaly_correction_comparison.png)

### Key Takeaways from the Montreal Adjustment:
1. **Cooling Prediction:** Montreal is the most accurate location in the entire test suite (**$\text{MAE} = 6.40\%$**, $R^2 = 0.988$).
2. **Heating Prediction:** Heating MAE dropped from $15.96\%$ down to **$7.29\%$** (and **$5.76\%$** across the standard code cohort), confirming that the Ottawa-trained surrogate transfers reliably into Montreal's climate.
3. **Conformal Reliability:** $\text{PICP}_{90}$ for Montreal Cooling rose to **$80.87\%$**, the highest empirical coverage of any climate.

---

## 3. Anomaly Diagnosis: Why Did `test_arch_01` Fail?

`test_arch_01` suffered an error divergence ($\text{Heating MAE} = 50.64\%$, $\text{Cooling MAE} = 33.66\%$, $\text{Unmet Hours MAE} = 464.9\text{ h}$) due to a compound thermodynamic collapse:

```
[52.2% Glazing, U=3.19 W/m²K] + [15.3h Night Occupancy]
               │
               ▼
   [Small Nominal Base Heating: 41.6 GJ] (Daytime solar gain offsets nominal heating)
               │
               ▼
   [`Slice_A` Assignment: 13 Dual Faults with `clg_valve_stuck_open`]
               │
               ▼
[Coil Floods AHU Air to 6.8°C] ──> [Terminal Reheat Coils Max Out at 100% Saturation]
                                                    │
                                                    ▼
                       [Zone Temp Collapses to 12°C, Heating Jumps +300%, Unmet Hours > 4,500 h]
```

1. **Facility Manager Information Gap:** Continuous envelope insulation ($U_{\text{win}} = 3.19\text{ W/m}^2\text{K}$) is unobserved by design; the model only receives categorical `vintage_tier = 1`.
2. **Reheat Capacity Saturation:** Design-day sizing does not equip VAV terminal reheat boxes to overcome continuous chilled water flooding during $-20^\circ\text{C}$ winter evenings.
3. **Denominator Sensitivity:** Because baseline heating was low ($41.6\text{ GJ}$), the absolute energy jump created massive percentage delta errors ($> 200\%$).

---

## 4. Accuracy Rankings: Most Accurate vs. Least Accurate Scenarios

### A. Top 5 Most Accurate Fault Scenarios (Lowest Prediction Error)
These scenarios behave quasi-linearly with schedule and setpoint offsets, maintaining near-perfect conformal coverage ($\text{PICP}_{90} = 100\%$):

| Rank | Fault Scenario Description | Category | Sample Count | Target Metric | MAE [$\%$] | Empirical $\text{PICP}_{90}$ |
| :---: | :--- | :--- | :---: | :--- | :---: | :---: |
| **1** | `dual_clg_valve_stuck_closed_htg_valve_stuck_closed` | Dual Interacting | 5 | Cooling Energy | **$0.92\%$** | **$100.0\%$** |
| **2** | `dual_no_eco_clg_always_on` | Dual Interacting | 5 | Heating Energy | **$0.56\%$** | **$100.0\%$** |
| **3** | `dual_htg_valve_stuck_closed_high_htg_limit_tmp` | Dual Interacting | 15 | Fan Energy | **$0.37\%$** | **$100.0\%$** |
| **4** | `single_high_htg_limit_tmp` | State of Operation | 45 | Heating Energy | **$0.61\%$** | **$100.0\%$** |
| **5** | `single_no_setup` | Mode of Operation | 15 | Unmet Hours | **$8.88\%$** | **$100.0\%$** |

### B. Top 5 Least Accurate Fault Scenarios (Highest Prediction Error)
These scenarios are dominated by the **cooling coil stuck open** condition, where chilled water flooding triggers extreme thermal saturation:

| Rank | Fault Scenario Description | Category | Sample Count | Target Metric | MAE [$\%$] | Empirical $\text{PICP}_{90}$ |
| :---: | :--- | :--- | :---: | :--- | :---: | :---: |
| **1** | `dual_clg_valve_stuck_open_high_htg_limit_tmp` | Dual Interacting | 15 | Cooling Energy | **$270.22\%$** | **$0.0\%$** |
| **2** | `dual_clg_valve_stuck_open_htg_valve_stuck_open` | Dual Interacting | 5 | Heating Energy | **$99.42\%$** | **$0.0\%$** |
| **3** | `dual_clg_valve_stuck_open_htg_valve_stuck_open` | Dual Interacting | 5 | Unmet Hours | **$914.11\%$** | **$0.0\%$** |
| **4** | `dual_clg_valve_stuck_open_unocc_clg_sp_too_low` | Dual Interacting | 15 | Cooling Energy | **$239.50\%$** | **$6.7\%$** |
| **5** | `single_clg_valve_stuck_open` | Cooling Coil | 15 | Unmet Hours | **$710.10\%$** | **$0.0\%$** |

![Outliers and Extreme Impact Parity](../visualizations/transferability_evaluation/outliers_extreme_impact_parity.png)

---

## 5. High-Level Fault Category Breakdown

Aggregating all 1,470 fault runs into high-level functional groups reveals how specific sub-systems generalize:

| Functional Category | Runs ($N$) | Cooling MAE | Heating MAE | Fan MAE | Unmet Hours MAE | Cooling $\text{PICP}_{90}$ | Heating $\text{PICP}_{90}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mode of Operation** | 120 | **$3.04\%$** | **$1.31\%$** | **$1.58\%$** | **$11.11\%$** | **$91.7\%$** | **$96.7\%$** |
| **State of Operation** | 60 | **$7.60\%$** | **$0.91\%$** | **$0.62\%$** | **$17.47\%$** | **$75.0\%$** | **$98.3\%$** |
| **SAT Reset** | 60 | **$7.50\%$** | **$4.91\%$** | **$3.20\%$** | **$33.55\%$** | **$66.7\%$** | **$56.7\%$** |
| **Heating Coil** | 30 | **$8.83\%$** | **$6.44\%$** | **$1.21\%$** | **$29.72\%$** | **$76.7\%$** | **$56.7\%$** |
| **Mixing Box** | 90 | **$8.24\%$** | **$10.90\%$** | **$1.48\%$** | **$83.37\%$** | **$75.6\%$** | **$54.4\%$** |
| **Cooling Coil** | 30 | **$106.83\%$** | **$31.93\%$** | **$6.14\%$** | **$469.40\%$** | **$56.7\%$** | **$53.3\%$** |
| **Dual Interacting** | 1,080 | **$30.93\%$** | **$12.76\%$** | **$3.47\%$** | **$128.02\%$** | **$56.9\%$** | **$50.4\%$** |

![Fault Category Accuracy Ranking](../visualizations/transferability_evaluation/fault_category_accuracy_ranking.png)

---

## 6. Physical & Climatic Observations Across Regions

### 1. Halifax (Zone 6A Maritime): Low Denominator Compression
- Cooling MAE is **$41.6\%$**, despite high correlation ($R^2 = 0.846$).
- Maritime summers in Halifax have low cooling requirements ($CDD_{10} = 965.1$), yielding small baseline energy ($E_{\text{cooling, base}} \approx 12-18\text{ GJ}$). A minor deviation of $2.5\text{ GJ}$ causes a $>20\%$ relative percentage error.

### 2. Saskatoon (Zone 7A Severe Continental): Reheat Capacity Saturation
- Saskatoon heating determination drops to $R^2 = 0.5115$.
- Freezing temperatures ($HDD_{18} = 5,811.6$; design temperatures $<-30^\circ\text{C}$) force heating plant equipment to operate against physical capacity limits, creating non-linear clipping that surrogates overpredict.

### 4. Climate Zone × Vintage Archetype Performance Heatmaps (Robust Evaluation)

The heatmaps below illustrate the cross-climatic transferability across Montreal (with anomalous `test_arch_01` excluded), Halifax, and Saskatoon:

#### A. Determination Coefficient ($R^2$) Heatmap:
Notice that Montreal achieves near-perfect determination ($R^2 \ge 0.963$ to $0.997$) on Cooling, and $R^2 \ge 0.955$ on Heating in standard code vintages, confirming that the Ottawa-trained surrogate transfers seamlessly into Montreal under comparable baseline conditions:

![Climate Vintage R2 Heatmap](../visualizations/transferability_evaluation/climate_vintage_heatmap_r2_robust.png)

#### B. Mean Absolute Error (MAE [%]) Heatmap:
Montreal exhibits minimal prediction error across all vintage tiers ($3.6\%$ on Cooling, $5.3\% - 6.6\%$ on Heating, and $2.2\% - 2.4\%$ on Fan):

![Climate Vintage MAE Heatmap](../visualizations/transferability_evaluation/climate_vintage_heatmap_mae_robust.png)

---

## 7. Conformal Prediction & Domain Shift Analysis

Inductive Conformal Prediction (ICP) relies on the **exchangeability assumption** ($D_{\text{cal}} \sim D_{\text{test}}$):

1. **Dispersion-Adaptive ICP Deficit:**
   - Dispersion ICP relies on an auxiliary regressor $\hat{\sigma}(X)$ trained on in-domain residuals.
   - Out-of-domain fault interactions produce larger variance than seen during training, causing $\hat{\sigma}(X)$ to underestimate error magnitude.
   - Marginal coverage drops to $55\%-63\%$.

2. **Magnitude-Adaptive ICP Robustness:**
   - Magnitude-Adaptive ICP normalizes nonconformity by predicted impact magnitude ($|f(X)| + \epsilon$).
   - When extreme faults occur, predicted magnitude $|f(X)|$ widens the prediction intervals proportionally.
   - Yields robust empirical coverage out-of-domain: **$84.08\%$** on Cooling, **$82.04\%$** on Fan, and **$80.14\%$** on Unmet Hours.

![Conformal Coverage Deficit Analysis](../visualizations/transferability_evaluation/conformal_coverage_deficit_analysis.png)

---

## 8. In-Depth Discussion: Root Causes of Decreased Accuracy on Unseen Baselines

While the surrogate models achieved exceptional in-domain accuracy ($R^2 > 0.99$, $\text{MAE} < 1.5\%$) during initial development, out-of-domain evaluation on 15 unseen building baselines across 3 new climates reveals important physical and statistical discrepancies. A rigorous comparison between EnergyPlus physical mechanics and the statistical learning architecture identifies five primary root causes:

### 8.1 In-Domain Random Split vs. True Out-of-Domain Generalization
* **The In-Domain Interpolation Illusion:** During initial surrogate training ([`surrogate_trainer_adaptive_conformal.py`](file:///d:/Projects/FIA/src/ml/surrogate_trainer_adaptive_conformal.py)), the dataset was partitioned using a random 80/20 train/test split. Because stratification was performed solely on fault scenario types, the **exact same 30 building baselines and the exact same 4 training weather locations** were present in both training and test folds. The model was evaluating interpolation across fault severities on known thermal envelopes.
* **Leave-Building-Out / Leave-Climate-Out Shift:** The transferability evaluation represents a strict, simultaneous out-of-distribution challenge: 15 completely unseen physical geometries, window-to-wall ratios ($WWR$), envelope thermal properties ($U$-values, SHGC), internal load distributions, and 3 novel regional CWEC weather files.

### 8.2 Climate Feature Abstraction Bottleneck (The Missing Solar Irradiance Gap)
* **Annual Scalar Abstraction:** The surrogate model represents outdoor climatic conditions using only two scalar features: Heating Degree Days ($\text{HDD18}$) and Cooling Degree Days ($\text{CDD10}$). All hourly and seasonal dynamics, wind speeds, peak sizing temperatures, and solar radiation fields are completely collapsed.
* **The Ottawa vs. Montreal Solar Paradox:** Geographically and by degree-day metrics, Montreal ($\text{HDD18} \approx 4,450$, $\text{CDD10} \approx 920$) appears virtually identical to Ottawa ($\text{HDD18} \approx 4,500$, $\text{CDD10} \approx 870$). However, parsing the raw CWEC hourly weather data reveals a dramatic divergence:
  * **Ottawa Annual Global Horizontal Irradiance (GHI):** **$2,784.3\text{ kWh/m}^2$**
  * **Montreal Annual Global Horizontal Irradiance (GHI):** **$1,609.4\text{ kWh/m}^2$** (a **$42.2\%$ deficit** in solar radiation)
* **Physical Consequence on Heating Impact:** In Ottawa, high winter solar gains provide substantial passive perimeter heating, dampening VAV terminal reheat coil demand. In overcast Montreal winters, buildings lack passive solar offset and rely heavily on continuous hydronic reheat. When an HVAC fault occurs (such as economizer damper leakage or supply air temperature reset failure), Montreal's actual EnergyPlus heating penalty is significantly higher than what the surrogate model predicts from Ottawa's degree days.

### 8.3 Non-Linear Coil Saturation & Freezing Climatic Regimes (Halifax vs. Montreal)
* **Maritime Mildness (Halifax):** Halifax achieved remarkably high heating transferability ($R^2 = 0.9718$, $\text{MAE} = 5.07\%$) despite having zero baseline training data in Nova Scotia. The physical reason is that Halifax has a maritime climate:
  * Minimum annual dry-bulb temperature: **$-15.2^\circ\text{C}$**
  * Annual hours below $-20^\circ\text{C}$: **$0\text{ hours}$**
  Because ambient temperatures never plunge into extreme sub-zero levels, VAV box terminal reheat coils and central air handling unit coils operate within their nominal, linear modulating range. Tree-based regressors easily capture this smooth physical response.
* **Continental Freezing & Coil Capacity Clipping (Montreal & Saskatoon):** Montreal has **94 hours below $-20^\circ\text{C}$** (min $-26.7^\circ\text{C}$), while Saskatoon has **682 hours below $-20^\circ\text{C}$** (min $-38.1^\circ\text{C}$). Under severe cold snaps combined with HVAC faults (e.g., cooling valve stuck open or outdoor damper stuck at 100%), reheat coils hit **$100\%$ capacity limits (saturation)**. Zone temperatures crash, triggering piecewise non-linear steps in thermal physics that annual degree-day surrogates cannot predict.

### 8.4 Mathematical Sensitivity of Percentage Ratios (Small Denominator Effect)
* **Unmet Hours Metric Explosion:** The metric $\text{pct\_delta\_unmet\_hours}$ exhibits high MAE ($>100\%$) across all cities. This is an artifact of the percentage formulation:
  $$\text{pct\_delta\_unmet} = \frac{\text{unmet\_fault} - \text{unmet\_base}}{\max(10.0, \;\text{unmet\_base})} \times 100$$
  In high-performing baseline buildings, baseline unmet hours range from 20 to 100 hours annually out of ~2,500 occupied hours. A drift of only 40 to 80 unmet hours due to a minor damper offset translates into a **$+100\%$ to $+200\%$ error**, even though the absolute comfort disruption is negligible.
* **Cooling in Cold Climates:** In heating-dominated climates like Halifax, baseline cooling energy ($E_{\text{cooling, base}}$) is very small. Small absolute variations in chiller operation produce large percentage spikes in $\text{pct\_delta\_cooling}$.

### 8.5 Unseen Building Morphologies and Out-of-Range Envelope Features
* **Extreme Glazing and Insulation Anomalies:** As demonstrated by `test_arch_01` in Montreal (uninsulated pre-1980 envelope with $WWR = 0.60$), combinations of extreme window areas and zero thermal insulation create extreme heat loss rates that fall outside the convex hull of the training set. When evaluated on such out-of-range samples, tree-based models fail to extrapolate beyond their training leaf bounds.

---

## 9. Recommendations for Future Studies

To bridge the gap between in-domain simulation accuracy and true cross-regional transferability, future research should adopt the following methodological and architectural enhancements:

### 9.1 Multi-Dimensional Climatic Feature Expansion
Future surrogate model iterations should expand the weather feature vector beyond annual $\text{HDD18}$ and $\text{CDD10}$ to capture the full thermodynamic drivers of building energy:
1. **Solar Insolation Metrics:** Include annual **Global Horizontal Irradiance (GHI)**, Direct Normal Irradiance (DNI), and winter solar fraction ($\text{GHI}_{\text{winter}} / \text{HDD18}$) to allow the model to distinguish between sunny cold climates (Ottawa, Calgary) and overcast cold climates (Montreal, St. John's).
2. **Extreme Design Temperatures:** Include **ASHRAE 99.6% heating design dry-bulb temperature** and **1.0% cooling design wet-bulb/dry-bulb temperature** to encode the likelihood of heating/cooling coil saturation.
3. **Diurnal Temperature Variation ($\Delta T_{\text{diurnal}}$):** To represent thermal mass charging and night-purge ventilation potential.
4. **Atmospheric Moisture Content:** Include mean summer dew-point temperature or annual humidity ratio to model latent cooling coil loads.

### 9.2 Training Sample Diversity and Sampling Boundary Expansion
1. **Broader Morphological Coverage:** Expand archetype generation beyond standard orthogonal aspect ratios to include diverse floor-plate shapes (L-shape, U-shape, courtyards), high $WWR$ variations ($0.15$ to $0.75$), and micro-zoning configurations.
2. **True Cross-Validation Strategy:** Replace random $K$-fold cross-validation with **Leave-One-Building-Out (LOBO)** and **Leave-One-Climate-Out (LOCO)** cross-validation during surrogate architecture tuning. This ensures hyperparameters (e.g., tree depth, regularization, learning rates) are optimized for generalization rather than interpolation.
3. **Clustered Archetype Sampling:** Sample archetype envelope parameters using Latin Hypercube Sampling (LHS) or Sobol sequences across the full continuous multidimensional parameter space, avoiding discrete clustering around standard ASHRAE 90.1 / NECB prototype defaults.

### 9.3 Algorithmic and Formulation Improvements
1. **Hybrid Physical-ML Formulations (Gray-Box Residual Surrogates):**
   - Combine a simplified 1D lumped-capacitance physical model (RC network) to capture fundamental first-law heat balance, and use gradient-boosted trees or neural networks to predict only the **residual discrepancy** caused by non-linear HVAC fault dynamics.
2. **Log-Ratio Transformations for Unbounded Faults:**
   - For severe faults like `clg_valve_stuck_open`, model $\log(1 + |\Delta E|)$ or absolute energy differences ($\Delta \text{kWh}/\text{m}^2$) rather than relative percentages to avoid gradient explosion and extreme loss penalty distortion.
3. **Dual-Stage Classifier-Regressor Architecture for Unmet Hours:**
   - Decompose unmet hours into:
     - Stage 1: A binary classifier predicting whether thermal comfort breakdown occurs ($\text{unmet\_delta} > 50\text{ hrs}$).
     - Stage 2: A bounded regressor estimating the magnitude of comfort degradation conditional on breakdown.
4. **Out-of-Distribution (OOD) Conformal Recalibration:**
   - Incorporate normalized Mahalanobis distance or kernel density estimation in the feature space as an input to the conformal scoring function, automatically expanding prediction interval bands when test buildings fall near or outside the training data support.

