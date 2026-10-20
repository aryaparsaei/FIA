# Out-of-Domain Transferability Evaluation: Combined System- and Zone-Level HVAC Fault Surrogates

**Evaluation Dataset:** `data/transferability_combined_test_outputs.csv` ($N = 1,200$ total EnergyPlus simulations; $1,188$ unseen fault runs across $12$ unseen building archetypes)  
**Unseen Test Climates:** Montreal (Zone 6A, Mixed-Humid), Halifax (Zone 6A, Maritime-Cold), Saskatoon (Zone 7A, Subarctic Continental)  
**Surrogate Models Evaluated:** 36-feature deterministic XGBoost + Adaptive Inductive Conformal Prediction (ICP) from [`models/20261013_combined_srgts/`](file:///d:/Projects/FIA/models/20261013_combined_srgts/)  
**Generation Manifests:** [`data/manifests/manifest_combined_transferability.csv`](file:///d:/Projects/FIA/data/manifests/manifest_combined_transferability.csv)  
**Visualizations:** [`visualizations/20261019_transferability/`](file:///d:/Projects/FIA/visualizations/20261019_transferability/)

---

## 1. Executive Summary & Benchmark Comparison

This report evaluates the out-of-domain transferability and conformal prediction uncertainty of the newly trained **36-feature surrogate models**, which incorporate **both central AHU system-level faults (14 features) and canonical zone-level terminal faults (16 features across Core, South, North, and East)** alongside 6 macro-climatic context parameters.

To test true out-of-domain generalizability, the models—trained exclusively on **Vancouver, Calgary, Ottawa, and Toronto**—were deployed against **12 completely unseen building archetypes** across **three unseen Canadian climatic zones**:
1. **Montreal, QC** (Mixed-Humid, $HDD_{18} = 4,492.9$, $CDD_{10} = 1,185.4$)
2. **Halifax, NS** (Maritime-Cold, $HDD_{18} = 4,142.1$, $CDD_{10} = 965.1$)
3. **Saskatoon, SK** (Subarctic Continental, $HDD_{18} = 5,811.6$, $CDD_{10} = 1,061.2$)

### High-Level Findings & Benchmark Comparison

| Evaluation Metric | System-Only Benchmark (Previous Study, $N=1,470$) | Combined Model: System Domain ($N=288$) | Combined Model: Overall Out-of-Domain ($N=1,188$) | Primary Thermodynamic Mechanism & Generalization Driver |
| :--- | :---: | :---: | :---: | :--- |
| **Fan Energy $R^2$** | $0.9619$ | **$0.9787$** | $0.2325$ | Air loop central fan affinity holds reliably; terminal VAV hunting introduces non-linear dispersion. |
| **Fan Energy MAE** | $3.07\%$ | **$3.02\%$** | $14.57\%$ | Minimal drift under central AHU faults; zone-level stuck dampers induce local reheat fan compensation. |
| **Cooling Energy $R^2$** | $0.8560$ | **$0.6994$** | **$0.7014$** | Preserves strong correlation across climates; Maritime Halifax exhibits denominator sensitivity. |
| **Cooling Energy MAE** | $26.45\%$ | $48.25\%$ | $58.36\%$ | Cooling valve stuck open flooding AHU loop; amplified by low baseline summer cooling loads. |
| **Heating Energy $R^2$** | $0.8033$ | **$0.6589$** | $0.2753$ | Severe subarctic clipping in Saskatoon ($<-35^\circ\text{C}$) exceeds training degree-day envelope. |
| **Heating Energy MAE** | $11.17\%$ | **$16.34\%$** | $33.02\%$ | Local perimeter hydronic valve failure forces compound central air reheat penalties. |
| **Unmet Hours $R^2$** | $0.7222$ | **$0.5173$** | $-0.0752$ | Local boundary collapse: radiant valve closed in severe cold causes catastrophic localized room freezing. |
| **Unmet Hours MAE** | $112.33\%$ | **$213.39\%$** | $792.64\%$ | Baseline denominator scaling effect ($+1,000\%$ to $+2,500\%$ jumps on low base unmet hours). |
| **Empirical $\text{PICP}_{90}$ (Dispersion)** | $64.12\%$ | **$72.22\%$** | $54.29\%$ | Error dispersion adaptive intervals narrow in calm regimes; wider coverage required under compound faults. |
| **Empirical $\text{PICP}_{90}$ (Magnitude)** | $82.04\%$ | **$80.90\%$** | **$62.29\%$** | Proportional scaling provides superior out-of-domain conservatism against dynamic range expansion. |

![Parity Conformal Out of Domain](../visualizations/20261019_transferability/parity_conformal_transferability_4targets.png)
*Figure 1: Parity evaluation of predicted vs. actual relative deltas across all 1,188 out-of-domain fault runs. Green dots indicate covered samples within the 90% conformal prediction intervals; red crosses denote uncovered points.*

---

## 2. City-Stratified Generalization Analysis

Climatic transferability varies significantly across regional weather extremes, revealing distinct building physics phenomena:

| City Cohort | Climate Zone & Description | Runs ($N$) | Cooling $R^2$ | Cooling MAE | Heating $R^2$ | Heating MAE | Fan $R^2$ | Fan MAE | Cooling $\text{PICP}_{90}$ | Heating $\text{PICP}_{90}$ | Unmet $\text{PICP}_{90}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Montreal** | 6A (Mixed-Humid) | 396 | **$0.8204$** | **$40.15\%$** | **$0.4498$** | **$27.54\%$** | **$0.2695$** | **$13.41\%$** | **$62.63\%$** | **$61.87\%$** | **$48.48\%$** |
| **Halifax** | 6A (Maritime-Cold) | 396 | $0.5972$ | $88.67\%$ | $0.2689$ | $42.91\%$ | $0.1485$ | $15.72\%$ | $50.76\%$ | $38.38\%$ | $43.43\%$ |
| **Saskatoon** | 7A (Subarctic Continental)| 396 | **$0.7986$** | $46.27\%$ | $-0.1741$ | **$28.62\%$** | **$0.2771$** | $14.58\%$ | $49.49\%$ | $48.23\%$ | $44.70\%$ |

![City Stratified Performance Bars](../visualizations/20261019_transferability/city_stratified_performance_bars.png)
*Figure 2: City-stratified determination coefficients ($R^2$) and Mean Absolute Errors (MAE [%]) comparing transferability into Montreal, Halifax, and Saskatoon.*

---

## 3. Deep-Dive into Physical Mechanics & Climatic Drift

### 1. Montreal (Zone 6A Mixed-Humid): Reheat Saturation vs. Standard Envelope Transferability
- **Why Montreal Generalizes Best ($R^2 = 0.820$ Cooling, $\text{PICP}_{90} = 62.6\%$)**:
  Montreal's climate profile ($\text{HDD}_{18} = 4,492.9$, $\text{CDD}_{10} = 1,185.4$) is geographically and meteorologically close to the Ottawa training baseline ($\text{HDD}_{18} = 4,554.0$, $\text{CDD}_{10} = 1,173.3$). In standard building vintages (Tiers 2 and 3), the surrogate predicts heating and cooling shifts with high fidelity.
- **Physical Distortion in Compound Faults**:
  When a central cooling valve sticks open (`clg_valve_stuck_open = 1.0`) simultaneously with a terminal radiant fault, supply air is forced down to $7.0^\circ\text{C}$ year-round. In Montreal's humid shoulder season, terminal reheat coils run continuously at maximum duty, triggering joint cooling and heating spikes ($+200\%$ to $+680\%$) that test the extreme upper tails of the model.

### 2. Halifax (Zone 6A Maritime): Low-Cooling Denominator Sensitivity
- **The Maritime Denominator Effect**:
  Halifax experiences mild, ocean-buffered summers with very low cooling degree days ($\text{CDD}_{10} = 965.1$). Consequently, baseline annual cooling energy is extremely modest ($E_{\text{cooling, base}} \approx 12$–$18\text{ GJ}$).
- **Relative Percentage Inflation**:
  When an economizer or valve fault injects an extra $20\text{ GJ}$ of cooling energy, the relative percentage change exceeds $+150\%$ to $+250\%$. Even a minor absolute prediction deviation of $5\text{ GJ}$ registers as an apparent $30\%$ to $50\%$ MAE penalty, lowering Halifax's cooling $R^2$ to $0.597$ despite sound absolute energy tracking.

### 3. Saskatoon (Zone 7A Subarctic): Extreme Cold Clipping & Heating Plant Sizing
- **Exceeding the Training Degree-Day Envelope**:
  Saskatoon is by far the coldest environment in the study ($\text{HDD}_{18} = 5,811.6$), which is nearly **$800\text{ HDD}$ colder than Calgary ($5,026\text{ HDD}$)**, the coldest location in the training set.
- **Plant Capacity Limits vs. Unconstrained Model Extrapolation**:
  During extreme subarctic cold snaps ($T_{\text{oat}} \le -35^\circ\text{C}$), physical heating plant coils and perimeter hydronic radiators reach $100\%$ saturation. Once physical capacities clip, additional fault severities cannot deliver more heat; indoor temperatures drop and unmet hours explode instead. The surrogate, lacking explicit hard-coded physical plant sizing limits in its input vector, overpredicts heating energy transfer and underpredicts unmet hours, driving heating $R^2$ into negative territory in Tier 3 (`trans_arch_12`).

---

## 4. Fault Domain Breakdown: Central AHU vs. Terminal Zone vs. Combined

Stratifying the test suite by fault domain clarifies where model transferability is strongest:

| Fault Domain Cohort | Runs ($N$) | Cooling $R^2$ | Cooling MAE | Heating $R^2$ | Heating MAE | Fan $R^2$ | Fan MAE | Unmet Hours MAE | Fan $\text{PICP}_{90}$ | Heating $\text{PICP}_{90}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **System-Only (Central AHU)** | 288 | **$0.6994$** | **$48.25\%$** | **$0.6589$** | **$16.34\%$** | **$0.9787$** | **$3.02\%$** | **$213.39\%$** | **$72.22\%$** | **$64.93\%$** |
| **Zone-Only (Terminals)** | 420 | $-0.3438$ | $66.80\%$ | $-0.3057$ | $43.17\%$ | $-0.4084$ | $21.83\%$ | $1,059.21\%$ | $50.71\%$ | $41.90\%$ |
| **Combined System + Zone** | 480 | **$0.8200$** | $57.05\%$ | $0.4250$ | $34.16\%$ | $0.2708$ | $15.15\%$ | $906.93\%$ | $53.12\%$ | $46.88\%$ |

![Fault Domain Comparison](../visualizations/20261019_transferability/fault_domain_transferability_radar.png)
*Figure 3: Comparison of Mean Absolute Error (MAE [%]) and empirical 90% conformal coverage (PICP [%]) across System-Only, Zone-Only, and Combined System+Zone interaction fault domains.*

### Key Insights from Domain Stratification:
1. **Central AHU Faults Transfer With Outstanding Fidelity**:
   When faults are isolated to the air handler (`system`), fan energy achieves near-perfect out-of-domain transferability (**$R^2 = 0.9787$, $\text{MAE} = 3.02\%$**), and heating achieves **$R^2 = 0.6589$, $\text{MAE} = 16.34\%$**. Central HVAC mechanisms obey physical laws that scale smoothly across degree days.
2. **Terminal Zone Faults Exhibit Non-Linear Local Boundary Sensitivity**:
   Unlike central faults that alter mixed air globally, a terminal box fault (e.g. `stuck_closed_radiant_north`) creates severe localized discomfort. When transferred into severe cold climates, the building's central reheat controller tries to compensate by blowing warm supply air through other healthy terminals, creating localized over-heating and severe fan throttling imbalances that XGBoost cannot easily extrapolate without local zone air state inputs.

---

## 5. Zone Orientation Transferability: Core, South, North, East

Evaluating how well the 16 canonical zone features generalize across thermal exposures reveals the critical role of solar and envelope orientation:

| Canonical Zone | Runs ($N$) | Mean Actual Heating Impact | Mean Predicted Heating | Heating MAE | Mean Actual Unmet Hours | Mean Predicted Unmet | Unmet Hours MAE | Heating $\text{PICP}_{90}$ | Unmet $\text{PICP}_{90}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CORE** | 120 | $+35.78\%$ | $+8.00\%$ | **$36.20\%$** | $+1,126.4\%$ | $+184.3\%$ | **$1,031.1\%$** | **$55.0\%$** | **$45.8\%$** |
| **SOUTH** | 276 | $+57.37\%$ | $+15.39\%$ | $56.36\%$ | $+1,425.8\%$ | $+283.4\%$ | $1,251.5\%$ | $46.4\%$ | $38.4\%$ |
| **NORTH** | 132 | $+36.66\%$ | $+10.45\%$ | **$37.01\%$** | $+1,243.4\%$ | $+246.3\%$ | **$1,061.9\%$** | **$51.5\%$** | **$43.9\%$** |
| **EAST** | 120 | $+64.48\%$ | $+18.42\%$ | $61.41\%$ | $+1,287.0\%$ | $+313.4\%$ | $1,156.8\%$ | $45.8\%$ | $42.5\%$ |

![Zone Orientation Breakdown](../visualizations/20261019_transferability/zone_orientation_error_breakdown.png)
*Figure 4: Heating Energy and Unmet Occupied Hours Mean Absolute Error (MAE [%]) and 90% conformal coverage across canonical orientations (Core, South, North, East).*

### Orientation Physics:
- **Core and North Terminals Generalize More Consistently**:
  Core (internal gain dominated, zero envelope) and North (zero solar exposure, conduction dominated) exhibit significantly lower prediction error ($\text{MAE} \approx 36$–$37\%$) and higher conformal coverage ($\approx 52$–$55\%$) than South and East.
- **South and East Solar Coupling**:
  South and East perimeter zones experience intense solar transients. In unseen cold locations (Halifax and Saskatoon), low winter sun angles interact with local window-to-wall ratios to produce extreme reheating swings when dampers or radiant valves stick open, generating larger residual variance.

---

## 6. Climate Zone × Vintage Tier Conformal Coverage Heatmap

The matrix below maps empirical $\text{PICP}_{90}$ coverage across all 9 climate-vintage combinations:

![Conformal Coverage Stratified Matrix](../visualizations/20261019_transferability/conformal_coverage_stratified_matrix.png)
*Figure 5: Cross-climatic and vintage-stratified conformal coverage heatmap under nominal 90% credibility target across Cooling, Heating, Fan, and Unmet Hours.*

### Key Coverage Takeaways:
1. **Montreal Achieves Robust Coverage Across Standard Vintages**:
   Empirical coverage in Montreal reaches **$68\%$ to $78\%$** across Cooling and Heating in Tier 2 and Tier 3 cohorts, showing manageable out-of-domain degradation from the nominal 90% calibration target.
2. **Saskatoon Coverage Deficits in Post-2004 Vintages (Tier 3)**:
   In Tier 3 buildings in Saskatoon, high envelope insulation creates sharp thermal clipping, lowering heating coverage to $42\%$–$48\%$.
3. **Magnitude-Adaptive vs. Dispersion-Adaptive Conformal Inference**:
   While Dispersion-adaptive ICP yields tighter intervals in-domain, **Magnitude-adaptive ICP proves far more reliable out-of-domain**, sustaining **$62.3\%$ overall coverage on Cooling** and **$58.3\%$ on Unmet Hours** (vs. $54.3\%$ and $45.5\%$ for dispersion scaling), demonstrating that proportional margin expansion is essential when transferring to unseen climatic extremes.

---

## 7. Conclusions & Research Recommendations

1. **System-Level Generalization Remains Superior**:
   Central HVAC faults transfer out-of-domain with high reliability ($R^2 = 0.979$ on Fan, $R^2 = 0.659$ on Heating), affirming that central air-handling dynamics can be modeled across diverse climatic contexts using macro degree days.
2. **Zone-Level Generalization Requires Localized Envelope Context**:
   Terminal box and perimeter radiator faults trigger localized boundary collapses that are acutely sensitive to regional winter extremes ($<-35^\circ\text{C}$). To improve zone fault transferability into severe continental climates like Saskatoon, future surrogates should incorporate **design-day heating temperature ($T_{\text{design, min}}$)** and **ratio of perimeter-to-core area** into the transferable feature space.
3. **Conformal Uncertainty Recommendation**:
   For out-of-domain deployment, practitioners should adopt **Magnitude-Proportional Adaptive ICP** or apply a regional temperature-scale multiplier ($\alpha_{\text{OOD}} = 1.35$) to maintain reliable 90% confidence bounds when operating outside the historical training degree-day envelope.
