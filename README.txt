# Personalized Glycemic Calibration Framework for Diabetes Management (`thesis_pipeline`)

Production machine learning pipeline for calibrating continuous glucose monitoring (CGM) telemetry against venous laboratory glycated hemoglobin ($HbA1c$). 

This repository implements an **N-of-1 Regularized Residual Calibration Engine** that resolves the clinical **"Glycation Gap"** present in the universal commercial **Glucose Management Indicator (GMI)** standard. Developed as part of a Master's Thesis in Engineering and the *Engineering Experimentation* (*Experimentación en Ingeniería*) curriculum at Universidad de Valparaíso.

---

## 1. Executive Summary & Clinical Background

Commercial continuous glucose monitoring (CGM) devices estimate long-term glycemic exposure using a univariate population linear regression mapping unweighted arithmetic mean glucose ($G_{\text{mean}}$) to estimated $HbA1c$:

$$\text{GMI} = 3.31 + 0.02392 \times G_{\text{mean}}$$

In real-world longitudinal cohorts, GMI exhibits a persistent discordance exceeding $\pm 0.5\%$ in 30% to 50% of patients. This clinical discrepancy is primarily driven by three physiological and technical factors:
1. **Biological Variation:** Inter-individual differences in mean erythrocyte lifespan, which ranges biologically from 80 to 130 days across humans.
2. **Temporal Decay Neglect:** Standard GMI weights Day 1 and Day 90 equally, failing to reflect the physiological reality that older erythrocytes are continuously cleared from circulation.
3. **Telemetry Volatility:** Sensor compression artifacts, sensor drift, and intermittent telemetry dropouts during periods of severe glycemic instability.

This software pipeline introduces an **N-of-1 Regularized Residual Framework** that:
* Weights 90-day glucose telemetry using the **Tahara-Shima non-linear biological decay model** ($50\%$ Days 0–30, $25\%$ Days 31–60, $25\%$ Days 61–90).
* Anchors predictions on biological kinetic baselines while modeling patient-specific glycation gaps.
* Implements a dynamic **Personalized Reliability Index ($R$)** decision gate that safely reverts to population GMI during periods of compromised or volatile sensor data.

---

## 2. Directory & Repository Structure

The repository is structured chronologically and functionally into historical experimental iterations and active production source code:

```
thesis_pipeline/
├── data/
│   ├── raw/                             # Raw Zenodo clinical datasets (not tracked in Git)
│   └── processed/                       # Cached windows & intermediate feature arrays
├── src/
│   └── run_pipeline.py                  # Production Regularized Residual Calibration Engine
├── first_run/                           # [Iteration 1 Archive] Baseline exploration & unscaled Ridge
│   ├── run_pipeline.py                  # Initial pipeline script (unscaled, high R-thresholds)
│   ├── experiment.log                   # Execution log showing compounding fallback collapse
│   └── reliability_sweep_results.csv    # Initial sweep results (R in [0.40, 0.85])
├── second_run/                          # [Iteration 2 Archive] In-fold standardization & distribution profiling
│   ├── run_pipeline.py                  # Iteration 2 script (StandardScaler, R distribution profiling)
│   ├── experiment.log                   # Execution log revealing R percentiles and P > N variance
│   └── v2_calibrated_sweep_results.csv  # Calibrated sweep results (R in [0.00, 0.40])
├── results/                             # Processed experimental data matrices & benchmark CSVs
│   ├── residual_architectures_benchmark.csv # Architectural benchmark (GMI vs Offset vs Ridge)
│   ├── reliability_gating_sweep.csv     # Final sensitivity sweep (R in [0.00, 0.40])
│   ├── v2_calibrated_sweep_results.csv  # Archived Iteration 2 sweep matrix
│   └── reliability_sweep_results.csv    # Archived Iteration 1 sweep matrix
├── logs/
│   ├── experiment.log                   # General process execution log
│   └── experiment_residual.log          # Complete production execution log (Run 3)
├── venv/                                # Isolated Python 3.12 virtual environment
└── README.md                            # Comprehensive project & repository documentation
```

### File Inventory & Operational Roles

#### Production Engine
* **`src/run_pipeline.py`**: The complete production calibration script. Features dynamic `pathlib` root detection, streaming chunked ingestion across 20,854,761 sensor measurements, 90-day macro-window slicing ($\ge 70\%$ wear-time criterion), Leave-One-Out Cross-Validation (LOOCV), automated Wilcoxon Signed-Rank statistical testing, and empirical $R$-score sensitivity sweeps.

#### Historical Iteration Archives
* **`first_run/`**: Documents the initial exploratory phase. Demonstrates that setting theoretical thresholds of $R \ge 0.40$–$0.85$ caused the model to trigger fallbacks in 83.8% to 100% of patient instances due to compounding fractional terms, while unscaled multi-feature Ridge over-penalized $G_w$.
* **`second_run/`**: Documents the diagnosis of degrees-of-freedom starvation ($P > N_{\text{train}}$) in sparse quarterly clinical data ($N \approx 4$). Demonstrates that unconstrained linear regression degrades when $N_{\text{train}} \le 3$, whereas estimating a single biological offset ($\Delta$) immediately improved accuracy by $+21.91\%$.

#### Experimental Data Outputs (`results/`)
* **`results/residual_architectures_benchmark.csv`**: Unconstrained ($R=0.0$, 0% fallback) evaluation across 6 distinct model formulations.
* **`results/reliability_gating_sweep.csv`**: The operational sensitivity sweep across candidate thresholds ($R \in [0.00, 0.40]$) evaluating accuracy improvements and clinical fallback rates.

---

## 3. Mathematical & Algorithmic Formulations

### 3.1 Tahara-Shima Temporal Weighting
Erythrocyte senescence occurs continuously over a 90–120 day lifespan. Glucose exposure in the 30 days immediately preceding a blood draw glycates a higher proportion of circulating hemoglobin than exposure 60–90 days prior:

$$G_w = 0.50 \cdot \mu(G_{0-30}) + 0.25 \cdot \mu(G_{31-60}) + 0.25 \cdot \mu(G_{61-90})$$

### 3.2 Personalized Reliability Index ($R$)
To prevent calibration on unrepresentative, noisy, or sparse sensor telemetry, $R$ gates model activation:

$$R = \left( 1 - \frac{\sigma}{\mu} \right) \times \left( \frac{N_{\text{active}}}{4 + \Delta N} \right) \times \left( \frac{\text{TIR}}{100} \right)$$

* **Stability Term ($1 - \sigma / \mu$):** Penalizes high glycemic coefficient of variation ($CV$).
* **Volume Term ($N_{\text{active}} / (4 + \Delta N)$):** Scales confidence according to historical quarterly visit count.
* **Quality Term ($\text{TIR} / 100$):** Quantifies percentage of readings within the euglycemic target range ($70–180\text{ mg/dL}$).

### 3.3 Regularized Residual Calibration
Rather than forcing machine learning to estimate absolute $HbA1c$ from scratch on sparse quarterly visits ($N_{\text{train}} \le 3$), the system predicts the residual deviation from a physiological baseline:

$$\hat{y}_i = \text{GMI}(G_{w, i}) + \bar{\Delta}_{p, \text{train}} + \mathbf{w}_p^T (\mathbf{x}_i - \bar{\mathbf{x}}_{\text{train}})$$

Where:
* $\text{GMI}(G_{w, i}) = 3.31 + 0.02392 \times G_{w, i}$
* $\bar{\Delta}_{p, \text{train}} = \frac{1}{|K_{\text{train}}|} \sum_{k \in K_{\text{train}}} (y_k - \text{GMI}_{w, k})$ is the patient's individual biological offset (erythrocyte glycation bias).
* $\mathbf{w}_p$ is estimated via $L_2$-regularized Ridge regression on mean-centered features $\mathbf{x} = [G_w, CV, TIR]^T$. When $N_{\text{train}}$ is small, Ridge shrinks $\mathbf{w}_p \to \mathbf{0}$, collapsing safely to the biological offset.

---

## 4. Key Experimental Results

Evaluated on the full *T1DiabetesGranada* clinical repository (**122 qualified patients**, **494 paired quarterly macro-windows**, **20,854,761 sensor readings**):

### 4.1 Empirical Cohort Distributions ($N = 494$)
* **Reliability Index ($R$):** Mean = $0.2392$, Median = **$0.2149$**, Range = $[0.0230, 0.7821]$
* **Coefficient of Variation ($CV$):** Mean = $37.62\%$, Median = $37.43\%$, Range = $[19.87\%, 57.02\%]$
* **Time in Range ($TIR$):** Mean = $60.51\%$, Median = $61.91\%$, Range = $[10.94\%, 97.61\%]$

### 4.2 Architecture Benchmark ($R_{\text{threshold}} = 0.0$, 0% Fallback)

| Model Architecture | MAE (%) | RMSE (%) | MAE Improvement vs GMI (%) |
| :--- | :---: | :---: | :---: |
| **1. Standard GMI (Unweighted Mean)** | 0.4098 | 0.4642 | 0.00% (Baseline) |
| **2. Tahara-Shima GMI ($GMI_w$)** | 0.4057 | 0.4589 | +0.99% |
| **3. Individual Biological Offset ($GMI_w + \bar{\Delta}$)** | **0.3137** | **0.3624** | **+23.44%** |
| 4. Regularized Residual Ridge ($\alpha = 10.0$) | 0.7578 | 1.0922 | -84.93% |
| 5. Regularized Residual Ridge ($\alpha = 50.0$) | 0.4275 | 0.5501 | -4.34% |
| **6. Regularized Residual Ridge ($\alpha = 100.0$)** | **0.3711** | **0.4558** | **+9.44%** |

* **Statistical Significance:** Two-sided Wilcoxon Signed-Rank Test between commercial GMI error and Biological Offset error:
  $$W = 77,735.0, \quad p = 8.47 \times 10^{-8} \quad (p < 0.0000001)$$

### 4.3 Reliability Sensitivity & Safety Sweep (Biological Offset Model)

| $R_{\text{Threshold}}$ | Cohort MAE (GMI) | Cohort MAE (Calibrated) | Accuracy Improvement (%) | Fallback Rate (%) | Total Pairs |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.00** | 0.4098% | **0.3137%** | **+23.44%** | 0.00% | 494 |
| **0.05** | 0.4098% | 0.3270% | +20.21% | 5.47% | 494 |
| **0.10** | 0.4098% | 0.3491% | +14.80% | 22.06% | 494 |
| **0.15** | 0.4098% | 0.3578% | +12.68% | 37.45% | 494 |
| **0.20** | 0.4098% | 0.3715% | +9.34% | 47.57% | 494 |
| **0.25** | 0.4098% | 0.3866% | +5.67% | 57.89% | 494 |
| **0.30** | 0.4098% | 0.3938% | +3.90% | 68.42% | 494 |
| **0.35** | 0.4098% | 0.3986% | +2.74% | 77.94% | 494 |
| **0.40** | 0.4098% | 0.4067% | +0.75% | 83.81% | 494 |

* **Clinical Recommendation:** Operating within $R_{\text{threshold}} \in [0.15, 0.20]$ yields a **9.3% to 12.7% cohort-wide accuracy gain**, while routing the ~37% to 48% most volatile or data-deficient quarters back to safe population GMI.

---

## 5. Execution & Reproduction Guide

### Environment Setup
```bash
# Clone the repository
git clone <repo-url> thesis_pipeline
cd thesis_pipeline

# Initialize Python 3.12 virtual environment
python3.12 -m venv venv
source venv/bin/activate

# Install dependencies
pip install numpy pandas scikit-learn scipy
```

### Dataset Ingestion
Place the raw clinical records from the *T1DiabetesGranada* dataset into `data/raw/`:
* `data/raw/Biochemical_parameters.csv`
* `data/raw/Glucose_measurements.csv`

*(Note: Under the Zenodo Data Use Agreement, patient telemetry must remain local and must not be committed to remote version control).*

### Running the Production Experiment
```bash
# Launch background pipeline execution with unbuffered stdout
nohup python3 -u src/run_pipeline.py > logs/experiment_residual.log 2>&1 &

# Monitor execution in real time
tail -f logs/experiment_residual.log
```

Generated outputs will be written automatically to `results/`:
* `results/residual_architectures_benchmark.csv`
* `results/reliability_gating_sweep.csv`

---

## 6. Authorship & Academic Attribution
* **Principal Investigator:** Jorge Quiroz
* **Academic Program:** Master's Program in Engineering, Faculty of Engineering, Universidad de Valparaíso
* **Coursework Evaluation:** *Experimentación en Ingeniería* (November 2026)
* **Clinical Dataset Citation:** Rodríguez-León et al., *Scientific Data* (2023), Zenodo (`doi:10.5281/zenodo.733323`).

