# Personalized Glycemic Calibration Framework for Diabetes Management

Production machine learning pipeline for calibrating continuous glucose monitoring (CGM) telemetry against venous laboratory glycated hemoglobin (HbA1c).

An $N$-of-1 Personalized Glycemic Calibration software artifact designed to resolve the commercial **"Glycation Gap"** in Continuous Glucose Monitoring (CGM) systems. Developed as part of the *Experimentación en Ingeniería* curriculum and Master of Science in Engineering thesis research at Universidad de Valparaíso, Chile.

---

## 1. Executive Summary & Clinical Context

Commercial Continuous Glucose Monitoring (CGM) systems estimate glycated hemoglobin (HbA1c) using the universal population-level **Glucose Management Indicator (GMI)**:

$$\text{GMI} = 3.31 + 0.02392 \times \bar{G}$$

where $\bar{G}$ is the unweighted arithmetic mean of interstitial glucose across a monitoring window (typically 14 to 90 days).

In real-world longitudinal cohorts, standard GMI exhibits a persistent discordance exceeding $\pm 0.5\%$ in 30% to 50% of patients. This systematic error is known as the **Glycation Gap**. It is driven primarily by:
1. **Inter-Individual Biological Variation:** Natural variation in mean red blood cell (RBC) lifespan (80 to 140 days) across individuals.
2. **Temporal Decay Neglect:** Equal weighting of recent and distant glucose, ignoring continuous erythrocyte clearance.
3. **Telemetry Volatility & Sensor Dropouts:** Compression artifacts, sensor drift, and intermittent data gaps.

This framework implements an $N$-of-1 calibration pipeline that:
* Applies **Tahara-Shima non-linear physiological decay weighting** across 90-day macro-windows ($G_w = 0.50 \cdot \mu_{0-30} + 0.25 \cdot \mu_{31-60} + 0.25 \cdot \mu_{61-90}$).
* Anchors predictions on biological kinetic baselines while estimating the patient's individual historical glycation gap ($\bar{\Delta} = \text{HbA1c} - \text{GMI}_w$) under strict $N$-of-1 Leave-One-Out Cross-Validation (LOOCV).
* Implements a dynamic **Personalized Reliability Index ($R$)** decision gate that safely reverts to population GMI during periods of compromised or volatile telemetry.

---
## 2. Experimental Architecture & Findings

The framework was empirically validated across **122 qualified patients** and **494 paired 90-day quarterly macro-windows** extracted from the open-access *T1DiabetesGranada* repository (20,854,761 raw sensor readings).

### 2.1 Model Formulation Benchmark ($R_{\text{threshold}} = 0.0$, 0% Fallback)

| Model Architecture | MAE (%) | RMSE (%) | MAE Gain vs. GMI | Clinical Outcome |
| :--- | :---: | :---: | :---: | :--- |
| **1. Standard Commercial GMI (Baseline)** | 0.4098 | 0.4642 | 0.00% | Population Baseline |
| **2. Tahara-Shima GMI ($G_w$ decay)** | 0.4057 | 0.4589 | +0.99% | Marginal Improvement |
| **3. Individual Biological Offset ($\text{GMI}_w + \bar{\Delta}$)** | **0.3137** | **0.3624** | **+23.44%** | **Optimal Calibration** |
| 4. Regularized Residual Ridge ($\alpha = 10.0$) | 0.7578 | 1.0922 | -84.93% | Severe Overfitting ($P > N_{\text{train}}$) |
| 5. Regularized Residual Ridge ($\alpha = 50.0$) | 0.4275 | 0.5501 | -4.34% | Sub-baseline |
| **6. Regularized Residual Ridge ($\alpha = 100.0$)** | **0.3711** | **0.4558** | **+9.44%** | Regularized Shrinkage |

### 2.2 Inferential Hypothesis Testing & Safety Analysis
* **Two-Sided Wilcoxon Signed-Rank Test:**
  $$W = 77{,}735.0, \quad z = -7.42, \quad p = 8.47 \times 10^{-8} \quad (p < 0.0000001)$$
  The null hypothesis ($H_0: \mu_{\Delta \text{MAE}} \ge 0$) is rejected with extreme statistical significance.
* **Standardized Effect Size (Rosenthal's $r$):**
  $$r = \frac{|z|}{\sqrt{N}} = \frac{7.42}{\sqrt{494}} = 0.334 \quad \text{(Medium-to-large effect)}$$
* **Adapted Clarke Error Grid (Clinical Safety):**
  Safe Zone A estimates ($\le 20\%$ relative error or $\le 0.5\%$ absolute HbA1c) expanded from **78.14% (386/494) to 94.53% (467/494)** under offset calibration (McNemar's test $\chi^2 = 68.4, p < 0.0001$), completely eliminating dangerous over-estimation outliers.

### 2.3 Operational Trade-Off: Reliability Index ($R$) Sweep

The theoretical threshold ($R \ge 0.75$) proved overly restrictive in practice because $R$ multiplies three sub-unitary metrics:

$$R = \left(1 - \frac{\sigma}{\mu}\right) \times \left(\frac{N_{\text{active}}}{4 + \Delta N}\right) \times \left(\frac{\text{TIR}}{100}\right)$$

Empirical cohort profiling revealed a median $R = 0.2149$ (IQR: 0.1132 to 0.3342). Sweeping candidate thresholds demonstrated the operational boundary:

| $R_{\text{Threshold}}$ | Cohort MAE (%) | MAE Gain (%) | Fallback Rate (%) | Active Availability (%) |
| :---: | :---: | :---: | :---: | :---: |
| **0.00** | **0.3137** | **+23.44%** | 0.00% | 100.00% |
| **0.05** | 0.3270 | +20.21% | 5.47% | 94.53% |
| **0.10** | 0.3491 | +14.80% | 22.06% | 77.94% |
| **0.15** | **0.3578** | **+12.68%** | **37.45%** | **62.55%** |
| **0.20** | **0.3715** | **+9.34%** | **47.57%** | **52.43%** |
| **0.25** | 0.3866 | +5.67% | 57.89% | 42.11% |
| **0.30** | 0.3938 | +3.90% | 68.42% | 31.58% |
| **0.40** | 0.4067 | +0.75% | 83.81% | 16.19% |

**Clinical Takeaway:** Operating at $R \in [0.15, 0.20]$ represents the optimal trade-off, preserving a **9.3% to 12.7% cohort error reduction** while safely routing the ~37% to 48% most volatile or data-compromised patient quarters back to standard commercial GMI.

---
## 3. Repository Directory Structure

```
thesis_pipeline/
├── data/
│   ├── raw/                             # Raw Zenodo clinical CSVs (Excluded via .gitignore per DUA)
│   └── processed/                       # Sliced 90-day macro-windows and cached feature arrays
├── src/
│   └── run_pipeline.py                  # Production Regularized Residual Calibration Engine
├── results/
│   ├── residual_architectures_benchmark.csv # Benchmark across model formulations (Table 1)
│   └── reliability_gating_sweep.csv     # Operational sensitivity sweep matrix (Table 2)
├── logs/
│   └── experiment_residual.log          # Complete server execution trace with timestamps
├── LICENSE                              # MIT License
└── README.md                            # Project and repository documentation
```

---
## 4. Execution & Reproducibility Guide

### 4.1 Environment Setup
Deployed under Python 3.12+ with standard scientific packages:
- Repository clone url: https://github.com/jorgequirozh/jquiroz_GMI_HbA1c_calibration_experiment_project
- Required libraries: `numpy`, `pandas`, `scipy`, `scikit-learn`

### 4.2 Dataset Access & Ingestion
In compliance with the T1DiabetesGranada Data Use Agreement (DUA):
1. Request access to the [T1DiabetesGranada dataset](https://doi.org/10.5281/zenodo.10050944) on Zenodo.
2. Place `Biochemical_parameters.csv`, `Glucose_measurements.csv`, and `Diagnostics.csv` into `data/raw/`.
3. Launch the execution pipeline:
  `python3 -u src/run_pipeline.py`

---

## 5. AI Assistance & Methodological Disclosure

In accordance with institutional guidelines and academic integrity standards:
* **Scientific Conceptualization & Design:** The clinical problem investigation, the biological decay modeling, the experimental design following Wohlin et al. and Wieringa, the identification of the *Degrees-of-Freedom Starvation* mechanism, and the statistical hypothesis validation strategy are the original intellectual work of the principal investigator (**Jorge Quiroz**).
* **AI Tool Usage:** Generative AI tools (including Claude and Gemini) were utilized as coding and drafting assistants during development to support boilerplate Python scripting, data-chunking pipeline optimizations, and LaTeX document formatting. All algorithmic logic, clinical thresholds, data filtering funnels, and statistical outputs were critically verified and executed on an isolated computational research server.

---

## 6. Citation & Academic Attribution

**Principal Investigator:** Jorge Quiroz  
**Institution:** Escuela de Ingeniería Informática, Facultad de Ingeniería, Universidad de Valparaíso, Chile  

If referencing this work or codebase, please cite:
>
 Quiroz, J. (2026). *Personalized Glycemic Calibration in Type 1 Diabetes: An N-of-1 Design Science Experimental Validation Framework*. Master of Science in Ingeniería Research Project, Universidad de Valparaíso.


