import os
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import LeaveOneOut

warnings.filterwarnings('ignore')

# ==============================================================================
# DYNAMIC PATH RESOLUTION (No hardcoded paths)
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR = BASE_DIR / "logs"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class WindowFeatures:
    patient_id: str
    lab_date: str
    lab_actual: float
    gmi_baseline: float
    g_weighted: float
    cv_pct: float
    tir_pct: float
    wear_time_pct: float
    r_score: float
    is_valid: bool


class GlycemicCalibrationEngine:
    def __init__(self, wear_time_threshold: float = 70.0):
        self.wear_time_threshold = wear_time_threshold

    def compute_tahara_shima(self, df_window: pd.DataFrame, end_date: pd.Timestamp) -> Tuple[float, float, float, float]:
        """
        Calculates Tahara-Shima non-linear temporal weighting:
        50% Days 0-30, 25% Days 31-60, 25% Days 61-90.
        """
        d30 = end_date - pd.Timedelta(days=30)
        d60 = end_date - pd.Timedelta(days=60)
        d90 = end_date - pd.Timedelta(days=90)

        t1 = df_window[df_window['Timestamp'] >= d30]['Measurement']
        t2 = df_window[(df_window['Timestamp'] >= d60) & (df_window['Timestamp'] < d30)]['Measurement']
        t3 = df_window[(df_window['Timestamp'] >= d90) & (df_window['Timestamp'] < d60)]['Measurement']

        m_all = df_window['Measurement'].mean()
        m1 = t1.mean() if len(t1) > 0 else m_all
        m2 = t2.mean() if len(t2) > 0 else m1
        m3 = t3.mean() if len(t3) > 0 else m2

        g_weighted = (0.50 * m1) + (0.25 * m2) + (0.25 * m3)
        
        std_all = df_window['Measurement'].std()
        cv_pct = (std_all / m_all) * 100.0 if m_all > 0 else 0.0
        
        # TIR: 70 - 180 mg/dL
        tir_count = ((df_window['Measurement'] >= 70) & (df_window['Measurement'] <= 180)).sum()
        tir_pct = (tir_count / len(df_window)) * 100.0 if len(df_window) > 0 else 0.0

        # Nominal 15-min sampling over 90 days = 8640 readings
        expected_readings = 90 * 96
        wear_time_pct = min(100.0, (len(df_window) / expected_readings) * 100.0)

        return g_weighted, cv_pct, tir_pct, wear_time_pct

    def compute_reliability_score(self, df_window: pd.DataFrame, n_active: int, tir_pct: float) -> float:
        """
        Calculates Personalized Reliability Index R:
        R = (1 - (sigma / mu)) * (N_active / (4 + delta_N)) * (TIR / 100)
        """
        mu = df_window['Measurement'].mean()
        sigma = df_window['Measurement'].std()
        if mu <= 0 or np.isnan(sigma):
            return 0.0

        stability_term = max(0.0, 1.0 - (sigma / mu))
        delta_n = max(0, 4 - n_active)
        volume_term = min(1.0, n_active / (4.0 + delta_n))
        tir_term = tir_pct / 100.0

        return float(stability_term * volume_term * tir_term)

    def extract_cohort_windows(self, data_path: Path) -> Dict[str, List[WindowFeatures]]:
        bio_file = data_path / "Biochemical_parameters.csv"
        glucose_file = data_path / "Glucose_measurements.csv"

        if not bio_file.exists():
            raise FileNotFoundError(f"Missing file: {bio_file}")
        if not glucose_file.exists():
            raise FileNotFoundError(f"Missing file: {glucose_file}")

        print(f"[*] Ingesting laboratory records from: {bio_file.name}...", flush=True)
        df_bio = pd.read_csv(bio_file)
        
        hba1c_mask = df_bio['Name'].str.strip() == 'Glycated hemoglobin (A1c)'
        df_hba1c = df_bio[hba1c_mask].copy()
        df_hba1c['Reception_date'] = pd.to_datetime(df_hba1c['Reception_date'])
        df_hba1c['Value'] = pd.to_numeric(df_hba1c['Value'], errors='coerce')
        df_hba1c = df_hba1c.dropna(subset=['Value'])

        hba1c_counts = df_hba1c['Patient_ID'].value_counts()
        eligible_patients = set(hba1c_counts[hba1c_counts >= 3].index)
        print(f"[+] Found {len(eligible_patients)} patients with >= 3 HbA1c tests.", flush=True)

        print(f"[*] Ingesting {glucose_file.name} in chunks...", flush=True)
        chunksize = 500000
        eligible_cgm_chunks = []
        for chunk in pd.read_csv(glucose_file, chunksize=chunksize):
            filtered = chunk[chunk['Patient_ID'].isin(eligible_patients)]
            if not filtered.empty:
                eligible_cgm_chunks.append(filtered)

        df_cgm = pd.concat(eligible_cgm_chunks, ignore_index=True)
        print(f"[+] Processing {len(df_cgm):,} continuous glucose records...", flush=True)
        df_cgm['Timestamp'] = pd.to_datetime(df_cgm['Measurement_date'] + ' ' + df_cgm['Measurement_time'])
        df_cgm = df_cgm.sort_values('Timestamp')

        cohort_windows = {}
        print("[*] Slicing 90-day retrospective macro-windows...", flush=True)

        for p_id in eligible_patients:
            p_labs = df_hba1c[df_hba1c['Patient_ID'] == p_id].sort_values('Reception_date')
            p_cgm = df_cgm[df_cgm['Patient_ID'] == p_id]

            if p_cgm.empty:
                continue

            windows = []
            n_active = 0
            for _, lab in p_labs.iterrows():
                l_date = lab['Reception_date']
                l_val = lab['Value']
                start_date = l_date - pd.Timedelta(days=90)

                w_data = p_cgm[(p_cgm['Timestamp'] >= start_date) & (p_cgm['Timestamp'] <= l_date)]
                if w_data.empty:
                    continue

                n_active += 1
                gw, cv, tir, wear = self.compute_tahara_shima(w_data, l_date)
                r_score = self.compute_reliability_score(w_data, n_active, tir)
                gmi = 3.31 + (0.02392 * w_data['Measurement'].mean())

                windows.append(WindowFeatures(
                    patient_id=str(p_id),
                    lab_date=str(l_date.date()),
                    lab_actual=float(l_val),
                    gmi_baseline=float(gmi),
                    g_weighted=float(gw),
                    cv_pct=float(cv),
                    tir_pct=float(tir),
                    wear_time_pct=float(wear),
                    r_score=float(r_score),
                    is_valid=bool(wear >= self.wear_time_threshold)
                ))

            valid_count = sum(1 for w in windows if w.is_valid)
            if valid_count >= 3:
                cohort_windows[str(p_id)] = windows

        print(f"[+] Extraction complete. {len(cohort_windows)} patients met 90-day wear-time criteria.", flush=True)
        return cohort_windows

    def analyze_r_distribution(self, cohort_windows: Dict[str, List[WindowFeatures]]):
        all_r = [w.r_score for windows in cohort_windows.values() for w in windows if w.is_valid]
        all_cv = [w.cv_pct for windows in cohort_windows.values() for w in windows if w.is_valid]
        all_tir = [w.tir_pct for windows in cohort_windows.values() for w in windows if w.is_valid]

        print("\n" + "="*70, flush=True)
        print(f"EMPIRICAL METRIC DISTRIBUTIONS (N = {len(all_r)} PAIRED WINDOWS)", flush=True)
        print("="*70, flush=True)
        print(f"R-Score: Mean={np.mean(all_r):.4f} | Std={np.std(all_r):.4f}", flush=True)
        print(f"         Min={np.min(all_r):.4f} | 25%={np.percentile(all_r, 25):.4f} | Median={np.median(all_r):.4f} | 75%={np.percentile(all_r, 75):.4f} | Max={np.max(all_r):.4f}", flush=True)
        print(f"CV (%):  Mean={np.mean(all_cv):.2f}% | Median={np.median(all_cv):.2f}% | Range=[{np.min(all_cv):.2f}%, {np.max(all_cv):.2f}%]", flush=True)
        print(f"TIR (%): Mean={np.mean(all_tir):.2f}% | Median={np.median(all_tir):.2f}% | Range=[{np.min(all_tir):.2f}%, {np.max(all_tir):.2f}%]", flush=True)

    def evaluate_architectures(self, cohort_windows: Dict[str, List[WindowFeatures]]):
        """
        Evaluates pure unconstrained calibration (R_threshold = 0.0, 0% fallback)
        across different feature representations and regularizations.
        """
        print("\n" + "="*70, flush=True)
        print("UNCONSTRAINED MODEL COMPARISON (R_threshold = 0.0, 0% Fallback)", flush=True)
        print("="*70, flush=True)

        architectures = {
            "Full_Ridge_3feat (Gw, CV, TIR) [Scaled, a=10]": {"features": ["gw", "cv", "tir"], "scale": True, "alpha": 10.0},
            "Full_Ridge_3feat (Gw, CV, TIR) [Scaled, a=1.0]": {"features": ["gw", "cv", "tir"], "scale": True, "alpha": 1.0},
            "Full_Ridge_3feat (Gw, CV, TIR) [Scaled, a=0.1]": {"features": ["gw", "cv", "tir"], "scale": True, "alpha": 0.1},
            "Colab_Ridge_2feat (Gw, CV) [Scaled, a=10]": {"features": ["gw", "cv"], "scale": True, "alpha": 10.0},
            "Individual_Offset (GMI + Mean Historical Bias)": {"features": ["offset"], "scale": False, "alpha": 0.0}
        }

        results = []

        for name, config in architectures.items():
            model_errors = []
            gmi_errors = []

            for p_id, windows in cohort_windows.items():
                valid = [w for w in windows if w.is_valid]
                y = np.array([w.lab_actual for w in valid])
                gmi = np.array([w.gmi_baseline for w in valid])

                if config["features"] == ["offset"]:
                    loo = LeaveOneOut()
                    preds = []
                    for tr, te in loo.split(y):
                        train_bias = np.mean(y[tr] - gmi[tr])
                        preds.append(gmi[te] + train_bias)
                    model_errors.append(mean_absolute_error(y, preds))
                    gmi_errors.append(mean_absolute_error(y, gmi))
                else:
                    feat_map = {"gw": 0, "cv": 1, "tir": 2}
                    indices = [feat_map[f] for f in config["features"]]
                    raw_X = np.array([[w.g_weighted, w.cv_pct, w.tir_pct] for w in valid])
                    X = raw_X[:, indices]

                    loo = LeaveOneOut()
                    preds = []
                    for tr, te in loo.split(X):
                        X_tr, y_tr = X[tr], y[tr]
                        X_te = X[te]

                        if config["scale"]:
                            scaler = StandardScaler()
                            X_tr = scaler.fit_transform(X_tr)
                            X_te = scaler.transform(X_te)

                        clf = Ridge(alpha=config["alpha"])
                        clf.fit(X_tr, y_tr)
                        preds.append(clf.predict(X_te))

                    model_errors.append(mean_absolute_error(y, preds))
                    gmi_errors.append(mean_absolute_error(y, gmi))

            mean_gmi = float(np.mean(gmi_errors))
            mean_model = float(np.mean(model_errors))
            impr = ((mean_gmi - mean_model) / mean_gmi) * 100.0

            results.append({
                "Model_Architecture": name,
                "MAE_GMI": round(mean_gmi, 4),
                "MAE_Calibrated": round(mean_model, 4),
                "Improvement_Pct": round(impr, 2)
            })

        df_arch = pd.DataFrame(results)
        print(df_arch.to_string(index=False), flush=True)

    def run_calibrated_sweep(self, cohort_windows: Dict[str, List[WindowFeatures]], thresholds: np.ndarray, alpha: float = 1.0) -> pd.DataFrame:
        print("\n" + "="*70, flush=True)
        print(f"RELIABILITY SWEEP EXPERIMENT (Alpha={alpha}, Scaled Ridge [Gw, CV, TIR])", flush=True)
        print("="*70, flush=True)
        sweep_data = []

        for r_th in thresholds:
            r_th_round = round(r_th, 2)
            cohort_gmi_err = []
            cohort_calib_err = []
            fallbacks = 0
            total_predictions = 0

            for p_id, windows in cohort_windows.items():
                valid = [w for w in windows if w.is_valid]
                X = np.array([[w.g_weighted, w.cv_pct, w.tir_pct] for w in valid])
                y = np.array([w.lab_actual for w in valid])
                gmi = np.array([w.gmi_baseline for w in valid])
                r_scores = np.array([w.r_score for w in valid])

                loo = LeaveOneOut()
                calib_preds = []
                for tr_idx, te_idx in loo.split(X):
                    total_predictions += 1
                    if r_scores[te_idx] < r_th:
                        calib_preds.append(gmi[te_idx])
                        fallbacks += 1
                    else:
                        scaler = StandardScaler()
                        X_tr = scaler.fit_transform(X[tr_idx])
                        X_te = scaler.transform(X[te_idx])

                        clf = Ridge(alpha=alpha)
                        clf.fit(X_tr, y[tr_idx])
                        calib_preds.append(clf.predict(X_te))

                cohort_gmi_err.append(mean_absolute_error(y, gmi))
                cohort_calib_err.append(mean_absolute_error(y, np.array(calib_preds)))

            mean_gmi = float(np.mean(cohort_gmi_err))
            mean_calib = float(np.mean(cohort_calib_err))
            improvement = ((mean_gmi - mean_calib) / mean_gmi) * 100.0 if mean_gmi > 0 else 0.0

            sweep_data.append({
                "R_Threshold": r_th_round,
                "Cohort_MAE_GMI": round(mean_gmi, 4),
                "Cohort_MAE_Calibrated": round(mean_calib, 4),
                "MAE_Improvement_Pct": round(improvement, 2),
                "Fallback_Pct": round((fallbacks / total_predictions) * 100.0, 2),
                "Total_Pairs": total_predictions
            })

        return pd.DataFrame(sweep_data)


if __name__ == "__main__":
    print(f"[*] Detected project root: {BASE_DIR}", flush=True)
    print(f"[*] Reading data from:        {DATA_DIR}", flush=True)
    print(f"[*] Saving results to:       {RESULTS_DIR}", flush=True)

    engine = GlycemicCalibrationEngine(wear_time_threshold=70.0)
    
    # 1. Ingestion & extraction
    cohort_data = engine.extract_cohort_windows(DATA_DIR)

    if cohort_data:
        # 2. Analyze true R distributions
        engine.analyze_r_distribution(cohort_data)

        # 3. Benchmark model architectures with 0% fallback
        engine.evaluate_architectures(cohort_data)

        # 4. Sweep realistic thresholds (0.00 to 0.40)
        r_range = np.arange(0.00, 0.45, 0.05)
        df_sweep = engine.run_calibrated_sweep(cohort_data, r_range, alpha=1.0)

        print("\n" + "="*70, flush=True)
        print("RELIABILITY SWEEP RESULTS SUMMARY", flush=True)
        print("="*70, flush=True)
        print(df_sweep.to_string(index=False), flush=True)
        
        out_csv = RESULTS_DIR / "v2_calibrated_sweep_results.csv"
        df_sweep.to_csv(out_csv, index=False)
        print(f"\n[+] Results saved successfully to: {out_csv}", flush=True)
