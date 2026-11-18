import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import LeaveOneOut
import warnings
warnings.filterwarnings('ignore')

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
        
        # TIR: 70 to 180 mg/dL
        tir_count = ((df_window['Measurement'] >= 70) & (df_window['Measurement'] <= 180)).sum()
        tir_pct = (tir_count / len(df_window)) * 100.0 if len(df_window) > 0 else 0.0

        # Sensor wear-time (15-min sampling = 96 readings/day over 90 days = 8640 readings)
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

    def extract_cohort_windows(self, data_dir: str) -> Dict[str, List[WindowFeatures]]:
        print("[*] Loading Biochemical_parameters.csv...")
        bio_path = os.path.join(data_dir, "Biochemical_parameters.csv")
        df_bio = pd.read_csv(bio_path)
        
        # Filter strictly for HbA1c
        hba1c_mask = df_bio['Name'].str.strip() == 'Glycated hemoglobin (A1c)'
        df_hba1c = df_bio[hba1c_mask].copy()
        df_hba1c['Reception_date'] = pd.to_datetime(df_hba1c['Reception_date'])
        df_hba1c['Value'] = pd.to_numeric(df_hba1c['Value'], errors='coerce')
        df_hba1c = df_hba1c.dropna(subset=['Value'])

        # Identify eligible patients with at least 3 HbA1c tests
        hba1c_counts = df_hba1c['Patient_ID'].value_counts()
        eligible_patients = set(hba1c_counts[hba1c_counts >= 3].index)
        print(f"[+] Found {len(eligible_patients)} patients with >= 3 HbA1c readings.")

        print("[*] Ingesting Glucose_measurements.csv (filtering in chunks for speed)...")
        glucose_path = os.path.join(data_dir, "Glucose_measurements.csv")
        
        # Read in chunks to avoid memory bottlenecks on RHEL
        chunksize = 500000
        eligible_cgm_chunks = []
        
        for chunk in pd.read_csv(glucose_path, chunksize=chunksize):
            filtered_chunk = chunk[chunk['Patient_ID'].isin(eligible_patients)]
            if not filtered_chunk.empty:
                eligible_cgm_chunks.append(filtered_chunk)

        if not eligible_cgm_chunks:
            print("[-] No overlapping glucose records found for eligible patients.")
            return {}

        df_cgm = pd.concat(eligible_cgm_chunks, ignore_index=True)
        print(f"[+] Combining timestamps for {len(df_cgm):,} glucose readings...")
        df_cgm['Timestamp'] = pd.to_datetime(df_cgm['Measurement_date'] + ' ' + df_cgm['Measurement_time'])
        df_cgm = df_cgm.sort_values('Timestamp')

        cohort_windows = {}
        print("[*] Slicing 90-day retrospective windows...")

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

        print(f"[+] Extraction complete. {len(cohort_windows)} patients met all 90-day wear-time criteria.")
        return cohort_windows

    def run_threshold_sweep(self, cohort_windows: Dict[str, List[WindowFeatures]], thresholds: np.ndarray, alpha: float = 10.0) -> pd.DataFrame:
        print("[*] Running N-of-1 Ridge LOOCV & Reliability Sweep...")
        sweep_data = []

        for r_th in thresholds:
            r_th_round = round(r_th, 2)
            cohort_gmi_err = []
            cohort_calib_err = []
            fallbacks = 0
            total_predictions = 0

            for p_id, windows in cohort_windows.items():
                valid = [w for w in windows if w.is_valid]
                if len(valid) < 3:
                    continue

                X = np.array([[w.g_weighted, w.cv_pct, w.tir_pct] for w in valid])
                y = np.array([w.lab_actual for w in valid])
                gmi = np.array([w.gmi_baseline for w in valid])
                r_scores = np.array([w.r_score for w in valid])

                loo = LeaveOneOut()
                calib_preds = []
                for tr_idx, te_idx in loo.split(X):
                    total_predictions += 1
                    # Safety fallback rule
                    if r_scores[te_idx] < r_th:
                        calib_preds.append(gmi[te_idx])
                        fallbacks += 1
                    else:
                        clf = Ridge(alpha=alpha)
                        clf.fit(X[tr_idx], y[tr_idx])
                        calib_preds.append(clf.predict(X[te_idx]))

                cohort_gmi_err.append(mean_absolute_error(y, gmi))
                cohort_calib_err.append(mean_absolute_error(y, np.array(calib_preds)))

            if total_predictions > 0:
                mean_gmi = float(np.mean(cohort_gmi_err))
                mean_calib = float(np.mean(cohort_calib_err))
                improvement = ((mean_gmi - mean_calib) / mean_gmi) * 100.0 if mean_gmi > 0 else 0.0

                sweep_data.append({
                    "R_Threshold": r_th_round,
                    "Cohort_MAE_GMI": round(mean_gmi, 4),
                    "Cohort_MAE_Calibrated": round(mean_calib, 4),
                    "MAE_Improvement_Pct": round(improvement, 2),
                    "Fallback_Pct": round((fallbacks / total_predictions) * 100.0, 2),
                    "Total_Evaluated_Pairs": total_predictions
                })

        return pd.DataFrame(sweep_data)


if __name__ == "__main__":
    DATA_DIR = os.path.expanduser("~/thesis_pipeline/data/raw")
    RESULTS_DIR = os.path.expanduser("~/thesis_pipeline/results")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    engine = GlycemicCalibrationEngine(wear_time_threshold=70.0)
    
    # 1. Extract windows
    cohort_data = engine.extract_cohort_windows(DATA_DIR)

    if cohort_data:
        # 2. Sweep R from 0.40 to 0.85
        r_range = np.arange(0.40, 0.90, 0.05)
        df_results = engine.run_threshold_sweep(cohort_data, r_range, alpha=10.0)

        # 3. Output results
        print("\n" + "="*70)
        print("EXPERIMENT RESULTS: RELIABILITY THRESHOLD SENSITIVITY")
        print("="*70)
        print(df_results.to_string(index=False))
        
        out_csv = os.path.join(RESULTS_DIR, "reliability_sweep_results.csv")
        df_results.to_csv(out_csv, index=False)
        print(f"\n[+] Results saved successfully to {out_csv}")
