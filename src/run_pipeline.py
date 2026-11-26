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
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import LeaveOneOut
from scipy.stats import wilcoxon

warnings.filterwarnings('ignore')

# ==============================================================================
# DYNAMIC PATH RESOLUTION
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
    gmi_standard: float
    gmi_weighted: float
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
        
        tir_count = ((df_window['Measurement'] >= 70) & (df_window['Measurement'] <= 180)).sum()
        tir_pct = (tir_count / len(df_window)) * 100.0 if len(df_window) > 0 else 0.0

        expected_readings = 90 * 96
        wear_time_pct = min(100.0, (len(df_window) / expected_readings) * 100.0)

        return g_weighted, cv_pct, tir_pct, wear_time_pct

    def compute_reliability_score(self, df_window: pd.DataFrame, n_active: int, tir_pct: float) -> float:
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

        if not bio_file.exists() or not glucose_file.exists():
            raise FileNotFoundError(f"Missing clinical CSV files in {data_path}")

        print(f"[*] Ingesting laboratory ground truth from: {bio_file.name}...", flush=True)
        df_bio = pd.read_csv(bio_file)
        
        hba1c_mask = df_bio['Name'].str.strip() == 'Glycated hemoglobin (A1c)'
        df_hba1c = df_bio[hba1c_mask].copy()
        df_hba1c['Reception_date'] = pd.to_datetime(df_hba1c['Reception_date'])
        df_hba1c['Value'] = pd.to_numeric(df_hba1c['Value'], errors='coerce')
        df_hba1c = df_hba1c.dropna(subset=['Value'])

        hba1c_counts = df_hba1c['Patient_ID'].value_counts()
        eligible_patients = set(hba1c_counts[hba1c_counts >= 3].index)
        print(f"[+] Found {len(eligible_patients)} patients with >= 3 longitudinal HbA1c tests.", flush=True)

        print(f"[*] Streaming {glucose_file.name} in 500k-row chunks...", flush=True)
        chunksize = 500000
        eligible_cgm_chunks = []
        for chunk in pd.read_csv(glucose_file, chunksize=chunksize):
            filtered = chunk[chunk['Patient_ID'].isin(eligible_patients)]
            if not filtered.empty:
                eligible_cgm_chunks.append(filtered)

        df_cgm = pd.concat(eligible_cgm_chunks, ignore_index=True)
        print(f"[+] Combined timestamps for {len(df_cgm):,} continuous glucose readings...", flush=True)
        df_cgm['Timestamp'] = pd.to_datetime(df_cgm['Measurement_date'] + ' ' + df_cgm['Measurement_time'])
        df_cgm = df_cgm.sort_values('Timestamp')

        cohort_windows = {}
        print("[*] Slicing retrospective 90-day macro-windows...", flush=True)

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
                
                gmi_std = 3.31 + (0.02392 * w_data['Measurement'].mean())
                gmi_w = 3.31 + (0.02392 * gw)

                windows.append(WindowFeatures(
                    patient_id=str(p_id),
                    lab_date=str(l_date.date()),
                    lab_actual=float(l_val),
                    gmi_standard=float(gmi_std),
                    gmi_weighted=float(gmi_w),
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

        print(f"[+] Final cohort: {len(cohort_windows)} patients with >= 3 quarters meeting >= 70% wear-time.", flush=True)
        return cohort_windows

    def evaluate_residual_architectures(self, cohort_windows: Dict[str, List[WindowFeatures]]) -> Tuple[pd.DataFrame, float]:
        print("\n" + "="*80, flush=True)
        print("RESIDUAL ARCHITECTURE BENCHMARK (R_threshold = 0.0, 0% Fallback)", flush=True)
        print("="*80, flush=True)

        models = [
            "1. Standard GMI (Unweighted Mean)",
            "2. Tahara-Shima GMI (GMI_w)",
            "3. Individual Biological Offset (GMI_w + Delta_mean)",
            "4. Regularized Residual Ridge (GMI_w + Delta_mean + Ridge, a=10.0)",
            "5. Regularized Residual Ridge (GMI_w + Delta_mean + Ridge, a=50.0)",
            "6. Regularized Residual Ridge (GMI_w + Delta_mean + Ridge, a=100.0)"
        ]

        errors_mae = {m: [] for m in models}
        errors_rmse = {m: [] for m in models}
        all_y_true = []
        all_gmi_pred = []
        all_offset_pred = []

        for p_id, windows in cohort_windows.items():
            valid = [w for w in windows if w.is_valid]
            y = np.array([float(w.lab_actual) for w in valid])
            gmi_std = np.array([float(w.gmi_standard) for w in valid])
            gmi_w = np.array([float(w.gmi_weighted) for w in valid])
            X = np.array([[float(w.g_weighted), float(w.cv_pct), float(w.tir_pct)] for w in valid])

            errors_mae["1. Standard GMI (Unweighted Mean)"].append(mean_absolute_error(y, gmi_std))
            errors_rmse["1. Standard GMI (Unweighted Mean)"].append(np.sqrt(mean_squared_error(y, gmi_std)))

            errors_mae["2. Tahara-Shima GMI (GMI_w)"].append(mean_absolute_error(y, gmi_w))
            errors_rmse["2. Tahara-Shima GMI (GMI_w)"].append(np.sqrt(mean_squared_error(y, gmi_w)))

            loo = LeaveOneOut()
            preds_offset = []
            preds_ridge_10 = []
            preds_ridge_50 = []
            preds_ridge_100 = []

            for tr, te in loo.split(y):
                delta_tr = y[tr] - gmi_w[tr]
                mean_delta = float(np.mean(delta_tr))
                
                # Force scalar float
                pred_off = float(gmi_w[te][0] + mean_delta)
                preds_offset.append(pred_off)

                residual_target = delta_tr - mean_delta
                X_tr, X_te = X[tr], X[te]

                scaler = StandardScaler()
                X_tr_scaled = scaler.fit_transform(X_tr)
                X_te_scaled = scaler.transform(X_te)

                r10 = Ridge(alpha=10.0, fit_intercept=False)
                r10.fit(X_tr_scaled, residual_target)
                preds_ridge_10.append(float(pred_off + r10.predict(X_te_scaled)[0]))

                r50 = Ridge(alpha=50.0, fit_intercept=False)
                r50.fit(X_tr_scaled, residual_target)
                preds_ridge_50.append(float(pred_off + r50.predict(X_te_scaled)[0]))

                r100 = Ridge(alpha=100.0, fit_intercept=False)
                r100.fit(X_tr_scaled, residual_target)
                preds_ridge_100.append(float(pred_off + r100.predict(X_te_scaled)[0]))

            errors_mae["3. Individual Biological Offset (GMI_w + Delta_mean)"].append(mean_absolute_error(y, np.array(preds_offset)))
            errors_rmse["3. Individual Biological Offset (GMI_w + Delta_mean)"].append(np.sqrt(mean_squared_error(y, np.array(preds_offset))))

            errors_mae["4. Regularized Residual Ridge (GMI_w + Delta_mean + Ridge, a=10.0)"].append(mean_absolute_error(y, np.array(preds_ridge_10)))
            errors_rmse["4. Regularized Residual Ridge (GMI_w + Delta_mean + Ridge, a=10.0)"].append(np.sqrt(mean_squared_error(y, np.array(preds_ridge_10))))

            errors_mae["5. Regularized Residual Ridge (GMI_w + Delta_mean + Ridge, a=50.0)"].append(mean_absolute_error(y, np.array(preds_ridge_50)))
            errors_rmse["5. Regularized Residual Ridge (GMI_w + Delta_mean + Ridge, a=50.0)"].append(np.sqrt(mean_squared_error(y, np.array(preds_ridge_50))))

            errors_mae["6. Regularized Residual Ridge (GMI_w + Delta_mean + Ridge, a=100.0)"].append(mean_absolute_error(y, np.array(preds_ridge_100)))
            errors_rmse["6. Regularized Residual Ridge (GMI_w + Delta_mean + Ridge, a=100.0)"].append(np.sqrt(mean_squared_error(y, np.array(preds_ridge_100))))

            all_y_true.extend(y.tolist())
            all_gmi_pred.extend(gmi_std.tolist())
            all_offset_pred.extend(preds_offset)

        # Statistical Significance Test with Exception Safety
        p_val = 1.0
        try:
            arr_y = np.array(all_y_true, dtype=float).flatten()
            arr_gmi = np.array(all_gmi_pred, dtype=float).flatten()
            arr_off = np.array(all_offset_pred, dtype=float).flatten()
            
            err_gmi = np.abs(arr_y - arr_gmi)
            err_off = np.abs(arr_y - arr_off)
            
            res = wilcoxon(err_gmi, err_off, alternative='greater')
            stat_val = float(np.ravel(res.statistic)[0])
            p_val = float(np.ravel(res.pvalue)[0])
            print(f"\n[+] Wilcoxon Signed-Rank Test: Statistic={stat_val:.1f}, p-value={p_val:.2e}", flush=True)
        except Exception as e:
            print(f"\n[!] Note on Wilcoxon test: {e}", flush=True)

        gmi_base_mae = np.mean(errors_mae["1. Standard GMI (Unweighted Mean)"])
        summary = []
        for m in models:
            mae_m = float(np.mean(errors_mae[m]))
            rmse_m = float(np.mean(errors_rmse[m]))
            impr_pct = ((gmi_base_mae - mae_m) / gmi_base_mae) * 100.0
            summary.append({
                "Model_Architecture": m,
                "MAE (%)": round(mae_m, 4),
                "RMSE (%)": round(rmse_m, 4),
                "MAE_Improvement_vs_GMI (%)": round(impr_pct, 2)
            })

        df_res = pd.DataFrame(summary)
        print(df_res.to_string(index=False), flush=True)
        return df_res, p_val

    def run_reliability_sweep(self, cohort_windows: Dict[str, List[WindowFeatures]], thresholds: np.ndarray) -> pd.DataFrame:
        print("\n" + "="*80, flush=True)
        print("RELIABILITY INDEX (R) SENSITIVITY SWEEP (BIOLOGICAL OFFSET MODEL)", flush=True)
        print("="*80, flush=True)

        sweep_data = []

        for r_th in thresholds:
            r_th_round = round(float(r_th), 2)
            cohort_gmi_err = []
            cohort_calib_err = []
            fallbacks = 0
            total_predictions = 0

            for p_id, windows in cohort_windows.items():
                valid = [w for w in windows if w.is_valid]
                y = np.array([float(w.lab_actual) for w in valid])
                gmi_std = np.array([float(w.gmi_standard) for w in valid])
                gmi_w = np.array([float(w.gmi_weighted) for w in valid])
                r_scores = np.array([float(w.r_score) for w in valid])

                loo = LeaveOneOut()
                calib_preds = []

                for tr_idx, te_idx in loo.split(y):
                    total_predictions += 1
                    if r_scores[te_idx][0] < r_th:
                        calib_preds.append(float(gmi_std[te_idx][0]))
                        fallbacks += 1
                    else:
                        mean_delta = float(np.mean(y[tr_idx] - gmi_w[tr_idx]))
                        calib_preds.append(float(gmi_w[te_idx][0] + mean_delta))

                cohort_gmi_err.append(mean_absolute_error(y, gmi_std))
                cohort_calib_err.append(mean_absolute_error(y, np.array(calib_preds)))

            mean_gmi = float(np.mean(cohort_gmi_err))
            mean_calib = float(np.mean(cohort_calib_err))
            improvement = ((mean_gmi - mean_calib) / mean_gmi) * 100.0 if mean_gmi > 0 else 0.0

            sweep_data.append({
                "R_Threshold": r_th_round,
                "MAE_GMI": round(mean_gmi, 4),
                "MAE_Calibrated": round(mean_calib, 4),
                "MAE_Improvement_Pct": round(improvement, 2),
                "Fallback_Rate_Pct": round((fallbacks / total_predictions) * 100.0, 2),
                "Total_Evaluated_Pairs": total_predictions
            })

        df_sweep = pd.DataFrame(sweep_data)
        print(df_sweep.to_string(index=False), flush=True)
        return df_sweep


if __name__ == "__main__":
    print(f"[*] Detected project root: {BASE_DIR}", flush=True)
    print(f"[*] Reading data from:        {DATA_DIR}", flush=True)
    print(f"[*] Saving results to:       {RESULTS_DIR}", flush=True)

    engine = GlycemicCalibrationEngine(wear_time_threshold=70.0)
    
    cohort_data = engine.extract_cohort_windows(DATA_DIR)

    if cohort_data:
        df_models, p_val = engine.evaluate_residual_architectures(cohort_data)
        models_csv = RESULTS_DIR / "residual_architectures_benchmark.csv"
        df_models.to_csv(models_csv, index=False)

        r_range = np.arange(0.00, 0.45, 0.05)
        df_sweep = engine.run_reliability_sweep(cohort_data, r_range)
        sweep_csv = RESULTS_DIR / "reliability_gating_sweep.csv"
        df_sweep.to_csv(sweep_csv, index=False)

        print(f"\n[+] Results successfully exported to: {RESULTS_DIR}", flush=True)
