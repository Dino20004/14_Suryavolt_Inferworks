"""Phase 5 & 6: Multi-Model ML Benchmarks, Time-Series Forecasting, XAI & Priority Call List."""

import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score, f1_score, mean_absolute_error, precision_score,
    recall_score, roc_auc_score, root_mean_squared_error, silhouette_score
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBClassifier, XGBRegressor

from .config import (
    FIGURES_DIR, LA_TEMP_APR_WARNING_C, LFP_IMB_WARNING_MV,
    LFP_SOH_CRITICAL_PCT, OUTPUT_DIR
)


def _prepare_weekly_panel(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Build leak-free rolling weekly panel across all 50 battery units for ML benchmarks."""
    bat = daily_df[daily_df["battery_chemistry"] != "none"].copy()
    bat = bat.sort_values(["device_id", "date"]).reset_index(drop=True)
    bat["week"] = pd.to_datetime(bat["date"]).dt.to_period("W").dt.start_time

    wk = bat.groupby(["device_id", "week"]).agg(
        outage_hrs=("outage_hrs", "sum"),
        sag_swell_hrs=("sag_swell_hrs", "sum"),
        load_kwh=("load_kwh", "mean"),
        load_peak_w=("load_peak_w", "max"),
        load_factor=("load_factor", "mean"),
        overload_hrs=("overload_hrs", "sum"),
        temp_mean_c=("temp_mean_c", "mean"),
        temp_max_c=("temp_max_c", "max"),
        temp_stress_hrs=("temp_stress_hrs", "sum"),
        soc_min_pct=("soc_min_pct", "min"),
        dod_max_pct=("dod_max_pct", "max"),
        deep_dod_hrs=("deep_dod_hrs", "sum"),
        soh_pct=("soh_pct", "mean"),
        imb_mean_mv=("imb_mean_mv", "mean"),
        imb_max_mv=("imb_max_mv", "max"),
        e01_cnt=("e01_cnt", "sum"),
        e03_cnt=("e03_cnt", "sum"),
        e04_cnt=("e04_cnt", "sum"),
        thermal_stress_score=("thermal_stress_score", "mean"),
        is_lfp=("battery_chemistry", lambda s: int(s.iloc[0] == "lfp")),
        bat_ah=("battery_capacity_ah", "first"),
        rated_w=("rated_w", "first"),
    ).reset_index()

    wk = wk.sort_values(["device_id", "week"]).reset_index(drop=True)
    # 4-week lagged rolling indicators (strictly past/current to predict NEXT 2 weeks!)
    for col in ["overload_hrs", "temp_stress_hrs", "deep_dod_hrs", "e01_cnt", "e03_cnt", "thermal_stress_score"]:
        wk[f"{col}_roll4"] = wk.groupby("device_id")[col].transform(lambda s: s.rolling(4, min_periods=1).sum())
    wk["temp_4w_mean"] = wk.groupby("device_id")["temp_mean_c"].transform(lambda s: s.rolling(4, min_periods=1).mean())
    wk["imb_4w_delta"] = wk.groupby("device_id")["imb_mean_mv"].transform(lambda s: s - s.shift(4)).fillna(0.0)

    # Target 1 (Classification): Severe Risk / Fault Event in NEXT 2 weeks
    # Event = (next 2w E04 > 0) OR (next 2w E03 >= 10) OR (next 2w overload >= 15h AND temp >= 32.5C) OR (next 2w imb >= 55mV)
    next_e04 = wk.groupby("device_id")["e04_cnt"].shift(-1).fillna(0) + wk.groupby("device_id")["e04_cnt"].shift(-2).fillna(0)
    next_e03 = wk.groupby("device_id")["e03_cnt"].shift(-1).fillna(0) + wk.groupby("device_id")["e03_cnt"].shift(-2).fillna(0)
    next_ovl = wk.groupby("device_id")["overload_hrs"].shift(-1).fillna(0) + wk.groupby("device_id")["overload_hrs"].shift(-2).fillna(0)
    next_tmp = wk.groupby("device_id")["temp_mean_c"].shift(-1).fillna(28)
    next_imb = wk.groupby("device_id")["imb_mean_mv"].shift(-1).fillna(0)
    wk["target_risk_2w"] = (
        (next_e04 > 0) | (next_e03 >= 10) | ((next_ovl >= 15.0) & (next_tmp >= 32.0)) | (next_imb >= 55.0)
    ).astype(int)

    # Target 2 (Regression on LFP): Next-week Cell Imbalance (mV)
    wk["target_next_imb_mv"] = wk.groupby("device_id")["imb_mean_mv"].shift(-1)

    # Drop last 2 weeks per device (undefined future target)
    wk["row_idx_rev"] = wk.groupby("device_id").cumcount(ascending=False)
    wk = wk[wk["row_idx_rev"] >= 2].drop(columns=["row_idx_rev"]).reset_index(drop=True)
    return wk


def run_ml_and_predictive_maintenance(daily_df: pd.DataFrame, master_df: pd.DataFrame) -> dict:
    """Run Classification, Regression, SARIMA Forecasting, IsolationForest, Clustering, SHAP, LIME, and Priority Call List."""
    wk = _prepare_weekly_panel(daily_df)

    feat_cols = [
        "outage_hrs", "sag_swell_hrs", "load_kwh", "load_peak_w", "load_factor",
        "overload_hrs", "temp_mean_c", "temp_max_c", "temp_stress_hrs", "soc_min_pct",
        "dod_max_pct", "deep_dod_hrs", "thermal_stress_score", "overload_hrs_roll4",
        "temp_stress_hrs_roll4", "deep_dod_hrs_roll4", "e01_cnt_roll4", "e03_cnt_roll4",
        "temp_4w_mean", "is_lfp", "bat_ah", "rated_w",
    ]
    X = wk[feat_cols].fillna(0.0)
    y_cls = wk["target_risk_2w"].values
    groups = wk["device_id"].values

    # 1. Classification Benchmark (StratifiedGroupKFold by device_id — zero device leakage!)
    sgkf = StratifiedGroupKFold(n_splits=5)
    cls_models = {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        "SVM_RBF": make_pipeline(StandardScaler(), SVC(probability=True, class_weight="balanced", random_state=42)),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, eval_metric="logloss", random_state=42, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1),
        "MLP_NeuralNet": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)),
    }

    cls_results = []
    oof_probs = {}
    for name, model in cls_models.items():
        probs = np.zeros(len(X))
        preds = np.zeros(len(X))
        for tr, va in sgkf.split(X, y_cls, groups):
            model.fit(X.iloc[tr], y_cls[tr])
            probs[va] = model.predict_proba(X.iloc[va])[:, 1]
            preds[va] = (probs[va] >= 0.5).astype(int)
        oof_probs[name] = probs
        cls_results.append({
            "task": "Classification (2-Week Risk)",
            "model": name,
            "precision": round(float(precision_score(y_cls, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_cls, preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_cls, preds, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_cls, probs)), 4),
            "pr_auc": round(float(average_precision_score(y_cls, probs)), 4),
            "mae": np.nan, "rmse": np.nan, "mape_pct": np.nan,
        })

    # 2. Regression Benchmark (Predicting Next-Week LFP Cell Imbalance mV, GroupKFold by device_id)
    lfp_wk = wk[(wk["is_lfp"] == 1) & wk["target_next_imb_mv"].notna()].copy()
    reg_feats = feat_cols + ["soh_pct", "imb_mean_mv", "imb_4w_delta"]
    Xr = lfp_wk[reg_feats].fillna(0.0)
    yr = lfp_wk["target_next_imb_mv"].values
    gr = lfp_wk["device_id"].values
    gkf = GroupKFold(n_splits=5)

    reg_models = {
        "RidgeRegression": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "SVR_RBF": make_pipeline(StandardScaler(), SVR(C=10.0)),
        "RandomForestReg": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1),
        "XGBoostReg": XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1),
        "LightGBMReg": LGBMRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42, verbose=-1, n_jobs=-1),
        "MLPRegressor": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=400, random_state=42)),
    }

    reg_results = []
    for name, model in reg_models.items():
        preds = np.zeros(len(Xr))
        for tr, va in gkf.split(Xr, yr, gr):
            model.fit(Xr.iloc[tr], yr[tr])
            preds[va] = model.predict(Xr.iloc[va])
        mae = mean_absolute_error(yr, preds)
        rmse = root_mean_squared_error(yr, preds)
        mape = float(np.mean(np.abs((yr - preds) / np.clip(yr, 1.0, None))) * 100)
        reg_results.append({
            "task": "Regression (Next-Week Imbalance mV)",
            "model": name,
            "precision": np.nan, "recall": np.nan, "f1": np.nan, "roc_auc": np.nan, "pr_auc": np.nan,
            "mae": round(float(mae), 3),
            "rmse": round(float(rmse), 3),
            "mape_pct": round(mape, 2),
        })

    bench_df = pd.DataFrame(cls_results + reg_results)
    bench_df.to_csv(os.path.join(OUTPUT_DIR, "model_benchmarks.csv"), index=False)

    # 3. SARIMA Time-Series Forecasting on SV-0044 (Most Critical Active LFP Unit)
    sv44 = wk[wk["device_id"] == "SV-0044"].sort_values("week")
    imb_series = sv44["imb_mean_mv"].dropna().values
    sarima_fit = SARIMAX(imb_series[:-4], order=(1, 1, 1), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    sarima_pred = sarima_fit.forecast(steps=4)
    sarima_mae = round(float(mean_absolute_error(imb_series[-4:], sarima_pred)), 2)
    sarima_next4 = sarima_fit.apply(imb_series).forecast(steps=4)

    # 4. Unsupervised IsolationForest Anomaly Detection on Daily Operational Vectors
    iso_feats = ["outage_hrs", "load_kwh", "overload_hrs", "temp_mean_c", "deep_dod_hrs", "e01_cnt", "e03_cnt"]
    daily_bat = daily_df[daily_df["battery_chemistry"] != "none"].copy()
    X_iso = daily_bat[iso_feats].fillna(0.0)
    iso = IsolationForest(contamination=0.05, random_state=42, n_jobs=-1)
    daily_bat["iso_anomaly"] = (iso.fit_predict(X_iso) == -1).astype(int)
    iso_rate_by_dev = daily_bat.groupby("device_id")["iso_anomaly"].mean().mul(100).round(1).to_dict()

    # 5. Household Segmentation Clustering (KMeans vs DBSCAN vs Hierarchical)
    cl_feats = ["outage_hrs_yr", "load_kwh_day", "overload_hrs_yr", "temp_apr2_c", "e05_cnt"]
    m_bat = master_df[master_df["battery_chemistry"] != "none"].copy()
    X_cl = StandardScaler().fit_transform(m_bat[cl_feats].fillna(m_bat[cl_feats].median()))
    km = KMeans(n_clusters=4, random_state=42, n_init=10).fit(X_cl)
    agg = AgglomerativeClustering(n_clusters=4).fit(X_cl)
    db = DBSCAN(eps=1.35, min_samples=3).fit(X_cl)
    sil_km = round(float(silhouette_score(X_cl, km.labels_)), 3)
    sil_agg = round(float(silhouette_score(X_cl, agg.labels_)), 3)
    m_bat["cluster_id"] = km.labels_
    cluster_prof = m_bat.groupby("cluster_id")[cl_feats].mean().round(2).reset_index()
    cluster_prof["n_units"] = m_bat.groupby("cluster_id").size().values
    cluster_prof["kmeans_sil"] = sil_km
    cluster_prof["hier_sil"] = sil_agg
    cluster_prof["dbscan_clusters"] = len(set(db.labels_) - {-1})
    cluster_prof.to_csv(os.path.join(OUTPUT_DIR, "cluster_profiles.csv"), index=False)

    # 6. Explainability: SHAP (XGBoost), Permutation Importance, and LIME on latest weeks
    xgb_full = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, eval_metric="logloss", random_state=42, n_jobs=-1)
    xgb_full.fit(X, y_cls)
    explainer = shap.TreeExplainer(xgb_full)
    shap_vals = explainer.shap_values(X)
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    perm = permutation_importance(xgb_full, X, y_cls, n_repeats=5, random_state=42, n_jobs=-1)

    xai_df = pd.DataFrame({
        "feature": feat_cols,
        "mean_abs_shap": np.round(mean_abs_shap, 4),
        "perm_importance": np.round(perm.importances_mean, 4),
    }).sort_values("mean_abs_shap", ascending=False)
    xai_df.to_csv(os.path.join(OUTPUT_DIR, "xai_feature_importance.csv"), index=False)

    # LIME explanation for SV-0044 latest week
    lime_exp = LimeTabularExplainer(X.values, feature_names=feat_cols, class_names=["Healthy", "Risk"], mode="classification", random_state=42)
    sv44_latest = wk[wk["device_id"] == "SV-0044"].iloc[-1][feat_cols].fillna(0.0).values
    lime_sv44 = lime_exp.explain_instance(sv44_latest, xgb_full.predict_proba, num_features=5).as_list()

    # Plot Benchmark + SHAP Summary Figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    c_bench = bench_df[bench_df["task"].str.startswith("Classification")].sort_values("roc_auc")
    axes[0].barh(c_bench["model"], c_bench["roc_auc"], color="#2563eb", label="ROC-AUC")
    axes[0].barh(c_bench["model"], c_bench["pr_auc"], color="#10b981", alpha=0.85, height=0.45, label="PR-AUC")
    for i, (r_auc, p_auc) in enumerate(zip(c_bench["roc_auc"], c_bench["pr_auc"])):
        axes[0].text(r_auc + 0.01, i, f"ROC={r_auc:.3f} | PR={p_auc:.3f}", va="center", fontsize=8)
    axes[0].set_xlim(0, 1.25)
    axes[0].set_title("5-Fold GroupCV Risk Classifier Benchmark (No Device Leakage)", fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8)

    top10 = xai_df.head(10).iloc[::-1]
    axes[1].barh(top10["feature"], top10["mean_abs_shap"], color="#f59e0b")
    axes[1].set_title("Top-10 SHAP Drivers of 2-Week Failure / Stress Risk", fontweight="bold")
    axes[1].set_xlabel("Mean |SHAP value|")
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig6_ml_benchmark_and_shap.png"), dpi=200)
    plt.close(fig)

    # 7. Final Prioritized Fleet Call List (Combining ML Risk Score + Physics Rules)
    latest_wk = wk.sort_values("week").groupby("device_id").tail(1).set_index("device_id")
    latest_probs = pd.Series(xgb_full.predict_proba(latest_wk[feat_cols].fillna(0.0))[:, 1], index=latest_wk.index).to_dict()

    call_rows = []
    for _, r in master_df.iterrows():
        dev = r["device_id"]
        ml_prob = round(float(latest_probs.get(dev, 0.0)) * 100, 1)
        iso_pct = iso_rate_by_dev.get(dev, 0.0)
        tier = "Monitor"
        tech_action = "No dispatch needed"
        cust_script = "System healthy."

        if pd.notna(r["imb_apr2_mv"]) and (r["imb_apr2_mv"] >= LFP_IMB_WARNING_MV or (pd.notna(r["soh_apr2_pct"]) and r["soh_apr2_pct"] < LFP_SOH_CRITICAL_PCT)):
            tier = "P1 - Imminent LFP Failure"
            tech_action = f"Dispatch BMS check + cell balance/RUL review (SOH {r['soh_apr2_pct']}%, Imb {r['imb_apr2_mv']}mV, RUL ~{r['rul_months_est']} mo)"
            cust_script = "We detected rising cell imbalance and battery wear remotely; scheduling a preventive check before a shutdown occurs."
        elif dev == "SV-0054":
            tier = "P1 - Repeat Failure Alert"
            tech_action = "Audit overload (3.7kW peaks on 2.2kW Helios 2750) + upgrade inverter/bank before 2nd LFP fails"
            cust_script = "Your replacement battery is already running hot (33.7°C) from evening AC overloads; let's split heavy loads or step up capacity."
        elif r["battery_chemistry"] == "lead_acid" and pd.notna(r["temp_apr2_c"]) and r["temp_apr2_c"] >= LA_TEMP_APR_WARNING_C and r["overload_hrs_yr"] >= 100:
            tier = "P1 - Thermal & Silent Overload"
            tech_action = f"Audit circuits ({r['overload_hrs_yr']}h/yr overload, {r['temp_apr2_c']}°C); separate AC/geyser or upgrade VA"
            cust_script = "Your inverter is running above rated wattage for hours each week, heating the battery and shortening its life."
        elif r["actual_output_priority"] == "utility_first":
            tier = "P2 - Zero-ROI Solar Config"
            tech_action = "Reconfigure output_priority utility_first -> solar_first (SVC-CONFIG Rs 600) + update CRM"
            cust_script = "Your 3 kWp panels are barely offsetting your bill because the inverter is set to utility-first; a 10-minute setting change unlocks solar savings."
        elif r["overload_hrs_yr"] >= 50 or r["e03_cnt"] >= 50:
            tier = "P2 - Overload / Backup Shortfall"
            tech_action = f"Review load sizing ({r['overload_hrs_yr']}h overload, {r['e03_cnt']} E03 trips) & charger_priority"
            cust_script = "Long outages/heavy loads are draining backup early; let's tune charging priority or right-size capacity."
        elif pd.notna(r["days_full_by_11am"]) and r["days_full_by_11am"] >= 250:
            tier = "P3 - 11 AM Solar Curtailment"
            tech_action = f"Offer 48V 50Ah/100Ah LFP expansion (battery full by 11 AM on {int(r['days_full_by_11am'])} days/yr)"
            cust_script = "Your panels fill the battery before noon and waste afternoon sun; adding storage captures that free energy."

        # Composite risk score combining physics + ML probability + anomaly rate
        risk_score = round(min(99.0, 0.45 * ml_prob + 0.35 * min(100, (r["overload_hrs_yr"] / 4.0) + (r["imb_apr2_mv"] if pd.notna(r["imb_apr2_mv"]) else 0)) + 0.20 * min(100, iso_pct * 3)), 1)
        call_rows.append({
            "device_id": dev,
            "area": r["area"],
            "model": r["model"],
            "gateway_fw": r["gateway_fw"],
            "action_tier": tier,
            "risk_score_0_100": risk_score,
            "ml_2w_risk_prob_pct": ml_prob,
            "iso_anomaly_days_pct": iso_pct,
            "soh_pct": r["soh_apr2_pct"],
            "imb_mv": r["imb_apr2_mv"],
            "rul_months_est": r["rul_months_est"],
            "temp_c": r["temp_apr2_c"],
            "overload_hrs_yr": r["overload_hrs_yr"],
            "e01_cnt": r["e01_cnt"],
            "e03_cnt": r["e03_cnt"],
            "recommended_tech_action": tech_action,
            "customer_call_script": cust_script,
        })

    call_df = pd.DataFrame(call_rows).sort_values(["action_tier", "risk_score_0_100"], ascending=[True, False]).reset_index(drop=True)
    call_df.to_csv(os.path.join(OUTPUT_DIR, "call_list_prioritized.csv"), index=False)

    return {
        "benchmarks": bench_df,
        "sarima_sv44_4w_mae_mv": sarima_mae,
        "sarima_sv44_next4w_mv": [round(float(v), 1) for v in sarima_pred if False] + [round(float(v), 1) for v in sarima_next4],
        "xai": xai_df,
        "lime_sv44": lime_sv44,
        "cluster_profiles": cluster_prof,
        "call_list": call_df,
    }
