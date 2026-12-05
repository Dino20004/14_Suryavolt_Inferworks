"""Phase 4: Advanced Physics & Behavioral Feature Engineering (Daily + Device Master)."""

import os
import numpy as np
import pandas as pd
from .config import (
    GRID_OUTAGE_VOLT_THRESHOLD_V,
    GRID_SAG_LOW_V,
    GRID_SWELL_HIGH_V,
    LFP_SOH_EOL_PCT,
    OUTPUT_DIR,
    TEMP_STRESS_C,
)


def build_features(full_df: pd.DataFrame, devices_rec: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build two feature tables:
      1) daily_df (~19,700 device-days): time-series features for forecasting, ML risk modeling, anomaly detection.
      2) master_df (54 devices): comprehensive health, physics, behavioral, and economic KPIs.
    """
    dt_h = 5.0 / 60.0
    dev_map = devices_rec.set_index("device_id")

    df = full_df.copy()
    df["date"] = df["timestamp"].dt.floor("D")
    df["hour"] = df["timestamp"].dt.hour
    df["rated_w"] = df["device_id"].map(dev_map["rated_w"])
    df["bat_ah"] = df["device_id"].map(dev_map["battery_capacity_ah"])
    df["pv_wp"] = df["device_id"].map(dev_map["pv_capacity_wp"])
    df["sys_v"] = df["device_id"].map(dev_map["system_voltage_v"])
    df["chem"] = df["device_id"].map(dev_map["battery_chemistry"])

    df["is_outage"] = (df["grid_voltage_v"] < GRID_OUTAGE_VOLT_THRESHOLD_V).fillna(False)
    df["is_sag_swell"] = (~df["is_outage"]) & (
        (df["grid_voltage_v"] < GRID_SAG_LOW_V) | (df["grid_voltage_v"] > GRID_SWELL_HIGH_V)
    )
    df["is_overload"] = (df["load_power_w"] > df["rated_w"]).fillna(False)
    df["is_temp_stress"] = (df["battery_temp_c"] > TEMP_STRESS_C).fillna(False)
    df["is_deep_dod"] = (df["battery_soc_pct"] < 20.0).fillna(False)
    df["is_day"] = df["hour"].between(6, 17)
    df["is_night"] = ~df["is_day"]
    df["e01"] = df["fault_code"] == "E01"
    df["e03"] = df["fault_code"] == "E03"
    df["e04"] = df["fault_code"] == "E04"
    df["e05"] = df["fault_code"] == "E05"

    # Daily aggregation
    g = df.groupby(["device_id", "date"], sort=True)
    daily = pd.DataFrame({
        "n_obs": g.size(),
        "outage_hrs": g["is_outage"].sum() * dt_h,
        "sag_swell_hrs": g["is_sag_swell"].sum() * dt_h,
        "vac_std": g["grid_voltage_v"].std(),
        "load_kwh": g["load_power_w"].sum() * dt_h / 1000.0,
        "load_mean_w": g["load_power_w"].mean(),
        "load_peak_w": g["load_power_w"].max(),
        "load_p95_w": g["load_power_w"].quantile(0.95),
        "grid_import_kwh": df["grid_power_w"].clip(lower=0).groupby([df["device_id"], df["date"]]).sum() * dt_h / 1000.0,
        "grid_export_kwh": (-df["grid_power_w"].clip(upper=0)).groupby([df["device_id"], df["date"]]).sum() * dt_h / 1000.0,
        "pv_kwh": g["pv_power_w"].sum() * dt_h / 1000.0,
        "overload_hrs": g["is_overload"].sum() * dt_h,
        "temp_mean_c": g["battery_temp_c"].mean(),
        "temp_max_c": g["battery_temp_c"].max(),
        "temp_stress_hrs": g["is_temp_stress"].sum() * dt_h,
        "soc_min_pct": g["battery_soc_pct"].min(),
        "dod_max_pct": 100.0 - g["battery_soc_pct"].min(),
        "deep_dod_hrs": g["is_deep_dod"].sum() * dt_h,
        "soh_pct": g["battery_soh_pct"].mean(),
        "imb_mean_mv": g["cell_imbalance_mv"].mean(),
        "imb_max_mv": g["cell_imbalance_mv"].max(),
        "cycle_max": g["cycle_count"].max(),
        "chg_hrs": (df["battery_status"] == "charging").groupby([df["device_id"], df["date"]]).sum() * dt_h,
        "dsg_hrs": (df["battery_status"] == "discharging").groupby([df["device_id"], df["date"]]).sum() * dt_h,
        "idle_hrs": (df["battery_status"] == "idle").groupby([df["device_id"], df["date"]]).sum() * dt_h,
        "e01_cnt": g["e01"].sum(),
        "e03_cnt": g["e03"].sum(),
        "e04_cnt": g["e04"].sum(),
        "e05_cnt": g["e05"].sum(),
    }).reset_index()

    # Day vs Night load
    day_load = df[df["is_day"]].groupby(["device_id", "date"])["load_power_w"].sum() * dt_h / 1000.0
    night_load = df[df["is_night"]].groupby(["device_id", "date"])["load_power_w"].sum() * dt_h / 1000.0
    daily = daily.merge(day_load.rename("day_load_kwh"), on=["device_id", "date"], how="left")
    daily = daily.merge(night_load.rename("night_load_kwh"), on=["device_id", "date"], how="left")

    # Join static metadata & engineered ratios
    daily = daily.merge(
        devices_rec[["device_id", "area", "area_type", "system_type", "model", "rated_w", "battery_chemistry", "battery_capacity_ah", "pv_capacity_wp", "actual_output_priority", "actual_charger_priority"]],
        on="device_id", how="left"
    )
    daily["load_factor"] = daily["load_mean_w"] / daily["rated_w"].clip(lower=1)
    daily["peak_to_rated"] = daily["load_peak_w"] / daily["rated_w"].clip(lower=1)
    daily["solar_self_suff"] = np.where(daily["load_kwh"] > 0.1, (daily["pv_kwh"] / daily["load_kwh"]).clip(upper=1.5), 0.0)
    daily["idle_ratio"] = daily["idle_hrs"] / 24.0
    daily["thermal_stress_score"] = np.clip((daily["temp_mean_c"] - 28.0) / 10.0, 0, 1.5) + np.clip(daily["temp_stress_hrs"] / 8.0, 0, 1.5)

    # Device-level Master Table (all 54 devices)
    master_rows = []
    for dev_id, d in df.groupby("device_id"):
        meta = dev_map.loc[dev_id]
        d = d.sort_values("timestamp").reset_index(drop=True)
        dd = daily[daily["device_id"] == dev_id].sort_values("date")
        d_apr2 = d[d["timestamp"] >= "2026-04-16"]
        d_may25 = d[d["timestamp"] < "2025-06-01"]

        # Discrete outage events
        is_out = d["is_outage"].values
        starts = is_out & (~np.roll(is_out, 1))
        starts[0] = is_out[0]
        n_out = int(starts.sum())
        if n_out > 0:
            gid = np.cumsum(starts)
            durs = pd.Series(gid[is_out]).value_counts().values * 5.0
            med_out_min = float(np.median(durs))
            p90_out_min = float(np.quantile(durs, 0.90))
            max_out_min = float(np.max(durs))
            pct_le10m = float((durs <= 10).mean() * 100)
            pct_gt60m = float((durs > 60).mean() * 100)
        else:
            med_out_min = p90_out_min = max_out_min = pct_le10m = pct_gt60m = 0.0

        # Effective Ah capacity & internal R proxy (per 12V block)
        eff_ah_q1 = eff_ah_q4 = r12_may = r12_apr = soh_slope_mo = imb_slope_mo = rul_months = np.nan
        if meta["battery_chemistry"] != "none":
            is_dsg = (d["battery_status"] == "discharging") & (d["battery_current_a"] > 1.0) & d["battery_soc_pct"].notna()
            run_id = (is_dsg != is_dsg.shift(1, fill_value=False)).cumsum()

            def _est_ah(mask):
                sub = d[is_dsg & mask]
                ests = []
                for _, g_run in sub.groupby(run_id[is_dsg & mask]):
                    if len(g_run) >= 3:
                        dsoc = g_run["battery_soc_pct"].iloc[0] - g_run["battery_soc_pct"].iloc[-1]
                        if dsoc >= 5.0:
                            ah = g_run["battery_current_a"].iloc[:-1].sum() * dt_h
                            ests.append(ah / (dsoc / 100.0))
                return float(np.median(ests)) if ests else np.nan

            eff_ah_q1 = _est_ah(d["timestamp"] < "2025-08-01")
            eff_ah_q4 = _est_ah(d["timestamp"] >= "2026-02-01")

            n12 = meta["system_voltage_v"] / 12.0
            v_oc = (12.6 if meta["battery_chemistry"] == "lead_acid" else 13.2) * n12
            for label_mask, target in [(d_may25, "may"), (d[d["timestamp"] >= "2026-04-01"], "apr")]:
                s = label_mask[(label_mask["battery_status"] == "discharging") & (label_mask["battery_current_a"] > 5) & (label_mask["battery_soc_pct"].between(50, 95))]
                val = float(((v_oc - s["battery_voltage_v"]) / s["battery_current_a"] / n12).median()) if len(s) >= 5 else np.nan
                if target == "may":
                    r12_may = val
                else:
                    r12_apr = val

        # Post-replacement or full-year LFP SOH/imbalance linear slope & physics RUL
        soh_end = float(d_apr2["battery_soh_pct"].mean()) if d_apr2["battery_soh_pct"].notna().any() else np.nan
        imb_end = float(d_apr2["cell_imbalance_mv"].mean()) if d_apr2["cell_imbalance_mv"].notna().any() else np.nan
        imb_max = float(d["cell_imbalance_mv"].max()) if d["cell_imbalance_mv"].notna().any() else np.nan
        if meta["battery_chemistry"] == "lfp":
            # Compute slope on latest battery pack (post-replacement if replaced mid-year)
            rep_ts = meta["battery_replaced_midyear"]
            dd_pack = dd[dd["date"] >= pd.to_datetime(rep_ts)] if pd.notna(rep_ts) else dd
            dd_pack = dd_pack.dropna(subset=["soh_pct"])
            if len(dd_pack) >= 14:
                x_mo = (dd_pack["date"] - dd_pack["date"].min()).dt.days / 30.44
                soh_slope_mo = float(np.polyfit(x_mo, dd_pack["soh_pct"], 1)[0])
                imb_clean = dd_pack.dropna(subset=["imb_mean_mv"])
                if len(imb_clean) >= 14:
                    x_mo_i = (imb_clean["date"] - imb_clean["date"].min()).dt.days / 30.44
                    imb_slope_mo = float(np.polyfit(x_mo_i, imb_clean["imb_mean_mv"], 1)[0])
                if soh_slope_mo < -0.02:
                    rul_months = max(0.0, (soh_end - LFP_SOH_EOL_PCT) / abs(soh_slope_mo))
                else:
                    rul_months = 120.0

        # Solar curtailment
        days_full_11 = np.nan
        if meta["system_type"] == "solar_hybrid":
            dfull = d[(d["hour"].between(6, 17)) & (d["battery_soc_pct"] >= 99)]
            ff = dfull.groupby(dfull["timestamp"].dt.date)["hour"].min()
            days_full_11 = int((ff <= 11).sum()) if len(ff) > 0 else 0

        master_rows.append({
            "device_id": dev_id,
            "area": meta["area"],
            "area_type": meta["area_type"],
            "lat": meta["lat"],
            "lon": meta["lon"],
            "system_type": meta["system_type"],
            "model": meta["model"],
            "sku": meta["sku"],
            "rated_va": meta["rated_va"],
            "rated_w": meta["rated_w"],
            "system_voltage_v": meta["system_voltage_v"],
            "battery_chemistry": meta["battery_chemistry"],
            "battery_capacity_ah": meta["battery_capacity_ah"],
            "pv_capacity_wp": meta["pv_capacity_wp"],
            "gateway_fw": meta["gateway_fw"],
            "app_connected": meta["app_connected"],
            "install_date": meta["install_date"],
            "battery_install_date": meta["battery_install_date"],
            "actual_output_priority": meta["actual_output_priority"],
            "actual_charger_priority": meta["actual_charger_priority"],
            "metadata_stale_priority": meta["metadata_stale_priority"],
            "battery_replaced_midyear": meta["battery_replaced_midyear"],
            "outages_yr": n_out,
            "outage_hrs_yr": round(float(d["is_outage"].sum() * dt_h), 1),
            "med_out_min": round(med_out_min, 1),
            "p90_out_min": round(p90_out_min, 1),
            "max_out_min": round(max_out_min, 1),
            "pct_out_le10m": round(pct_le10m, 1),
            "pct_out_gt60m": round(pct_gt60m, 1),
            "sag_swell_hrs_yr": round(float(d["is_sag_swell"].sum() * dt_h), 1),
            "load_kwh_day": round(float(d["load_power_w"].mean() * 24 / 1000.0), 2) if d["load_power_w"].notna().any() else np.nan,
            "load_p95_w": round(float(d["load_power_w"].quantile(0.95)), 0) if d["load_power_w"].notna().any() else np.nan,
            "load_max_w": round(float(d["load_power_w"].max()), 0) if d["load_power_w"].notna().any() else np.nan,
            "grid_import_kwh_day": round(float(d["grid_power_w"].clip(lower=0).mean() * 24 / 1000.0), 2),
            "grid_export_kwh_day": round(float((-d["grid_power_w"].clip(upper=0)).mean() * 24 / 1000.0), 2),
            "pv_kwh_day": round(float(d["pv_power_w"].mean() * 24 / 1000.0), 2),
            "pv_yield_kwh_kwp_day": round(float(d["pv_power_w"].mean() * 24 / meta["pv_capacity_wp"]), 2) if meta["pv_capacity_wp"] > 0 else np.nan,
            "overload_hrs_yr": round(float(d["is_overload"].sum() * dt_h), 1),
            "temp_apr2_c": round(float(d_apr2["battery_temp_c"].mean()), 1) if d_apr2["battery_temp_c"].notna().any() else np.nan,
            "temp_max_c": round(float(d["battery_temp_c"].max()), 1) if d["battery_temp_c"].notna().any() else np.nan,
            "temp_gt35_hrs_yr": round(float(d["is_temp_stress"].sum() * dt_h), 1),
            "deep_dod20_hrs_yr": round(float(d["is_deep_dod"].sum() * dt_h), 1),
            "soh_apr2_pct": round(soh_end, 1) if pd.notna(soh_end) else np.nan,
            "imb_apr2_mv": round(imb_end, 1) if pd.notna(imb_end) else np.nan,
            "imb_max_mv": round(imb_max, 0) if pd.notna(imb_max) else np.nan,
            "soh_slope_pct_mo": round(soh_slope_mo, 3) if pd.notna(soh_slope_mo) else np.nan,
            "imb_slope_mv_mo": round(imb_slope_mo, 2) if pd.notna(imb_slope_mo) else np.nan,
            "rul_months_est": round(rul_months, 1) if pd.notna(rul_months) else np.nan,
            "eff_ah_q1": round(eff_ah_q1, 1) if pd.notna(eff_ah_q1) else np.nan,
            "eff_ah_q4": round(eff_ah_q4, 1) if pd.notna(eff_ah_q4) else np.nan,
            "r12_may_ohm": round(r12_may, 4) if pd.notna(r12_may) else np.nan,
            "r12_apr_ohm": round(r12_apr, 4) if pd.notna(r12_apr) else np.nan,
            "cycle_end": float(d["cycle_count"].dropna().iloc[-1]) if d["cycle_count"].notna().any() else np.nan,
            "e01_cnt": int(d["e01"].sum()),
            "e03_cnt": int(d["e03"].sum()),
            "e04_cnt": int(d["e04"].sum()),
            "e05_cnt": int(d["e05"].sum()),
            "days_full_by_11am": days_full_11,
        })

    master_df = pd.DataFrame(master_rows)
    daily.to_parquet(os.path.join(OUTPUT_DIR, "daily_features.parquet"), index=False)
    master_df.to_csv(os.path.join(OUTPUT_DIR, "device_master.csv"), index=False)
    return daily, master_df
