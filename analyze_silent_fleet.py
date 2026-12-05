"""
Suryavolt Power Systems — The Silent Fleet End-to-End Analytics Pipeline
======================================================================
Unifies all 54 connected telemetry units (12 fw 1.x + 42 fw 2.x), cleans
impossible sentinel values and clock glitches, evaluates device health and
early-warning failure signatures, ranks all 12 Bengaluru areas, and exports
clean decision tables for Meera, Dinesh, Kavya, and Rohan.
"""

import glob
import os
import numpy as np
import pandas as pd

DATA_DIR = r"C:\Users\dinod\Downloads\silent_fleet_data\silent_fleet_data"
TEL_DIR = os.path.join(DATA_DIR, "telemetry")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

devices = pd.read_csv(os.path.join(DATA_DIR, "devices.csv")).set_index("device_id")
catalogue = pd.read_csv(os.path.join(DATA_DIR, "catalogue.csv"))


def load_and_clean_unit(fp: str):
    df = pd.read_csv(fp, low_memory=False)
    dev_id = os.path.basename(fp).replace(".csv", "")
    is_fw1 = "ts" in df.columns

    if is_fw1:
        out = pd.DataFrame({
            "device_id": dev_id,
            "timestamp": pd.to_datetime(df["ts"], unit="s", utc=True)
            .dt.tz_convert("Asia/Kolkata")
            .dt.tz_localize(None),
            "grid_voltage_v": pd.to_numeric(df["vac_in"], errors="coerce"),
            "grid_power_w": pd.to_numeric(df["p_grid"], errors="coerce"),
            "pv_power_w": pd.to_numeric(df["p_pv"], errors="coerce"),
            "load_power_w": pd.to_numeric(df["p_out"], errors="coerce"),
            "battery_voltage_v": pd.to_numeric(df["vbat"], errors="coerce"),
            # fw 1.x uses +ibat for charging; fw 2.x uses +battery_current_a for discharging
            "battery_current_a": -pd.to_numeric(df["ibat"], errors="coerce"),
            "battery_soc_pct": pd.to_numeric(df["soc"], errors="coerce"),
            "battery_soh_pct": pd.to_numeric(df["soh"], errors="coerce"),
            "battery_temp_c": (pd.to_numeric(df["tbat"], errors="coerce") - 32.0) * 5.0 / 9.0,
            "cell_imbalance_mv": pd.to_numeric(df["dv_cell"], errors="coerce"),
            "battery_status": df["state"].map({"CHG": "charging", "DSG": "discharging", "IDLE": "idle"}),
            "fault_code_raw": df["err"].astype("Int64").astype(str).replace("<NA>", np.nan),
            "cycle_count": pd.to_numeric(df["cyc"], errors="coerce"),
        })
        err_map = {"0": "E00", "1": "E01", "2": "E02", "3": "E03", "4": "E04", "5": "E05", "6": "E06"}
        out["fault_code"] = out["fault_code_raw"].map(
            lambda x: err_map.get(str(x), f"UNKNOWN_{x}") if pd.notna(x) else np.nan
        )
    else:
        out = df.copy()
        out["timestamp"] = pd.to_datetime(out["timestamp"])
        out["fault_code_raw"] = out["fault_code"].astype(str)

    n_raw = len(out)
    # Remove RTC glitch timestamps outside study window (e.g. SV-0054 2000-01-01 block)
    out = out[
        (out["timestamp"] >= "2025-05-01 00:00:00")
        & (out["timestamp"] <= "2026-04-30 23:55:00")
    ].copy()
    n_bad_ts = n_raw - len(out)

    # Sort and deduplicate
    out = out.sort_values("timestamp")
    n_dups = int(out["timestamp"].duplicated(keep="first").sum())
    out = out.drop_duplicates(subset=["timestamp"], keep="first").reset_index(drop=True)

    # Null impossible sentinel values (255% SOC, -40C/-40F temp)
    bad_soc_mask = (out["battery_soc_pct"] < 0) | (out["battery_soc_pct"] > 100)
    n_bad_soc = int(bad_soc_mask.sum())
    out.loc[bad_soc_mask, "battery_soc_pct"] = np.nan

    bad_temp_mask = (out["battery_temp_c"] < -10) | (out["battery_temp_c"] > 80)
    n_bad_temp = int(bad_temp_mask.sum())
    out.loc[bad_temp_mask, "battery_temp_c"] = np.nan

    return out, {
        "device_id": dev_id,
        "format": "fw1" if is_fw1 else "fw2",
        "n_raw": n_raw,
        "n_bad_ts": n_bad_ts,
        "n_dups": n_dups,
        "n_bad_soc": n_bad_soc,
        "n_bad_temp": n_bad_temp,
        "n_clean": len(out),
        "coverage_pct": round(len(out) / 105120 * 100, 2),
    }


def main():
    csv_files = sorted(glob.glob(os.path.join(TEL_DIR, "SV-*.csv")))
    dfs, audits = [], []
    for fp in csv_files:
        d, a = load_and_clean_unit(fp)
        dfs.append(d)
        audits.append(a)

    full_df = pd.concat(dfs, ignore_index=True)
    audit_df = pd.DataFrame(audits)
    audit_df.to_csv(os.path.join(OUT_DIR, "data_cleaning_audit.csv"), index=False)

    # Per-device diagnostics
    dev_rows = []
    dt_h = 5.0 / 60.0
    for dev_id, d in full_df.groupby("device_id"):
        meta = devices.loc[dev_id]
        d = d.sort_values("timestamp").reset_index(drop=True)
        d_apr2 = d[d["timestamp"] >= "2026-04-16"]

        is_out = (d["grid_voltage_v"] < 150).fillna(False)
        out_starts = is_out & (~is_out.shift(1, fill_value=False))
        n_out = int(out_starts.sum())
        out_hrs = float(is_out.sum() * dt_h)

        fc = d["fault_code"].value_counts().to_dict()
        ovl_hrs = (
            float((d["load_power_w"] > meta["rated_w"]).sum() * dt_h)
            if pd.notna(meta["rated_w"]) and d["load_power_w"].notna().any()
            else 0.0
        )

        # Actual priority check for solar_hybrid
        actual_out, actual_chg, full_11_days = None, None, np.nan
        if meta["system_type"] == "solar_hybrid":
            dpv = d[(d["pv_power_w"] > 200) & (d["grid_voltage_v"] > 180) & (d["load_power_w"] > 100)]
            gshare = float((dpv["grid_power_w"] / dpv["load_power_w"].clip(lower=1)).median()) if len(dpv) > 10 else np.nan
            nchg = float((d[(d["pv_power_w"] < 10) & (d["grid_voltage_v"] > 180)]["battery_status"] == "charging").mean() * 100)
            actual_out = "utility_first" if (pd.notna(gshare) and gshare > 0.8) else "solar_first"
            actual_chg = "solar_and_utility" if nchg > 2.0 else "solar_only"
            day_full = d[(d["timestamp"].dt.hour.between(6, 17)) & (d["battery_soc_pct"] >= 99)]
            ff = day_full.groupby(day_full["timestamp"].dt.date)["timestamp"].apply(lambda s: s.dt.hour.min())
            full_11_days = int((ff <= 11).sum()) if len(ff) > 0 else 0

        # Priority / Call List classification
        soh_end = float(d_apr2["battery_soh_pct"].mean()) if d_apr2["battery_soh_pct"].notna().any() else np.nan
        imb_end = float(d_apr2["cell_imbalance_mv"].mean()) if d_apr2["cell_imbalance_mv"].notna().any() else np.nan
        t_apr2 = float(d_apr2["battery_temp_c"].mean()) if d_apr2["battery_temp_c"].notna().any() else np.nan
        e01, e03, e04 = fc.get("E01", 0), fc.get("E03", 0), fc.get("E04", 0)

        tier, reason = "Healthy", "No immediate action"
        if pd.notna(imb_end) and (imb_end >= 50 or (pd.notna(soh_end) and soh_end < 88)):
            tier = "P1 - Imminent Failure / Critical"
            reason = f"LFP SOH={soh_end:.1f}%, imb={imb_end:.0f}mV, E01={e01}, E03={e03}"
        elif meta["battery_chemistry"] == "lead_acid" and t_apr2 >= 32.5 and ovl_hrs >= 100:
            tier = "P1 - Thermal & Overload Risk"
            reason = f"Lead-acid cooking at {t_apr2:.1f}C, {ovl_hrs:.0f}h/yr overload (E01={e01})"
        elif actual_out == "utility_first":
            tier = "P2 - Misconfigured Solar (Zero ROI)"
            reason = f"Running utility_first ({d['pv_power_w'].mean()*24/1000:.2f} kWh/d PV on {meta['pv_capacity_wp']:.0f}Wp)"
        elif dev_id == "SV-0054":
            tier = "P1 - Repeat Failure Alert"
            reason = f"Replaced Oct 2025; new LFP already at imb={imb_end:.0f}mV, {t_apr2:.1f}C, E01={e01}, E03={e03}"
        elif ovl_hrs >= 50 or e03 >= 50:
            tier = "P2 - Active Overload / Backup Shortfall"
            reason = f"Overload={ovl_hrs:.0f}h/yr (E01={e01}), E03={e03}"
        elif pd.notna(full_11_days) and full_11_days >= 250:
            tier = "P3 - Severe Solar Curtailment (Full by 11am)"
            reason = f"50Ah bank full by 11am on {full_11_days} days/yr; wasting solar"

        dev_rows.append({
            "device_id": dev_id,
            "area": meta["area"],
            "system_type": meta["system_type"],
            "model": meta["model"],
            "gateway_fw": meta["gateway_fw"],
            "battery_chemistry": meta["battery_chemistry"],
            "battery_capacity_ah": meta["battery_capacity_ah"],
            "pv_capacity_wp": meta["pv_capacity_wp"],
            "outages_yr": n_out,
            "outage_hrs_yr": round(out_hrs, 1),
            "load_kwh_day": round(d["load_power_w"].mean() * 24 / 1000, 2) if d["load_power_w"].notna().any() else np.nan,
            "grid_kwh_day": round(d["grid_power_w"].mean() * 24 / 1000, 2),
            "pv_kwh_day": round(d["pv_power_w"].mean() * 24 / 1000, 2),
            "overload_hrs_yr": round(ovl_hrs, 1),
            "e01": e01, "e03": e03, "e04": e04, "e05": fc.get("E05", 0),
            "soh_apr2": round(soh_end, 1) if pd.notna(soh_end) else np.nan,
            "imb_apr2_mv": round(imb_end, 1) if pd.notna(imb_end) else np.nan,
            "temp_apr2_c": round(t_apr2, 1) if pd.notna(t_apr2) else np.nan,
            "actual_out_prio": actual_out,
            "actual_chg_prio": actual_chg,
            "days_full_by_11am": full_11_days,
            "action_tier": tier,
            "action_reason": reason,
        })

    fleet_df = pd.DataFrame(dev_rows)
    fleet_df.to_csv(os.path.join(OUT_DIR, "fleet_summary_54.csv"), index=False)
    call_df = fleet_df[fleet_df["action_tier"] != "Healthy"].sort_values(["action_tier", "area"])
    call_df.to_csv(os.path.join(OUT_DIR, "call_list.csv"), index=False)

    print(f"Cleaned rows: {len(full_df):,} across {len(fleet_df)} units.")
    print(f"Actionable call list units: {len(call_df)} / {len(fleet_df)}")
    print(call_df["action_tier"].value_counts().to_string())


if __name__ == "__main__":
    main()
