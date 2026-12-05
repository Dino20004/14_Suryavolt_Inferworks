"""Phase 1 & 2: Complete ingestion, unit/sign/timezone harmonization, and data repair."""

import glob
import os
import numpy as np
import pandas as pd
from .config import RAW_DATA_DIR, RAW_TELEMETRY_DIR, OUTPUT_DIR

ERR_MAP_FW1 = {
    "0": "E00", "1": "E01", "2": "E02", "3": "E03", "4": "E04", "5": "E05", "6": "E06"
}
STATE_MAP_FW1 = {"CHG": "charging", "DSG": "discharging", "IDLE": "idle"}


def clean_single_unit(fp: str) -> tuple[pd.DataFrame, dict]:
    """Load one unit CSV (fw 1.x or fw 2.x), standardize schema/units, repair glitches."""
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
            # Invert fw 1.x sign convention: +charging -> -charging (match fw 2.x)
            "battery_current_a": -pd.to_numeric(df["ibat"], errors="coerce"),
            "battery_soc_pct": pd.to_numeric(df["soc"], errors="coerce"),
            "battery_soh_pct": pd.to_numeric(df["soh"], errors="coerce"),
            "battery_temp_c": (pd.to_numeric(df["tbat"], errors="coerce") - 32.0) * 5.0 / 9.0,
            "cell_imbalance_mv": pd.to_numeric(df["dv_cell"], errors="coerce"),
            "battery_status": df["state"].map(STATE_MAP_FW1),
            "fault_code_raw": df["err"].astype("Int64").astype(str).replace("<NA>", np.nan),
            "cycle_count": pd.to_numeric(df["cyc"], errors="coerce"),
            "gateway_gen": 1,
        })
        out["fault_code"] = out["fault_code_raw"].map(
            lambda x: ERR_MAP_FW1.get(str(x), f"UNKNOWN_{x}") if pd.notna(x) else np.nan
        )
    else:
        out = df.copy()
        out["timestamp"] = pd.to_datetime(out["timestamp"])
        out["fault_code_raw"] = out["fault_code"].astype(str)
        out["gateway_gen"] = 2

    n_raw = len(out)
    was_unsorted = not bool(out["timestamp"].is_monotonic_increasing)

    # 1. Remove corrupted RTC timestamps (e.g., SV-0054 2000-01-01 block)
    valid_ts = (out["timestamp"] >= "2025-05-01 00:00:00") & (out["timestamp"] <= "2026-04-30 23:55:00")
    n_bad_ts = int((~valid_ts).sum())
    out = out[valid_ts].copy()

    # 2. Chronological sort & deduplication
    out = out.sort_values("timestamp")
    n_dups = int(out["timestamp"].duplicated(keep="first").sum())
    out = out.drop_duplicates(subset=["timestamp"], keep="first").reset_index(drop=True)

    # 3. Null sentinel / impossible physical values (preserving timeline rows)
    bad_soc = (out["battery_soc_pct"] < 0) | (out["battery_soc_pct"] > 100)
    n_bad_soc = int(bad_soc.sum())
    out.loc[bad_soc, "battery_soc_pct"] = np.nan

    bad_temp = (out["battery_temp_c"] < -10) | (out["battery_temp_c"] > 80)
    n_bad_temp = int(bad_temp.sum())
    out.loc[bad_temp, "battery_temp_c"] = np.nan

    bad_vbat = (out["battery_voltage_v"] < 5) | (out["battery_voltage_v"] > 100)
    n_bad_vbat = int(bad_vbat.sum())
    out.loc[bad_vbat, "battery_voltage_v"] = np.nan

    bad_vac = (out["grid_voltage_v"] < 0) | (out["grid_voltage_v"] > 300)
    n_bad_vac = int(bad_vac.sum())
    out.loc[bad_vac, "grid_voltage_v"] = np.nan

    n_unk_err = int(out["fault_code"].astype(str).str.startswith("UNKNOWN_").sum())

    # Detect offline gaps >= 60 min
    dt_min = out["timestamp"].diff().dt.total_seconds() / 60.0
    n_gaps_ge60 = int((dt_min >= 60).sum())
    max_gap_hr = round(float(dt_min.max() / 60.0), 1) if len(dt_min.dropna()) > 0 else 0.0

    # Detect mid-year battery replacement (cycle_count drop > 10)
    cyc = out["cycle_count"].dropna()
    cyc_reset_ts = None
    if len(cyc) > 1:
        drops = cyc[cyc.diff() < -10]
        if len(drops) > 0:
            cyc_reset_ts = str(out.loc[drops.index[0], "timestamp"])

    audit = {
        "device_id": dev_id,
        "gateway_gen": 1 if is_fw1 else 2,
        "n_raw": n_raw,
        "was_unsorted": was_unsorted,
        "n_bad_ts": n_bad_ts,
        "n_dups_removed": n_dups,
        "n_bad_soc_nulled": n_bad_soc,
        "n_bad_temp_nulled": n_bad_temp,
        "n_bad_vbat_nulled": n_bad_vbat,
        "n_bad_vac_nulled": n_bad_vac,
        "n_unknown_err": n_unk_err,
        "n_clean": len(out),
        "coverage_pct": round(len(out) / 105120 * 100, 2),
        "n_gaps_ge60m": n_gaps_ge60,
        "max_gap_hr": max_gap_hr,
        "battery_replaced_ts": cyc_reset_ts,
    }
    return out, audit


def run_etl(save_parquet: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run complete ETL across all 54 units, returning clean_df, devices_reconciled, catalogue, audit_df."""
    devices = pd.read_csv(os.path.join(RAW_DATA_DIR, "devices.csv"))
    catalogue = pd.read_csv(os.path.join(RAW_DATA_DIR, "catalogue.csv"))

    csv_files = sorted(glob.glob(os.path.join(RAW_TELEMETRY_DIR, "SV-*.csv")))
    dfs, audits = [], []
    for fp in csv_files:
        d, a = clean_single_unit(fp)
        dfs.append(d)
        audits.append(a)

    full_df = pd.concat(dfs, ignore_index=True)
    audit_df = pd.DataFrame(audits)

    # Reconcile devices.csv stale metadata against observed telemetry physics
    reconciled_rows = []
    for _, meta in devices.iterrows():
        dev_id = meta["device_id"]
        d = full_df[full_df["device_id"] == dev_id]
        actual_out = meta["output_priority"]
        actual_chg = meta["charger_priority"]
        meta_stale = False

        if meta["system_type"] == "solar_hybrid":
            dpv = d[(d["pv_power_w"] > 200) & (d["grid_voltage_v"] > 180) & (d["load_power_w"] > 100)]
            gshare = float((dpv["grid_power_w"] / dpv["load_power_w"].clip(lower=1)).median()) if len(dpv) > 10 else np.nan
            nchg = float((d[(d["pv_power_w"] < 10) & (d["grid_voltage_v"] > 180)]["battery_status"] == "charging").mean() * 100)
            actual_out = "utility_first" if (pd.notna(gshare) and gshare > 0.8) else "solar_first"
            actual_chg = "solar_and_utility" if nchg > 2.0 else "solar_only"
            if (pd.notna(meta["output_priority"]) and meta["output_priority"] != actual_out) or (
                pd.notna(meta["charger_priority"]) and meta["charger_priority"] != actual_chg
            ):
                meta_stale = True

        row = meta.to_dict()
        row["actual_output_priority"] = actual_out
        row["actual_charger_priority"] = actual_chg
        row["metadata_stale_priority"] = meta_stale
        row["battery_replaced_midyear"] = audit_df.set_index("device_id").loc[dev_id, "battery_replaced_ts"]
        reconciled_rows.append(row)

    devices_rec = pd.DataFrame(reconciled_rows)

    if save_parquet:
        full_df.to_parquet(os.path.join(OUTPUT_DIR, "clean_telemetry.parquet"), index=False)
        audit_df.to_csv(os.path.join(OUTPUT_DIR, "data_cleaning_audit.csv"), index=False)
        devices_rec.to_csv(os.path.join(OUTPUT_DIR, "devices_reconciled.csv"), index=False)

    return full_df, devices_rec, catalogue, audit_df
