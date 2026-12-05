"""Phase 7: Bengaluru Geographical Sales Intelligence & Market Allocation."""

import os
import numpy as np
import pandas as pd
from .config import OUTPUT_DIR


def build_sales_intelligence(master_df: pd.DataFrame) -> pd.DataFrame:
    """Rank all 12 Bengaluru areas strictly from telemetry and map product-market fit."""
    rows = []
    for (area, atype), grp in master_df.groupby(["area", "area_type"]):
        n_units = len(grp)
        n_3750 = int((grp["rated_va"] >= 3750).sum())
        out_yr = float(grp["outages_yr"].mean())
        out_hrs = float(grp["outage_hrs_yr"].mean())
        med_min = float(grp["med_out_min"].mean())
        p90_min = float(grp["p90_out_min"].mean())
        max_min = float(grp["max_out_min"].max())
        pct_le10 = float(grp["pct_out_le10m"].mean())
        pct_gt60 = float(grp["pct_out_gt60m"].mean())
        e05_yr = float(grp["e05_cnt"].mean())
        sag_hrs = float(grp["sag_swell_hrs_yr"].mean())
        load_kwh = float(grp["load_kwh_day"].mean())
        peak_p95 = float(grp["load_p95_w"].max())

        # True uncurtailed solar yield in area (grid_tie_solar or uncurtailed hybrids with <30 days full by 11am)
        sol = grp[
            (grp["pv_capacity_wp"] > 0)
            & (grp["actual_output_priority"] != "utility_first")
            & ((grp["system_type"] == "grid_tie_solar") | (grp["days_full_by_11am"].fillna(0) < 30))
        ]
        if len(sol) == 0:
            sol = grp[(grp["pv_capacity_wp"] > 0) & (grp["actual_output_priority"] != "utility_first")]
        pv_yield = float(sol["pv_yield_kwh_kwp_day"].mean()) if len(sol) > 0 else np.nan

        if out_hrs >= 80:
            tier = "Tier 1: High-Outage Priority"
            mkt_share = "55% of city marketing budget (Peenya Commercial + Whitefield/ECity Residential)"
            if atype == "Commercial":
                rec_products = "Helios 3750 / 8750 + 48V 200-300Ah LFP (solar_and_utility) + 3-5 kWp PV"
            else:
                rec_products = "Helios GT 3K + Aria Pro 2250 UPS (best ROI) OR Helios 2750/3750 + >=100Ah LFP"
        elif out_hrs >= 35:
            tier = "Tier 2: Moderate-Outage Growth"
            mkt_share = "25% of city marketing budget"
            rec_products = "Helios 1800/2750 + 100-150Ah LFP OR Aria Pro 1100 / Connect 1650 + 150Ah"
        else:
            tier = "Tier 3: Short-Blink / Bill-Saver Belt"
            mkt_share = "20% of city marketing budget (Solar Bill-Saver campaigns, STOP backup upsells)"
            rec_products = "Helios GT 3K / GT 5K (Grid-Tie Solar + PM Surya Ghar) + Aria Pro 1000/1100 (blinks only)"

        # Composite Opportunity Score (outage severity + voltage pain + load demand + solar potential)
        opp_score = round(
            0.40 * (out_hrs / 178.0 * 100)
            + 0.25 * (e05_yr / 112.7 * 100)
            + 0.20 * (load_kwh / 13.7 * 100)
            + 0.15 * ((pct_gt60 / 18.6) * 100),
            1,
        )

        rows.append({
            "area": area,
            "area_type": atype,
            "units": n_units,
            "n_3750plus": n_3750,
            "outages_yr": round(out_yr, 1),
            "outage_hrs_yr": round(out_hrs, 1),
            "med_out_min": round(med_min, 1),
            "p90_out_min": round(p90_min, 1),
            "max_out_min": round(max_min, 0),
            "pct_out_le10m": round(pct_le10, 1),
            "pct_out_gt60m": round(pct_gt60, 1),
            "e05_yr": round(e05_yr, 1),
            "sag_swell_hrs_yr": round(sag_hrs, 1),
            "avg_load_kwh_d": round(load_kwh, 1),
            "max_p95_w": round(peak_p95, 0),
            "pv_yield_kwh_kwp_d": round(pv_yield, 2) if pd.notna(pv_yield) else np.nan,
            "opportunity_score": opp_score,
            "market_tier": tier,
            "recommended_products": rec_products,
            "budget_allocation": mkt_share,
        })

    area_df = pd.DataFrame(rows).sort_values("opportunity_score", ascending=False).reset_index(drop=True)
    area_df.to_csv(os.path.join(OUTPUT_DIR, "area_ranking.csv"), index=False)
    return area_df
