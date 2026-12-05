"""Phase 8: Physics-Grounded Digital Twin & Honest Recommendation Engine."""

import os
import numpy as np
import pandas as pd
from .config import (
    BESCOM_EXPORT_SUBSIDIZED_INR,
    BESCOM_FIXED_PER_KW_INR,
    BESCOM_MARGINAL_INR_PER_KWH,
    OUTPUT_DIR,
    pm_surya_ghar_subsidy,
)


def recommend_system(
    area: str,
    monthly_bill_inr: float,
    budget_inr: float,
    roof_kwp: float,
    peak_load_w: float,
    existing_setup: str = "none",
    area_df: pd.DataFrame | None = None,
    sanctioned_kw: float = 3.0,
) -> dict:
    """
    Evaluate BUY / UPGRADE / WAIT / DO NOTHING options in Rupees and Months
    using area outage telemetry, BESCOM LT-1 tariffs, and PM Surya Ghar CFA.
    """
    fixed_mo = sanctioned_kw * BESCOM_FIXED_PER_KW_INR
    kwh_mo = max(0.0, (monthly_bill_inr - fixed_mo) / BESCOM_MARGINAL_INR_PER_KWH)

    if area_df is not None and area in area_df["area"].values:
        ar = area_df[area_df["area"] == area].iloc[0]
        outages_yr = float(ar["outages_yr"])
        outage_hrs_yr = float(ar["outage_hrs_yr"])
        p90_min = float(ar["p90_out_min"])
        pv_yield = float(ar["pv_yield_kwh_kwp_d"]) if pd.notna(ar["pv_yield_kwh_kwp_d"]) else 3.95
    else:
        outages_yr, outage_hrs_yr, p90_min, pv_yield = 100.0, 40.0, 45.0, 3.95

    options = []

    if existing_setup == "hybrid_50ah":
        options.append({
            "action": "DO NOTHING",
            "title": "Buy Nothing New (Keep 48V 50Ah Bank)",
            "gross_inr": 0,
            "subsidy_inr": 0,
            "net_inr": 0,
            "new_bill_inr": round(monthly_bill_inr),
            "monthly_savings_inr": 0,
            "payback_months": 0.0,
            "backup_verdict": "Runs out during evening outages (E03 blackouts) & curtails PV by ~10 AM",
        })
        sav_50 = round(min(kwh_mo * 0.25, 55.0) * BESCOM_MARGINAL_INR_PER_KWH)
        options.append({
            "action": "UPGRADE",
            "title": "Add LithiumCore 48V 50Ah LFP (Total 4.86 kWh)",
            "gross_inr": 54000,
            "subsidy_inr": 0,
            "net_inr": 54000,
            "new_bill_inr": round(max(fixed_mo, monthly_bill_inr - sav_50)),
            "monthly_savings_inr": sav_50,
            "payback_months": round(54000 / max(1, sav_50), 1),
            "backup_verdict": "Eliminates E03 blackouts & slows SOH fade (recommended for reliability)",
        })
    else:
        # Option 0: DO NOTHING
        options.append({
            "action": "DO NOTHING",
            "title": "Buy Nothing New",
            "gross_inr": 0,
            "subsidy_inr": 0,
            "net_inr": 0,
            "new_bill_inr": round(monthly_bill_inr),
            "monthly_savings_inr": 0,
            "payback_months": 0.0,
            "backup_verdict": "Exposes home to existing overloads or grid outage exposure" if existing_setup != "healthy_ups" else "Healthy existing backup; zero bill offset",
        })

        # Option 1: Backup / Overload Fix Only
        if peak_load_w <= 880:
            ups_name, ups_price, ups_v = "Aria Pro 1100 (880W, 12V)", 8700, 12
        elif peak_load_w <= 1800:
            ups_name, ups_price, ups_v = "Aria Pro 2250 (1,800W, 24V)", 17500, 24
        else:
            ups_name, ups_price, ups_v = "Aria Connect 3750 (3,000W, 48V)", 34000, 48

        if existing_setup == "mid_ups_24v" and ups_v == 24:
            fix_cost = ups_price
            fix_spec = f"{ups_name} ONLY (reuse healthy 24V 150Ah battery)"
        else:
            bat_cost = 14500 if ups_v == 12 else (29000 if ups_v == 24 else 58000)
            bat_name = "TallTubular 150Ah" if ups_v == 12 else ("2x TallTubular 150Ah" if ups_v == 24 else "4x TallTubular 150Ah")
            fix_cost = ups_price + bat_cost
            fix_spec = f"{ups_name} + {bat_name}"

        options.append({
            "action": "UPGRADE" if existing_setup != "none" else "BUY",
            "title": f"Backup Fix Only: {fix_spec}",
            "gross_inr": fix_cost,
            "subsidy_inr": 0,
            "net_inr": fix_cost,
            "new_bill_inr": round(monthly_bill_inr),
            "monthly_savings_inr": 0,
            "payback_months": None,
            "backup_verdict": f"Supports {peak_load_w:.0f}W cleanly across {outages_yr:.0f} outages/yr",
        })

        # Option 2: Grid-Tie Solar + Right-Sized UPS (PM Surya Ghar)
        if roof_kwp > 0:
            pv_gen_mo = roof_kwp * pv_yield * 30.0
            gt_name, gt_price = ("Helios GT 3K", 42000) if roof_kwp <= 3.0 else ("Helios GT 5K", 62000)
            sub = pm_surya_ghar_subsidy(roof_kwp)
            need_ups = (existing_setup == "none") or (existing_setup == "small_ups" and peak_load_w > 880) or (existing_setup == "mid_ups_24v" and peak_load_w > 1040)
            ups_add = fix_cost if need_ups else 0
            gt_gross = gt_price + int(round(roof_kwp * 42000)) + ups_add
            gt_net = gt_gross - sub
            eff_pv_mo = pv_gen_mo * (1.0 - outage_hrs_yr / 8760.0)
            net_kwh = kwh_mo - eff_pv_mo
            gt_bill = fixed_mo + net_kwh * BESCOM_MARGINAL_INR_PER_KWH if net_kwh >= 0 else max(0.0, fixed_mo + net_kwh * BESCOM_EXPORT_SUBSIDIZED_INR)
            gt_sav = max(0.0, monthly_bill_inr - gt_bill)
            options.append({
                "action": "BUY" if gt_net <= budget_inr else "WAIT",
                "title": f"Best ROI: {gt_name} + {roof_kwp:.1f} kWp PV" + (f" + {fix_spec}" if need_ups else " (Keep Existing UPS)"),
                "gross_inr": gt_gross,
                "subsidy_inr": sub,
                "net_inr": gt_net,
                "new_bill_inr": round(gt_bill),
                "monthly_savings_inr": round(gt_sav),
                "payback_months": round(gt_net / max(1.0, gt_sav), 1),
                "backup_verdict": f"Existing/upgraded UPS covers outages; solar cuts BESCOM bill via net-metering",
            })

            # Option 3: Solar Hybrid (Non-Exporting)
            hyb_name, hyb_price = ("Helios 1800", 23500) if peak_load_w <= 1440 else (("Helios 2750", 33000) if peak_load_w <= 2200 else ("Helios 3750", 44000))
            bat_name, bat_price, bat_kwh = ("LFP 24V 100Ah", 52000, 2.43) if peak_load_w <= 2200 else ("LFP 48V 100Ah", 98000, 4.86)
            hyb_gross = hyb_price + bat_price + int(round(roof_kwp * 42000))
            usable_mo = min(kwh_mo * 0.85, min(pv_gen_mo, kwh_mo * 0.35 + bat_kwh * 28.0))
            hyb_bill = fixed_mo + max(0.0, kwh_mo - usable_mo) * BESCOM_MARGINAL_INR_PER_KWH
            hyb_sav = max(0.0, monthly_bill_inr - hyb_bill)
            options.append({
                "action": "WAIT" if hyb_gross > budget_inr else "BUY",
                "title": f"Solar Hybrid: {hyb_name} + {bat_name} + {roof_kwp:.1f} kWp PV",
                "gross_inr": hyb_gross,
                "subsidy_inr": 0,
                "net_inr": hyb_gross,
                "new_bill_inr": round(hyb_bill),
                "monthly_savings_inr": round(hyb_sav),
                "payback_months": round(hyb_gross / max(1.0, hyb_sav), 1),
                "backup_verdict": f"Seamless solar+LFP autonomy; slower financial payback without grid export",
            })

    # Choose top honest recommendation
    affordable = [o for o in options if o["net_inr"] <= budget_inr and o["net_inr"] > 0]
    best_roi = sorted([o for o in affordable if o["payback_months"] is not None], key=lambda x: x["payback_months"])
    if best_roi:
        headline_decision = f"{best_roi[0]['action']}: {best_roi[0]['title']} (Payback {best_roi[0]['payback_months']} mo)"
    elif affordable:
        headline_decision = f"{affordable[-1]['action']}: {affordable[-1]['title']}"
    elif roof_kwp > 0 and options[-1]["net_inr"] > budget_inr:
        headline_decision = f"DO NOTHING / SAVE FOR BUDGET: Grid-Tie needs Rs {options[2]['net_inr']:,} net (above Rs {budget_inr:,.0f} budget)"
    else:
        headline_decision = "DO NOTHING: Current setup meets needs within budget"

    return {
        "area": area,
        "estimated_kwh_mo": round(kwh_mo, 1),
        "area_outages_yr": outages_yr,
        "area_outage_hrs_yr": outage_hrs_yr,
        "area_p90_outage_min": p90_min,
        "headline_recommendation": headline_decision,
        "options": options,
    }


def export_part4_real_households(area_df: pd.DataFrame) -> pd.DataFrame:
    """Export exact verified showroom recommendations for 4 real Whitefield households."""
    cases = [
        ("SV-0009", "Whitefield", 2128, 80000, 2.0, 777, "small_ups"),
        ("SV-0011", "Whitefield", 2146, 120000, 2.0, 1772, "small_ups"),
        ("SV-0025", "Whitefield", 2436, 100000, 2.0, 2354, "mid_ups_24v"),
        ("SV-0019", "Whitefield", 1688, 60000, 0.0, 1400, "hybrid_50ah"),
    ]
    rows = []
    for dev, area, bill, bdg, roof, pk, ex in cases:
        res = recommend_system(area, bill, bdg, roof, pk, ex, area_df=area_df)
        for o in res["options"]:
            rows.append({
                "device_id": dev,
                "headline": res["headline_recommendation"],
                **o,
            })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTPUT_DIR, "part4_real_household_recommendations.csv"), index=False)
    return df
