"""Phase 3: Exhaustive EDA Visualizations & Interactive Folium Geospatial Map."""

import os
import folium
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from .config import FIGURES_DIR, OUTPUT_DIR

sns.set_theme(style="whitegrid", context="notebook")


def generate_eda_artifacts(
    full_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    master_df: pd.DataFrame,
    area_df: pd.DataFrame,
) -> list[str]:
    """Generate high-resolution EDA charts and interactive Bengaluru Folium map."""
    paths = []

    # 1. LFP SOH & Cell Imbalance Trajectories (Replaced vs At-Risk vs Healthy)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    lfp_daily = daily_df[daily_df["battery_chemistry"] == "lfp"].copy()
    lfp_daily["ym"] = pd.to_datetime(lfp_daily["date"]).dt.to_period("M").dt.to_timestamp()
    monthly_lfp = lfp_daily.groupby(["device_id", "ym"])[["soh_pct", "imb_mean_mv"]].mean().reset_index()

    highlight = {
        "SV-0004": ("Replaced Jan'26 (E04)", "#6b7280", "--"),
        "SV-0054": ("Replaced Oct'25 + Re-climbing", "#9333ea", "--"),
        "SV-0044": ("CRITICAL: SV-0044 (86.2%, 78mV)", "#dc2626", "-"),
        "SV-0007": ("AT RISK: SV-0007 (89.9%, 62mV)", "#ea580c", "-"),
        "SV-0030": ("AT RISK: SV-0030 (91.8%, 61mV)", "#d97706", "-"),
        "SV-0043": ("AT RISK: SV-0043 (90.9%, 59mV)", "#ca8a04", "-"),
        "SV-0028": ("HEALTHY: SV-0028 (93.3%, 30mV)", "#059669", "-"),
    }
    for dev, grp in monthly_lfp.groupby("device_id"):
        if dev in highlight:
            lbl, col, ls = highlight[dev]
            axes[0].plot(grp["ym"], grp["soh_pct"], label=lbl, color=col, linestyle=ls, linewidth=2.2)
            axes[1].plot(grp["ym"], grp["imb_mean_mv"], label=lbl, color=col, linestyle=ls, linewidth=2.2)
        else:
            axes[0].plot(grp["ym"], grp["soh_pct"], color="#cbd5e1", linewidth=0.9, alpha=0.6)
            axes[1].plot(grp["ym"], grp["imb_mean_mv"], color="#cbd5e1", linewidth=0.9, alpha=0.6)

    axes[0].axhline(88, color="#dc2626", linestyle=":", linewidth=1.3, label="Critical SOH (88%)")
    axes[0].set_title("LFP State of Health (SOH %) — Fleet vs At-Risk & Replaced", fontweight="bold")
    axes[0].set_ylabel("BMS SOH (%)")
    axes[1].axhline(50, color="#dc2626", linestyle=":", linewidth=1.3, label="Pre-Failure Imbalance (50 mV)")
    axes[1].set_title("Cell Imbalance (mV) — Early-Warning Signature Before E04", fontweight="bold")
    axes[1].set_ylabel("Mean Cell Imbalance (mV)")
    axes[1].legend(fontsize=8, loc="upper left")
    fig.autofmt_xdate()
    plt.tight_layout()
    p1 = os.path.join(FIGURES_DIR, "fig1_lfp_degradation_imbalance.png")
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    paths.append(p1)

    # 2. Lead-Acid Hidden Aging: Thermal Stress vs Silent Overloads (Same Month, Different Homes)
    la = master_df[master_df["battery_chemistry"] == "lead_acid"].copy()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = ["#dc2626" if (t >= 32.5 and o >= 100) else "#2563eb" for t, o in zip(la["temp_apr2_c"], la["overload_hrs_yr"])]
    ax.scatter(la["overload_hrs_yr"], la["temp_apr2_c"], s=la["battery_capacity_ah"] * 1.1, c=colors, alpha=0.82, edgecolors="#1e293b")
    for _, r in la.iterrows():
        if r["overload_hrs_yr"] > 100 or r["device_id"] in ["SV-0009"]:
            silent = " (NO E01!)" if r["e01_cnt"] == 0 and r["overload_hrs_yr"] > 100 else ""
            ax.annotate(f"{r['device_id']}{silent}", (r["overload_hrs_yr"] + 6, r["temp_apr2_c"] + 0.06), fontsize=8)
    ax.axhline(32.5, color="#dc2626", linestyle="--", alpha=0.7, label="Thermal Warning (>=32.5°C Apr)")
    ax.axvline(100, color="#ea580c", linestyle="--", alpha=0.7, label="Chronic Overload (>=100 hrs/yr)")
    ax.set_title("Lead-Acid Units: Chronic Overloads Cook the Battery (Size = Ah)", fontweight="bold")
    ax.set_xlabel("Annual Overload Hours (load_power_w > rated_w)")
    ax.set_ylabel("Battery Temp (Late April 2026 Mean, °C)")
    ax.legend()
    plt.tight_layout()
    p2 = os.path.join(FIGURES_DIR, "fig2_lead_acid_thermal_overload.png")
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    paths.append(p2)

    # 3. Area Grid Reality vs 3,750+ VA Sales Misallocation (Proving Kavya Right)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    a_sort = area_df.sort_values("outage_hrs_yr", ascending=True)
    bar_cols = ["#dc2626" if h >= 80 else ("#f59e0b" if h >= 35 else "#0ea5e9") for h in a_sort["outage_hrs_yr"]]
    axes[0].barh(a_sort["area"], a_sort["outage_hrs_yr"], color=bar_cols)
    for i, (hrs, cnt) in enumerate(zip(a_sort["outage_hrs_yr"], a_sort["outages_yr"])):
        axes[0].text(hrs + 2, i, f"{hrs:.0f}h ({cnt:.0f}x)", va="center", fontsize=8)
    axes[0].set_title("Bengaluru Grid Outage Hours/Year by Area (Telemetry Proof)", fontweight="bold")
    axes[0].set_xlabel("Mean Annual Outage Hours")
    axes[0].set_xlim(0, 215)

    axes[1].scatter(area_df["pct_out_le10m"], area_df["outage_hrs_yr"], s=area_df["n_3750plus"] * 95 + 45,
                    c=area_df["n_3750plus"], cmap="YlOrRd", edgecolors="#1e293b", alpha=0.88)
    for _, r in area_df.iterrows():
        axes[1].annotate(f"{r['area']} ({int(r['n_3750plus'])} big)", (r["pct_out_le10m"] + 1.0, r["outage_hrs_yr"] + 2.5), fontsize=8)
    axes[1].axvline(45, color="#64748b", linestyle=":", label="Short-blink threshold (>45% <=10 min)")
    axes[1].set_title("Where 3,750+ VA Units Were Sold vs Outage Duration", fontweight="bold")
    axes[1].set_xlabel("% of Outages Lasting <= 10 Minutes")
    axes[1].set_ylabel("Annual Outage Hours")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    p3 = os.path.join(FIGURES_DIR, "fig3_area_outages_and_misallocation.png")
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    paths.append(p3)

    # 4. Solar Hybrid Misconfiguration & 11 AM Curtailment
    sh = master_df[master_df["system_type"] == "solar_hybrid"].sort_values("pv_yield_kwh_kwp_day")
    fig, ax = plt.subplots(figsize=(12, 5.5))
    sh_cols = [
        "#dc2626" if p == "utility_first" else ("#f59e0b" if d11 >= 250 else "#10b981")
        for p, d11 in zip(sh["actual_output_priority"], sh["days_full_by_11am"].fillna(0))
    ]
    ax.bar(sh["device_id"], sh["pv_yield_kwh_kwp_day"], color=sh_cols)
    ax.axhline(4.0, color="#1d4ed8", linestyle="--", label="Uncurtailed Bengaluru Solar Potential (~4.0 kWh/kWp/day)")
    ax.set_title("Solar Hybrid Utilization: Red = utility_first Trap | Amber = Full by 11 AM (50Ah Bottleneck)", fontweight="bold")
    ax.set_ylabel("Realized Solar Yield (kWh / kWp / day)")
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.legend()
    plt.tight_layout()
    p4 = os.path.join(FIGURES_DIR, "fig4_solar_utilization_and_curtailment.png")
    fig.savefig(p4, dpi=200)
    plt.close(fig)
    paths.append(p4)

    # 5. Diurnal Load & Solar Profiles + Feature Correlation Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    sample_devs = full_df[full_df["device_id"].isin(["SV-0042", "SV-0011", "SV-0019", "SV-0043"])].copy()
    sample_devs["hr"] = sample_devs["timestamp"].dt.hour
    for dev, grp in sample_devs.groupby("device_id"):
        if dev == "SV-0042":
            h = grp.groupby("hr")["pv_power_w"].mean() / 1000.0
            axes[0].plot(h.index, h.values, label="SV-0042 Whitefield 4kWp PV (kW)", color="#f59e0b", linewidth=2.5)
        else:
            h = grp.groupby("hr")["load_power_w"].mean() / 1000.0
            axes[0].plot(h.index, h.values, label=f"{dev} Load (kW)", linewidth=2.0)
    axes[0].set_title("24-Hour Diurnal Load vs Uncurtailed Solar Generation", fontweight="bold")
    axes[0].set_xlabel("Hour of Day (IST)")
    axes[0].set_ylabel("Average Power (kW)")
    axes[0].legend(fontsize=8)

    corr_cols = ["outage_hrs_yr", "load_kwh_day", "pv_kwh_day", "overload_hrs_yr", "temp_apr2_c",
                 "temp_gt35_hrs_yr", "deep_dod20_hrs_yr", "soh_apr2_pct", "imb_apr2_mv", "e01_cnt", "e03_cnt"]
    cmat = master_df[corr_cols].corr()
    sns.heatmap(cmat, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[1], annot_kws={"size": 7})
    axes[1].set_title("Fleet-Wide Feature Correlation Matrix (54 Units)", fontweight="bold")
    plt.tight_layout()
    p5 = os.path.join(FIGURES_DIR, "fig5_diurnal_and_correlations.png")
    fig.savefig(p5, dpi=200)
    plt.close(fig)
    paths.append(p5)

    map_path = generate_folium_map(master_df)
    paths.append(map_path)

    return paths


def generate_folium_map(master_df: pd.DataFrame) -> str:
    """Generate interactive Folium Bengaluru geospatial risk map with Suryavolt logo."""
    import base64

    m = folium.Map(location=[12.955, 77.62], zoom_start=11, tiles="OpenStreetMap")
    logo_path = os.path.join(os.path.dirname(OUTPUT_DIR), "assets", "suryavolt_logo.png")
    logo_img_tag = ""
    if os.path.exists(logo_path):
        with open(logo_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        logo_img_tag = f'<img src="data:image/png;base64,{b64}" style="height:36px;margin-bottom:6px;"><br>'

    legend_html = f"""
    <div style="position:fixed; top:14px; right:14px; z-index:9999; background:white;
                padding:12px 14px; border-radius:10px; border:2px solid #0a2240;
                box-shadow:0 4px 12px rgba(0,0,0,0.15); font-family:sans-serif; font-size:12px;">
      {logo_img_tag}
      <strong style="color:#0a2240;">Bengaluru 54-Home Map</strong><br>
      <span style="color:#dc2626;">&#9679;</span> Call This Week (At Risk / Settings Issue)<br>
      <span style="color:#f59e0b;">&#9679;</span> Heavy Power-Cut Area (&gt;80 hrs/yr)<br>
      <span style="color:#10b981;">&#9679;</span> Healthy Home
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    for _, r in master_df.iterrows():
        is_risk = (pd.notna(r["imb_apr2_mv"]) and r["imb_apr2_mv"] >= 50) or (
            r["battery_chemistry"] == "lead_acid" and pd.notna(r["temp_apr2_c"]) and r["temp_apr2_c"] >= 32.5 and r["overload_hrs_yr"] >= 100
        ) or (r["actual_output_priority"] == "utility_first")
        col = "#dc2626" if is_risk else ("#f59e0b" if r["outage_hrs_yr"] >= 80 else "#10b981")
        popup_html = (
            f"<b>{r['device_id']}</b> ({r['model']})<br>"
            f"<b>Area:</b> {r['area']}<br>"
            f"<b>Power Cuts:</b> {r['outages_yr']}/yr ({r['outage_hrs_yr']} hrs)<br>"
            f"<b>Daily Use:</b> {r['load_kwh_day']} units/day | <b>Overload:</b> {r['overload_hrs_yr']} hrs/yr<br>"
            f"<b>Battery Health:</b> {r['soh_apr2_pct']}% | <b>Temp:</b> {r['temp_apr2_c']}°C"
        )
        folium.CircleMarker(
            location=[r["lat"], r["lon"]],
            radius=7 if is_risk else 5,
            color=col,
            fill=True,
            fill_opacity=0.85,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{r['device_id']} ({r['area']})",
        ).add_to(m)
    map_path = os.path.join(OUTPUT_DIR, "bengaluru_fleet_map.html")
    m.save(map_path)
    return map_path
