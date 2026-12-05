"""Suryavolt Power Systems — Silent Fleet Command Center (Polished Sidebar UI)."""

import base64
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import plotly.express as px
import pydeck as pdk
import streamlit as st
import streamlit.components.v1 as components
from src.config import OUTPUT_DIR
from src.recommendation_engine import recommend_system

LOGO_PATH = os.path.join(ROOT, "assets", "suryavolt_logo.png")

st.set_page_config(
    page_title="Suryavolt — Silent Fleet Intelligence",
    page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else None,
    layout="wide",
    initial_sidebar_state="expanded",
)


def _logo_b64() -> str:
    if not os.path.exists(LOGO_PATH):
        return ""
    with open(LOGO_PATH, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


LOGO_B64 = _logo_b64()

# --- Clean Modern Styling ---
st.markdown(
    """
    <style>
    .stApp { background-color: #f6f8fc; }

    /* Sidebar structure: fixed clean width so KPIs never truncate & bottom button stays visible */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
        width: 260px !important;
        min-width: 260px !important;
        max-width: 260px !important;
    }
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 0.35rem;
    }
    .sv-sidebar-logo {
        position: sticky;
        top: 0;
        z-index: 999;
        background: #ffffff;
        padding: 2px 6px 8px 6px;
        margin-bottom: 6px;
        border-bottom: 2px solid #f59e0b;
        text-align: center;
    }
    .sv-sidebar-logo img {
        width: 100%;
        max-width: 170px;
        height: auto;
        pointer-events: none;
        user-select: none;
        display: block;
        margin: 0 auto;
    }

    /* Sleek sidebar navigation buttons (no emojis, crisp states) */
    section[data-testid="stSidebar"] .stButton > button {
        justify-content: flex-start;
        text-align: left;
        border-radius: 8px;
        font-weight: 600;
        font-size: 13px;
        padding: 0.34rem 0.8rem;
        transition: all 0.15s ease;
        border: 1px solid transparent;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
        background-color: #f8fafc;
        color: #1e293b;
        border-color: #e2e8f0;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
        background-color: #eef4ff;
        color: #0a2240;
        border-color: #cbd5e1;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background-color: #0a2240;
        color: #ffffff;
        border-color: #0a2240;
        border-left: 4px solid #f59e0b;
        box-shadow: 0 3px 10px rgba(10,34,64,0.16);
    }

    /* Compact visible Question sub-buttons */
    .sv-q-label {
        font-size: 11px;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        margin: 8px 0 4px 4px;
    }

    .sv-sidebar-bottom {
        margin-top: 8px;
        padding-top: 8px;
        border-top: 1px solid #e2e8f0;
    }

    .sv-header {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #f59e0b;
        border-radius: 12px;
        padding: 16px 22px;
        margin-bottom: 18px;
    }
    .sv-header h1 { margin: 0; font-size: 22px; color: #0a2240; }
    .sv-header p { margin: 3px 0 0; font-size: 13px; color: #5a677d; }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #0a2240;
        border-radius: 10px;
        padding: 12px 16px;
        box-shadow: 0 2px 6px rgba(10,34,64,0.04);
    }
    .opt-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
        box-shadow: 0 2px 8px rgba(10,34,64,0.04);
    }
    .opt-card-rec {
        border: 2px solid #0e7c47;
        box-shadow: 0 6px 18px rgba(14,124,71,0.10);
    }
    .sv-tag {
        display: inline-block; font-size: 11px; font-weight: 700;
        padding: 3px 10px; border-radius: 999px; margin-bottom: 8px;
    }
    .sv-good { background: #e7f6ee; color: #0e7c47; }
    .sv-warn { background: #fff4e5; color: #b25e09; }
    .sv-bad { background: #fdecec; color: #c0262d; }
    .sv-neutral { background: #eef1f6; color: #475569; }
    .q-box {
        background: #ffffff; border: 1px solid #e2e8f0;
        border-left: 4px solid #0a2240; border-radius: 12px;
        padding: 16px 20px; margin-bottom: 14px;
    }
    .q-box h3 { margin: 0 0 6px; color: #0a2240; font-size: 17px; }
    .q-box p { margin: 0; color: #334155; font-size: 14px; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_outputs():
    master = pd.read_csv(os.path.join(OUTPUT_DIR, "device_master.csv"))
    call_df = pd.read_csv(os.path.join(OUTPUT_DIR, "call_list_prioritized.csv"))
    areas = pd.read_csv(os.path.join(OUTPUT_DIR, "area_ranking.csv"))
    bench = pd.read_csv(os.path.join(OUTPUT_DIR, "model_benchmarks.csv"))
    xai = pd.read_csv(os.path.join(OUTPUT_DIR, "xai_feature_importance.csv"))
    audit = pd.read_csv(os.path.join(OUTPUT_DIR, "data_cleaning_audit.csv"))
    p4_df = pd.read_csv(os.path.join(OUTPUT_DIR, "part4_real_household_recommendations.csv"))
    return master, call_df, areas, bench, xai, audit, p4_df


def plain_problem(row) -> str:
    tier = str(row["action_tier"])
    if "LFP Failure" in tier:
        return f"Uneven lithium cells (Health {row['soh_pct']}%) — likely shutdown soon"
    if "Repeat Failure" in tier:
        return "Replacement battery overheating (33.7°C) from evening AC overloads"
    if "Silent Overload" in tier:
        return f"Heavy appliances ({int(row['overload_hrs_yr'])}h/yr) cooking battery ({row['temp_c']}°C)"
    if "Zero-ROI" in tier:
        return "Solar panels switched off in settings (running on grid power)"
    if "Overload / Backup" in tier:
        return f"Heavy loads ({int(row['overload_hrs_yr'])}h) or cuts draining backup early"
    if "Curtailment" in tier:
        return "Small 50Ah bank fills by 11 AM and wastes afternoon sun"
    return "Running smoothly — no issues found"


def _style_priority_rows(df: pd.DataFrame):
    def row_bg(row):
        tier = str(row["Priority"])
        if tier.startswith("P1"):
            bg = "background-color: #fdecec; color: #1e293b;"
        elif tier.startswith("P2"):
            bg = "background-color: #fff4e5; color: #1e293b;"
        elif tier.startswith("P3"):
            bg = "background-color: #eef4ff; color: #1e293b;"
        else:
            bg = "background-color: #f0fdf4; color: #1e293b;"
        return [bg] * len(row)

    return df.style.apply(row_bg, axis=1)


master, call_df, areas, bench, xai, audit, p4_df = load_outputs()
call_df["plain_problem"] = call_df.apply(plain_problem, axis=1)

# --- Session State ---
if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Dashboard"
if "q_choice" not in st.session_state:
    st.session_state["q_choice"] = "1"


def set_page(p_name: str):
    st.session_state["nav_page"] = p_name


def set_question(q_num: str):
    st.session_state["nav_page"] = "Questions"
    st.session_state["q_choice"] = q_num


MAIN_PAGES = [
    "Dashboard",
    "Who to Call This Week",
    "Where & What to Sell",
    "Customer Buying Guide",
    "Showroom Guide",
    "Questions",
]

with st.sidebar:
    # Static, non-interactive sticky Suryavolt logo
    if LOGO_B64:
        st.markdown(
            f'<div class="sv-sidebar-logo"><img src="data:image/png;base64,{LOGO_B64}" alt="Suryavolt Power Systems" /></div>',
            unsafe_allow_html=True,
        )

    for key in MAIN_PAGES:
        btn_type = "primary" if st.session_state["nav_page"] == key else "secondary"
        if st.button(key, key=f"nav_{key}", type=btn_type, use_container_width=True):
            set_page(key)
            st.rerun()

    # Visible Question 1, 2, 3, 4 buttons (no dropdown!)
    st.markdown('<div class="sv-q-label">Quick Jump — Questions</div>', unsafe_allow_html=True)
    q_cols1 = st.columns(2, gap="small")
    q_cols2 = st.columns(2, gap="small")
    q_btns = [
        (q_cols1[0], "1", "Question 1"),
        (q_cols1[1], "2", "Question 2"),
        (q_cols2[0], "3", "Question 3"),
        (q_cols2[1], "4", "Question 4"),
    ]
    for col, qid, qlabel in q_btns:
        is_q_active = st.session_state["nav_page"] == "Questions" and st.session_state["q_choice"] == qid
        with col:
            if st.button(qlabel, key=f"qbtn_{qid}", type="primary" if is_q_active else "secondary", use_container_width=True):
                set_question(qid)
                st.rerun()

    # Bottom-left corner: Technical & AI Details
    st.markdown('<div class="sv-sidebar-bottom"></div>', unsafe_allow_html=True)
    tech_type = "primary" if st.session_state["nav_page"] == "Technical & AI Details" else "secondary"
    if st.button("Technical & AI Details", key="nav_tech", type=tech_type, use_container_width=True):
        set_page("Technical & AI Details")
        st.rerun()

page = st.session_state["nav_page"]
q_choice = st.session_state["q_choice"]

# --- Unified Full-Width Top Header ---
st.markdown(
    f"""
    <div class="sv-header">
      <h1>Suryavolt Power Systems — {page}</h1>
      <p>54 Connected Bengaluru Homes · 5.65M Telemetry Readings (May 2025 – Apr 2026)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# PAGE 1: DASHBOARD (Pure Analytics Overview with Multiple Graphs)
# ==============================================================================
if page == "Dashboard":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Homes Monitored", "54", "fw 1.x + 2.x")
    c2.metric("Urgent P1 Homes", f"{int(call_df['action_tier'].str.startswith('P1').sum())}", "Call this week")
    c3.metric("Zero-ROI Solar", f"{int((master['actual_output_priority'] == 'utility_first').sum())}", "Stuck grid-first")
    c4.metric("Bengaluru Areas", f"{len(areas)}", "Max 178h/yr dark")

    g1, g2 = st.columns(2)
    with g1:
        fig_risk = px.scatter(
            call_df,
            x="overload_hrs_yr",
            y="risk_score_0_100",
            color="action_tier",
            hover_data=["device_id", "area", "plain_problem"],
            labels={"overload_hrs_yr": "Annual Overload Hours", "risk_score_0_100": "Risk Score (0–100)", "action_tier": "Priority"},
            title="Fleet Risk Score vs Overload Hours",
        )
        fig_risk.update_layout(height=380, margin=dict(l=10, r=10, t=42, b=30), legend=dict(orientation="h", y=-0.36))
        st.plotly_chart(fig_risk, use_container_width=True)

    with g2:
        a_sort = areas.sort_values("outage_hrs_yr", ascending=True)
        fig_area = px.bar(
            a_sort,
            x="outage_hrs_yr",
            y="area",
            orientation="h",
            color="market_tier",
            hover_data=["outages_yr", "med_out_min", "e05_yr"],
            labels={"outage_hrs_yr": "Outage Hrs / Yr", "area": "", "market_tier": "Zone"},
            title="Annual Power-Cut Hours by Area",
        )
        fig_area.update_layout(height=380, margin=dict(l=10, r=10, t=42, b=30), legend=dict(orientation="h", y=-0.32))
        st.plotly_chart(fig_area, use_container_width=True)

    g3, g4 = st.columns(2)
    with g3:
        lfp = master[master["battery_chemistry"] == "lfp"].copy()
        fig_lfp = px.scatter(
            lfp,
            x="soh_apr2_pct",
            y="imb_apr2_mv",
            size="e03_cnt",
            color="temp_apr2_c",
            color_continuous_scale="YlOrRd",
            hover_data=["device_id", "area", "rul_months_est"],
            labels={"soh_apr2_pct": "Battery Health SOH (%)", "imb_apr2_mv": "Cell Imbalance (mV)", "temp_apr2_c": "Temp (°C)"},
            title="Lithium Health vs Cell Imbalance",
        )
        fig_lfp.add_hline(y=50, line_dash="dash", line_color="#dc2626", annotation_text="50 mV Warning")
        fig_lfp.add_vline(x=88, line_dash="dash", line_color="#dc2626", annotation_text="88% Critical")
        fig_lfp.update_layout(height=370, margin=dict(l=10, r=10, t=42, b=20))
        st.plotly_chart(fig_lfp, use_container_width=True)

    with g4:
        la = master[master["battery_chemistry"] == "lead_acid"].copy()
        la["Fault Logging"] = np.where(la["e01_cnt"] > 0, "Logs E01 Faults", "Silent (No E01)")
        fig_la = px.scatter(
            la,
            x="overload_hrs_yr",
            y="temp_apr2_c",
            size="battery_capacity_ah",
            color="Fault Logging",
            hover_data=["device_id", "area", "model"],
            labels={"overload_hrs_yr": "Annual Overload Hours", "temp_apr2_c": "Late-April Temp (°C)"},
            title="Lead-Acid Heat vs Silent Overloads",
        )
        fig_la.add_hline(y=32.5, line_dash="dash", line_color="#dc2626", annotation_text="32.5°C Cooking Risk")
        fig_la.update_layout(height=370, margin=dict(l=10, r=10, t=42, b=20), legend=dict(orientation="h", y=-0.32))
        st.plotly_chart(fig_la, use_container_width=True)

    g5, g6 = st.columns(2)
    with g5:
        sh = master[master["system_type"] == "solar_hybrid"].sort_values("pv_yield_kwh_kwp_day").copy()
        sh["Status"] = np.where(
            sh["actual_output_priority"] == "utility_first",
            "Grid-First Trap",
            np.where(sh["days_full_by_11am"].fillna(0) >= 250, "50Ah Full by 11 AM", "Healthy Solar"),
        )
        fig_sol = px.bar(
            sh,
            x="device_id",
            y="pv_yield_kwh_kwp_day",
            color="Status",
            color_discrete_map={"Grid-First Trap": "#dc2626", "50Ah Full by 11 AM": "#f59e0b", "Healthy Solar": "#10b981"},
            labels={"device_id": "Home ID", "pv_yield_kwh_kwp_day": "Yield (kWh/kWp/day)"},
            title="Solar Hybrid Yield Across 25 Homes",
        )
        fig_sol.add_hline(y=4.0, line_dash="dash", line_color="#1d4ed8", annotation_text="Potential ~4.0")
        fig_sol.update_layout(height=370, margin=dict(l=10, r=10, t=42, b=30), legend=dict(orientation="h", y=-0.38))
        st.plotly_chart(fig_sol, use_container_width=True)

    with g6:
        areas_p = areas.copy()
        key_labels = {"Peenya Industrial Area": "Peenya", "Whitefield": "Whitefield", "Indiranagar": "Indiranagar", "Koramangala": "Koramangala"}
        areas_p["label"] = areas_p["area"].map(key_labels).fillna("")
        fig_mis = px.scatter(
            areas_p,
            x="pct_out_le10m",
            y="outage_hrs_yr",
            size=areas_p["n_3750plus"] + 1,
            color="n_3750plus",
            color_continuous_scale="Reds",
            hover_name="area",
            text="label",
            labels={"pct_out_le10m": "% Cuts <= 10 Min", "outage_hrs_yr": "Outage Hours / Year", "n_3750plus": "3750+ VA"},
            title="3,750+ VA Sales vs Short-Blink Areas",
        )
        fig_mis.update_traces(textposition="top center", textfont_size=10)
        fig_mis.update_xaxes(range=[5, 98])
        fig_mis.update_yaxes(range=[-15, 210])
        fig_mis.update_layout(height=370, margin=dict(l=10, r=10, t=42, b=20))
        st.plotly_chart(fig_mis, use_container_width=True)

# ==============================================================================
# PAGE 2: WHO TO CALL THIS WEEK
# ==============================================================================
elif page == "Who to Call This Week":
    st.subheader("This Week's Customer Call List")
    show_all = st.checkbox("Also show 29 healthy homes", value=False)
    view_df = call_df if show_all else call_df[call_df["action_tier"] != "Monitor"]

    simple_cols = view_df[["device_id", "area", "model", "action_tier", "plain_problem", "customer_call_script"]].rename(columns={
        "device_id": "Home",
        "area": "Area",
        "model": "Unit",
        "action_tier": "Priority",
        "plain_problem": "What Is Happening",
        "customer_call_script": "What to Say on the Call",
    })
    st.dataframe(_style_priority_rows(simple_cols), use_container_width=True, hide_index=True, height=560)

    with st.expander("Technical Details for Engineers (SOH %, Cell Imbalance mV, RUL Months, ML Risk Probabilities)"):
        st.dataframe(view_df.drop(columns=["plain_problem"]), use_container_width=True, hide_index=True)

# ==============================================================================
# PAGE 3: WHERE & WHAT TO SELL
# ==============================================================================
elif page == "Where & What to Sell":
    st.subheader("Bengaluru Power-Cut Map & Area Sales Plan")
    layer = pdk.Layer(
        "ScatterplotLayer",
        data=master.merge(call_df[["device_id", "risk_score_0_100", "action_tier", "plain_problem"]], on="device_id"),
        get_position="[lon, lat]",
        get_fill_color="[risk_score_0_100 * 2.5, 200 - risk_score_0_100 * 1.8, 60, 210]",
        get_radius=450,
        pickable=True,
    )
    st.pydeck_chart(pdk.Deck(
        initial_view_state=pdk.ViewState(latitude=12.955, longitude=77.62, zoom=10.5),
        layers=[layer],
        tooltip={"text": "{device_id} ({area})\n{model}\n{plain_problem}"},
    ))

    simple_areas = areas[["area", "outages_yr", "outage_hrs_yr", "med_out_min", "market_tier", "recommended_products", "budget_allocation"]].rename(columns={
        "area": "Area",
        "outages_yr": "Cuts / Year",
        "outage_hrs_yr": "Hours Dark / Yr",
        "med_out_min": "Typical Cut (min)",
        "market_tier": "Zone",
        "recommended_products": "What to Sell Here",
        "budget_allocation": "Marketing Budget",
    })
    st.dataframe(simple_areas, use_container_width=True, hide_index=True)

    with st.expander("Full Technical Area Metrics (Voltage Faults E05, 90th-Percentile Duration, Solar Yield)"):
        st.dataframe(areas, use_container_width=True, hide_index=True)

# ==============================================================================
# PAGE 4: CUSTOMER BUYING GUIDE (Integrated Honest Buying Guide Calculator)
# ==============================================================================
elif page == "Customer Buying Guide":
    st.subheader("Customer Buying Guide — Honest Buying Guide")
    st.caption("Compare every option side by side in Rupees and Months — including when buying nothing new is best.")

    left_col, right_col = st.columns([1.0, 2.2], gap="large")
    with left_col:
        st.markdown("#### 1. Tell Us About the Home")
        area_in = st.selectbox("Which part of Bengaluru?", areas["area"].tolist(), index=areas["area"].tolist().index("Whitefield"))
        ar = areas[areas["area"] == area_in].iloc[0]
        st.info(f"**{area_in}:** ~{int(ar['outages_yr'])} cuts/yr (~{ar['outage_hrs_yr']:.0f} hrs dark, typical {ar['med_out_min']:.0f} min).")

        bill_in = st.number_input("Monthly BESCOM Bill (₹)", min_value=500, value=2146, step=100)
        budget_in = st.number_input("Max Budget (₹)", min_value=0, value=120000, step=5000)
        roof_in = st.selectbox("Sunny Roof Space", [0.0, 1.0, 2.0, 3.0, 5.0], index=2, format_func=lambda k: "0 kW (Apartment / No roof)" if k == 0 else f"{k:.0f} kW (~{int(k*100)} sq ft)")
        ex_in = st.selectbox(
            "What Do You Already Own?",
            ["none", "small_ups", "mid_ups_24v", "hybrid_50ah", "healthy_ups"],
            format_func=lambda k: {
                "none": "Nothing yet",
                "small_ups": "Small Inverter + 1 Battery",
                "mid_ups_24v": "Medium Inverter + 2 Batteries",
                "hybrid_50ah": "Solar Hybrid + 4kW Panels + Small Battery",
                "healthy_ups": "Working UPS (no overload)",
            }[k],
            index=1,
        )

        st.markdown("#### 2. Keep On During Power Cuts")
        c_basic = st.checkbox("Lights, Fans & Wi-Fi (250 W)", value=True)
        c_wfh = st.checkbox("Work-from-Home Laptop (250 W)", value=True)
        c_fridge = st.checkbox("Fridge & TV (200 W)", value=True)
        c_ac1 = st.checkbox("1 AC or Heavy Kitchen (1,100 W)", value=True)
        c_ac2 = st.checkbox("2nd AC / Geyser / Pump (1,200 W)", value=False)
        peak_in = max(250, (250 if c_basic else 0) + (250 if c_wfh else 0) + (200 if c_fridge else 0) + (1100 if c_ac1 else 0) + (1200 if c_ac2 else 0))

    with right_col:
        rec = recommend_system(area_in, bill_in, budget_in, roof_in, peak_in, ex_in, area_df=areas)
        st.success(f"**Recommendation:** {rec['headline_recommendation']}  ·  Est. use ≈ **{rec['estimated_kwh_mo']:.0f} units/mo** · Critical load **{peak_in:,} W**")

        opts = rec["options"]
        for row_start in range(0, len(opts), 2):
            row_opts = opts[row_start : row_start + 2]
            cols = st.columns(2, gap="medium")
            for col, o in zip(cols, row_opts):
                is_best = ("Best ROI" in o["title"] and o["net_inr"] <= budget_in) or ("Add LithiumCore" in o["title"]) or (roof_in == 0 and o["action"] in ("BUY", "UPGRADE") and o["net_inr"] > 0)
                tag_cls = "sv-good" if is_best else ("sv-bad" if o["action"] == "DO NOTHING" and ex_in in ("small_ups", "mid_ups_24v") and peak_in > 880 else ("sv-warn" if o["action"] == "WAIT" else "sv-neutral"))
                pay_txt = f"{o['payback_months']} mo ({o['payback_months']/12:.1f} yrs)" if o["payback_months"] and o["payback_months"] > 0 else ("0 mo" if o["net_inr"] == 0 else "Backup only")
                sub_txt = f"₹{o['gross_inr']:,} − ₹{o['subsidy_inr']:,} govt subsidy" if o["subsidy_inr"] > 0 else ("Spend ₹0 today" if o["net_inr"] == 0 else "Net price incl. GST")
                with col:
                    st.markdown(
                        f"""
                        <div class="opt-card {'opt-card-rec' if is_best else ''}">
                          <span class="sv-tag {tag_cls}">{o['action']}</span>
                          <h4 style="margin:2px 0 6px;color:#0a2240;font-size:15px;">{o['title']}</h4>
                          <div style="font-size:24px;font-weight:800;color:#0a2240;">₹{o['net_inr']:,}</div>
                          <div style="font-size:12px;color:#64748b;margin-bottom:10px;">{sub_txt}</div>
                          <div style="font-size:13px;border-top:1px dashed #e2e8f0;padding-top:8px;line-height:1.6;">
                            <b>New Monthly Bill:</b> ₹{o['new_bill_inr']:,}/mo<br>
                            <b>Monthly Savings:</b> <span style="color:#0e7c47;font-weight:700;">₹{o['monthly_savings_inr']:,}/mo</span><br>
                            <b>Pays Back In:</b> {pay_txt}
                          </div>
                          <div style="font-size:12.5px;color:#475569;margin-top:8px;">{o['backup_verdict']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    with st.expander("Full Tariff, PM Surya Ghar Subsidy & Calibration Rules"):
        st.markdown(
            "- **BESCOM LT-1 Domestic Tariff (KERC FY 2025–27):** `₹5.80/unit` flat + `9%` duty + `₹0.36/unit` P&G = **`₹6.68/unit`**; fixed `₹490.50/mo` (3 kW sanctioned load).\n"
            "- **PM Surya Ghar Subsidy:** `₹30,000` (1 kW), `₹60,000` (2 kW), `₹78,000` (≥3 kW) for net-metered `Helios GT` systems; surplus export credited at `₹2.25/unit`.\n"
            "- **Calibration:** Area outages from all 54 homes; Whitefield uncurtailed solar yield `3.95 units/kW/day` (`SV-0042`); prices from `catalogue.csv` incl. GST."
        )

# ==============================================================================
# PAGE 5: SHOWROOM GUIDE (Interactive Standalone Showroom Advisor Embedded)
# ==============================================================================
elif page == "Showroom Guide":
    html_path = os.path.join(ROOT, "showroom_advisor.html")
    with open(html_path, "r", encoding="utf-8") as f:
        advisor_html = f.read()
    if LOGO_B64:
        advisor_html = advisor_html.replace(
            'src="assets/suryavolt_logo.png"',
            f'src="data:image/png;base64,{LOGO_B64}"',
        )
    components.html(advisor_html, height=940, scrolling=True)

# ==============================================================================
# PAGE 6: QUESTIONS (Visible Option Buttons 1, 2, 3, 4 — Concise Proof + Solution)
# ==============================================================================
elif page == "Questions":
    # Also show visible Question 1-4 buttons across the top of the Questions page
    top_q_cols = st.columns(4, gap="small")
    q_labels = {
        "1": "Q1 · Failing Homes",
        "2": "Q2 · Bengaluru Areas",
        "3": "Q3 · Complaints",
        "4": "Q4 · What to Buy",
    }
    for col, qid in zip(top_q_cols, ["1", "2", "3", "4"]):
        with col:
            if st.button(q_labels[qid], key=f"topq_{qid}", type="primary" if q_choice == qid else "secondary", use_container_width=True):
                set_question(qid)
                st.rerun()

    if q_choice == "1":
        st.markdown('<div class="q-box"><h3>Q1: Who is about to fail before they call—and why do identical batteries die at 14 months vs 5 years?</h3><p><b>Answer:</b> Heavy appliances silently overheat batteries (33–34°C), while lithium packs spike past 50 mV imbalance weeks before an E04 lockout.</p></div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            comp = pd.DataFrame({
                "Home": ["SV-0011 (Failing)", "SV-0009 (Healthy)"],
                "Overload hrs/yr": [447.6, 0.0],
                "Hrs > 35°C": [415.2, 69.6],
                "Cycles/yr": [287, 154],
            })
            st.plotly_chart(px.bar(comp.melt(id_vars="Home", var_name="Metric", value_name="Value"), x="Metric", y="Value", color="Home", barmode="group", title="Same 100Ah Battery, 1 Day Apart (Whitefield)"), use_container_width=True)
        with c2:
            lfp_top = master[master["battery_chemistry"] == "lfp"].sort_values("imb_apr2_mv", ascending=False).head(10)
            fig_q1 = px.bar(lfp_top, x="device_id", y="imb_apr2_mv", color="soh_apr2_pct", title="Top-10 Lithium Units vs 50 mV Warning")
            fig_q1.add_hline(y=50, line_dash="dash", line_color="#dc2626")
            st.plotly_chart(fig_q1, use_container_width=True)
        st.success("**Solution:** Dispatch the **25-home Priority Call List** (`19` P1 homes including `SV-0044`, `SV-0054`, `SV-0011`, plus fw 1.x units `SV-0023` & `SV-0036`) using XGBoost (`0.921` ROC-AUC) + physics thresholds.")

    elif q_choice == "2":
        st.markdown('<div class="q-box"><h3>Q2: Is Bengaluru one market—and why do we push 3,750 VA units where power goes out for 9 minutes?</h3><p><b>Answer:</b> Bengaluru has 3 distinct grids (81–84% neighbor outage sync), yet 9 flagship 3,750+ VA units were oversold into short-blink neighborhoods.</p></div>', unsafe_allow_html=True)
        ap2 = areas.copy()
        ap2["label"] = ap2["area"].map({"Peenya Industrial Area": "Peenya", "Whitefield": "Whitefield", "Indiranagar": "Indiranagar", "Koramangala": "Koramangala"}).fillna("")
        fig_q2 = px.scatter(ap2, x="pct_out_le10m", y="outage_hrs_yr", size=ap2["n_3750plus"] + 1, color="market_tier", hover_name="area", text="label", title="Proof: 3,750+ VA Sales vs Short-Blink Areas")
        fig_q2.update_traces(textposition="top center", textfont_size=10)
        fig_q2.update_xaxes(range=[5, 98])
        st.plotly_chart(fig_q2, use_container_width=True)
        st.success("**Solution:** Allocate **55% of budget** to **Peenya (178h/yr)**, **Whitefield (124h/yr)** & **E-City (84h/yr)**; shift **Indiranagar (3.2h/yr, 5-min median)**, **Jayanagar**, **Koramangala** & **Sarjapur** to **Grid-Tie Solar (`Helios GT`)**.")

    elif q_choice == "3":
        st.markdown('<div class="q-box"><h3>Q3: Why do solar bills barely move, batteries fill by 11 AM, and inverters trip on a 2nd AC?</h3><p><b>Answer:</b> 3 solar hybrids are stuck in <code>utility_first</code> (panels idle!), five 50 Ah packs fill by 11 AM, and 15 homes overload past <code>rated_w</code>.</p></div>', unsafe_allow_html=True)
        sh_q3 = master[master["system_type"] == "solar_hybrid"].sort_values("pv_yield_kwh_kwp_day")
        fig_q3 = px.bar(sh_q3, x="device_id", y="pv_kwh_day", color="actual_output_priority", title="Proof: SV-0002, SV-0018 & SV-0021 Make 0.04–0.13 kWh/day in utility_first")
        st.plotly_chart(fig_q3, use_container_width=True)
        st.success("**Solution:** (1) Switch `utility_first` → `solar_first` on `SV-0002`, `SV-0018`, `SV-0021` (`SVC-CONFIG` ₹600); (2) Add `48V 50Ah` LFP to curtailed `50 Ah` homes (`SV-0019`, `SV-0013`, `SV-0004`); (3) Move 2nd AC off overloaded UPS circuits.")

    elif q_choice == "4":
        st.markdown('<div class="q-box"><h3>Q4: "So what should I buy?" — An honest answer in Rupees and Months.</h3><p><b>Answer:</b> Because Grid-Tie Solar gets ₹60,000 PM Surya Ghar subsidy and net-metering exports, keeping a healthy UPS + adding Grid-Tie pays back 3.5× faster than a non-exporting hybrid.</p></div>', unsafe_allow_html=True)
        p4_plot = p4_df[p4_df["payback_months"].notna() & (p4_df["payback_months"] > 0)]
        fig_q4 = px.bar(p4_plot, x="device_id", y="payback_months", color="title", barmode="group", title="Proof: Whitefield Payback Months (Grid-Tie + UPS vs Solar Hybrid)")
        fig_q4.update_layout(height=420, legend=dict(orientation="h", y=-0.30))
        st.plotly_chart(fig_q4, use_container_width=True)
        st.success("**Solution:** Integrated the **Customer Buying Guide** directly into the sidebar (`BUY / UPGRADE / WAIT / DO NOTHING` in ₹ and months) using KERC LT-1 tariffs (`₹6.68/unit`) and 5-minute Whitefield telemetry.")

# ==============================================================================
# PAGE 6: TECHNICAL & AI DETAILS (Left-Bottom Corner Navigation)
# ==============================================================================
elif page == "Technical & AI Details":
    st.subheader("Technical & AI Architecture Details")
    st.markdown(
        "- **Complete 54-Unit Coverage:** Recovered all **12 firmware 1.x units** missing from `all_devices.parquet` (including `SV-0023` & `SV-0036`), repaired `240` year-2000 clock glitches in `SV-0054`, `7,394` duplicates, `86` `255%` SOC sentinels, and `113` `-40°C` temp sentinels.\n"
        "- **Zero-Leakage Validation:** 5-fold `StratifiedGroupKFold` / `GroupKFold` grouped strictly by `device_id` (`~2,500` home-weeks): **XGBoost `0.9207` ROC-AUC (`0.5999` PR-AUC)** for 2-week risk; **RandomForest `1.129 mV` MAE (`3.55%` MAPE)** for next-week imbalance; **SARIMA `1.55 mV` MAE** on `SV-0044`."
    )
    st.markdown("#### Model Benchmarks (6 Classifiers + 6 Regressors)")
    st.dataframe(bench, use_container_width=True, hide_index=True)
    st.markdown("#### SHAP Global Feature Drivers")
    st.plotly_chart(px.bar(xai.head(12).iloc[::-1], x="mean_abs_shap", y="feature", orientation="h", title="Top 12 SHAP Drivers"), use_container_width=True)
    st.markdown("#### Data Cleaning Audit (All 54 Devices)")
    st.dataframe(audit, use_container_width=True, hide_index=True)
