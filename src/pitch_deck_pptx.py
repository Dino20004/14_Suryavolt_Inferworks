"""Phase 11: Branded 5-Slide PowerPoint Deck (.pptx) with Speaker Notes."""

import os
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt
from .config import FIGURES_DIR, OUTPUT_DIR, PROJECT_ROOT

NAVY = RGBColor(10, 34, 64)       # #0A2240
ORANGE = RGBColor(245, 158, 11)   # #F59E0B
BLUE = RGBColor(29, 78, 216)      # #1D4ED8
GREEN = RGBColor(14, 124, 71)     # #0E7C47
RED = RGBColor(220, 38, 38)       # #DC2626
SLATE = RGBColor(30, 41, 59)      # #1E293B
MUTED = RGBColor(100, 116, 139)   # #64748B
LIGHT = RGBColor(248, 250, 252)   # #F8FAFC
BORDER = RGBColor(226, 232, 240)  # #E2E8F0
WHITE = RGBColor(255, 255, 255)

LOGO_PATH = os.path.join(PROJECT_ROOT, "assets", "suryavolt_logo.png")


def _add_header(slide, slide_num: int, title: str, subtitle: str):
    # White header band
    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.02))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = WHITE
    hdr.line.fill.background()

    # Logo on top-left
    if os.path.exists(LOGO_PATH):
        slide.shapes.add_picture(LOGO_PATH, Inches(0.28), Inches(0.12), height=Inches(0.76))

    # Title & Subtitle
    tb = slide.shapes.add_textbox(Inches(2.55), Inches(0.12), Inches(9.7), Inches(0.82))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = f"{slide_num}. {title}"
    p.font.name = "Calibri"
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = NAVY

    p2 = tf.add_paragraph()
    p2.text = subtitle
    p2.font.name = "Calibri"
    p2.font.size = Pt(11.5)
    p2.font.color.rgb = MUTED

    # Solar Orange accent divider
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.02), Inches(13.333), Inches(0.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ORANGE
    bar.line.fill.background()

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.35), Inches(7.15), Inches(12.6), Inches(0.28))
    ftf = ft.text_frame
    fp = ftf.paragraphs[0]
    fp.text = f"Suryavolt Power Systems  |  The Silent Fleet (54 Homes · 5.65M Telemetry Rows · May 2025 – Apr 2026)          Slide {slide_num} of 5"
    fp.font.name = "Calibri"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = MUTED


def _add_kpi(slide, left, top, width, height, big_val, label, accent=NAVY):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = BORDER
    box.line.width = Pt(1)

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.06))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.14), Inches(top + 0.12), Inches(width - 0.24), Inches(height - 0.18))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = big_val
    p1.font.name = "Calibri"
    p1.font.size = Pt(18)
    p1.font.bold = True
    p1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    p2.text = label
    p2.font.name = "Calibri"
    p2.font.size = Pt(10.5)
    p2.font.color.rgb = SLATE


def _add_card(slide, left, top, width, height, heading, bullets, accent=BLUE):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = BORDER
    box.line.width = Pt(1)

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.06))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.14), Inches(width - 0.30), Inches(height - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = heading
    p0.font.name = "Calibri"
    p0.font.size = Pt(13.5)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = "Calibri"
        p.font.size = Pt(10.8)
        p.font.color.rgb = SLATE
        p.space_after = Pt(5)


def _add_table(slide, left, top, width, height, headers, rows, header_bg=NAVY):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.name = "Calibri"
        p.font.size = Pt(10.5)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for i, r in enumerate(rows):
        bg = WHITE if i % 2 == 0 else LIGHT
        for j, val in enumerate(r):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.name = "Calibri"
            p.font.size = Pt(9.8)
            p.font.color.rgb = SLATE
            if j == 0:
                p.font.bold = True
                p.font.color.rgb = NAVY


def build_five_slide_pptx() -> str:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ==========================================================================
    # SLIDE 1: Field Guide (Part 1)
    # ==========================================================================
    s1 = prs.slides.add_slide(blank)
    _add_header(s1, 1, "Your Field Guide — What Our 3 Machines Do", "Plain-English machine guide, telemetry dictionary & healthy vs. worrying signs")

    _add_kpi(s1, 0.35, 1.22, 3.0, 0.85, "25 Home UPS (Aria)", "Wall only · Lead-acid · ₹0 bill savings", NAVY)
    _add_kpi(s1, 3.55, 1.22, 3.1, 0.85, "25 Solar Hybrid (Helios)", "Roof + wall + LFP · No grid export", ORANGE)
    _add_kpi(s1, 6.85, 1.22, 3.0, 0.85, "4 Grid-Tie (Helios GT)", "Exports to grid · 0W in power cuts", GREEN)
    _add_kpi(s1, 10.05, 1.22, 2.93, 0.85, "54 Connected Homes", "Recovered all 12 older fw 1.x units", BLUE)

    _add_card(s1, 0.35, 2.22, 6.1, 2.25, "What Every Reading Means (Without Jargon)", [
        "Grid Voltage (V): <150 V = BESCOM power cut; <207 V or >253 V = bad voltage (E05).",
        "Load, Grid & PV (W): Power home uses vs. BESCOM draw vs. solar panels (load > rated_w = overload).",
        "Battery SOC (%) & SOH (%): Fuel gauge (0–100%) & Lithium health (100% = new; Lead-acid has no SOH).",
        "Cell Imbalance (mV) & Temp (°C): Uneven Lithium cell gap & heat (>35°C cooks batteries early).",
        "Firmware 1.x Note: 12 older units log °F temp, UTC epoch time & flipped current sign (+ = charging)."
    ], NAVY)

    _add_card(s1, 0.35, 4.62, 6.1, 2.38, "Healthy vs. Worrying Thresholds (From Fleet Physics)", [
        "Lithium (LFP) Healthy: >=92% SOH, 10–35 mV cell gap, 24–31°C, rarely drops below 20% SOC.",
        "Lithium Pre-Failure: <90% SOH or >=50 mV imbalance (all 3 prior E04 failures spiked >170 mV).",
        "Lead-Acid Hidden Risk: Spot aging via >=32.5°C sustained heat + >100h/yr overloads + Ah fade.",
        "Silent Trap: Entry Aria models (800/1100/Pro 1000/1100/Max 1600) NEVER log E01 overload faults."
    ], RED)

    s1.shapes.add_picture(os.path.join(FIGURES_DIR, "fig5_diurnal_and_correlations.png"), Inches(6.62), Inches(2.22), width=Inches(6.36))
    s1.notes_slide.notes_text_frame.text = (
        "Pitch (0:00-0:35): Before modeling, we recovered 12 older fw 1.x units missing from all_devices.parquet and translated UTC, Fahrenheit, and inverted current signs. "
        "Suryavolt sells 3 distinct machines: Home UPS (wall only, entry Arias log zero E01 faults), Solar Hybrid (no grid export, curtails once full), and Grid-Tie (exports for bills, stops during blackouts)."
    )

    # ==========================================================================
    # SLIDE 2: Call List (Part 2)
    # ==========================================================================
    s2 = prs.slides.add_slide(blank)
    _add_header(s2, 2, "Before They Call Us — 25-Home Priority Call List", "XGBoost Risk Model (0.921 ROC-AUC) + Battery Physics unify Dinesh & Rohan's complaints")

    _add_kpi(s2, 0.35, 1.22, 3.0, 0.85, "19 Urgent P1 Calls", "10 LFP + 1 Repeat + 8 Cooking Lead-Acid", RED)
    _add_kpi(s2, 3.55, 1.22, 3.1, 0.85, "3 Solar Settings (P2)", "3 kWp stuck in utility_first (0.04 kWh/d)", ORANGE)
    _add_kpi(s2, 6.85, 1.22, 3.0, 0.85, "3 Sizing Fixes (P2/P3)", "Overload / 11 AM full 50Ah curtailment", BLUE)
    _add_kpi(s2, 10.05, 1.22, 2.93, 0.85, "29 Healthy Homes", "Monitor only — no dispatch needed", GREEN)

    _add_table(
        s2, 0.35, 2.22, 6.75, 4.78,
        headers=["Priority & Count", "Unit IDs", "Root Cause Proof", "What Call Should Say"],
        rows=[
            ["P1: Failing LFP (10)", "SV-0044, 0007, 0030, 0043, 0014, 0017, 0023 (fw1.3.8), 0038, 0013, 0019", "SOH 86–93%, Imb 46–78 mV (RUL ~9.5m on SV-0044)", "Book preventive BMS/cell check before E04 lockout"],
            ["P1: Repeat Swap (1)", "SV-0054 (Whitefield)", "Swapped Oct'25; new pack already 33.7°C + 689 E01", "Split 3.7kW AC load off 2.2kW Helios 2750 now"],
            ["P1: Cooking LA (8)", "SV-0011, 0036 (fw1.3.8), 0015, 0025, 0045, 0051, 0049, 0041", "224–448h/yr overload, 32.9–34.2°C (5 log 0 E01)", "Move heavy appliances off backup / upgrade VA"],
            ["P2: Zero-ROI PV (3)", "SV-0002, SV-0018, SV-0021", "3 kWp making 0.04–0.13 kWh/d in utility_first", "Switch to solar_first (SVC-CONFIG ₹600)"],
            ["P2/P3: Sizing (3)", "SV-0046, SV-0032, SV-0004", "133h overload / 75 E03 / 337d full by 11 AM", "Tune charger_priority or add 48V 50Ah LFP"],
        ],
        header_bg=NAVY,
    )

    s2.shapes.add_picture(os.path.join(FIGURES_DIR, "fig1_lfp_degradation_imbalance.png"), Inches(7.25), Inches(2.20), width=Inches(5.73))
    s2.shapes.add_picture(os.path.join(FIGURES_DIR, "fig2_lead_acid_thermal_overload.png"), Inches(7.25), Inches(4.55), width=Inches(5.73))
    s2.notes_slide.notes_text_frame.text = (
        "Pitch (0:35-1:25): Dinesh asked why identical batteries fail at 14 months vs 5 years—SV-0011 and SV-0009 were installed 1 day apart in Whitefield; SV-0011 runs overloaded 448h/yr at 34.2°C while SV-0009 has 0h overload. "
        "On LFP, all 3 prior E04 replacements spiked past 50 mV before failing—10 units plus repeat-risk SV-0054 are on that curve today, and 3 solar units are stuck in utility_first."
    )

    # ==========================================================================
    # SLIDE 3: Area Ranking & What to Sell Where (Part 3)
    # ==========================================================================
    s3 = prs.slides.add_slide(blank)
    _add_header(s3, 3, "Selling With the Lights Off — Area Ranking & Strategy", "Kavya is 100% right: telemetry proves Bengaluru is 3 distinct power grids (0.81–0.84 area sync)")

    _add_kpi(s3, 0.35, 1.22, 4.1, 0.85, "1. Peenya (178 hrs dark/yr)", "271 cuts/yr up to 5 hrs · Score 92.8 · Commercial", RED)
    _add_kpi(s3, 4.65, 1.22, 4.15, 0.85, "2. Whitefield (124 hrs/yr)", "#1 Residential Market · Worst voltage (113 E05/yr)", ORANGE)
    _add_kpi(s3, 9.0, 1.22, 3.98, 0.85, "Indiranagar (3.2 hrs/yr)", "5-min median blinks · Stop 3,750 VA backup upsells!", GREEN)

    _add_table(
        s3, 0.35, 2.22, 6.45, 4.78,
        headers=["Zone & Budget", "Areas", "Grid Telemetry Proof", "What to Sell & Why"],
        rows=[
            ["Zone 1 (55% Budget)", "Peenya (92.8), Whitefield (74.4), E-City Ph 1 (53.5)", "164–271 cuts/yr; 84–178 hrs dark; 0.81–0.84 neighbor sync", "Peenya: Helios 3750/8750 + 200–300Ah LFP. Whitefield: Helios GT 3K + Aria Pro 2250 OR Helios + >=100Ah LFP (ban 50Ah)"],
            ["Zone 2 (25% Budget)", "Kadugodi (43.1), Kengeri (43.0), Yelahanka (38.9)", "68–88 cuts/yr; 38–52 hrs dark; 23–29 min median", "Helios 1800/2750 + 100–150Ah LFP OR Aria Pro 1100 / Connect 1650 + 150Ah"],
            ["Zone 3 (20% Budget)", "Koramangala, Marathahalli, BTM, Jayanagar, Indiranagar, Sarjapur", "3.2–26.4 hrs/yr; 49–86% cuts <=10 min; 0–1.1% >60 min", "9 oversized >=3,750 VA units sold here! Pivot to Helios GT 3K/5K Grid-Tie Solar for bills + Aria Pro 1000/1100 for blinks"],
        ],
        header_bg=NAVY,
    )

    s3.shapes.add_picture(os.path.join(FIGURES_DIR, "fig3_area_outages_and_misallocation.png"), Inches(6.95), Inches(2.22), width=Inches(6.03))
    s3.notes_slide.notes_text_frame.text = (
        "Pitch (1:25-2:05): Kavya is completely right. Pairwise outage correlation is 0.844 in Peenya and 0.810 in Whitefield, proving real neighborhood feeder cuts. "
        "Reallocate 55% of budget to Peenya, Whitefield, and E-City, and stop selling 3,750 VA backup into Indiranagar/Koramangala/Sarjapur where 9 units were oversold despite 5-10 minute blinks."
    )

    # ==========================================================================
    # SLIDE 4: "So What Should I Buy?" (Part 4)
    # ==========================================================================
    s4 = prs.slides.add_slide(blank)
    _add_header(s4, 4, "'So What Should I Buy?' — Whitefield Showroom Advisor", "Honest answers in Rupees & Months: KERC LT-1 (₹6.68/kWh) + PM Surya Ghar (₹30k–78k subsidy)")

    _add_table(
        s4, 0.35, 1.25, 12.63, 2.55,
        headers=["Real Whitefield Home", "Current Status & Bill", "Buy Nothing New (₹0)", "Honest Recommended Option (₹ & Months)", "Why It Beats Alternatives"],
        rows=[
            ["SV-0009 (Aria Pro 1100 + 100Ah)", "Healthy (0h ovl), 227 kWh/mo · ₹2,128/mo", "Safe if budget <₹66k", "BUY Helios GT 3K + 2 kWp (keep UPS): ₹66,000 net (after ₹60k subsidy) -> Bill ₹614/mo, 43.6 mo payback", "Solar Hybrid (₹1.59L) takes 155.2 months — 3.5x slower!"],
            ["SV-0011 (Aria Pro 1000 + 100Ah)", "447.6h overload, 34.2°C · ₹2,146/mo", "UNSAFE (cooking battery)", "BUY Aria Pro 2250 + 2x150Ah + Helios GT 3K + 2 kWp: ₹1,12,500 net -> 0h ovl, saves ₹1,514/mo (74.3 mo) [or ₹46.5k backup only]", "Stops silent overloads & beats Hybrid (163.4 mo) by >7 yrs"],
            ["SV-0025 (Aria Connect 1650 + 24V 150Ah)", "3,355 E01 trips, 273 kWh/mo · ₹2,436/mo (₹1L bdg)", "UNSAFE (tripping)", "UPGRADE Backup First (₹17.5k Aria Pro 2250 reuse bat, or ₹92k Aria 3750); WAIT on GT Solar until ₹1.58L net", "Honest about ₹1L budget: stops 99%+ trips today"],
            ["SV-0019 (Helios 3750 + 4kWp + 50Ah)", "Full 9:42 AM, 183 E03, SOH 87.5% · ₹1,688/mo", "Keeps blackouts & waste", "UPGRADE: Add LithiumCore 48V 50Ah (₹54,000 -> 4.86 kWh): 0 E03 blackouts, saves ₹299/mo", "Bought for blackout survival & pack life, not quick bill ROI"],
        ],
        header_bg=GREEN,
    )

    s4.shapes.add_picture(os.path.join(FIGURES_DIR, "fig4_solar_utilization_and_curtailment.png"), Inches(0.35), Inches(3.95), width=Inches(7.7))
    _add_card(s4, 8.22, 3.95, 4.76, 3.05, "Why Honest Advice Wins the Sale", [
        "Tariff Ground Truth: BESCOM LT-1 flat ₹5.80/kWh + 9% duty + ₹0.36 P&G = ₹6.68/kWh; ₹490.50/mo fixed (3 kW). Homes >200 units/mo get no Gruha Jyothi.",
        "Subsidy Advantage: PM Surya Ghar gives ₹60,000 on 2 kW net-metered Helios GT (₹2.25/kWh surplus credit), vs ₹0 on non-exporting hybrids.",
        "Live Showroom Tools: Built into Streamlit ('Showroom Guide' & 'Customer Buying Guide') + standalone HTML + FastAPI /recommend."
    ], GREEN)
    s4.notes_slide.notes_text_frame.text = (
        "Pitch (2:05-2:50): Using real KERC FY25-27 tariffs and PM Surya Ghar subsidies on 5-minute Whitefield telemetry, keeping a healthy UPS + adding Grid-Tie Solar pays back in 43.6 months on SV-0009 vs 155 months for a non-exporting hybrid. "
        "And when budget doesn't stretch (SV-0025 at ₹1L), our tool honestly recommends fixing backup first and waiting on solar."
    )

    # ==========================================================================
    # SLIDE 5: What We Left Out & Why (Part 5)
    # ==========================================================================
    s5 = prs.slides.add_slide(blank)
    _add_header(s5, 5, "What We Left Out, Why & Explicit Assumptions", "Rigorous data hygiene, leak-free ML validation & documented assumptions")

    _add_card(s5, 0.35, 1.22, 6.1, 2.75, "What Was Excluded / Repaired & Why", [
        "Excluded all_devices.parquet as primary input: It drops all 12 fw 1.x units (22% of fleet), hiding critical units SV-0023 & SV-0036.",
        "Excluded fw 1.x codes 17 & 33 from fault counts: Isolated 1-row transients (consec=0, ~35–45x/yr) on 3 older hybrids; unmapped in Arjun's notes.",
        "Cleaned dirty logs: Removed 240 year-2000 RTC rows (SV-0054), 7,394 duplicates, 86 SOC=255%, and 113 temp=-40°C sentinels.",
        "Separated 3 Wi-Fi dropouts (SV-0002, 0029, 0012; grid 221–231V prior) from outages."
    ], NAVY)

    _add_card(s5, 6.65, 1.22, 6.33, 2.75, "Explicit Assumptions & Unobserved Variables", [
        "Lead-Acid Health: No BMS SOH exists, so we used heat (>=32.5°C), silent overloads (load > rated_w), and discharge Ah/dSOC fade.",
        "BESCOM LT-1 & PM Surya Ghar: Modeled 3 kW sanctioned load (₹490.50/mo fixed), ₹6.68/kWh marginal rate, and CFA on net-metered Grid-Tie only.",
        "Whitefield Roof Yield: Calibrated to 3.95 kWh/kWp/day from uncurtailed SV-0042; hardware prices from catalogue.csv incl. GST.",
        "Zero-Leakage ML Validation: 5-fold GroupKFold by device_id (XGBoost 0.921 ROC-AUC; RF 1.13 mV MAE; SARIMA SV-0044 1.55 mV MAE)."
    ], BLUE)

    s5.shapes.add_picture(os.path.join(FIGURES_DIR, "fig6_ml_benchmark_and_shap.png"), Inches(1.4), Inches(4.08), width=Inches(10.5))
    s5.notes_slide.notes_text_frame.text = (
        "Pitch (2:50-3:00): Every assumption and exclusion is documented—we refused to use the incomplete parquet file, excluded unmapped fw 1.x codes 17/33, cleaned clock/sentinel glitches, and validated all ML models with GroupKFold by device_id so there is zero leakage."
    )

    out_path = os.path.join(OUTPUT_DIR, "Suryavolt_Silent_Fleet_5_Slides.pptx")
    prs.save(out_path)
    return out_path
