"""Phase 11: Clean, Layman-Friendly 5-Slide Competition Pitch Deck (with Suryavolt Logo)."""

import os
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, A4
from reportlab.pdfgen import canvas
from .config import FIGURES_DIR, OUTPUT_DIR, PROJECT_ROOT

W, H = landscape(A4)  # 841.89 x 595.28 pt
NAVY = colors.HexColor("#0A2240")
ORANGE = colors.HexColor("#F59E0B")
BLUE = colors.HexColor("#1D4ED8")
SLATE = colors.HexColor("#1E293B")
MUTED = colors.HexColor("#64748B")
LIGHT = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#E2E8F0")
RED = colors.HexColor("#DC2626")
GREEN = colors.HexColor("#0E7C47")

LOGO_PATH = os.path.join(PROJECT_ROOT, "assets", "suryavolt_logo.png")


def _header(c: canvas.Canvas, slide_num: int, title: str, subtitle: str):
    # Clean white header bar so logo integrates seamlessly
    c.setFillColor(colors.white)
    c.rect(0, H - 64, W, 64, fill=1, stroke=0)
    if os.path.exists(LOGO_PATH):
        c.drawImage(LOGO_PATH, 20, H - 56, width=118, height=48, preserveAspectRatio=True, mask="auto")
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 17)
    c.drawString(152, H - 30, f"{slide_num}. {title}")
    c.setFillColor(MUTED)
    c.setFont("Helvetica", 10)
    c.drawString(152, H - 48, subtitle)
    # Solar Orange accent divider
    c.setFillColor(ORANGE)
    c.rect(0, H - 66, W, 2.5, fill=1, stroke=0)
    # Footer
    c.setFillColor(MUTED)
    c.setFont("Helvetica", 8.5)
    c.drawString(24, 14, "Suryavolt Power Systems  |  54 Homes · 1 Year of Data (May 2025 – Apr 2026)")
    c.drawRightString(W - 24, 14, f"Slide {slide_num} of 5")


def _kpi_pill(c: canvas.Canvas, x, y, w, h, big_val, label, accent=NAVY):
    c.setFillColor(LIGHT)
    c.setStrokeColor(BORDER)
    c.roundRect(x, y, w, h, 8, fill=1, stroke=1)
    c.setFillColor(accent)
    c.rect(x, y + h - 4, w, 4, fill=1, stroke=0)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(x + 12, y + h - 26, big_val)
    c.setFillColor(SLATE)
    c.setFont("Helvetica", 9)
    c.drawString(x + 12, y + 10, label)


def _simple_card(c: canvas.Canvas, x, y, w, h, heading, lines, accent=BLUE):
    c.setFillColor(LIGHT)
    c.setStrokeColor(BORDER)
    c.roundRect(x, y, w, h, 8, fill=1, stroke=1)
    c.setFillColor(accent)
    c.rect(x, y + h - 4, w, 4, fill=1, stroke=0)
    c.setFillColor(NAVY)
    c.setFont("Helvetica-Bold", 11.5)
    c.drawString(x + 12, y + h - 22, heading)
    c.setFillColor(SLATE)
    c.setFont("Helvetica", 9.6)
    cur_y = y + h - 42
    for ln in lines:
        words = ln.split(" ")
        row = "• "
        for wd in words:
            if len(row + wd) > 64:
                c.drawString(x + 12, cur_y, row)
                cur_y -= 13
                row = "  " + wd + " "
            else:
                row += wd + " "
        if row.strip():
            c.drawString(x + 12, cur_y, row)
            cur_y -= 17


def build_five_slide_pdf(master_df: pd.DataFrame, call_df: pd.DataFrame, area_df: pd.DataFrame, ml_out: dict) -> str:
    """Create crisp, layman-friendly 5-slide PDF deck."""
    pdf_path = os.path.join(OUTPUT_DIR, "Suryavolt_Silent_Fleet_5_Slides.pdf")
    c = canvas.Canvas(pdf_path, pagesize=landscape(A4))

    # SLIDE 1: Field Guide (Part 1)
    _header(c, 1, "Field Guide — What Our 3 Machines Actually Do", "Simple guide for any non-engineer: how our inverters work & what 'healthy' looks like")
    _kpi_pill(c, 24, 462, 185, 52, "25 Home UPS", "Wall power only (zero bill savings)", NAVY)
    _kpi_pill(c, 224, 462, 195, 52, "25 Solar Hybrid", "Roof + wall; does NOT export to grid", ORANGE)
    _kpi_pill(c, 434, 462, 185, 52, "4 Grid-Tie Solar", "Cuts bills fast; stops in power cuts", GREEN)
    _kpi_pill(c, 634, 462, 185, 52, "54 Total Units", "All 12 old fw1.x units recovered", BLUE)

    _simple_card(c, 24, 300, 385, 148, "What Every Reading Means (No Jargon)", [
        "Grid Voltage (V): Is BESCOM power on, off (0V), or flickering?",
        "Load & PV (W): Power home uses vs power roof panels make.",
        "Battery Health (SOH % & mV): How worn out & uneven lithium cells are.",
        "Temp (°C) & Cycles: Heat above 35°C cooks batteries early."
    ], NAVY)
    _simple_card(c, 430, 300, 389, 148, "Healthy vs Worrying Signs", [
        "Lithium Healthy: >=92% health, cell gap 10-35 mV, temp 24-31°C.",
        "Lithium Warning: <90% health or cell gap >=50 mV (breaks soon!).",
        "Lead-Acid Warning: No health meter — watch >=32.5°C heat + overloads.",
        "Hidden Trap: Entry Aria models NEVER log E01 overload faults!"
    ], RED)
    c.drawImage(os.path.join(FIGURES_DIR, "fig5_diurnal_and_correlations.png"), 24, 32, width=795, height=255, preserveAspectRatio=True)
    c.showPage()

    # SLIDE 2: Call List (Part 2)
    _header(c, 2, "Before They Call Us — Who Needs a Call This Week", "AI Risk Model (0.92 ROC-AUC) + Battery Physics pinpoint 25 homes before angry calls happen")
    _kpi_pill(c, 24, 462, 185, 52, "19 Urgent (P1)", "11 Lithium + 8 Overheating Lead-Acid", RED)
    _kpi_pill(c, 224, 462, 185, 52, "3 Solar Off (P2)", "Stuck on grid-first — 10-min fix!", ORANGE)
    _kpi_pill(c, 424, 462, 185, 52, "3 Sizing Fix", "Overload / 11 AM full battery", BLUE)
    _kpi_pill(c, 624, 462, 195, 52, "29 Healthy", "No dispatch needed this week", GREEN)

    _simple_card(c, 24, 285, 388, 165, "This Week's Priority Call List & What to Say", [
        "10 Failing Lithium Packs (SV-0044 at 86%/78mV, SV-0007, 0030, 0043, 0014, 0017, 0023 [fw1.3.8], 0038, 0013, 0019): Call for proactive checkup before E04 lockout.",
        "1 Repeat Failure (SV-0054): Swapped Oct'25, already 33.7°C + 689 overloads!",
        "8 Cooking Lead-Acid (SV-0011, 0036, 0015, 0025, 0045, 0051, 0041, 0049): Heavy appliances (224-448h/yr) are heating batteries — move ACs off backup.",
        "3 Zero-ROI Solar (SV-0002, 0018, 0021): Switch utility_first -> solar_first (Rs 600)."
    ], RED)
    c.drawImage(os.path.join(FIGURES_DIR, "fig1_lfp_degradation_imbalance.png"), 425, 275, width=394, height=180, preserveAspectRatio=True)
    c.drawImage(os.path.join(FIGURES_DIR, "fig2_lead_acid_thermal_overload.png"), 24, 30, width=795, height=238, preserveAspectRatio=True)
    c.showPage()

    # SLIDE 3: Area Ranking (Part 3)
    _header(c, 3, "Selling With the Lights Off — Where & What to Sell", "Kavya is 100% right: Bengaluru has 3 very different power grids (0.81-0.84 area sync)")
    _kpi_pill(c, 24, 462, 250, 52, "1. Peenya (178 hrs/yr)", "271 cuts/yr up to 5 hrs -> Heavy Hybrid", RED)
    _kpi_pill(c, 289, 462, 255, 52, "2. Whitefield (124 hrs/yr)", "#1 Home Market: 224 cuts + worst voltage", ORANGE)
    _kpi_pill(c, 559, 462, 260, 52, "Indiranagar (3.2 hrs/yr)", "5-min blinks ONLY -> Stop 3750VA upsells!", GREEN)

    _simple_card(c, 24, 330, 795, 120, "Simple City Plan — Put Budget Where Power Actually Fails", [
        "55% Budget -> Peenya, Whitefield & E-City (84-178 hrs dark/yr): Sell Helios 2750-8750 + big LFP (>=100-300Ah) OR Grid-Tie + right-sized UPS.",
        "25% Budget -> Kadugodi, Kengeri & Yelahanka (38-52 hrs/yr): Sell mid-size Helios 1800/2750 or Aria Connect 1650 + 150Ah.",
        "20% Budget -> Indiranagar, Jayanagar, Sarjapur, Koramangala, Marathahalli, BTM: 9 big 3,750+ VA units were oversold here! Sell Grid-Tie Solar (Helios GT) for bills + small UPS for 5-10 min blinks."
    ], NAVY)
    c.drawImage(os.path.join(FIGURES_DIR, "fig3_area_outages_and_misallocation.png"), 24, 32, width=795, height=285, preserveAspectRatio=True)
    c.showPage()

    # SLIDE 4: Showroom Advisor (Part 4)
    _header(c, 4, "'So What Should I Buy?' — Whitefield Showroom Advisor", "Honest answers in Rupees & Months using real BESCOM Rs 6.68/unit tariff & PM Surya Ghar subsidy")
    _simple_card(c, 24, 295, 795, 220, "Tested on 4 Real Whitefield Homes (Including 'Buy Nothing New')", [
        "Home SV-0009 (Healthy UPS, Rs 2,128/mo bill): Keep working UPS + add Grid-Tie 2kW (Rs 66,000 net after Rs 60k subsidy) -> cuts bill to Rs 614/mo, pays back in 43.6 months (vs 155 mo for Hybrid!).",
        "Home SV-0011 (448h silent overload, Rs 2,146/mo): Buy Nothing = Unsafe. Best ROI: Aria Pro 2250 + 2x150Ah + Grid-Tie 2kW (Rs 1,12,500 net) -> 0h overload, saves Rs 1,514/mo (74.3 mo payback).",
        "Home SV-0025 (3,355 AC trips, Rs 2,436/mo): On Rs 1L budget, upgrade backup UPS first (reuse healthy 24V 150Ah for Rs 17,500, or Aria 3750); wait to add solar until Rs 1.58L net budget.",
        "Home SV-0019 (4kW solar + tiny 50Ah battery, 183 blackouts): Add 48V 50Ah LFP (Rs 54,000) -> stops evening blackouts & saves Rs 299/mo."
    ], GREEN)
    c.drawImage(os.path.join(FIGURES_DIR, "fig4_solar_utilization_and_curtailment.png"), 24, 32, width=795, height=250, preserveAspectRatio=True)
    c.showPage()

    # SLIDE 5: What We Left Out & Why (Part 5)
    _header(c, 5, "What We Left Out, Why & Key Assumptions", "Keeping our analysis honest: every data repair and assumption documented")
    _simple_card(c, 24, 295, 388, 220, "What We Fixed or Left Out (And Why)", [
        "Did NOT rely on all_devices.parquet: It drops all 12 older fw 1.x homes, hiding critical units SV-0023 & SV-0036.",
        "Left out fw 1.x codes 17 & 33: Isolated 1-row glitches (~40x/yr) on 3 older hybrids; unmapped in Arjun's notes.",
        "Repaired dirty logs: Removed 240 clock-reset rows (year 2000 in SV-0054), 7,394 duplicates, 86 SOC=255%, 113 temp=-40°C.",
        "Separated 3 Wi-Fi dropouts (SV-0002, 0029, 0012) from true power cuts."
    ], NAVY)
    _simple_card(c, 430, 295, 389, 220, "Explicit Assumptions (Part 4 Economics)", [
        "Lead-Acid Health: No BMS SOH exists, so we used heat (>=32.5°C), silent overloads & discharge Ah fade.",
        "BESCOM LT-1 Tariff (KERC FY25-27): Rs 5.80 + 9% duty + Rs 0.36 P&G = Rs 6.68/unit; Rs 490.50/mo fixed (3kW).",
        "PM Surya Ghar Subsidy (Rs 30k/60k/78k) applies to net-metered Grid-Tie (Helios GT), not non-export hybrids.",
        "Whitefield roof yield = 3.95 units/kW/day from uncurtailed SV-0042; prices from catalogue.csv incl. GST."
    ], BLUE)
    c.drawImage(os.path.join(FIGURES_DIR, "fig6_ml_benchmark_and_shap.png"), 24, 32, width=795, height=250, preserveAspectRatio=True)
    c.showPage()
    c.save()
    return pdf_path
