"""Configuration, real KERC/BESCOM tariffs, PM Surya Ghar rules, and thresholds."""

import os

RAW_DATA_DIR = r"C:\Users\dinod\Downloads\silent_fleet_data\silent_fleet_data"
RAW_TELEMETRY_DIR = os.path.join(RAW_DATA_DIR, "telemetry")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# Real KERC / BESCOM LT-1 Domestic Tariff (FY 2025-26 & FY 2026-27)
# Source: KERC Tariff Order (LT-1 Domestic flat rate Rs 5.80/kWh + 9% Electricity Duty + Rs 0.36/kWh P&G)
BESCOM_ENERGY_BASE_INR = 5.80
BESCOM_ELECTRICITY_DUTY = 0.09
BESCOM_PG_SURCHARGE_INR = 0.36
BESCOM_MARGINAL_INR_PER_KWH = BESCOM_ENERGY_BASE_INR * (1 + BESCOM_ELECTRICITY_DUTY) + BESCOM_PG_SURCHARGE_INR  # 6.682
BESCOM_FIXED_PER_KW_INR = 150.0 * (1 + BESCOM_ELECTRICITY_DUTY)  # 163.50 (FY 2026-27)
BESCOM_EXPORT_SUBSIDIZED_INR = 2.25  # Midpoint of KERC Rs 1.96 - 2.58/kWh domestic subsidized export slab

# PM Surya Ghar: Muft Bijli Yojana Central Financial Assistance (grid-connected net-metered systems)
def pm_surya_ghar_subsidy(kwp: float) -> int:
    if kwp <= 0:
        return 0
    if kwp <= 2.0:
        return int(round(kwp * 30000))
    if kwp < 3.0:
        return int(round(60000 + (kwp - 2.0) * 18000))
    return 78000

# Engineering thresholds derived from fleet physics & failure observations
GRID_OUTAGE_VOLT_THRESHOLD_V = 150.0
GRID_SAG_LOW_V = 207.0
GRID_SWELL_HIGH_V = 253.0
LFP_SOH_WARNING_PCT = 90.0
LFP_SOH_CRITICAL_PCT = 88.0
LFP_SOH_EOL_PCT = 80.0
LFP_IMB_WARNING_MV = 50.0
LFP_IMB_CRITICAL_MV = 75.0
TEMP_STRESS_C = 35.0
LA_TEMP_APR_WARNING_C = 32.5
