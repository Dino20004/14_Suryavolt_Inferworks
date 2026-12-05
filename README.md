<p align="center">
  <img src="assets/suryavolt_logo.png" alt="Suryavolt Power Systems" width="380" />
</p>

# Suryavolt Power Systems — The Silent Fleet Intelligence Platform

An end-to-end IoT telemetry analytics, predictive maintenance, geospatial sales intelligence, and honest showroom recommendation system built for **Suryavolt Power Systems** (*InferWorks Hackathon 2026*).

It ingests **12 months of 5-minute IoT telemetry (`5,658,105` raw rows / `5,650,471` cleaned rows)** across **all 54 connected homes and commercial units in Bengaluru**, reconciles legacy firmware differences, predicts battery and inverter failures weeks before customer complaints, ranks Bengaluru sales territories, and powers an interactive customer buying advisor calibrated with real **KERC / BESCOM LT-1 tariffs** and **PM Surya Ghar subsidies**.

---

## Key Business Answers at a Glance

1. **Who Needs a Call This Week? (`25 / 54` Actionable Units):**
   * **10 Imminent Lithium (LFP) Failures (P1):** Units crossing `≥50 mV` cell imbalance or `<88%` SOH (`SV-0044`, `SV-0007`, `SV-0030`, `SV-0043`, `SV-0014`, `SV-0017`, `SV-0023` [fw 1.3.8], `SV-0038`, `SV-0013`, `SV-0019`), matching the exact pre-failure signature observed prior to all 3 mid-year `E04` battery replacements (`SV-0004`, `SV-0035`, `SV-0054`).
   * **1 Repeat Failure Alert (P1):** `SV-0054` (Whitefield) had its battery replaced Oct 2025, and its new pack is already overheating (`33.7°C`) under `689 E01` + `409 E03` faults.
   * **8 Cooking Lead-Acid Units (P1):** Heavy appliances (`224–448 hrs/yr` overload) heat batteries to `32.9–34.2°C` (`SV-0011`, `SV-0036` [fw 1.3.8], `SV-0015`, `SV-0025`, `SV-0045`, `SV-0051`, `SV-0049`, `SV-0041`). Five of these models do not log `E01` fault codes, hiding the issue from fault logs.
   * **3 Zero-ROI Solar Settings Traps (P2):** `SV-0002`, `SV-0018`, and `SV-0021` have `3 kWp` solar panels stuck in `utility_first` mode (`0.04–0.13 kWh/day` yield)—fixable with a 10-minute setting change (`SVC-CONFIG` ₹600).
   * **3 Sizing / Expansion Opportunities (P2/P3):** `SV-0046`, `SV-0032`, and `SV-0004` (`337 days/yr` full by 11 AM).

2. **Where & What to Sell Across Bengaluru (Kavya's Question):**
   * **Zone 1 (55% Marketing Budget):** **Peenya Industrial** (`271` cuts / `178 hrs/yr` up to 5 hrs), **Whitefield** (`#1` Residential/IT market: `224` cuts / `124 hrs/yr`, worst voltage sags `112.7 E05/yr`), and **Electronic City Phase 1** (`164` cuts / `84 hrs/yr`). Pairwise neighbor outage correlation is `0.844` (Peenya) and `0.810` (Whitefield), proving real feeder-level grid stress.
   * **Zone 2 (25% Budget):** **Kadugodi** (`52h`), **Kengeri** (`41h`), **Yelahanka** (`38h`).
   * **Zone 3 (20% Budget — Stop Overselling 3,750 VA Backup):** **Indiranagar** (`3.2h/yr`, `5 min` median), **Jayanagar** (`9.9h/yr`), **Sarjapur Road** (`14.3h/yr`), **Koramangala** (`18.8h/yr`), **Marathahalli** (`22.1h/yr`), **BTM Layout** (`26.4h/yr`). Nine `≥3,750 VA` units were oversold here despite `49–86%` of outages lasting `≤10 min`. Switch pitch to **Grid-Tie Solar (`Helios GT 3K / 5K`)**.

3. **"So What Should I Buy?" (Honest Buying Guide):**
   * Using real **BESCOM LT-1 (`₹6.68/kWh`)** and **PM Surya Ghar CFA (`₹30k/60k/78k`)**, keeping a healthy existing UPS + adding **Grid-Tie Solar (`Helios GT 3K + 2 kWp`, `₹66,000` net)** pays back in **`43.6 months` (`SV-0009`)**, compared to **`155.2 months`** for a non-exporting Solar Hybrid.

---

## Screenshots of What Was Built

### 1. Streamlit Command Center — Analytics Dashboard
![Dashboard Overview](assets/screenshots/01_dashboard.png)

### 2. Pastel Priority Customer Call List
![Customer Call List](assets/screenshots/02_call_list.png)

### 3. Integrated Customer / Honest Buying Guide
![Customer Buying Guide](assets/screenshots/03_customer_buying_guide.png)

### 4. Board Questions (1–4) with Data Proofs & Solutions
![Board Questions Proof](assets/screenshots/04_questions.png)

### 5. Interactive Bengaluru Geospatial Risk Map (Folium + OpenStreetMap)
![Bengaluru Geospatial Map](assets/screenshots/05_bengaluru_map.png)

### 6. Standalone Showroom Advisor Web App (`showroom_advisor.html`)
![Standalone Showroom Advisor](assets/screenshots/06_showroom_advisor_html.png)

---

## Features & Engineering Pipeline Explained

| Module | What Was Engineered & Used |
|---|---|
| **[src/etl_cleaning.py](src/etl_cleaning.py)** | • **Full 54-Unit Recovery:** Bypassed `all_devices.parquet` (which silently omits all `12` fw 1.x units) and unified all 54 CSVs.<br>• **Firmware 1.x Translation:** Converted UTC epoch timestamps → IST, °F → °C, inverted `ibat` sign convention, normalized `SV0020` → `SV-0020`, mapped numeric `err` (`0–6` → `E00–E06`), and flagged unmapped codes `17` & `33`.<br>• **Automated Repair:** Removed `240` corrupted `2000-01-01` RTC rows (`SV-0054`), removed `7,394` duplicate rows, nulled `86` sentinel SOC (`255%`) and `113` sentinel temp (`-40°C`) values, distinguished `3` Wi-Fi dropouts (`SV-0002`, `SV-0029`, `SV-0012`) from power cuts, and reconciled stale `devices.csv` priorities (`SV-0002`, `SV-0035`) + 4 mid-year battery swaps. |
| **[src/feature_engineering.py](src/feature_engineering.py)** | • Built **`19,702` daily vectors** and **`54` device master profiles**.<br>• **Physics & Health Features:** LFP SOH linear degradation slope (`%/month`), `cell_imbalance_mv` velocity (`mV/month`), Remaining Useful Life (`RUL` to 80% SOH), effective usable capacity (`Ah / ΔSOC` during outage runs), normalized per-12V internal resistance proxy (`(V_oc - V_bat)/I`), thermal stress score (`>35°C` hrs), deep DoD (`<20%` SOC hrs), silent overload hours (`load > rated_w`), diurnal day/night load split, and 11 AM solar curtailment days. |
| **[src/ml_models.py](src/ml_models.py)** | • **Leak-Free Validation:** 5-fold `StratifiedGroupKFold` / `GroupKFold` grouped strictly by `device_id` (~2,500 home-weeks).<br>• **2-Week Risk Classification (6 Models):** **XGBoost (`ROC-AUC 0.9207`, `PR-AUC 0.5999`, `F1 0.5446`)**, LightGBM (`0.9072`), RandomForest (`0.9084`), SVM (`0.9060`), LogisticRegression (`0.9016`, `0.7705` Recall), MLP (`0.8716`).<br>• **Next-Week Imbalance Regression (6 Models):** **RandomForestRegressor (`MAE 1.129 mV`, `MAPE 3.55%`)** vs XGBoost (`1.434 mV`), LightGBM (`1.536 mV`), Ridge (`2.224 mV`), SVR (`3.054 mV`), MLP (`3.300 mV`).<br>• **Time-Series, Anomaly & Segmentation:** `SARIMAX(1,1,1)` (`1.55 mV` 4-week holdout MAE on `SV-0044`), `IsolationForest` anomaly scoring, `KMeans` (`k=4`, Silhouette `0.353`) / `Agglomerative` / `DBSCAN` clustering, plus **SHAP**, **LIME**, and **Permutation Importance**. |
| **[src/sales_intelligence.py](src/sales_intelligence.py)** | • Ranked all 12 Bengaluru areas on composite opportunity score (outage hours, `E05` voltage faults, load demand, long-cut tail), computed uncurtailed rooftop yield (`kWh/kWp/day`), flagged 9 oversized `3,750+ VA` sales in short-blink zones, and produced marketing budget & SKU allocation rules. |
| **[src/recommendation_engine.py](src/recommendation_engine.py)** | • Physics-based showroom simulator comparing `BUY`, `UPGRADE`, `WAIT`, and `DO NOTHING` in ₹ and payback months using KERC FY 2025–27 LT-1 tariffs, PM Surya Ghar CFA subsidies, BESCOM export credits (`₹2.25/kWh`), and area outage/solar telemetry. |
| **[app/streamlit_app.py](app/streamlit_app.py)** | • Branded sidebar-navigation BI platform with **Dashboard** (6 interactive Plotly charts), **Who to Call This Week** (pastel priority rows), **Where & What to Sell** (PyDeck 3D geo map + area table), **Customer Buying Guide** (integrated 2×2 Honest Buying Guide calculator), **Questions (1–4)** dropdown with proof charts & solutions, and bottom-left **Technical & AI Details**. |
| **[api/main.py](api/main.py)** | • Production **FastAPI** service exposing `/health`, `/fleet`, `/call-list`, `/areas`, `/benchmarks`, and `POST /recommend` with Swagger UI at `/docs`. |
| **[src/pitch_deck_pdf.py](src/pitch_deck_pdf.py)** | • Automated **5-slide PDF pitch deck** (`outputs/Suryavolt_Silent_Fleet_5_Slides.pdf`) embedding the Suryavolt logo, KPI pills, and high-DPI analytical figures in the exact hackathon submission order. |

---

## Project Structure

```text
silent_fleet_solution/
├── api/main.py                        # FastAPI REST endpoints & Swagger docs
├── app/streamlit_app.py               # Multi-page Suryavolt Command Center UI
├── assets/
│   ├── suryavolt_logo.png             # Brand logo used across UI, PDF & map
│   └── screenshots/                   # Verified UI screenshots
├── outputs/
│   ├── Suryavolt_Silent_Fleet_5_Slides.pdf
│   ├── bengaluru_fleet_map.html       # Interactive Folium OpenStreetMap map
│   ├── call_list_prioritized.csv
│   ├── area_ranking.csv
│   ├── part4_real_household_recommendations.csv
│   ├── model_benchmarks.csv
│   ├── xai_feature_importance.csv
│   ├── data_cleaning_audit.csv
│   ├── device_master.csv
│   └── figures/                       # 6 high-DPI analytical PNG figures
├── src/                               # Modular ETL, features, ML, sales, advisor & PDF modules
├── showroom_advisor.html              # Standalone zero-backend Showroom Buying Guide
├── run_all.py                         # One-command pipeline orchestrator (Phases 1–11)
└── requirements.txt
```

---

## How to Run Locally

```bash
pip install -r requirements.txt

# 1. Re-run full ETL, feature engineering, ML benchmarks, charts, map & 5-slide PDF
python run_all.py

# 2. Launch the Suryavolt Streamlit Command Center (http://127.0.0.1:8501)
streamlit run app/streamlit_app.py

# 3. Launch the FastAPI REST Service (http://127.0.0.1:8000/docs)
uvicorn api.main:app --reload
```
