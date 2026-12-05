"""Master Orchestrator: Runs Phases 1-11 End-to-End and Verifies Outputs."""

import time
from src.etl_cleaning import run_etl
from src.feature_engineering import build_features
from src.sales_intelligence import build_sales_intelligence
from src.eda_visuals import generate_eda_artifacts
from src.ml_models import run_ml_and_predictive_maintenance
from src.recommendation_engine import export_part4_real_households
from src.pitch_deck_pdf import build_five_slide_pdf
from src.pitch_deck_pptx import build_five_slide_pptx


def main():
    t0 = time.time()
    print("[Phase 1-2] Running ETL & Data Cleaning across all 54 CSVs...")
    full_df, devices_rec, catalogue, audit_df = run_etl(save_parquet=True)
    print(f"  -> {len(full_df):,} clean rows | {len(devices_rec)} devices | {audit_df['n_dups_removed'].sum():,} dups removed")

    print("[Phase 4] Engineering daily & device-master physics features...")
    daily_df, master_df = build_features(full_df, devices_rec)
    print(f"  -> {len(daily_df):,} daily vectors | {len(master_df)} device master profiles")

    print("[Phase 7] Computing Bengaluru geographical sales intelligence...")
    area_df = build_sales_intelligence(master_df)
    print(f"  -> {len(area_df)} areas ranked | Top: {area_df.iloc[0]['area']} (score {area_df.iloc[0]['opportunity_score']})")

    print("[Phase 3] Generating EDA figures & interactive Folium Bengaluru map...")
    eda_paths = generate_eda_artifacts(full_df, daily_df, master_df, area_df)
    print(f"  -> Generated {len(eda_paths)} visual artifacts")

    print("[Phase 5-6] Running ML benchmarks, SARIMA, IsolationForest, Clustering, SHAP, LIME & Call List...")
    ml_out = run_ml_and_predictive_maintenance(daily_df, master_df)
    print("\n--- MODEL BENCHMARKS ---")
    print(ml_out["benchmarks"].to_string(index=False))
    print(f"\nSARIMA SV-0044 4-week holdout MAE: {ml_out['sarima_sv44_4w_mae_mv']} mV | Next 4w forecast: {ml_out['sarima_sv44_next4w_mv']}")
    print("LIME SV-0044 top drivers:", ml_out["lime_sv44"][:3])

    print("\n[Phase 8] Running Part 4 Digital Twin Showroom simulations for real Whitefield households...")
    p4_df = export_part4_real_households(area_df)
    print(f"  -> Exported {len(p4_df)} evaluated options across 4 real Whitefield households")

    print("[Phase 11] Building exact 5-slide competition PDF & PPTX decks...")
    pdf_path = build_five_slide_pdf(master_df, ml_out["call_list"], area_df, ml_out)
    pptx_path = build_five_slide_pptx()
    print(f"  -> Saved 5-slide PDF: {pdf_path}")
    print(f"  -> Saved 5-slide PPTX: {pptx_path}")
    print(f"\nDONE in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
