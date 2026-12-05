"""Production FastAPI Service for Suryavolt Silent Fleet Intelligence."""

import os
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.config import OUTPUT_DIR
from src.recommendation_engine import recommend_system

app = FastAPI(
    title="Suryavolt Silent Fleet Intelligence API",
    description="Predictive maintenance, Bengaluru sales intelligence, and showroom recommendation engine.",
    version="1.0.0",
)


class RecommendRequest(BaseModel):
    area: str = Field("Whitefield", description="Bengaluru area name")
    monthly_bill_inr: float = Field(2146.0, ge=300)
    budget_inr: float = Field(120000.0, ge=0)
    roof_kwp: float = Field(2.0, ge=0, le=10)
    peak_load_w: float = Field(1772.0, ge=100)
    existing_setup: str = Field("small_ups", description="none | small_ups | mid_ups_24v | hybrid_50ah | healthy_ups")


def _read_csv_safe(fname: str) -> pd.DataFrame:
    path = os.path.join(OUTPUT_DIR, fname)
    if not os.path.exists(path):
        raise HTTPException(status_code=503, detail=f"Pipeline output missing: {fname}. Run run_all.py first.")
    return pd.read_csv(path)


@app.get("/health")
def health():
    return {"status": "ok", "service": "suryavolt-silent-fleet"}


@app.get("/fleet")
def get_fleet():
    df = _read_csv_safe("device_master.csv")
    return {"count": len(df), "devices": df.fillna("").to_dict(orient="records")}


@app.get("/call-list")
def get_call_list(tier: str | None = None):
    df = _read_csv_safe("call_list_prioritized.csv")
    if tier:
        df = df[df["action_tier"].str.contains(tier, case=False, na=False)]
    return {"count": len(df), "call_list": df.fillna("").to_dict(orient="records")}


@app.get("/areas")
def get_areas():
    df = _read_csv_safe("area_ranking.csv")
    return {"count": len(df), "areas": df.fillna("").to_dict(orient="records")}


@app.get("/benchmarks")
def get_benchmarks():
    df = _read_csv_safe("model_benchmarks.csv")
    return {"benchmarks": df.fillna("").to_dict(orient="records")}


@app.post("/recommend")
def post_recommend(req: RecommendRequest):
    area_df = _read_csv_safe("area_ranking.csv")
    return recommend_system(
        area=req.area,
        monthly_bill_inr=req.monthly_bill_inr,
        budget_inr=req.budget_inr,
        roof_kwp=req.roof_kwp,
        peak_load_w=req.peak_load_w,
        existing_setup=req.existing_setup,
        area_df=area_df,
    )
