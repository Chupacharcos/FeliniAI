"""
FeliniAI — Detector de Alergias Felinas
FastAPI app — Puerto 8004
"""
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

from routers.analyze import router as analyze_router, load_models
from routers.info import router as info_router

app = FastAPI(
    title="FeliniAI — Detector de Alergias Felinas",
    description="Sistema de diagnóstico asistido de alergias en gatos: MobileNetV2 + XGBoost + Groq LLM",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analyze_router, tags=["Análisis"])
app.include_router(info_router, tags=["Información"])
from feature_importance import router as fi_router
app.include_router(fi_router, tags=["Explainability"])
from metrics_endpoint import router as metrics_router
app.include_router(metrics_router, tags=["Métricas"])


@app.on_event("startup")
async def startup():
    load_models()
    print("FeliniAI API iniciada en puerto 8004")


@app.get("/health")
async def health():
    from routers.analyze import xgb_model, vision_model
    return {
        "status": "ok",
        "service": "feliniai",
        "clinical_model": xgb_model is not None,
        "vision_model": vision_model is not None
    }
