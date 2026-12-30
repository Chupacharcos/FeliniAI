import json
from pathlib import Path
import joblib
from fastapi import APIRouter

router = APIRouter()
MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'xgb_allergy_classifier.pkl'

@router.get('/explainability')
def explainability():
    model = joblib.load(MODEL_PATH)
    importances = getattr(model, 'feature_importances_', None)
    if importances is None:
        return {'error': 'model has no feature_importances_'}
    top_idx = importances.argsort()[-5:][::-1]
    return {'top_features_idx': top_idx.tolist(), 'top_importances': importances[top_idx].tolist()}