import joblib
from pathlib import Path
from fastapi import APIRouter

router = APIRouter()
MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'xgb_allergy_classifier.pkl'

@router.get('/feature_importance')
def feature_importance():
    model = joblib.load(MODEL_PATH)
    importances = getattr(model, 'feature_importances_', None)
    if importances is None:
        return {'error': 'model has no feature_importances_'}
    top_idx = importances.argsort()[-5:][::-1]
    top_features = {f'feature_{i}': float(importances[i]) for i in top_idx}
    return {'top_features': top_features, 'total_features': len(importances)}