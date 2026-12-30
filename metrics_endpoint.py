import json
from pathlib import Path
from fastapi import APIRouter

router = APIRouter()
BASE = Path(__file__).resolve().parent
METRICS = BASE / 'models' / 'vision_clean_metrics.json'

@router.get('/vision/metrics')
def get_vision_metrics():
    data = json.loads(METRICS.read_text())
    return data