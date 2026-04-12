"""
Descarga los datasets de Roboflow Universe para enfermedades felinas.
Versiones verificadas con la API.

Para ejecutar:
    cd /var/www/feliniai && source venv/bin/activate
    python scripts/download_vision_data.py
"""
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROBOFLOW_API_KEY = os.getenv('ROBOFLOW_API_KEY')

if not ROBOFLOW_API_KEY:
    print("ERROR: ROBOFLOW_API_KEY no configurada en .env")
    sys.exit(1)

try:
    from roboflow import Roboflow
except ImportError:
    os.system(f"{sys.executable} -m pip install roboflow -q")
    from roboflow import Roboflow

# Datasets verificados — versiones correctas comprobadas con API
DATASETS = [
    {
        'workspace': 'final-year-project-4qvyv',
        'project': 'cat-disease-detection',
        'version': 3,   # Version 3: 6770 train + 360 valid + 377 test (object-detection)
        'format': 'folder',
        'desc': '~7500 imágenes — enfermedades dérmicas felinas (object detection)'
    },
    {
        'workspace': 'fyp-634g7',
        'project': 'cat-skin-disease',
        'version': 1,   # Version 1: 552 train + 56 valid + 24 test (instance-segmentation)
        'format': 'coco',
        'desc': '632 imágenes — segmentación instancias piel felina'
    }
]


def download_all():
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    os.makedirs('data/vision/raw', exist_ok=True)

    for ds in DATASETS:
        print(f"\nDescargando: {ds['desc']}...")
        try:
            project = rf.workspace(ds['workspace']).project(ds['project'])
            dataset = project.version(ds['version']).download(
                ds['format'],
                location=f"data/vision/raw/{ds['project']}",
                overwrite=False
            )
            print(f"  OK: {ds['project']}")
        except Exception as e:
            print(f"  ERROR en {ds['project']}: {e}")
            continue

    print("\nDescarga completada. Verificando imágenes...")
    total = 0
    for root, dirs, files in os.walk('data/vision/raw'):
        imgs = [f for f in files if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        if imgs:
            print(f"  {root}: {len(imgs)} imágenes")
            total += len(imgs)
    print(f"\nTotal: {total} imágenes descargadas")

    if total > 0:
        print("\nPróximo paso: python scripts/augment.py")
    else:
        print("\nNo se descargaron imágenes. Verificar API key.")


if __name__ == '__main__':
    download_all()
