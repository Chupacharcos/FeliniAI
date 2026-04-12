"""
Descarga los 3 datasets de Roboflow Universe para enfermedades felinas.
Requiere: ROBOFLOW_API_KEY en .env
Total estimado: ~4.7GB, ~4700 imágenes base.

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
    print("Pasos para obtenerla:")
    print("  1. Crear cuenta gratuita en app.roboflow.com")
    print("  2. Settings -> API Keys -> Copy")
    print("  3. Añadir al .env: ROBOFLOW_API_KEY=rf_xxxxxxxxx")
    sys.exit(1)

try:
    from roboflow import Roboflow
except ImportError:
    print("Instalando roboflow...")
    os.system(f"{sys.executable} -m pip install roboflow -q")
    from roboflow import Roboflow


DATASETS = [
    {
        'workspace': 'final-year-project-4qvyv',
        'project': 'cat-disease-detection',
        'version': 1,
        'desc': '3662 imágenes — enfermedades dérmicas felinas'
    },
    {
        'workspace': 'university-uniform-detection',
        'project': 'pet-skin-disease-detection-6xaah',
        'version': 1,
        'desc': 'Alopecia, cat-dermatitis, Eosinophilic Plague, flea'
    },
    {
        'workspace': 'fyp-634g7',
        'project': 'cat-skin-disease',
        'version': 1,
        'desc': '632 imágenes — segmentación instancias'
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
                'folder',
                location=f"data/vision/raw/{ds['project']}",
                overwrite=False
            )
            print(f"  OK: {ds['project']}")
        except Exception as e:
            print(f"  ERROR en {ds['project']}: {e}")
            print("  Continuando con el siguiente...")
            continue

    print("\nDescarga completada. Verificando...")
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
        print("\nNo se descargaron imágenes. Verificar API key y acceso a Roboflow.")


if __name__ == '__main__':
    download_all()
