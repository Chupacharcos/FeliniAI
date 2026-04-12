"""
Augmentación de imágenes para el dataset de visión felino.

Maneja dos formatos de dataset:
  1. cat-disease-detection-v3 (multiclass): imágenes planas + _classes.csv
     - Clases 0-3 (sin nombre) → mapeadas a nuestras categorías visuales
  2. cat-skin-disease (COCO): imágenes planas + _annotations.coco.json
     - Clases nombradas: Alopecia, Eosinophilic Plague, Miliary Dermatitis

Output: data/vision/augmented/{clase}/*.jpg (~18000-20000 imágenes)
"""
import os
import sys
import json
import csv
import random
import numpy as np
from pathlib import Path
from PIL import Image, ImageEnhance

TARGET_SIZE = (224, 224)
AUGMENTATIONS_PER_IMAGE = 4

# Mapeo de clases unnamed (0-3) de cat-disease-detection a nuestras categorías.
# NOTA: los conteos del API de Roboflow son bounding-box level (OD project).
# A nivel de imagen (multiclass export): clase 0=2111, clase 1=2008, clase 2=2651, clase 3=~8 imgs.
# Clase 3 casi no existe a nivel imagen → la fusionamos con dermatitis.
# Clase 2 (2651 imgs, la más grande) → dermatitis generalizada
# Clase 1 (2008 imgs, JamurRobo=fungal) → parasitos/dermatitis parasitaria
# Clase 0 (2111 imgs) → piel_sana (sirve como baseline de piel afectada/moderada)
# Clase 3 (8 imgs) → dermatitis (para no perder las pocas imágenes disponibles)
# Alopecia, Eosinophilic Plaque, Miliary Dermatitis vienen de cat-skin-disease (COCO, nombradas)
CATDISEASE_CLASS_MAP = {
    '0': 'piel_sana',
    '1': 'parasitos_externos',
    '2': 'dermatitis',
    '3': 'dermatitis',
}

# Mapeo de clases nombradas de cat-skin-disease (COCO)
CATSKIN_CLASS_MAP = {
    'Alopecia': 'alopecia',
    'Eosinophilic Plague': 'eosinophilic_plaque',
    'Miliary Dermatitis': 'miliary_dermatitis',
}

VISUAL_CLASSES = [
    'piel_sana', 'alopecia', 'dermatitis',
    'miliary_dermatitis', 'eosinophilic_plaque', 'parasitos_externos'
]


def augment_image(img):
    """Aplica AUGMENTATIONS_PER_IMAGE versiones augmentadas de una imagen PIL."""
    results = []
    for _ in range(AUGMENTATIONS_PER_IMAGE):
        aug = img.copy()

        # Rotación +-30°
        angle = random.uniform(-30, 30)
        aug = aug.rotate(angle, expand=False, fillcolor=(128, 128, 128))

        # Flip horizontal
        if random.random() > 0.5:
            aug = aug.transpose(Image.FLIP_LEFT_RIGHT)

        # Zoom 80-120%
        zoom = random.uniform(0.8, 1.2)
        w, h = aug.size
        nw, nh = int(w * zoom), int(h * zoom)
        aug = aug.resize((nw, nh), Image.LANCZOS)
        left = max(0, (nw - TARGET_SIZE[0]) // 2)
        top = max(0, (nh - TARGET_SIZE[1]) // 2)
        aug = aug.crop((left, top, left + TARGET_SIZE[0], top + TARGET_SIZE[1]))
        aug = aug.resize(TARGET_SIZE, Image.LANCZOS)

        # Brillo
        aug = ImageEnhance.Brightness(aug).enhance(random.uniform(0.7, 1.3))

        # Contraste
        aug = ImageEnhance.Contrast(aug).enhance(random.uniform(0.8, 1.2))

        # Ruido gaussiano (50% de probabilidad)
        if random.random() > 0.5:
            arr = np.array(aug, dtype=np.float32)
            noise = np.random.normal(0, 10, arr.shape)
            arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
            aug = Image.fromarray(arr)

        results.append(aug)
    return results


def save_image_augmented(img_path, target_class, aug_dir, prefix=''):
    """Carga, redimensiona, guarda original + augmentadas. Retorna (n_orig, n_aug)."""
    try:
        img = Image.open(img_path).convert('RGB').resize(TARGET_SIZE, Image.LANCZOS)
        stem = f"{prefix}{img_path.stem}"

        # Original
        img.save(aug_dir / target_class / f"orig_{stem}.jpg", 'JPEG', quality=90)

        # Augmentadas
        for j, aug_img in enumerate(augment_image(img)):
            aug_img.save(aug_dir / target_class / f"aug_{stem}_{j}.jpg", 'JPEG', quality=85)

        return 1, AUGMENTATIONS_PER_IMAGE
    except Exception as e:
        print(f"  [WARN] Error en {img_path.name}: {e}")
        return 0, 0


def process_catdisease_multiclass(raw_dir, aug_dir):
    """
    Procesa cat-disease-detection-v3 (formato multiclass).
    Cada split tiene _classes.csv con one-hot: filename, 0, 1, 2, 3
    """
    dataset_dir = raw_dir / 'cat-disease-detection-v3'
    if not dataset_dir.exists():
        print("  [SKIP] cat-disease-detection-v3 no encontrado")
        return 0, 0

    print("\n[1/2] Procesando cat-disease-detection-v3 (multiclass)...")
    total_orig, total_aug = 0, 0

    for split in ['train', 'valid', 'test']:
        split_dir = dataset_dir / split
        csv_path = split_dir / '_classes.csv'
        if not csv_path.exists():
            continue

        with open(csv_path, newline='') as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        for row in rows:
            filename = row.get('filename', '')
            img_path = split_dir / filename
            if not img_path.exists():
                continue

            # One-hot: encontrar la clase activa
            class_idx = None
            for col in ['0', '1', '2', '3']:
                if row.get(col) == '1':
                    class_idx = col
                    break

            if class_idx is None:
                continue

            target_class = CATDISEASE_CLASS_MAP.get(class_idx)
            if not target_class:
                continue

            n_orig, n_aug = save_image_augmented(img_path, target_class, aug_dir, prefix=f'cd_{split}_')
            total_orig += n_orig
            total_aug += n_aug

        print(f"  {split}: {len(rows)} imágenes procesadas")

    print(f"  Subtotal: {total_orig} originales, {total_aug} augmentadas")
    return total_orig, total_aug


def process_catskin_coco(raw_dir, aug_dir):
    """
    Procesa cat-skin-disease (formato COCO).
    Cada split tiene _annotations.coco.json con categorías nombradas.
    """
    dataset_dir = raw_dir / 'cat-skin-disease'
    if not dataset_dir.exists():
        print("  [SKIP] cat-skin-disease no encontrado")
        return 0, 0

    print("\n[2/2] Procesando cat-skin-disease (COCO)...")
    total_orig, total_aug = 0, 0

    for split in ['train', 'valid', 'test']:
        split_dir = dataset_dir / split
        ann_path = split_dir / '_annotations.coco.json'
        if not ann_path.exists():
            continue

        with open(ann_path) as f:
            coco = json.load(f)

        # Mapeo id_categoria → nombre
        cat_id_to_name = {cat['id']: cat['name'] for cat in coco['categories']}

        # Mapeo image_id → filename
        img_id_to_file = {img['id']: img['file_name'] for img in coco['images']}

        # Para cada imagen, determinar su clase dominante (la que más anotaciones tiene)
        from collections import Counter
        img_class_votes = {}
        for ann in coco['annotations']:
            img_id = ann['image_id']
            cat_name = cat_id_to_name.get(ann['category_id'], '')
            target_class = CATSKIN_CLASS_MAP.get(cat_name)
            if target_class:
                img_class_votes.setdefault(img_id, Counter())[target_class] += 1

        processed = 0
        for img_id, votes in img_class_votes.items():
            target_class = votes.most_common(1)[0][0]
            filename = img_id_to_file.get(img_id, '')
            img_path = split_dir / filename
            if not img_path.exists():
                continue

            n_orig, n_aug = save_image_augmented(img_path, target_class, aug_dir, prefix=f'cs_{split}_')
            total_orig += n_orig
            total_aug += n_aug
            processed += 1

        print(f"  {split}: {processed} imágenes procesadas")

    print(f"  Subtotal: {total_orig} originales, {total_aug} augmentadas")
    return total_orig, total_aug


def process_dataset():
    raw_dir = Path('data/vision/raw')
    aug_dir = Path('data/vision/augmented')

    if not raw_dir.exists():
        print("ERROR: data/vision/raw/ no existe. Ejecutar download_vision_data.py primero.")
        sys.exit(1)

    aug_dir.mkdir(parents=True, exist_ok=True)
    for cls in VISUAL_CLASSES:
        (aug_dir / cls).mkdir(exist_ok=True)

    print("=== FeliniAI — Augmentación de Dataset Visual ===")
    print(f"Mapeo cat-disease-detection: {CATDISEASE_CLASS_MAP}")
    print(f"Mapeo cat-skin-disease:      {CATSKIN_CLASS_MAP}")

    n1_orig, n1_aug = process_catdisease_multiclass(raw_dir, aug_dir)
    n2_orig, n2_aug = process_catskin_coco(raw_dir, aug_dir)

    total_orig = n1_orig + n2_orig
    total_aug = n1_aug + n2_aug
    total = total_orig + total_aug

    print(f"\n{'='*50}")
    print(f"Augmentación completada:")
    print(f"  Originales procesadas: {total_orig}")
    print(f"  Augmentadas generadas: {total_aug}")
    print(f"  Total dataset:         {total}")
    print()
    for cls in VISUAL_CLASSES:
        count = len(list((aug_dir / cls).glob('*.jpg')))
        print(f"  {cls:25s}: {count:5d} imágenes")

    if total == 0:
        print("\n[ERROR] No se procesaron imágenes. Verificar datasets en data/vision/raw/")
        sys.exit(1)

    print("\nPróximo paso: tmux new -s feliniai-train && python scripts/train_vision.py")


if __name__ == '__main__':
    process_dataset()
