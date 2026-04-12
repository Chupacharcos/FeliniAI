"""
Augmentación de imágenes para el dataset de visión felino.
Input: data/vision/raw/ (~4700 imágenes)
Output: data/vision/augmented/ (~18000-20000 imágenes)
Transforms: rotación +-30°, flip horizontal, zoom 80-120%, brillo/contraste, ruido gaussiano
"""
import os
import sys
import random
import numpy as np
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter

# Mapa de clases visuales: carpeta Roboflow -> clase unificada
CLASS_MAP = {
    'alopecia': 'alopecia',
    'cat-hairloss': 'alopecia',
    'Alopecia': 'alopecia',
    'dermatitis': 'dermatitis',
    'cat-dermatitis': 'dermatitis',
    'Dermatitis': 'dermatitis',
    'miliary_dermatitis': 'miliary_dermatitis',
    'miliary-dermatitis': 'miliary_dermatitis',
    'eosinophilic_plaque': 'eosinophilic_plaque',
    'eosinophilic-plaque': 'eosinophilic_plaque',
    'Eosinophilic Plague': 'eosinophilic_plaque',
    'flea': 'parasitos_externos',
    'ear-mite': 'parasitos_externos',
    'ear_mite': 'parasitos_externos',
    'parasites': 'parasitos_externos',
    'healthy': 'piel_sana',
    'normal': 'piel_sana',
    'Healthy': 'piel_sana',
    'discoloration': 'piel_sana',
}

TARGET_SIZE = (224, 224)
AUGMENTATIONS_PER_IMAGE = 4


def augment_image(img):
    """Aplica augmentaciones aleatorias a una imagen PIL."""
    imgs = []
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
        # Center crop a target size
        left = max(0, (nw - TARGET_SIZE[0]) // 2)
        top = max(0, (nh - TARGET_SIZE[1]) // 2)
        aug = aug.crop((left, top, left + TARGET_SIZE[0], top + TARGET_SIZE[1]))
        aug = aug.resize(TARGET_SIZE, Image.LANCZOS)

        # Brillo
        factor = random.uniform(0.7, 1.3)
        aug = ImageEnhance.Brightness(aug).enhance(factor)

        # Contraste
        factor = random.uniform(0.8, 1.2)
        aug = ImageEnhance.Contrast(aug).enhance(factor)

        # Ruido gaussiano
        if random.random() > 0.5:
            arr = np.array(aug, dtype=np.float32)
            noise = np.random.normal(0, 10, arr.shape)
            arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
            aug = Image.fromarray(arr)

        imgs.append(aug)
    return imgs


def process_dataset():
    raw_dir = Path('data/vision/raw')
    aug_dir = Path('data/vision/augmented')

    if not raw_dir.exists():
        print("ERROR: data/vision/raw/ no existe. Ejecutar download_vision_data.py primero.")
        sys.exit(1)

    aug_dir.mkdir(parents=True, exist_ok=True)

    # Crear directorios de clases
    classes = ['piel_sana', 'alopecia', 'dermatitis', 'miliary_dermatitis',
               'eosinophilic_plaque', 'parasitos_externos']
    for cls in classes:
        (aug_dir / cls).mkdir(exist_ok=True)

    total_processed = 0
    total_augmented = 0

    for img_path in raw_dir.rglob('*.jpg'):
        folder = img_path.parent.name
        target_class = CLASS_MAP.get(folder)
        if not target_class:
            continue

        try:
            img = Image.open(img_path).convert('RGB').resize(TARGET_SIZE, Image.LANCZOS)

            # Guardar original
            orig_out = aug_dir / target_class / f"orig_{img_path.stem}.jpg"
            img.save(orig_out, 'JPEG', quality=90)
            total_processed += 1

            # Guardar augmentadas
            augmented = augment_image(img)
            for j, aug_img in enumerate(augmented):
                aug_out = aug_dir / target_class / f"aug_{img_path.stem}_{j}.jpg"
                aug_img.save(aug_out, 'JPEG', quality=85)
                total_augmented += 1

        except Exception as e:
            print(f"  Error procesando {img_path}: {e}")
            continue

    print(f"\nAugmentación completada:")
    print(f"  Originales procesadas: {total_processed}")
    print(f"  Augmentadas generadas: {total_augmented}")
    print(f"  Total dataset: {total_processed + total_augmented}")

    for cls in classes:
        count = len(list((aug_dir / cls).glob('*.jpg')))
        print(f"  {cls}: {count} imágenes")

    print("\nPróximo paso: tmux new -s feliniai-train && python scripts/train_vision.py")


if __name__ == '__main__':
    process_dataset()
