"""
Fine-tuning MobileNetV2 para clasificación visual de síntomas cutáneos felinos.
- Backbone: MobileNetV2 pre-entrenado en ImageNet
- Se congela backbone, se re-entrena sólo el clasificador final
- 30 epochs, batch=32, lr=0.001
- Output: models/mobilenet_feline.pt
- CPU-viable: 2-4 horas

Requiere: python scripts/augment.py ejecutado previamente
"""
import os
import sys
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms
from pathlib import Path

DATA_DIR = Path('data/vision/augmented')
MODEL_PATH = 'models/mobilenet_feline.pt'
EPOCHS = 30
BATCH_SIZE = 32
LR = 0.001
IMG_SIZE = 224
NUM_CLASSES = 6


def main():
    if not DATA_DIR.exists():
        print("ERROR: data/vision/augmented/ no existe.")
        print("Ejecutar primero: python scripts/download_vision_data.py && python scripts/augment.py")
        sys.exit(1)

    print("=== FeliniAI — Fine-tuning MobileNetV2 ===")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu (puede tardar 2-4h)'}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --- Transforms ---
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # --- Dataset ---
    full_dataset = datasets.ImageFolder(str(DATA_DIR))
    print(f"Clases detectadas: {full_dataset.classes}")
    print(f"Total imágenes: {len(full_dataset)}")

    val_size = int(0.15 * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size],
                                     generator=torch.Generator().manual_seed(42))

    # Aplicar transforms por separado
    train_ds.dataset.transform = train_transform
    val_ds.dataset.transform = val_transform

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # --- Modelo: MobileNetV2 con fine-tuning últimas 3 capas ---
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

    # Congelar backbone
    for param in model.features.parameters():
        param.requires_grad = False

    # Descongelar últimas 3 capas del backbone
    for layer in model.features[-3:]:
        for param in layer.parameters():
            param.requires_grad = True

    # Reemplazar clasificador
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, NUM_CLASSES)
    )
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parámetros entrenables: {total_params:,}")

    # --- Pesos de clase para compensar desequilibrio (eosinophilic_plaque x35 menos que dermatitis) ---
    import numpy as np
    class_counts = np.array([len(list((DATA_DIR / cls).glob('*.jpg')))
                              for cls in full_dataset.classes])
    class_weights = torch.tensor(1.0 / (class_counts / class_counts.min()),
                                 dtype=torch.float32).to(device)
    print(f"Pesos por clase: {dict(zip(full_dataset.classes, class_weights.tolist()))}")

    # --- Optimizador y scheduler ---
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # --- Training loop ---
    best_val_acc = 0.0
    history = []

    for epoch in range(EPOCHS):
        t0 = time.time()

        # Train
        model.train()
        train_loss, train_correct = 0.0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
            train_correct += (outputs.argmax(1) == labels).sum().item()

        # Validation
        model.eval()
        val_loss, val_correct = 0.0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()

        train_acc = train_correct / train_size
        val_acc = val_correct / val_size
        elapsed = time.time() - t0
        scheduler.step()

        print(f"Epoch {epoch+1:02d}/{EPOCHS} | "
              f"Train: {train_acc:.3f} | Val: {val_acc:.3f} | "
              f"LR: {scheduler.get_last_lr()[0]:.5f} | {elapsed:.0f}s")

        history.append({'epoch': epoch+1, 'train_acc': train_acc, 'val_acc': val_acc})

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'val_acc': val_acc,
                'classes': full_dataset.classes,
            }, MODEL_PATH)
            print(f"  *** Modelo guardado (val_acc={val_acc:.4f}) ***")

    print(f"\nMejor val_acc: {best_val_acc:.4f}")

    # Actualizar config.json
    with open('config.json') as f:
        cfg = json.load(f)
    cfg['vision_model_available'] = True
    cfg['model_accuracy']['vision_accuracy'] = round(float(best_val_acc), 4)
    with open('config.json', 'w') as f:
        json.dump(cfg, f, indent=2)

    print(f"\nModelo guardado en {MODEL_PATH}")
    print("=== Fine-tuning completado ===")


if __name__ == '__main__':
    main()
