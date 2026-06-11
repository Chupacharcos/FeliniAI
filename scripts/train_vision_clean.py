"""
Fine-tuning MobileNetV2 con SPLIT LIMPIO por foto original (sin fuga).

El train_vision.py original hacía random_split sobre la carpeta aumentada:
variantes de la MISMA foto caían en train y val → la val_acc (93.4%) era una
cota superior optimista. Aquí el split es por GRUPO (foto original): los
nombres aumentados codifican la identidad (`orig_{stem}.jpg`, `aug_{stem}_{j}.jpg`),
así que agrupamos por stem y repartimos grupos completos 85/15 por clase.

Mismo protocolo que el original (MobileNetV2 congelado + últimas 3 capas,
sampler balanceado, Adam+coseno). Salidas:
  models/mobilenet_feline_clean.pt
  models/vision_clean_metrics.json   (val_acc limpia + reporte por clase)
  config.json: model_accuracy.vision_accuracy_clean
"""
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

DATA_DIR = Path('data/vision/augmented')
MODEL_PATH = 'models/mobilenet_feline_clean.pt'
METRICS_PATH = 'models/vision_clean_metrics.json'
EPOCHS = 12
BATCH_SIZE = 32
LR = 0.001
NUM_CLASSES = 6
MAX_TRAIN_PER_CLASS = 1200
MAX_VAL_PER_CLASS = 400
VAL_GROUP_FRACTION = 0.15
SEED = 42

_GROUP_RE = re.compile(r'^(?:orig_(?P<o>.+)|aug_(?P<a>.+)_\d+)\.jpg$')


def group_key(filename: str):
    m = _GROUP_RE.match(filename)
    if not m:
        return None
    return m.group('o') or m.group('a')


class ListDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items          # list[(path, label)]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = Image.open(path).convert('RGB')
        return self.transform(img), label


def build_split():
    classes = sorted(d.name for d in DATA_DIR.iterdir() if d.is_dir())
    assert len(classes) == NUM_CLASSES, f"esperaba {NUM_CLASSES} clases, hay {len(classes)}"
    rng = np.random.default_rng(SEED)

    train_items, val_items = [], []
    val_groups_all, train_groups_all = set(), set()
    for label, cls in enumerate(classes):
        groups = defaultdict(list)
        skipped = 0
        for f in (DATA_DIR / cls).iterdir():
            g = group_key(f.name)
            if g is None:
                skipped += 1
                continue
            groups[g].append((str(f), label))
        gkeys = sorted(groups)
        rng.shuffle(gkeys)
        n_val = max(1, int(len(gkeys) * VAL_GROUP_FRACTION))
        val_g, train_g = set(gkeys[:n_val]), set(gkeys[n_val:])
        val_groups_all |= {(cls, g) for g in val_g}
        train_groups_all |= {(cls, g) for g in train_g}

        tr = [it for g in train_g for it in groups[g]]
        va = [it for g in val_g for it in groups[g]]
        rng.shuffle(tr)
        rng.shuffle(va)
        tr = tr[:MAX_TRAIN_PER_CLASS]
        va = va[:MAX_VAL_PER_CLASS]
        train_items += tr
        val_items += va
        print(f"  {cls}: {len(gkeys)} fotos originales → train {len(train_g)}g/{len(tr)}img · "
              f"val {len(val_g)}g/{len(va)}img" + (f" · skip {skipped}" if skipped else ""))

    # Verificación anti-fuga: ningún grupo en ambos lados
    assert not (val_groups_all & train_groups_all), "FUGA: grupo en train y val"
    return classes, train_items, val_items


def main():
    print("=== FeliniAI — Fine-tuning MobileNetV2 (split limpio por foto) ===")
    device = torch.device('cpu')
    torch.set_num_threads(2)  # convivir con producción

    classes, train_items, val_items = build_split()
    print(f"Total: train {len(train_items)} · val {len(val_items)} (grupos disjuntos)")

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

    train_ds = ListDataset(train_items, train_transform)
    val_ds = ListDataset(val_items, val_transform)

    train_labels = [l for _, l in train_items]
    counts = np.bincount(train_labels, minlength=NUM_CLASSES).astype(float)
    weights = [1.0 / counts[l] for l in train_labels]
    sampler = WeightedRandomSampler(weights, num_samples=len(train_items), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    for param in model.features.parameters():
        param.requires_grad = False
    for layer in model.features[-3:]:
        for param in layer.parameters():
            param.requires_grad = True
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3), nn.Linear(in_features, 256), nn.ReLU(),
        nn.Dropout(0.2), nn.Linear(256, NUM_CLASSES))
    model = model.to(device)

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    best_val_acc, history = 0.0, []
    for epoch in range(EPOCHS):
        t0 = time.time()
        model.train()
        tr_correct = 0
        for imgs, labels in train_loader:
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            tr_correct += (out.argmax(1) == labels).sum().item()

        model.eval()
        va_correct = 0
        confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
        with torch.no_grad():
            for imgs, labels in val_loader:
                out = model(imgs)
                pred = out.argmax(1)
                va_correct += (pred == labels).sum().item()
                for t, p in zip(labels.numpy(), pred.numpy()):
                    confusion[t][p] += 1

        train_acc = tr_correct / len(train_items)
        val_acc = va_correct / len(val_items)
        scheduler.step()
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | Train: {train_acc:.3f} | "
              f"Val(limpia): {val_acc:.3f} | {time.time()-t0:.0f}s", flush=True)
        history.append({'epoch': epoch + 1, 'train_acc': round(train_acc, 4),
                        'val_acc': round(val_acc, 4)})

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            per_class = {
                classes[i]: {
                    "recall": round(confusion[i][i] / max(1, confusion[i].sum()), 4),
                    "support": int(confusion[i].sum()),
                } for i in range(NUM_CLASSES)
            }
            torch.save({'epoch': epoch + 1, 'model_state_dict': model.state_dict(),
                        'val_acc': val_acc, 'classes': classes}, MODEL_PATH)
            with open(METRICS_PATH, 'w') as f:
                json.dump({
                    "val_acc_clean": round(best_val_acc, 4),
                    "split": "por foto original (grupos disjuntos train/val), 85/15 por clase",
                    "n_train": len(train_items), "n_val": len(val_items),
                    "epochs_done": epoch + 1, "per_class_recall": per_class,
                    "history": history,
                    "nota": ("Métrica SIN fuga de augmentación — comparable de forma honesta. "
                             "La val_acc del split aleatorio antiguo (0.934) era cota superior."),
                }, f, ensure_ascii=False, indent=2)
            print(f"  *** guardado (val_acc limpia={val_acc:.4f}) ***", flush=True)

    with open('config.json') as f:
        cfg = json.load(f)
    cfg['model_accuracy']['vision_accuracy_clean'] = round(float(best_val_acc), 4)
    with open('config.json', 'w') as f:
        json.dump(cfg, f, indent=2)
    print(f"\nMejor val_acc LIMPIA: {best_val_acc:.4f} → {MODEL_PATH}")


if __name__ == '__main__':
    main()
