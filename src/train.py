"""Обучение бинарного классификатора real/fake на кропах лиц."""
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_WORKERS = 4

STAGE1_EPOCHS = 5
STAGE2_EPOCHS = 10
LR_STAGE1 = 1e-3
LR_STAGE2 = 1e-5
EARLY_STOP_PATIENCE = 3
THRESHOLDS = (0.5, 0.85)

FACES_DIR = Path("data/faces")
SPLITS_FILE = Path("data/splits.json")
MODEL_PATH = Path("models/efficientnet_b0_best.pth")
HISTORY_PATH = Path("models/history.json")
TEST_METRICS_PATH = Path("models/test_metrics.json")

EXTS = {".jpg", ".jpeg", ".png"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class RandomJPEG:
    """Имитация повторного JPEG-сжатия — домен-шифт для deepfake.
    Применяется ДО Resize, к «родному» разрешению кропа."""

    def __init__(self, min_q=60, max_q=95, p=0.5):
        self.min_q, self.max_q, self.p = min_q, max_q, p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        q = random.randint(self.min_q, self.max_q)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class FaceDataset(Dataset):
    def __init__(self, entries, transform):
        self.items = []
        for e in entries:
            label = 1 if e["label"] == "fake" else 0
            for f in Path(e["path"]).iterdir():
                if f.suffix.lower() in EXTS:
                    self.items.append((f, label))
        if not self.items:
            raise RuntimeError("Пустой датасет: ни одного изображения")
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

    def class_counts(self):
        n = len(self.items)
        n_fake = sum(l for _, l in self.items)
        return n - n_fake, n_fake  # (n_real, n_fake)


def build_transforms():
    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        RandomJPEG(min_q=60, max_q=95, p=0.5),
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def validate_splits(splits):
    for name in ("train", "val", "test"):
        if name not in splits:
            raise KeyError(f"В splits.json нет секции '{name}'")
        labels = {e["label"] for e in splits[name]}
        unknown = labels - {"real", "fake"}
        if unknown:
            raise ValueError(f"{name}: неизвестные метки {unknown}")
        missing = [e["path"] for e in splits[name] if not Path(e["path"]).is_dir()]
        if missing:
            raise FileNotFoundError(f"{name}: нет папок {missing[:3]}")

    def paths(section):
        return {e["path"] for e in splits[section]}

    tr, va, te = paths("train"), paths("val"), paths("test")
    if (tr & va) or (tr & te) or (va & te):
        raise ValueError("Одинаковые пути в разных сплитах — утечка")

    def video_names(section):
        names = set()
        for e in splits[section]:
            p = Path(e["path"])
            try:
                names.add(str(p.relative_to(FACES_DIR)))
            except ValueError:
                raise ValueError(
                    f"Путь {p} не внутри {FACES_DIR}: splits.json должен "
                    f"хранить пути вида data/faces/<real|fake>/<video>"
                )
        return names

    leak_va = video_names("train") & video_names("val")
    leak_te = (video_names("train") | video_names("val")) & video_names("test")
    if leak_va or leak_te:
        raise ValueError(
            f"Утечка по видео: train∩val={sorted(leak_va)}, "
            f"(train|val)∩test={sorted(leak_te)}"
        )


def make_loaders(splits):
    train_tf, eval_tf = build_transforms()
    train_ds = FaceDataset(splits["train"], train_tf)
    val_ds = FaceDataset(splits["val"], eval_tf)
    test_ds = FaceDataset(splits["test"], eval_tf)

    n_real, n_fake = train_ds.class_counts()
    print(f"train: real={n_real}, fake={n_fake}")
    if n_real == 0 or n_fake == 0:
        raise RuntimeError(
            f"В train нет примеров одного из классов: real={n_real}, fake={n_fake}"
        )

    labels = np.array([l for _, l in train_ds.items])
    counts = np.bincount(labels, minlength=2)
    weights = 1.0 / counts[labels]
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(weights),
        num_samples=len(weights),
        replacement=True,
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)
    return train_loader, val_loader, test_loader


def build_model(device):
    model = models.efficientnet_b0(
        weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
    )
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    return model.to(device)


def run_epoch(model, loader, criterion, optimizer, scaler, device, train):
    model.train(train)
    total_loss = 0.0
    probs_all, labels_all = [], []

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs)
                loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item() * imgs.size(0)
        probs_all.append(
            torch.softmax(logits.float(), dim=1)[:, 1].detach().cpu().numpy()
        )
        labels_all.append(labels.detach().cpu().numpy())

    probs = np.concatenate(probs_all)
    labels = np.concatenate(labels_all)
    preds = (probs >= 0.5).astype(int)
    return {
        "loss": total_loss / len(loader.dataset),
        "acc": accuracy_score(labels, preds),
        "auc": roc_auc_score(labels, probs) if len(set(labels)) > 1 else 0.0,
        "prec": precision_score(labels, preds, zero_division=0),
        "rec": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
    }


def make_optimizer(model, stage, lr):
    if stage == "stage2":
        # голове больший LR, фичам — базовый
        return torch.optim.AdamW([
            {"params": model.features.parameters(), "lr": lr},
            {"params": model.classifier.parameters(), "lr": lr * 10},
        ], lr=lr)
    return torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )


def train_stage(model, train_loader, val_loader, device, stage, epochs, lr,
                history, global_best_auc=-1.0):
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, stage, lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_auc, best_state, bad = -1.0, None, 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, optimizer, scaler,
                       device, True)
        va = run_epoch(model, val_loader, criterion, None, None, device, False)
        scheduler.step()
        print(
            f"[{stage}] ep {epoch}/{epochs} | "
            f"tr loss={tr['loss']:.4f} auc={tr['auc']:.4f} acc={tr['acc']:.4f} | "
            f"val loss={va['loss']:.4f} auc={va['auc']:.4f} acc={va['acc']:.4f} "
            f"f1={va['f1']:.4f} | {time.time()-t0:.1f}s",
            flush=True,
        )
        history.append({"stage": stage, "epoch": epoch, **tr,
                        **{f"val_{k}": v for k, v in va.items()}})

        if va["auc"] > best_auc:
            best_auc = va["auc"]
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            bad = 0
            # сохраняем сразу: лучшая модель этапа обновляет файл, только
            # если она лучше глобального рекорда всех этапов
            if best_auc > global_best_auc:
                global_best_auc = best_auc
                torch.save(model.state_dict(), MODEL_PATH)
                print(f"[{stage}] новый глобальный рекорд: {best_auc:.4f}, "
                      f"сохранено в {MODEL_PATH}", flush=True)
        else:
            bad += 1
            if bad >= EARLY_STOP_PATIENCE:
                print(f"[{stage}] early stop (patience {EARLY_STOP_PATIENCE})",
                      flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_auc, global_best_auc


def evaluate_test(model, test_loader, device, thresholds=THRESHOLDS):
    model.eval()
    y_true, y_prob = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device, non_blocking=True)
            logits = model(imgs)
            y_prob.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
            y_true.append(labels.numpy())
    y_true = np.concatenate(y_true)
    y_prob = np.concatenate(y_prob)

    out = {
        "n": int(len(y_true)),
        "auc": float(roc_auc_score(y_true, y_prob)) if len(set(y_true)) > 1 else 0.0,
    }
    for th in thresholds:
        pred = (y_prob >= th).astype(int)
        out[f"th_{th}"] = {
            "acc": float(accuracy_score(y_true, pred)),
            "prec": float(precision_score(y_true, pred, zero_division=0)),
            "rec": float(recall_score(y_true, pred, zero_division=0)),
            "f1": float(f1_score(y_true, pred, zero_division=0)),
            "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
        }
    return out


def main():
    set_seed(SEED)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    splits = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    validate_splits(splits)

    train_loader, val_loader, test_loader = make_loaders(splits)
    model = build_model(device)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    history = []

    # Этап 1: заморожен feature extractor, обучается только голова
    for p in model.features.parameters():
        p.requires_grad = False
    auc1, global_best = train_stage(model, train_loader, val_loader, device,
                                    "stage1", STAGE1_EPOCHS, LR_STAGE1, history)

    # Этап 2: fine-tune всей сети с меньшим LR
    for p in model.features.parameters():
        p.requires_grad = True
    auc2, global_best = train_stage(model, train_loader, val_loader, device,
                                    "stage2", STAGE2_EPOCHS, LR_STAGE2, history,
                                    global_best)

    print(f"best val auc: stage1={auc1:.4f}, stage2={auc2:.4f}")
    print(f"модель (глобальный рекорд {global_best:.4f}): {MODEL_PATH}")

    # Тест на лучшей модели в рабочей точке сканера
    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device, weights_only=True)
    )
    test_metrics = evaluate_test(model, test_loader, device)
    print(f"test: {test_metrics}")

    HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
    TEST_METRICS_PATH.write_text(json.dumps(test_metrics, indent=2),
                                 encoding="utf-8")
    print(f"история: {HISTORY_PATH}")
    print(f"тест: {TEST_METRICS_PATH}")


if __name__ == "__main__":
    main()
