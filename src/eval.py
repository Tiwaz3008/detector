"""Оценка обученной модели на отложенном наборе (test/val/train).

Дополняет быстрый отчёт из train.py:
  - повторная оценка без переобучения;
  - отчёт на произвольном сплите;
  - кадровый и видео-уровень (mean prob + majority vote);
  - метрики на нескольких порогах, включая рабочую точку сканера (0.85);
  - balanced accuracy и топ ошибок по видео.

Модель: EfficientNet-B0 (torchvision), state_dict из train.py.
Класс 1 = fake, класс 0 = real — как в сканере.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

EXTS = {".jpg", ".jpeg", ".png"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = (224, 224)


# ----------------------------- данные -----------------------------

class EvalDataset(Dataset):
    def __init__(self, items, transform):
        # items: list[(frame_path: Path, label: int, video_path: Path)]
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        frame_path, label, video_path = self.items[idx]
        img = Image.open(frame_path).convert("RGB")
        return self.transform(img), label, str(frame_path), str(video_path)


def gather_items(splits, split):
    items = []
    for e in splits[split]:
        label = 1 if e["label"] == "fake" else 0
        video_dir = Path(e["path"])
        for f in sorted(video_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in EXTS:
                items.append((f, label, video_dir))
    return items


# ----------------------------- модель -----------------------------

def build_model(device):
    model = models.efficientnet_b0(weights=None)  # веса загрузим из state_dict
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    return model.to(device).eval()


# ----------------------------- метрики -----------------------------

def metrics_at(y_true, y_score, th):
    y_pred = (y_score >= th).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "threshold": float(th),
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(set(y_true)) > 1 else 0.0,
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                             "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
    }


def safe_auc(y_true, y_score):
    return float(roc_auc_score(y_true, y_score)) if len(set(y_true)) > 1 else None


def best_f1_threshold(y_true, y_score, grid_size=100):
    grid = np.linspace(0.01, 0.99, grid_size)
    best_f1, best_th = -1.0, 0.5
    for th in grid:
        f1 = f1_score(y_true, (y_score >= th).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_th = f1, float(th)
    return best_th, best_f1


def aggregate_by_video(video_paths, labels, probs):
    by_video = defaultdict(lambda: {"probs": [], "labels": []})
    for vp, lab, p in zip(video_paths, labels, probs):
        by_video[vp]["probs"].append(float(p))
        by_video[vp]["labels"].append(int(lab))
    videos = []
    for vp in sorted(by_video):
        arr = np.array(by_video[vp]["probs"])
        label = by_video[vp]["labels"][0]
        mean_prob = float(arr.mean())
        frac_fake = float((arr >= 0.5).mean())
        videos.append({
            "path": vp,
            "label": label,
            "n_frames": int(len(arr)),
            "mean_prob": mean_prob,
            "frac_fake_frames": frac_fake,
            "majority_vote": int(frac_fake >= 0.5),
        })
    return videos


# ----------------------------- вывод -----------------------------

def cm_line(m):
    return (f"TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}")


def format_section(title, y_true, y_score, thresholds):
    lines = [f"=== {title} ==="]
    auc = safe_auc(y_true, y_score)
    lines.append(f"AUC: {'n/a' if auc is None else f'{auc:.4f}'}")
    for th in thresholds:
        m = metrics_at(y_true, y_score, th)
        lines.append(
            f"th={m['threshold']:.2f}  "
            f"acc={m['accuracy']:.4f}  bal_acc={m['balanced_accuracy']:.4f}  "
            f"prec={m['precision']:.4f}  rec={m['recall']:.4f}  "
            f"f1={m['f1']:.4f}  mcc={m['mcc']:.4f}"
        )
        lines.append(f"  CM: {cm_line(m['confusion_matrix'])}")
    return "\n".join(lines)


def format_report(args, y_true, y_prob, videos, thresholds, best_th, top_errors):
    v_labels = np.array([v["label"] for v in videos])
    v_scores = np.array([v["mean_prob"] for v in videos])
    v_votes = np.array([v["majority_vote"] for v in videos])

    lines = [
        f"Сплит: {args.split}",
        f"Модель: {args.model}",
        f"Кадров: {len(y_true)}, видео: {len(videos)}",
        f"real кадров: {int((y_true == 0).sum())}, "
        f"fake кадров: {int((y_true == 1).sum())}",
        "",
        format_section("Кадровый уровень (mean prob по кадрам)", y_true, y_prob, thresholds),
        "",
        format_section("Видео-уровень (mean prob по видео)", v_labels, v_scores, thresholds),
        "",
        "=== Видео-уровень (majority vote) ===",
    ]
    for th in thresholds:
        m = metrics_at(v_labels, v_votes, th)  # vote не зависит от th, но пусть
        lines.append(
            f"acc={m['accuracy']:.4f}  bal_acc={m['balanced_accuracy']:.4f}  "
            f"prec={m['precision']:.4f}  rec={m['recall']:.4f}  "
            f"f1={m['f1']:.4f}  mcc={m['mcc']:.4f}"
        )
        lines.append(f"  CM: {cm_line(m['confusion_matrix'])}")
        break  # у vote нет порога — печатаем один раз

    lines += [
        "",
        f"=== Best-F1 порог (выбран на этом же наборе: {best_th:.4f}, "
        f"F1={best_f1_threshold(y_true, y_prob)[1]:.4f}) ===",
        "Оптимистичная оценка. Для честного выбора порога запусти на --split val.",
    ]
    m = metrics_at(y_true, y_prob, best_th)
    lines.append(
        f"acc={m['accuracy']:.4f}  prec={m['precision']:.4f}  "
        f"rec={m['recall']:.4f}  f1={m['f1']:.4f}  "
        f"bal_acc={m['balanced_accuracy']:.4f}  CM: {cm_line(m['confusion_matrix'])}"
    )

    lines += ["", f"=== Топ-{len(top_errors)} ошибок по видео (mean prob) ==="]
    if not top_errors:
        lines.append("  ошибок нет на пороге 0.5")
    for v in top_errors:
        lines.append(
            f"  true={'fake' if v['label'] else 'real'}  "
            f"mean_prob={v['mean_prob']:.3f}  "
            f"frac_fake_frames={v['frac_fake_frames']:.2f}  "
            f"n_frames={v['n_frames']}  {v['path']}"
        )
    return "\n".join(lines)


# ----------------------------- main -----------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=Path("models/efficientnet_b0_best.pth"))
    ap.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--thresholds", default="0.5,0.85",
                    help="пороги через запятую; 0.85 — рабочая точка сканера")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--top-errors", type=int, default=10)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-txt", type=Path, default=None)
    ap.add_argument("--device", default=None,
                    help="cuda|cpu (по умолчанию авто)")
    args = ap.parse_args()

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"device: {device}")

    if not args.model.is_file():
        sys.exit(f"[ERROR] нет модели: {args.model}")
    if not args.splits.is_file():
        sys.exit(f"[ERROR] нет splits: {args.splits}")

    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    if args.split not in splits:
        sys.exit(f"[ERROR] в {args.splits} нет секции '{args.split}'")

    items = gather_items(splits, args.split)
    if not items:
        sys.exit(f"[ERROR] в '{args.split}' нет изображений")

    label_counts = {int(l): 0 for l in {l for _, l, _ in items}}
    for _, l, _ in items:
        label_counts[l] += 1
    print(f"split={args.split}  кадров={len(items)}  "
          f"real={label_counts.get(0, 0)}  fake={label_counts.get(1, 0)}")

    eval_tf = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    loader = DataLoader(
        EvalDataset(items, eval_tf),
        batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    model = build_model(device)
    state = torch.load(args.model, map_location=device, weights_only=True)
    model.load_state_dict(state)

    probs, labels, video_paths = [], [], []
    with torch.no_grad():
        for imgs, batch_labels, _frame_paths, batch_video_paths in loader:
            imgs = imgs.to(device, non_blocking=True)
            logits = model(imgs)
            p = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
            probs.append(p)
            labels.append(batch_labels.numpy())
            video_paths.extend(batch_video_paths)

    y_prob = np.concatenate(probs)
    y_true = np.concatenate(labels)

    videos = aggregate_by_video(video_paths, y_true, y_prob)
    v_labels = np.array([v["label"] for v in videos])
    v_scores = np.array([v["mean_prob"] for v in videos])

    # топ ошибок по видео: сначала те, что классифицированы неверно при 0.5,
    # сортировка по удалённости от порога (уверенная ошибка — сверху)
    v_errors = [v for v in videos if v["majority_vote"] != v["label"]]
    v_errors.sort(key=lambda v: -abs(v["mean_prob"] - 0.5))
    top_errors = v_errors[: args.top_errors]

    thresholds = tuple(float(t) for t in args.thresholds.split(","))
    best_th, _ = best_f1_threshold(y_true, y_prob)

    report = format_report(args, y_true, y_prob, videos, thresholds,
                           best_th, top_errors)
    print("\n" + report)

    out_json = args.out_json or Path(f"models/eval_{args.split}.json")
    out_txt = args.out_txt or Path(f"models/eval_{args.split}.txt")

    summary = {
        "split": args.split,
        "model": str(args.model),
        "device": str(device),
        "n_frames": int(len(y_true)),
        "n_videos": int(len(videos)),
        "n_real_frames": int((y_true == 0).sum()),
        "n_fake_frames": int((y_true == 1).sum()),
        "frame_auc": safe_auc(y_true, y_prob),
        "frame_metrics": {f"th_{t}": metrics_at(y_true, y_prob, t)
                          for t in thresholds},
        "frame_best_f1_threshold": best_th,
        "frame_metrics_best_f1": metrics_at(y_true, y_prob, best_th),
        "video_auc": safe_auc(v_labels, v_scores),
        "video_metrics_mean_prob": {f"th_{t}": metrics_at(v_labels, v_scores, t)
                                    for t in thresholds},
        "video_metrics_majority_vote": metrics_at(
            v_labels, np.array([v["majority_vote"] for v in videos]), 0.5
        ),
        "videos": videos,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    out_txt.write_text(report, encoding="utf-8")
    print(f"\nJSON: {out_json}")
    print(f"TXT:  {out_txt}")


if __name__ == "__main__":
    main()