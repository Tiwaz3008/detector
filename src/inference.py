"""Инференс для API-сканера: загрузка модели + извлечение кропов лиц.

Пайплайн воспроизводит подготовку датасета (frames_extract + face_crop):
  - кадры равномерно по всей длине видео, до MAX_FRAMES (step = total // MAX_FRAMES,
    как в frames_extract и extract_face_crops);
  - детекция лиц MTCNN, порог уверенности 0.9;
  - до 2 лучших лиц с кадра (по confidence);
  - кроп без паддинга, ровно по боксу; кроп RGB,
    ресайз до 224x224 делает EVAL_TF.

Контракт load_model: чистый state_dict (как сохраняет train.py),
архитектура efficientnet_b0, 2 класса, класс 1 = fake.
"""
import cv2
import torch
from mtcnn import MTCNN
from PIL import Image
from torchvision import models

from eval import EVAL_TF

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 2
FAKE_IDX = 1

MAX_FRAMES = 10        # как в frames_extract
CONF_THRESHOLD = 0.9   # как в face_crop
MAX_FACES = 2          # как в face_crop

detector = MTCNN()  # один детектор на весь процесс, создаётся при старте


def load_model(path, device=DEVICE):
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


@torch.inference_mode()
def predict_prob(model, crop, bgr: bool = False) -> float:
    """Вероятность fake для одного кропа (HxWx3)."""
    if crop.ndim != 3 or crop.shape[-1] != 3:
        raise ValueError(f"ожидался кроп HxWx3, получено {crop.shape}")
    if bgr:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    device = next(model.parameters()).device
    x = EVAL_TF(Image.fromarray(crop)).unsqueeze(0).to(device)
    probs = model(x).softmax(dim=1)
    return probs[0, FAKE_IDX].item()


def extract_face_crops(video_path, max_frames=MAX_FRAMES):
    """Кропы лиц из видео: кадры равномерно по длине, MTCNN,
    до MAX_FACES лиц с кадра. Возвращает список RGB-массивов (HxWx3, uint8)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []
    step = max(1, total // max_frames)

    crops = []
    for k in range(max_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k * step)
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        try:
            results = detector.detect_faces(rgb)
        except Exception:
            continue  # сбой на одном кадре не убивает видео, как в face_crop
        good = [r for r in results if r["confidence"] >= CONF_THRESHOLD]
        good.sort(key=lambda r: r["confidence"], reverse=True)
        h, w = rgb.shape[:2]
        for r in good[:MAX_FACES]:
            x, y, fw, fh = (int(v) for v in r["box"])
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(w, x + fw), min(h, y + fh)
            if x1 <= x0 or y1 <= y0:
                continue
            face = rgb[y0:y1, x0:x1]
            if face.size:
                crops.append(face)
    cap.release()
    return crops
