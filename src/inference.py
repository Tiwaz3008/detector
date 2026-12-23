"""Инференс для API-сканера: загрузка модели + извлечение кропов лиц.

Контракт:
  - load_model принимает файл с ЧИСТЫМ state_dict (torch.save(model.state_dict(), ...),
    как сохраняет train.py); чекпойнты с optimizer/epoch не поддерживаются;
  - архитектура efficientnet_b0, 2 класса; класс 1 = fake (FAKE_IDX);
  - препроцессинг импортируется из eval.py (EVAL_TF) — единый источник правды,
    рассинхрон с валидационным пайплайном невозможен;
  - predict_prob принимает кроп HxWx3 (RGB по умолчанию, bgr=True для OpenCV-массивов).
"""
import cv2
import torch
from PIL import Image
from torchvision import models

from eval import EVAL_TF

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 2
FAKE_IDX = 1

CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
PADDING_RATIO = 0.20


def load_model(path, device=DEVICE):
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


@torch.inference_mode()
def predict_prob(model, crop, bgr: bool = False) -> float:
    """Вероятность fake для одного кропа."""
    if crop.ndim != 3 or crop.shape[-1] != 3:
        raise ValueError(f"ожидался кроп HxWx3, получено {crop.shape}")
    if bgr:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    device = next(model.parameters()).device
    x = EVAL_TF(Image.fromarray(crop)).unsqueeze(0).to(device)
    probs = model(x).softmax(dim=1)
    return probs[0, FAKE_IDX].item()


def extract_face_crops(video_path, model_detector=CASCADE_PATH,
                       max_frames=30, every_n=2):
    detector = cv2.CascadeClassifier(model_detector)
    cap = cv2.VideoCapture(str(video_path))
    crops = []
    frame_idx = 0
    while len(crops) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % every_n == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detector.detectMultiScale(gray, scaleFactor=1.1,
                                              minNeighbors=5, minSize=(60, 60))
            if len(faces):
                # берём крупнейшее лицо на кадре
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                pad = int(max(w, h) * PADDING_RATIO)
                x0, y0 = max(0, x - pad), max(0, y - pad)
                x1, y1 = min(frame.shape[1], x + w + pad), min(frame.shape[0], y + h + pad)
                crop = frame[y0:y1, x0:x1]
                crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        frame_idx += 1
    cap.release()
    return crops
