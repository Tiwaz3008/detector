"""FastAPI-сервер сканера дипфейков: /health и /predict."""
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from inference import extract_face_crops, load_model, predict_prob

MODEL_PATH = Path("models/efficientnet_b0_best.pth")  # подставь реальное имя файла
THRESHOLD = 0.85   # рабочая точка сканера — как в eval.py
MAX_FRAMES = 10    # как в датасетном пайплайне

app = FastAPI(title="Deepfake Detector API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # для локальной разработки; перед деплоем сузить
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None


@app.on_event("startup")
def _startup():
    global model
    if not MODEL_PATH.is_file():
        raise RuntimeError(f"нет модели: {MODEL_PATH.resolve()}")
    model = load_model(str(MODEL_PATH))


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
async def predict(video: UploadFile = File(...)):
    if model is None:
        raise HTTPException(503, "модель ещё загружается")
    suffix = Path(video.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await video.read())
        tmp_path = Path(tmp.name)
    try:
        crops = extract_face_crops(tmp_path, max_frames=MAX_FRAMES)
        if not crops:
            raise HTTPException(400, "лица в видео не найдены")
        probs = [predict_prob(model, crop) for crop in crops]
        mean_prob = sum(probs) / len(probs)
        return {
            "verdict": "fake" if mean_prob >= THRESHOLD else "real",
            "prob": round(mean_prob, 4),
            "threshold": THRESHOLD,
            "n_frames_used": len(probs),
            "frame_probs": [round(p, 4) for p in probs],
        }
    finally:
        tmp_path.unlink(missing_ok=True)
