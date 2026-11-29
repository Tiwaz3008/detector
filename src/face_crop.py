import os
import cv2
import sys
from mtcnn import MTCNN

IN = "data/frames"
OUT = "data/faces"
IMG_SIZE = (224, 224)

detector = MTCNN()

def is_already_done(dst_dir):
    if not os.path.isdir(dst_dir):
        return False
    files = [f for f in os.listdir(dst_dir) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
    return len(files) > 0

def crop_faces(label):
    src_label = os.path.join(IN, label)
    dst_label = os.path.join(OUT, label)
    os.makedirs(dst_label, exist_ok=True)

    videos = sorted(os.listdir(src_label))
    total = len(videos)
    print(f"\n=== {label}: {total} видео ===")

    processed, skipped = 0, 0
    for idx, video in enumerate(videos, 1):
        src_dir = os.path.join(src_label, video)
        dst_dir = os.path.join(dst_label, video)

        # Если папка с лицами уже есть и не пустая — пропускаем
        if is_already_done(dst_dir):
            skipped += 1
            if idx % 25 == 0 or idx == total:
                print(f"[{label}] {idx}/{total} видео | кадров с лицом: {processed}, пропущено (уже есть): {skipped}")
            continue

        os.makedirs(dst_dir, exist_ok=True)

        for frame in os.listdir(src_dir):
            img = cv2.imread(os.path.join(src_dir, frame))
            if img is None:
                continue
            results = detector.detect_faces(img)
            if not results:
                # Можно считать это «без лица», но не увеличивать счётчик processed
                continue
            for i, r in enumerate(results):
                x, y, w, h = r["box"]
                x, y = max(0, x), max(0, y)
                face = img[y:y+h, x:x+w]
                if face.size == 0:
                    continue
                face = cv2.resize(face, IMG_SIZE)
                cv2.imwrite(os.path.join(dst_dir, f"{i}_{frame}"), face)

            processed += 1

        if idx % 25 == 0 or idx == total:
            print(f"[{label}] {idx}/{total} видео | кадров с лицом: {processed}, пропущено: {skipped}")

if __name__ == "__main__":
    if not os.path.isdir(IN):
        print("Нет папки data/frames")
        sys.exit(1)
    for label in ["real", "fake"]:
        crop_faces(label)
    print("\nГотово! Лица в data/faces/")