import os
import sys
import cv2

cv2.setNumThreads(2)

IN = "data/raw"
OUT = "data/frames"
MAX_FRAMES = 10
PAUSE_SEC = 0

def extract_video(video_path, out_dir):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return False
    step = max(1, total // MAX_FRAMES)

    saved = 0
    idx = 0
    while saved < MAX_FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imwrite(os.path.join(out_dir, f"frame_{saved:03d}.jpg"), frame)
        saved += 1
        idx += step
    cap.release()
    return True

def is_done(out_dir):
    return os.path.isdir(out_dir) and len([f for f in os.listdir(out_dir) if f.endswith(".jpg")]) > 0

def process_label(label):
    src = os.path.join(IN, label)
    dst = os.path.join(OUT, label)
    os.makedirs(dst, exist_ok=True)
    videos = sorted(os.listdir(src))
    print(f"\n=== {label}: {len(videos)} видео ===")

    done, skipped = 0, 0
    for i, video in enumerate(videos, 1):
        video_path = os.path.join(src, video)
        out_dir = os.path.join(dst, os.path.splitext(video)[0])
        if is_done(out_dir):
            skipped += 1
            continue
        os.makedirs(out_dir, exist_ok=True)
        if extract_video(video_path, out_dir):
            done += 1
        if i % 20 == 0 or i == len(videos):
            print(f"[{label}] {i}/{len(videos)} | обработано: {done}, пропущено: {skipped}")
        if PAUSE_SEC:
            time.sleep(PAUSE_SEC)

if __name__ == "__main__":
    if not os.path.isdir(IN):
        print("Нет папки data/raw")
        sys.exit(1)
    for label in ["real", "fake"]:
        process_label(label)
    print("\nГотово! Кадры в data/frames/")