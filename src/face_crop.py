import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
import cv2
from mtcnn import MTCNN

IN = "data/frames"
OUT = "data/faces"
IMG_SIZE = (224, 224)
CONF_THRESHOLD = 0.9   # минимальная уверенность детектора
MAX_FACES = 2          # максимум лиц с одного кадра
JPEG_QUALITY = 95
MARKER = ".done"       # маркер "видео просмотрено целиком"

detector = MTCNN()


def is_video_done(dst_dir, src_frames):
    """
    Видео считается обработанным, если есть маркер .done (просмотрено
    целиком при прошлом запуске) либо если в dst_dir уже лежат файлы
    для ВСЕХ кадров исходной папки (fallback для папок без маркера).
    """
    if not os.path.isdir(dst_dir):
        return False
    if os.path.exists(os.path.join(dst_dir, MARKER)):
        return True
    existing = {
        f for f in os.listdir(dst_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    }
    for frame in src_frames:
        # для каждого кадра должен быть хотя бы один файл вида "<i>_<frame>"
        if not any(name.endswith(f"_{frame}") for name in existing):
            return False
    return True


def mark_done(dst_dir):
    """Ставит маркер 'видео просмотрено целиком'."""
    path = os.path.join(dst_dir, MARKER)
    if not os.path.exists(path):
        with open(path, "w"):
            pass


def safe_crop(rgb, box, img_w, img_h):
    x, y, w, h = box
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(img_w, x + w), min(img_h, y + h)
    if x1 <= x0 or y1 <= y0:          # <- исправлено: было y1 <= x0
        return None
    face = rgb[y0:y1, x0:x1]
    if face.size == 0:
        return None
    return face


def crop_faces(label):
    src_label = os.path.join(IN, label)
    dst_label = os.path.join(OUT, label)

    if not os.path.isdir(src_label):
        print(f"[{label}] нет папки {src_label}, пропускаю", flush=True)
        return

    os.makedirs(dst_label, exist_ok=True)

    videos = sorted(os.listdir(src_label))
    total = len(videos)
    print(f"\n=== {label}: {total} видео ===", flush=True)

    done_videos = 0
    skipped_videos = 0
    empty_videos = 0

    frames_total = 0
    frames_no_face = 0
    frames_low_conf = 0
    frames_saved = 0
    faces_saved = 0

    for idx, video in enumerate(videos, 1):
        src_dir = os.path.join(src_label, video)
        dst_dir = os.path.join(dst_label, video)

        if not os.path.isdir(src_dir):
            continue

        src_frames = sorted(
            f for f in os.listdir(src_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        if not src_frames:
            continue

        frames_total += len(src_frames)

        if is_video_done(dst_dir, src_frames):
            skipped_videos += 1
            mark_done(dst_dir)
            if idx % 25 == 0 or idx == total:
                print(
                    f"[{label}] {idx}/{total} | "
                    f"видео: ok={done_videos}, skip={skipped_videos}, empty={empty_videos} | "
                    f"кадры: нет лица={frames_no_face}, низкий conf={frames_low_conf}, "
                    f"сохранено лиц={faces_saved}",
                    flush=True,
                )
            continue

        os.makedirs(dst_dir, exist_ok=True)
        saved_in_video = 0
        error_frames = 0

        for frame in src_frames:
            img = cv2.imread(os.path.join(src_dir, frame))
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_h, img_w = rgb.shape[:2]

            try:
                results = detector.detect_faces(rgb)
            except Exception as e:
                print(f"[{label}] MTCNN ошибка на {video}/{frame}: {e}", flush=True)
                error_frames += 1
                continue

            if not results:
                frames_no_face += 1
                continue

            good = [r for r in results if r["confidence"] >= CONF_THRESHOLD]
            if not good:
                frames_low_conf += 1
                continue

            good.sort(key=lambda r: r["confidence"], reverse=True)

            frame_saved = False
            for i, r in enumerate(good[:MAX_FACES]):
                face = safe_crop(rgb, r["box"], img_w, img_h)
                if face is None:
                    continue
                face = cv2.resize(face, IMG_SIZE)
                face = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)  # imwrite ждёт BGR
                out_name = f"{i}_{frame}"
                out_path = os.path.join(dst_dir, out_name)
                if os.path.exists(out_path):
                    frame_saved = True
                    continue
                ok = cv2.imwrite(
                    out_path, face,
                    [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
                )
                if ok:
                    faces_saved += 1
                    frame_saved = True

            if frame_saved:
                frames_saved += 1
                saved_in_video += 1

        if error_frames == 0:
            mark_done(dst_dir)
        else:
            print(
                f"[{label}] {video}: {error_frames} ошибок MTCNN, "
                f"маркер не ставим",
                flush=True,
            )

        if saved_in_video > 0:
            done_videos += 1
        else:
            empty_videos += 1

        if idx % 25 == 0 or idx == total:
            print(
                f"[{label}] {idx}/{total} | "
                f"видео: ok={done_videos}, skip={skipped_videos}, empty={empty_videos} | "
                f"кадры: нет лица={frames_no_face}, низкий conf={frames_low_conf}, "
                f"сохранено лиц={faces_saved}",
                flush=True,
            )

    print(
        f"[{label}] ИТОГО (за этот запуск): видео {total} "
        f"(ok={done_videos}, skip={skipped_videos}, empty={empty_videos}); "
        f"кадров {frames_total}, без лица {frames_no_face}, "
        f"низкий conf {frames_low_conf}, кадров с лицом {frames_saved}, "
        f"сохранено лиц {faces_saved}",
        flush=True,
    )


if __name__ == "__main__":
    if not os.path.isdir(IN):
        print(f"Нет папки {IN}")
        sys.exit(1)
    for label in ["real", "fake"]:
        crop_faces(label)
    print(f"\nГотово! Лица в {OUT}/", flush=True)