"""Разбиение кропов на train/val/test без утечки между наборами."""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

FACES_DIR = Path("data/faces")
OUT_FILE = Path("data/splits.json")
DEFAULT_SEED = 42
DEFAULT_RATIOS = "0.7,0.15,0.15"
LABELS = ("real", "fake")
EXTS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")


def collect_videos(faces_dir: Path, label: str) -> list[dict]:
    """Все папки-видео класса label, где есть >= 1 изображение."""
    label_dir = faces_dir / label
    if not label_dir.is_dir():
        return []
    videos = []
    for video_dir in sorted(label_dir.iterdir()):
        if not video_dir.is_dir():
            continue
        n_frames = sum(
            1 for f in video_dir.iterdir()
            if f.is_file() and f.suffix.lower() in EXTS
        )
        if n_frames > 0:
            videos.append({
                "path": str(video_dir),
                "label": label,
                "name": video_dir.name,
                "n_frames": n_frames,
            })
    return videos


def group_key(v: dict) -> str:
    """Ключ группировки: id цели до подчёркивания. Связывает fake-версию
    с real-видео того же человека, чтобы identity не текла между сплитами."""
    return v["name"].split("_")[0]


def split_proportional(items: list, ratios: tuple) -> tuple[list, list, list]:
    """Делит список на три части по ratios. Если len >= 3, все три
    непустые. При len < 3 возвращает как есть (валидация ниже упадёт)."""
    n = len(items)
    if n == 0:
        return [], [], []
    if n == 1:
        return items, [], []
    if n == 2:
        return items[:1], items[1:], []
    n_val = max(1, round(n * ratios[1]))
    n_test = max(1, round(n * ratios[2]))
    n_train = n - n_val - n_test
    if n_train < 1:
        n_train = 1
        n_val = (n - 1) // 2
        n_test = n - 1 - n_val
    return items[:n_train], items[n_train:n_train + n_val], items[n_train + n_val:]


def assign_groups(groups: dict, ratios: tuple, seed: int) -> dict:
    """Распределяет имена групп по сплитам.

    mixed -> пропорционально; real-pure и fake-pure -> каждый отдельно
    пропорционально. Это гарантирует, что в каждом сплите есть оба
    класса, даже если mixed групп нет.
    """
    rng = random.Random(seed)

    mixed = []
    pure = {"real": [], "fake": []}
    for name, vs in groups.items():
        labels = {v["label"] for v in vs}
        if labels == {"real", "fake"}:
            mixed.append(name)
        elif labels == {"real"}:
            pure["real"].append(name)
        elif labels == {"fake"}:
            pure["fake"].append(name)

    rng.shuffle(mixed)
    for cls in pure:
        rng.shuffle(pure[cls])

    result = {s: [] for s in SPLITS}

    tr, va, te = split_proportional(mixed, ratios)
    result["train"].extend(tr)
    result["val"].extend(va)
    result["test"].extend(te)

    for cls in ("real", "fake"):
        tr, va, te = split_proportional(pure[cls], ratios)
        result["train"].extend(tr)
        result["val"].extend(va)
        result["test"].extend(te)

    return result


def build_splits(groups: dict, group_assignment: dict) -> dict:
    """{split: [group_names]} -> {split: [{path, label}]}.
    Сортировка для детерминизма."""
    splits = {s: [] for s in SPLITS}
    for split in SPLITS:
        for name in group_assignment[split]:
            for v in groups[name]:
                splits[split].append({"path": v["path"], "label": v["label"]})
    for split in SPLITS:
        splits[split].sort(key=lambda e: (e["label"], e["path"]))
    return splits


def validate(splits: dict) -> None:
    errors = []
    all_paths = []
    for split in SPLITS:
        items = splits[split]
        if not items:
            errors.append(f"{split}: пустой сплит")
            continue
        by_label = Counter(e["label"] for e in items)
        if set(by_label) != set(LABELS):
            errors.append(f"{split}: нет одного из классов {dict(by_label)}")
        for e in items:
            if not Path(e["path"]).is_dir():
                errors.append(f"{split}: нет папки {e['path']}")
        all_paths.extend(e["path"] for e in items)
    if len(all_paths) != len(set(all_paths)):
        errors.append("Пути повторяются между сплитами")
    if errors:
        print("[ERROR]")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)


def print_stats(splits: dict, n_frames_by_path: dict) -> None:
    header = (f"{'split':<7} {'видео':>6} {'real':>5} {'fake':>5} "
              f"{'кадров':>8} {'real':>7} {'fake':>7} {'real%':>7}")
    print("\n" + header)
    print("-" * len(header))
    for split in SPLITS:
        items = splits[split]
        v_by = Counter(e["label"] for e in items)
        f_by = Counter()
        for e in items:
            f_by[e["label"]] += n_frames_by_path[e["path"]]
        total_f = sum(f_by.values())
        real_pct = (f_by["real"] / total_f * 100) if total_f else 0.0
        print(
            f"{split:<7} {len(items):>6} "
            f"{v_by['real']:>5} {v_by['fake']:>5} "
            f"{total_f:>8} "
            f"{f_by['real']:>7} {f_by['fake']:>7} "
            f"{real_pct:>6.1f}%"
        )


def parse_ratios(s: str) -> tuple:
    try:
        r = tuple(float(x) for x in s.split(","))
        if len(r) != 3 or any(x <= 0 for x in r):
            raise ValueError
        if abs(sum(r) - 1.0) > 1e-6:
            raise ValueError
        return r
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"нужно три положительных числа с суммой 1, получено '{s}'"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--faces-dir", type=Path, default=FACES_DIR)
    ap.add_argument("--out", type=Path, default=OUT_FILE)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--ratios", type=parse_ratios, default=DEFAULT_RATIOS)
    ap.add_argument("--no-group", action="store_true",
                    help="не группировать по identity; утечка identity "
                         "не проверяется")
    ap.add_argument("--dry-run", action="store_true",
                    help="напечатать результат, но не писать splits.json")
    args = ap.parse_args()

    all_videos = []
    for label in LABELS:
        videos = collect_videos(args.faces_dir, label)
        if not videos:
            print(f"[ERROR] {args.faces_dir / label}: нет изображений")
            sys.exit(1)
        n_frames = sum(v["n_frames"] for v in videos)
        print(f"{label}: {len(videos)} видео, {n_frames} кадров")
        all_videos.extend(videos)

    if args.no_group:
        groups = {v["path"]: [v] for v in all_videos}
        print("[WARN] --no-group: утечка identity не проверяется")
    else:
        groups = {}
        for v in all_videos:
            groups.setdefault(group_key(v), []).append(v)
        n_mixed = sum(1 for vs in groups.values()
                      if len({v["label"] for v in vs}) == 2)
        print(f"[INFO] групп: {len(groups)}, смешанных (real+fake): {n_mixed}")

    group_assignment = assign_groups(groups, args.ratios, args.seed)

    # Sanity: ни одна группа не потерялась
    assigned = {n for names in group_assignment.values() for n in names}
    if assigned != set(groups):
        print(f"[BUG] потеряны группы: {set(groups) - assigned}")
        sys.exit(1)

    splits = build_splits(groups, group_assignment)
    n_frames_by_path = {v["path"]: v["n_frames"] for v in all_videos}

    validate(splits)
    print_stats(splits, n_frames_by_path)

    if args.dry_run:
        print("\n[dry-run] splits.json не записан")
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(splits, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nЗаписан: {args.out}")


if __name__ == "__main__":
    main()
