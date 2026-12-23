"""Проверка утечки identity между сплитами (source = номер до '_')."""
import json
from pathlib import Path

splits = json.loads(Path("data/splits.json").read_text(encoding="utf-8"))


def source_ids(section):
    ids = {}
    for e in splits[section]:
        name = Path(e["path"]).name
        source = name.split("_")[0]
        ids.setdefault(source, []).append((name, e["label"]))
    return ids


tr, va, te = source_ids("train"), source_ids("val"), source_ids("test")

print(f"Источников: train={len(tr)}, val={len(va)}, test={len(te)}")

leak_va = set(tr) & set(va)
leak_te = (set(tr) | set(va)) & set(te)
print(f"Пересечение train∩val: {len(leak_va)}")
print(f"Пересечение (train|val)∩test: {len(leak_te)}")

if leak_va:
    print("\nПримеры утечек train∩val:")
    for s in list(leak_va)[:5]:
        print(f"  source={s}: train={tr[s]}  val={va[s]}")
if leak_te:
    print("\nПримеры утечек в test:")
    for s in list(leak_te)[:5]:
        print(f"  source={s}: train={tr[s]}  test={te[s]}")

all_names = {}
for section in ("train", "val", "test"):
    for e in splits[section]:
        all_names[(Path(e["path"]).name, e["label"])] = section

fakes = [n for (n, l) in all_names if l == "fake"]
paired = sum(1 for n in fakes if (n.split("_")[0], "real") in all_names)
print(f"\nfake-видео: {len(fakes)}, из них с парным real: {paired}")
