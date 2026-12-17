"""Builds the defense photo set from the test set: every crop and class, plus known mistakes.

Picks only test-set photos (never seen in training or validation), using the saved holdout predictions:
  - per crop and class, PER_GROUP photos that all three models classify correctly (diseased photos are
    spread over different disease folders);
  - N_MISTAKES photos that MobileNetV2 gets wrong, from different crops, preferring ones another model
    gets right (useful in the Compare tab). If MobileNetV2 makes no test errors (corn), the mistakes of
    the next model that has any (VGG16) are used instead.
Photos are renamed <crop>_<true class>_<nn>.<ext> so the true answer is visible next to the prediction.

    python -m src.demo.make_defense_batch

Writes datasets/defense_batch/: photos/, defense_batch.zip and key.csv (source file, true label and
each model's holdout prediction). The selection is fixed by the seed, so every copy is identical.
"""

import csv
import os
import random
import shutil
import sys
import zipfile

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from src.module1_preprocessing.preprocessing import full_dataset, test_indices  # noqa: E402
from src.module2_training.models import CLASS_NAMES  # noqa: E402
from src.module2_training.run_utils import read_json  # noqa: E402

MODELS = ("mobilenetv2", "resnet18", "vgg16")
CROPS = ("corn",)
PER_GROUP = 3
N_MISTAKES = 3
SEED = 42


def main(holdout_tag="corn-final"):
    datasets = os.path.join(REPO_ROOT, "datasets")
    out_dir = os.path.join(datasets, "defense_batch")
    with open(os.path.join(datasets, "manifest.csv"), encoding="utf-8") as f:
        folder_of = {os.path.normcase(os.path.normpath(r["file_path"])): r["disease_status"] for r in csv.DictReader(f)}
    y_true = [full_dataset.samples[i][1] for i in test_indices]
    preds = {}
    for m in MODELS:
        saved = read_json(os.path.join(REPO_ROOT, "outputs", "runs", holdout_tag, "holdout", f"{m}.json"))
        # Predictions are matched to photos by position, so the saved labels must be in test-set order.
        if saved["predictions"]["y_true"] != y_true:
            raise SystemExit(f"{holdout_tag}/{m}: saved labels are not in test-set order; wrong holdout tag?")
        preds[m] = saved["predictions"]["y_pred"]

    items = []
    for pos, idx in enumerate(test_indices):
        path, label = full_dataset.samples[idx]
        rel = os.path.normcase(os.path.normpath(os.path.relpath(path, datasets)))
        items.append({"path": path, "crop": rel.split(os.sep)[0], "folder": folder_of[rel], "y_true": label,
                      **{m: preds[m][pos] for m in MODELS}})

    rng = random.Random(SEED)
    chosen = []
    for crop in CROPS:
        for label in (0, 1):
            pool = [it for it in items if it["crop"] == crop and it["y_true"] == label
                    and all(it[m] == label for m in MODELS)]
            rng.shuffle(pool)
            picked, folders = [], set()
            for it in pool:  # one per disease folder first, then fill up
                if it["folder"] not in folders:
                    picked.append(it)
                    folders.add(it["folder"])
                if len(picked) == PER_GROUP:
                    break
            picked += [it for it in pool if it not in picked][:PER_GROUP - len(picked)]
            chosen += [{**it, "kind": "correct"} for it in picked]

    mistake_model = "mobilenetv2"
    wrong = [it for it in items if it["mobilenetv2"] != it["y_true"]]
    if not wrong:  # corn: MobileNetV2 (and ResNet18) make no test errors, so show VGG16's instead
        mistake_model = next((m for m in MODELS[1:] if any(it[m] != it["y_true"] for it in items)), None)
        wrong = [it for it in items if mistake_model and it[mistake_model] != it["y_true"]]
    rng.shuffle(wrong)
    wrong.sort(key=lambda it: not any(it[m] == it["y_true"] for m in MODELS if m != mistake_model))
    mistakes = []
    for it in wrong:  # one per crop first
        if len(mistakes) < N_MISTAKES and it["crop"] not in {m["crop"] for m in mistakes}:
            mistakes.append(it)
    mistakes += [it for it in wrong if it not in mistakes][:N_MISTAKES - len(mistakes)]
    chosen += [{**it, "kind": f"{mistake_model} mistake"} for it in mistakes]

    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    photos = os.path.join(out_dir, "photos")
    os.makedirs(photos)
    counters, rows = {}, []
    for it in sorted(chosen, key=lambda it: (CROPS.index(it["crop"]), it["y_true"])):
        key = (it["crop"], it["y_true"])
        counters[key] = counters.get(key, 0) + 1
        name = f"{it['crop']}_{CLASS_NAMES[it['y_true']]}_{counters[key]:02d}{os.path.splitext(it['path'])[1].lower()}"
        shutil.copy2(it["path"], os.path.join(photos, name))
        rows.append({"file": name, "crop": it["crop"], "true_label": CLASS_NAMES[it["y_true"]],
                     "disease_folder": it["folder"], "kind": it["kind"],
                     **{f"{m}_holdout": CLASS_NAMES[it[m]] for m in MODELS},
                     "source": os.path.relpath(it["path"], REPO_ROOT)})

    with zipfile.ZipFile(os.path.join(out_dir, "defense_batch.zip"), "w", zipfile.ZIP_STORED) as z:
        for r in rows:
            z.write(os.path.join(photos, r["file"]), r["file"])
    with open(os.path.join(out_dir, "key.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['file']:<24} {r['kind']:<20} " + " ".join(f"{m}={r[m + '_holdout']}" for m in MODELS))
    print(f"{len(rows)} photos -> {os.path.relpath(out_dir, REPO_ROOT)}")


if __name__ == "__main__":
    main()
