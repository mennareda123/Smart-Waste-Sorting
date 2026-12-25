# Team Handoff

Six people, one comparison. This file holds the interfaces between us. Each one is backed by a file that already exists in the repo, so a shape is never a guess.

If a contract does not fit your part, say so before you work around it. A private workaround is how the comparison stops being a comparison.

```text
Hafsa  ->  shared/data/splits/*.csv  ->  Shahd, Salma, Manar and MennaTullah
Hafsa  ->  data/yolo/                ->  Mai
Shahd, Salma, Manar and MennaTullah  ->  shared/models/*/metrics.json + shared/predictions/*.csv  ->  MennaTullah
Mai  ->  shared/detections/*.json  ->  MennaTullah (classify) -> Hafsa app / Mai dashboard
MennaTullah  ->  shared/config.yaml  ->  Hafsa app
```

---

## 1. One frozen split (Hafsa writes, everyone reads)

**Files:** `shared/data/splits/train.csv`, `shared/data/splits/val.csv`, `shared/data/splits/test.csv`

**Columns, exactly two:**

| column | meaning |
|---|---|
| `filepath` | path relative to the dataset root, forward slashes, for example `train/cardboard/kaggle_00001.jpg` |
| `label` | one of the seven class names, spelled as in `shared/data/classes.json` |

No index column, no confidence, no extra columns. A header line is present even when the file has no rows yet.

**The rule, fixed once:**

- Source: the cleaned Garbage Classification images plus the TACO crops (Hafsa's decision, recorded in the preparation script).
- Split: 70% train, 15% val, 15% test, stratified by `label`, `random_state=42`. This is the current notebook's rule: `train_test_split(test_size=0.30, stratify=labels, random_state=SEED)` then `train_test_split(test_size=0.50, stratify=labels, random_state=SEED)`, with `SEED = 42`.
- Duplicates removed before splitting, by MD5 of the file bytes, as the notebook does.

**The seed and the stratification rule are frozen.** Changing either one, re-shuffling, or "fixing a class by hand" means every `metrics.json` and every `predictions` CSV already in the repo was measured on different data. They would all have to be thrown away and re-run. If a split looks wrong, open an issue: Hafsa changes the script, regenerates all three files, and everyone re-pulls and re-trains.

**Nobody else writes these files. Nobody re-splits locally, not even to check something.** A local re-split with a different seed produces numbers that look fine and cannot be compared to anyone else's.

**The test set is touched once, at the end, for your own model.** No tuning on test, no peeking to choose an epoch.

**Class order is also frozen.** `shared/data/classes.json`:

```json
["cardboard", "glass", "metal", "organic", "paper", "plastic", "trash"]
```

Index `i` in every model's output is `classes[i]`. Reordering it silently relabels every saved model.

---

## 2. One results file per model (Shahd, Salma, Manar and MennaTullah write)

**Path:** `shared/models/{model_name}/metrics.json`, where `model_name` is one of `custom_cnn`, `vgg16`, `resnet50`, `densenet121`.

A template with every key already in it sits in each of those four folders. Fill it, do not redesign it. `pytest` fails if the key set or the `per_class_f1` keys change.

| key | type | meaning |
|---|---|---|
| `model` | string | `custom_cnn`, `vgg16`, `resnet50` or `densenet121` |
| `params` | int | trainable parameters at the start of training, counted with `sum(p.numel() for p in model.parameters() if p.requires_grad)` |
| `epochs` | int | epochs actually run, after early stopping |
| `batch_size` | int | 32 unless you have a documented reason |
| `learning_rate` | number | the rate that produced the reported weights (for two-stage training, the rate of the stage that produced them) |
| `optimizer` | string | for example `AdamW(weight_decay=1e-4)` |
| `augmentation` | string | the training transforms, short, for example `flip + rotation15 + jitter(0.2,0.2)`. Write `none` if none. |
| `best_val_macro_f1` | number 0-1 | best macro F1 on the val split, the number used to pick the saved weights |
| `test_accuracy` | number 0-1 | accuracy on the test split, once |
| `test_macro_f1` | number 0-1 | macro F1 on the test split, once |
| `per_class_f1` | object | one key per class, all seven, values 0-1 |
| `training_minutes` | number | wall clock for the run that produced the saved weights, in minutes |
| `notes` | string | anything that makes the run different: frozen layers, mixed precision, early stopping, what you tried and dropped |

**Rules:**

- A `null` is allowed while you are still working. A file with any `null` in a metric field is not counted in the comparison.
- `test_*` numbers come from `test.csv` and nowhere else. If you report a test number measured on val, the comparison is a lie.
- `per_class_f1` needs all seven keys, even the classes that score badly. The bad ones are the interesting part of the report.
- Weights go next to it: `shared/models/{model_name}/best.pt`. Weights are gitignored; the metrics file is committed.

---

## 3. One predictions file per model on the same test split (Shahd, Salma, Manar and MennaTullah write)

**Path:** `shared/predictions/{model_name}.csv`

**Columns, exactly four, in this order:**

| column | meaning |
|---|---|
| `filepath` | identical string to the one in `test.csv` |
| `predicted` | predicted class name, not an index |
| `true` | the label from `test.csv` |
| `confidence` | softmax probability of the predicted class, 0-1 |

One row per image in `test.csv`, no more and no fewer. Order does not matter; the row set does. `pytest` checks the header, and checks the row count against `test.csv` once both files are filled.

**MennaTullah's comparison reads these two artefacts and nothing else:** `shared/models/*/metrics.json` and `shared/predictions/*.csv`. Not a notebook, not a screenshot of a training log, not a number someone remembers. If your numbers are only in your notebook, they do not exist.

---

## 4. Detections (Mai writes, MennaTullah classifies)

**Mai writes:** `shared/detections/{image_id}.json`

```json
{
  "image_id": "taco_00042",
  "image_path": "test/images/taco_00042.jpg",
  "width": 1280,
  "height": 960,
  "model": "yolov8n",
  "conf_threshold": 0.25,
  "detections": [
    {"class_id": 0, "class_name": "waste", "score": 0.91, "box": [120.5, 88.0, 402.0, 355.5]}
  ]
}
```

- `box` is `[x1, y1, x2, y2]` in pixels, origin top-left, on the image at its stored size.
- One entry per detected object, so a photo with three bottles has three entries. That is the "more than one item in the same image" part.
- YOLO is trained on one class, `waste`, as the current notebook's `data.yaml` does (`nc: 1`, `names: [waste]`). What kind of waste each box is comes from the classifier, not from YOLO.
- `conf_threshold` records the cutoff used, so a reader knows why a faint box is missing.

**MennaTullah writes:** `shared/detections/{image_id}.classified.json`, the same object plus a `classifier` block on each detection and a `classifier_model` at the top:

```json
{"classifier_model": "resnet50",
 "detections": [{"box": [120.5, 88.0, 402.0, 355.5], "score": 0.91,
                 "classifier": {"model": "resnet50", "predicted": "plastic", "confidence": 0.88}}]}
```

Two files, two writers. Nobody edits a file another person owns.

---

## 5. The app reads one model path (MennaTullah sets, Hafsa reads)

`shared/config.yaml` holds `active_model`. The app resolves weights as `shared/models/{active_model}/best.pt` and classes from `shared/data/classes.json`. Switching the app to another model is a one-line edit in that file, by MennaTullah, after the comparison. No model path is hard-coded in app code.

```yaml
active_model: resnet50
```

---

## 6. Shared settings (all four classifiers)

Same input size, same normalisation, same batch size for everyone, so the comparison is about the architecture and the training recipe, not about who fed the model bigger pictures:

| setting | value | where |
|---|---|---|
| image size | 224 | `shared/config.yaml`, `IMG_SIZE` in the notebook |
| normalisation | ImageNet mean/std `(0.485,0.456,0.406)` / `(0.229,0.224,0.225)` | notebook |
| batch size | 32 | `shared/config.yaml` |
| seed | 42 | `shared/config.yaml` |
| classes | the seven above | `shared/data/classes.json` |
| val/test transforms | resize to 224, tensor, normalise | nobody changes these |

Augmentation is a training-only difference and is declared per model in `metrics.json`. Manar picks the augmentation the team uses; each person writes down what they actually used, even if it differs from the team choice.

---

## 7. Folder ownership

| Folder | Owner | Others |
|---|---|---|
| `hafsa/` | Hafsa | read |
| `shahd/` | Shahd | read, run the notebook, do not edit it |
| `salma/` | Salma | read |
| `manar/` | Manar | read |
| `mennatullah/` | MennaTullah | read |
| `mai/` | Mai | read |
| `shared/data/splits/` | Hafsa | read |
| `shared/models/{model}/` | the model's person | read |
| `shared/predictions/{model}.csv` | the model's person | read |
| `shared/detections/*.json` | Mai | read |
| `shared/detections/*.classified.json` | MennaTullah | read |
| `shared/config.yaml` | MennaTullah | read |
| `docs/` | whoever writes the doc | read |

---

## 8. Rules

1. One folder per person. Your code, your notes and your figures live in it.
2. Branch per task, named `<name>-short-topic`: `hafsa-splits`, `shahd-custom-cnn`, `salma-gradcam`, `manar-augmentation`, `mennatullah-comparison`, `mai-yolov8`.
3. `main` is protected: no direct pushes, one approval on every Pull Request.
4. Datasets, weights, `runs/` and checkpoints stay out of git.
5. You do not edit another person's folder. Open an issue or ask them.
6. A change to anything in `shared/` needs the owner's agreement in the PR, because it invalidates work that is already done.
7. Every number in the report comes from a `metrics.json`. Hand-typed tables get caught in review.
8. If something in this file does not work for your part, raise it in the group before you deviate.

---

## 9. Folder map

```text
hafsa/          prepare_data.py, split manifests, YOLO export, app/
shahd/          model.py, train.py, unified_training.ipynb, report/
salma/          vgg16.py, gradcam.py, figures/
manar/          resnet50.py, augmentation_study.py, results/
mennatullah/    densenet121.py, compare.py, classify_detections.py
mai/            train_yolo.py, export_detections.py, dashboard/
shared/
  config.yaml
  data/classes.json
  data/splits/{train,val,test}.csv
  models/{custom_cnn,vgg16,resnet50,densenet121}/metrics.json
  predictions/{custom_cnn,vgg16,resnet50,densenet121}.csv
  detections/
  tests/
docs/WHO_DOWNLOADS_WHAT.md
docs/MIGRATION.md
```

The file names inside a person's folder are that person's choice. The paths in `shared/` are not.
