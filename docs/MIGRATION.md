# Migration: from the one combined notebook to six folders

The current file is `Person1_Person2_Person3_Person4.ipynb`, 44 cells. It holds the data preparation, the split, the custom CNN, VGG16 with Grad-CAM and ResNet50 with augmentation. It works, and it hides a fairness problem: two different splits are created inside it, and only one of them is used.

This page says which cells go where. It does not ask anyone to rewrite a model. The model code moves across unchanged; only the paths, the split and the output files change.

Cell numbers are 0-based, in the order the cells appear in the notebook.

## Where each cell goes

| Cells | Section heading | Goes to | What changes |
|---|---|---|---|
| 0-1 | `# Data Preparation and Custom CNN`, `## Setup` | Hafsa | title only |
| 2 | `## Setup` (constants, `seed_everything`, `device`) | Hafsa + `shared/config.yaml` | `CLASSES`, `SEED`, `IMG_SIZE`, `BATCH_SIZE` become the shared settings in `shared/config.yaml` and `shared/data/classes.json` |
| 3-4 | `## Download data` (two Kaggle slugs) | Hafsa | becomes `prepare_data.py`; only Hafsa ever runs it |
| 5-6 | `## Garbage Classification` (`FOLDER_TO_CLASS`, `items`) | Hafsa | unchanged. Nine of the twelve folders are used; `clothes`, `shoes` and `batteries` are dropped, and that decision belongs in the report |
| 7 | class sample grid | Hafsa | optional sanity figure |
| 8-9 | `## Cleaning` (`is_valid`, MD5 dedupe) | Hafsa | unchanged; runs before the split |
| 10-11 | `## Train / Val / Test split` | Hafsa | the copies stay, and the same rows are written to `shared/data/splits/{train,val,test}.csv` |
| 12-14 | `## TACO to YOLO` (`TACO_TO_CLASS`, `annotations.json`, 70/15/15 shuffle) | Hafsa | unchanged; this is Mai's input |
| 15 | YOLO export + TACO crops into the class folders | Hafsa | unchanged, plus the crops are added to the manifests |
| 16 | label overlay figure | Hafsa | sanity check that the export is right |
| 17-18 | `## Dataset summary` | Hafsa | the table goes into the report's dataset section |
| 19-21 | `## Preprocessing` (transforms, `ImageFolder`, loaders, class weights) | Shahd | becomes the loader part of the unified notebook |
| 22-24 | `## CNN model (Residual + SE)` | Shahd | unchanged: `SEBlock`, `ConvBlock`, `make_head`, `CustomCNN`, `HPARAMS` |
| 25-28 | `## Training` (`run_epoch`, checkpointing, curves) | Shahd | merged with cell 34's version, see below |
| 29-30 | `## Test` (report, confusion matrix) | Shahd | unchanged, plus it writes the predictions CSV |
| 31-36 | `## vgg16` and `class GradCAM` | Salma | unchanged; two-stage training and the `GradCAM` class move as they are |
| 32 | the second split into `data/splits/{train,val}` | deleted | dead code, and a trap. See below. |
| 37-43 | `# ResNet50`, augmentation options, LR tuning, save | Manar | unchanged; add the metrics and predictions output |
| none | DenseNet121, comparison, YOLO hookup | MennaTullah | new work |
| none | YOLOv8 training, detections, dashboard | Mai | new work; consumes Hafsa's `data/yolo/` |

## The two split problems

**1. Cell 32 is a second split that nobody reads.**

Cell 32 walks `data/dataset`, shuffles each class, and copies 20% into `data/splits/val` and the rest into `data/splits/train`. It is not stratified, it uses `random.seed(42)` rather than the shared seed path, and it produces no test set. Then cell 33 and cell 38 both train from `CLS_DIR` (`data/dataset`), not from `data/splits`. So the folder it builds is never used.

It is not harmless, because it looks usable. If anyone points a model at `data/splits/` the comparison silently stops being fair. Delete the cell in the new repo, and let `shared/data/splits/*.csv` be the only description of the split.

**2. The TACO crops are added after the split, and after the dedupe.**

Cell 11 splits the Kaggle images and copies them into `data/dataset/{split}/{class}`. Cell 15 then writes TACO crops into those same folders, placing each crop in the split of its source TACO image. So the final training set is the Kaggle split plus the crops, and the crops were never seen by the MD5 dedupe in cell 9.

Consequences the manifests must record, not hide:

- The manifests are written at the end of the data script, after the crops land, not in cell 11.
- A crop's split follows its source TACO image, so one TACO photo cannot contribute crops to two splits. That part is already safe.
- Crops skip the duplicate check. If Hafsa adds a dedupe over the crops later, all three manifests are regenerated and everyone is told.

**File names repeat across splits.** Cell 11 names files `kaggle_{i:05d}` with `i` restarting in each split, so `kaggle_00001.jpg` exists in train and in val. Nothing breaks, because `filepath` is the full relative path. Never key anything on the file name alone.

## What must be extracted into `shared/data/splits`

Exactly one thing: the membership of every image in `data/dataset/{split}/{class}` at the end of cell 15, written as three files with `filepath,label`.

- `filepath` is relative to the dataset root: `train/cardboard/kaggle_00001.jpg`, `test/plastic/taco_00123_00.jpg`.
- `label` is the class name, not the folder index.
- The split rule stays in code: `train_test_split(test_size=0.30, stratify=labels, random_state=42)` then `train_test_split(test_size=0.50, stratify=labels, random_state=42)`, which is 70/15/15.

Three more things come out of the notebook into shared files:

- `CLASSES` from cell 2 becomes `shared/data/classes.json`. The order is alphabetical and must not change: it is the `ImageFolder` index order that every saved weight file was trained with.
- `SEED = 42`, `IMG_SIZE = 224`, `BATCH_SIZE = 32`, `MEAN`, `STD` from cell 2 become the shared settings in `shared/config.yaml`. `IMG_SIZE` and `BATCH_SIZE` are also set again in cell 38 with the same values; the new repo sets them once.
- The val/test transform from cell 20 (`Resize((224,224))`, `ToTensor`, `Normalize`) is fixed for everyone. Augmentation is training-only and is declared per model in `metrics.json`.

## What is new, because the notebook never did it

1. **A predictions file per model.** The notebook prints test results and draws a confusion matrix, then throws the predictions away. `shared/predictions/{model}.csv` keeps them, and it is the only thing MennaTullah's comparison is allowed to read.
2. **A metrics file per model.** `shared/models/{model}/metrics.json`, filled from the run that produced the saved weights.
3. **One checkpoint naming convention.** The notebook writes `models/custom_cnn.pt`, `models/vgg16_best.pt` and `models/resnet50_best.pth`, three different names and two different save formats. Everyone now writes `shared/models/{model}/best.pt`, gitignored, next to `metrics.json`.
4. **One training loop.** `run_epoch` exists twice: cell 26 closes over the global `model` and does AMP, cell 34 takes the model as an argument and does not. The unified notebook keeps the argument version, because it has to serve four different models, and adds the AMP scaler to it.
5. **One augmentation decision.** Three different training transform sets already exist: cell 20 (`RandomResizedCrop(scale=(1,1))` plus flip), cell 33 (resize, flip, rotation 15, jitter 0.2), and the three options in cell 38. Manar compares them and picks one for the team; until then each person records what they actually used in `metrics.json`.
6. **A Grad-CAM hook per architecture.** The `GradCAM` class in cell 36 works on any layer passed to it, but the call site is VGG16-specific (`model.features[26]`). For another model, pass that model's last convolutional block instead; the class itself does not change.

## The order of work

1. Hafsa produces the manifests and publishes the prepared bundle. Nothing else can start honestly before this.
2. Shahd writes the unified notebook against those manifests, with one switch for the model name.
3. Salma, Manar and MennaTullah train through that notebook and write their `metrics.json` and predictions.
4. Manar's augmentation choice is announced as early as possible, so the others can use it.
5. Mai exports detections; MennaTullah classifies them; Hafsa's app and Mai's dashboard read the results.
6. MennaTullah's comparison, then Shahd's report.
