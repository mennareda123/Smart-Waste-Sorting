# shahd - Custom CNN and report

You own the baseline the three transfer-learning models have to beat, the notebook all four of you train through, and the document that holds the result together.

## What you produce

| Output | Path | Notes |
|---|---|---|
| model and training code | `model.py`, `train.py` | the notebook's cells, cleaned up |
| the unified training notebook | `unified_training.ipynb` | the shared entry point for all four models |
| results file | `shared/models/custom_cnn/metrics.json` | contract 2 |
| test predictions | `shared/predictions/custom_cnn.csv` | contract 3 |
| weights | `shared/models/custom_cnn/best.pt` | gitignored |
| hyperparameter study | `results/hparams.csv` or a table in the notebook | what you tried |
| the report | `report/` | assembled from everyone's sections |

## The custom CNN

It already exists in the notebook and it moves across unchanged:

- `SEBlock`: squeeze-and-excitation, `reduction=16`, `AdaptiveAvgPool2d(1)` then two linear layers and a sigmoid.
- `ConvBlock`: two 3x3 convolutions with batch norm, optional SE, optional residual skip with a 1x1 projection when the channel count changes.
- `CustomCNN`: channels `(32, 64, 128, 256)`, max pool after each block, global average pool, then `make_head` with dropout and a dense layer.
- `HPARAMS`: `lr=3.57e-4`, `weight_decay=7.11e-4`, `dropout=0.493`, `dense_units=128`, `epochs=40`, `patience=6`, with AdamW, `ReduceLROnPlateau`, AMP and class-weighted cross entropy.

Tuning is yours: the values above are what the notebook already found. Show what you tried and what it did, in `results/`.

## The unified training notebook

This is the piece that makes the comparison real. One notebook, four models, one output shape.

It must:

1. Read `shared/data/splits/{train,val,test}.csv`. Not a folder listing, not `ImageFolder` on a directory: the manifests are the source of truth.
2. Take one switch at the top, `MODEL_NAME = "custom_cnn" | "vgg16" | "resnet50" | "densenet121"`, and build the right model for it.
3. Apply the fixed val/test transform (resize 224, tensor, ImageNet normalise) and the training augmentation that Manar chose.
4. Train, keep the best-val-macro-F1 weights, and save them to `shared/models/{MODEL_NAME}/best.pt`.
5. Evaluate once on the test split and write `shared/models/{MODEL_NAME}/metrics.json` and `shared/predictions/{MODEL_NAME}.csv` in the contract shapes.
6. Print the classification report and the confusion matrix.

Only you edit it. Salma, Manar and MennaTullah run it with their model name and report back what broke. Keep one `run_epoch` (the argument-taking version from the notebook's VGG section) and do not keep a second copy that closes over a global model.

## The contract you must follow

Contracts 2 and 3 in `TEAM_HANDOFF.md`: fill every key in `shared/models/custom_cnn/metrics.json`, write one prediction row per test image, class names not indices, confidence in 0-1.

`test_accuracy` and `test_macro_f1` come from `test.csv`, measured once. `best_val_macro_f1` comes from the val split.

## The report

Sections, in order:

1. Introduction and problem statement
2. Datasets and the frozen split (Hafsa's table)
3. The four architectures, one subsection each (each person writes their own)
4. Training setup shared by all four (your unified notebook)
5. Augmentation study (Manar)
6. Grad-CAM (Salma)
7. Comparison and the best model (MennaTullah's table, pasted from the script's output)
8. YOLOv8 detection and the dashboard (Mai)
9. Application and demo (Hafsa)
10. Conclusion and limitations

No number in it that is not in a `metrics.json`.

## Definition of done

- `shared/models/custom_cnn/metrics.json` has no `null` in a metric field.
- `shared/predictions/custom_cnn.csv` covers `test.csv` exactly.
- The unified notebook runs end to end for a model name you did not write.
- The report is complete and every table is generated, not typed.
