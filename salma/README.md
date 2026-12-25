# salma - VGG16 and Grad-CAM

You own one of the three transfer-learning models, and the answer to "what did the model actually look at".

## What you produce

| Output | Path | Notes |
|---|---|---|
| VGG16 training code | `vgg16.py` or a notebook | the notebook's cells, unchanged |
| Grad-CAM module | `gradcam.py` | reusable on any model |
| results file | `shared/models/vgg16/metrics.json` | contract 2 |
| test predictions | `shared/predictions/vgg16.csv` | contract 3 |
| weights | `shared/models/vgg16/best.pt` | gitignored |
| figures | `figures/` | Grad-CAM grids, confusion matrix |

## The model

Already written, in the notebook's `## vgg16` section, and it moves across unchanged:

- `models.vgg16(weights=VGG16_Weights.DEFAULT)`, features frozen, `classifier[6]` replaced with a 7-class linear layer.
- Stage 1: classifier only, AdamW `lr=1e-3`, `weight_decay=1e-4`, 5 epochs.
- Stage 2: unfreeze feature layers from index 24, discriminative rates (`1e-5` features, `1e-4` classifier), `ReduceLROnPlateau`, 5 epochs.
- Keep the best-val-macro-F1 weights.

Tuning is yours: the stage boundaries, the rates, the epoch counts. Record what you changed in `notes`.

## Grad-CAM

The `GradCAM` class in the notebook works on any layer you hand it. For VGG16 the call site is `model.features[26]`, the last convolutional block before the classifier.

- Keep the class generic: `GradCAM(model, target_layer)`, `generate(input_tensor, class_idx=None)` returning the normalised map, the predicted index and the confidence.
- Fix the inplace-ReLU problem the notebook already handles (`register_full_backward_hook` fails on inplace ReLU), and restore the original `inplace` flags in a `finally` block.
- Hafsa may show your overlay in the app. Keep `gradcam.py` importable, with no notebook-only state and no plotting inside the function that produces the map.

## The contract you must follow

Contracts 2 and 3 in `TEAM_HANDOFF.md`: complete `metrics.json`, one prediction row per test image, class names not indices.

Also: your val/test transform must be the shared one (resize 224, tensor, normalise). Your training augmentation is whatever Manar chose; if you trained before that was decided, say so in `notes`.

## Definition of done

- `shared/models/vgg16/metrics.json` has no `null` in a metric field.
- `shared/predictions/vgg16.csv` covers `test.csv` exactly.
- `gradcam.py` produces an overlay for any image path and the loaded VGG16, and the figure in `figures/` shows at least one correct and one incorrect prediction so the report can discuss both.
