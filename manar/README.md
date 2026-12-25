# manar - ResNet50 and augmentation

You own one of the three transfer-learning models, and the augmentation decision the whole team trains with.

The augmentation question is worth more than it looks: if everyone trains with different transforms, MennaTullah's comparison measures the transforms as much as the architectures. Your job is to remove that variable by picking one, with evidence.

## What you produce

| Output | Path | Notes |
|---|---|---|
| ResNet50 training code | `resnet50.py` or a notebook | the notebook's cells, unchanged |
| augmentation study | `augmentation_study.py`, `results/augmentation.csv` | three strategies, same val split |
| results file | `shared/models/resnet50/metrics.json` | contract 2 |
| test predictions | `shared/predictions/resnet50.csv` | contract 3 |
| weights | `shared/models/resnet50/best.pt` | gitignored |
| the team's augmentation choice | announced in the group, and in your `metrics.json` | early |

## The model

Already written in the notebook's `# ResNet50` section:

- `models.resnet50(weights="DEFAULT")`, everything frozen, `model.fc` replaced with a 7-class linear layer.
- AdamW on `fc` only, `lr` from a small grid, `weight_decay=1e-4`, best-val-F1 checkpoint kept.
- The notebook tunes augmentation first, then the learning rate on the winning augmentation. Keep that order: it is the sensible one, and it produces the table your report needs.

Tuning is yours: whether to unfreeze `layer4` for a second stage, the learning-rate grid, the epoch count. Record what you did.

## The augmentation study

The notebook already defines three strategies:

| Name | Transforms |
|---|---|
| Basic | resize 224, random horizontal flip |
| Medium | resize 224, flip, `RandomRotation(15)` |
| Advanced | resize 224, flip, `RandomRotation(15)`, `ColorJitter(0.2, 0.2)` |

- Train each one on the same train split, evaluate on the same val split, same epochs, same learning rate. One variable at a time, or the table means nothing.
- Report macro F1 for each, in `results/augmentation.csv` and in the report.
- Then pick one and announce it: "the team trains with X". Everyone else applies it to their model and records it in `metrics.json`.

If you want to try something beyond the three (RandAugment, random erasing, mixup), try it, and still report the three so the comparison is legible.

## The contract you must follow

Contracts 2 and 3 in `TEAM_HANDOFF.md`: complete `metrics.json`, one prediction row per test image, class names not indices.

The `augmentation` field in `metrics.json` is the transforms you actually used, in words: `flip + rotation15 + jitter(0.2,0.2)`. Write `none` if none. Do not leave it empty; a reader needs to know what the number was measured with.

Your val/test transform is the shared one and does not change: resize 224, tensor, ImageNet normalise.

## Definition of done

- `results/augmentation.csv` has one row per strategy with the same val protocol.
- The team knows which augmentation to use, and it was decided before Salma and MennaTullah finished training.
- `shared/models/resnet50/metrics.json` has no `null` in a metric field.
- `shared/predictions/resnet50.csv` covers `test.csv` exactly.
