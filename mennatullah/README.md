# mennatullah - DenseNet121 and comparison

You own the fourth model, the verdict, and the bridge between "what is this" and "where is it".

The comparison is the project's result. It is only credible if it is computed from the shared files by a script, and if it can be re-run by someone else and produce the same table.

## What you produce

| Output | Path | Notes |
|---|---|---|
| DenseNet121 training code | `densenet121.py` or a notebook | follow the VGG16 and ResNet50 pattern |
| comparison script | `compare.py` | reads the shared files, writes the table |
| comparison table | `results/comparison.csv`, plus a figure | macro F1, accuracy, per-class F1, params, training time |
| results file | `shared/models/densenet121/metrics.json` | contract 2 |
| test predictions | `shared/predictions/densenet121.csv` | contract 3 |
| weights | `shared/models/densenet121/best.pt` | gitignored |
| the chosen model | `shared/config.yaml`, `active_model` | contract 5 |
| classified detections | `shared/detections/{image_id}.classified.json` | contract 4 |

## DenseNet121

Not in the notebook yet. Follow the pattern the other two transfer-learning models already set:

- `models.densenet121(weights="DEFAULT")`, freeze the features, replace `classifier` with a 7-class linear layer.
- Train the head first, then optionally unfreeze the last dense block at a lower rate.
- Keep the best-val-macro-F1 weights, save to `shared/models/densenet121/best.pt`.
- Use the shared split, the shared input size and normalisation, and the augmentation Manar chose.

## The comparison

`compare.py` reads exactly two things: `shared/models/*/metrics.json` and `shared/predictions/*.csv`. It must not import anyone's notebook, parse a log, or contain a number typed by hand.

It produces:

- a table, one row per model: params, training minutes, best val macro F1, test accuracy, test macro F1
- per-class F1 side by side, because the interesting part is usually one class that one model gets and another does not
- at least one figure: test macro F1 per model, and a per-class heatmap
- a note on which models are within noise of each other. With a test set of this size, a two-point gap is not a ranking.

Pick the best model on test macro F1, state the tie-break rule in advance if two are close (fewer parameters, or faster, is a legitimate reason to prefer one), then set `active_model` in `shared/config.yaml`. That one line is how the app switches.

## Connecting the best model to YOLO

For each `shared/detections/{image_id}.json` that Mai writes:

1. Load the base JSON.
2. Crop each box from the image, with a small margin, exactly as Hafsa's TACO crop step does.
3. Classify the crop with the chosen model, applying the same val/test transform used in evaluation.
4. Write `shared/detections/{image_id}.classified.json`: the same object, plus `classifier_model` at the top and a `classifier` block on each detection with `model`, `predicted`, `confidence`.

Do not edit Mai's file. Two files, two owners.

## The contract you must follow

Contracts 2, 3, 4 and 5 in `TEAM_HANDOFF.md`.

Two rules that matter more than they look:

- A `metrics.json` with a `null` in a metric field is not counted. If Salma's file is incomplete, the comparison says so instead of quietly dropping the model.
- The comparison covers the same test split for all four. If a predictions file does not match `test.csv`, `compare.py` stops with an error rather than comparing what it has.

## Definition of done

- Four complete `metrics.json` files and four predictions files, all covering `test.csv`.
- `compare.py` re-run from a clean clone reproduces the table exactly.
- `shared/config.yaml` names the chosen model, and Hafsa's app runs it with no code change.
- Every detection has a waste type and a confidence.
