# Team Roster

Six people, one per role. Add the GitHub handles before inviting anyone in `SETUP.md`, so the PR approvals land on the right accounts.

| Person | GitHub handle | Folder | Part |
|---|---|---|---|
| Hafsa | | `hafsa/` | Data and interface |
| Shahd | | `shahd/` | Custom CNN and report |
| Salma | | `salma/` | VGG16 and Grad-CAM |
| Manar | | `manar/` | ResNet50 and augmentation |
| MennaTullah | | `mennatullah/` | DenseNet121 and comparison |
| Mai | | `mai/` | YOLO26n and dashboard |

Each folder is the person who owns it; the part they own is in the table above.


Each folder is the person who owns it; the part they own is in the table above.

---

## Hafsa - Data and interface

**Part:** prepare the Garbage Classification and TACO datasets, clean them, produce the one frozen train/val/test split, convert TACO to YOLO format for Mai, and build the Streamlit app with photo upload and live camera.

**Produces:** `shared/data/splits/{train,val,test}.csv`, `shared/data/classes.json`, the prepared image bundle, `data/yolo/` plus `data.yaml`, and the app in `hafsa/app/`.

**Depends on:** MennaTullah for `active_model` in `shared/config.yaml`. Until the comparison is done, the app runs with whatever model is already trained.

**Done when:** the three manifests are committed and nobody needs to regenerate them; the bundle is on the Drive; the app takes an uploaded photo and a camera frame and returns a class and a confidence; `pytest` passes.

## Shahd - Custom CNN and report

**Part:** build the CNN from scratch with Residual and SE blocks, tune its hyperparameters, write the unified training notebook every model uses, and assemble the final report.

**Produces:** `shared/models/custom_cnn/metrics.json`, `shared/predictions/custom_cnn.csv`, the unified training notebook, and the report draft.

**Depends on:** Hafsa's split. Depends on Salma, Manar and MennaTullah for their sections of the report, and on MennaTullah's comparison table.

**Done when:** the custom CNN has a complete metrics file and predictions file on the frozen test split, the unified notebook runs end to end for a model name someone else supplies, and the report has every section with no number typed by hand.

## Salma - VGG16 and Grad-CAM

**Part:** VGG16 transfer learning with tuning, and Grad-CAM.

**Produces:** `shared/models/vgg16/metrics.json`, `shared/predictions/vgg16.csv`, the Grad-CAM module, and the Grad-CAM figures used in the report and, if Hafsa has time, in the app.

**Depends on:** Hafsa's split. Manar's augmentation choice, if the team adopts it before Salma trains.

**Done when:** the metrics and predictions files are complete, and Grad-CAM produces an overlay for a supplied image and a supplied model.

## Manar - ResNet50 and augmentation

**Part:** ResNet50 transfer learning with tuning, and a comparison of augmentation strategies with one choice the whole team uses.

**Produces:** `shared/models/resnet50/metrics.json`, `shared/predictions/resnet50.csv`, the augmentation study table, and the team's augmentation decision posted in the group.

**Depends on:** Hafsa's split. Everyone else depends on Manar's augmentation choice, so it should be decided early.

**Done when:** the metrics and predictions files are complete, and the augmentation comparison has numbers for each strategy on the same val split.

## MennaTullah - DenseNet121 and comparison

**Part:** DenseNet121 transfer learning with tuning, the comparison of all four models on the frozen test split, the choice of the best model, and connecting that model to YOLO's detections.

**Produces:** `shared/models/densenet121/metrics.json`, `shared/predictions/densenet121.csv`, the comparison table, `shared/config.yaml` with `active_model` set, and `shared/detections/*.classified.json`.

**Depends on:** all four metrics and predictions files. Cannot start the comparison before Shahd, Salma and Manar have delivered.

**Done when:** the comparison table is built by a script from the shared files only, the best model is set in the config, and each detection carries a predicted waste type.

## Mai - YOLO26n and dashboard

**Part:** train YOLO26n on TACO so one photo can yield several boxes, and build the dashboard of what was sorted.

**Produces:** `data/yolo/` consumer, `shared/detections/{image_id}.json`, the dashboard, and the detection statistics for the report.

**Depends on:** Hafsa's YOLO export and `data.yaml`. Depends on MennaTullah's classified detections for the dashboard's waste-type breakdown.

**Done when:** YOLO finds more than one object in a test image, the detection JSON matches the contract, and the dashboard shows counts by waste type from real files.
