# mai - YOLO26n and dashboard

You own the part that finds things, and the part that counts them.

The classifier answers "what is this". You answer "there are three of them, here, here and here", and then "so what got sorted today".

## What you produce

| Output | Path | Notes |
|---|---|---|
| YOLO training script | `train_yolo.py` | trains on Hafsa's export |
| detections | `shared/detections/{image_id}.json` | contract 4 |
| detection statistics | `results/detections.csv`, a summary table | boxes per image, confidence distribution, per-class counts once MennaTullah classifies |
| the dashboard | `dashboard/` | Streamlit, reads the JSON files |
| weights | `runs/` or `weights/` | gitignored |
| a section for the report | `report_section.md` | mAP, precision/recall, what YOLO missed |

## Training YOLO26n

Hafsa gives you `data/yolo/` with `images/{train,val,test}`, `labels/{train,val,test}` and a `data.yaml`:

```yaml
path: .../data/yolo
train: images/train
val: images/val
test: images/test
nc: 1
names:
  0: waste
```

One class, `waste`, because what kind of waste it is comes from the classifier. The notebook exported it this way, and it is the right call: TACO's 60 categories map unevenly onto the 7 classes, and a detector trained on 60 thin categories is worse at finding objects than one trained on "waste".

- Start from `YOLO26nn.pt`, 50-100 epochs, `imgsz=640`. Adjust from there and record what you used.
- Report mAP50, mAP50-95, precision and recall on the val split, and the per-class-free confusion you would expect with one class: missed objects and false boxes.
- Do not touch `data/yolo/`'s split. It is Hafsa's, and it is the detection counterpart of the frozen classifier split.

## Detections

One JSON per image you run inference on, in the shape in `TEAM_HANDOFF.md` section 4 and `shared/detections/example.json`:

- `box` is `[x1, y1, x2, y2]` in pixels on the stored image, origin top-left.
- One entry per object. A photo with three bottles gets three entries; that is the whole point of this part.
- Record `conf_threshold`, so a reader knows why a faint box is absent.
- Run on the TACO test images at least, so MennaTullah can classify real detections.

## The dashboard

Streamlit, reading `shared/detections/*.json` and, when they exist, the `*.classified.json` files from MennaTullah:

- counts by waste type, as a bar chart
- number of objects per image, as a histogram
- a confidence distribution
- one image with its boxes drawn, and the predicted type on each box when the classified file exists
- a date or session filter only if you actually record sessions; a fake time axis is worse than none

Keep it read-only. The dashboard reads files; it does not train, download or write into `shared/`.

## The contract you must follow

Contract 4 in `TEAM_HANDOFF.md`. Your files are `{image_id}.json`. MennaTullah writes `{image_id}.classified.json`. Never edit a classified file, and never let a script of yours overwrite one.

The dashboard must keep working when the classified files are missing: show the boxes, skip the labels, and say the classification is not available yet.

## Definition of done

- YOLO finds more than one object in at least some test images, and the figure in your report section proves it.
- `shared/detections/*.json` files validate against the contract shape (`pytest` checks the example).
- The dashboard shows real counts from real files, with and without MennaTullah's classified files present.
