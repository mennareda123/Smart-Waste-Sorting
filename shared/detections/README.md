# shared/detections

Two files per image, two writers. Nobody edits a file another person owns.

| File | Writer | Contents |
|---|---|---|
| `{image_id}.json` | Mai | YOLO's boxes on one photo |
| `{image_id}.classified.json` | MennaTullah | the same boxes, each with the best classifier's waste type |

Base file:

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

- `box` is `[x1, y1, x2, y2]` in pixels, origin top-left, measured on the image at its stored size.
- One entry per object, so a photo with three bottles has three entries.
- YOLO detects one class, `waste`. The waste type comes from the classifier, not from YOLO.
- `example.json` and `example.classified.json` are the two shapes, filled in. They are examples, not results.

The classified file adds `classifier_model` at the top and a `classifier` object on each detection: `{"model": ..., "predicted": ..., "confidence": ...}`.

Full contract: `../TEAM_HANDOFF.md`, section 4.
