# hafsa/seg - YOLOv8-seg (instance segmentation of waste)

Finds every piece of waste in a photo and returns its outline (mask), not only a box.

| File | What it does |
|---|---|
| `yolo_seg_labels.py` | turns TACO polygons into YOLO-seg label lines (tested, pure Python) |
| `prepare_taco_seg.py` | exports TACO to `data/yolo_seg/` with the same photos as `data/yolo/` |
| `train_yolov8_seg.py` | trains YOLOv8n-seg, tests once, copies `best.pt` to `shared/models/yolo_seg/` |

Order: prepare, then train, then the Streamlit app picks the weights up automatically.

Weights are not in git (`*.pt` is gitignored). `data/` is not in git either.
