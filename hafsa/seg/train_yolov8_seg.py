#!/usr/bin/env python3
"""Train YOLOv8-seg on the TACO polygon export, test it once, and hand the weights to the app.

Usage (from the repo root, needs a GPU for speed):
    python hafsa/seg/train_yolov8_seg.py --device 0

Writes:
  hafsa/seg/runs/yolov8n_seg/            ultralytics run folder (gitignored: runs/)
  hafsa/seg/results/metrics_yolov8n_seg.json   the numbers for the report
  shared/models/yolo_seg/best.pt         the weights the app reads (gitignored: *.pt)
"""
import argparse
import json
import shutil
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SEG_DIR = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=REPO / "data" / "yolo_seg" / "data.yaml")
    parser.add_argument("--model", default="yolov8n-seg.pt", help="pretrained COCO weights, downloaded once")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="0 for the first GPU, cpu for no GPU")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    started = time.perf_counter()
    model.train(data=str(args.data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                seed=42, device=args.device, project=str(SEG_DIR / "runs"), name="yolov8n_seg",
                exist_ok=True)
    minutes = (time.perf_counter() - started) / 60

    best = Path(model.trainer.best)
    test = YOLO(str(best)).val(data=str(args.data), split="test", imgsz=args.imgsz,
                               device=args.device, verbose=False)

    metrics = {
        "model": "yolov8n-seg",
        "task": "instance segmentation, one class: waste",
        "dataset": "TACO polygons, same photos as data/yolo (seed 42, 70/15/15)",
        "epochs_requested": args.epochs,
        "batch_size": args.batch,
        "imgsz": args.imgsz,
        "training_minutes": round(minutes, 1),
        "test_box_map50": round(float(test.box.map50), 4),
        "test_box_map50_95": round(float(test.box.map), 4),
        "test_mask_map50": round(float(test.seg.map50), 4),
        "test_mask_map50_95": round(float(test.seg.map), 4),
        "notes": "boxes and masks scored on the test photos, once; the class (plastic, glass...) "
                 "is not from this model but from the DenseNet classifier",
    }
    results = SEG_DIR / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "metrics_yolov8n_seg.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    target = REPO / "shared" / "models" / "yolo_seg"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, target / "best.pt")
    print(json.dumps(metrics, indent=2))
    print("weights ->", target / "best.pt")


if __name__ == "__main__":
    main()
