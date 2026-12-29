#!/usr/bin/env python3
"""Checks the real weight files before the app uses them. Writes nothing.

Run from the repo root, after the weights are in place:
    python hafsa/app/check_weights.py
"""
import json
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))
import inference as inf  # noqa: E402


def check_detector(path):
    from ultralytics import YOLO

    model = YOLO(str(path))
    names = list(model.names.values())
    print(f"  task: {model.task} | classes: {names}")
    if names != ["waste"]:
        print("  PROBLEM: a detector must have exactly one class, 'waste' (contract 4)")
    if model.task == "segment":
        print("  OK: segmentation model, the app will draw outlines")
    else:
        print("  OK: box detector, the app will draw boxes only")


def check_classifier(name):
    import torch

    path = inf.weights_path(name)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    classes = blob.get("classes")
    print(f"  model in checkpoint: {blob.get('model')} | epoch: {blob.get('epoch')} | "
          f"val_macro_f1: {blob.get('val_macro_f1')}")
    if classes != inf.load_classes():
        print("  PROBLEM: classes differ from shared/data/classes.json")
    else:
        print("  OK: same seven classes, same order")

    metrics_file = inf.REPO / "shared" / "models" / name / "metrics.json"
    if metrics_file.exists():
        expected = json.loads(metrics_file.read_text(encoding="utf-8"))["best_val_macro_f1"]
        if expected is None or abs(float(blob.get("val_macro_f1", -1)) - float(expected)) > 1e-3:
            print(f"  PROBLEM: metrics.json says best_val_macro_f1 = {expected}; "
                  "this file may not be the one those numbers came from")
        else:
            print(f"  OK: matches metrics.json (best_val_macro_f1 = {expected})")

    inf.load_classifier(name)
    print("  OK: architecture builds and the weights load")


def main():
    print("== detector (Mai's box model, or the YOLOv8-seg model when it exists)")
    found_any = False
    for folder in ("yolo_seg", "yolo"):
        path = inf.REPO / inf.load_config()["models_dir"] / folder / "best.pt"
        if path.exists():
            found_any = True
            print(f"{path.relative_to(inf.REPO)}")
            check_detector(path)
    if not found_any:
        print("  no detector found: put best_yolo.pt at shared/models/yolo/best.pt")

    print("== classifier (active_model in shared/config.yaml)")
    name = inf.load_config()["active_model"]
    try:
        check_classifier(name)
    except inf.WeightsMissing as error:
        print(f"  MISSING: {error.path.relative_to(inf.REPO)}")


if __name__ == "__main__":
    main()
