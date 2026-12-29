#!/usr/bin/env python3
"""Export TACO to the YOLO segmentation format (polygons) for YOLOv8-seg.

Uses the SAME photos and the SAME 70/15/15 split as the detection export in
notebook 06 and Hafsa's data/yolo/: shuffle the photo list with seed 42, then cut.
If data/yolo/ exists, the script checks the photo names match split by split and
stops if they do not, so the detector and the segmenter are always tested on the same photos.

Usage (from the repo root, after unpacking TACO):
    python hafsa/seg/prepare_taco_seg.py --taco /path/to/taco_folder_with_annotations.json
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from yolo_seg_labels import annotation_to_yolo_lines  # noqa: E402

SEED = 42
REPO = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")


def open_taco(info):
    """Same as notebook 01: keep the stored size; fix the EXIF rotation only when it matches."""
    image = Image.open(info["path"])
    rotated = ImageOps.exif_transpose(image)
    return (rotated if rotated.size == (info["width"], info["height"]) else image).convert("RGB")


def collect_photos(taco_dir):
    data = json.loads((taco_dir / "annotations.json").read_text(encoding="utf-8"))
    by_image = {}
    for annotation in data["annotations"]:
        by_image.setdefault(annotation["image_id"], []).append(annotation)
    return [{**image, "path": taco_dir / image["file_name"], "annotations": by_image[image["id"]]}
            for image in data["images"]
            if (taco_dir / image["file_name"]).exists() and by_image.get(image["id"])]


def split_photos(photos):
    shuffled = photos[:]
    random.Random(SEED).shuffle(shuffled)
    n_train = int(len(shuffled) * 0.70)
    n_val = int(len(shuffled) * 0.15)
    return {"train": shuffled[:n_train],
            "val": shuffled[n_train:n_train + n_val],
            "test": shuffled[n_train + n_val:]}


def check_against_detection_export(out_dir, detection_dir):
    """Stop if the segmentation export does not hold the same photos as the detection export."""
    if not (detection_dir / "images").is_dir():
        print(f"no detection export at {detection_dir}: skipping the same-photos check")
        return
    for split in SPLITS:
        seg = {p.stem for p in (out_dir / "images" / split).glob("*.jpg")}
        det = {p.stem for p in (detection_dir / "images" / split).glob("*.jpg")}
        if seg != det:
            raise SystemExit(f"{split}: {len(seg ^ det)} photos differ from {detection_dir}. "
                             "Do not train. Tell Hafsa and Mai before continuing.")
    print("same-photos check passed: every split matches", detection_dir)


def export(taco_dir, out_dir, detection_dir):
    photos = collect_photos(taco_dir)
    splits = split_photos(photos)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    report = {}
    for split in SPLITS:
        (out_dir / "images" / split).mkdir(parents=True)
        (out_dir / "labels" / split).mkdir(parents=True)
        photos_n = objects_n = fallback_n = 0
        for info in splits[split]:
            image = open_taco(info)
            width, height = image.size              # normalise by the size BEFORE thumbnailing
            lines = []
            for annotation in info["annotations"]:
                _, _, w, h = annotation["bbox"]
                if w <= 1 or h <= 1:
                    continue
                ann_lines, fell_back = annotation_to_yolo_lines(annotation, width, height)
                if not ann_lines:
                    continue
                lines.extend(ann_lines)
                objects_n += 1
                fallback_n += int(fell_back)
            stem = f"taco_{info['id']:05d}"
            small = image.copy()
            small.thumbnail((1280, 1280))            # same cap as the combined notebook
            small.save(out_dir / "images" / split / f"{stem}.jpg", quality=92)
            (out_dir / "labels" / split / f"{stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            photos_n += 1
        report[split] = {"photos": photos_n, "objects": objects_n,
                         "objects_from_polygons": objects_n - fallback_n,
                         "objects_from_box_fallback": fallback_n}

    (out_dir / "data.yaml").write_text(
        "# TACO, one class: waste. Polygons are normalised 0-1 (YOLO segmentation format).\n"
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "nc: 1\nnames:\n  0: waste\n", encoding="utf-8")
    (out_dir / "export_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    check_against_detection_export(out_dir, detection_dir)
    for split in SPLITS:
        print(split, report[split])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--taco", required=True, type=Path, help="folder holding annotations.json and the photos")
    parser.add_argument("--out", type=Path, default=REPO / "data" / "yolo_seg")
    parser.add_argument("--detection", type=Path, default=REPO / "data" / "yolo",
                        help="Hafsa's detection export, used for the same-photos check")
    args = parser.parse_args()
    export(args.taco, args.out, args.detection)


if __name__ == "__main__":
    main()
