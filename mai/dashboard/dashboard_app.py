"""The detection dashboard: what the detector found, counted.

    streamlit run mai/dashboard/app.py

Reads shared/detections/{image_id}.json (contract 4) and, when they exist, the
{image_id}.classified.json files that MennaTullah writes. The classified files only add the
waste type to each box; everything works without them.

Read-only: this page never trains, never downloads, and never writes into shared/.
"""

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image, ImageDraw

DETECTIONS = Path("shared/detections")
DATASET_ROOT = Path("data/yolo")          # only used to show a photo with its boxes


def load_records(folder=DETECTIONS):
    """One dict per photo, with its classified partner merged in when that file exists."""
    records = []
    for path in sorted(Path(folder).glob("*.json")):
        if path.stem.startswith("example") or path.name.endswith(".classified.json"):
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        classified = Path(folder) / f"{path.stem}.classified.json"
        if classified.exists():
            record = json.loads(classified.read_text(encoding="utf-8"))
            record["classified"] = True
        else:
            record["classified"] = False
        records.append(record)
    return records


def detection_table(records):
    """One row per detected object. `predicted` is empty when nothing is classified yet."""
    rows = []
    for record in records:
        for detection in record["detections"]:
            classifier = detection.get("classifier", {})
            rows.append({"image_id": record["image_id"],
                         "score": detection["score"],
                         "class_name": detection.get("class_name", "waste"),
                         "predicted": classifier.get("predicted"),
                         "confidence": classifier.get("confidence")})
    return pd.DataFrame(rows, columns=["image_id", "score", "class_name", "predicted", "confidence"])


def summarise(records):
    """The numbers the dashboard shows in one dict."""
    objects = detection_table(records)
    per_photo = (objects.groupby("image_id").size()
                 .reindex([record["image_id"] for record in records], fill_value=0))
    counts = objects["predicted"].value_counts() if objects["predicted"].notna().any() else None
    return {
        "photos": len(records),
        "objects": len(objects),
        "empty_photos": int((per_photo == 0).sum()),
        "boxes_per_photo_mean": float(per_photo.mean()) if len(per_photo) else 0.0,
        "boxes_per_photo_max": int(per_photo.max()) if len(per_photo) else 0,
        "counts": counts,
        "most_common": (counts.index[0], int(counts.iloc[0])) if counts is not None and len(counts) else None,
        "least_common": (counts.index[-1], int(counts.iloc[-1])) if counts is not None and len(counts) else None,
        "classified": any(record["classified"] for record in records),
        "per_photo": per_photo,
        "table": objects,
    }


def draw_boxes(record, dataset_root=DATASET_ROOT):
    """The photo with its boxes, and the waste type when it is known."""
    parts = Path(record["image_path"]).parts      # ("test", "images", "taco_00042.jpg")
    path = Path(dataset_root) / "images" / parts[0] / parts[-1]
    if not path.exists():
        return None
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    pen = ImageDraw.Draw(image)
    for detection in record["detections"]:
        x1, y1, x2, y2 = detection["box"]
        pen.rectangle([x1, y1, x2, y2], outline=(200, 30, 30), width=3)
        label = detection.get("classifier", {}).get("predicted", detection["class_name"])
        pen.text((x1 + 3, max(0, y1 - 12)), f"{label} {detection['score']:.2f}", fill=(200, 30, 30))
    return image


def main():
    st.title("Detection dashboard")
    st.caption("YOLO's boxes from shared/detections, and the waste type when MennaTullah's "
               "classified files are there.")

    records = load_records()
    if not records:
        st.info("no detection files in shared/detections yet - run mai/export_detections.py first")
        return

    summary = summarise(records)

    top = st.columns(4)
    top[0].metric("photos", summary["photos"])
    top[1].metric("objects", summary["objects"])
    top[2].metric("empty photos", summary["empty_photos"])
    top[3].metric("boxes per photo", f"{summary['boxes_per_photo_mean']:.2f}",
                  help=f"the busiest photo has {summary['boxes_per_photo_max']}")

    st.subheader("objects per photo")
    st.plotly_chart(px.histogram(pd.DataFrame({"objects": summary["per_photo"].values}),
                                 x="objects", nbins=20,
                                 labels={"objects": "objects in one photo", "count": "photos"}))

    st.subheader("detector confidence")
    st.plotly_chart(px.histogram(summary["table"], x="score", nbins=20,
                                 labels={"score": "confidence", "count": "boxes"}))

    if not summary["classified"]:
        st.info("the classified files are not there yet, so the waste type is unknown. "
                "The counts per class appear once MennaTullah runs her classify step.")
    elif summary["counts"] is not None:
        st.subheader("objects per waste class")
        counts = summary["counts"].rename_axis("waste type").reset_index(name="objects")
        st.plotly_chart(px.bar(counts, x="waste type", y="objects", text="objects"))
        left, right = st.columns(2)
        left.metric("most common", summary["most_common"][0], f"{summary['most_common'][1]} objects")
        right.metric("least common", summary["least_common"][0], f"{summary['least_common'][1]} objects")

    st.subheader("one photo with its boxes")
    with_boxes = [record for record in records if record["detections"]]
    if with_boxes:
        busiest = max(with_boxes, key=lambda record: len(record["detections"]))
        picture = draw_boxes(busiest)
        if picture is None:
            st.info(f"{busiest['image_id']}: the photo is not under {DATASET_ROOT}. "
                    "Unpack the YOLO export there to see the boxes drawn.")
        else:
            st.image(picture, caption=f"{busiest['image_id']}: {len(busiest['detections'])} objects")
    else:
        st.info("no photo in the files has a box yet")

    with st.expander("the files"):
        st.dataframe(pd.DataFrame([{"image_id": record["image_id"],
                                    "boxes": len(record["detections"]),
                                    "classified": record["classified"]}
                                   for record in records]))


if __name__ == "__main__":
    main()
