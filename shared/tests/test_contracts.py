"""Checks that the files in shared/ still match the contracts in TEAM_HANDOFF.md.

Run from the repository root:

    pytest -q

Every test here passes on the untouched scaffold, and fails the moment someone
changes a shared file into a shape the other five people cannot read.
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / "shared"

SPLITS = SHARED / "data" / "splits"
SPLIT_NAMES = ["train", "val", "test"]
SPLIT_HEADER = ["filepath", "label"]

MODELS = ["custom_cnn", "vgg16", "resnet50", "densenet121"]
PRED_HEADER = ["filepath", "predicted", "true", "confidence"]

METRICS_KEYS = [
    "model",
    "params",
    "epochs",
    "batch_size",
    "learning_rate",
    "optimizer",
    "augmentation",
    "best_val_macro_f1",
    "test_accuracy",
    "test_macro_f1",
    "per_class_f1",
    "training_minutes",
    "notes",
]


def read_classes():
    data = json.loads((SHARED / "data" / "classes.json").read_text(encoding="utf-8"))
    return data["classes"]


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.reader(handle))


def read_config():
    """Flat key: value reader, so the tests need no YAML package."""
    values = {}
    for line in (SHARED / "config.yaml").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        values[key.strip()] = value.strip()
    return values


# --------------------------------------------------------------------------
# classes
# --------------------------------------------------------------------------

def test_class_list_is_the_frozen_seven():
    assert read_classes() == [
        "cardboard",
        "glass",
        "metal",
        "organic",
        "paper",
        "plastic",
        "trash",
    ]


# --------------------------------------------------------------------------
# contract 1: the frozen split
# --------------------------------------------------------------------------

def test_split_files_exist_with_the_contract_header():
    for name in SPLIT_NAMES:
        path = SPLITS / f"{name}.csv"
        assert path.exists(), f"missing {path.relative_to(ROOT)}"
        rows = read_rows(path)
        assert rows, f"{path.name} has no header line"
        assert rows[0] == SPLIT_HEADER, f"{path.name} header must be {SPLIT_HEADER}"


def test_split_labels_are_known_classes():
    classes = set(read_classes())
    for name in SPLIT_NAMES:
        for row in read_rows(SPLITS / f"{name}.csv")[1:]:
            if not row:
                continue
            assert len(row) == 2, f"{name}.csv row has {len(row)} fields: {row}"
            assert row[1] in classes, f"{name}.csv has unknown label {row[1]!r}"


def test_no_image_is_in_two_splits():
    seen = {}
    for name in SPLIT_NAMES:
        for row in read_rows(SPLITS / f"{name}.csv")[1:]:
            if not row:
                continue
            path = row[0]
            assert path not in seen, f"{path} is in both {seen.get(path)} and {name}"
            seen[path] = name


def test_split_filepaths_use_forward_slashes():
    for name in SPLIT_NAMES:
        for row in read_rows(SPLITS / f"{name}.csv")[1:]:
            if not row:
                continue
            assert "\\" not in row[0], f"{name}.csv has a Windows path: {row[0]}"
            assert not row[0].startswith("/"), f"{name}.csv has an absolute path: {row[0]}"


# --------------------------------------------------------------------------
# contract 2: one results file per model
# --------------------------------------------------------------------------

def test_every_model_folder_has_a_metrics_template():
    for model in MODELS:
        path = SHARED / "models" / model / "metrics.json"
        assert path.exists(), f"missing {path.relative_to(ROOT)}"
        metrics = json.loads(path.read_text(encoding="utf-8"))
        assert list(metrics.keys()) == METRICS_KEYS, (
            f"{model}/metrics.json keys changed; the contract fixes this order and set"
        )
        assert metrics["model"] == model, f"{model}/metrics.json names itself {metrics['model']!r}"


def test_per_class_f1_has_exactly_the_seven_classes():
    for model in MODELS:
        metrics = json.loads(
            (SHARED / "models" / model / "metrics.json").read_text(encoding="utf-8")
        )
        assert list(metrics["per_class_f1"].keys()) == read_classes(), (
            f"{model}/metrics.json per_class_f1 must hold the seven class names"
        )


def test_filled_metrics_use_plausible_ranges():
    for model in MODELS:
        metrics = json.loads(
            (SHARED / "models" / model / "metrics.json").read_text(encoding="utf-8")
        )
        for key in ("best_val_macro_f1", "test_accuracy", "test_macro_f1"):
            value = metrics[key]
            if value is None:
                continue
            assert 0.0 <= value <= 1.0, f"{model}: {key} = {value} is not a 0-1 score"
        for label, value in metrics["per_class_f1"].items():
            if value is None:
                continue
            assert 0.0 <= value <= 1.0, f"{model}: per_class_f1[{label}] = {value}"


# --------------------------------------------------------------------------
# contract 3: predictions on the same test split
# --------------------------------------------------------------------------

def test_predictions_files_have_the_contract_header():
    for model in MODELS:
        path = SHARED / "predictions" / f"{model}.csv"
        assert path.exists(), f"missing {path.relative_to(ROOT)}"
        rows = read_rows(path)
        assert rows and rows[0] == PRED_HEADER, f"{model}.csv header must be {PRED_HEADER}"


def test_predictions_cover_the_test_split():
    test_rows = [row for row in read_rows(SPLITS / "test.csv")[1:] if row]
    if not test_rows:
        return  # the split has not been produced yet
    expected = {row[0] for row in test_rows}
    classes = set(read_classes())
    for model in MODELS:
        rows = [row for row in read_rows(SHARED / "predictions" / f"{model}.csv")[1:] if row]
        if not rows:
            continue  # this model has not reported yet
        got = {row[0] for row in rows}
        assert got == expected, (
            f"{model}.csv does not cover test.csv exactly: "
            f"{len(got - expected)} extra, {len(expected - got)} missing"
        )
        for row in rows:
            assert len(row) == 4, f"{model}.csv row has {len(row)} fields: {row}"
            assert row[1] in classes and row[2] in classes, f"{model}.csv uses an unknown class"
            assert 0.0 <= float(row[3]) <= 1.0, f"{model}.csv confidence {row[3]} is not 0-1"


# --------------------------------------------------------------------------
# contract 4: detections
# --------------------------------------------------------------------------

def test_detection_examples_match_the_shape():
    base = json.loads((SHARED / "detections" / "example.json").read_text(encoding="utf-8"))
    for key in ("image_id", "image_path", "width", "height", "model", "conf_threshold", "detections"):
        assert key in base, f"example.json is missing {key}"
    for detection in base["detections"]:
        assert set(detection) == {"class_id", "class_name", "score", "box"}
        assert len(detection["box"]) == 4, "box is [x1, y1, x2, y2]"

    classified = json.loads(
        (SHARED / "detections" / "example.classified.json").read_text(encoding="utf-8")
    )
    assert "classifier_model" in classified
    for detection in classified["detections"]:
        assert detection["classifier"]["predicted"] in read_classes()


# --------------------------------------------------------------------------
# contract 5: the app's single model path
# --------------------------------------------------------------------------

def test_config_points_at_a_known_model():
    config = read_config()
    assert config["active_model"] in MODELS, f"active_model = {config.get('active_model')!r}"
    for key in ("models_dir", "classes_file", "splits_dir", "image_size", "batch_size", "seed"):
        assert key in config, f"config.yaml is missing {key}"
    assert int(config["image_size"]) == 224
    assert int(config["seed"]) == 42
