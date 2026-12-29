"""Model loading and prediction for the Streamlit app.

Every path comes from shared/config.yaml. No model path is typed in here.
The screen is in streamlit_app.py; this file has no Streamlit code.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
ARCHITECTURES = ("custom_cnn", "vgg16", "resnet50", "densenet121")
IMG_SIZE = 224                                   # shared setting, config.yaml image_size
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CROP_PAD = 0.10                                  # same 10% padding as the TACO crops
YOLO_IMGSZ = 640


class WeightsMissing(Exception):
    def __init__(self, name, path):
        super().__init__(f"{name}: weights not found at {path}")
        self.name = name
        self.path = path


@dataclass
class Classifier:
    name: str
    net: object
    classes: list
    transform: object


@dataclass
class Item:
    box: tuple             # x1, y1, x2, y2 in pixels
    detector_score: float
    waste: str
    waste_conf: float
    polygon: list | None   # outline in pixels, only with a segmentation model


def load_config() -> dict:
    return yaml.safe_load((REPO / "shared" / "config.yaml").read_text(encoding="utf-8"))


def load_classes() -> list:
    return json.loads((REPO / "shared" / "data" / "classes.json").read_text(encoding="utf-8"))["classes"]


def weights_path(folder: str) -> Path:
    return REPO / load_config()["models_dir"] / folder / "best.pt"


def _build(name: str, num_classes: int):
    import torch.nn as nn
    from torchvision import models

    if name == "densenet121":
        net = models.densenet121(weights=None)
        net.classifier = nn.Linear(net.classifier.in_features, num_classes)
    elif name == "resnet50":
        net = models.resnet50(weights=None)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
    elif name == "vgg16":
        net = models.vgg16(weights=None)
        net.classifier[6] = nn.Linear(net.classifier[6].in_features, num_classes)
    elif name == "custom_cnn":
        try:
            from shahd.model import CustomCNN           # Shahd's module, once she has pushed it
        except ImportError as error:
            raise NotImplementedError("custom_cnn needs shahd/model.py in the repo first") from error
        net = CustomCNN(num_classes=num_classes)
    else:
        raise ValueError(f"unknown model {name!r}; config must be one of {ARCHITECTURES}")
    return net


def load_classifier(name: str | None = None) -> Classifier:
    """Build the architecture named in config (or `name`) and load its best.pt."""
    name = name or load_config()["active_model"]
    path = weights_path(name)
    if not path.exists():                  # checked before torch is imported, so the message is clear
        raise WeightsMissing(name, path)

    import torch
    from torchvision import transforms

    classes = load_classes()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)  # the team's own files only
    if list(checkpoint.get("classes", classes)) != classes:
        raise ValueError(f"{path} was trained on other classes than shared/data/classes.json")

    net = _build(name, len(classes))
    net.load_state_dict(checkpoint["state_dict"])
    net.eval()
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return Classifier(name=name, net=net, classes=classes, transform=transform)


def classify(clf: Classifier, pil_image):
    """(predicted class, confidence, {class: probability}) for one image."""
    import torch

    with torch.inference_mode():
        x = clf.transform(pil_image.convert("RGB")).unsqueeze(0)
        probs = torch.softmax(clf.net(x), dim=1)[0]
    index = int(probs.argmax())
    return clf.classes[index], float(probs[index]), {c: float(p) for c, p in zip(clf.classes, probs)}


LAST_CONV = {
    "densenet121": lambda net: net.features.norm5,
    "resnet50": lambda net: net.layer4[-1],
    "vgg16": lambda net: net.features[26],
}


def gradcam_overlay(clf: Classifier, pil_image):
    """Grad-CAM picture from Salma's module, if it is in the repo. Otherwise None, and no map is shown.

    Expects salma/gradcam.py with the function from her notebook:
        gradcam(net, image_tensor, layer, class_index=None) -> (cam, class_index, probability)
    """
    layer_of = LAST_CONV.get(clf.name)
    if layer_of is None:
        return None
    try:
        from salma.gradcam import gradcam
    except ImportError:
        return None

    import matplotlib.cm as cm
    import numpy as np
    from PIL import Image

    rgb = pil_image.convert("RGB")
    tensor = clf.transform(rgb).unsqueeze(0).requires_grad_(True)
    cam, _, _ = gradcam(clf.net, tensor, layer_of(clf.net))
    cam_small = Image.fromarray(np.uint8(cam * 255)).resize(rgb.size, Image.BILINEAR)
    heat = (cm.jet(np.asarray(cam_small) / 255.0)[..., :3] * 255).astype(np.uint8)
    blended = (0.55 * np.asarray(rgb) + 0.45 * heat).astype(np.uint8)
    return Image.fromarray(blended)


def find_detector():
    """(path, kind): the segmentation model if present, else Mai's box detector, else (None, None)."""
    base = REPO / load_config()["models_dir"]
    for folder, kind in (("yolo_seg", "seg"), ("yolo", "box")):
        path = base / folder / "best.pt"
        if path.exists():
            return path, kind
    return None, None


def analyze(pil_image, clf: Classifier, detector_path, conf: float = 0.25, iou: float = 0.7):
    """One photo in: every object found, with its outline (if seg) and its waste type.

    iou=0.7 is ultralytics' default, the same value the Kaggle notebook used, so the box counts match.
    """
    from ultralytics import YOLO

    image = pil_image.convert("RGB")
    detector = YOLO(str(detector_path))
    result = detector.predict(source=image, conf=conf, iou=iou, imgsz=YOLO_IMGSZ, verbose=False)[0]

    outlines = result.masks.xy if result.masks is not None else None
    items = []
    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    for i, (box, score) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = (float(v) for v in box)
        w, h = x2 - x1, y2 - y1
        crop = image.crop((max(0, x1 - w * CROP_PAD), max(0, y1 - h * CROP_PAD),
                           min(image.width, x2 + w * CROP_PAD), min(image.height, y2 + h * CROP_PAD)))
        if crop.width < 2 or crop.height < 2:
            continue
        waste, waste_conf, _ = classify(clf, crop)
        polygon = [[float(px), float(py)] for px, py in outlines[i]] if outlines is not None else None
        items.append(Item(box=(x1, y1, x2, y2), detector_score=float(score),
                          waste=waste, waste_conf=waste_conf, polygon=polygon))
    return items


def draw(pil_image, items):
    """The photo with every outline and box, and the waste type on each."""
    from PIL import Image, ImageDraw

    canvas = pil_image.convert("RGBA")
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for item in items:
        if item.polygon:
            draw.polygon([tuple(p) for p in item.polygon], fill=(255, 60, 60, 90), outline=(255, 60, 60, 255))
        x1, y1, x2, y2 = item.box
        draw.rectangle([x1, y1, x2, y2], outline=(255, 230, 0, 255), width=3)
        draw.text((x1 + 4, max(0, y1 - 14)), f"{item.waste} {item.waste_conf:.2f}", fill=(255, 230, 0, 255))
    return Image.alpha_composite(canvas, layer).convert("RGB")
