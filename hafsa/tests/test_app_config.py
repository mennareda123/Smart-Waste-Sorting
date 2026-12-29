"""The app's model path comes only from shared/config.yaml, and its classes match the contract."""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "hafsa" / "app"))

import inference  # noqa: E402


def test_config_names_a_known_architecture():
    assert inference.load_config()["active_model"] in inference.ARCHITECTURES


def test_weights_path_follows_the_config_and_not_a_typed_path():
    name = inference.load_config()["active_model"]
    path = inference.weights_path(name)
    assert path == REPO / "shared" / "models" / name / "best.pt"


def test_app_classes_are_the_frozen_seven():
    assert inference.load_classes() == ["cardboard", "glass", "metal", "organic", "paper", "plastic", "trash"]
