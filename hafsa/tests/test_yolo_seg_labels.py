"""Checks the YOLO-seg label helpers. Pure Python, runs without torch or ultralytics."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "seg"))

from yolo_seg_labels import annotation_to_yolo_lines, polygon_to_yolo_line  # noqa: E402


def test_polygon_is_normalised_and_keeps_its_class():
    line = polygon_to_yolo_line(0, [0, 0, 100, 0, 100, 50, 0, 50], width=200, height=100)
    assert line == "0 0.000000 0.000000 0.500000 0.000000 0.500000 0.500000 0.000000 0.500000"


def test_points_outside_the_photo_are_clamped():
    line = polygon_to_yolo_line(0, [-10, -10, 300, 0, 300, 100, 0, 100], width=200, height=100)
    values = [float(v) for v in line.split()[1:]]
    assert all(0.0 <= v <= 1.0 for v in values)
    assert values[0] == 0.0 and values[2] == 1.0


def test_too_short_or_zero_area_polygons_are_dropped():
    assert polygon_to_yolo_line(0, [1, 1, 2, 2], 10, 10) is None            # two points
    assert polygon_to_yolo_line(0, [1, 1, 2, 2, 3, 3], 10, 10) is None      # a line, zero area
    assert polygon_to_yolo_line(0, [1, 1, 2, 2, 3], 10, 10) is None         # odd count


def test_annotation_uses_its_polygons_when_it_has_them():
    ann = {"bbox": [0, 0, 10, 10], "segmentation": [[0, 0, 10, 0, 10, 10], [20, 20, 30, 20, 30, 30]]}
    lines, fell_back = annotation_to_yolo_lines(ann, width=100, height=100)
    assert len(lines) == 2 and fell_back is False


def test_annotation_falls_back_to_its_box_when_the_polygon_is_unusable():
    rle = {"counts": [1, 2, 3], "size": [100, 100]}                         # TACO RLE, not a polygon list
    ann = {"bbox": [10, 10, 20, 20], "segmentation": rle}
    lines, fell_back = annotation_to_yolo_lines(ann, width=100, height=100)
    assert fell_back is True and len(lines) == 1
    assert lines[0].split()[0] == "0" and len(lines[0].split()) == 1 + 8
