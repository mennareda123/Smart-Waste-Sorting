"""YOLO segmentation label helpers. Pure Python: no torch, no ultralytics, so tests run anywhere.

A YOLO-seg label file has one line per polygon:

    class_id x1 y1 x2 y2 ... xn yn

with every coordinate normalised to 0-1 by the image width (x) and height (y).
TACO stores each object as a polygon in pixels (`segmentation`) plus a box (`bbox`).
"""


def _polygon_area(points):
    """Shoelace formula on a list of (x, y) pairs."""
    total = 0.0
    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def polygon_to_yolo_line(class_id, flat_points, width, height):
    """One polygon given as [x1, y1, x2, y2, ...] in pixels -> one YOLO-seg line, or None.

    Returns None when the polygon has fewer than three points or zero area, because
    YOLO cannot learn from those.
    """
    if len(flat_points) < 6 or len(flat_points) % 2:
        return None
    pairs = list(zip(flat_points[0::2], flat_points[1::2]))
    if _polygon_area(pairs) == 0:
        return None
    coords = []
    for x, y in pairs:
        nx = min(max(float(x) / width, 0.0), 1.0)   # points just outside the photo are clamped in
        ny = min(max(float(y) / height, 0.0), 1.0)
        coords.append(f"{nx:.6f} {ny:.6f}")
    return f"{class_id} " + " ".join(coords)


def bbox_to_polygon(x, y, w, h):
    """The four corners of a [x, y, w, h] box, clockwise from top-left."""
    return [x, y, x + w, y, x + w, y + h, x, y + h]


def annotation_to_yolo_lines(annotation, width, height, class_id=0):
    """All YOLO-seg lines for one TACO annotation.

    Uses the annotation's polygons. If it has none usable (empty list, or RLE format
    that is not a polygon list), falls back to its bounding box so the object is kept.
    Returns (lines, used_fallback).
    """
    polygons = annotation.get("segmentation")
    if not isinstance(polygons, list):
        polygons = []
    lines = []
    for polygon in polygons:
        if isinstance(polygon, list):
            line = polygon_to_yolo_line(class_id, polygon, width, height)
            if line is not None:
                lines.append(line)
    if lines:
        return lines, False
    x, y, w, h = annotation["bbox"]
    fallback = polygon_to_yolo_line(class_id, bbox_to_polygon(x, y, w, h), width, height)
    return ([fallback] if fallback else []), True
