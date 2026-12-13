"""Versioned geometry policy for derived training data and local proxy scoring."""
import numpy as np
from shapely import make_valid
from shapely.geometry import Polygon, MultiPoint, box

POLICY = "v2: repair crossing convex quads by hull, otherwise make_valid/recursive-largest; clip; largest exterior"


def polygon_components(geometry):
    """Flatten nested GeometryCollection/MultiPolygon returned by make_valid."""
    if geometry.geom_type == "Polygon":
        if not geometry.is_empty and geometry.area > 0:
            yield geometry
    elif hasattr(geometry, "geoms"):
        for child in geometry.geoms:
            yield from polygon_components(child)


def polygon_from_points(points, width=None, height=None):
    a = np.asarray(points, dtype=float)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Invalid coordinate array")
    if len(a) == 2:
        x1, y1 = a.min(axis=0)
        x2, y2 = a.max(axis=0)
        a = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    changes = []
    p = Polygon(a)
    if not p.is_valid:
        hull = MultiPoint(a).convex_hull
        if len(a) == 4 and hull.geom_type == "Polygon" and len(hull.exterior.coords) == 5:
            p = hull
            changes.append("reorder_crossing_convex_quad")
        else:
            p = make_valid(p)
            changes.append("make_valid")
    if width is not None and height is not None:
        canvas = box(0, 0, width, height)
        if not canvas.covers(p):
            p = p.intersection(canvas)
            changes.append("clip_to_image")
    if p.geom_type != "Polygon":
        parts = list(polygon_components(p))
        if not parts:
            raise ValueError("Polygon has no positive-area component")
        p = max(parts, key=lambda g: g.area)
        changes.append("largest_component")
    if p.interiors:
        p = Polygon(p.exterior)
        changes.append("exterior_only")
    if p.is_empty or p.area <= 0 or not p.is_valid:
        raise ValueError("Degenerate polygon")
    return p, changes


def polygon_iou(a, b):
    if not a.intersects(b):
        return 0.0
    inter = a.intersection(b).area
    return inter / (a.area + b.area - inter)


def points_for_export(points, width, height, max_vertices=100):
    p, _ = polygon_from_points(points, width, height)
    tolerance = 0.25
    while len(p.exterior.coords) - 1 > max_vertices:
        p = p.simplify(tolerance, preserve_topology=True)
        tolerance *= 1.5
    return [[round(x, 3), round(y, 3)] for x, y in list(p.exterior.coords)[:-1]]
