"""Box -> polygon conversion used by b13_variants op `geomQuad` (validated on TRAIN in d3/d6; no test labels exist).
For each axis-aligned box:
  1. if an isolated non-black mask component matches the box (bbox IoU >= 0.95) and its convex hull simplifies to 4 corners,
     use that quadrilateral (black fill outside annotations makes the component outline the annotated outline);
  2. else rebuild a rotated rectangle inscribed in the box, angle = length-weighted circular mean of mask-contour
     edge angles near the box (image-level mean as fallback); |angle| < 0.3 deg keeps the box.
Guards: the polygon must be valid, area within [0.7, 1.0] of the box area for rule 2, IoU >= 0.8 with the box for rule 1."""
import math, numpy as np, cv2
from shapely.geometry import Polygon, box

def mask_info(img_path, thr):
    im = cv2.imread(str(img_path)); fg = (im.max(2) > thr).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    segs, comps = [], []
    for c in cv2.findContours(fg, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(c) < 64: continue
        ap = cv2.approxPolyDP(c, 2.0, True).reshape(-1, 2).astype(float)
        for p, q in zip(ap, np.roll(ap, -1, 0)):
            L = float(np.hypot(*(q - p)))
            if L >= 12: segs.append(((p + q) / 2, (math.degrees(math.atan2(q[1] - p[1], q[0] - p[0])) + 45) % 90 - 45, L))
    for c in cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if cv2.contourArea(c) < 64: continue
        hull = cv2.convexHull(c); per = cv2.arcLength(hull, True); q = None
        for eps in (0.005, 0.01, 0.02, 0.03, 0.05):
            ap = cv2.approxPolyDP(hull, eps * per, True).reshape(-1, 2)
            if len(ap) == 4: q = ap.astype(float); break
        x, y, w, h = cv2.boundingRect(c); comps.append(((x, y, x + w, y + h), q))
    glob = (math.degrees(np.angle(sum(L * np.exp(1j * math.radians(a) * 4) for _, a, L in segs))) / 4) if segs else 0.
    return segs, comps, glob

def local_angle(b, segs, glob):
    x0, y0, x1, y1 = b; m = 0.25 * max(x1 - x0, y1 - y0)
    sel = [(a, L) for (c, a, L) in segs if x0 - m <= c[0] <= x1 + m and y0 - m <= c[1] <= y1 + m]
    if sum(L for _, L in sel) < 0.5 * ((x1 - x0) + (y1 - y0)): return glob
    z = sum(L * np.exp(1j * math.radians(a) * 4) for a, L in sel); return math.degrees(np.angle(z)) / 4

def rect_from_bbox(b, theta_deg):
    x0, y0, x1, y1 = b; W, H = x1 - x0, y1 - y0; t = math.radians(theta_deg); c, s = math.cos(t), abs(math.sin(t))
    d = c * c - s * s
    if abs(theta_deg) < 0.3 or d < 0.2: return None
    w, h = (c * W - s * H) / d, (c * H - s * W) / d
    if w <= 1 or h <= 1: return None
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; ct, st = math.cos(t), math.sin(t)
    return [(cx + ct * dx - st * dy, cy + st * dx + ct * dy) for dx, dy in ((-w/2, -h/2), (w/2, -h/2), (w/2, h/2), (-w/2, h/2))]

def bb_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.

def convert(points, info):
    """returns (new_points, kind) with kind in {'quad', 'rot', 'box'}"""
    segs, comps, glob = info
    a = np.asarray(points, float); b = (a[:, 0].min(), a[:, 1].min(), a[:, 0].max(), a[:, 1].max()); B = box(*b)
    if B.area <= 0: return points, 'box'
    best = max(comps, key=lambda c: bb_iou(b, c[0]), default=None)
    if best is not None and best[1] is not None and bb_iou(b, best[0]) >= 0.95:
        g = Polygon(best[1])
        if g.is_valid and g.area > 0 and g.intersection(B).area / g.union(B).area >= 0.8:
            return [[round(float(x), 1), round(float(y), 1)] for x, y in best[1]], 'quad'
    r = rect_from_bbox(b, local_angle(b, segs, glob))
    if r is not None:
        g = Polygon(r)
        if g.is_valid and 0.7 <= g.area / B.area <= 1.0:
            return [[round(x, 1), round(y, 1)] for x, y in r], 'rot'
    return points, 'box'
