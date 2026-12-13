"""Local reconstruction of the published 2026-10-23 kit, sections 3, 5, 6, 7.

This is not the organizer's evaluator source. Hidden root-cause groups and
references must never be inferred from test predictions or claimed reproduced.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import shapely
from shapely.geometry import GeometryCollection, Polygon, box
from shapely.ops import unary_union

CLASSES = ("solar_panel", "hotspot", "crack")
ANOMALIES = ("hotspot", "crack")
POLICY = "kit section 3.1: two-point box; ordered polygon; invalid.buffer(0); no clipping or convex hull"


def polygon(points):
    """Return the polygon the kit describes and an audit status; never clip."""
    a = np.asarray(points, dtype=float)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Malformed points")
    if len(a) == 2:
        lo, hi = a.min(axis=0), a.max(axis=0)
        p = box(lo[0], lo[1], hi[0], hi[1])
    else:
        p = Polygon(a)
    repaired = not p.is_valid
    if repaired:
        p = p.buffer(0)
    if p.is_empty or p.area <= 0 or not p.is_valid:
        return GeometryCollection(), "invalid_zero_area"
    return p, "buffer0" if repaired else "unchanged"


def overlap(pred_geoms, gt_geoms):
    inter = np.zeros((len(pred_geoms), len(gt_geoms)), dtype=np.float64)
    pa = np.array([p.area for p in pred_geoms], dtype=np.float64)
    ga = np.array([g.area for g in gt_geoms], dtype=np.float64)
    if len(pred_geoms) and len(gt_geoms):
        pp = np.asarray(pred_geoms, dtype=object)[:, None]
        gg = np.asarray(gt_geoms, dtype=object)[None, :]
        inter = np.asarray(shapely.area(shapely.intersection(pp, gg)), dtype=np.float64)
    union = pa[:, None] + ga[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return inter, iou, pa, ga


def greedy_pairs(iou, threshold=0.5):
    """Indices are prediction, GT; ties are GT order then prediction order."""
    pp, gg = np.nonzero(iou >= threshold)
    candidates = sorted(zip(pp.tolist(), gg.tolist()),
                        key=lambda ij: (-float(iou[ij]), ij[1], ij[0]))
    used_p, used_g, result = set(), set(), []
    for p, g in candidates:
        if p not in used_p and g not in used_g:
            result.append((p, g))
            used_p.add(p)
            used_g.add(g)
    return result


def score_class(pg, gg, inter=None, iou=None):
    """Kit section 5: max-intersection association and duplicate suppression."""
    if inter is None or iou is None:
        inter, iou, pa, ga = overlap(pg, gg)
    else:
        pa = np.array([p.area for p in pg], float)
        ga = np.array([g.area for g in gg], float)
    recall = np.zeros(len(gg), float)
    precision = np.zeros(len(pg), float)
    associated_gt = np.full(len(pg), -1, int)
    duplicates = []
    if len(pg) and len(gg):
        best_p = np.argmax(inter, axis=0)
        for g, p in enumerate(best_p):
            if inter[p, g] > 0 and ga[g] > 0:
                recall[g] = iou[p, g] * inter[p, g] / ga[g]
        associated = defaultdict(list)
        for p in range(len(pg)):
            g = int(np.argmax(inter[p]))
            if inter[p, g] <= 0 or pa[p] <= 0:
                continue
            associated_gt[p] = g
            other = [gg[j] for j in np.flatnonzero(inter[p] > 0) if j != g]
            outside_primary = (pg[p].intersection(unary_union(other)).difference(gg[g]).area
                               if other else 0.0)
            precision[p] = iou[p, g] * (1.0 - outside_primary / pa[p])
            associated[g].append(p)
        for ids in associated.values():
            winner = max(ids, key=lambda p: (precision[p], -p))
            for p in ids:
                if p != winner:
                    precision[p] = 0.0
                    duplicates.append(p)
    return dict(gt_count=len(gg), pred_count=len(pg),
                recall_sum=float(recall.sum()), precision_sum=float(precision.sum()),
                recall_credits=recall, precision_credits=precision,
                duplicate_indices=duplicates, associated_gt=associated_gt,
                pairs=greedy_pairs(iou))


def frame(pred, gt):
    pg = [polygon(o["points"])[0] for o in pred]
    gg = [polygon(o["points"])[0] for o in gt]
    inter, iou, pa, ga = overlap(pg, gg)
    classes, pairs = {}, []
    for label in CLASSES:
        pi = np.array([i for i, o in enumerate(pred) if o["label"] == label], int)
        gi = np.array([i for i, o in enumerate(gt) if o["label"] == label], int)
        c = score_class([pg[i] for i in pi], [gg[i] for i in gi],
                        inter[np.ix_(pi, gi)], iou[np.ix_(pi, gi)])
        classes[label] = {
            k: c[k] for k in ("gt_count", "pred_count", "recall_sum", "precision_sum")
        }
        classes[label]["duplicate_count"] = len(c["duplicate_indices"])
        classes[label]["hard_pairs_50"] = len(c["pairs"])
        classes[label]["hard_recall_75_count"] = len(greedy_pairs(iou[np.ix_(pi, gi)], .75))
        pairs.extend({"pred_index": int(pi[p]), "gt_index": int(gi[g]),
                      "label": label, "iou": float(iou[pi[p], gi[g]])}
                     for p, g in c["pairs"])
    return dict(classes=classes, pairs=pairs, iou=iou, intersection=inter,
                pred_area=pa, gt_area=ga, pred_geometries=pg, gt_geometries=gg)


def aggregate(frames):
    totals = {label: dict(gt_count=0, pred_count=0, recall_sum=0.0,
                         precision_sum=0.0, duplicate_count=0,
                         hard_pairs_50=0, hard_recall_75_count=0) for label in CLASSES}
    for f in frames:
        for label in CLASSES:
            for key in totals[label]:
                totals[label][key] += f["classes"][label][key]
    included = []
    for label, c in totals.items():
        r = c["recall_sum"] / c["gt_count"] if c["gt_count"] else 0.0
        p = c["precision_sum"] / c["pred_count"] if c["pred_count"] else 0.0
        c.update(recall=r, precision=p, F1=2*p*r/(p+r) if p+r > 0 else 0.0,
                 hard_recall_50=c["hard_pairs_50"]/c["gt_count"] if c["gt_count"] else None,
                 hard_precision_50=c["hard_pairs_50"]/c["pred_count"] if c["pred_count"] else None)
        if c["gt_count"] or c["pred_count"]:
            included.append(c["F1"])
    return dict(F1_TIoU_reconstruction=sum(included)/len(included) if included else 0.0,
                classes=totals, official_score=False)


def text_aggregate(all_categories, matched_scores):
    """Section 7.5 with caller-defined categories; do not guess hidden groups."""
    categories = sorted(set(all_categories))
    if not categories:
        return dict(raw=0.0, F1_TEXT=0.0, gate="no_anomaly_categories", means={})
    means = {k: (sum(matched_scores.get(k, []))/len(matched_scores[k])
                 if matched_scores.get(k) else None) for k in categories}
    missing = [k for k, mean in means.items() if mean is None]
    nonpositive = [k for k, mean in means.items() if mean is not None and mean <= 0]
    if missing:
        return dict(raw=0.0, F1_TEXT=0.0, gate="uncovered_category", means=means,
                    missing=missing, nonpositive=nonpositive)
    if nonpositive:
        return dict(raw=0.0, F1_TEXT=0.0, gate="nonpositive_category_mean", means=means,
                    missing=[], nonpositive=nonpositive)
    raw = len(categories)/sum(1.0/m for m in means.values())
    assert math.isfinite(raw)
    return dict(raw=raw, F1_TEXT=min(max((raw-.30)/.40, 0.0), 1.0),
                gate="raw_at_or_below_0.30" if raw <= .30 else "positive",
                means=means, missing=[], nonpositive=[])
