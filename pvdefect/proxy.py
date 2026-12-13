"""Local polygon F1 proxy. This does NOT implement the unreleased official TIoU."""
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment
from pvdefect.geometry import polygon_from_points, polygon_iou


def match_count(ious, threshold):
    ious = np.asarray(ious)
    if not ious.size:
        return 0
    # Maximize eligible match count first, IoU second. Plain max-IoU can lose TPs.
    n = min(ious.shape)
    reward = (ious >= threshold) * (n + 1) + ious
    rows, cols = linear_sum_assignment(-reward)
    return int((ious[rows, cols] >= threshold).sum())


def summarize(tp, fp, fn):
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}


def prepare_pairs(predictions, targets, label):
    records = []
    for key, gt in targets.items():
        pr = [p for p in predictions.get(key, []) if p["label"] == label]
        gs = [g for g in gt if g["label"] == label]
        pg = [polygon_from_points(p["points"])[0] for p in pr]
        gg = [polygon_from_points(g["points"])[0] for g in gs]
        ious = np.zeros((len(pr), len(gs)), dtype=float)
        for i, p in enumerate(pg):
            for j, g in enumerate(gg):
                ious[i, j] = polygon_iou(p, g)
        records.append({"key": key, "scores": np.array([p["confidence"] for p in pr]), "ious": ious})
    unknown = set(predictions) - set(targets)
    if unknown:
        raise ValueError(f"Unknown prediction keys: {list(unknown)[:3]}")
    return records


def score_records(records, confidence, iou):
    counts = Counter()
    for r in records:
        mat = r["ious"][r["scores"] >= confidence]
        tp = match_count(mat, iou)
        counts.update(tp=tp, fp=mat.shape[0] - tp, fn=mat.shape[1] - tp)
    return summarize(counts["tp"], counts["fp"], counts["fn"])
