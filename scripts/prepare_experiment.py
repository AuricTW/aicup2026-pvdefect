"""Freeze grouped splits and derive YOLO labels without modifying official data.

Run from the project root: python -m scripts.prepare_experiment
Grouping is conservative and heuristic, not proof of scene identity.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
from pvdefect.geometry import POLICY, polygon_from_points

MOD_CLASSES = {"EO": ["solar_panel", "crack"], "IR": ["solar_panel", "hotspot"]}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n")
    temporary.replace(path)


def make_groups(stems, similarity):
    parent = {s: s for s in stems}
    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s
    for mod in similarity["modalities"].values():
        for p in mod["pairs"]:
            a, b = Path(p["a"]).stem, Path(p["b"]).stem
            parent[find(b)] = find(a)
    groups = defaultdict(list)
    for s in stems:
        groups[find(s)].append(s)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def split_groups(groups, counts, seed=20260929):
    # Optimize only sample and annotation counts; never model scores or image content.
    features = np.array([sum((counts[s] for s in g), start=np.zeros(7)) for g in groups])
    target = np.array([.64, .16, .20])[:, None] * features.sum(axis=0)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(15000):
        assign = rng.choice(3, len(groups), p=[.64, .16, .20])
        sums = np.array([features[assign == i].sum(axis=0) for i in range(3)])
        loss = float(np.mean(((sums - target) / np.maximum(target, 1)) ** 2))
        if best is None or loss < best[0]:
            best = loss, assign.copy()
    return {name: sorted(s for i, g in enumerate(groups) if best[1][i] == j for s in g)
            for j, name in enumerate(["train", "val", "lockbox"])}, best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/official/9_16_train_set"))
    ap.add_argument("--out", type=Path, default=Path("data/derived/grouped_v1"))
    ap.add_argument("--split", type=Path, default=Path("artifacts/split_grouped_v1.json"))
    args = ap.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    sim_path = Path("artifacts/similarity_audit.json")
    sim = json.loads(sim_path.read_text(encoding="utf8"))
    stems = sorted(p.stem for p in (root / "train/EO/label").glob("*.json"))
    assert stems == sorted(p.stem for p in (root / "train/IR/label").glob("*.json"))
    annotations, features, source_hashes = {}, {}, {}
    for s in stems:
        counts = [1]
        for m, labels in MOD_CLASSES.items():
            p = root / "train" / m / "label" / (s + ".json")
            a = json.loads(p.read_text(encoding="utf8"))
            annotations[m, s] = a
            source_hashes[f"{m}/{s}.json"] = digest(p)
            c = Counter(t["label"] for t in a["shapes"])
            assert set(c) <= set(labels), (m, s, c)
            counts.extend([c[labels[1]], int(c[labels[1]] > 0), c[labels[0]]])
        features[s] = np.array(counts, dtype=float)
    source_digest = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    groups = make_groups(stems, sim)
    if args.split.exists():
        split = json.loads(args.split.read_text(encoding="utf8"))
        assert split["annotation_manifest_sha256"] == source_digest, "Official annotations changed"
        assert split["similarity_sha256"] == digest(sim_path), "Similarity audit changed"
        partitions = split["partitions"]
    else:
        partitions, objective = split_groups(groups, features)
        split = {"version": "grouped_v1", "seed": 20260929,
                 "method": "same stem EO/IR + connected components of within-modality pHash<=4; stratify counts only",
                 "caveat": "Conservative heuristic groups; unidentified similar scenes may remain. Not random image CV.",
                 "annotation_manifest_sha256": source_digest, "similarity_sha256": digest(sim_path),
                 "target_ratios": [.64, .16, .20], "stratification_objective": objective,
                 "partitions": partitions, "groups": {g[0]: g for g in groups}}
    membership = {s: k for k, ss in partitions.items() for s in ss}
    assert len(membership) == len(stems) == sum(map(len, partitions.values()))
    assert set(membership) == set(stems)
    assert all(len({membership[s] for s in g}) == 1 for g in groups)
    split["statistics"] = {k: {"stems": len(ss), "images": 2 * len(ss),
        "groups": sum(g[0] in ss for g in groups), "EO": {}, "IR": {}} for k, ss in partitions.items()}
    repairs, reason_bank = [], {}
    for m, labels in MOD_CLASSES.items():
        target = out / m
        for d in ["images", "labels"]:
            (target / d).mkdir(parents=True, exist_ok=True)
        reasons = Counter()
        for s in stems:
            a = annotations[m, s]
            w, h = a["imageWidth"], a["imageHeight"]
            lines = []
            for i, shape in enumerate(a["shapes"]):
                poly, changes = polygon_from_points(shape["points"], w, h)
                pts = list(poly.exterior.coords)[:-1]
                if changes:
                    repairs.append({"modality": m, "stem": s, "shape_index": i, "label": shape["label"],
                                    "changes": changes, "original": shape["points"], "derived": pts})
                coords = np.array(pts) / [w, h]
                assert np.isfinite(coords).all() and (coords >= 0).all() and (coords <= 1).all()
                lines.append(str(labels.index(shape["label"])) + " " + " ".join(f"{v:.8f}" for v in coords.ravel()))
                if membership[s] == "train" and shape["label"] != "solar_panel":
                    reason = shape.get("reason", "")
                    assert isinstance(reason, str) and reason.strip()
                    reasons[reason.strip()] += 1
            (target / "labels" / (s + ".txt")).write_text("\n".join(lines) + "\n", encoding="utf8")
            dest = target / "images" / (s + ".jpg")
            src = root / "train" / m / "image" / (s + ".jpg")
            if not dest.exists():
                # Hardlinks retain the derived path for Ultralytics image -> label lookup.
                try:
                    os.link(src, dest)
                except OSError:
                    shutil.copy2(src, dest)
        for k, ss in partitions.items():
            (target / (k + ".txt")).write_text("\n".join(str(target / "images" / (s + ".jpg")) for s in ss) + "\n", encoding="utf8")
            c = Counter(sh["label"] for s in ss for sh in annotations[m, s]["shapes"])
            split["statistics"][k][m] = {"regions": dict(c), "defect_images": sum(any(sh["label"] != "solar_panel" for sh in annotations[m,s]["shapes"]) for s in ss)}
        # JSON is valid YAML and avoids machine-specific YAML serialization differences.
        cfg = {"path": str(target), "train": "train.txt", "val": "val.txt", "names": dict(enumerate(labels))}
        dump(target / "dataset.yaml", cfg)
        for k, n in [("train", 12), ("val", 6)]:
            ss = partitions[k]
            pos = [s for s in ss if any(sh["label"] != "solar_panel" for sh in annotations[m, s]["shapes"])]
            normal = [s for s in ss if s not in pos]
            smoke = sorted(pos[:n//2] + normal[:n//2])
            (target / ("smoke_" + k + ".txt")).write_text("\n".join(str(target / "images" / (s + ".jpg")) for s in smoke) + "\n", encoding="utf8")
        dump(target / "smoke.yaml", {**cfg, "train": "smoke_train.txt", "val": "smoke_val.txt"})
        reason_bank[labels[1]] = {"default": reasons.most_common(1)[0][0], "counts": dict(reasons.most_common()), "training_regions": sum(reasons.values())}
    dump(args.split, split)
    dump(out / "geometry_repairs.json", {"policy": POLICY, "count": len(repairs), "repairs": repairs})
    dump(out / "reason_bank.json", {"source": "train partition only; class-modal sentence baseline, not visual reasoning", "split_sha256": digest(args.split), "classes": reason_bank})
    dump(out / "manifest.json", {"source": str(root), "split_sha256": digest(args.split), "geometry_policy": POLICY,
                                 "repaired_shapes": len(repairs), "annotation_manifest_sha256": source_digest,
                                 "class_mapping": MOD_CLASSES, "statistics": split["statistics"]})
    print(json.dumps({"split": str(args.split), "groups": len(groups), "largest_group": max(map(len, groups)),
                      "statistics": split["statistics"], "repaired_shapes": len(repairs)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
