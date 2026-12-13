"""Find training-image similarity candidates, not ground-truth scene identities."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import dctn

root = Path("data/official/9_16_train_set")
out = Path("artifacts")
report = {"method": "64-bit pHash, excluding DC from median, within each modality",
          "threshold": 4, "warning": "Candidates need visual review; pHash similarity does not prove duplicate scenes.", "modalities": {}}
previews = []
for mod in ("EO", "IR"):
    paths = sorted((root / "train" / mod / "image").glob("*.jpg"))
    hashes = []
    for p in paths:
        with Image.open(p) as im:
            a = np.asarray(im.convert("L").resize((32, 32)), dtype=float)
        low = dctn(a, type=2, norm="ortho")[:8, :8].ravel()
        bits = low > np.median(low[1:])
        hashes.append(int.from_bytes(np.packbits(bits).tobytes(), "big"))
    pairs = []
    parent = list(range(len(paths)))
    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            dist = (hashes[i] ^ hashes[j]).bit_count()
            if dist <= 4:
                pairs.append({"a": paths[i].name, "b": paths[j].name, "distance": dist})
                parent[find(j)] = find(i)
    clusters = defaultdict(list)
    for i, p in enumerate(paths):
        clusters[find(i)].append(p.name)
    groups = sorted((v for v in clusters.values() if len(v) > 1), key=len, reverse=True)
    pairs.sort(key=lambda x: (x["distance"], x["a"], x["b"]))
    report["modalities"][mod] = {"candidate_pairs": len(pairs), "candidate_clusters": len(groups),
        "images_in_candidate_clusters": sum(map(len, groups)), "largest_clusters": groups[:10], "pairs": pairs}
    used = set()
    for pair in pairs:
        if pair["a"] in used or pair["b"] in used:
            continue
        used.update([pair["a"], pair["b"]])
        tile = Image.new("RGB", (1200, 390), "#151b23")
        for col, name in enumerate((pair["a"], pair["b"])):
            with Image.open(root / "train" / mod / "image" / name) as src:
                im = src.convert("RGB")
            im.thumbnail((585, 340))
            tile.paste(im, (col*600+(600-im.width)//2, 42+(340-im.height)//2))
            ImageDraw.Draw(tile).text((col*600+12, 14), f'{mod}/{name} | pHash distance={pair["distance"]}', fill="white")
        previews.append(tile)
        if len(used) >= 4:
            break
out.joinpath("similarity_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
if previews:
    sheet = Image.new("RGB", (1200, len(previews)*390))
    for i, im in enumerate(previews):
        sheet.paste(im, (0, i*390))
    sheet.save(out / "similarity_contact_sheet.jpg", quality=92)
print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in ["pairs", "largest_clusters"]}
                  for k, v in report["modalities"].items()}, indent=2))
