"""11/22 4090 track, data prep: labelme polygons -> Ultralytics YOLO-seg datasets (EO and IR separately), group-aware split.
Classes: 0 solar_panel, 1 hotspot (IR only), 2 crack (EO only).  Fold 'f0': validation = G01 + G02 (EO crack G01, IR hotspot G02),
train = all other groups; 'all': train on everything (val = same G01+G02 list, only for monitoring).
Images are hard-linked into yolo_data/<mod>/images/ (no extra disk on NTFS/ext4; on the VM use real copies on the SSD). Writes yolo_data/<mod>/{labels/*.txt, f0_train.txt, f0_val.txt, all_train.txt, <mod>_f0.yaml, <mod>_all.yaml}."""
import json, csv, glob, sys, os
from pathlib import Path
HERE = Path(__file__).resolve().parent; P = HERE.parents[1]
TR = P / 'data/official/9_16_train_set/train'
GRP = {r['frame_id']: r['group'] for r in csv.DictReader(open(P / 'runs/official_update_review_20261023_v1/SolarDefectDataset_supplement/SolarDefectDataset_supplement/train_groups.csv', encoding='utf-8'))}
CID = {'solar_panel': 0, 'hotspot': 1, 'crack': 2}
VAL = {'G01', 'G02'}
OUT = HERE / 'yolo_data'
for mod in ('EO', 'IR'):
    lab = OUT / mod / 'labels'; lab.mkdir(parents=True, exist_ok=True); tr, va, al = [], [], []
    for f in sorted(glob.glob(str(TR / mod / 'label/*.json'))):
        L = json.load(open(f, encoding='utf-8')); W, H = L['imageWidth'], L['imageHeight']; st = Path(f).stem
        lines = []
        for s in L['shapes']:
            if s['label'] not in CID or len(s['points']) < 3: continue
            lines.append(' '.join([str(CID[s['label']])] + [f'{min(max(x / W, 0), 1):.6f} {min(max(y / H, 0), 1):.6f}' for x, y in s['points']]))
        src = (TR / mod / 'image' / f'{st}.jpg').resolve(); (OUT / mod / 'images').mkdir(exist_ok=True); img = OUT / mod / 'images' / f'{st}.jpg'
        if not img.exists(): os.link(src, img)
        img = f'./images/{st}.jpg'
        (lab / f'{st}.txt').write_text('\n'.join(lines), encoding='utf-8')
        al.append(img); (va if GRP.get(st) in VAL else tr).append(img)
    for n, lst in (('f0_train', tr), ('f0_val', va), ('all_train', al)): (OUT / mod / f'{n}.txt').write_text('\n'.join(lst), encoding='utf-8')
    for fold, trn in (('f0', 'f0_train'), ('all', 'all_train')):
        (OUT / mod / f'{mod}_{fold}.yaml').write_text(f"path: {(OUT / mod).as_posix()}\ntrain: {trn}.txt\nval: f0_val.txt\nnames:\n  0: solar_panel\n  1: hotspot\n  2: crack\n", encoding='utf-8')
    print(mod, 'train', len(tr), 'val', len(va), 'all', len(al))

