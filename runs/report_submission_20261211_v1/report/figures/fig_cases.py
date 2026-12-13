# Case figures for report section 6 (figures 3 and 4) and the facts quoted in table 7.
# Success cases: final submission (#65) on test images. Failure cases (a)(b): official-baseline outputs that Public scores showed to be
# false (removed in the final file); failure case (c): the final dense-hotspot rule on a train G02 frame, compared with the train label.
# Red = system output (defect), cyan = system output (solar_panel), green = train label (hotspot).
import json, os, sys, pickle, collections, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon
sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent; P = HERE.parents[3]; W = P / 'runs/claude_breakthrough_analysis_20261117_v1'
TE = P / 'data/official/9_30_release/9_30_test_set'; TR = P / 'data/official/9_16_train_set/train/IR'
L = lambda f: json.load(open(W / f, encoding='utf-8'))
FIN = L('g_review_1201/DRAFT_FINAL_v1_submission.json')       # #65 final (Public 0.879964)
VAG = L('V_A_geom_submission.json')                           # #20, still has the 12 pseudo-colour-scene EO cracks
M42 = L('Z_yoloEOt02_mvFuse_submission.json')                 # #42, still has the 88 gray small-scene hotspots
FONT = ImageFont.truetype(os.environ.get('PV_FONT', 'C:/Windows/Fonts/arial.ttf'), 44)   # label font; PV_FONT for other systems
RED, CYAN, GREEN = (255, 40, 40), (0, 230, 255), (60, 255, 60)
facts = {}

def quad(p):
    a = np.asarray(p, float)
    if len(a) == 2: (x0, y0), (x1, y1) = a; a = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return a

def tile(img, objs, box, scale, hi_color=None, solar=True, extra=()):
    """Crop img to box (x0, y0, x1, y1), upscale, draw objs (dicts with label/points) and extra [(points, color, width)]."""
    x0, y0, x1, y1 = box
    t = img.crop(box).resize((int((x1 - x0) * scale), int((y1 - y0) * scale)), Image.LANCZOS)
    d = ImageDraw.Draw(t)
    def poly(pts, c, w):
        q = [((x - x0) * scale, (y - y0) * scale) for x, y in quad(pts)]
        d.polygon(q, outline=c, width=w)
    for o in objs:
        if o['label'] == 'solar_panel':
            if solar: poly(o['points'], CYAN, 1)
        else: poly(o['points'], RED, 4)
    for pts, c, w in extra: poly(pts, c, w)
    return t

def label(t, s): return (t, s)   # the label is drawn after the tile is scaled into the grid, so all labels share one size

def draw_label(t, s):
    d = ImageDraw.Draw(t); x0, y0, x1, y1 = d.textbbox((0, 0), s, font=FONT)
    d.rectangle((0, 0, x1 + 16, y1 + 12), fill=(0, 0, 0)); d.text((8, 4), s, fill=(255, 255, 255), font=FONT); return t

def fit_h(t, h):
    return t.resize((int(t.width * h / t.height), h), Image.LANCZOS)

def grid(rows, gap=14, width=1800):
    """rows: list of lists of tiles; each row is scaled to the common width."""
    out = []
    for r in rows:
        h = 600; labs = [x[1] for x in r]; r = [fit_h(x[0], h) for x in r]; w = sum(t.width for t in r) + gap * (len(r) - 1)
        s = (width - gap * (len(r) - 1)) / (w - gap * (len(r) - 1)); r = [t.resize((int(t.width * s), int(t.height * s)), Image.LANCZOS) for t in r]
        out.append([draw_label(t, l) for t, l in zip(r, labs)])
    H = sum(max(t.height for t in r) for r in out) + gap * (len(out) - 1)
    c = Image.new('RGB', (width, H), (255, 255, 255)); y = 0
    for r in out:
        x = 0
        for t in r: c.paste(t, (x, y)); x += t.width + gap
        y += max(t.height for t in r) + gap
    return c

def around(pts, img, k, aspect=None):
    a = quad(pts); cx, cy = a.mean(0); w, h = np.ptp(a[:, 0]), np.ptp(a[:, 1]); hw, hh = w * k / 2, h * k / 2
    if aspect: hw = max(hw, hh * aspect); hh = hw / aspect
    x0, y0 = max(0, cx - hw), max(0, cy - hh); x1, y1 = min(img.width, cx + hw), min(img.height, cy + hh)
    return tuple(int(round(v)) for v in (x0, y0, x1, y1))

def test_img(name, mod): return Image.open(TE / f'test/{mod}/image/{name}.jpg').convert('RGB')
def key(name, mod): return f'test/{mod}/image/{name}.jpg'
def defects(sub, name, mod): return [(i, o) for i, o in enumerate(sub[key(name, mod)]) if o['label'] != 'solar_panel']

# ---------------- figure 3: success cases (final submission) ----------------
# (a) crack multi-view propagation: source view test_031 (crack from PRB-FPN) and propagated view test_471 (template NCC 0.9076)
src, dst = test_img('test_031', 'EO'), test_img('test_471', 'EO')
(js, cs), = defects(FIN, 'test_031', 'EO'); (jd, cd), = defects(FIN, 'test_471', 'EO')
a1 = label(tile(src, FIN[key('test_031', 'EO')], around(cs['points'], src, 3.2, 1.4), 1.6), '(a) test_031 EO')
a2 = label(tile(dst, FIN[key('test_471', 'EO')], around(cd['points'], dst, 3.2, 1.4), 1.6), 'test_471 EO')
facts['S_a'] = dict(src=[js, cs['reason']], dst=[jd, cd['reason']])
# (b) pseudo-colour IR with square marker modules: test_011, left module group
im = test_img('test_011', 'IR'); hs = defects(FIN, 'test_011', 'IR')
b = label(tile(im, FIN[key('test_011', 'IR')], (95, 20, 270, 290), 2.6), '(b) test_011 IR')
facts['S_b'] = dict(n_hot=len(hs), reasons=sorted({o['reason'] for _, o in hs}), boxes=[np.round(quad(o['points']).mean(0)).tolist() for _, o in hs])
# (c) stripe-type hotspot in a gray small-scene frame: test_136 (in Public by the weighted counter upload)
im = test_img('test_136', 'IR'); hs = defects(FIN, 'test_136', 'IR')
c = label(tile(im, FIN[key('test_136', 'IR')], (0, 0, im.width, im.height), 1.2), '(c) test_136 IR')
facts['S_c'] = dict(n_hot=len(hs), reasons=[o['reason'] for _, o in hs])
grid([[a1, a2], [b, c]]).save(HERE / 'fig3_success.jpg', quality=90)

# ---------------- figure 4: failure cases ----------------
# (a) PRB-FPN crack on a tree-shadowed EO module in a pseudo-colour scene: test_096 (#20 output; removed in the final file)
im = test_img('test_096', 'EO'); (ja, oa), = defects(VAG, 'test_096', 'EO')
fa = label(tile(im, VAG[key('test_096', 'EO')], (300, 150, 960, 580), 1.6), '(a) test_096 EO')   # module group left of the crack box, with the shadow
facts['F_a'] = dict(idx=ja, reason=oa['reason'], final_label=FIN[key('test_096', 'EO')][ja]['label'])
# (b) baseline hotspot on the left-edge module of a gray small scene: test_027 IR (#42 output; removed in the final file)
im = test_img('test_027', 'IR'); hb = [(i, o) for i, o in defects(M42, 'test_027', 'IR') if o['label'] == 'hotspot']
fb = label(tile(im, M42[key('test_027', 'IR')], (40, 250, 380, 512), 2.0), '(b) test_027 IR')
facts['F_b'] = dict(hot=[[i, o['reason'], FIN[key('test_027', 'IR')][i]['label']] for i, o in hb])
# (c) dense-frame rule on train G02: labelled hotspot missed (far view, small modules). Rule = report section 2-6 (1)-(3).
c11 = pickle.load(open(W / 'f11_cache.pkl', 'rb')); D, links, G = c11['D'], c11['links'], c11['G']
hits = {s: sum(t >= 40 for t in v['th']) for s, v in D.items()}
nb = collections.defaultdict(set)
for u, v in links: nb[u].add(v); nb[v].add(u)
def p12(m): s, j = m.split(':'); return D[s]['th'][int(j)] >= 40 and hits[s] <= 2
def rule(m): return p12(m) and (not nb[m] or sum(p12(x) for x in nb[m]) / len(nb[m]) >= 0.25)
st = collections.Counter(); area = collections.defaultdict(list)
for s, v in D.items():
    sh = [x for x in json.load(open(TR / 'label' / f'{s}.json', encoding='utf-8'))['shapes'] if x['label'] in ('solar_panel', 'hotspot')]
    for j, l in enumerate(v['lab']):
        y, p = l == 'hotspot', rule(f'{s}:{j}'); st[('tp' if y and p else 'fp' if p else 'fn' if y else 'tn')] += 1
        if y: area['tp' if p else 'fn'].append(Polygon(quad(sh[j]['points'])).area)
tp, fp, fn = st['tp'], st['fp'], st['fn']
facts['F_c_rule'] = dict(tp=tp, fp=fp, fn=fn, f1=round(2 * tp / (2 * tp + fp + fn), 4),
                         median_area_tp=round(float(np.median(area['tp'])), 1), median_area_fn=round(float(np.median(area['fn'])), 1),
                         fn_area_lt_600=int(sum(a < 600 for a in area['fn'])), tp_area_lt_600=int(sum(a < 600 for a in area['tp'])))
s, j = 'train_0063', 56
im = Image.open(TR / 'image' / f'{s}.jpg').convert('RGB'); sh = [x for x in json.load(open(TR / 'label' / f'{s}.json', encoding='utf-8'))['shapes'] if x['label'] in ('solar_panel', 'hotspot')]
assert sh[j]['label'] == 'hotspot' and not rule(f'{s}:{j}')
pred = [dict(label='solar_panel', points=x['points']) for x in sh]   # rule output: every module stays solar_panel
fc1 = label(tile(im, pred, (150, 170, 490, 320), 2.0, extra=[(sh[j]['points'], GREEN, 3)]), '(c) train_0063 IR')
fc2 = label(tile(im, [], around(sh[j]['points'], im, 3.0, 1.4), 9.0, extra=[(sh[j]['points'], GREEN, 3)]), 'zoom')
q = quad(sh[j]['points']); facts['F_c'] = dict(frame=s, module=j, th995=round(D[s]['th'][j], 1), w=round(float(np.ptp(q[:, 0])), 1), h=round(float(np.ptp(q[:, 1])), 1),
                                                gt_reason=sh[j].get('description') or sh[j].get('reason'), partners=len(nb[f'{s}:{j}']),
                                                partners_pass=sum(p12(x) for x in nb[f'{s}:{j}']), frame_hits=hits[s])
grid([[fa, fb], [fc1, fc2]]).save(HERE / 'fig4_failure.jpg', quality=90)
json.dump(facts, open(HERE / 'fig_cases_facts.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print(json.dumps(facts, ensure_ascii=False, indent=1))
