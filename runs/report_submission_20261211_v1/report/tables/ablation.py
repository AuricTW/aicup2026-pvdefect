# Ablation table for report section 6 (table 6): Public scores of every adopted upload, in order.
# Sources: official_<name>.json receipts in the research dir (full-precision tooltip totals and 5-decimal metrics);
# uploads 8/9/11 only exist in docs/EXPERIMENT_LEDGER.md section 3 (4-decimal metrics, 7-decimal totals).
import json, sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')
W = Path(__file__).resolve().parents[3] / 'claude_breakthrough_analysis_20261117_v1'
LEDGER = {8: (0.6296479, 0.8595, 0.2047, 0.4999, 0.8889), 9: (0.6303311, 0.8595, 0.2076, 0.4999, 0.8889),
          11: (0.6385837, 0.8261, 0.2871, 0.4999, 0.8876)}   # total, TEXT, hotspot, crack, solar
OFF = {16: 'A', 20: 'A_geom', 23: 'V_AG_noColor', 24: 'V_AGN_reasonU', 27: 'Z_Ymid1138p', 28: 'Z_arc1138p', 29: 'Z_arcq997_1138p',
       31: 'Z_arcq995_1138p', 32: 'Z_arcq995_1000p', 33: 'Z_arcq995_850p', 36: 'Z_q995K850_g40gate2', 37: 'Z_q995K850_g40_denseNoRotLowOv',
       38: 'Z_q995K850_g40_yoloDense37', 39: 'Z_q995K850_g40_yoloDense37_yoloSmall40', 40: 'Z_q995K850_g40_yoloDS_yoloEO53',
       41: 'Z_q995K850_g40_yoloDS_yoloEOt02', 42: 'Z_yoloEOt02_mvFuse', 49: 'U2B_grayRm_crack4', 50: 'U3_yoloPseudo12_on_U2B',
       52: 'P1_denseV4', 54: 'R2_ring2t18_on_ring123', 57: 'S1_snapIR_on_R2', 60: 'STRIPE5_clean_on_S1', 62: 'EOSNAP_on_STRIPE5', 65: 'FINAL_v1'}
TOOLTIP = {24: 0.744216104679619}   # ledger 11/21 correction: receipt total was back-computed from rounded metrics
def score(n):
    if n in LEDGER: return dict(zip(('total', 'text', 'hot', 'crack', 'solar'), LEDGER[n]))
    c = json.load(open(W / f'official_{OFF[n]}.json', encoding='utf-8'))['candidate']
    if n == 24:   # receipt records crack/hotspot as unchanged from upload 23 (F1_TIoU and solar identical)
        p = score(23); c = dict(c, TIoU_crack=p['crack'], TIoU_hotspot=p['hot'])
    return dict(total=TOOLTIP.get(n, c.get('total', c.get('total_derived'))), text=c.get('F1_TEXT', c.get('F1_TEXT_derived')),
                hot=c['TIoU_hotspot'], crack=c['TIoU_crack'], solar=c['TIoU_solar_panel'])
# (uploads, change text, section-3 reference); Public-unchanged rows only affect Private
ROWS = [([8], '官方 baseline', '—'), ([9], '熱點遮罩幾何', '二'), ([11], 'DINOv2 熱點分類器', '二'),
        ([16], '偽彩色熱點初版規則與微裂句', '三、六'), ([20], '四邊形幾何', '五'), ([23], '偽彩色場景 EO crack 移除', '四'),
        ([24], '偽彩色熱點全部改微裂句', '六'), ([27], '色帶曲線的亮度讀值', '三'), ([28], '弧長刻度', '三'),
        ([29], '峰值分位數 99.7', '三'), ([31], '峰值分位數 99.5', '三'), ([32], '選取數 K 改為 1,000', '三'), ([33], '選取數 K 改為 850', '三'),
        ([36, 37, 38], '灰階密集：熱點規則、低重疊畫面改回軸對齊框、37 張 YOLO 幾何', '四、五'),
        ([39], '灰階小場景 40 張 YOLO 幾何', '五'), ([40], 'EO 53 張 YOLO 幾何', '五'), ([41], 'EO 門檻放寬到 0.02（185 張）', '五'),
        ([42], '多視角融合', '三'), ([49], 'crack 多視角與格位補標；灰階小場景熱點移除', '四'), ([50], '偽彩色 12 張 YOLO 幾何', '五'),
        ([52], '灰階密集熱點的夥伴確認', '四'), ([54], '方框記號', '三'), ([57], 'IR 貼齊前景', '五'), ([60], '條帶型熱點補標', '四'),
        ([62], 'EO 貼齊前景', '五'), ([65], '排名尾段移除、32 模組場景 crack 改句、灰階密集 26 張貼齊前景', '三、五、六')]
R = lambda x, n: str(Decimal(repr(x)).quantize(Decimal(1).scaleb(-n), ROUND_HALF_UP))   # half-up on the displayed decimal value
out, prev = [], None
for i, (ups, text, ref) in enumerate(ROWS, 1):
    s = score(ups[-1]); sh = [score(u) for u in ups]
    if len(ups) > 1: assert all(abs(x['total'] - s['total']) < 1e-9 for x in sh)
    d = None if prev is None else s['total'] - prev['total']
    out.append(dict(i=i, uploads=ups, text=text, ref=ref, hot=R(s['hot'], 4), crack=R(s['crack'], 4), solar=R(s['solar'], 4),
                    textf1=R(s['text'], 4), total=R(s['total'], 6), delta=None if d is None else round(d, 7)))
    prev = s
for r in out: print(r['i'], r['uploads'], r['text'], r['ref'], r['hot'], r['crack'], r['solar'], r['textf1'], r['total'], r['delta'])
tot = score(65)['total'] - score(8)['total']; print('total gain', round(tot, 7))
json.dump(out, open(Path(__file__).with_suffix('.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
