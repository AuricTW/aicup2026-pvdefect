"""Seal the finished inference and exporter controls; no model calls or uploads."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil

R = Path(__file__).resolve().parent
APP = Path('D:/PVBase26_20261025_v1/app')


def sha(p):
    return hashlib.file_digest(p.open('rb'), 'sha256').hexdigest()


def main():
    result = json.loads((R/'candidate_and_exporter_results.json').read_text(encoding='utf-8'))
    verified = json.loads((R/'final_verification.json').read_text(encoding='utf-8'))
    assert verified['all_passed']
    md5 = json.loads((R/'dataset_published_md5_comparison.json').read_text(encoding='utf-8'))
    assert all(x['exact_match'] for x in md5.values())
    freeze = R/'official_intermediates'
    freeze.mkdir(exist_ok=False)
    for name in ('detect', 'sft_data'):
        shutil.copytree(APP/'outputs'/name, freeze/name)
    shutil.copyfile(APP/'outputs/detections.json', freeze/'detections.json')
    shutil.copyfile(APP/'outputs/test_IR_gray/_source_ir_gray.txt', freeze/'_source_ir_gray.txt')
    converted = []
    for p in sorted((APP/'outputs/test_IR_gray').glob('*.jpg')):
        converted.append(dict(name=p.name, bytes=p.stat().st_size, sha256=sha(p)))
    assert len(converted) == 696
    (freeze/'converted_IR_images_manifest.json').write_text(json.dumps(converted, indent=2), encoding='utf-8')
    primary = R/'official_baseline_submission.json'
    assert sha(primary) == result['candidate_sha256']
    lines = [
        '官方附權重 baseline 重現與固定內容匯出對照：交付紀錄',
        '日期：2026-10-25（Asia/Taipei）', '',
        '可上傳候選：', str(primary),
        f'SHA-256：{result["candidate_sha256"]}',
        f'檔案大小：{primary.stat().st_size:,} bytes（6.46 MiB；格式上限 50 MiB）',
        '官方 make_submission.py --check + 官方 test_images.csv：exit 0，無警告。',
        '影像 1,392；物件 65,186：solar_panel 64,523、hotspot 611、crack 52。',
        '663 個異常物件均有非空白 reason。這些數量是模型預測，不是真實陽性數。', '',
        '與官方參考的比對：',
        f'官方公布 SHA-256：{result["official_published_sha256"]}',
        '本機 SHA 不同；教材總物件數為 65,185，本機多 1 個。',
        '附帶 val proxy：本機 group acc 0.887（118/133），教材參考 0.902；本機近似群組 recall 調和平均 0.000。',
        '這個 proxy 不使用官方隱藏成因參考描述／BERTScore，不是官方 F1_TEXT。',
        '尚未取得官方完整參考提交檔，因此無法逐物件、逐文字定位本機與官方參考的差異。',
        '本次完成相同原始碼、附權重與預設參數的執行，但未達官方參考檔逐位元一致。',
        'GPU、驅動、Python patch version 與官方參考環境不同；數值運算差異是可能原因，尚未被證實為唯一原因。',
        '沒有為了追求相同 SHA 刪改物件、修改文字、換模型、重訓或調門檻。', '',
        '執行環境與原始流程：',
        'Windows 11；NVIDIA GeForce RTX 4060 Laptop GPU 8GB；driver 592.00；Python 3.12.10。',
        'torch 2.11.0+cu128；torchvision 0.26.0+cu128；transformers 4.57.6。',
        '所有 requirements.txt 固定套件版本均核對吻合，pip check 通過；完整版本見 final_verification.json / pip_freeze.txt。',
        '獨立環境與執行目錄：D:\\PVBase26_20261025_v1；原有環境未升級。',
        '原始指令：python pipeline.py all --reason-model weights/qwen_reason',
        '偵測輸入 1280；候選 conf 0.05、NMS IoU 0.45；匯出 conf 各類 0.25；reason mode snap、batch 32、max_new_tokens 80，均為官方預設。',
        f'完整 pipeline 退出碼 0，耗時 {verified["official_pipeline_seconds"]:.1f} 秒；train-sft 明確略過，無新訓練權重。',
        '偵測模型：官方 PRB-FPN/YOLOv7 best.pt，SHA-256 5d714cefbd37fb8622945eb0833696a77713ee9d20e66cd533c51d22bcddd7b7。',
        '成因模型：官方已微調 Qwen2.5-0.5B-Instruct，model.safetensors SHA-256 1cf45c0014fa1af4528b741e179bdf185cdedd37f2d4992f1521f48c4267862c。',
        '來源：https://www.aicup.tw/ai-cup-2026-competition 的 aicup_tutorial code.zip。',
        '來源 ZIP SHA-256：22db24b7c5d74d97c9a8dce6b518bda32eabce7e6cb1035f08d12c66e26b8202。',
        '只在本機執行附權重；未使用商業模型服務、API key 或額外付費設備。', '',
        '資料與運算前置檢查：',
        '兩個原始競賽 ZIP 的 MD5 均與官方公告一致；由 ZIP 重新解壓，逐成員 CRC 驗證，未沿用可疑 VM 的工作檔。',
        '執行前後 5,576 個輸入檔 SHA 綁定吻合，123 個官方來源／權重成員 SHA 未改變。',
        'GPU 檢查包含 8 個 16 MiB 區塊的 CPU-CUDA 位元比對、整數與可精確表示浮點運算，及官方模型 1280 輸入有限值檢查。',
        '這是本次工作負載的有界檢查，不是完整硬體健康保證，也不代表先前有問題的 VM 已修復。', '',
        '固定內容匯出對照：',
        '先在既有訓練保留影像的凍結預測（422 張、10,997 個物件）對照，再在本次全部測試預測（1,392 張、65,186 個物件）對照。',
        '官方序列化使用 infer_submission.py 的原始 json.dump(sub, f, ensure_ascii=False)；另一側使用既有 pvdefect/submission_io.py compact_dump。',
        '兩側都不呼叫模型、NMS、幾何修復、四捨五入或文字選句。',
        '完整 JSON 內容、影像／物件／欄位順序、每個座標的數值與型別、類別及 reason，均通過嚴格一致性檢查；各側格式檢查均通過。',
        '兩種檔案 byte SHA 不同，因序列化空白與末尾換行不同；內容及各分項指紋相同。',
        '訓練保留資料此處只用於 I/O 控制；它不是新的獨立模型泛化驗證。TRAIN_VALIDATION_ONLY 檔案不可上傳。',
        '這項結果未發現這兩組固定內容的序列化遺失問題；它不能排除完整歷史預測管線的其他問題，也不能驗證伺服器端實作。', '',
        '建議的下一個平台測試：',
        '本候選值得以官方 baseline 對照身分上傳一次，觀察總分、三類 TIoU 與 F1_TEXT；本次尚未上傳。',
        '優先上傳根目錄的 official_baseline_submission.json，保留官方序列化原始 bytes；不需同時消耗名額上傳內容相同的 compact 版。',
        '官方頁面公告的 baseline 0.6523 尚未與本檔 SHA 綁定，不能預先保證此檔達到該分數。',
        '若分數低或文字仍為零，仍需區分辨識、區域配對、成因覆蓋及評分實作，不能單憑低分判定格式錯誤。',
        '沒有人工標註或修改測試答案；沒有新增訓練、調參、投稿、寄信或背景模型工作。', '',
        '證據索引：',
        'candidate_and_exporter_results.json：候選、SHA、數量及完整／幾何／類別／文字指紋。',
        'exporter_comparison/official_baseline_submission_checker.log：主要候選的官方格式檢查。',
        'final_verification.json：獨立逐值／型別／順序與來源綁定驗證。',
        'official_pipeline.log / pipeline_status.json：原始完整執行紀錄。',
        'official_intermediates/：原始候選框、後處理 detections、候選句／SFT 資料、IR 輸入與轉換雜湊。',
        'protocol.json / verified_dataset_manifest.json：執行前契約及原始資料綁定。',
        'SHA256SUMS.txt / delivery_manifest.json：交付檔案的雜湊。',
    ]
    (R/'delivery_zhTW.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    rows = []
    for p in sorted(R.rglob('*')):
        if p.is_file() and p.name != 'delivery_manifest.json':
            rows.append(dict(path=p.relative_to(R).as_posix(), bytes=p.stat().st_size, sha256=sha(p)))
    manifest = dict(sealed_utc=dt.datetime.now(dt.timezone.utc).isoformat(), primary_candidate=primary.name,
                    candidate_sha256=sha(primary), files=rows, no_upload=True)
    out = R/'delivery_manifest.json'
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print('DELIVERY_SEALED', len(rows), 'files;', 'primary', sha(primary), flush=True)
    print('manifest_SHA256', sha(out), flush=True)


if __name__ == '__main__':
    main()
