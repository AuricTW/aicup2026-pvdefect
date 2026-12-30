<p align="center"><a href="README.md"><img src=".github/assets/lang-zh-on.svg" alt="繁體中文"></a> <a href="README.en.md"><img src=".github/assets/lang-en-off.svg" alt="English"></a></p>

<h1 align="center">AI CUP 2026 秋季賽<br>太陽能板瑕疵檢測與根因分析競賽</h1>

<p align="center">
  <img src=".github/assets/badge-python.svg" alt="Python 3.12">
  <img src=".github/assets/badge-pytorch.svg" alt="PyTorch">
  <img src=".github/assets/badge-yolo.svg" alt="Ultralytics YOLO11">
  <a href="LICENSE"><img src=".github/assets/badge-license.svg" alt="MIT License"></a>
</p>

<p align="center">TEAM_11305 的程式碼：資料處理、模型訓練、推論、規則步驟，以及最終提交檔的重現檢查。</p>

## 內容

| 項目 | 值 |
|---|---|
| 競賽 | 結合少樣本學習、資料生成與多模態視覺語言模型（VLM）之太陽能板瑕疵檢測與根因分析比賽 |
| 報名人數／組數 | 790 人／514 組 |
| 隊伍 | TEAM_11305 |
| 最終提交檔 | `runs/claude_breakthrough_analysis_20261117_v1/g_review_1201/DRAFT_FINAL_v1_submission.json` |
| SHA-256 | `35cbfbc0d23102529e7e560ca0952bd2994a1e8618ce74d5b4a31a7c2a67d411` |

系統分五個模組，依序串接，前一個模組輸出的提交檔是下一個模組的輸入：

1. 官方 baseline：PRB-FPN 偵測器與 Qwen2.5-0.5B 成因句（主辦單位提供）。
2. IR 熱點的學習式修正：YOLO11m-seg 熱點遮罩模型、DINOv2 熱點分類器。
3. 依影像類型的規則：偽彩色 IR、灰階密集 IR、灰階小場景 IR、EO crack。
4. 框幾何修正：四邊形、YOLO11m-seg 分割幾何、貼齊前景。
5. 根因文字選句。

3–5 是 25 個依序執行的規則步驟，輸入為 2 的輸出，以及存下的模型輸出與影像特徵。

## 快速開始

**1. 取得程式碼與安裝環境**

```bash
git clone https://github.com/AuricTW/aicup2026-pvdefect.git
cd aicup2026-pvdefect
pip install -r environment/requirements_rules.txt
```

**2. 放入資料**：依第 4 節放入主辦單位的測試影像、evaluation kit 與 `train_groups.csv`，再取出 DJI 色盤：

```bash
python tools/fetch_dji_ironred.py <下載的 dji_thermal_cli-1.7.0-py3-none-any.whl>
```

**3. 重現最終提交檔**（L2，只需要 CPU，約 11 分鐘）：

```bash
python repro/run_chain.py
```

預期最後兩行見第 5 節。

**權重**只在從權重重算模型輸出（第 6 節）或從頭訓練（第 7 節）時需要，請到 [Releases v1.0](https://github.com/AuricTW/aicup2026-pvdefect/releases/tag/v1.0) 下載，檔案與放置位置見第 10 節。

## 1. 重現層級

| 層級 | 做法 | 指令 | 結果 | 時間 |
|---|---|---|---|---|
| L2 | 從 2 的輸出與存下的模型輸出，重跑 25 個規則步驟 | `python repro/run_chain.py` | 25 步的輸出與原檔 SHA-256 全部相同，最終檔逐位元組相同 | 約 11 分鐘（CPU） |
| L3 | 從權重重算模型輸出，再接 L2 | 見第 6 節 | YOLO 分割模型在不同 GPU 上重算時，最終檔只有 7 個 solar_panel 多邊形不同（IoU ≥ 0.97），其餘完全相同；模組 1、2 沒有重跑，以存下的輸出提供 | 見第 9 節 |
| L4 | 從頭訓練全部模型 | 見第 7 節 | 未重跑 | 見第 9 節 |

## 2. 目錄結構

```
README.md、README.en.md         本說明（繁體中文、英文）
repro/run_chain.py               L2：重跑 25 個規則步驟並比對 SHA-256
repro/expected_sha256.json       25 步輸出的 SHA-256（實際上傳或使用的檔案）
tools/fetch_dji_ironred.py       從 PyPI 的 dji_thermal_cli wheel 取出 DJI Iron Red 色盤
pvdefect/experiment_budget.py    磁碟配額檢查的替身（原專案用，對計算結果沒有影響）
runs/hotspot_calibration_submission_20261031_v1/submission.json
                                 模組 2 的輸出，L2 的起點
runs/claude_breakthrough_analysis_20261117_v1/
                                 模組 3–5 的程式（66 支）、規則步驟與場景分群讀取的 39 個存檔輸入、
                                 報告圖讀取的 1 個快取檔、報告表 7 讀取的 25 個官方分數紀錄
  b5_*.py b13_variants.py e*_build_*.py f*_build_*.py g_review_*/   規則步驟（25 步用到的 32 支程式見 repro/run_chain.py）
  e18_true_palette.py e47_pseudo_to_gray.py e115_ring_detect.py ...   由測試影像計算規則特徵
  f2_scene_embed.py f5_scenes.py                                     場景分群
  b2_train_features.py b4_logo_select.py                             合成偽彩色資料與初版規則的選定
  e43_yolo_data.py vm4090/                                           YOLO 分割模型的資料轉換、訓練與推論
  e59_*.py e69_eo_tau.py e78_*.py f31_snap.py g_review_1201/m1_*.py  報告表 6 的 train 驗證
runs/official_baseline_reproduction_20261025_v1/   模組 1：官方 baseline 的執行包裝、紀錄與輸出
runs/IR_mask_geometry_only_20261025_v1/            模組 2：熱點遮罩幾何的推論程式、紀錄與輸出
runs/hotspot_calibration_submission_20261031_v1/   模組 2：DINOv2 熱點分類器的推論程式、紀錄與輸出
runs/hotspot_thermal_init_20261030_v1/、runs/hotspot_calibration_candidate_20261031_v1/、其他 runs/hotspot_*/
                                                   DINOv2 熱點分類器的訓練程式與訓練資料表
scripts/、runs/leaderboard_20261008_g4_irROI_eoControl_v1/、runs/rebuild_*/、artifacts/、data/derived/grouped_v1/
                                                   熱點遮罩模型的資料切分、ROI 裁切與訓練
pvdefect/、configs/                                模組 1、2 共用的程式與路徑設定
runs/text_mode_check_20261212_v1/                  報告參之六的成因句實驗（第 11 節）
runs/report_submission_20261211_v1/report/         報告中表 2、表 7、表 8、圖 3、圖 4 與成因句來源統計的程式（第 12 節）
environment/                                       各模組的 Python 套件版本
```

所有程式保留原本的檔名與相對位置，因為每支程式都以自己所在的資料夾定位輸入，並只寫入該資料夾。檔名前綴（`a`、`b`、`e`、`f`、`g_review_*`）是撰寫時的批次，與功能無關。

研究目錄收錄產生最終提交檔與報告所需的程式：25 個規則步驟執行的 32 支程式、產生存檔輸入的程式、報告表 6 的 train 驗證程式，以及它們引用的模組。存檔輸入中，`e13_gray_ge60_tophat.json`、`e131_gray_hot_cats.json`、`e28_test_rules.npz`、`f1_catalog.json`、`f2_nn.json` 由研究時的一次性指令產生，沒有獨立的程式。

程式碼與原專案有兩處不同：研究目錄中原本寫死專案根目錄（`D:/SideProject/AI Cup/PVDefectVLM`）的 3 支程式，改為由檔案位置計算 `PROJECT_ROOT`；25 個官方分數紀錄只保留分數欄位。模組 1、2 的程式未修改（見第 6.2 節）。

## 3. 環境與安裝

規則步驟（L2）只需要 CPU：

```
python -m venv .venv
.venv\Scripts\activate            # Linux / Colab: source .venv/bin/activate
pip install -r environment/requirements_rules.txt
```

本隊的執行環境為 Windows 11、Python 3.12.10，第 1 節的結果都在此環境實測。Linux 與 Google Colab 使用相同的指令（路徑分隔改為 `/`、資料夾連結改用 `ln -s`），本隊沒有在 Linux 上實測逐位元組相同。

Google Colab（CPU 執行階段即可）：

```
!git clone https://github.com/AuricTW/aicup2026-pvdefect.git
%cd aicup2026-pvdefect
!pip install -q -r environment/requirements_rules.txt
# 依第 4 節放好主辦單位資料與 DJI 色盤後：
!python repro/run_chain.py
```

## 4. 資料放置

下列檔案屬於主辦單位或第三方，不隨本程式碼散布，請依下列位置放置（路徑相對於本程式碼的根目錄）：

| 檔案 | 放置位置 | 來源 |
|---|---|---|
| 測試影像（EO、IR 各 696 張） | `data/official/9_30_release/9_30_test_set/test/{EO,IR}/image/test_XXX.jpg` | 主辦單位測試集 |
| 訓練影像與標註（訓練、特徵計算時才需要） | `data/official/9_16_train_set/train/{EO,IR}/{image,label}/` | 主辦單位訓練集 |
| `train_groups.csv` | `runs/official_update_review_20261023_v1/SolarDefectDataset_supplement/SolarDefectDataset_supplement/train_groups.csv` | 主辦單位補充資料 |
| `make_submission.py`、`test_images.csv` | `runs/official_update_review_20261023_v1/evaluation_kit/author-kit_1012/` | 主辦單位 evaluation kit |
| DJI Iron Red 色盤 | `_runtime/dji_thermal_cli_1_7_0_source/ironred_iirp_rgb.npy` | 執行 `tools/fetch_dji_ironred.py`（見該檔說明） |

## 5. 只用存下的模型輸出產生提交檔（L2）

```
python tools/fetch_dji_ironred.py <下載的 dji_thermal_cli-1.7.0-py3-none-any.whl>
python repro/run_chain.py
```

`run_chain.py` 先刪除所有規則步驟的輸出，再依序執行 25 步，每一步的輸出都和 `repro/expected_sha256.json` 比對。預期最後兩行為：

```
identical 25/25
final submission runs/claude_breakthrough_analysis_20261117_v1/g_review_1201/DRAFT_FINAL_v1_submission.json SHA-256 matches the uploaded file: True
```

逐步紀錄寫在 `repro/run_chain_log.jsonl`。

## 6. 只用已訓練權重推論（L3）

權重放在 GitHub Release（見第 10 節），下載後放到 `weights/`。

### 6.1 YOLO11m-seg 分割模型

規則步驟讀取 4 個預測檔（`e59_yolo_testdense.json`、`e62_yolo_testsmall.json`、`e71_yolo_pseudo.json`、`e65_yolo_eo_test.json`）。重算方式如下，在研究目錄 `runs/claude_breakthrough_analysis_20261117_v1/` 執行，環境見 `environment/requirements_yolo.txt`：

```
cd runs/claude_breakthrough_analysis_20261117_v1
# 推論腳本沿用 GPU 主機的目錄：測試影像需位於 test/test/{EO,IR}/image/
mklink /J test ..\..\data\official\9_30_release\9_30_test_set      # Linux / Colab: ln -s ../../data/official/9_30_release/9_30_test_set test
python -B e47_pseudo_to_gray.py                                     # 200 張偽彩色 IR 轉灰階 -> pseudo_gray/test/IR/image/
python -B vm4090/e53_yolo_dense.py --test f0=../../weights/yolo/IR_f0_m1024_best.pt all=../../weights/yolo/IR_all_m1024_best.pt
python -B vm4090/e53_yolo_dense.py --list test_gray_small_list.txt test e62_yolo_testsmall.json all=../../weights/yolo/IR_all_m1024_best.pt
python -B vm4090/e53_yolo_dense.py --list test_pseudo_list.txt pseudo e71_yolo_pseudo.json all=../../weights/yolo/IR_all_m1024_best.pt f0=../../weights/yolo/IR_f0_m1024_best.pt
python -B vm4090/e65_yolo_eo.py test e65_yolo_eo_test.json all=../../weights/yolo/EO_all_m1536_b2_best.pt
copy vm4090\e59_yolo_testdense.json vm4090\e62_yolo_testsmall.json vm4090\e71_yolo_pseudo.json vm4090\e65_yolo_eo_test.json .
```

再執行 `python repro/run_chain.py`。本隊在 RTX 4060 Laptop（torch 2.6.0+cu124、ultralytics 8.4.216）重算時，4 個預測檔的物件數與原檔（RTX 4090 產生）完全相同，99.9% 以上的物件一致；接上規則步驟後，最終檔的類別、成因句與每張影像的標籤組合都與上傳檔相同，只有 3 張影像的 7 個 solar_panel 多邊形不同（IoU 0.972–0.990，其中 2 個只是清單順序互換），因此 SHA-256 不同。

### 6.2 模組 1、2：官方 baseline、熱點遮罩幾何、DINOv2 熱點分類器

這三層產生 L2 的起點 `runs/hotspot_calibration_submission_20261031_v1/submission.json`。三層的輸出都已附在程式碼庫中，程式保留當時執行的原樣：

| 層 | 進入點與指令 | 環境與時間 | 權重 | 輸出（SHA-256 前 8 碼） |
|---|---|---|---|---|
| 官方 baseline | 官方程式以預設參數執行 `python pipeline.py all --reason-model weights/qwen_reason`；包裝程式 `runs/official_baseline_reproduction_20261025_v1/run_official.py` | `environment/requirements_classifier.txt`；RTX 4060 Laptop，344 秒 | 主辦單位提供的 PRB-FPN `best.pt` 與 SFT Qwen2.5-0.5B | `runs/official_baseline_reproduction_20261025_v1/official_baseline_submission.json`（`7abd049a`） |
| 熱點遮罩幾何 | `runs/IR_mask_geometry_only_20261025_v1/run_test_delivery.py`，依序執行 `mask_geometry.py --split test --reference runs/official_baseline_reproduction_20261025_v1/official_baseline_submission.json`、`assemble_review.py`、`seal_delivery.py` | `environment/requirements_mask.txt`；CPU，384 秒（其中推論 362 秒） | `hotspot_mask_IR_fold0_last.pt` | `runs/IR_mask_geometry_only_20261025_v1/delivery/submission_IR_hotspot_geometry_only.json`（`f923f03a`） |
| DINOv2 熱點分類器 | `runs/hotspot_calibration_submission_20261031_v1/launch.py`，依序執行 `infer.py`、`reason_export.py`（新熱點的成因句由官方 Qwen 產生）、`validate.py` | `environment/requirements_classifier.txt`；RTX 4060 Laptop，1,053 秒（分類器 534 秒、新熱點成因句 219 秒） | `hotspot_classifier_full_calibration_delta.pt`、`facebook/dinov2-base`（revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`）、遮罩模型、官方 Qwen | `runs/hotspot_calibration_submission_20261031_v1/submission.json`（`ac9072d7`） |

這三層的程式在執行前以 SHA-256 檢查每一個輸入檔，並使用當時機器上的絕對路徑：`D:\PVBase26_20261025_v1`（官方 baseline 與其環境）、`D:\PVGap26_20261025_v1\packages`（torch 2.8.0+cpu、ultralytics 8.3.221）、`D:\PVMaskGeom26_20261025_v1`、`D:\PVDino26_20261025_v1`（DINOv2 編碼器）。DINOv2 分類器另外 import 官方 baseline 的 `reason/common.py` 與 `reason/reasoner.py`。要照原樣重跑，需在上述路徑放置官方 baseline 與對應環境（對照見 `configs/runtime_paths.json`）。本隊沒有在程式碼庫內重跑這三層；官方 baseline 在本隊機器上的輸出，與主辦單位公布的 baseline 提交檔 SHA-256 不同（GPU 不同）。

## 7. 從頭訓練（L4）

### 7.1 YOLO11m-seg 分割模型

```
cd runs/claude_breakthrough_analysis_20261117_v1
python -B e43_yolo_data.py                 # 訓練標註 -> yolo_data/{EO,IR}/（labels、清單、EO_f0/EO_all/IR_f0/IR_all.yaml）
yolo segment train model=yolo11m-seg.pt data=yolo_data/EO/EO_f0.yaml  imgsz=1536 epochs=80  batch=4 workers=8 cos_lr=True close_mosaic=10 seed=0 deterministic=True project=runs_vm name=EO_f0_m1536
yolo segment train model=yolo11m-seg.pt data=yolo_data/IR/IR_f0.yaml  imgsz=1024 epochs=100 batch=8 workers=8 cos_lr=True close_mosaic=10 seed=0 deterministic=True project=runs_vm name=IR_f0_m1024
yolo segment train model=yolo11m-seg.pt data=yolo_data/EO/EO_all.yaml imgsz=1536 epochs=80  batch=2 workers=8 cos_lr=True close_mosaic=10 seed=0 deterministic=True project=runs_vm name=EO_all_m1536_b2
yolo segment train model=yolo11m-seg.pt data=yolo_data/IR/IR_all.yaml imgsz=1024 epochs=100 batch=8 workers=8 cos_lr=True close_mosaic=10 seed=0 deterministic=True project=runs_vm name=IR_all_m1024
```

`vm4090/vm_setup_and_train.sh` 是本隊在 GPU 主機上建立環境並啟動前兩個訓練的原始腳本。各模型取 `weights/best.pt`。訓練參數與權重中記錄的 `train_args` 相同；`seed=0`、`deterministic=True` 為 Ultralytics 的預設值。

### 7.2 熱點遮罩模型

依序執行（在程式碼庫根目錄；Ubuntu、RTX 4090、Python 3.12.3、torch 2.8.0+cu128、ultralytics 8.3.221）：

```
python scripts/audit_similarity.py                              # 64-bit pHash 相似度 -> artifacts/similarity_audit.json
python -m scripts.prepare_experiment                            # 群組切分 625/211/210（seed 20260929）、多邊形修正 -> data/derived/grouped_v1/
python -m scripts.rebuild_panel_only_paired_cv_v4 freeze        # 625 張訓練影像的清單與分組
python -m scripts.prepare_stable_content_roi_pair_v1            # 依影像內容裁切 ROI（不看標註）
python -m scripts.train_g4_final_candidate_v1 prepare           # 寫出 runs/leaderboard_20261008_g4_irROI_eoControl_v1/{protocol,job_plan}.json
python scripts/run_g4_final_candidate_job_v1.py run             # 執行 python -m scripts.train_g4_final_candidate_v1 train --modality IR
```

實際生效的訓練參數在 `runs/leaderboard_20261008_g4_irROI_eoControl_v1/Windows_received_direct_v1/roi/IR/fold_0/train/args.yaml`，取最後一輪的 `last.pt`，訓練 2,501.6 秒。`artifacts/split_grouped_v1.json` 與 `data/derived/grouped_v1/geometry_repairs.json` 是當時的切分與修正紀錄。訓練程式內含 GPU 主機的硬體檢查，在其他機器上執行時需先移除。

### 7.3 DINOv2 熱點分類器

| 階段 | 指令 | 時間 | 輸出 |
|---|---|---|---|
| RaptorMaps 預訓練 | `python runs/hotspot_thermal_init_20261030_v1/launch.py`（執行同目錄的 `run.py`，會從 GitHub 下載 RaptorMaps 資料） | 訓練迴圈 275 秒（RTX 4060 Laptop） | `hotspot_classifier_thermal_initializer.pt` |
| 主訓練 | `python runs/hotspot_calibration_candidate_20261031_v1/launch.py`（執行同目錄的 `run.py`） | 訓練迴圈 296 秒，含載入 594 秒 | `hotspot_classifier_full_calibration_delta.pt` |

主訓練在寫出權重後的重新載入檢查中中止（`torch.load(weights_only=True)` 不接受權重內的 numpy 數值，見 `failure.json`）；權重檔已完整寫出，並在 `runs/hotspot_calibration_checkpoint_recovery_20261031_v1/` 另行載入驗證。主訓練以 SHA-256 檢查 179 個輸入檔，其中 `runs/hotspot_roi_adaptation_20261030_v1/crops_uint8.npy`（1.34 GB）沒有附上，可由同目錄的 `gpu_trial.py` 重建；`pvdefect/experiment_budget.py` 的原始版本已不存在，程式碼庫中的是替身，照原樣重跑時這一項檢查不會通過。

## 8. 預期輸出

| 檔案 | 說明 |
|---|---|
| `runs/claude_breakthrough_analysis_20261117_v1/g_review_1201/DRAFT_FINAL_v1_submission.json` | 最終提交檔，1,392 張影像、64,739 個物件（solar_panel 63,731、hotspot 958、crack 50），SHA-256 `35cbfbc0…a67d411` |
| `runs/claude_breakthrough_analysis_20261117_v1/**/*_submission.json`、`*_receipt.json` | 25 個規則步驟各自的提交檔與收據（收據記錄輸入、參數與官方格式檢查結果） |
| `repro/run_chain_log.jsonl` | 每一步的執行時間、SHA-256 與是否與原檔相同 |

## 9. 硬體與時間

| 工作 | 硬體 | 時間 |
|---|---|---|
| 25 個規則步驟（L2） | Intel Core i7-13620H，CPU | 約 11 分鐘 |
| YOLO 分割模型推論，4 個預測檔 | RTX 4060 Laptop 8 GB，最大 GPU 記憶體 0.80 GiB | 約 10 分鐘 |
| YOLO 分割模型訓練，4 個 | RTX 4090 24 GB | 合計 3.51 小時 |
| 熱點遮罩模型訓練 | RTX 4090 24 GB | 0.69 小時 |
| 熱點分類器訓練 | RTX 4060 Laptop 8 GB | RaptorMaps 預訓練 275 秒、主訓練 594 秒 |
| 官方 baseline 推論 | RTX 4060 Laptop 8 GB | 344 秒 |
| 熱點遮罩幾何推論 | CPU | 384 秒 |
| 熱點分類器推論與新熱點成因句 | RTX 4060 Laptop 8 GB | 1,053 秒 |

## 10. 權重與第三方資源

**權重（GitHub Release [`v1.0 weights`](https://github.com/AuricTW/aicup2026-pvdefect/releases/tag/v1.0)）：**

| 檔案 | 模型 | SHA-256 前 16 碼 |
|---|---|---|
| `IR_all_m1024_best.pt` | IR YOLO11m-seg，全部 train 群組 | `601e708c721d0de4` |
| `IR_f0_m1024_best.pt` | IR YOLO11m-seg，留出 G01、G02 | `66c21af4bad51418` |
| `EO_all_m1536_b2_best.pt` | EO YOLO11m-seg，全部 train 群組 | `8f3234c362a3b2dd` |
| `EO_f0_m1536_best.pt` | EO YOLO11m-seg，留出 G01、G02（代理指標的校準） | `28167bc289b87172` |
| `hotspot_mask_IR_fold0_last.pt` | 熱點遮罩模型；原位置 `runs/leaderboard_20261008_g4_irROI_eoControl_v1/Windows_received_direct_v1/roi/IR/fold_0/train/weights/last.pt` | `f3699002efdf9f5a` |
| `hotspot_classifier_thermal_initializer.pt` | 熱點分類器的 RaptorMaps 預訓練；原位置 `runs/hotspot_thermal_init_20261030_v1/thermal_initializer.pt` | `33daa9f249338999` |
| `hotspot_classifier_full_calibration_delta.pt` | 熱點分類器；原位置 `runs/hotspot_calibration_candidate_20261031_v1/full_calibration_delta.pt` | `99efa19cbf35e306` |

YOLO 權重放在 `weights/yolo/`，其餘三個放回「原位置」欄的路徑。`SHA256SUMS.txt` 列出完整的 SHA-256。YOLO 分割模型與熱點遮罩模型由 Ultralytics YOLO11m-seg 的預訓練權重微調而成，YOLO11 的權重與程式採 AGPL-3.0。

**不隨本程式碼散布的第三方資源：**

| 資源 | 用途 | 取得方式 |
|---|---|---|
| 主辦單位資料集、evaluation kit、官方 baseline 程式與權重（PRB-FPN、Qwen2.5-0.5B SFT） | 輸入資料、格式檢查、模組 1 | 主辦單位提供 |
| DJI Iron Red 色盤（dji_thermal_cli 1.7.0，AGPL-3.0-only AND (MIT OR Apache-2.0 WITH LLVM-exception)） | 合成偽彩色資料、初版偽彩色規則 | `tools/fetch_dji_ironred.py` |
| YOLO11m-seg COCO 預訓練權重（Ultralytics，AGPL-3.0） | YOLO 分割模型與熱點遮罩模型的起始權重 | Ultralytics 自動下載 |
| ResNet18 ImageNet 權重（torchvision） | 場景分群的特徵（`f2_scene_embed.py`） | torchvision 自動下載 |
| RaptorMaps InfraredSolarModules（MIT） | 熱點分類器的來源域預訓練 | GitHub `RaptorMaps/InfraredSolarModules`，commit `88e2d1fe`，`2020-02-14_InfraredSolarModules.zip`（SHA-256 `b82c706b…`） |
| bert-base-chinese（Apache-2.0） | 第 11 節成因句實驗的單句分數 | Hugging Face `google-bert/bert-base-chinese`，revision `8f23c25b`（下載指令見第 11 節） |

## 11. 報告參之六的成因句實驗

`runs/text_mode_check_20261212_v1/` 是報告參之六引用的實驗：在官方 baseline 切出的驗證集（133 個瑕疵）上，比較官方 Qwen 成因模型的四種輸出方式，並依官方評分設定計算單句分數。

| 檔案 | 內容 |
|---|---|
| `PROTOCOL.md` | 執行前寫下的比較方式與判讀規則 |
| `RESULT.md` | 結果、與預先登記的差異、限制 |
| `predict.py` | 步驟 1：以官方程式與 Qwen 權重產生四種輸出（直接生成、貼齊句庫、句庫排序、純規則）→ `preds.json` |
| `score.py` | 步驟 2：單句分數（bert-base-chinese 第 8 層、rescale、不用 IDF）→ `scores.json`、`per_record_A.csv`、`per_record_B.csv` |
| `loo_wording.py` | 步驟 3：同一成因、不同措辭的標註句分數（與同群組其他句子比較，排除自己）→ `loo_wording.json` |
| `gap_ci.py` | 步驟 4：措辭差距的 95% CI（以 70 種標註句為群集，bootstrap 10,000 次）→ `gap_ci.json` |

`preds.json` 含驗證集的標註句，屬於主辦單位的訓練標註，不隨本程式碼散布，由步驟 1 重新產生。其餘輸出檔都已附上。

**需要的檔案**

| 檔案 | 放置位置 | 來源 |
|---|---|---|
| 官方 baseline 程式與 SFT Qwen2.5-0.5B 權重 | 任意位置，以環境變數 `PV_BASELINE_APP` 指向其根目錄（含 `reason/` 與 `weights/qwen_reason/`） | 主辦單位提供 |
| 官方 baseline 的 SFT 資料：`val.jsonl`、`candidates.json`、`train.jsonl` | `runs/official_baseline_reproduction_20261025_v1/official_intermediates/sft_data/`（或以 `PV_SFT_DATA` 指定） | 官方 baseline 以預設參數執行 `pipeline.py all` 時產生的 `outputs/sft_data/`（`reason/build_sft_data.py`，seed 0、驗證比例 0.15）；本隊三個檔的 SHA-256 前 8 碼依序為 `723deaf2`、`eb0b9b02`、`1cbdb209` |
| bert-base-chinese | 任意位置，以環境變數 `PV_BERT` 指向模型資料夾 | 下列指令；`model.safetensors` 的 SHA-256 為 `3404a1ffd8da507042e8161013ba2a4fc49858b4e3f8fbf5ce5724f94883aec3` |

```
huggingface-cli download google-bert/bert-base-chinese --revision 8f23c25b06e129b6c986331a13d8d025a92cf0ea --include config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt --local-dir weights/bert-base-chinese
```

**指令**（步驟 1 用官方 baseline 的環境 `environment/requirements_classifier.txt`，步驟 2–4 用 `environment/requirements_text_check.txt`）：

```
cd runs/text_mode_check_20261212_v1
set PV_BASELINE_APP=<官方 baseline 根目錄>          # Linux / Colab: export PV_BASELINE_APP=...
set PV_BERT=..\..\weights\bert-base-chinese
<官方 baseline 環境的 python> -B predict.py
python -B score.py
python -B loo_wording.py
python -B gap_ci.py
```

**預期輸出**：`preds.json` 的 `inputs` 記錄三個 SFT 資料檔的 SHA-256。`score.py` 印出的主分析（A）四列如下，敏感度分析（B）只有 rule 的 raw 為 0.758：

```
generate  mean_s 0.947  raw 0.860  F1_TEXT 1.000  group_acc 0.887  s|group_ok 1.000 (n=118)  exact 0.045  in_pool 1.000  distinct {'crack': 4, 'hotspot': 8}
snap      mean_s 0.947  raw 0.860  F1_TEXT 1.000  group_acc 0.887  s|group_ok 1.000 (n=118)  exact 0.045  in_pool 1.000  distinct {'crack': 4, 'hotspot': 8}
rank      mean_s 0.857  raw 0.853  F1_TEXT 1.000  group_acc 0.699  s|group_ok 1.000 (n=93)  exact 0.030  in_pool 1.000  distinct {'crack': 4, 'hotspot': 9}
rule      mean_s 0.954  raw 0.760  F1_TEXT 1.000  group_acc 0.895  s|group_ok 1.000 (n=119)  exact 0.053  in_pool 1.000  distinct {'crack': 2, 'hotspot': 2}
```

`loo_wording.py` 印出 `mean_s_loo` 0.669；`gap_ci.py` 的最後一行為 `items 133  clusters 70  gap +0.331 [0.313, 0.348]`。

**硬體與時間**（RTX 4060 Laptop 8 GB）：步驟 1 共 126 秒（直接生成 14.7 秒、句庫排序 92.0 秒），步驟 2 54 秒，步驟 3 59 秒，步驟 4 1 秒。

本隊把這 4 支程式複製到原專案以外的位置，只放入 SFT 資料並設定上述兩個環境變數後重跑：`preds.json` 的 133 筆輸出、`scores.json` 的所有數值、兩個 CSV、`loo_wording.json` 與 `gap_ci.json` 都與附上的檔案相同。上面的下載指令沒有實際執行，只以 Hugging Face API 確認該 revision 的檔案與本隊使用的相同。

## 12. 報告的表與圖

`runs/report_submission_20261211_v1/report/` 內的程式產生報告引用的分析數字與案例圖。環境用 `environment/requirements_rules.txt`。

| 程式 | 產生的內容 | 輸入 |
|---|---|---|
| `tables/ablation.py` | 表 7（陸之三）各次採用上傳的 Public 分數 → `tables/ablation.json` | 研究目錄的 25 個官方分數紀錄 `official_*.json`（只含分數欄位）；第 8、9、11 次上傳的分數寫在程式內（取自本隊的上傳紀錄） |
| `tables/innovation_deltas.py` | 表 2（參之一）依改動類別彙總的 Public 總分變化 → `tables/innovation_deltas.json` | 程式內的各次 Public 總分 |
| `tables/reason_sources.py` | 貳之四各類成因句的來源與數量（直接印出） | 最終提交檔、官方 baseline 輸出、規則步驟的提交檔、`f5_scenes.json`、`f9_dense_modules.json`、測試影像 |
| `figures/fig_cases.py` | 圖 3、圖 4 與表 8 → `figures/fig3_success.jpg`、`figures/fig4_failure.jpg`、`figures/fig_cases_facts.json` | 最終提交檔與兩個規則步驟的提交檔、`f11_cache.pkl`、測試影像、訓練集 IR 影像與標註 |

`reason_sources.py` 與 `fig_cases.py` 會讀取規則步驟的提交檔，請先執行第 5 節的 `repro/run_chain.py`。資料依第 4 節放置後：

```
cd runs/report_submission_20261211_v1/report
python -B tables/ablation.py
python -B tables/innovation_deltas.py
python -B tables/reason_sources.py
python -B figures/fig_cases.py
```

`fig_cases.py` 的圖中標籤預設使用 Windows 的 Arial（`C:/Windows/Fonts/arial.ttf`），在其他系統上以環境變數 `PV_FONT` 指定任一 TrueType 字型檔。改用其他字型只會改變標籤的外觀，`fig_cases_facts.json` 不受影響。

**預期輸出**：

| 輸出 | SHA-256 前 16 碼 | 說明 |
|---|---|---|
| `tables/ablation.json` | `3d8694e80155bae2` | 最後一行印出 `total gain 0.2503159` |
| `tables/innovation_deltas.json` | `0d10bb00bc6246dd` | |
| `figures/fig_cases_facts.json` | `e43a4dbbed9ba9e3` | |
| `reason_sources.py` 的最後一行 | — | `{'rule:sceneG01': 33, 'qwen': 36, 'rule:micro': 934, 'rule:stripe': 5} total 1008` |

圖檔含主辦單位的測試與訓練影像，不隨本程式碼散布，由 `fig_cases.py` 重新產生。

**硬體與時間**：Intel Core i7-13620H，CPU。`reason_sources.py` 約 11 秒，`fig_cases.py` 約 3 秒，另兩支都在 1 秒內。

本隊把程式碼庫複製到原專案以外的位置，依第 4 節放入資料，先執行 `repro/run_chain.py`（25/25 相同），再執行這 4 支程式：3 個 JSON、2 張圖、`reason_sources.py` 印出的內容都與原檔逐位元組相同。
