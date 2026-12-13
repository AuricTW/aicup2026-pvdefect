# 熱影像初始化對照：完成，未通過提交門檻

本輪沒有產生測試集預測或提交檔。固定候選框、座標、順序、confidence、模型架構、目標資料切分、取樣、增強、最佳化與最終 epoch；比較 generic DINO 初始化與額外熱影像預訓練初始化。兩組的目標訓練均重新開始，沒有延訓舊的競賽模型。

## 資料與來源

- DINOv2-base：`facebook/dinov2-base`，revision `f9e44c814b77203eaa57a6bdbbd535f21ede1415`；使用既有 hash 驗證權重，版本與授權資訊沿用 `../hotspot_roi_adaptation_20261030_v1/protocol.json`。
- 外部熱影像：[RaptorMaps/InfraredSolarModules](https://github.com/RaptorMaps/InfraredSolarModules/tree/88e2d1febbcefe401c17ec80b8973f36a02a1653)，revision `88e2d1febbcefe401c17ec80b8973f36a02a1653`；[MIT 授權](https://github.com/RaptorMaps/InfraredSolarModules/blob/88e2d1febbcefe401c17ec80b8973f36a02a1653/LICENSE)已存成本機 `LICENSE`。
- 壓縮包 15,495,990 bytes，核對 pinned Git blob SHA-1，另記錄完整 SHA-256。只保留 native 40×40 uint8 快取，沒有另建大型 224×224 磁碟快取。
- 僅納入預先列出的 7 種熱異常及 No-Anomaly，排除與官方影像完全相同的 JPEG SHA、同一影像具有矛盾 binary 標籤的資料。二元類別映射屬實驗假設，不能視為與競賽 hotspot 的定義完全相同。
- 外部資料內部留出依 JPEG SHA 分組；相同影像不跨內部 split，但沒有原始拍攝群資訊，不能證明與競賽資料的上游拍攝來源沒有重疊。
- 全部於本機 RTX4060 執行，未使用付費 API，未人工標註或修改測試集答案。

## 實際結果

外部預訓練 4 epoch：最終 train BCE **0.19356**，內部留出 balanced accuracy **0.89465**。此分數只證明模型在該外部任務的容量，不是跨拍攝群或官方競賽分數。

目標訓練完成 5 個留出設定 × 2 組 × 8 epoch，共 80 epoch。G01–G04 分別留出；另將無 hotspot 的 G05–G12 共同留出，測試誤報。兩組使用同一取樣序列與反相增強序列，既有 hotspot 一律保留，只在分類器 p≥0.95 時將 normal 改成 hotspot。

| 留出群 | 固定參照 hotspot F1 | 熱影像初始化 hotspot F1 | 新增 hotspot |
|---|---:|---:|---:|
| G01 | 0.00000000 | 0.00000000 | 0 |
| G02 | 0.92820452 | 0.92820452 | 0 |
| G03 | 0.83190082 | 0.83190082 | 0 |
| G04 | 0.96072597 | 0.96072597 | 0 |
| G09（無異常） | 0.00000000 | 0.00000000 | 1 個誤報 |
| G12（無異常） | 0.00000000 | 0.00000000 | 3 個誤報 |

其餘無異常群沒有新增 hotspot。未通過兩個正群改善、正群平均改善、優於 generic 控制組及無異常群不得新增誤報等門檻；沒有以降低門檻或挑選較早 epoch 補救。

## 完成後的獨立檢查與診斷

- `independent_tensor_audit.json`：10 個保存的 delta 均可安全載入，tensor 集合／shape／dtype／有限值正確；初始化完整指紋、固定 prefix 指紋、來源 SHA 與歷史輸入綁定均一致。
- `../hotspot_roi_cache_audit_20261030_v1/result.json`：從原圖與記錄座標在 RAM 重建全部 **26,681** 個 1.7× 裁切，與磁碟快取逐像素完全相同；1,046 張來源影像 SHA 均通過。未另寫大型快取。
- 以 G01–G04 都參與擬合的模型回看已見資料，再對照各群自身被留出的模型，同一組正例呈現明顯落差。例如 G03 的 27 個匹配正例：已見資料的 p 中位數 **0.99968**，群留出時 **0.000444**；G02 的 190 個正例約由 **0.99960** 降至 **0.000570**。

上述結果支持「這個 ROI 分類器對拍攝條件的泛化不足」是本輪的實際問題。尚未證明背景、解析度、溫度極性或其他哪一項是唯一原因，也不能據此解釋所有歷史低分或推定官方格式有錯。

後續有價值的單因素方向是縮小候選框外的背景範圍，或改變局部特徵聚合方式；仍須分開實驗、沿用既定門檻並檢查無異常群。這兩個方向本輪尚未訓練或驗證。

本機 TIoU 是公開契約的重建版本；原始候選偵測器與幾何輔助模型的 PV 訓練曝光尚未排除，因此僅此 ROI 元件的目標擬合群與留出群分離，不能宣稱整條管線完全獨立於拍攝群。

## 空間與收據

整個對照預留上限 400,000,000 bytes，實際新增 **358,809,784 bytes**；程序與評分 exit code 均為 0，未使用排程，完成後預留已釋放。完整設定、資料來源、SHA、門檻、模型及逐群結果見 `protocol.json`、`data_receipt.json`、`launch_receipt.json`、`result.json`、`probability_diagnostic.json`。
