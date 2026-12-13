# 成因句輸出方式比較（2026-12-12，預先登記）

**目的：** 驗證「成因模型的最佳輸出是訓練集句庫中的句子」。使用者 12/12 要求復現，結果若成立再寫進報告參之六。

**範圍：** 不訓練。使用官方 baseline 附的 Qwen2.5-0.5B SFT 權重與官方切出的驗證集。

**輸入（SHA-256）**
- `val.jsonl`（133 筆，GT 框產生的 prompt 與標註句）：`723deaf2…`
- `candidates.json`（訓練集全部句子，129 句）：`eb0b9b02…`
- `train.jsonl`：`1cbdb209…`
- 以上三個檔的位置：`runs/official_baseline_reproduction_20261025_v1/official_intermediates/sft_data/`，與 `_runtime/legacy_20261030/PVBase26_20261025_v1/app/outputs/sft_data/` 逐位相同。
- Qwen 權重：`_runtime/legacy_20261030/PVBase26_20261025_v1/app/weights/qwen_reason/`
- bert-base-chinese：`_archive/codex_runs/autonomous_reset_20261010_c18_BERT_resources_v1/bert-base-chinese`（revision 8f23c25b）

**比較的四種輸出**
1. `generate`：Qwen 自由生成（greedy）。
2. `snap`：同一組生成結果，以 difflib 貼齊到該類別的句庫（官方預設）。
3. `rank`：Qwen 對句庫每句算平均 log-prob，取最高者。
4. `rule`：官方 `eval_val.py` 的純規則，只看同編號另一模態有無異常，選該情境最常見的句子。

**評分（依官方 evaluation kit 第 7.2–7.5 節）**
- 單句分數 s：BERTScore F1，bert-base-chinese 第 8 層，套件內建的 zh baseline rescale，不用 IDF。與參考描述逐一比較取最高值。
- 參考描述：官方不公開，以 baseline 的 `approx_group()` 把句庫分群，取標註句所屬群組的全部句子當參考描述。
  - 主分析 A：參考描述取自 `candidates.json`（含驗證集句子，baseline README 已註明會偏樂觀）。
  - 敏感度 B：參考描述只取 `train.jsonl` 的句子。
- 彙整：各群組平均 m_k → 調和平均 raw（任一 m_k ≤ 0 時為 0）→ F1_TEXT = clip((raw − 0.30) / 0.40, 0, 1)。
- 另列：群組準確率、與標註句完全相同的比例、輸出句屬於句庫的比例、各類別不同句子的數量；只在群組判對的子集上比較平均 s，分開「成因判斷」與「措辭」兩個效果。

**預期與判讀**
- 預期：`snap`、`rank` 的平均 s 高於 `generate`。在群組判對的子集上，`generate` 的平均 s 也低於 `snap`，因為與參考描述一字不差的句子 s 約為 1。
- 結果相反（`generate` ≥ `snap`）就不寫進報告。
- 這是單次評估，不調參數、不重跑。

**限制**
- 驗證集只有 133 筆，且沒有依 group 切分。群組是關鍵字近似，不是官方成因類別。
- 只比較了 baseline 的 Qwen 一個模型。
