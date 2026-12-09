# MMMU 多模態大語言模型基準評估系統規格書

## 1. 系統概述與目標

本規格書定義了一套針對 **MMMU (Massive Multi-discipline Multimodal Understanding)** 基準測試的自動化評估框架。本系統旨在公平、精確且具可重現性地對比不同多模態大語言模型（MLLMs）在大學程度跨學科知識與推理能力上的表現，並嚴格對齊 MMMU 官方評估腳本的計算口徑。

### 核心設計原則

1. **官方口徑對齊**：評估指標、開放題正規化、選擇題候選集判定與學科彙總方式，均嚴格參照 MMMU 官方實作。
2. **雙軌準確率追蹤**：同時計算對齊官方標準的「包含隨機猜測補償之總體準確率」與反映模型真實指令遵循能力的「嚴格解析準確率」。
3. **高可靠度與斷點續跑**：具備明確的重試上限、API 錯誤隔離與去重持久化機制，確保大規模評估不因單一請求失敗而中斷，且續跑時絕不重複計分。
4. **低成本快速驗證**：內建分層抽樣（Stratified Sampling）的 Smoke Test 模式與 Token 成本估算機制。

---

## 2. 評估資料集與任務範疇

* **資料來源**：MMMU `validation` 集（共 900 題，涵蓋 6 大領域、30 個學科）或 `test` 集。
* **題型分類**：
  * **Multiple-Choice（選擇題）**：選項數量不固定（常見為 2 至 9 個不等，如 `(A)` 至 `(I)`），每題僅有一個正確選項。
  * **Open-Ended（開放式問答題）**：答案為數值、數學表達式、短語或專有名詞。
* **多模態輸入**：支援單圖（Single-image）與多圖（Multi-image，如 `image_1` 至 `image_7`）題目。

---

## 3. 模型推論與 Prompt 規範

### 3.1 Prompt 模板與多圖輸入規範

為兼顧不同模型架構特性、MMMU 官方對齊以及跨模型橫向比較的公平性，系統採取「核心內容統一、外層格式適配」的原則：

1. **核心題目與選項排版統一**：
   * 所有受測模型必須接收完全一致的題幹文本（`question`）、選項列表排版（例如 `(A) ...`）以及題型作答指引（Prompt Suffix）。
   * **Few-shot 設定統一**：預設採用 `0-shot`（或統一指定的 `k-shot` 範例集），所有模型共享相同的 Few-shot 範例內容。
   * **推論超參數統一**：所有模型統一採用確定性解碼設定（`temperature = 0.0`、`top_p = 1.0`），並設定足夠的 `max_tokens`（建議 $\ge 2048$）以容納完整思維鏈（CoT）輸出。
2. **模型 Adapter 格式適配**：
   * 允許各模型的 Adapter 在不更動題幹語意、選項順序與提示詞核心指令的前提下，進行必要的對話模板（Chat Template）封裝或圖片佔位符（如 `<image>`、`<image 1>`）語法轉換，以符合該模型官方推薦的多模態輸入格式。
3. **多圖輸入順序（Multi-image Alignment）**：
   * 對於包含多張圖片的題目，系統必須嚴格依照 MMMU 官方資料集定義的圖片欄位順序（`image_1`, `image_2`, ..., `image_7`）傳入模型，並保留題幹中對應的圖片標記位置（Interleaved Image-Text 排版），嚴禁隨意更動圖片順序或將所有圖片統一置頂/置底（除非該模型底層 API 強制限制，且須於實驗紀錄中註明）。

### 3.2 Thinking 標籤剝離（Reasoning Stripping）

針對具備原生推理過程輸出的模型（如 DeepSeek-R1、QwQ、Claude Extended Thinking、Gemini Thinking 等）：

* 在進行答案解析前，解析器必須先透過正則表達式完整剝離 `<think>...</think>` 或模型特定的推理區塊標籤內容，僅針對最終輸出區塊進行答案提取，避免模型在思考過程中列舉的干擾選項導致誤判。
* 原始完整輸出（含 `<think>` 內容）仍須完整保存於日誌檔中以供後續錯誤分析。

---

## 4. 答案解析、評估指標與容錯機制

### 4.1 答案解析與題型差異化處理

系統依據題目類型（`question_type`）執行嚴格區分的解析與 Fallback 策略：

#### A. Multiple-Choice（選擇題）解析流程

1. **候選選項動態提取**：系統須從該題的 `options` 欄位動態取得**該題實際擁有的合法候選選項集合** $O_i$（例如 `['A', 'B', 'C']` 或 `['A', 'B', 'C', 'D', 'E', 'F']`），嚴禁寫死為 `A/B/C/D`。
2. **規則提取**：依序嘗試從剝離推理標籤後的文本中提取屬於 $O_i$ 的選項字母（支援 `\boxed{X}`、`Answer: X`、`(X)` 及選項全文匹配等官方正則規則）。
3. **隨機猜測 Fallback（僅限選擇題）**：
   * 若無法從輸出中提取出任何屬於 $O_i$ 的合法選項，系統將觸發隨機猜測補償機制：使用固定隨機種子（預設 `random_seed = 42`），從**該題實際擁有的合法候選選項集合 $O_i$** 中進行均勻隨機抽樣（Uniform Random Sampling），作為該題的預測結果（`is_fallback = True`）。
   * 若執行時啟用 `--strict-parsing` 旗標，則關閉隨機猜測補償，未提取出合法選項者直接判定為答錯（`is_correct = False`）。

#### B. Open-Ended（開放式問答題）解析流程

1. **官方正規化與提取**：提取模型最終回答（如 `\boxed{...}` 或 `Answer: ...` 內容），並呼叫 MMMU 官方開放題正規化函數（處理大小寫、前後空白、單位符號、分數與小數轉換、LaTeX 格式清理等）與標準答案進行比對。
2. **無隨機猜測補償**：**隨機猜測 Fallback 僅適用於 Multiple-Choice**。對於 Open-Ended 題目，若模型輸出為空或無法提取有效答案，**無論是否啟用 `--strict-parsing`，皆直接計為 0 分（`is_correct = False`）**，不進行任何隨機生成或猜測補償。

#### C. 「解析失敗計數」與「最終答對判定」的獨立性

* **`parse_failure_count`（解析失敗次數）**：嚴格定義為「模型輸出經剝離推理標籤後，無法透過規則直接提取出合法答案（選擇題未提取出 $O_i$ 內選項；開放題未提取出有效回答字串）」的題目總數。
* **`N_correct`（最終答對題數）**：統計最終判定為正確（`is_correct == True`）的題目總數。
* **統計維度獨立**：兩者為完全獨立的統計指標。在預設（非 `--strict-parsing`）模式下，若某道選擇題發生解析失敗（計入 `parse_failure_count`），但後續透過從 $O_i$ 隨機抽樣恰好命中正確答案，該題仍會計入 $N_{\text{correct}}$（同時保留 `parse_failed = True` 標記）。藉此，報告可同時呈現對齊官方標準的總分，以及模型的真實格式遵循率（Format Compliance Rate）。

### 4.2 雙軌準確率與官方彙總口徑

1. **雙軌準確率指標**：

   * **Official-Aligned Accuracy（官方對齊準確率）**：包含選擇題隨機猜測 Fallback 結果的總體準確率，用於與 MMMU 官方 Leaderboard 數據直接對標：

     $$
     \text{Acc}_{\text{official}} = \frac{N_{\text{correct}}}{N_{\text{total}}}
     $$
   * **Strict-Parsing Accuracy（嚴格解析準確率）**：排除所有透過隨機猜測命中之題目（僅計算直接解析成功且答對的題數 $N_{\text{strict\_correct}}$），反映模型真實推理與指令遵循能力：

     $$
     \text{Acc}_{\text{strict}} = \frac{N_{\text{strict\_correct}}}{N_{\text{total}}}
     $$
   * **Parse Failure Rate（解析失敗率）**：

     $$
     \text{Rate}_{\text{parse\_fail}} = \frac{\text{parse\_failure\_count}}{N_{\text{total}}}
     $$

2. **總分與學科彙總口徑（`subject_breakdown`）**：

   * 嚴格對齊 MMMU 官方評估腳本（`eval.py`）之計算方式：
     * **單一學科準確率**：該學科內答對題數除以該學科總題數。
     * **領域（Discipline）與總體（Overall）準確率**：採用\*\*微平均（Micro-average）\*\*口徑，即所有已評估題目的總答對數除以總題數（$N_{\text{correct}} / N_{\text{total}}$），而非各學科準確率的算術平均（Macro-average）。
     * 輸出報表須同時包含 Overall、6 大領域（Art & Design, Business, Science, Health & Medicine, Humanities & Social Science, Tech & Engineering）以及 30 個子學科的 `subject_breakdown` 明細。

### 4.3 API 呼叫重試與錯誤隔離規範

為應對網路波動與 API 速率限制（Rate Limit），系統實作指數退避（Exponential Backoff）重試機制，並將重試上限寫死為明確常數：

* **明確重試常數**：預設設定 `DEFAULT_MAX_RETRIES = 3`（可透過 CLI 參數 `--max-retries` 覆寫，預設值固定為 `3`）。
* **最大嘗試次數**：每道題目在發生可重試錯誤（如 HTTP 429、500、502、503、504 或連線逾時）時，執行 **1 次初始請求 + 最多 3 次重試，共計最多 4 次嘗試（Total Attempts = 4）**。
* **退避策略**：重試等待時間為 $t_{\text{wait}} = \text{base\_delay} \times 2^{\text{attempt}} + \text{jitter}$（`base_delay = 2.0s`）。
* **失敗隔離**：若單一題目在耗盡全部 4 次嘗試後仍發生 API 異常（如內容安全過濾阻擋或持續性伺服器錯誤），系統必須捕獲該異常、將該題標記為 `status = "api_error"` 並計為 0 分（不觸發隨機猜測，亦不計入 `parse_failure_count`，而是單獨統計於 `api_error_count`），隨後繼續執行下一題，**絕不允許單題異常導致整個評估任務崩潰**。

### 4.4 斷點續跑與防重複計分

* **逐題即時持久化**：每完成一題推論與解析，立即以 JSONL 格式追加寫入結果檔（`results_{model}_{split}.jsonl`）。
* **啟動去重載入**：程式啟動或重啟續跑時，先掃描既有 JSONL 檔案，建立已完成題目之 `id` 集合（僅排除 `status == "success"` 的題目；`status == "api_error"` 的題目在續跑時允許重新嘗試）。
* **彙總前去重**：最終計算統計指標時，強制依據題目 `id` 進行去重（若存在重複記錄則保留最新一筆有效結果），確保總題數恆等於資料集實際題數，杜絕重複計分。

---

## 5. Smoke Test、成本控管與驗收標準

### 5.1 Smoke Test 分層抽樣與成本控管

* **分層抽樣（Stratified Sampling）**：支援 `--smoke-test` 模式（預設抽取 $N = 60$ 題，即 30 個學科各依比例或等額抽取 2 題），確保覆蓋所有學科、選擇題與開放題，以及單圖與多圖題型。
* **乾跑與成本預估（Dry-Run & Cost Estimation）**：提供 `--dry-run` 參數，在不實際發送 API 請求的情況下，計算總題數、預估輸入/輸出 Token 數量，並根據模型定價表輸出預估花費上限（`--max-budget-usd` 超過即自動中止）。

### 5.2 系統驗收標準（Acceptance Criteria）

| 驗收項目 | 驗收條件與量化指標 |
| :--- | :--- |
| **1. 選擇題動態選項與 Fallback** | 針對選項數為 2 至 9 個不等的測試題目，系統能正確識別實際候選集 $O_i$；解析失敗時僅從 $O_i$ 中均勻隨機抽樣，且固定 `random_seed` 下多次執行結果 100% 一致。 |
| **2. 開放題解析與零補償原則** | Open-Ended 題目在無法提取答案時，無論是否開啟 `--strict-parsing`，均穩定計為 0 分且不觸發隨機猜測；有效答案能正確通過官方正規化比對。 |
| **3. 統計維度獨立性驗證** | 人工構造「選擇題解析失敗但隨機猜測命中」之測試案例，驗證 `parse_failure_count` 與 $N_{\text{correct}}$ 同時正確遞增，且 $\text{Acc}_{\text{official}}$ 與 $\text{Acc}_{\text{strict}}$ 差值精確等於隨機猜測命中率。 |
| **4. 多輪重試與失敗隔離** | Mock API 模擬前 3 次回傳 HTTP 429/503 錯誤、第 4 次成功時，系統能成功完成該題（共 4 次嘗試）；模擬連續 4 次失敗時，系統在 1 次初始請求 + 3 次重試後停止重試，將該題標記為 `api_error` 並計 0 分，且後續題目正常執行完畢。 |
| **5. 斷點續跑防重複計分** | 在執行至 50% 時強制中斷程式（`SIGKILL`），重新啟動後能精準跳過已成功題目；最終報告的總題數嚴格等於 900（或抽樣數），無任何重複計算。 |
| **6. Thinking 標籤剝離** | 輸入包含 `<think>答案可能是 (A)，但經過驗算應該是 (B)</think>\n最終答案：(B)` 的模擬輸出，解析器能正確忽略干擾項 `(A)` 並精準提取 `(B)`。 |
| **7. 官方總分與學科口徑對齊** | 使用 MMMU 官方範例預測結果檔進行比對，本系統輸出的 Overall 準確率（Micro-average）及 30 個學科的 `subject_breakdown` 與官方 `eval.py` 誤差為 `0.00%`。 |