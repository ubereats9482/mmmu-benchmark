# MMMU Benchmark 專案開發與測試技術報告

## 1. 專案目標與範圍

- 建立可自動評估不同 MLLM 的 MMMU pipeline。
- 資料範圍包含 6 大領域、30 個科目及多圖／單圖題目。
- 支援 Gemini API、Ollama 與 Hugging Face Transformers。
- 指標與 official `eval.py` 口徑對齊，並額外保留嚴格解析指標。
- 自動化驗收包含 pytest、ruff、GitHub Actions 與 CodeRabbit。

## 2. AI 協作與工具分工

| 階段 | 工具／方案 | 使用目的 |
|---|---|---|
| 官方規格與 PM 取捨 | Gemini 網頁版／個人 Google 帳戶免費方案 | 查核 MMMU、交互式 grilling、產出與修訂 `spec.md` |
| PR #1 MVP 開發 | Antigravity／個人 Google 帳戶免費方案／Gemini 4 Hydrogen | 建立 branch、完整 pipeline、測試與 CI |
| PR #2 本地模型 | Copilot／個人 GitHub 帳戶免費方案／Auto 模式 | 新增 Transformers provider 與 Muse smoke test |
| PR #3 修復與回歸 | Copilot／個人 GitHub 帳戶免費方案／Auto 模式 | 修復可靠性、解析、成本與並發問題並補測試 |
| 程式審查與結果統計 | Copilot CLI／個人 GitHub 帳戶免費方案／Auto 模式 | PR #3 前的唯讀結果統計、review 清單與核心流程核對 |
| PR review | CodeRabbit／個人免費方案 | 自動審查合併前 PR，回報並協助修正 |
| 雲端推論 | Google AI Studio／免費 Google 帳戶 API | 實際執行 Gemini/Gemma MMMU 題目 |
| 本機推論：Ollama | Ollama／本機安裝 | 執行 Qwen 等模型，沿用同一 MMMU pipeline 與評分流程 |
| 本機推論：Transformers | Hugging Face Transformers／本機安裝 | 載入 Muse Glimmer 等 checkpoint，執行完整 smoke test |
| 本次紀錄彙整 | Copilot SDK in VS Code／個人 GitHub 帳戶免費方案／Auto | 盤點、匯出對話及撰寫報告 |

## 3. 開發流程

### 3.1 Spec 階段

- Gemini 網頁版先查核 MMMU 官方資料集規模、6 大領域、30 個科目、題型與官方計分方式，再進行規格 grilling。
- 四輪討論依序完成初始需求整理、關鍵取捨、規格矛盾審查，以及依官方實務修訂；每輪產出的結論都寫入規格，避免實作時自行猜測。
- Grilling 重點包括交付範圍、跨模型公平比較、0-shot／統一 prompt、雙軌準確率、解析 fallback 與 CI／CodeRabbit 驗收門檻。
- 取捨重點包括零隨機 open-ended、固定 seed 選擇題 fallback、微平均彙總以及最多 3 次重試、共 4 次嘗試。
- 最終規格保留於 [`docs/spec.md`](../docs/spec.md)，作為後續各 agent 的共同驗收基準。

### 3.2 PR #1：MVP

- 基於規格建立 `feat/mmmu-benchmark`。
- 實作：
  - MMMU 資料載入、split 與分層 smoke sampling
  - Gemini 與 Ollama provider
  - 依每題實際選項數取得合法候選答案集、答案正規化及 thinking-tag stripping
  - seeded random fallback 與 strict parsing 雙軌指標
  - JSONL逐題持久化、續跑去重、指數退避與成本預估
  - Overall／6 discipline／30 subject micro-average 彙總
- 修正歷史含官方計分、選項字串歧義、續跑最新記錄及 newline 等問題。
- `PR #1` 已合併；GitHub Actions lint/test 均 pass，CodeRabbit 意見由 agent 處理後重跑。

### 3.3 PR #2：Transformers

- 建立 `feat/transformers-provider`，新增 Hugging Face Transformers optional provider。
- 使用假 model 測試驗證 provider interface、prompt、評分與 output contract。
- 下載並實際以 `meta-models/Muse-Glimmer-30B` 執行 smoke test（5 題）。
- smoke test 產出 5 筆 success、0 筆 API error；overall 1/5；2 題均為 parse failure，其中 1 題是 MCQ（採 seed=42 fallback），1 題是 open-ended（直接判錯）。
- `PR #2` 已合併；CI lint/test pass，CodeRabbit pass。

### 3.4 PR #3：可靠性修復

- 開發前由 Copilot CLI 執行「程式審查與結果統計」：掃描既有四組結果、區分 parse-failed 與 API-error 原因、抽查正常／異常題目及回頭檢查 PR #1、#2 的 review。
- 人工逐段核對核心流程後，將九類待修項目整理成 PR #3 的開發清單，並確認本次審查是唯讀、不修改程式。
- 在 `fix/pr3-reliability` 分支處理 9 類問題：
  - 安全阻擋分離為 `api_error`，不參與 MCQ fallback
  - 裸選項 I 不再被排除，保留動態合法選項
  - 驗證負數 retries、無效 max-tokens 等 CLI 參數
  - 記錄實際 attempts，不再將一般錯誤誤寫成完整重試次數
  - 未知模型價格不再估為零成本
  - result identity 綁定 provider、設定與 checkpoint revision
  - 增加 writer lock，避免並行／中斷產生 JSONL 與 summary 不一致
  - Transformers run-wide 初始化失敗不再逐題重試並 exit 0
  - 移除未實作 provider 環境變數；修正 Gemma thinking/output-token 記錄
- 補上 pytest 單元／回歸測試並再次離線重算既有結果。
  - PR #3 已合併至 `main`；合併後保留歷史實作分支與對應 PR 記錄。

## 4. 測試與驗收

- Lint：`ruff check src tests` — **All checks passed**
- Unit tests：`pytest -q` — **43 passed in 0.53s**
- 測試範圍包括：
  - 動態 MCQ 候選集、A～I 解析及 fallback
  - open-ended 正規化與 strict/no-fallback 行為
  - 重試次數、實際 attempts 與 API error 隔離
  - continuation／dedup、summary 與 JSONL 一致性
  - Transformers adapter、checkpoint identity 與啟動失敗
  - Gemini safety finish reason 與 Gemma token accounting
- 離線重算：將最新評分器套用既有紀錄，產出受版控的 10 個 JSON summary，存於 [`docs/results/`](../docs/results/)。
- GitHub Actions：PR #1、#2 與 #3 的 `lint-and-test` 均 pass；對應 CodeRabbit review 已處理或記錄為已知限制。

### Parse-failed 原因分析

- Muse 的代表性 parse-failed 題目同時缺少 `to=user` 最終訊息，且原始記錄標示 output 長度達到 8192 上限；推理尾端停在未完成句子，因此無法找到可解析的最終答案。
- Gemma 的大量推理文字同樣未留下可解析的最終回答；部分記錄的 `output_tokens = 0` 是 adapter 統計問題，不代表模型沒有生成大量 think 文字。Gemma 相關修正已在 PR #3 中補正總 output-token 記錄。
- 這些結果主要是模型在產出答案前耗盡生成預算或未形成 final channel，而非 parser 漏提取已存在的答案；原始 JSONL raw response 可供重現與進一步檢查。
- 因此，不應把 parse-failed 當成單純程式錯誤：它是衡量模型格式遵循與輸出完成度的獨立指標。MCQ 未解析時可依官方口徑做固定 seed fallback，但 fallback 命中也不計入 strict accuracy；open-ended parse failure 則直接判為答錯，不進行任何 fallback。

### 實際評測數據佐證

以下數值取自受版控的離線重算 summary；`N` 為實際評測題數，API Error 代表推論失敗而未進入 fallback。

| 模型／Provider | 類型 | 題數 N | Official Acc | Strict Acc | Parse Fail | API Error |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B-MLX／Ollama | 完整 validation | 900 | 79.00% | 78.11% | 30 | 0 |
| Gemma 4-31B／Gemini API | 短跑 72 題 | 72 | 69.44% | 68.06% | 8 | 2 |
| Qwen3.8-27B-MLX／Ollama | 短跑 72 題 | 72 | 77.78% | 77.78% | 2 | 0 |
| Muse-30B／Transformers | Smoke Test | 5 | 20.00% | 20.00% | 2 | 0 |

- 900 題完整 Qwen 記錄證明 pipeline 可跨 30 科目、900 題持續執行並產出雙軌準確率。
- Gemma 72 題保留 2 筆 API Error 與 8 筆 parse failure；它們未被隨機猜測冒充成成功題目。
- Muse 5 題 smoke test證明 Hugging Face Transformers 可載入checkpoint並寫出逐題與彙總紀錄；其中 1 題 MCQ 發生 parse failure 後採 seeded fallback，1 題 open-ended 發生 parse failure 後直接判錯。
- `Parse Fail` 表示模型回答無法依規則提取出合法答案，不等同程式當機或評測失敗；選擇題可依官方口徑做固定 seed fallback，open-ended 則直接判為未答對。
- API Error 另行記錄推論呼叫失敗、安全阻擋或 checkpoint 啟動失敗等問題，不計入一般解析失敗，且不參與選擇題隨機 fallback。
- 所有數據均為實際執行或依最新評分器離線重算，不代表四種設定的公平 cross-model 排名。

## 5. 結果與經驗

- AI 工具先產生規格，再由 coding agent 實作，最有效的協作方式是「規格＋自動驗收＋review loop」。
- 官方口徑與實務容錯需分軌，避免 fallback 混入嚴格指標。
- JSONL、summary、checkpoint 與推論 identity 必須一併持久化，才能可靠續跑與重算。
- AI 產出的修復仍需單元測試、lint、CI 與實際 model smoke test 驗證。
- 完整開發紀錄已分別保存為 Gemini、Antigravity、Copilot JSONL／Markdown log，方便後續稽核與重現。
- 在 PR #3 最終 review 中，人類 reviewer 針對 CodeRabbit 提出的極端情況進行範圍與風險判斷，將低風險、無實際證據或超出目前評測需求的項目明確記錄為已知限制，不再無限追加修正，避免過度設計。
